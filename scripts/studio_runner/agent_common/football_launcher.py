"""One command parser and team process controller behind both public launchers."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from .football_profiles import profile, AGENT_ROOT, LAUNCH_TIMEOUT, STOP_TIMEOUT, REPLACE_STOP_TIMEOUT
from .football_runtime import Instances, atomic_json, read_json, process_identity, live


class Controller:
    def __init__(self, mode, entry_dir, root=None, agents=AGENT_ROOT, *, readonly=False):
        self.profile = profile(mode, root)
        self.root = self.profile.root
        default = profile(mode).root
        self.base = Path(entry_dir).resolve() if self.root == default else self.root
        self.instances = Instances(self.profile, self.base, agents, readonly=readonly)
        self.instances.stop_readers = self.stop_instances
        self.children = {}

    def runner_pids(self):
        data = read_json(self.base/'run.pid', {})
        if not isinstance(data, dict): return {}
        return {team: pid for team, pid in data.items() if team in ('1', '2') and isinstance(pid, int) and self.valid_runner(pid)}

    def valid_runner(self, pid):
        if not process_identity(pid): return False
        try:
            proc = Path(f'/proc/{pid}')
            return proc.joinpath('cwd').resolve() == self.base and b'football_runtime.py' in proc.joinpath('cmdline').read_bytes()
        except OSError:
            return False

    def save_pids(self, pids):
        if pids: atomic_json(self.base/'run.pid', pids)
        else: (self.base/'run.pid').unlink(missing_ok=True)

    def team_agents(self):
        agents = {}
        for team, pid in self.runner_pids().items():
            try: argv = Path(f'/proc/{pid}/cmdline').read_bytes().decode('utf-8', 'replace').split('\0')
            except OSError: continue
            if '--agent' in argv:
                agents[team] = argv[argv.index('--agent')+1]
        return agents

    def status(self):
        return self.instances.status() if self.profile.per_player else self.team_agents()

    def running(self):
        return bool(self.runner_pids()) or any(live(record) for record in self.instances.records().values())

    def stop_instances(self, ids):
        for team in sorted({self.instances.binding_team(rid) for rid in ids}):
            self.stop_team(team)
            (self.base/f'team_{team}.redeploy').touch()

    def stop_team(self, team, timeout=STOP_TIMEOUT):
        pids = self.runner_pids()
        targets = dict(pids) if team is None else {key: pid for key, pid in pids.items() if key == team}
        for pid in targets.values():
            try: os.kill(pid, signal.SIGTERM)
            except ProcessLookupError: pass
        deadline = time.monotonic()+timeout
        while any(self.valid_runner(pid) for pid in targets.values()) and time.monotonic() < deadline:
            time.sleep(.1)
        for pid in targets.values():
            if self.valid_runner(pid):
                try: os.kill(pid, signal.SIGKILL)
                except ProcessLookupError: pass
        selected = ['1','2'] if team is None else [team]
        records = self.instances.records()
        for current in selected:
            ids = [rid for rid in records if self.instances.binding_team(rid) == current]
            self.instances.stop(ids)
            # A failed startup may not have recorded all of its sandboxes yet.
            for binding in self.profile.bindings(current, 'valid.agent'):
                name = binding['sandbox']
                if not ((self.instances.root/name).exists() or (self.instances.cgroup/name).exists()):
                    continue
                try: self.instances.manager.destroy(name)
                except Exception:
                    if (self.instances.cgroup/name).exists(): raise
            (self.base/f'team_{current}.ready').unlink(missing_ok=True)
            (self.base/f'team_{current}.redeploy').unlink(missing_ok=True)
        for key in targets: pids.pop(key, None)
        self.save_pids(pids)
        (self.base/'ready').unlink(missing_ok=True)
        for key in selected:
            child = self.children.pop(key, None)
            if child: child.wait(timeout=5)
        return self.status()

    def start_team(self, team, agent, key=None, publish=False, operation=None):
        bindings = self.profile.bindings(team, agent, key)
        for binding in bindings:
            if not self.instances.describe(agent, key):
                raise ValueError(f'{binding["robotId"]}: Agent package is missing')
        logs = self.base/'logs'
        logs.mkdir(parents=True, exist_ok=True)
        for suffix in ('ready','command.json','result.json'):
            (self.base/f'team_{team}.{suffix}').unlink(missing_ok=True)
        (self.base/f'team_{team}.redeploy').unlink(missing_ok=True)
        command = [sys.executable, '-u', str(Path(__file__).with_name('football_runtime.py')),
                   '--mode', self.profile.mode, '--root', str(self.root), '--state-dir', str(self.base),
                   '--agents', str(self.instances.agent_root), '--team', team, '--agent', agent]
        if key: command.extend(['--agent-dir-key', key])
        if publish: command.append('--publish-logs')
        if operation: command.extend(['--operation-id', operation])
        with (logs/f'team_{team}.log').open('w') as log:
            child = subprocess.Popen(command, cwd=self.base, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=log, start_new_session=True)
        self.children[team] = child
        pids = self.runner_pids(); pids[team] = child.pid; self.save_pids(pids)
        return child.pid

    def wait_ready(self, teams, operation=None):
        deadline = time.monotonic()+LAUNCH_TIMEOUT
        while time.monotonic() < deadline:
            if operation and read_json(self.base/'cancel.json', {}).get('operationId') == operation:
                raise RuntimeError('Agent startup cancelled')
            pids = self.runner_pids()
            for team in teams:
                child = self.children.get(team)
                exit_code = child.poll() if child is not None else None
                if exit_code is not None or team not in pids:
                    raise RuntimeError(
                        f'Team {team} runner exited before activation: '
                        f'pid={child.pid if child is not None else pids.get(team)} exit_code={exit_code}; '
                        f'see {self.base / "logs" / f"team_{team}.log"}'
                    )
            if all((self.base/f'team_{team}.ready').exists() for team in teams):
                if all((self.base/f'team_{team}.ready').exists() for team in ('1','2')):
                    (self.base/'ready').write_text('all_teams_ready\n')
                return self.status()
            time.sleep(.1)
        raise TimeoutError(f'Teams not ready within {LAUNCH_TIMEOUT:g}s; see {self.base / "logs"}')

    def start(self, agents, away_key=None, publish=False, operation=None):
        # Resolve and validate both packages before interrupting an existing match.
        for i, agent in enumerate(agents, 1):
            key = away_key if i == 2 else None
            self.profile.bindings(str(i), agent, key)
            if not self.instances.describe(agent, key): raise ValueError('Agent package is missing')
        self.stop_team(None)
        started = []
        try:
            for i, agent in enumerate(agents, 1):
                team = str(i)
                self.start_team(team, agent, away_key if i == 2 else None, publish and i == 1, operation)
                started.append(team)
            return self.wait_ready(started, operation)
        except BaseException:
            self.stop_team(None)
            raise

    def replace_team(self, team, agent, key=None, publish=False, operation=None):
        if not self.running() and not (self.base/f'team_{team}.redeploy').exists():
            raise RuntimeError('No runners are running; start the match with --teams first')
        self.profile.bindings(team, agent, key)
        if not self.instances.describe(agent, key): raise ValueError('Agent package is missing')
        self.stop_team(team, REPLACE_STOP_TIMEOUT)
        try:
            self.start_team(team, agent, key, publish, operation)
            return self.wait_ready([team], operation)
        except BaseException:
            self.stop_team(team)
            raise

    def restart_player(self, robot, agent, key=None, operation=None):
        team = self.instances.binding_team(robot)
        self.profile.bindings(team, agent, key)
        record = self.instances.records().get(robot, {})
        binding = record.get('binding', {})
        if binding.get('agentId') != agent or binding.get('agentDirKey') != key:
            raise ValueError('Player restart must reuse its installed team binding')
        if team not in self.runner_pids():
            raise RuntimeError('Restart the match before using individual player maintenance')
        request = dict(id=uuid.uuid4().hex, robotId=robot, operationId=operation)
        atomic_json(self.base/f'team_{team}.command.json', request)
        deadline = time.monotonic()+LAUNCH_TIMEOUT
        while time.monotonic() < deadline:
            result = read_json(self.base/f'team_{team}.result.json', {})
            if result.get('id') == request['id']:
                if result.get('error'): raise RuntimeError(result['error'])
                return self.status()
            if team not in self.runner_pids(): raise RuntimeError('Team runner exited during player restart')
            time.sleep(.1)
        raise TimeoutError('Player restart timed out')


def main(mode, entry_dir, argv=None):
    parser = argparse.ArgumentParser(description='Manage football Agents by team')
    parser.add_argument('--root',type=Path)
    parser.add_argument('--agents',type=Path,default=AGENT_ROOT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--teams',nargs='+')
    group.add_argument('--team',choices=('1','2'))
    group.add_argument('--status',action='store_true')
    group.add_argument('--install',type=Path)
    group.add_argument('--describe')
    group.add_argument('--logs')
    group.add_argument('--restart-player')
    group.add_argument('--cancel')
    parser.add_argument('--agent')
    parser.add_argument('--agent-dir-key')
    parser.add_argument('--away-agent-dir-key')
    parser.add_argument('--package',type=Path)
    parser.add_argument('--publish-logs',action='store_true')
    parser.add_argument('--stop',action='store_true')
    parser.add_argument('--operation-id')
    args=parser.parse_args(argv)
    if args.stop and any([args.teams,args.status,args.install,args.describe,args.logs,args.restart_player,args.cancel,
                          args.agent,args.agent_dir_key,args.away_agent_dir_key,args.package,args.publish_logs]):
        parser.error('--stop can only be combined with --team')
    if args.teams and (len(args.teams)>2 or (mode=='player' and len(args.teams)!=2) or args.agent or args.agent_dir_key):
        parser.error('--teams requires two Agents in player mode, at most two in team mode, without --agent/--agent-dir-key')
    if args.team and not (args.stop or args.agent): parser.error('--team requires --agent or --stop')
    if args.agent and not (args.team or args.install or args.restart_player): parser.error('--agent requires a team, installation or restart')
    if args.away_agent_dir_key and not args.teams: parser.error('--away-agent-dir-key requires --teams')
    if args.package and args.team!='2': parser.error('--package requires --team 2')
    if mode=='player' and args.publish_logs and not (args.teams or args.team=='1'): parser.error('--publish-logs only publishes home')
    if args.agent_dir_key and not (args.install or args.describe or args.team=='2' or args.restart_player): parser.error('Imported directory is only supported for away')
    if mode!='player' and (args.logs or args.restart_player): parser.error('Player maintenance requires player mode')
    if args.restart_player and not args.agent: parser.error('--restart-player requires --agent')
    readonly=bool(args.status or args.describe or args.logs)
    controller=Controller(mode,entry_dir,args.root,args.agents,readonly=readonly)
    if args.logs or args.restart_player:
        rid=args.logs or args.restart_player
        if rid not in {r['robotId'] for r in controller.profile.robots}: parser.error('Select robot1 through robot6')
    if args.status: value=controller.status()
    elif args.describe: value=controller.instances.describe(args.describe,args.agent_dir_key)
    elif args.logs: value=controller.instances.logs(args.logs)
    elif args.cancel:
        atomic_json(controller.base/'cancel.json',dict(operationId=args.cancel)); value=None
    else:
        if not any([args.stop,args.install,args.team,args.teams,args.restart_player]): parser.error('Choose an operation')
        with (controller.base/'launcher.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if args.stop: value=controller.stop_team(args.team)
            elif args.install: value=controller.instances.install(args.install,args.agent,args.agent_dir_key)
            elif args.restart_player: value=controller.restart_player(args.restart_player,args.agent,args.agent_dir_key,args.operation_id)
            elif args.team:
                running=controller.running() or (controller.base/f'team_{args.team}.redeploy').exists()
                if args.package: controller.instances.install(args.package,args.agent,args.agent_dir_key)
                value=controller.replace_team(args.team,args.agent,args.agent_dir_key,args.publish_logs,args.operation_id) if running else controller.status()
                if not running and not args.package: raise RuntimeError('No runners are running; start with --teams')
            else: value=controller.start(args.teams,args.away_agent_dir_key,args.publish_logs,args.operation_id)
    print(json.dumps(value))
    return 0


def entry(mode, entry_dir):
    try: return main(mode,entry_dir)
    except Exception as failure:
        print(f'error: {failure}',file=sys.stderr,flush=True)
        return 1
