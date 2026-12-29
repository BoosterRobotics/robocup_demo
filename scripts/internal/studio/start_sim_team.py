#!/usr/bin/env python3
"""Start one team through the Studio controller, or install and start both teams in the container."""
import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path
import sys
import zipfile


def configure_scene():
    boot = Path(os.environ.get('CONTAINER_SIM_BOOT_ENV_PATH', '/root/.env'))
    values = dict(line.split('=', 1) for line in boot.read_text().splitlines()
                  if '=' in line) if boot.is_file() else {}
    key = values.get('SCENE_KEY') or os.environ.get('SCENE_KEY', '')
    if not key or Path(key).name != key:
        raise ValueError('Open the PySoccer K1 5v5 scene in Studio first')
    library = Path(os.environ.get('BOOSTER_SIM_LIBRARY_ROOT', '/opt/booster-studio/library'))
    with zipfile.ZipFile(library/'scenes'/f'{key}.bscene') as package:
        robots = json.loads(package.read('manifest.json'))['robot_instances']
        extensions = json.loads(package.read('extensions.json'))
    ref, = (item['params'] for item in extensions if item['name'] == 'game_control'
            and item['point'] == 'extension_process')
    if (sorted(r['name'] for r in robots) != sorted(f'robot{i}' for i in range(1, 11))
            or str(ref.get('players_per_team')) != '5'):
        raise ValueError('Expected ten robots and a five-a-side referee. Select PySoccer K1 5v5')
    if str(ref.get('protocol_version')) != '20':
        raise ValueError('GameController v20 required. Rebuild and reimport the PySoccer K1 5v5 scene.')
    for offset, side in ((0, 'home'), (5, 'away')):
        expected = [f'robot{offset+i}:{i}' for i in range(1, 6)]
        if (ref.get(side+'_robots', '').split(',') != expected
                or str(ref.get(side+'_team_number')) != str(1 + offset//5)):
            raise ValueError('Team numbers or player bindings do not match. Select PySoccer K1 5v5')
    os.environ.update(MATCH_FORMAT='5v5', GAME_CONTROL_PLAYERS_PER_TEAM='5',
                      GAME_CONTROL_HOME_ROBOTS=ref['home_robots'], GAME_CONTROL_AWAY_ROBOTS=ref['away_robots'])


def player_records(controller, team):
    directory = controller.root / f'team_{team}/data/tmp/booster_agent'
    players = []
    pids = set()
    for number in range(1, 6):
        name = f'robot{(int(team)-1)*5 + number}'
        try:
            record = json.loads((directory / (name + '.ready.json')).read_text())
            if (record['team_id'], record['player_id'], record['namespace']) != (int(team), number, name):
                raise RuntimeError(f'Ready players do not match the roster for {name}')
            pid = int(record['pid'])
            stat = Path(f'/proc/{pid}/stat').read_text()
            if stat.rsplit(')', 1)[1].split()[0] != 'Z':
                if pid in pids:
                    raise RuntimeError(f'Multiple players on team {team} share PID {pid}')
                pids.add(pid)
                players.append(name)
        except FileNotFoundError:
            continue
    return players


def wait_players(controller, expected):
    deadline = time.monotonic() + 60
    while True:
        teams = controller.status()
        if any(teams.get(team) != agent for team, agent in expected.items()):
            raise RuntimeError(f'Team Agent missing or bound incorrectly: {teams}')
        # Studio's stock SoccerAI is one team process. Controller.start() already
        # waited for its team readiness; only our workers write per-player records.
        players = {team: player_records(controller, team) for team, agent in expected.items()
                   if agent != 'com.booster.default3v3ai'}
        if all(len(names) == 5 for names in players.values()):
            return dict(teams=teams, players=players)
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Timed out waiting for player initialization: {players}')
        time.sleep(.2)


def launcher_running(command, mode):
    status = json.loads(subprocess.check_output(command + ['--status'], text=True).splitlines()[-1])
    if mode == 'team':
        return bool(status)
    return any(row.get('phase') in ('running', 'starting') for row in status)


def handover(launcher, match):
    roots = (launcher.parent.parent, Path('/opt/soccer-python-5v5-runner'),
             Path('/opt/soccer-python-team-runner'), Path('/tmp/booster_agent_deploy'),
             Path('/tmp/soccer-agent-runner'), Path('/opt/booster'))
    for root in dict.fromkeys(roots):
        for mode in ('player', 'team'):
            entry = root / f'football_{mode}_runner'
            if entry.resolve() == launcher.parent.resolve():
                continue
            if not (entry/'run.pid').exists() and not any(entry.glob('team_*.instances.json')):
                continue
            original = entry/'launcher.pysoccer-original.py'
            command = [sys.executable, str(original if original.is_file() else entry/'launcher.py')]

            if launcher_running(command, mode):
                if not match:
                    raise ValueError('An older launcher is running. Use --match to switch both teams')
                subprocess.run(command + ['--stop'], check=True)
                if launcher_running(command, mode):
                    raise RuntimeError(f'Previous launcher is still running: {entry}')


def check_identity(package, agent):
    with zipfile.ZipFile(package) as archive:
        if json.loads(archive.read('agent.json')).get('id') != agent:
            raise ValueError(f'Package Agent ID does not match the request: {agent}')


def start_team(launcher, agent, team='1', package=None, blue_agent=None, blue_package=None):
    configure_scene()
    sys.path.insert(0, str(launcher.parent.parent))
    from agent_common.football_launcher import Controller
    controller = Controller('team', launcher.parent)
    controller.base.mkdir(parents=True, exist_ok=True)
    with (controller.base/'launcher.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        controller.profile.bindings(team, agent)
        if package:
            check_identity(package, agent)
        if blue_agent is not None or blue_package is not None:
            if team != '1' or not all((package, blue_agent, blue_package)) or agent == blue_agent:
                raise ValueError('Match deployment requires a separate Agent ID and package for each team')
            controller.profile.bindings('2', blue_agent)
            check_identity(blue_package, blue_agent)
            handover(launcher, True)
            try:
                controller.instances.install(package, agent)
                controller.instances.install(blue_package, blue_agent)
                controller.start([agent, blue_agent], publish=True)
                return wait_players(controller, {'1': agent, '2': blue_agent})
            except BaseException:
                controller.stop_team(None)
                raise
        opponent = '2' if team == '1' else '1'
        teams = controller.status()
        before = controller.instances.records().get(f'team_{opponent}')
        if package and teams.get(opponent) == agent and not (before or {}).get('binding', {}).get('agentDirKey'):
            raise ValueError('Installing this package would affect the other team because it uses the same ID')
        handover(launcher, False)
        if package:
            controller.instances.install(package, agent)
        if not controller.instances.describe(agent):
            raise ValueError(f'Agent package is not installed: {agent}')
        controller.stop_team(team)
        try:
            controller.start_team(team, agent, publish=(team == '1'))
            controller.wait_ready([team])
            result = wait_players(controller, {team: agent})
            if (result['teams'].get(opponent) != teams.get(opponent)
                    or controller.instances.records().get(f'team_{opponent}') != before):
                raise RuntimeError('The other team\'s processes or bindings changed')
            return result
        except BaseException:
            controller.stop_team(team)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launcher', required=True, type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--agent')
    operation.add_argument('--status', action='store_true')
    parser.add_argument('--team', choices=('1', '2'), default='1')
    parser.add_argument('--package', type=Path)
    parser.add_argument('--blue-agent', help='Blue Agent ID in match mode')
    parser.add_argument('--blue-package', type=Path, help='Blue package in match mode')
    args = parser.parse_args()
    if args.status:
        sys.path.insert(0, str(args.launcher.parent.parent))
        from agent_common.football_launcher import Controller
        controller = Controller('team', args.launcher.parent, readonly=True)
        teams = controller.status()
        print(json.dumps(dict(teams=teams, players={t: player_records(controller, t) for t in teams})))
        return
    print(json.dumps(start_team(args.launcher, args.agent, args.team, args.package,
                                args.blue_agent, args.blue_package)))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        raise SystemExit(f'[start_sim_team] {error}')
