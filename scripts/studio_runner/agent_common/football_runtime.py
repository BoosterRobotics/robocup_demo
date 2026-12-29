#!/usr/bin/env python3
"""Manage Agent instances for one team, shared by team and player modes."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import threading
import time
import uuid
import zipfile
import platform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent_common.sandbox import SandboxManager, SandboxError, validate_name
from agent_common.install_agent_package import extract_agent_package
from agent_common.ros_env import load_ros_env
from agent_common.football_profiles import (profile, validate_agent, AGENT_ROOT, AGENT_READY_TIMEOUT,
                                      LAUNCH_TIMEOUT, STOP_TIMEOUT, PUBLISHED_LOGS)

BOOT_ID = Path('/proc/sys/kernel/random/boot_id')


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex)
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def process_identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if stat[0] == "Z" else [BOOT_ID.read_text().strip(), stat[19]]
    except (FileNotFoundError, ProcessLookupError):
        return None


def live(record):
    return bool(record.get("identity")) and process_identity(record.get("pid")) == record["identity"]


class Instances:
    def __init__(self, selected_profile, state_dir, agents=AGENT_ROOT, *, readonly=False):
        self.profile = selected_profile
        self.root = self.runtime = selected_profile.root
        self.base = Path(state_dir).resolve()
        self.agent_root = Path(agents).resolve()
        self.cgroup = selected_profile.cgroup
        self.manager = SandboxManager(self.root, cgroup_root=self.cgroup)
        self.roster = selected_profile.robots if selected_profile.per_player else tuple(
            dict(robotId=f'team_{i}',teamId=i) for i in (1,2))
        if not readonly: self.base.mkdir(parents=True,exist_ok=True)
        self.record_lock = threading.Lock()
        self.supervisors = {}
        self.startup_aborted = threading.Event()
        self.startup_failure = None
        self.operation_id = None
        self.stop_readers = None

    def directory(self, agent_id, directory_key=None):
        validate_agent(agent_id)
        if directory_key and directory_key != self.profile.imported_key:
            raise ValueError("Invalid imported Agent directory key")
        return self.agent_root / (directory_key or agent_id)

    def describe(self, agent_id, directory_key=None):
        directory = self.directory(agent_id, directory_key)
        meta = read_json(directory / "agent.json", None)
        if not meta or meta.get("id") != agent_id:
            return None
        ros = meta.get("ros2", {})
        entry = directory / "agent" / ros.get("package_name", "") / "share" / ros.get("package_name", "") / "launch" / ros.get("launch_file", "")
        if not entry.is_file():
            return None
        return dict(agentId=agent_id, agentDirKey=directory_key, manifest=meta)

    def install(self, archive, agent_id=None, directory_key=None):
        archive = Path(archive)
        with zipfile.ZipFile(archive) as package:
            meta = json.loads(package.read("agent.json"))
            actual_id = meta.get("id")
            validate_agent(actual_id)
            if agent_id and actual_id != agent_id:
                raise ValueError("Agent package identity does not match the request")
            agent_id = actual_id
            if self.profile.per_player:
                requirements = meta.get("requirements", {})
                target = "sim_x86_64" if platform.machine().lower() in ("x86_64", "amd64") else "sim_aarch64"
                if "Booster K1" not in requirements.get("models", []) or target not in requirements.get("platforms", []):
                    raise ValueError(f"Agent package must support Booster K1 and {target}")
                ros = meta.get("ros2", {})
                if not re.fullmatch(r"[a-z][a-z0-9_]*", ros.get("package_name", "")) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.py", ros.get("launch_file", "")):
                    raise ValueError("Invalid ROS launch entry")
                entry = f"agent/{ros['package_name']}/share/{ros['package_name']}/launch/{ros['launch_file']}"
                if entry not in package.namelist():
                    raise ValueError("Agent package is missing its ROS launch entry")
                if len(package.infolist()) > 100000 or sum(f.file_size for f in package.infolist()) > 4*1024**3:
                    raise ValueError("Agent package expanded size exceeds limit")
        destination = self.directory(agent_id, directory_key)
        # The common installer validates/extracts the entire archive before
        # stopping any reader of this team's immutable program directory.
        def stop_readers():
            affected = [rid for rid, r in self.records().items() if live(r) and
                        self.directory(r['agentId'], r.get('binding', {}).get('agentDirKey')) == destination]
            if self.stop_readers is not None:
                self.stop_readers(affected)
            else:
                self.stop(affected)
        extract_agent_package(archive, destination, before_replace=stop_readers)
        return self.describe(agent_id, directory_key)

    def records(self):
        records = {}
        for team in ('1','2'):
            records.update(read_json(self.base/f'team_{team}.instances.json', {}))
        return records

    def record(self, robot_id, value):
        with self.record_lock:
            team = self.binding_team(robot_id)
            file = self.base/f'team_{team}.instances.json'
            records = {rid:r for rid,r in self.records().items() if self.binding_team(rid) == team}
            records[robot_id] = value
            atomic_json(file, records)

    def binding_team(self, robot_id):
        if robot_id in ('team_1','team_2'): return robot_id[-1]
        return str(next(robot['teamId'] for robot in self.profile.robots if robot['robotId'] == robot_id))

    def sandbox_directory(self, record):
        name = record.get("sandbox")
        if not name:
            return None
        validate_name(name)
        if name not in {binding["sandbox"] for team in ("1","2") for binding in self.profile.bindings(team,"valid.agent")}:
            raise ValueError("Invalid player sandbox")
        return self.runtime / name

    def status(self):
        records = self.records()
        result = []
        for robot in self.roster:
            record = records.get(robot["robotId"], {})
            directory = self.sandbox_directory(record)
            active = directory / "data/tmp/booster_agent/agent-active" if directory else None
            phase = "running" if live(record) and active and active.is_file() else "starting" if live(record) else "stopped" if not record or record.get("stopped") else "failed"
            result.append({**robot, **record, "phase": phase})
        return result

    def stop_one(self, record):
        name = record.get("sandbox")
        directory = self.sandbox_directory(record)
        if directory:
            pid = record.get("pid")
            if live(record):
                try:
                    os.kill(pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + STOP_TIMEOUT
                while time.monotonic() < deadline and live(record):
                    time.sleep(.1)
            try:
                self.manager.destroy(name)
            except SandboxError:
                if (self.cgroup / name).exists():
                    raise
            finally:
                with self.record_lock:
                    self.supervisors.pop(name, None)
            # Keep logs after stop/failure, as the team runner does. Recreate the
            # fixed sandbox directory on the next start instead of archiving runs.

    def stop(self, ids):
        records = self.records()
        selected = {rid: records[rid] for rid in ids if rid in records}
        with ThreadPoolExecutor(max_workers=3) as executor:
            list(executor.map(self.stop_one, selected.values()))
        for rid, r in selected.items():
            self.record(rid, {**r, "stopped": True, "pid": None, "identity": None})
        return self.status()

    def check_cancelled(self):
        cancelled = read_json(self.base / "cancel.json", {})
        if self.operation_id and cancelled.get("operationId") == self.operation_id:
            raise RuntimeError("Agent startup cancelled")
        if self.startup_aborted.is_set():
            raise RuntimeError(self.startup_failure)

    def abort_startup(self, failure):
        with self.record_lock:
            if not self.startup_aborted.is_set():
                self.startup_failure = str(failure) or "Agent startup interrupted"
                self.startup_aborted.set()

    def check_supervisors(self, stage):
        with self.record_lock:
            supervisors = list(self.supervisors.items())
        for name, process in supervisors:
            exit_code = process.poll()
            if exit_code is not None:
                raise RuntimeError(
                    f"Agent supervisor exited {stage}: sandbox={name} "
                    f"pid={process.pid} exit_code={exit_code}; see {self.runtime / name / 'sandbox.log'}"
                )

    def launch_one(self, binding, launch_deadline):
        self.check_cancelled()
        robot = next(r for r in self.roster if r["robotId"] == binding["robotId"])
        name = binding.get('sandbox') or f"team_{robot['teamId']}/{robot['robotId']}"
        directory = self.runtime / name
        storage = directory / "data/booster_agent_data/data/agent_storage"
        logs = directory / "data/var/log/booster_agent"
        try:
            try:
                self.manager.destroy(name)
            except SandboxError:
                if (self.cgroup / name).exists():
                    raise
            shutil.rmtree(directory, ignore_errors=True)
            self.manager.create(name, agents_dir=self.agent_root.parent, detached=False)
            self.check_cancelled()
            # Match the team runner: keep supervisor/common inside each private /tmp.
            execution = directory / 'data/tmp/booster_agent' / self.profile.private_scripts
            execution.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(__file__).with_name('supervisor.py'), execution/'supervisor.py')
            shutil.copytree(Path(__file__).resolve().parent.parent/'agent_common', execution.parent/'agent_common',
                            ignore=shutil.ignore_patterns('__pycache__','*.pyc'), dirs_exist_ok=True)
            command = ['env', *(f'{key}={value}' for key,value in self.profile.environment(binding).items()),
                       'python3','-u', f'/tmp/booster_agent/{self.profile.private_scripts}/supervisor.py',
                       binding['agentId'], '--mode', self.profile.mode]
            if self.profile.per_player:
                command.extend(['--namespace',robot['namespace'],'--team-id',str(robot['teamId']),
                                '--player-id',str(robot['playerId'])])
            if binding.get('agentDirKey'):
                command.extend(['--agent-dir-key',binding['agentDirKey']])
            self.check_cancelled()
            process = self.manager.exec_async(name, command, detached=True)
            with self.record_lock:
                self.supervisors[name] = process
            pid = process.pid
            record = dict(pid=pid, identity=process_identity(pid), sandbox=name,
                          agentId=binding["agentId"], storage=str(storage), logDir=str(logs), binding=binding, stopped=False)
            self.record(robot["robotId"], record)
            deadline = min(launch_deadline, time.monotonic() + AGENT_READY_TIMEOUT)
            active = self.runtime / name / "data/tmp/booster_agent/agent-active"
            while True:
                self.check_cancelled()
                self.check_supervisors("before lifecycle activation")
                if active.is_file():
                    return record
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{robot['robotId']} lifecycle activation timed out")
                time.sleep(.1)
        except BaseException as failure:
            # Wake sibling launches before waiting for this sandbox's cleanup.
            self.abort_startup(failure)
            try:
                self.manager.destroy(name)
            except Exception:
                pass
            finally:
                with self.record_lock:
                    self.supervisors.pop(name, None)
            raise

    def start(self, bindings, operation_id=None, rollback=True):
        if not bindings or len({b["robotId"] for b in bindings}) != len(bindings):
            raise ValueError("Select unique Agent instances")
        self.operation_id = operation_id
        self.startup_failure = None
        self.startup_aborted.clear()
        self.check_cancelled()
        for binding in bindings:
            if not self.describe(binding["agentId"], binding.get("agentDirKey")):
                raise ValueError(f"{binding['robotId']}: Agent package is missing")
        previous = self.records()
        ids = [b["robotId"] for b in bindings]
        restore = [r["binding"] for rid, r in previous.items() if rid in ids and live(r)]
        self.stop(ids)
        errors = []
        deadline = time.monotonic() + LAUNCH_TIMEOUT
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = set()
            try:
                for binding in bindings:
                    futures.add(executor.submit(self.launch_one, binding, deadline))
                pending = futures
                while pending:
                    self.check_cancelled()
                    self.check_supervisors("during startup")
                    completed, pending = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
                    for future in completed:
                        future.result()
                self.check_cancelled()
                self.check_supervisors("before team activation")
            except BaseException as failure:
                self.abort_startup(failure)
                for future in futures:
                    future.cancel()
                if not isinstance(failure, Exception):
                    raise
                errors.append(self.startup_failure)
        if errors:
            try:
                self.stop(ids)
            except Exception as failure:
                errors.append("cleanup: " + str(failure))
            cancelled = operation_id and read_json(self.base / "cancel.json", {}).get("operationId") == operation_id
            if rollback and restore and not cancelled:
                try:
                    self.start(restore, rollback=False)
                except Exception as failure:
                    errors.append("rollback: " + str(failure))
            raise RuntimeError("; ".join(errors))
        return self.status()

    def log_files(self, robot_id):
        record = self.records().get(robot_id, {})
        directory = self.sandbox_directory(record)
        if directory is None:
            return []
        expected = f"team_{self.binding_team(robot_id)}/{robot_id}" if self.profile.per_player else robot_id
        if record["sandbox"] != expected:
            raise ValueError("Agent log path does not match its team and robot")
        logs = directory / "data/var/log/booster_agent"
        return [directory / "sandbox.log", *sorted(logs.rglob("*.log"))[-4:]]

    def logs(self, robot_id):
        tails = []
        for path in self.log_files(robot_id):
            try:
                with path.open("rb") as stream:
                    stream.seek(0, 2)
                    stream.seek(max(0, stream.tell()-16384))
                    tails.append(stream.read(16384).decode("utf-8", errors="replace"))
            except FileNotFoundError:
                pass
        return "\n".join(tails)



def publish_logs(instances, team, agent):
    directory = instances.root/f'team_{team}'
    if not instances.profile.per_player:
        directory /= f'data/var/log/booster_agent/{agent}'
    directory.mkdir(parents=True, exist_ok=True)
    PUBLISHED_LOGS.parent.mkdir(parents=True,exist_ok=True)
    PUBLISHED_LOGS.unlink(missing_ok=True)
    PUBLISHED_LOGS.symlink_to(directory)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('team','player'),required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--state-dir',type=Path,required=True)
    parser.add_argument('--agents',type=Path,default=AGENT_ROOT)
    parser.add_argument('--team',choices=('1','2'),required=True)
    parser.add_argument('--agent',required=True)
    parser.add_argument('--agent-dir-key')
    parser.add_argument('--publish-logs',action='store_true')
    parser.add_argument('--operation-id')
    args=parser.parse_args(argv)
    selected=profile(args.mode,args.root)
    instances=Instances(selected,args.state_dir,args.agents)
    bindings=selected.bindings(args.team,args.agent,args.agent_dir_key)
    ready=instances.base/f'team_{args.team}.ready'
    ready.unlink(missing_ok=True)
    helper=None
    def shutdown(_signal,_frame):
        raise SystemExit(0)
    signal.signal(signal.SIGINT,shutdown)
    signal.signal(signal.SIGTERM,shutdown)
    try:
        load_ros_env()
        if not selected.per_player and args.team=='1':
            from agent_common.loco_compat import UnnamedLocoCompat
            helper=UnnamedLocoCompat()
        instances.start(bindings,args.operation_id)
        if args.publish_logs: publish_logs(instances,args.team,args.agent)
        instances.check_supervisors("before team ready")
        atomic_json(ready,dict(pid=os.getpid()))
        handled=None
        while True:
            instances.check_cancelled()
            if helper: helper.check()
            request=read_json(instances.base/f'team_{args.team}.command.json',{})
            if request and request.get('id')!=handled:
                handled=request['id']
                result=dict(id=handled)
                try:
                    binding=next(b for b in bindings if b['robotId']==request['robotId'])
                    instances.start([binding],request.get('operationId'))
                    result['ok']=True
                except Exception as failure:
                    result['error']=str(failure)
                atomic_json(instances.base/f'team_{args.team}.result.json',result)
            records=instances.records()
            instances.check_supervisors("while running")
            if any(not live(records.get(b['robotId'],{})) for b in bindings):
                raise RuntimeError('Agent sandbox exited')
            time.sleep(.1)
    finally:
        ready.unlink(missing_ok=True)
        instances.stop([b['robotId'] for b in bindings])
        if helper: helper.stop()


if __name__=='__main__':
    try: main()
    except Exception as failure:
        print(f'error: {failure}',file=sys.stderr,flush=True)
        raise SystemExit(1)
