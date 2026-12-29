#!/usr/bin/env python3
"""Supervise and stop this checkout's nodes; never pkill global processes."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.runtime'
STATE = RUNTIME / 'demo.json'
LOG = ROOT / 'demo.log'
NODE_NAMES = {'brain_node', 'vision_node', 'game_controller_node'}
STOP_STAGES = ((signal.SIGINT, 20.), (signal.SIGTERM, 5.), (signal.SIGKILL, 2.))


@contextmanager
def strategy_lifecycle(runtime, *, nonblocking=False):
    runtime.mkdir(exist_ok=True)
    with (runtime / 'strategy-lifecycle.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        except BlockingIOError as exc:
            raise RuntimeError("This checkout is stopping; wait for stop.sh before starting") from exc
        yield


def enable_strategy_run(runtime, token):
    temporary = runtime / ('strategy-' + uuid.uuid4().hex)
    temporary.write_text(token + '\n')
    temporary.replace(runtime / 'strategy.run')


def revoke_strategy_run(runtime):
    (runtime / 'strategy.run').unlink(missing_ok=True)


def wait_strategy_drained(runtime, timeout=8.):
    """Wait for in-flight external takeovers to resolve after revocation."""
    deadline = time.monotonic() + timeout
    with (runtime / 'strategy-motion.lock').open('a') as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError('Strategy nodes stopped, but an automatic mode change could not be '
                                       'confirmed stopped; inspect /bhuman_motion/status')
                time.sleep(.05)


def birth(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return fields[19]
    except (OSError, IndexError):
        return None


def same_process(record):
    return (record.get('boot') == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            and birth(record.get('pid')) == record.get('birth') and record.get('birth') is not None)


def read_state():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def write_state(record):
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(STATE)


def process_snapshot():
    """Capture identity and ancestry together, ignoring zombies and other users."""
    result = {}
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit():
            continue
        try:
            if directory.stat().st_uid != os.getuid():
                continue
            fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] == 'Z':
                continue
            pid = int(directory.name)
            result[pid] = {'pid': pid, 'birth': fields[19], 'boot': boot,
                           'ppid': int(fields[1]), 'pgid': int(fields[2]), 'sid': int(fields[3])}
        except (OSError, ValueError, IndexError):
            pass
    return result


def workspace_processes():
    """Find our supervisor, binaries and ROS wrappers, even without STATE."""
    found = []
    for pid, record in process_snapshot().items():
        try:
            directory = Path(f'/proc/{pid}')
            executable = Path(os.readlink(directory / 'exe').removesuffix(' (deleted)'))
            if executable.name in NODE_NAMES and executable.resolve().is_relative_to(ROOT):
                found.append(record)
                continue
            command = [os.fsdecode(arg) for arg in (directory / 'cmdline').read_bytes().split(b'\0') if arg]
            cwd = (directory / 'cwd').resolve(strict=True)
            if any((cwd / arg).resolve() == Path(__file__).resolve()
                   and command[index + 1] in ('__supervise', 'foreground')
                   for index, arg in enumerate(command[:-1])):
                found.append(record)
                continue
            for index, arg in enumerate(command[:-3]):
                if Path(arg).name != 'ros2' or command[index + 1] not in ('launch', 'run'):
                    continue
                package = command[index + 2]
                if package in ('brain', 'vision', 'game_controller') and cwd.is_relative_to(ROOT):
                    found.append(record)
                    break
                if command[index + 1] == 'launch':
                    launch_path = (cwd / package).resolve()
                    if launch_path.is_relative_to(ROOT) and launch_path.name in ('launch.py', 'demo.launch.py'):
                        found.append(record)
                        break
        except OSError:
            pass
    return found


def launch_members(record):
    """A launch starts its own session. Its children remain identifiable after a crash."""
    pid, created = record.get('launch_pid'), record.get('launch_birth')
    if not pid or not created or record.get('boot') != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
        return []
    current = birth(pid)
    if current is not None and current != created:
        return []  # The launch PID was reused for a different session.
    return [p for p in process_snapshot().values()
            if p['sid'] == pid and int(p['birth']) >= int(created)]


def stop_processes(records, refresh=None, stages=None):
    """Wait for actual exit, escalating only identity-checked owned processes."""
    targets = {p['pid']: p for p in records}
    for signum, grace in (STOP_STAGES if stages is None else stages):
        signalled = set()
        deadline = time.monotonic() + grace
        while True:
            snapshot = process_snapshot()
            if refresh:
                for record in refresh():
                    targets[record['pid']] = record
            # Include descendants that created new process groups/sessions.
            live = {pid: p for pid, p in targets.items()
                    if pid in snapshot and snapshot[pid]['birth'] == p['birth']
                    and snapshot[pid]['boot'] == p['boot']}
            while True:
                children = {pid: p for pid, p in snapshot.items()
                            if p['ppid'] in live and pid not in live}
                if not children:
                    break
                live.update(children)
                targets.update(children)
            if not live:
                return
            for pid, identity in live.items():
                key = (pid, identity['birth'])
                if key not in signalled and same_process(identity):
                    try:
                        os.kill(pid, signum)
                    except ProcessLookupError:
                        pass
                    signalled.add(key)
            if time.monotonic() >= deadline:
                break
            time.sleep(.1)
    remaining = [str(p['pid']) for p in targets.values() if same_process(p)]
    if remaining:
        raise RuntimeError('Processes did not exit after SIGKILL: ' + ', '.join(remaining))


def conflicts(arguments):
    names = set(NODE_NAMES)
    if any(arg in arguments for arg in ('start_motion:=true', 'start_motion:=True', 'start_motion:=1')):
        names.add('bhuman_motion_runner')
    found = []
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            executable = (process / 'exe').resolve(strict=True).name
            if executable in names:
                found.append(f'{process.name}:{executable}')
        except OSError:
            pass
    return found


def custom_handoff_command(arguments):
    # Resolve the same installed/overridden backend as preflight and ROS launch.
    # Import ROS configuration helpers only for an actual automatic startup.
    from ament_index_python.packages import get_package_share_directory
    from preflight import load_configs, motion_backend
    options = dict(argument.split(':=', 1) for argument in arguments)
    config = load_configs(Path(get_package_share_directory('brain')) / 'config',
                          ('config.yaml', 'config_local.yaml'), ros=True)
    if motion_backend(config, options, auto_custom=True) != 'bhuman':
        return None
    return [str(ROOT / 'scripts/change_custom.sh')]


def stop_handoff(process):
    if process is None or process.poll() is not None:
        return
    # Only the startup client, never the independent motion service. Cancellation
    # cannot undo an accepted takeover; do not issue a compensating mode command.
    record = {'launch_pid': process.pid, 'launch_birth': birth(process.pid),
              'boot': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    stop_processes(launch_members(record), refresh=lambda: launch_members(record),
                   stages=((signal.SIGINT, 2.), (signal.SIGTERM, 2.), (signal.SIGKILL, 2.)))
    process.wait(timeout=2)


def supervise(arguments, command=None, handoff_command=None):
    RUNTIME.mkdir(exist_ok=True)
    with (RUNTIME / 'demo.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This checkout is already running. Use scripts/stop.sh first.')
        active = conflicts(arguments) if command is None else []
        if active:
            raise RuntimeError('Existing controllers found: ' + ', '.join(active) +
                               '. Stop their own launch/terminal first; nothing was killed.')
        stopping = False

        def request_stop(_signal, _frame):
            nonlocal stopping
            stopping = True

        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, request_stop)
        record = {'pid': os.getpid(), 'birth': birth(os.getpid()),
                  'boot': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  'workspace': str(ROOT), 'state': 'starting'}
        token = uuid.uuid4().hex
        environment = dict(os.environ, ROBOCUP_ROOT=str(ROOT), ROBOCUP_STRATEGY_RUN=token)
        with strategy_lifecycle(RUNTIME, nonblocking=True):
            child = subprocess.Popen(command or ['ros2', 'launch', 'brain', 'demo.launch.py', *arguments],
                                     cwd=ROOT, env=environment, start_new_session=True)
            record.update(launch_pid=child.pid, launch_birth=birth(child.pid))
            write_state(record)
            enable_strategy_run(RUNTIME, token)
        started = time.monotonic()
        handoff = None
        handoff_started = None
        while child.poll() is None:
            if not stopping and record['state'] == 'starting' and time.monotonic() - started >= 3.0:
                if handoff_command:
                    print('Strategy launch is alive; requesting Custom via change_custom.sh...', flush=True)
                    try:
                        handoff = subprocess.Popen(handoff_command, cwd=ROOT, env=environment,
                                                   start_new_session=True)
                        handoff_started = time.monotonic()
                        record.update(handoff_pid=handoff.pid, handoff_birth=birth(handoff.pid))
                        record['state'] = 'handoff'
                    except OSError as error:
                        record['startup_error'] = f'Cannot start Custom handoff: {error}'
                        stopping = True
                else:
                    record['state'] = 'running'
                write_state(record)
            if not stopping and handoff is not None:
                result = handoff.poll()
                if result == 0:
                    record.update(state='running', custom_ready=True)
                    handoff = None
                    print('Custom ready. LT+A: localize; LT+B: strategy; LT+X: manual.', flush=True)
                    write_state(record)
                elif result is not None or time.monotonic() - handoff_started > 15.0:
                    detail = f'exit code {result}' if result is not None else 'startup client timed out'
                    record['startup_error'] = f'Custom handoff failed ({detail}); inspect demo.log and /bhuman_motion/status'
                    print(record['startup_error'], flush=True)
                    stopping = True
            if stopping:
                revoke_strategy_run(RUNTIME)
                stop_handoff(handoff)
                handoff = None
                print('Stopping this launch group (SIGINT, then SIGTERM/SIGKILL if needed)...', flush=True)
                record['state'] = 'stopping'
                write_state(record)
                stop_processes(launch_members(record), refresh=lambda: launch_members(record))
                child.wait(timeout=2)
                break
            time.sleep(0.1)
        revoke_strategy_run(RUNTIME)
        stop_handoff(handoff)
        # Account for descendants that survived a crashed launch process.
        stop_processes(launch_members(record), refresh=lambda: launch_members(record))
        result = 1 if record.get('startup_error') else (0 if stopping else child.returncode)
        record.update(state='stopped', exit_code=result)
        write_state(record)
        return result


def start(arguments, auto_custom=False):
    with LOG.open('a') as output:
        output.write('\n--- RoboCup start ' + time.strftime('%Y-%m-%d %H:%M:%S') + ' ---\n')
        output.flush()
        options = ['--auto-custom'] if auto_custom else []
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '__supervise', *options, *arguments],
                                   stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   start_new_session=True, cwd=ROOT)
    deadline = time.monotonic() + (45.0 if auto_custom else 15.0)
    ready = False
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'Launch exited ({process.returncode}); inspect {LOG}')
            record = read_state()
            if record.get('pid') == process.pid and same_process(record) and record.get('startup_error'):
                raise RuntimeError(record['startup_error'] + '. This strategy group is stopping; motion service remains running.')
            if record.get('pid') == process.pid and same_process(record) and record.get('state') == 'running':
                print(f'Launch supervisor running (PID {process.pid}); log: {LOG}')
                print(f'Node logs: {ROOT / "vision.log"}, {ROOT / "brain.log"}, {ROOT / "game_controller.log"}')
                if record.get('custom_ready'):
                    print('Custom ready. LT+A: localize; LT+B: strategy; LT+X: manual.')
                else:
                    print('No Custom takeover requested. Robot readiness: /bhuman_motion/status.')
                print('Stop strategy: ./scripts/stop.sh (independent motion remains running).')
                ready = True
                return 0
            time.sleep(0.1)
        raise RuntimeError('Launch startup timed out; stop requested. Inspect demo.log.')
    finally:
        # Ctrl+C or failure while waiting must cancel this startup, not leave a
        # detached supervisor that can request Custom after the user exits.
        if not ready and process.poll() is None:
            process.terminate()


def stop():
    with strategy_lifecycle(RUNTIME):
        revoke_strategy_run(RUNTIME)
        return stop_nodes()


def stop_nodes():
    record = read_state()
    if same_process(record):
        try:
            command = Path(f'/proc/{record["pid"]}/cmdline').read_bytes().split(b'\0')
            directory = Path(f'/proc/{record["pid"]}/cwd').resolve(strict=True)
        except FileNotFoundError:
            command, directory = [], ROOT
        # Foreground start.sh invokes ./scripts/manage_demo.py with a relative path.
        if command and not any((directory / os.fsdecode(arg)).resolve() == Path(__file__).resolve()
                               for arg in command[1:] if arg):
            raise RuntimeError('PID identity does not match this supervisor; refusing to signal it')
        if same_process(record):
            try:
                os.kill(record['pid'], signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 35.0
        while time.monotonic() < deadline and same_process(record):
            time.sleep(0.1)
        if same_process(record):
            print('Supervisor did not exit; stopping its owned processes directly.', flush=True)
            stop_processes([record])

    def leftovers():
        # A stale supervisor does not erase launch/session ownership. Also find
        # nodes started directly from this install by start_vision.sh / ros2 run.
        owned = launch_members(record)
        handoff = dict(record, launch_pid=record.get('handoff_pid'),
                       launch_birth=record.get('handoff_birth'))
        return owned + launch_members(handoff) + workspace_processes()

    remaining = leftovers()
    if remaining:
        print('Stopping remaining nodes from this checkout: ' +
              ', '.join(str(p['pid']) for p in remaining), flush=True)
        stop_processes(remaining, refresh=leftovers)
    if leftovers():
        raise RuntimeError('Workspace nodes are still present; refusing to report a successful stop')
    wait_strategy_drained(RUNTIME)
    print('Strategy, vision and GameController nodes stopped. Independent motion remains running.')
    return 0


def main():
    operation = sys.argv[1] if len(sys.argv) > 1 else 'status'
    arguments = sys.argv[2:]
    auto_custom = bool(arguments and arguments[0] == '--auto-custom')
    if auto_custom:
        arguments = arguments[1:]
    if operation == 'stop':
        return stop()
    if operation == 'status':
        record = read_state()
        print(json.dumps(record if same_process(record) else {'state': 'stopped'}, indent=2))
        return 0
    if operation == 'start':
        # Validate backend before creating a background process.
        if auto_custom:
            custom_handoff_command(arguments)
        return start(arguments, auto_custom=auto_custom)
    if operation in ('__supervise', 'foreground'):
        handoff = custom_handoff_command(arguments) if auto_custom else None
        return supervise(arguments, handoff_command=handoff)
    raise RuntimeError('Usage: manage_demo.py start|foreground|stop|status [launch arguments]')


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('RoboCup startup interrupted; inspect /bhuman_motion/status if takeover had begun.', file=sys.stderr)
        sys.exit(130)
    except (OSError, RuntimeError) as error:
        print('RoboCup launcher:', error, file=sys.stderr)
        sys.exit(1)
