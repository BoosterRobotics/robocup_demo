#!/usr/bin/env python3
"""Deploy immutable motion snapshots and manage the K1 user service.

The deployment lock is exclusive here and shared while the runner owns hardware.
Never replace an active controller, and never mix service lifetime with brain.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import pwd
import shutil
import subprocess
import sys
import time
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[3]
DATA = Path.home() / '.local/share/soccer-python/motion'
UNIT = Path.home() / '.config/systemd/user/soccer-python-bhuman-motion.service'
NAME = UNIT.name
DEMO = 'robocup-bhuman-motion.service'
GATE = Path('/tmp/robocup_bhuman_deploy.lock')


def systemctl(*args, **kwargs):
    env = dict(os.environ)
    env.setdefault('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}')
    env.setdefault('DBUS_SESSION_BUS_ADDRESS', f'unix:path={env["XDG_RUNTIME_DIR"]}/bus')
    return subprocess.run(['systemctl', '--user', *args], env=env, **kwargs)


@contextmanager
def deployment_gate():
    with GATE.open('a') as gate:
        try:
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Motion owns the robot or another deployment is in progress. '
                               'No service changed. Release joint control before deploying, '
                               'or build with --no-deploy-motion.') from error
        yield


def service_state(name):
    result = systemctl('show', name, '-p', 'ActiveState', '-p', 'UnitFileState', '-p', 'MainPID',
                       capture_output=True, text=True, check=True)
    state = dict(line.split('=', 1) for line in result.stdout.splitlines())
    if state['ActiveState'] not in ('inactive', 'active', 'failed'):
        raise RuntimeError(f'{name} is transitioning; retry when stable')
    if state['UnitFileState'] not in ('', 'disabled', 'enabled'):
        raise RuntimeError(f'Unexpected unit state for {name}: {state["UnitFileState"]}')
    return state


def require_idle_runner(name, state):
    # Called under the exclusive gate. Both runners hold a shared flock for
    # the whole control interval. Do not assume older/unrelated binaries do.
    pid = int(state['MainPID'])
    handles = Path(f'/proc/{pid}/fd')
    if pid <= 0 or not any(fd.samefile(GATE) for fd in handles.iterdir()):
        raise RuntimeError(f'Cannot verify the deployment lock of {name}; refusing to stop it')


def check_demo_feedback(pid):
    """Require fresh feedback from the exact service being retired, without sending RPCs."""
    try:
        import rclpy
        from change_custom import CustomHandoff
    except ImportError as error:
        raise RuntimeError('Switching from robocup_demo requires the ROS messages. '
                           'Run ./scripts/build_real.sh first.') from error
    rclpy.init(args=[])
    node = CustomHandoff(check_only=True)
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            status = node.status
            if not status or time.monotonic() - node.status_received > 0.5:
                continue
            if not status.get('runtime_id', '').endswith(':' + pid):
                raise RuntimeError('Unexpected motion publisher; refusing to switch services')
            if (status.get('mode_fresh') and status.get('sensor_fresh')
                    and status.get('owns_control') is False and status.get('owner') == 'manual'
                    and status.get('state') == 'disabled' and not status.get('recovery_running')
                    and (status.get('robot_mode') == 0 or
                         (status.get('robot_mode') in (1, 2, 4) and status.get('takeover_ready')))):
                print(f'Idle robocup_demo confirmed: factory mode {status["robot_mode"]}.', flush=True)
                return
        raise RuntimeError('No verified idle factory feedback; leaving robocup_demo unchanged')
    finally:
        node.destroy_node()
        rclpy.shutdown()


@contextmanager
def switch_from_demo():
    """Temporarily retire the old unit; restore it if activation fails."""
    state = service_state(DEMO)
    running = state['ActiveState'] == 'active'
    enabled = state['UnitFileState'] == 'enabled'
    if running:
        require_idle_runner(DEMO, state)
        check_demo_feedback(state['MainPID'])
        if service_state(DEMO) != state:
            raise RuntimeError('robocup_demo changed during preflight; retry deployment')
    try:
        if running:
            print(f'Stopping idle {DEMO} under the deployment lock.', flush=True)
            systemctl('stop', DEMO, check=True)
        if enabled:
            systemctl('disable', DEMO, check=True)
        yield
    except BaseException:
        if enabled:
            systemctl('enable', DEMO, check=True)
        if running:
            systemctl('start', DEMO, check=True)
        raise


def installed_prefix():
    # Support both ordinary and --merge-install layouts without importing ROS.
    for prefix in (ROOT / 'install_motion/bhuman_motion', ROOT / 'install_motion'):
        if (prefix / 'lib/bhuman_motion/bhuman_motion_runner').is_file():
            return prefix
    raise RuntimeError('Build bhuman_motion before deploying the service')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(prefix):
    paths = [prefix / 'lib/bhuman_motion/bhuman_motion_runner']
    for directory in ('share/bhuman_motion/config', 'share/bhuman_motion/models'):
        paths.extend(sorted((prefix / directory).rglob('*')))
    paths.extend(sorted((prefix / 'lib').glob('libonnxruntime.so*')))
    return {str(p.relative_to(prefix)): digest(p) for p in paths if p.is_file()}


def quote_unit(value):
    # systemd performs its own specifier and environment expansion (not shell parsing).
    return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%').replace('$', '$$') + '"'


def unit_text():
    current = DATA / 'current'
    command = [current / 'lib/bhuman_motion/bhuman_motion_runner',
               '--config', current / 'share/bhuman_motion/config/k1.yaml',
               '--models', current / 'share/bhuman_motion/models', '--actuate',
               '--loop-gap-log', ROOT / 'motion_loop_gaps.jsonl',
               '--sensor-gap-log', ROOT / 'sensor_gaps.jsonl']
    profile = current / 'fastdds.xml'
    environment = f'Environment={quote_unit("FASTRTPS_DEFAULT_PROFILES_FILE=" + str(profile))}\n' if profile.exists() else ''
    return ('[Unit]\nDescription=Soccer Python K1 BHuman motion (independent of strategy)\n'
            'After=network.target\n\n[Service]\nType=simple\n'
            f'ExecStart={" ".join(map(quote_unit, command))}\n' + environment +
            f'StandardOutput=append:{str(ROOT / "motion.log").replace("%", "%%")}\nStandardError=inherit\n'
            'Restart=on-failure\nRestartSec=3\nKillSignal=SIGINT\nTimeoutStopSec=10\n'
            'SendSIGKILL=no\nUMask=0027\n\n[Install]\nWantedBy=default.target\n')


def atomic_link(target):
    temporary = DATA / ('current-' + uuid.uuid4().hex)
    temporary.symlink_to(target)
    temporary.replace(DATA / 'current')


def check_service(*, for_build=False):
    current = DATA / 'current'
    record = json.loads((current / 'deployment.json').read_text())
    if record['workspace'] != str(ROOT):
        raise RuntimeError(f'The motion service belongs to {record["workspace"]}; deploy this checkout first')
    if record['signature'] != signature(installed_prefix()):
        raise RuntimeError('Installed build differs from the running motion deployment. Run scripts/internal/motion/deploy_bhuman_motion.sh')
    if int(os.environ.get('ROS_DOMAIN_ID', record['domain'])) != record['domain']:
        raise RuntimeError('ROS_DOMAIN_ID differs from the deployed motion domain; rebuild/deploy using the same domain')
    if systemctl('is-active', '--quiet', NAME).returncode:
        raise RuntimeError(f'Motion service is not active. Run scripts/internal/motion/deploy_bhuman_motion.sh; log: {ROOT / "motion.log"}')
    if for_build:
        # The build signature covers install_motion, not the unit or its DDS profile.
        if UNIT.read_text() != unit_text() or systemctl('is-enabled', '--quiet', NAME).returncode:
            raise RuntimeError('Motion service definition or startup settings changed')
        if digest(current / 'fastdds.xml') != digest(Path(os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'])):
            raise RuntimeError('Motion DDS profile changed')
    print(f'Motion service active: {current.resolve()}, DDS domain {record["domain"]}')


def deploy():
    if platform.machine() not in ('aarch64', 'arm64') or os.getuid() == 0:
        raise RuntimeError('Deploy as the ordinary K1 user on aarch64; build with scripts/internal/motion/build_bhuman_motion.sh for build only')
    prefix = installed_prefix()
    from check_bhuman_models import check
    check(prefix / 'share/bhuman_motion/models')
    if systemctl('show-environment', stdout=subprocess.DEVNULL).returncode:
        raise RuntimeError('systemd user manager unavailable; log in as the robot user first')
    user = pwd.getpwuid(os.getuid()).pw_name
    linger = subprocess.check_output(['loginctl', 'show-user', user, '-p', 'Linger', '--value'], text=True).strip()
    if linger != 'yes':
        print('Enabling the user manager at boot and after SSH logout (sudo loginctl enable-linger).', flush=True)
        subprocess.run(['sudo', 'loginctl', 'enable-linger', user], check=True)
    with deployment_gate():
        DATA.mkdir(parents=True, exist_ok=True)
        release = DATA / 'releases' / (time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:8])
        release.mkdir(parents=True)
        # Dereference colcon symlinks so subsequent builds never overwrite the live snapshot.
        shutil.copytree(prefix / 'lib', release / 'lib', symlinks=False)
        shutil.copytree(prefix / 'share/bhuman_motion', release / 'share/bhuman_motion', symlinks=False)
        config_path = release / 'share/bhuman_motion/config/k1.yaml'
        config = yaml.safe_load(config_path.read_text())
        domain = int(os.environ.get('ROS_DOMAIN_ID', config['domain_id']))
        config['domain_id'] = domain
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        profile = os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE', '/opt/booster/BoosterRos2/fastdds_profile_udp_only.xml')
        if Path(profile).is_file():
            shutil.copy2(profile, release / 'fastdds.xml')
        subprocess.run([str(release / 'lib/bhuman_motion/bhuman_motion_runner'), '--check',
                        '--config', str(config_path), '--models', str(release / 'share/bhuman_motion/models')], check=True)
        (release / 'deployment.json').write_text(json.dumps({
            'workspace': str(ROOT), 'domain': domain, 'signature': signature(prefix),
        }, indent=2) + '\n')
        previous = (DATA / 'current').resolve() if (DATA / 'current').is_symlink() else None
        old_unit = UNIT.read_text() if UNIT.exists() else None
        UNIT.parent.mkdir(parents=True, exist_ok=True)
        activate(release, previous, old_unit)
    print(f'Motion log: {ROOT / "motion.log"}')
    print('Motion enabled at boot. No Custom request sent. Stand still and run ./scripts/start_real.sh.')


def activate(release, previous, old_unit):
    state = service_state(NAME)
    running = state['ActiveState'] == 'active'
    if running:
        require_idle_runner(NAME, state)
    with switch_from_demo():
        atomic_link(release)
        try:
            UNIT.write_text(unit_text())
            subprocess.run(['systemd-analyze', '--user', 'verify', str(UNIT)], check=True)
            systemctl('daemon-reload', check=True)
            systemctl('enable', NAME, check=True)
            systemctl('restart', NAME, check=True)
            time.sleep(2)
            check_service()
            restarts = systemctl('show', NAME, '-p', 'NRestarts', '--value', capture_output=True, text=True, check=True)
            if int(restarts.stdout.strip()) != 0:
                raise RuntimeError(f'Motion service restarted during deployment; inspect {ROOT / "motion.log"}')
        except BaseException:
            # Both versions are idle while this exclusive gate is held.
            systemctl('stop', NAME)
            if state['UnitFileState'] != 'enabled':
                systemctl('disable', NAME)
            if previous:
                atomic_link(previous)
            else:
                (DATA / 'current').unlink(missing_ok=True)
            if old_unit is not None:
                UNIT.write_text(old_unit)
            else:
                UNIT.unlink(missing_ok=True)
            systemctl('daemon-reload', check=True)
            if running:
                systemctl('start', NAME, check=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='deploy', choices=('deploy', 'check', 'check-build', 'status', 'stop'))
    action = parser.parse_args().action
    if action == 'deploy':
        deploy()
    elif action in ('check', 'check-build'):
        check_service(for_build=action == 'check-build')
    elif action == 'status':
        return systemctl('status', '--no-pager', NAME).returncode
    else:
        with deployment_gate():
            systemctl('stop', NAME, check=True)
        print('Idle motion service stopped. Enabled at next boot; scripts/internal/motion/deploy_bhuman_motion.sh starts it again.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f'Motion deployment: {error}', file=sys.stderr)
        sys.exit(1)
