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

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / '.local/share/robocup_demo/motion'
UNIT = Path.home() / '.config/systemd/user/robocup-bhuman-motion.service'
NAME = UNIT.name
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
            raise RuntimeError('Motion owns the robot: deployment/stop refused. Safely switch the robot '
                               'to factory damping first, then retry. No controller was restarted.') from error
        yield


def installed_prefix():
    # Support both ordinary and --merge-install layouts without importing ROS.
    for prefix in (ROOT / 'install/bhuman_motion', ROOT / 'install'):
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
               '--sensor-gap-log', ROOT / 'sensor_gaps.jsonl',
               '--strategy-run-dir', ROOT / '.runtime']
    profile = current / 'fastdds.xml'
    environment = f'Environment={quote_unit("FASTRTPS_DEFAULT_PROFILES_FILE=" + str(profile))}\n' if profile.exists() else ''
    return ('[Unit]\nDescription=RoboCup K1 BHuman motion (independent of brain)\n'
            'After=network.target\n\n[Service]\nType=simple\n'
            f'ExecStart={" ".join(map(quote_unit, command))}\n' + environment +
            f'StandardOutput=append:{str(ROOT / "motion.log").replace("%", "%%")}\nStandardError=inherit\n'
            'Restart=on-failure\nRestartSec=3\nKillSignal=SIGINT\nTimeoutStopSec=10\n'
            'SendSIGKILL=no\nUMask=0027\n\n[Install]\nWantedBy=default.target\n')


def atomic_link(target):
    temporary = DATA / ('current-' + uuid.uuid4().hex)
    temporary.symlink_to(target)
    temporary.replace(DATA / 'current')


def load_record(release):
    manifest = release / 'deployment.json'
    try:
        record = json.loads(manifest.read_text())
        if not (isinstance(record, dict) and isinstance(record.get('workspace'), str)
                and isinstance(record.get('domain'), int) and isinstance(record.get('signature'), dict)):
            raise ValueError('missing workspace, domain or build signature')
    except (OSError, ValueError) as error:
        raise RuntimeError(f'Invalid motion deployment manifest {manifest}: {error}') from error
    return record


def validate_rollback(release):
    record = load_record(release)
    runner = release / 'lib/bhuman_motion/bhuman_motion_runner'
    config = release / 'share/bhuman_motion/config/k1.yaml'
    if not runner.is_file() or not runner.stat().st_size or not os.access(runner, os.X_OK):
        raise RuntimeError(f'Missing, empty or non-executable rollback runner: {runner}')
    actual = signature(release)
    expected = record.get('release_signature')
    if expected is None:
        # Legacy manifests hashed the install tree BEFORE the domain rewrite.
        # Reconstruct that one expected file only from a matching source digest.
        expected = record['signature'].copy()
        key = str(config.relative_to(release))
        workspace = Path(record['workspace']) / 'install'
        for prefix in (workspace / 'bhuman_motion', workspace):
            original = prefix / key
            if original.is_file() and digest(original) == expected.get(key):
                content = yaml.safe_load(original.read_text())
                content['domain_id'] = record['domain']
                expected[key] = hashlib.sha256(yaml.safe_dump(content, sort_keys=False).encode()).hexdigest()
                break
    if actual != expected:
        raise RuntimeError(f'Rollback snapshot checksum mismatch: {release}')
    subprocess.run([str(runner), '--check', '--config', str(config), '--models',
                    str(release / 'share/bhuman_motion/models')], check=True)


def start_candidate():
    # Old unit has already stopped under the deployment gate. Clear its failure
    # history before start, never after: a real restart must remain visible.
    def restarts():
        return int(systemctl('show', NAME, '-p', 'NRestarts', '--value',
                             capture_output=True, text=True, check=True).stdout.strip())
    if restarts() or systemctl('is-failed', '--quiet', NAME).returncode == 0:
        systemctl('reset-failed', NAME, check=True)
    if restarts():
        raise RuntimeError('Cannot clear old motion restart count before deployment')
    systemctl('start', NAME, check=True)
    time.sleep(2)
    check_service(announce=False)
    if restarts():
        raise RuntimeError(f'Motion service restarted during deployment; inspect {ROOT / "motion.log"}')


def check_service(announce=True):
    current = DATA / 'current'
    record = load_record(current)
    if record['workspace'] != str(ROOT):
        raise RuntimeError(f'The motion service belongs to {record["workspace"]}; deploy this checkout first')
    if record['signature'] != signature(installed_prefix()):
        raise RuntimeError('Installed build differs from the running motion deployment. Run scripts/deploy_motion.sh')
    physics = 'share/bhuman_motion/config/ball_physics.yaml'
    if not (current / physics).is_file() or digest(current / physics) != record['signature'].get(physics):
        raise RuntimeError('Motion snapshot has missing or stale ball_physics.yaml. Run scripts/deploy_motion.sh')
    if int(os.environ.get('ROS_DOMAIN_ID', record['domain'])) != record['domain']:
        raise RuntimeError('ROS_DOMAIN_ID differs from the deployed motion domain; rebuild/deploy using the same domain')
    if systemctl('is-active', '--quiet', NAME).returncode:
        raise RuntimeError(f'Motion service is not active. Run scripts/deploy_motion.sh; log: {ROOT / "motion.log"}')
    if announce:
        print(f'Motion service active: {current.resolve()}, DDS domain {record["domain"]}')


def deploy():
    if platform.machine() not in ('aarch64', 'arm64') or os.getuid() == 0:
        raise RuntimeError('Deploy as the ordinary K1 user on aarch64; use build.sh --no-deploy-motion for build only')
    prefix = installed_prefix()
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
            'release_signature': signature(release),
        }, indent=2) + '\n')
        previous = (DATA / 'current').resolve() if (DATA / 'current').is_symlink() else None
        old_unit = UNIT.read_text() if UNIT.exists() else None
        UNIT.parent.mkdir(parents=True, exist_ok=True)
        if old_unit:
            systemctl('stop', NAME, check=True)
        try:
            atomic_link(release)
            UNIT.write_text(unit_text())
            subprocess.run(['systemd-analyze', '--user', 'verify', str(UNIT)], check=True)
            systemctl('daemon-reload', check=True)
            systemctl('enable', NAME, check=True)
            start_candidate()
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            systemctl('stop', NAME, check=True)
            if previous and old_unit:
                try:
                    validate_rollback(previous)
                except (OSError, RuntimeError, ValueError, TypeError, yaml.YAMLError,
                        subprocess.CalledProcessError) as rollback_error:
                    systemctl('disable', NAME, check=True)
                    raise RuntimeError(f'{error}; rollback refused: {rollback_error}. '
                                       'Motion is stopped and disabled; redeploy after repair.') from error
                atomic_link(previous)
                UNIT.write_text(old_unit)
                systemctl('daemon-reload', check=True)
                systemctl('reset-failed', NAME)
                systemctl('start', NAME, check=True)
            else:
                systemctl('disable', NAME)
                UNIT.unlink(missing_ok=True)
                (DATA / 'current').unlink(missing_ok=True)
                systemctl('daemon-reload')
            raise
    print(f'Motion log: {ROOT / "motion.log"}')
    print(f'Control loop log: {ROOT / "motion_loop_gaps.jsonl"}; sensor gaps: {ROOT / "sensor_gaps.jsonl"}')
    print('Motion deployed and enabled at boot. Stand still in factory Walk, then run ./scripts/start.sh (includes Custom takeover).')
    print('Manual walking only: ./scripts/change_custom.sh. LT+A: localization; LT+B: strategy; LT+X: manual.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='deploy', choices=('deploy', 'check', 'status', 'stop'))
    action = parser.parse_args().action
    if action == 'deploy':
        deploy()
    elif action == 'check':
        check_service()
    elif action == 'status':
        return systemctl('status', '--no-pager', NAME).returncode
    else:
        with deployment_gate():
            systemctl('stop', NAME, check=True)
        print('Idle motion service stopped. Enabled at next boot; deploy_motion.sh starts it again.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f'Motion deployment: {error}', file=sys.stderr)
        sys.exit(1)
