"""Keep the optional Booster topic video service out of live TCP camera mode."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


SERVICE = 'ros.booster.video_stream'


def bdb(executable, action):
    result = subprocess.run([executable, 'service', action, SERVICE, '--json'],
                            capture_output=True, text=True, timeout=12)
    raw = result.stdout.strip() or result.stderr.strip()
    try:
        reply = json.loads(raw)
    except ValueError:
        raise RuntimeError(f'bdb {action} {SERVICE}: {raw or "empty reply"}') from None
    if action == 'status' and reply.get('error') == f'Service "{SERVICE}" not found':
        return None  # Optional on other firmware.
    if result.returncode or reply.get('name') != SERVICE or not reply.get('status'):
        raise RuntimeError(f'bdb {action} {SERVICE}: {raw}')
    return reply


def reconcile(mode, marker, call):
    if mode == 'topic' and not marker.exists():
        return
    state = call('status')
    if state is None:
        return
    if mode == 'tcp':
        previously_running = True
        # On this firmware a topic timeout exits with code 0; even the supervisor
        # briefly says OFFLINE between attempts. Observe a relaunch before
        # claiming a service that an operator may already have stopped.
        if state['status'] == 'OFFLINE' and not state.get('pid'):
            if state.get('exit_code') != 0:
                return
            for _ in range(8):
                time.sleep(.5)
                state = call('status')
                if state is None:
                    return
                if state['status'] != 'OFFLINE' or state.get('pid'):
                    break
            else:
                previously_running = False
        # Record responsibility before the RPC so an interruption can be recovered.
        if previously_running:
            marker.touch()
        reply = call('kill')
        if reply['status'] != 'OFFLINE' or reply.get('pid'):
            raise RuntimeError(f'{SERVICE} did not stop: {reply}')
        print(f'Stopped {SERVICE} for TCP camera mode.')
    else:
        if state['status'] != 'ONLINE' or not state.get('pid'):
            reply = call('boot')
            if reply['status'] != 'ONLINE':
                raise RuntimeError(f'{SERVICE} did not start: {reply}')
        marker.unlink()
        print(f'Restored {SERVICE} for topic camera mode.')


def main(mode, executable):
    if mode not in ('tcp', 'topic'):
        raise ValueError('Expected tcp or topic')
    directory = Path(os.environ.get('XDG_STATE_HOME') or Path.home()/'.local/state') / 'robocup_demo/camera'
    # A previous boot cannot claim ownership of a service on this boot.
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    marker = directory / f'video-paused-{boot}'
    if not Path(executable).exists():
        if marker.exists():
            raise RuntimeError(f'{executable} missing; cannot manage {SERVICE}')
        return
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'video-service.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reconcile(mode, marker, lambda action: bdb(executable, action))


if __name__ == '__main__':
    try:
        main(*sys.argv[1:])
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        sys.exit(f'Camera video service: {error}')
