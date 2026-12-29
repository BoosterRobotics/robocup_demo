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
    # Older K1 firmware only provides "bdb container". There is no optional
    # video service API; systemd receiver checks and the frame probe still run.
    if action == 'status' and result.returncode and raw.splitlines()[:1] == ['Unrecognized argument: service']:
        print('bdb service unavailable on this firmware; skipping optional video service.')
        return None
    try:
        reply = json.loads(raw)
    except ValueError:
        raise RuntimeError(f'bdb {action} {SERVICE}: {raw or "empty reply"}') from None
    if action == 'status' and reply.get('error') == f'Service "{SERVICE}" not found':
        return None  # Optional on other firmware.
    if result.returncode or reply.get('name') != SERVICE or not reply.get('status'):
        raise RuntimeError(f'bdb {action} {SERVICE}: {raw}')
    # K1 firmware with the container gateway nests both fields. During
    # TCP operation the unused topic subscriber exits successfully after
    # ten seconds and is relaunched; OFFLINE alone does not mean stopped.
    process = reply.get('process') or {}
    last = process.get('last_exit') or {}
    reply.setdefault('pid', process.get('running_pid'))
    reply.setdefault('exit_code', (last.get('result') or {}).get('code'))
    return reply


def reconcile(mode, marker, call):
    if mode == 'topic' and not marker.exists():
        return
    state = call('status')
    if state is None:
        return
    if mode == 'tcp':
        # On this firmware a topic timeout exits with code 0; even the supervisor
        # briefly says OFFLINE between attempts. Observe a relaunch before
        # claiming a service that an operator may already have stopped.
        if state['status'] == 'OFFLINE' and not state.get('pid'):
            if state.get('exit_code') != 0:
                return
            for _ in range(16):
                time.sleep(.5)
                state = call('status')
                if state is None:
                    return
                if state['status'] != 'OFFLINE' or state.get('pid'):
                    break
            else:
                return
        # Record responsibility before the RPC so an interruption can be recovered.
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
    directory = Path(os.environ.get('XDG_STATE_HOME') or Path.home()/'.local/state') / 'soccer-python/camera'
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
