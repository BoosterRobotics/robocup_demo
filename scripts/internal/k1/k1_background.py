"""Detach the match scope and report only this run's readiness to the caller."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def start(command):
    with tempfile.TemporaryDirectory(dir=os.environ['XDG_RUNTIME_DIR']) as folder:
        ready = Path(folder)
        with open('demo.log', 'a') as log:
            print(time.strftime('\n--- K1 match %Y-%m-%d %H:%M:%S ---'), file=log, flush=True)
            process = subprocess.Popen(
                command, start_new_session=True, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, pass_fds=(8, 9),
                env=dict(os.environ, SOCCER_READY_DIR=folder))
        # The scope holds fd 9 for its lifetime and closes fd 8 once registered.
        os.close(8)
        os.close(9)
        try:
            deadline = time.monotonic() + 55
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError('Match exited during startup')
                if (ready / 'strategy').exists() and (ready / 'vision').exists():
                    print('Custom ready. Strategy running and vision frames received. '
                          'To stop, press LT+Y to return to manual control, then run ./scripts/stop.sh.')
                    return
                time.sleep(.2)
            raise RuntimeError('Timed out waiting for strategy and vision frames')
        except BaseException:
            # Never stop a newer launch that replaced this one.
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
            raise


if __name__ == '__main__':
    try:
        start(sys.argv[1:])
    except (OSError, RuntimeError, KeyboardInterrupt) as exc:
        sys.exit(f'{exc or "Interrupted"}. Check demo.log, brain.log, vision.log and vision_bridge.log.')
