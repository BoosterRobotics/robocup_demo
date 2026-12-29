"""Preview deletion of older vision sessions when the log disk is nearly full."""

import argparse
from pathlib import Path
import shutil
import sys
import time

from log_sessions import LOG_ROOT, sessions


def disk_usage_percent(root: Path) -> float:
    usage = shutil.disk_usage(root)
    return 100 * usage.used / usage.total


def cleanup(root: Path, *, apply: bool) -> None:
    recordings = sessions(root)
    used = disk_usage_percent(root)
    print(f'Disk usage at {root}: {used:.1f}%', flush=True)
    if used <= 85:
        return

    # A preview lists all eligible sessions. Only an actual removal reveals
    # how many blocks the filesystem can reclaim.
    for session in recordings[:-1]:
        if not apply:
            print(f'Eligible for deletion: {session}')
        elif disk_usage_percent(root) <= 25:
            break
        elif not session.is_symlink() and not session.is_mount():
            print(f'Deleting old vision session: {session}', flush=True)
            shutil.rmtree(session)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-directory', type=Path, default=LOG_ROOT,
                        help=f'Vision session root (default: {LOG_ROOT})')
    parser.add_argument('--apply', action='store_true',
                        help='Above 85%% usage, delete oldest sessions until usage is at most 25%%. '
                             'Always keep the newest session.')
    parser.add_argument('--watch', action='store_true',
                        help='Repeat every 30 minutes (default: scan once)')
    args = parser.parse_args()
    while True:
        try:
            cleanup(args.source_directory, apply=args.apply)
        except OSError as error:
            print(f'Cleanup error: {error}', file=sys.stderr)
            if not args.watch:
                return 1
        if not args.watch:
            return 0
        time.sleep(1800)


if __name__ == '__main__':
    sys.exit(main())
