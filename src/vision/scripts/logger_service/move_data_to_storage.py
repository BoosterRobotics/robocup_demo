"""Archive complete vision frames, preserving local recordings by default."""

import argparse
from datetime import datetime
from decimal import Decimal
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import uuid

from log_sessions import LOG_ROOT, SESSION_FORMAT, sessions

DEFAULT_TARGET = Path('/mnt/vision_data')
COLOR_NAME = re.compile(r'color_([0-9]+\.[0-9]+)\.jpg')


def verify(source: Path, target: Path) -> None:
    """Compare the complete byte streams, including any trailing bytes."""
    if target.is_symlink() or not target.is_file():
        raise OSError(f'Expected a regular archive file at {target}')
    with source.open('rb') as original, target.open('rb') as archived:
        while True:
            block = original.read(1024 * 1024)
            if archived.read(1024 * 1024) != block:
                raise OSError(f'Contents differ for {source} and {target}')
            if not block:
                return


def copy_verified(source: Path, target: Path) -> None:
    """Publish a verified file atomically without replacing existing data."""
    if target.exists() or target.is_symlink():
        verify(source, target)
        return

    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.archive-') as staged:
        with source.open('rb') as original:
            shutil.copyfileobj(original, staged)
        staged.flush()
        os.fsync(staged.fileno())
        verify(source, Path(staged.name))
        # link fails if another writer claimed the name during the copy.
        os.link(staged.name, target)


def archive_session(session: Path, target: Path, *, simulation: bool,
                    rgb_only: bool, remove_source: bool) -> tuple[int, int]:
    """Return counts of archived and incomplete frames in one session."""
    offset = 0
    if simulation:
        offset = int(datetime.strptime(session.name, SESSION_FORMAT).timestamp())
    archived = incomplete = 0
    for color in session.glob('color_*.jpg'):
        match = COLOR_NAME.fullmatch(color.name)
        if not match:
            continue
        stamp = match.group(1)
        output_stamp = str(Decimal(stamp) + offset) if simulation else stamp
        names = ['color_{}.jpg', 'pose_{}.yaml']
        if not rgb_only:
            names.append('depth_{}.png')
        files = [(session / name.format(stamp), target / name.format(output_stamp))
                 for name in names]
        if any(src.is_symlink() or not src.is_file() or not src.stat().st_size
               for src, _ in files):
            incomplete += 1
            continue

        for src, dst in files:
            copy_verified(src, dst)
        if remove_source:
            # Verify the entire frame again before removing its first input.
            for src, dst in files:
                verify(src, dst)
            for src, _ in files:
                src.unlink()
        archived += 1
    return archived, incomplete


def scan(args, device: str, completed: dict) -> bool:
    """Scan once, caching complete sessions only for the same archive directory."""
    root = args.source_directory
    target = args.target_directory
    if target.is_symlink() or not target.is_dir():
        raise NotADirectoryError(f'Expected an existing archive directory at {target}')
    if args.require_mount and not target.is_mount():
        raise OSError(f'The archive is not mounted at {target}')
    if root.resolve().is_relative_to(target.resolve()) or target.resolve().is_relative_to(root.resolve()):
        raise OSError('Source and target directories must be separate trees')

    recordings = sessions(root)
    # A live logger writes the files in a frame independently. Keep the newest
    # session out of the background service and all destructive operations.
    if args.watch or args.remove_source:
        recordings = recordings[:-1]
    if args.watch:
        for stale in completed.keys() - set(recordings):
            del completed[stale]
    success = True
    for session in recordings:
        if session.name < '2023-01-01':
            continue
        try:
            archive = target / device / session.name[:10]
            if archive.parent.is_symlink() or archive.is_symlink():
                raise OSError(f'Refusing to follow a symbolic link to {archive}')
            archive.mkdir(parents=True, exist_ok=True)
            if args.watch:
                source = session.stat()
                destination = archive.stat()
                # A replacement drive can be mounted at the same path.
                signature = (source.st_dev, source.st_ino, source.st_mtime_ns,
                             destination.st_dev, destination.st_ino)
                if completed.get(session) == signature:
                    continue
                completed.pop(session, None)
            count, skipped = archive_session(
                session, archive, simulation=args.simulation, rgb_only=args.rgb_only,
                remove_source=args.remove_source,
            )
            print(f'{session.name}: {count} archived, {skipped} incomplete', flush=True)
            # Filling a zero-byte file in place leaves its directory mtime
            # unchanged. Retry incomplete frames on the next scan.
            if args.watch and not skipped:
                completed[session] = signature
        except OSError as error:
            print(f'Archive error in {session}: {error}', file=sys.stderr)
            success = False
    return success


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-directory', type=Path, default=LOG_ROOT,
                        help=f'Vision session root (default: {LOG_ROOT})')
    parser.add_argument('--target-directory', type=Path, default=DEFAULT_TARGET,
                        help=f'Existing archive root (default: {DEFAULT_TARGET})')
    parser.add_argument('--require-mount', action='store_true',
                        help='Require the target directory to be a mount point')
    parser.add_argument('--simulation', action='store_true',
                        help='Add the local session start time to relative timestamps')
    parser.add_argument('--rgb-only', action='store_true',
                        help='Archive color and pose only, ignoring any depth files')
    parser.add_argument('--remove-source', action='store_true',
                        help='Remove verified source frames, always retaining the latest session')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--watch', action='store_true',
                      help='Scan every 10 seconds, skipping the newest session')
    mode.add_argument('--once', action='store_true', help='Scan once and exit (default)')
    args = parser.parse_args()

    device = uuid.getnode().to_bytes(6, 'big').hex(':')
    completed = {}
    while True:
        try:
            success = scan(args, device, completed)
        except OSError as error:
            print(f'Archive error: {error}', file=sys.stderr)
            success = False
        if not args.watch:
            return 0 if success else 1
        time.sleep(10)


if __name__ == '__main__':
    sys.exit(main())
