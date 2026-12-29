"""Identify the local session directories created by the vision node."""

from datetime import datetime
from pathlib import Path

LOG_ROOT = Path.home() / 'Workspace' / 'vision_log'
SESSION_FORMAT = '%Y-%m-%d-%H-%M-%S'


def sessions(root: Path) -> list[Path]:
    """Return timestamped, non-symlink directories from oldest to newest."""
    if root.is_symlink() or not root.is_dir():
        raise NotADirectoryError(f'Expected a vision log directory at {root}')

    found = []
    for path in root.iterdir():
        if path.is_symlink() or not path.is_dir():
            continue
        try:
            start = datetime.strptime(path.name, SESSION_FORMAT)
        except ValueError:
            continue
        # strptime accepts unpadded numbers. Require the logger's exact format.
        if start.strftime(SESSION_FORMAT) == path.name:
            found.append(path)
    return sorted(found)
