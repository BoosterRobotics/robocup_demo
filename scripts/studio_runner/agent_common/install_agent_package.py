#!/usr/bin/env python3
"""Safely install a ``.agent`` archive for container runners."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


AGENT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def member_destination(extract_root: Path, root_resolved: Path, name: str) -> Path:
    if "\x00" in name:
        raise ValueError("zip member contains a NUL byte")
    posix_path = PurePosixPath(name)
    if posix_path.is_absolute() or any(part == ".." for part in posix_path.parts):
        raise ValueError(f"unsafe zip member path: {name!r}")
    if not posix_path.parts:
        raise ValueError("empty zip member path")
    destination = extract_root.joinpath(*posix_path.parts)
    resolved_parent = destination.parent.resolve()
    if os.path.commonpath([root_resolved, resolved_parent]) != str(root_resolved):
        raise ValueError(f"zip member escapes extract root: {name!r}")
    return destination


def remove_existing(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def extract_archive_to(archive_path: Path, extract_root: Path) -> None:
    extract_root.mkdir(parents=True, exist_ok=False)
    root_resolved = extract_root.resolve()

    with zipfile.ZipFile(archive_path) as archive:
        members: list[tuple[zipfile.ZipInfo, Path, int, bool]] = []
        seen_destinations: set[Path] = set()
        for info in archive.infolist():
            destination = member_destination(extract_root, root_resolved, info.filename)
            mode = info.external_attr >> 16
            file_type = mode & 0o170000
            if file_type == stat.S_IFLNK:
                raise ValueError(
                    f"agent package symlinks are not supported: {info.filename!r}"
                )
            if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(f"unsupported zip member type for {info.filename!r}")
            if destination in seen_destinations:
                raise ValueError(f"duplicate zip member path: {info.filename!r}")
            seen_destinations.add(destination)
            is_directory = info.is_dir() or file_type == stat.S_IFDIR
            members.append((info, destination, mode, is_directory))

        directory_modes: list[tuple[Path, int]] = []
        for info, destination, mode, is_directory in members:
            if is_directory:
                destination.mkdir(parents=True, exist_ok=True)
                if mode:
                    directory_modes.append((destination, mode & 0o777))
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
            if mode:
                os.chmod(destination, mode & 0o777)

        # Apply restrictive directory modes after all children have been
        # created, otherwise a read-only directory can break later members.
        for destination, mode in sorted(
            directory_modes, key=lambda item: len(item[0].parts), reverse=True
        ):
            os.chmod(destination, mode)


def extract_agent_package(archive_path: Path, extract_root: Path, *, before_replace=None) -> None:
    """Extract completely before replacing an existing installed agent."""
    extract_root.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{extract_root.name}.install-", dir=extract_root.parent
        )
    )
    staging_dir.rmdir()
    backup_dir: Path | None = None
    installed = False

    try:
        extract_archive_to(archive_path, staging_dir)
        if before_replace is not None:
            before_replace()

        if extract_root.exists() or extract_root.is_symlink():
            backup_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{extract_root.name}.backup-", dir=extract_root.parent
                )
            )
            backup_dir.rmdir()
            extract_root.rename(backup_dir)

        try:
            staging_dir.rename(extract_root)
            installed = True
        except Exception:
            if backup_dir is not None and not extract_root.exists():
                backup_dir.rename(extract_root)
                backup_dir = None
            raise
    finally:
        if staging_dir.exists() or staging_dir.is_symlink():
            remove_existing(staging_dir)
        if installed and backup_dir is not None:
            remove_existing(backup_dir)


def agent_id_from_archive(archive_path: Path) -> str:
    with zipfile.ZipFile(archive_path) as archive:
        try:
            manifest = json.loads(archive.read("agent.json"))
        except KeyError as exc:
            raise ValueError("agent package is missing agent.json") from exc
    agent_id = manifest.get("id") if isinstance(manifest, dict) else None
    if (
        not isinstance(agent_id, str)
        or agent_id in {".", ".."}
        or not AGENT_ID_RE.fullmatch(agent_id)
    ):
        raise ValueError("agent.json has an invalid id")
    return agent_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("extract_dir", type=Path, nargs="?")
    parser.add_argument("--install-root", type=Path)
    args = parser.parse_args()
    if (args.extract_dir is None) == (args.install_root is None):
        parser.error("provide exactly one of extract_dir or --install-root")

    extract_dir = args.extract_dir
    if args.install_root is not None:
        extract_dir = args.install_root / agent_id_from_archive(args.archive)
    assert extract_dir is not None
    extract_agent_package(args.archive, extract_dir)
    print(f"installed_agent={extract_dir.name} extract_dir={extract_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
