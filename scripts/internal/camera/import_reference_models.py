#!/usr/bin/env python3
"""Verify the pinned LFS objects before copying them into the ROS package."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def import_models(source, destination):
    manifest = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "src/framework/perception/k1_reference_vision/MODELS.json"
        ).read_text()
    )
    verified = []
    for name, expected in manifest["files"].items():
        file = source / name
        if not file.is_file():
            raise ValueError(f"Missing reference model: {file}")
        if file.stat().st_size != expected["size"]:
            raise ValueError(f"Invalid size or LFS pointer: {file}")
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {file}")
        verified.append(file)
    target = destination
    target.mkdir(parents=True, exist_ok=True)
    for file in verified:
        if file.resolve() != (target / file.name).resolve():
            shutil.copy2(file, target / file.name)
        print(f"Verified and imported: {target / file.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Reference src/vision/model directory"
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "src/framework/perception/vision/models",
    )
    args = parser.parse_args()
    import_models(args.source, args.destination)


if __name__ == "__main__":
    main()
