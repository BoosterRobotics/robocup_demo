#!/usr/bin/env python3
"""Check a Git checkout without loading ROS, starting hardware or downloading files."""

import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

import yaml

from install_deps import ROOT, digest

SOURCE = {
    ".bash", ".c", ".cc", ".cmake", ".cpp", ".cu", ".cuh", ".h", ".hpp",
    ".msg", ".patch", ".py", ".service", ".sh", ".srv", ".xml", ".yaml", ".yml",
}
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
# Limit this check to common inline links, images and reference definitions.
LINK = re.compile(r"(?:\]\(\s*|^\s*\[[^\]]+\]:\s*)(?:<([^>]+)>|((?:[^\s()]|\([^()]*\))+))")
FENCE = re.compile(r"^\s*(```+|~~~+)")
INLINE_CODE = re.compile(r"(`+).*?\1")
PLACEHOLDER = re.compile(r"^(?:todo|fixme|tbd|unknown|noassertion|n/a|placeholder)\b", re.I)
# These upstream declarations still need confirmation from the rights holders.
PENDING_LICENSES = {
    Path("src/booster_msgs/package.xml"),
    Path("src/booster_ros2_interface/package.xml"),
}
POINTER = re.compile(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n")


def git(*args, data=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, input=data)


def checkout_files():
    """Include new worktree files and skip intentional, unstaged deletions."""
    names = git("ls-files", "-co", "--exclude-standard", "-z").split(b"\0")
    return {Path(os.fsdecode(name)) for name in names if name and os.path.lexists(ROOT / os.fsdecode(name))}


def in_checkout(path, files):
    """A directory is portable only if at least one file in it ships with the checkout."""
    return path in files or any(path in file.parents for file in files)


def is_vendored(path):
    return not {"thirdparty", "third_party", "vendor"}.isdisjoint(path.parts[:-1])


def check_links(path, text, files):
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        if fence:
            marker = line.strip()
            if len(marker) >= len(fence) and not marker.strip(fence[0]):
                fence = None
            continue
        opening = FENCE.match(line)
        if opening:
            fence = opening[1]
            continue
        line = INLINE_CODE.sub("", line)
        for match in LINK.finditer(line):
            if match[0].startswith("](") and "[" not in line[:match.start()]:
                continue
            href = match[1] or match[2]
            target = urlsplit(href)
            if target.scheme or target.netloc or not target.path:
                continue
            # GitHub interprets paths beginning with a slash from the repository root.
            name = unquote(target.path)
            local = name.lstrip("/") if name.startswith("/") else path.parent / name
            local = Path(os.path.normpath(local))
            if not in_checkout(local, files):
                yield f"{path}:{number}: broken relative link to {href}"


def check_package(path, package, files, strict_licenses):
    licenses = package.findall("license")
    if not licenses:
        yield f"{path}: missing <license> declaration"
    for entry in licenses:
        name = (entry.text or "").strip()
        if not name or PLACEHOLDER.match(name):
            message = f"{path}: unresolved license declaration {name!r}"
            if not strict_licenses and path in PENDING_LICENSES and name == "TODO: License declaration":
                print(f"Warning: {message}", file=sys.stderr)
            else:
                yield message
        if "file" in entry.attrib:
            source = Path(os.path.normpath(path.parent / entry.attrib["file"]))
            if source not in files:
                yield f"{path}: missing license file {source}"


def check_source(path, files, strict_licenses=False):
    if is_vendored(path):
        return
    file = ROOT / path
    if file.is_symlink():
        try:
            target = file.resolve(strict=True)
        except (OSError, RuntimeError):
            yield f"{path}: broken symlink"
            return
        if not target.is_relative_to(ROOT) or not in_checkout(target.relative_to(ROOT), files):
            yield f"{path}: missing or external symlink target"
        return
    suffix = path.suffix
    license_file = path.name == "LICENSE" or path.name.startswith("LICENSE.")
    if not license_file and suffix not in SOURCE | {".md", ".json"} and path.name not in {"CMakeLists.txt", "k1-motion"}:
        return
    try:
        text = file.read_text(encoding="utf-8")
        if license_file:
            if not text.strip() or PLACEHOLDER.match(text.strip().lstrip("# ")):
                yield f"{path}: empty or placeholder license file"
            return
        if suffix == ".md":
            yield from check_links(path, text, files)
            return
        if suffix == ".json":
            json.loads(text)
            return
        match = HAN.search(text)
        if match:
            line = text.count("\n", 0, match.start()) + 1
            yield f"{path}:{line}: use English for source comments and program output"
        if suffix in {".sh", ".bash"}:
            result = subprocess.run(["bash", "-n", file], capture_output=True, text=True)
            if result.returncode:
                yield f"{path}: {result.stderr.strip()}"
        elif suffix == ".py" or path.name == "k1-motion":
            ast.parse(text, filename=str(path))
        elif suffix == ".xml":
            tree = ElementTree.fromstring(text)
            if path.name == "package.xml":
                yield from check_package(path, tree, files, strict_licenses)
        elif suffix in {".yaml", ".yml"}:
            list(yaml.safe_load_all(text))
    except (OSError, SyntaxError, ValueError, ElementTree.ParseError, yaml.YAMLError) as exc:
        yield f"{path}: {exc}"


def lfs_files(files):
    names = b"".join(os.fsencode(path) + b"\0" for path in sorted(files))
    attrs = git("check-attr", "-z", "--stdin", "filter", data=names).split(b"\0")
    # Git returns NUL-separated triples of path, attribute name and value.
    return {Path(os.fsdecode(path)) for path, value in zip(attrs[::3], attrs[2::3]) if value == b"lfs"}


def indexed_pointer(oid):
    """Read only small Git objects to avoid loading entire models into memory."""
    if int(git("cat-file", "-s", oid)) > 1024:
        return None
    return POINTER.fullmatch(git("cat-file", "blob", oid))


def check_assets(files, require_assets, index):
    manifest = json.loads((ROOT / "deps/manifest.json").read_text())
    pins = {Path(path): sha for path, sha in manifest["assets"].items()}
    sizes = {}
    for bundle in manifest["bundles"].values():
        path = Path(bundle["file"])
        pins[path] = bundle["sha256"]
        sizes[path] = bundle["size"]

    models = Path("src/bhuman_motion/models")
    motion = json.loads((ROOT / models / "sha256.json").read_text())
    if {models / name: sha for name, sha in motion.items()} != {
        path: sha for path, sha in pins.items() if path.parent == models
    }:
        yield "Motion model checksums differ between sha256.json and deps/manifest.json"

    if "scripts/x5/update_x5" not in manifest["tools"]:
        yield "scripts/x5/update_x5: missing checksum in deps/manifest.json"
    for name, sha in manifest["tools"].items():
        path = Path(name)
        if path not in files or (ROOT / path).is_symlink() or digest(ROOT / path) != sha:
            yield f"{path}: missing or incorrect SHA-256"

    assets = lfs_files(files | index.keys())
    for path in sorted(pins.keys() - assets):
        yield f"{path}: pinned dependency is missing or lacks the LFS attribute"
    for path in sorted(files - pins.keys()):
        if path.suffix in {".onnx", ".engine"} and not is_vendored(path):
            yield f"{path}: track the model with Git LFS and add its checksum to deps/manifest.json"
    pointers = 0
    for path in sorted(assets):
        file = ROOT / path
        if path not in files or file.is_symlink() or not file.is_file():
            yield f"{path}: missing LFS file or unexpected symlink"
            continue
        size = file.stat().st_size
        if size == 0:
            yield f"{path}: empty LFS file"
            continue
        header = file.read_bytes() if size <= 1024 else b""
        is_pointer = header.startswith(b"version https://git-lfs.github.com/")
        if is_pointer:
            pointer = POINTER.fullmatch(header)
            if not pointer or int(pointer[2]) == 0:
                yield f"{path}: malformed LFS pointer"
                continue
            sha, size = pointer[1].decode(), int(pointer[2])
            pointers += 1
            if require_assets:
                yield f"{path}: LFS content required, found a pointer"
        else:
            sha = digest(file)
        if path in pins and sha != pins[path]:
            yield f"{path}: SHA-256 differs from deps/manifest.json"
        if path in sizes and size != sizes[path]:
            yield f"{path}: size differs from deps/manifest.json"
        # Test images have no separate manifest. A local
        # edit is fine during development but must be reviewed before release.
        if path in index:
            pointer = indexed_pointer(index[path])
            if not pointer:
                yield f"{path}: expected a Git LFS pointer in the index"
            elif sha != pointer[1].decode() or size != int(pointer[2]):
                message = f"{path}: content differs from the indexed LFS pointer. Review changes before staging."
                if require_assets or is_pointer:
                    yield message
                else:
                    print(f"Warning: {message}", file=sys.stderr)
    print(f"Checked {len(assets)} LFS paths ({pointers} pointers).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-assets", action="store_true",
                        help="Require downloaded LFS content matching the Git index")
    parser.add_argument("--strict-licenses", action="store_true",
                        help="Fail on the two pending upstream ROS license declarations as well")
    args = parser.parse_args()
    files = checkout_files()
    errors = [error for path in sorted(files) for error in check_source(path, files, args.strict_licenses)]
    if Path("LICENSE") not in files or not (ROOT / "LICENSE").is_file():
        errors.append("LICENSE: missing repository license")
    index = {}
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, oid, stage = metadata.split()
        path = Path(os.fsdecode(name))
        if mode == b"160000":
            errors.append(f"{path}: unexpected Git submodule. Keep external dependencies outside this checkout.")
        if stage != b"0":
            errors.append(f"{path}: unresolved Git conflict")
        index[path] = oid.decode()
    try:
        errors.extend(check_assets(files, args.require_assets, index))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError) as exc:
        errors.append(f"Cannot verify dependency metadata: {exc}")
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        return 1
    print(f"Repository checks passed for {len(files)} files.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Cannot inspect Git checkout: {exc}")
