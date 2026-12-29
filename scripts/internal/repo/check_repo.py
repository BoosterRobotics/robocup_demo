"""Offline source checks. No ROS, hardware or network access required."""

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .download_wheels import WHEELS
    from .repo_docs import check_links
else:  # python3 scripts/internal/repo/check_repo.py
    from download_wheels import WHEELS
    from repo_docs import check_links

ROOT = Path(__file__).resolve().parents[3]
K1_WHEELS = {f"deps/wheels/aarch64/{Path(url).name}": digest for url, digest in WHEELS.values()}
HAN = re.compile(r"[\u3400-\u9fff]")
LFS = b"version https://git-lfs.github.com/spec/v1"
NATIVE_VISION = Path("src/framework/perception/k1_reference_vision")
VISION_METADATA = {"README.md", "LICENSE.bhuman", "UPSTREAM.json", "MODELS.json"}
# Only the strings used by the Studio UI and accessibility API are localized.
# Do not exempt entire modules: logs and exceptions must still be in English.
LOCALIZED_UI = {
    "src/framework/agent.py": {
        "\u5b9a\u4f4d",
        "\u51c6\u5907",
        "\u6bd4\u8d5b",
        "\u505c\u6b62",
        "\u961f\u4f0d",
        "\u7403\u5458",
    },
    "scripts/internal/studio/activate_studio_5v5.py": {
        "\u4eff\u771f",
        "\u6a21\u62df\u5668",
        "\u673a\u5668\u4eba",
    },
    "scripts/internal/studio/record_studio.py": {"\u4eff\u771f"},
}
SOURCE_SUFFIXES = {
    ".py",
    ".sh",
    ".md",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".cpp",
    ".cc",
    ".cu",
    ".hpp",
    ".h",
    ".txt",
    ".action",
    ".msg",
    ".cfg",
    ".xml",
    ".cmake",
    ".service",
}
LOCAL = re.compile(
    r"(^|/)(config/local/|deps/wheels/|\.env(?:\.|$)|\.booster-studio/|id_(?:rsa|ed25519)$)"
    r"|\.(?:key|pem|p12|pfx|keystore|log|bag|rrd|db3|agent|whl|jsonl(?:\.gz)?)$",
    re.IGNORECASE,
)
# A narrow regression check, not a general secret scanner. Never print matched text.
PRIVATE = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
    r"|(?:^|\s)(?:export\s+)?(?:SSHPASS|X5_PASSWORD|AGENT_SIGN_KEYSTORE_PASSWD|SIGN_PASSWORD)"
    r"""=\s*['"]?(?:[^\s$'"]|\$\{[A-Z_]+:-[^\s}'"])"""
)


def git_files(*options):
    if not (ROOT / ".git").exists():
        raise ValueError("Use a Git checkout for repository checks. For an unpacked snapshot, run make demo.")
    output = subprocess.check_output(["git", "ls-files", "-z", *options], cwd=ROOT)
    return {ROOT / name for name in output.decode().split("\0") if name}


def check_text(path, text, public_paths):
    if PRIVATE.search(text):
        yield "possible embedded credential; review before publishing"
    if path.suffix == ".py":
        try:
            compile(text, str(path), "exec")
        except SyntaxError as exc:
            yield f"line {exc.lineno}: {exc.msg}"
            return
        allowed = LOCALIZED_UI.get(path.relative_to(ROOT).as_posix(), set())
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if not HAN.search(token.string):
                continue
            if token.type == tokenize.COMMENT:
                yield f"line {token.start[0]}: use English for comments"
            elif token.type == tokenize.STRING and any(
                word not in allowed for word in re.findall(r"[\u3400-\u9fff]+", token.string)
            ):
                yield f"line {token.start[0]}: use English for messages and docstrings"
    elif path.suffix == ".sh":
        result = subprocess.run(["bash", "-n", str(path)], capture_output=True)
        if result.returncode:
            yield "invalid Bash syntax; run bash -n on this file"
        if HAN.search(text):
            yield "use English for shell output and comments"
    elif path.suffix == ".md":
        yield from check_links(path, text, public_paths)
    elif path.suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            yield f"invalid JSON: {exc}"
    elif path.name == "agent.toml":
        # Shortcut translations are localized data, not operator diagnostics.
        if HAN.search(re.sub(r'\bzh\s*=\s*"[^"\n]*"', "", text)):
            yield "use English outside localized Agent labels"
    elif HAN.search(text):
        yield "use English for source comments and messages"


def check_source(files=None):
    # Include new files before the first commit, but never descend into ignored build directories.
    if files is None:
        files = git_files("--cached", "--others", "--exclude-standard")
    # Catch forced additions and newly ignored tracked files. Developer-specific
    # global excludes and .git/info/exclude must not change the release policy.
    ignored = git_files("--cached", "--ignored", "--exclude-per-directory=.gitignore")
    public_files = files - ignored
    public_paths = public_files | {
        ROOT / parent for path in public_files for parent in path.relative_to(ROOT).parents
    }

    seen = {}
    for path in sorted(files):
        name = path.relative_to(ROOT).as_posix()
        key = name.casefold()
        if key in seen:
            yield f"{name}: case-insensitive path collision with {seen[key]}"
        seen[key] = name
        if path in ignored or (
            LOCAL.search(name)
            and name not in {".env.example", "config/local/player.json", "config/local/camera.json"}
            and name not in K1_WHEELS
        ):
            yield f"{name}: keep local data out of the release"
            continue
        if path.resolve() != path:
            yield f"{name}: symlinks are not supported in release paths"
            continue
        if not path.is_file():
            yield f"{name}: missing from working tree"
            continue
        if "thirdparty" in path.relative_to(ROOT).parts:
            continue
        if path.suffix not in SOURCE_SUFFIXES and path.name != "Makefile":
            continue
        text = path.read_text(encoding="utf-8")
        if path.stat().st_mode & 0o111 and not text.startswith("#!"):
            yield f"{name}: executable file needs a shebang"
        if re.search(r"^(?:<{7} |>{7} |={7}$)", text, re.MULTILINE):
            yield f"{name}: unresolved merge marker"
        for issue in check_text(path, text, public_paths):
            yield f"{name}: {issue}"


def check_assets(root):
    manifest = json.loads((root / "deps/assets.json").read_text())
    for name, digest in K1_WHEELS.items():
        if manifest.get(name) != digest:
            yield f"{name}: inconsistent wheel manifest"
    motion = "motion/bhuman_motion/models"
    vision = "src/framework/perception"
    for name, digest in json.loads((root / motion / "sha256.json").read_text()).items():
        if manifest.get(f"{motion}/{name}") != digest:
            yield f"{name}: inconsistent motion manifest"
    specs = json.loads((root / vision / "k1_reference_vision/MODELS.json").read_text())
    for name, spec in specs["files"].items():
        if manifest.get(f"{vision}/vision/models/{name}") != spec["sha256"]:
            yield f"{name}: inconsistent vision manifest"
    for name, expected in manifest.items():
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            yield f"{name}: invalid SHA-256 in deps/assets.json"
            continue
        path = root / name
        if not path.resolve().is_relative_to(root) or not path.is_file():
            yield f"{name}: missing"
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            if stream.read(len(LFS)) == LFS:
                yield f"{name}: LFS pointer; run git lfs pull"
                continue
            stream.seek(0)
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            yield f"{name}: SHA-256 mismatch"


def source_selection(files):
    """Drop external payloads even when only their Git LFS pointers are present."""
    assets = json.loads((ROOT / "deps/assets.json").read_text())
    selected = set()
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        if name in assets or name == "SOURCE_ONLY.md":
            continue
        if name.startswith(("scripts/studio_runner/", "res/")) and name != "scripts/studio_runner/README.md":
            continue
        # The original package declares BSD without identifying the variant.
        # Keep the provenance, not a guessed license or a partial ROS package.
        if path.is_relative_to(ROOT / NATIVE_VISION) and (
            path.parent != ROOT / NATIVE_VISION or path.name not in VISION_METADATA
        ):
            continue
        selected.add(path)
    return selected


def check_source_payload(snapshot):
    """Fail closed on unlisted binary payloads, including new LFS pointers."""
    for path in sorted(snapshot.rglob("*")):
        if not path.is_file():
            continue
        name = path.relative_to(snapshot).as_posix()
        content = path.read_bytes()
        if content.startswith(LFS):
            yield f"{name}: unexpected Git LFS pointer in source-only export"
        elif b"\0" in content:
            yield f"{name}: unexpected binary in source-only export"
        else:
            try:
                content.decode("utf-8")
            except UnicodeDecodeError:
                yield f"{name}: not UTF-8 text in source-only export"


def export_source(destination, *, source_only=False):
    """Copy the reviewed file set without development history or local data."""
    destination = destination.expanduser().absolute()
    if destination.resolve().is_relative_to(ROOT) or destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new directory outside the checkout")
    if subprocess.run(["git", "diff", "--quiet", "--"], cwd=ROOT).returncode:
        raise ValueError("Review and stage tracked changes before exporting")

    files = git_files("--cached")
    if source_only:
        files = source_selection(files)
    errors = list(check_source(files))
    if errors:
        return errors
    # Copy the actual files, not Git blobs (which may be LFS pointers). Keep
    # incomplete exports out of the requested location if verification fails.
    with TemporaryDirectory(dir=destination.parent) as directory:
        snapshot = Path(directory).resolve() / "source"
        for path in sorted(files):
            if path.resolve() != path:
                raise ValueError(f"Cannot export a symlink: {path.relative_to(ROOT)}")
            target = snapshot / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, target)
        if source_only:
            errors = list(check_source_payload(snapshot))
            (snapshot / "SOURCE_ONLY.md").write_text(
                "# Source-only distribution\n\n"
                "Run `make demo` from this directory with Python 3.10 and GNU Make. "
                "No models, network, ROS installation or robot are required.\n\n"
                "This copy omits the binaries in [deps/assets.json](deps/assets.json), "
                "the [native K1 vision package](src/framework/perception/k1_reference_vision/README.md), "
                "Agent artwork (`res/*.png`) and the bundled Studio runner (`scripts/studio_runner/`). "
                "Git LFS cannot restore files excluded from this distribution. "
                "Use separately authorized copies for the relevant hardware or simulator workflow. "
                "See [setup](README.md) and [third-party terms](docs/THIRD_PARTY.md).\n",
                encoding="utf-8",
            )
        else:
            errors = list(check_assets(snapshot))
        if not errors:
            snapshot.rename(destination)
        return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", action="store_true", help="Also verify the full binary asset manifest")
    parser.add_argument(
        "--export",
        type=Path,
        metavar="DIR",
        help="Check and export tracked sources and verified assets to a new external directory",
    )
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="With --export, omit binaries, K1 vision implementation, artwork and Studio runner",
    )
    args = parser.parse_args()
    if args.source_only and (not args.export or args.assets):
        parser.error("--source-only requires --export and cannot be combined with --assets")
    try:
        if args.export:
            errors = export_source(args.export, source_only=args.source_only)
        else:
            errors = list(check_source())
            if args.assets:
                errors.extend(check_assets(ROOT))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Repository check failed: {exc}\n")
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    verified = args.assets or (args.export and not args.source_only)
    print("Source checks passed." + (" Asset hashes verified." if verified else ""))
    if args.export:
        print(f"Local source snapshot: {args.export}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
