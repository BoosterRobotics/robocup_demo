"""Install the 5v5 camera and clock patches used by Studio and the host power service."""

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


STUDIO = Path(__file__).resolve().parent
PATCHES_DIR = STUDIO.parents[1] / "patches"
TEMPLATE = Path("/usr/share/booster-studio/resources/app/booster-native/statics/"
                "virtual-robot/robocup_sim_src")
PATCHES = ("camera_transport", "clock_transport")
PATCH = ["patch", "--batch", "--fuzz=0", "--no-backup-if-mismatch", "-p1"]


def patched_sources(template, stage):
    names = set()
    for patch in PATCHES:
        data = (PATCHES_DIR / f"studio_5v5_{patch}.patch").read_bytes()
        # Check each file independently. A previous installation may have
        # installed only some files, and two patches share app_in_container.py.
        for delta in re.split(rb"(?m)(?=^--- a/)", data):
            if not delta:
                continue
            name = re.search(rb"(?m)^\+\+\+ b/(\S+)$", delta)[1].decode()
            dest = stage / name
            if name not in names:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes((template / name).read_bytes())
                names.add(name)
            if subprocess.run(PATCH + ["--reverse", "--force", "--dry-run"], cwd=stage,
                              input=delta, stdout=subprocess.DEVNULL).returncode == 0:
                continue
            subprocess.run(PATCH + ["--forward"], cwd=stage, input=delta, check=True)
    for name in names:
        compile((stage / name).read_bytes(), name, "exec")
    return names


def source_revision(template, stage, names):
    # Studio compares the 16-digit version.lock before deciding to sync.
    # Include the upstream package in the local revision so an upstream update
    # with the same patched modules also triggers a fresh sync.
    manifest = (template / ".package-manifest.json").read_bytes()
    digest = hashlib.sha256(manifest)
    for name in sorted(json.loads(manifest)["entries"]):
        path = (stage if name in names else template) / name
        files = (p for p in sorted(path.rglob("*")) if p.is_file()) if path.is_dir() else [path]
        for file in files:
            with file.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()[:16]


def install_template():
    with TemporaryDirectory(prefix="pysoccer-runtime-") as directory:
        stage = Path(directory)
        names = patched_sources(TEMPLATE, stage)
        revision = source_revision(TEMPLATE, stage, names)
        (stage / "version.lock").write_text(f'version = "{revision}"\n')
        # Publish the new revision last, after all the listed sources.
        delta = bytearray()
        for name in [*sorted(names), "version.lock"]:
            original = (TEMPLATE / name).read_bytes().splitlines(keepends=True)
            updated = (stage / name).read_bytes().splitlines(keepends=True)
            delta.extend(b"".join(difflib.diff_bytes(difflib.unified_diff, original, updated,
                                                    f"a/{name}".encode(), f"b/{name}".encode())))
        if delta:
            change = stage / "studio.diff"
            change.write_bytes(delta)
            apply = PATCH + ["--forward", "-d", str(TEMPLATE), "-i", str(change)]
            subprocess.run(apply + ["--dry-run"], check=True)
            subprocess.run(([] if os.access(TEMPLATE, os.W_OK) else ["pkexec"]) + apply, check=True)
        for name in [*names, "version.lock"]:
            if (TEMPLATE / name).read_bytes() != (stage / name).read_bytes():
                raise RuntimeError(f"Studio template verification failed: {name}")
        print(f"Studio 5v5 template {revision}, {len(names)} modules verified.", flush=True)


def install_power_service(name):
    unit = "pysoccer-sim-power@.service"
    subprocess.run(["install", "-Dm644", str(STUDIO / "watch_sim_power.py"),
                    str(Path.home() / ".local/lib/pysoccer/watch_sim_power.py")], check=True)
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    subprocess.run(["install", "-Dm644", str(STUDIO / "systemd" / unit),
                    str(config / "systemd/user" / unit)], check=True)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    service = f"pysoccer-sim-power@{name}.service"
    subprocess.run(["systemctl", "--user", "enable", service], check=True)
    subprocess.run(["systemctl", "--user", "restart", service], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", default=os.environ.get("PYSOCCER_SIM_CONTAINER"),
                        help="Local Studio K1 container (default: PYSOCCER_SIM_CONTAINER)")
    args = parser.parse_args()
    if not args.container:
        parser.error("specify --container or set PYSOCCER_SIM_CONTAINER")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.container):
        parser.error("invalid container name")
    install_template()
    install_power_service(args.container)
