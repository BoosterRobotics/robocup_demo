"""List or install Jetson Python wheels missing from the current ROS environment."""
import argparse
from http.client import HTTPException
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys

import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

ROOT = Path(__file__).resolve().parents[3]


def missing_requirements():
    specs = ["numpy>=1.23.5,<2", "scipy>=1.11,<1.15", "PyYAML>=6,<7"]
    config = ROOT / "motion/bhuman_motion/config/k1.yaml"
    rerun = yaml.safe_load(config.read_text()).get("rerunLog", {})
    if rerun.get("enable_tcp") or rerun.get("enable_file"):
        specs.extend(["rerun-sdk==0.20.1", "pyarrow==17.0.0", "attrs>=23.1", "Pillow>=8", "typing-extensions>=4.5"])

    for spec in specs:
        req = Requirement(spec)
        try:
            if version(req.name) in req.specifier:
                continue
        except PackageNotFoundError:
            pass
        yield req


def install(missing, offline):
    from scripts.internal.repo.download_wheels import WHEELS, ensure_wheel

    local, online = [], []
    for req in missing:
        name = canonicalize_name(req.name)
        if name not in WHEELS:
            online.append(str(req))
            continue
        wheel = ensure_wheel(name, offline=offline)
        package, release, _, _ = parse_wheel_filename(wheel.name)
        if package != name or release not in req.specifier:
            raise ValueError(f"Cached wheel {wheel.name} does not satisfy {req}")
        local.append(str(wheel))

    if offline and online:
        raise ValueError(f"Missing Python packages without offline wheels: {', '.join(online)}")
    if local or online:
        # Keep JetPack's OpenCV and ROS interpreter. Only overlay missing packages.
        cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
               "--progress-bar", "off", "--only-binary=:all:", "--no-deps", "--upgrade",
               "--target", str(ROOT / "build/k1-python")]
        if not online:
            cmd.append("--no-index")
        subprocess.run([*cmd, *local, *online], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.install:
        try:
            install(missing_requirements(), args.offline)
        except (OSError, HTTPException, ValueError, subprocess.CalledProcessError) as exc:
            sys.exit(f"K1 Python dependencies: {exc}")
    else:
        for requirement in missing_requirements():
            print(requirement)
