"""Skip colcon when the installed K1 ROS workspace still matches the last build."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from ..camera.compensation_config import CONFIG, INSTALLED, sync_vision_config

PERCEPTION = Path("src/framework/perception")
PACKAGES = ("booster_msgs", "brain", "soccer_interfaces", "vision_interface",
            "game_controller", "vision", "localization", "k1_reference_vision")
BUILD = Path("build/k1-ros")
STAMP = BUILD / ".last-success"
K1 = Path("motion/bhuman_motion/config/k1.yaml")
ROS_K1 = INSTALLED.with_name("k1.yaml")


def fingerprint(roots, exclude):
    # ctime catches replacements made with preserved timestamps (some K1s boot in 1970).
    # Avoid reading hundreds of MB of engine files on each invocation.
    digest = hashlib.sha256()
    for root in roots:
        for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if "__pycache__" in path.parts or path in exclude or not path.is_file():
                continue
            stat = path.stat()
            digest.update(repr((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)).encode())
    return digest.hexdigest()


def inputs():
    roots = [PERCEPTION / name for name in PACKAGES]
    roots.extend([Path(__file__), Path("scripts/build_real.sh"), Path("scripts/internal/k1/k1_env.sh"),
                  Path("scripts/internal/k1/setup_booster_env.sh"), Path("/var/lib/dpkg/status")])
    env = tuple(os.getenv(k) for k in ("CC", "CXX", "CUDACXX", "CMAKE_PREFIX_PATH", "AMENT_PREFIX_PATH"))
    return hashlib.sha256(repr((Path.cwd(), env, fingerprint(roots, {CONFIG}))).encode()).hexdigest()


def outputs():
    return fingerprint([Path("install")], {INSTALLED, ROS_K1})


def build(force=False):
    before = inputs()
    if (not force and STAMP.is_file() and INSTALLED.is_file() and ROS_K1.is_file()
            and STAMP.read_text() == before + outputs()):
        print("ROS packages unchanged; skipping colcon.")
        sync_vision_config(Path.cwd())
        # This is the copy for packaged vision, never the active motion snapshot.
        if K1.read_bytes() != ROS_K1.read_bytes():
            if ROS_K1.is_symlink():
                raise ValueError(f"Unexpected K1 configuration link: {ROS_K1}")
            shutil.copyfile(K1, ROS_K1)
        return

    # Never reuse an older stamp after an interrupted or failed build.
    STAMP.unlink(missing_ok=True)
    colcon = shutil.which("colcon")
    if not colcon:
        raise ValueError("Missing colcon. Run ./scripts/install.sh first.")
    subprocess.run([sys.executable, colcon, "build",
                    "--build-base", str(BUILD), "--base-paths", str(PERCEPTION),
                    "--executor", "sequential", "--packages-select", *PACKAGES,
                    "--cmake-args", "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF"], check=True)
    sync_vision_config(Path.cwd())
    if inputs() == before:
        STAMP.write_text(before + outputs())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        if args.config_only:
            sync_vision_config(Path.cwd())
        else:
            build(args.force)
    except (OSError, ValueError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        sys.exit(f"K1 ROS build: {exc}")
