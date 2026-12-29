#!/usr/bin/env python3
"""K1 dependency setup. Never starts robot nodes or changes robot modes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
APT_PACKAGES = (
    "build-essential", "cmake", "pkg-config", "git", "git-lfs", "curl",
    "python3-colcon-common-extensions", "python3-yaml", "libeigen3-dev",
    "libyaml-cpp-dev", "libopencv-dev", "libpcl-dev", "libgoogle-glog-dev",
    "libgflags-dev", "libssl-dev", "libsqlite3-dev", "libzmq3-dev",
    "ros-humble-ros-base", "ros-humble-ament-cmake", "ros-humble-rclcpp",
    "ros-humble-rclpy", "ros-humble-ament-index-cpp", "ros-humble-rosidl-default-generators",
    "ros-humble-image-transport", "ros-humble-tf2-ros", "ros-humble-tf2-geometry-msgs",
    "ros-humble-rmw-fastrtps-cpp", "ros-humble-fastrtps", "ros-humble-fastcdr",
    "ros-humble-behaviortree-cpp", "ros-humble-backward-ros",
)


def run(command, **kwargs):
    print("+", shlex.join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), check=True, **kwargs)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def is_pointer(path):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1")


def package_installed(name):
    result = subprocess.run(["dpkg-query", "-W", "-f=${Status}", name], capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() == "install ok installed"


def extract_verified(archive, destination, expected_root):
    """Extract a checked archive without allowing paths/links outside its root."""
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle.getmembers():
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != expected_root:
                raise RuntimeError(f"Unsafe archive path: {member.name}")
            if member.issym():
                target = (destination / path.parent / member.linkname).resolve()
                if not target.is_relative_to((destination / expected_root).resolve()):
                    raise RuntimeError(f"Unsafe archive link: {member.name}")
            elif not (member.isfile() or member.isdir()):
                raise RuntimeError(f"Unsupported archive member: {member.name}")
        bundle.extractall(destination)


def materialize(relative_paths, offline, check):
    missing = [p for p in relative_paths if not (ROOT / p).is_file() or is_pointer(ROOT / p)]
    if not missing:
        return
    if check or offline:
        raise RuntimeError("Missing LFS data: " + ", ".join(missing) +
                           ". Run git lfs pull on a connected machine and transfer the real files.")
    run(["git", "-C", ROOT, "lfs", "install", "--local"])
    run(["git", "-C", ROOT, "lfs", "pull", "--include", ",".join(missing), "--exclude", ""])
    for name in missing:
        if not (ROOT / name).is_file() or is_pointer(ROOT / name):
            raise RuntimeError("Still missing LFS data: " + name)


def install_bundle(name, manifest, prefix, args):
    record = manifest["bundles"][name]
    archive = ROOT / record["file"]
    destination = prefix / record["root"]
    if args.check:
        for relative in record["required"]:
            if not (destination / relative).is_file():
                raise RuntimeError(f"Dependency missing: {destination / relative}; run scripts/install.sh")
        marker = destination / ".robocup-bundle-sha256"
        if marker.is_file() and marker.read_text().strip() != record["sha256"]:
            raise RuntimeError(f"Outdated dependency bundle: {destination}; rerun install.sh")
        return destination
    materialize([record["file"]], args.offline, False)
    if digest(archive) != record["sha256"]:
        raise RuntimeError("Dependency checksum mismatch: " + str(archive))
    marker = destination / ".robocup-bundle-sha256"
    if marker.is_file() and marker.read_text().strip() == record["sha256"] and all(
            (destination / relative).is_file() for relative in record["required"]):
        print("Already installed:", destination)
        return destination
    prefix.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".robocup-dep-", dir=prefix) as folder:
        temporary = Path(folder)
        extract_verified(archive, temporary, record["root"])
        unpacked = temporary / record["root"]
        for relative in record["required"]:
            if not (unpacked / relative).is_file():
                raise RuntimeError("Incomplete dependency archive: " + relative)
        (unpacked / ".robocup-bundle-sha256").write_text(record["sha256"] + "\n")
        if destination.exists():
            backup = destination.with_name(destination.name + ".before-install")
            if backup.exists():
                raise RuntimeError(f"Backup already exists: {backup}; keep/remove it explicitly before replacing dependency")
            destination.rename(backup)
        unpacked.rename(destination)
    return destination


def probe(ort, rerun, sdk):
    """Configure and link required native libraries; probe executable is never run."""
    with tempfile.TemporaryDirectory(prefix="robocup-dependency-check-") as folder:
        project = Path(folder)
        (project / "CMakeLists.txt").write_text('''cmake_minimum_required(VERSION 3.16)
project(robocup_dependency_check LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(behaviortree_cpp REQUIRED)
find_package(rerun_sdk REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV 4.5 REQUIRED)
find_package(PCL REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Ceres REQUIRED)
find_package(Threads REQUIRED)
find_library(NVINFER nvinfer REQUIRED)
find_path(NVINFER_INCLUDE_DIR NvInfer.h PATH_SUFFIXES aarch64-linux-gnu REQUIRED)
add_executable(check_native main.cpp)
target_include_directories(check_native PRIVATE "${ORT_ROOT}/include" "${SDK_ROOT}/include")
target_link_libraries(check_native PRIVATE rerun_sdk "${ORT_ROOT}/lib/libonnxruntime.so"
  "${SDK_ROOT}/lib/aarch64/libbooster_robotics_sdk.a" Threads::Threads ${CMAKE_DL_LIBS} rt)
''')
        (project / "main.cpp").write_text('''#include <onnxruntime_cxx_api.h>
#include <rerun.hpp>
#include <booster/robot/b1/b1_loco_client.hpp>
int main() {
  Ort::Env environment;
  rerun::RecordingStream recording("dependency_check");
  booster::robot::b1::B1LocoClient client;
  client.Init(); // link transport symbols; this executable is never run
  return 0;
}
''')
        command = ["cmake", "-S", project, "-B", project / "build",
                   f"-DORT_ROOT={ort}", f"-DSDK_ROOT={sdk}", f"-Drerun_sdk_DIR={rerun}",
                   "-DCUDAToolkit_ROOT=/usr/local/cuda",
                   f"-DCeres_DIR={ROOT / 'src/vision/thirdparty/lib/cmake/Ceres'}"]
        log = project / "check.log"
        with log.open("w") as output:
            script = "source /opt/ros/humble/setup.bash && " + shlex.join(map(str, command))
            result = subprocess.run(["bash", "-c", script], stdout=output, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                result = subprocess.run(["cmake", "--build", str(project / "build"), "--parallel", "2"],
                                        stdout=output, stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text()[-12000:], file=sys.stderr)
            raise RuntimeError("Native dependency configure/link check failed (see diagnostics above)")
        print("C++ headers, SDK/ONNX/Rerun linking, ROS/BT/OpenCV/PCL/Ceres/CUDA/TensorRT: OK")


def write_environment(prefix, ort, rerun, sdk, path):
    values = {"ROBOCUP_DEPS_PREFIX": str(prefix), "ONNXRUNTIME_ROOT": str(ort),
              "BOOSTER_SDK_ROOT": str(sdk), "RERUN_SDK_DIR": str(rerun),
              "CUDACXX": "/usr/local/cuda/bin/nvcc",
              "CMAKE_BUILD_PARALLEL_LEVEL": "2", "ROBOCUP_BUILD_WORKERS": "2"}
    content = "# Generated by robocup_demo/scripts/install.sh; machine-specific paths.\n"
    content += "\n".join(f"export {key}={shlex.quote(value)}" for key, value in values.items()) + "\n"
    if path.exists() and path.read_text() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_name(path.name + ".before-install")
        if not backup.exists():
            shutil.copy2(path, backup)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def check_assets(manifest, offline, check):
    import yaml

    config = {}
    for name in ("vision.yaml", "vision_local.yaml"):
        path = ROOT / "src/vision/config" / name
        if path.is_file():
            data = yaml.safe_load(path.read_text()) or {}
            for section in ("detection_model", "segmentation_model"):
                if section in data:
                    config.setdefault(section, {}).update(data[section])

    models = [ROOT / config["detection_model"]["model_path"]]
    if config.get("segmentation_model", {}).get("enabled", False):
        models.append(ROOT / config["segmentation_model"]["model_path"])
    # Disabled engines may be absent or still be LFS pointers, even in offline mode.
    assets = [name for name in manifest["assets"]
              if not name.startswith("src/vision/model/") or ROOT / name in models]
    materialize(assets, offline, check)
    for name in assets:
        if digest(ROOT / name) != manifest["assets"][name]:
            raise RuntimeError("Pinned asset checksum mismatch: " + name)
    for path in models:
        if not path.is_file() or is_pointer(path):
            raise RuntimeError("Selected visual model missing: " + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check only; no apt, download, install or environment rewrite")
    parser.add_argument("--offline", action="store_true", help="Use existing system packages and repository LFS cache only")
    parser.add_argument("--prefix", type=Path, default=Path(os.environ.get("ROBOCUP_DEPS_PREFIX", Path.home() / "robocup_deps")))
    parser.add_argument("--sdk-root", type=Path, default=ROOT.parent / "booster_robotics_sdk")
    parser.add_argument("--env-file", type=Path, default=Path(os.environ.get("ROBOCUP_BUILD_ENV", Path.home() / ".config/robocup_demo/build.env")))
    args = parser.parse_args()
    if platform.machine() != "aarch64":
        raise RuntimeError("install.sh targets K1 ARM64. For PC-only core tests see CONTRIBUTING.md. The ARM64 cache cannot run on x86_64.")
    os_release = Path("/etc/os-release").read_text()
    if 'VERSION_ID="22.04"' not in os_release:
        raise RuntimeError("This dependency set is verified for Ubuntu 22.04 / JetPack 6.2 only")
    if os.geteuid() == 0:
        raise RuntimeError("Run as the robot user, not sudo install.sh; apt will request sudo only if needed")
    if not Path("/usr/local/cuda/bin/nvcc").is_file():
        raise RuntimeError("CUDA is missing; use the matching K1 JetPack image. This installer does not replace firmware/drivers.")
    sdk = args.sdk_root.expanduser().resolve()
    for relative in ["include/booster/robot/b1/b1_loco_client.hpp", "lib/aarch64/libbooster_robotics_sdk.a"]:
        if not (sdk / relative).is_file() or is_pointer(sdk / relative):
            raise RuntimeError(f"Missing matching Booster SDK: {sdk / relative}")
    missing = [name for name in APT_PACKAGES if not package_installed(name)]
    if missing:
        if args.check or args.offline:
            raise RuntimeError("Missing apt packages: " + " ".join(missing) + ". Run install.sh online with ROS Humble apt sources configured.")
        run(["sudo", "apt-get", "update"])
        run(["sudo", "apt-get", "install", "-y", *missing])
    manifest = json.loads((ROOT / "deps/manifest.json").read_text())
    check_assets(manifest, args.offline, args.check)
    prefix = args.prefix.expanduser().resolve()
    ort = install_bundle("onnxruntime", manifest, prefix, args)
    # Pin a relocatable, verified C++ SDK; no latest-version or Python-SDK substitution.
    rerun_prefix = install_bundle("rerun", manifest, prefix, args)
    rerun = rerun_prefix / "lib/cmake/rerun_sdk"
    probe(ort, rerun, sdk)
    if not args.check:
        write_environment(prefix, ort, rerun, sdk, args.env_file.expanduser())
        print("Build environment:", args.env_file)
    print("Dependency check passed. Next: ./scripts/build.sh, then ./scripts/start.sh --check")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError, tarfile.TarError, subprocess.CalledProcessError) as error:
        print("install:", error, file=sys.stderr)
        sys.exit(1)
