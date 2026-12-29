"""ROS/DDS environment for independent football player Agents."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess

def info(message):
    print(message, flush=True)

BOOT_ENV_PATH = Path("/root/.env")
EMBEDDED_PROCESS_NAMES = ("bs-physics", "booster-physics", "bs-phys-worker", "bs-container-app")
ROS_SETUP_PATHS = (Path("/opt/ros/humble/setup.bash"), Path("/opt/ros/kilted/setup.bash"))
EMBEDDED_OVERLAY_SETUP_PATHS = (
    Path("/opt/booster/BoosterRos2/install/setup.bash"),
    Path("/opt/booster/BoosterAgent/install/setup.bash"),
    Path("/opt/booster/BoosterAgent/install/local_setup.bash"),
)
EMBEDDED_DDS_ENV_KEYS = (
    "ROS_DOMAIN_ID",
    "RMW_IMPLEMENTATION",
    "ROS_LOCALHOST_ONLY",
    "ROS_AUTOMATIC_DISCOVERY_RANGE",
    "ROS_STATIC_PEERS",
    "FASTRTPS_DEFAULT_PROFILES_FILE",
    "CYCLONEDDS_URI",
    "GURUMDDS_CONFIG",
    "NDDS_DISCOVERY_PEERS",
)


def _read_bootstrap_value(key: str) -> str:
    try:
        for line in BOOT_ENV_PATH.read_text(encoding="utf-8").splitlines():
            name, separator, value = line.partition("=")
            if separator and name == key:
                return value
    except FileNotFoundError:
        pass
    return ""


def _read_process_environment(process_name: str) -> dict[str, str] | None:
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.joinpath("comm").read_text(encoding="utf-8").strip() != process_name:
                continue
            raw = proc.joinpath("environ").read_bytes()
        except (FileNotFoundError, PermissionError, OSError):
            continue
        environment: dict[str, str] = {}
        for item in raw.split(b"\0"):
            if b"=" not in item:
                continue
            key, value = item.split(b"=", 1)
            environment[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
        return environment
    return None


def embedded_motion_enabled() -> bool:
    return (
        os.environ.get("BOOSTER_EMBEDDED_MOTION") == "1"
        or _read_bootstrap_value("BOOSTER_EMBEDDED_MOTION") == "1"
    )


def load_environment_from_setup_scripts(setup_paths: list[Path]) -> None:
    script = "set -e\n" + "\n".join(
        f"source {path}" for path in setup_paths
    ) + "\nenv -0"
    result = subprocess.run(
        ["bash", "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"failed to source embedded ROS environment: {detail}")
    for item in result.stdout.split(b"\0"):
        if b"=" not in item:
            continue
        key, value = item.split(b"=", 1)
        os.environ[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")


def load_ros_env() -> None:
    if embedded_motion_enabled():
        ros_setup = next((path for path in ROS_SETUP_PATHS if path.is_file()), None)
        if ros_setup is None:
            raise RuntimeError("ROS setup.bash was not found for embedded motion")
        setup_paths = [ros_setup]
        setup_paths.extend(path for path in EMBEDDED_OVERLAY_SETUP_PATHS if path.is_file())
        load_environment_from_setup_scripts(setup_paths)

        for process_name in EMBEDDED_PROCESS_NAMES:
            environment = _read_process_environment(process_name)
            if environment is None:
                continue
            for key in EMBEDDED_DDS_ENV_KEYS:
                if key in environment:
                    os.environ[key] = environment[key]
            os.environ["BOOSTER_EMBEDDED_MOTION"] = "1"
            info(
                "loaded embedded ROS environment from "
                f"{ros_setup} and DDS settings from {process_name}"
            )
            return
        os.environ["BOOSTER_EMBEDDED_MOTION"] = "1"
        info(f"loaded embedded ROS environment from {ros_setup}")
        return

    result = subprocess.run(["pgrep", "-f", "booster_agent_manager"], capture_output=True, text=True)
    pids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    pid = pids[0] if pids and Path(f"/proc/{pids[0]}/environ").is_file() else None
    if not pid:
        raise RuntimeError("booster_agent_manager process not found")
    environ = Path(f"/proc/{pid}/environ")
    env: dict[str, str] = {}
    for item in environ.read_bytes().split(b"\0"):
        if not item or b"=" not in item:
            continue
        key, value = item.split(b"=", 1)
        env[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
    os.environ.update(env)
