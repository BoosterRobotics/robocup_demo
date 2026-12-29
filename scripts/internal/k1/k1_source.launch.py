"""Run the existing Jetson perception launch and source strategy together."""
import atexit
from datetime import datetime
import json
from pathlib import Path
import sys
import shlex
import tempfile

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable,
                            SetLaunchConfiguration, Shutdown)
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource

ROOT = Path(__file__).resolve().parents[3]


def _camera_override(root):
    # vision_node merges its optional second YAML file over the installed template.
    sys.path.insert(0, str(root))
    try:
        from scripts.internal.k1.robot_profile import LOCAL, camera_offsets
    finally:
        sys.path.pop(0)
    profile = root / LOCAL
    if not profile.exists():
        return ""
    angles = camera_offsets(profile)
    directory = tempfile.TemporaryDirectory(prefix="soccer-k1-camera-")
    atexit.register(directory.cleanup)
    override = Path(directory.name) / "camera.yaml"
    override.write_text(json.dumps({"camera": angles}, allow_nan=False))
    return str(override)


def _player_profile(context):
    sys.path.insert(0, str(ROOT))
    try:
        from src.framework.config import local_profile
        info, controller = local_profile(ROOT)
        field = SetLaunchConfiguration("field_type", info.field_type)
        if IfCondition(LaunchConfiguration("vision_only")).evaluate(context):
            return [field]
        # Only matches need a shared run id for the UDP listener and strategy.
        run = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return [field, SetEnvironmentVariable("SOCCER_GAME_CONTROLLER_IP", controller),
                SetEnvironmentVariable("SOCCER_K1_COMM_RUN", f"{run}:T{info.team_id}:P{info.player_id}"),
                SetLaunchConfiguration("jersey_team_id", str(info.team_id))]
    finally:
        sys.path.pop(0)


def _observations(context):
    # Only this launch's children share the file. No stale frames after a
    # crash, and no dependence on the short-lived background readiness dir.
    transport = context.environment.get("SOCCER_K1_VISION_TRANSPORT", "shm")
    if transport == "ros":
        return []
    if transport != "shm":
        raise ValueError("SOCCER_K1_VISION_TRANSPORT must be shm or ros")
    sys.path.insert(0, str(ROOT))
    try:
        from src.framework.context.ros.observation_ring import initialize
        directory = tempfile.TemporaryDirectory(prefix="soccer-k1-", dir="/dev/shm")
        atexit.register(directory.cleanup)
        path = str(Path(directory.name) / "frames")
        initialize(path)
    except (ImportError, OSError, AttributeError, KeyError) as exc:
        print(f"K1 observation transport unavailable ({exc}); falling back to ROS", flush=True)
        return []
    finally:
        sys.path.pop(0)
    return [SetEnvironmentVariable("SOCCER_K1_OBSERVATIONS", path)]


def generate_launch_description():
    perception = ROOT / "src/framework/perception/launch/agent_real.launch.py"
    vision_only = LaunchConfiguration("vision_only")
    return LaunchDescription([
        DeclareLaunchArgument("vision_only", default_value="false"),
        SetEnvironmentVariable("SOCCER_K1_OBSERVATIONS", ""),
        OpaqueFunction(function=_observations, condition=UnlessCondition(vision_only)),
        OpaqueFunction(function=_player_profile),
        SetLaunchConfiguration("launch-prefix", shlex.join(["bash", str(Path(__file__).with_name("k1_node_log.sh"))])),
        RegisterEventHandler(OnProcessExit(
            on_exit=[Shutdown(reason="A K1 process exited; stopping the source match")],
        )),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(perception)),
            launch_arguments={
                "motion_backend": "bhuman",
                "disable_game_controller": vision_only,
                "k1_config_path": str(ROOT / "motion/bhuman_motion/config/k1.yaml"),
                "camera_compensation_file": _camera_override(ROOT),
            }.items(),
        ),
        ExecuteProcess(cmd=[sys.executable, "-m", "src.real_player"],
                       condition=UnlessCondition(vision_only), cwd=str(ROOT), output="screen"),
    ])
