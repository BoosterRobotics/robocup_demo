import json
import os
from ipaddress import IPv4Address
from pathlib import Path
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from booster_agent_framework import AgentBase

# False reads BOOSTER_AGENT_START_PARAMS; True reads AgentBase.start_parameters.
USE_FRAMEWORK_START_PARAMETERS = False


@dataclass(frozen=True)
class RuntimeConfig:
    decision_tick_period_ms: int = 10
    robot_type: str = "real"
    motion_backend: str = "booster"
    sim_detection: bool = True
    enable_teammate_comm: bool = True

    def __post_init__(self) -> None:
        if self.robot_type not in ("sim", "real"):
            raise ValueError(f"Unsupported robot type: {self.robot_type!r}")
        if self.motion_backend not in ("booster", "bhuman"):
            raise ValueError(f"Unsupported motion backend: {self.motion_backend!r}")
        # Keep the requested detection mode to recompute it if startup changes the robot type.
        object.__setattr__(self, "_configured_sim_detection", self.sim_detection)
        object.__setattr__(
            self, "sim_detection", self.sim_detection and self.is_virtual_robot
        )

    @property
    def is_virtual_robot(self) -> bool:
        """Whether the current robot is simulated."""
        return self.robot_type == "sim"


# Startup parameters can override the default robot_type and motion_backend.
RUNTIME_CONFIG = RuntimeConfig(motion_backend="bhuman")

# Studio K1 5v5 uses B-Human motion. This mapping does not apply on hardware.
# Keep in sync with agent_sim.launch.py. Deployment checks both mappings.
SIM_TEAM_MOTION_BACKENDS = {1: "bhuman", 2: "bhuman"}


@dataclass(frozen=True)
class PlayerInfo:
    """Default identity for a K1 source launch without a local profile."""

    player_id: int = 2
    team_id: int = 70
    robot_name: str = ""
    field_type: str = "MField"

    def __post_init__(self) -> None:
        object.__setattr__(self, "robot_name", self.robot_name.strip("/"))


def local_profile(root: Path | None = None) -> tuple[PlayerInfo, str]:
    """Read the K1 source profile. Older two-field profiles use the environment for the referee."""
    from .perception.localization.localization.field_dimensions import FIELD_PRESETS

    path = (root or Path(__file__).resolve().parents[2]) / "config/local/player.json"
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
        allowed = {"team_id", "player_id", "game_controller_ip", "field_type", "_field_type_comment"}
        if not isinstance(data, dict) or data.keys() - allowed:
            raise ValueError(f"Expected team_id, player_id, game_controller_ip and optional field_type in {path}")
        for key, limit in (("team_id", 255), ("player_id", 5)):
            if type(data.get(key)) is not int or not 1 <= data[key] <= limit:
                raise ValueError(f"{path}: {key} must be an integer from 1 to {limit}")
        field_type = data.get("field_type", PlayerInfo.field_type)
        if not isinstance(field_type, str) or field_type not in FIELD_PRESETS:
            raise ValueError(f"{path}: field_type must be one of {', '.join(FIELD_PRESETS)}")
        player = PlayerInfo(team_id=data["team_id"], player_id=data["player_id"], field_type=field_type)
    else:
        data = {}
        player = PlayerInfo()

    ip = data.get("game_controller_ip", os.environ.get("SOCCER_GAME_CONTROLLER_IP", "192.168.30.131"))
    try:
        if not isinstance(ip, str):
            raise ValueError
        return player, str(IPv4Address(ip))
    except ValueError as exc:
        source = f"{path}: game_controller_ip" if "game_controller_ip" in data else "SOCCER_GAME_CONTROLLER_IP"
        raise ValueError(f"{source} must be an IPv4 address without a port") from exc


def local_player(root: Path | None = None) -> PlayerInfo:
    return local_profile(root)[0]


def load_startup_config(agent: "AgentBase | None" = None) -> tuple[PlayerInfo, RuntimeConfig]:
    """Use the local identity on K1. Agents and simulated players may override it explicitly."""
    if USE_FRAMEWORK_START_PARAMETERS and agent is not None:
        params = agent.start_parameters
    else:
        key = "BOOSTER_AGENT_START_PARAMS"
        try:
            params = json.loads(os.environ.get(key, "{}"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {key}: {exc}") from exc
        if not isinstance(params, dict):
            raise TypeError(f"{key} must be a JSON object")
        if agent is None and params.get("robot_type", RUNTIME_CONFIG.robot_type) == "real":
            # An inherited Agent environment must not override the local jersey number.
            player = local_player()
            params.update(player_id=player.player_id, team_id=player.team_id, field_type=player.field_type)
    return parse_startup_args(params, config=RUNTIME_CONFIG)


def parse_startup_args(
    params: Mapping[str, Any], *, config: RuntimeConfig = RUNTIME_CONFIG
) -> tuple[PlayerInfo, RuntimeConfig]:
    """Resolve identity, robot type and motion backend from the selected source, using defaults for omitted
    fields.
    """
    if not isinstance(params, Mapping):
        raise TypeError("start_parameters must be a mapping")

    player_id = params.get("player_id", PlayerInfo.player_id)
    team_id = params.get("team_id", PlayerInfo.team_id)
    namespace = params.get("namespace", PlayerInfo.robot_name)
    for field, value in (("player_id", player_id), ("team_id", team_id)):
        if type(value) is not int:
            raise TypeError(f"start_parameters.{field} must be an integer")
    if not isinstance(namespace, str):
        raise TypeError("start_parameters.namespace must be a string")

    robot_type = params.get("robot_type", config.robot_type)
    default_backend = config.motion_backend
    if robot_type == "sim":
        default_backend = SIM_TEAM_MOTION_BACKENDS.get(params.get("team_id"), default_backend)
    motion_backend = params.get("motion_backend", os.environ.get("SOCCER_MOTION_BACKEND", default_backend))
    if motion_backend == "bhuman" and bool(namespace.strip("/")) != (robot_type == "sim"):
        raise ValueError("B-Human simulation requires a namespace; real K1 requires an empty namespace")
    if robot_type != config.robot_type or motion_backend != config.motion_backend:
        config = replace(
            config,
            robot_type=robot_type,
            motion_backend=motion_backend,
            sim_detection=config._configured_sim_detection,
        )
    return PlayerInfo(
        player_id=player_id, team_id=team_id, robot_name=namespace,
        field_type=params.get("field_type", PlayerInfo.field_type),
    ), config
