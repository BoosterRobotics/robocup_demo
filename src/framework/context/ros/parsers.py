"""Convert ROS input messages into domain state."""

import json
import math
import time

from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Float64MultiArray, String

from ..domains.camera import CameraParams
from ..domains.field import FieldDimensions
from ..domains.referee.state import (
    CompetitionType, GameControlState, GamePhase, GameState, Penalty,
    PlayerState, SetPlay, TeamState, supports_game_controller_version,
)


def parse_camera_info(msg: CameraInfo) -> CameraParams | None:
    fx, fy, cx, cy = float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5])
    if fx <= 0.0 or fy <= 0.0:
        return None
    return CameraParams(
        fx=fx, fy=fy, cx=cx, cy=cy, width=int(msg.width), height=int(msg.height),
        rad_per_pixel_x=1.0 / fx, rad_per_pixel_y=1.0 / fy,
        fov_x=2.0 * math.atan(msg.width / (2.0 * fx)),
        fov_y=2.0 * math.atan(msg.height / (2.0 * fy)),
    )


def parse_field_dimensions(msg: Float64MultiArray) -> FieldDimensions | None:
    values = list(msg.data)
    if len(values) < 9:
        return None
    return FieldDimensions(
        length=values[0], width=values[1], penaltyDist=values[2],
        goalWidth=values[3], circleRadius=values[4],
        penaltyAreaLength=values[5], penaltyAreaWidth=values[6],
        goalAreaLength=values[7], goalAreaWidth=values[8],
    )


def parse_game_control(msg: String, *, local_receipt=False, sim_time_ns=None) -> GameControlState:
    raw = json.loads(msg.data)
    version = raw.get("version")
    if not supports_game_controller_version(version):
        raise ValueError(f"unsupported GameController version: {version}")
    legacy = raw.get("secondaryStateInfo", ())
    sub_state = raw.get("subState", legacy[1] if len(legacy) > 1 else "")
    if isinstance(sub_state, int):
        sub_state = ("STOP", "GET_READY", "SET")[sub_state] if 0 <= sub_state < 3 else "STOP"
    if sub_state not in ("", "STOP", "GET_READY", "SET", "PLAY"):
        sub_state = "STOP"
    now = time.monotonic_ns() if sim_time_ns is None else sim_time_ns
    arrival = raw.get("receivedMonotonicNs") if local_receipt and sim_time_ns is None else None
    if not arrival:
        arrival = now
    if type(arrival) is not int or not 0 < arrival <= now:
        raise ValueError("invalid local receipt stamp")
    if type(raw["packetNumber"]) is not int or not 0 <= raw["packetNumber"] <= 255:
        raise ValueError("invalid GameController sequence")
    return GameControlState(
        controller_source=raw.get("sourceIp") or "",
        sub_state=sub_state,
        restart_team=raw.get("restartTeam", legacy[0] if legacy else None),
        arrival_ns=arrival, received_wall_ns=time.time_ns() - (now - arrival) if sim_time_ns is None else arrival,
        version=version, packet_number=raw["packetNumber"],
        players_per_team=raw["playersPerTeam"],
        competition_type=CompetitionType(raw["competitionType"]),
        stopped=raw["stopped"], game_phase=GamePhase(raw["gamePhase"]),
        state=GameState(raw["state"]), set_play=SetPlay(raw["setPlay"]),
        first_half=raw["firstHalf"], kicking_team=raw["kickingTeam"],
        secs_remaining=raw["secsRemaining"], secondary_time=raw["secondaryTime"],
        teams=[
            TeamState(
                team_number=team["teamNumber"],
                field_player_colour=team.get("trainingJerseys", team)["fieldPlayerColour"],
                goalkeeper_colour=team.get("trainingJerseys", team)["goalkeeperColour"],
                goalkeeper=team["goalkeeper"], score=team["score"],
                penalty_shot=team["penaltyShot"], single_shots=team["singleShots"],
                message_budget=team["messageBudget"],
                players=[
                    PlayerState(
                        penalty=Penalty(player["penalty"]),
                        secs_till_unpenalised=player["secsTillUnpenalised"],
                        warnings=player.get("warnings", 0), cautions=player["cautions"],
                    ) for player in team["players"]
                ],
            ) for team in raw["teams"]
        ],
    )


def parse_agent_game_control(msg: String) -> GameControlState:
    states = {"locate": GameState.INITIAL, "ready": GameState.READY,
              "play": GameState.PLAYING, "stop": GameState.FINISHED}
    return GameControlState(state=states.get(msg.data.strip(), GameState.INITIAL))
