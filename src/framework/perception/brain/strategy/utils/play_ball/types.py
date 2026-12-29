"""Python implementation of utils/play_ball/types. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from ....reference_perception.physics import field_details
from ..._runtime import Record, dataclass, divide, field
from .. import team_play as _utils_team_play

degree = divide(3.141592653589793, 180.0)


@dataclass
class Field(Record):
    x: float = 0.0
    y: float = 0.0
    goalWidth: float = 0.0
    goalAreaLength: float = 0.0
    penaltyLength: float = 0.0
    circleRadius: float = 0.0
    penaltyMark: float = 2.1
    postRadius: float = 0.05
    goalDepth: float = 0.55
    lineWidth: float = 0.05
    penaltyHalfWidth: float = 2.5
    carpetBorder: float = 1.0

    @classmethod
    def from_pitch(cls, pitch):
        details = field_details(pitch.length, pitch.width)
        return cls(
            pitch.length / 2, pitch.width / 2, pitch.goalWidth, pitch.goalAreaLength,
            pitch.penaltyAreaLength, pitch.circleRadius, pitch.penaltyDist,
            postRadius=details.post_radius, goalDepth=details.goal_depth,
            lineWidth=details.line_width, penaltyHalfWidth=pitch.penaltyAreaWidth / 2,
            carpetBorder=details.carpet_border,
        )


@dataclass
class Mate(Record):
    id_: int = 0
    position: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    keeper: bool = False
    available: bool = True
    lead: _utils_team_play.Point | None = None


@dataclass
class Obstacle(Record):
    position: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    width: float = 0.36
    age: float = 0.0
    teammate: int = 0
    own_shirt: bool = False  # May be recognized before a jersey number is associated.
    static: bool = False  # Physical blocker, not a competitor for possession.
    shifted: bool = False
    duelSector: bool = False  # Upright challenger in the kick search, never a walking obstacle.


@dataclass
class Kick(Record):
    target: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    length: float = 0.0
    rating: float = -1.0
    strong: bool = False
    action: str = "advance"
    justHit: bool = False
    receiver: int = 0
    forwardSteal: bool = False
