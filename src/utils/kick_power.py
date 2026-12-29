"""Map tactical kick distance to SDK VisualKick power."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..param import (
    DEFAULT_KICK_DISTANCE,
    VISUAL_KICK_POWER_SCALE,
    VISUAL_PASS_MAX_POWER,
    VISUAL_PASS_METERS_PER_POWER,
    VISUAL_PASS_MIN_POWER,
    VISUAL_SHOT_MAX_POWER,
    VISUAL_SHOT_METERS_PER_POWER,
    VISUAL_SHOT_MIN_POWER,
)
from .geometry import clamp

if TYPE_CHECKING:
    from ..framework.perception.brain.strategy.utils.visual_avoidance import ApproachConstraint


@dataclass(frozen=True)
class PlannedKick:
    speed: float
    strong: bool
    just_hit: bool
    avoidance_side: int
    token: int = 0
    intercept_seconds: float = 0.0
    approach: ApproachConstraint | None = None
    arm_mask: int = 0
    duel_path: str = ""


_VISUAL_SHOT_ACTIONS = {"shoot", "clear"}


def visual_kick_power(action: str, kick_distance: float) -> float:
    """Convert desired ball travel to SDK VisualKick power."""
    distance = _positive_distance_or_default(kick_distance)
    if action in _VISUAL_SHOT_ACTIONS:
        base_power = clamp(
            distance / VISUAL_SHOT_METERS_PER_POWER,
            VISUAL_SHOT_MIN_POWER,
            VISUAL_SHOT_MAX_POWER,
        )
    else:
        base_power = clamp(
            distance / VISUAL_PASS_METERS_PER_POWER,
            VISUAL_PASS_MIN_POWER,
            VISUAL_PASS_MAX_POWER,
        )
    return base_power * VISUAL_KICK_POWER_SCALE


def _positive_distance_or_default(kick_distance: float) -> float:
    """Return a positive distance for power selection."""
    distance = float(kick_distance)
    if math.isfinite(distance) and distance > 0.0:
        return distance
    return DEFAULT_KICK_DISTANCE
