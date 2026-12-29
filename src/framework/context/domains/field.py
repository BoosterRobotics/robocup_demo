"""Pitch dimensions and boundary rules."""

import math
from dataclasses import dataclass

from ...perception.brain.reference_perception.physics import field_details


@dataclass
class FieldDimensions:
    """Field geometry in meters shared by positioning, READY rules, placement checks and visualization."""

    length: float
    width: float
    penaltyDist: float
    goalWidth: float
    circleRadius: float
    penaltyAreaLength: float
    penaltyAreaWidth: float
    goalAreaLength: float
    goalAreaWidth: float

    def bounds(self, margin: float = 0.0) -> tuple[float, float, float, float]:
        """Return rectangular bounds inset by the caller's chosen margin."""
        return (
            -self.length / 2.0 + margin, self.length / 2.0 - margin,
            -self.width / 2.0 + margin, self.width / 2.0 - margin,
        )


def is_ball_inside_field(ball_x: float, ball_y: float, field: FieldDimensions, *, radius: float = .11) -> bool:
    """The whole ball must cross the outer edge. Include its radius and half the line width."""
    min_x, max_x, min_y, max_y = field.bounds()
    if (not all(math.isfinite(value) for value in (min_x, max_x, min_y, max_y))
            or min_x >= max_x or min_y >= max_y):
        return False
    clearance = radius + field_details(field.length, field.width).line_width / 2
    return (min_x <= ball_x + clearance
            and ball_x - clearance <= max_x
            and min_y <= ball_y + clearance
            and ball_y - clearance <= max_y)
