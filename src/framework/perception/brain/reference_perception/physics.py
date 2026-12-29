"""K1 ball and pitch geometry in metres. Tactical clearance and Studio rollout are separate."""

from dataclasses import dataclass

BALL_RADIUS = .095
ROLL_DECELERATION = .30  # positive magnitude, m/s²


@dataclass(frozen=True)
class FieldDetails:
    line_width: float = .05
    post_radius: float = .05
    goal_depth: float = .55
    carpet_border: float = 1.
    corner_radius: float = .75


_DEFAULT = FieldDetails()
# B-Human 2026 field extras. Use our 10 cm boundary line on the large pitch.
_FIELD_DETAILS = {
    (9, 6): FieldDetails(goal_depth=.5, corner_radius=0.),
    (14, 9): FieldDetails(goal_depth=.7, corner_radius=.5),
    (22, 14): FieldDetails(line_width=.10, post_radius=.06, goal_depth=1., carpet_border=1.5, corner_radius=1.),
}


def field_details(length: float, width: float) -> FieldDetails:
    """ROS and MuJoCo supply only the nine planar dimensions, without a preset name."""
    return _FIELD_DETAILS.get((length, width), _DEFAULT)
