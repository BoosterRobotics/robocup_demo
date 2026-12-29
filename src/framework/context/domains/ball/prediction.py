"""Predict rolling motion during short gaps and estimate the stopping point for pursuit and search. Assume
constant friction along the velocity vector: distance = v*t - a*t**2/2 until the ball stops at v**2/(2*a).
Teammate reports supply position hints only. This model targets short windows of roughly 1 to 4 seconds.
"""

from __future__ import annotations

import math

from ..field import FieldDimensions


def clip_to_field(
    x: float,
    y: float,
    field_dimensions: FieldDimensions | None,
    margin: float = 0.08,
) -> tuple[float, float]:
    """Clamp the prediction to the optional field bounds plus a margin so real rolls across a line are not
    clipped too early.
    """
    if field_dimensions is None:
        return x, y
    return (
        max(-field_dimensions.length / 2.0 - margin, min(field_dimensions.length / 2.0 + margin, x)),
        max(-field_dimensions.width / 2.0 - margin, min(field_dimensions.width / 2.0 + margin, y)),
    )


def propagate_ball(
    x: float,
    y: float,
    vx: float,
    vy: float,
    dt: float,
    deceleration: float = 1.1,
    stationary_speed_threshold: float = 0.08,
    max_prediction_time: float = 4.0,
    field_dimensions: FieldDimensions | None = None,
) -> tuple[float, float, float, float]:
    """Advance field position and velocity by dt seconds under constant deceleration. Limit extrapolation to
    max_prediction_time. Nonpositive intervals leave position and velocity unchanged.
    """
    if dt <= 0.0:
        return x, y, vx, vy

    speed = math.hypot(vx, vy)
    if speed < stationary_speed_threshold:
        return x, y, 0.0, 0.0

    stop_time = speed / deceleration
    t = min(dt, stop_time, max_prediction_time)
    distance = speed * t - 0.5 * deceleration * t * t
    ux, uy = vx / speed, vy / speed
    new_x, new_y = clip_to_field(x + ux * distance, y + uy * distance, field_dimensions)
    new_speed = max(0.0, speed - deceleration * t)
    if new_speed < stationary_speed_threshold:
        return new_x, new_y, 0.0, 0.0
    return new_x, new_y, ux * new_speed, uy * new_speed


def predict_ball_end(
    x: float,
    y: float,
    vx: float,
    vy: float,
    deceleration: float = 1.1,
    stationary_speed_threshold: float = 0.08,
    max_prediction_time: float = 4.0,
    field_dimensions: FieldDimensions | None = None,
) -> tuple[float, float]:
    """Predict the endpoint at rest or at the horizon, whichever comes first. Search and visualization share
    this estimate.
    """
    end_x, end_y, _, _ = propagate_ball(
        x, y, vx, vy,
        dt=max_prediction_time,
        deceleration=deceleration,
        stationary_speed_threshold=stationary_speed_threshold,
        max_prediction_time=max_prediction_time,
    )
    return clip_to_field(end_x, end_y, field_dimensions)
