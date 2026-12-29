"""Planar geometry independent of strategy and prediction. Positive x points toward the opposing goal, y runs
across the pitch and angles are radians. atan2 returns values in [-pi, pi].
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from geometry_msgs.msg import Pose2D


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a coordinate or velocity to the supplied bounds."""
    return max(low, min(high, value))


def normalize_rad(rad: float) -> float:
    """Wrap radians to [-pi, pi]."""
    return math.atan2(math.sin(rad), math.cos(rad))


def transform_point_2d(point_x: float, point_y: float, origin_x: float,
                       origin_y: float, theta: float) -> tuple[float, float]:
    """Rotate and translate a local point into global coordinates."""
    cos_theta, sin_theta = math.cos(theta), math.sin(theta)
    return (origin_x + point_x * cos_theta - point_y * sin_theta,
            origin_y + point_x * sin_theta + point_y * cos_theta)


def inverse_transform_point_2d(point_x: float, point_y: float, origin_x: float,
                               origin_y: float, theta: float) -> tuple[float, float]:
    """Transform a global point into the specified local frame."""
    dx, dy = point_x - origin_x, point_y - origin_y
    cos_theta, sin_theta = math.cos(theta), math.sin(theta)
    return dx * cos_theta + dy * sin_theta, -dx * sin_theta + dy * cos_theta


def point_segment_distance(point: tuple[float, float], start: tuple[float, float],
                           end: tuple[float, float]) -> float:
    """Shortest distance to a finite segment. Coincident endpoints reduce to point distance."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length2 = dx * dx + dy * dy
    t = (0.0 if length2 < 1e-12 else max(0.0, min(1.0,
         ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length2)))
    return math.hypot(start[0] + t * dx - point[0], start[1] + t * dy - point[1])


def heading_to(from_x: float, from_y: float, to_x: float, to_y: float) -> float:
    """Return the heading from one field point toward another."""
    return math.atan2(to_y - from_y, to_x - from_x)


def map_to_range(value: float, low: float, high: float,
                 out_low: float, out_high: float) -> float:
    """Linearly map a bounded measurement to a score or actuator setting."""
    if high == low:
        return out_high if value >= high else out_low
    fraction = clamp((value - low) / (high - low), 0.0, 1.0)
    return out_low + (out_high - out_low) * fraction


def distance_point_to_segment(point_x: float, point_y: float, start_x: float,
                              start_y: float, end_x: float, end_y: float) -> float:
    """Compute segment distance from scalar coordinates for tactical route scoring."""
    return point_segment_distance((point_x, point_y), (start_x, start_y), (end_x, end_y))


def pose_changed(previous: "Pose2D | None", current: "Pose2D", *,
                 distance: float = 0.12, angle: float = 0.12) -> bool:
    """Check whether position or heading changed beyond the thresholds."""
    return (previous is None
            or math.hypot(current.x - previous.x, current.y - previous.y) > distance
            or abs(normalize_rad(current.theta - previous.theta)) > angle)


def target_direction_in_robot_frame(
    robot_pose: "Pose2D",
    target_x: float,
    target_y: float,
) -> float:
    """Convert a field target to a robot-relative bearing."""
    rel_x_robot, rel_y_robot = inverse_transform_point_2d(
        target_x, target_y, robot_pose.x, robot_pose.y, robot_pose.theta)
    return math.atan2(rel_y_robot, rel_x_robot)


def distance_between_points(
    from_x: float, from_y: float, to_x: float, to_y: float
) -> float:
    """Euclidean distance between two points."""
    return math.hypot(to_x - from_x, to_y - from_y)
