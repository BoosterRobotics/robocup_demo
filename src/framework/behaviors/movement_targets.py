"""Compute approach and retreat targets. Navigation checks reachability."""

import math

from geometry_msgs.msg import Pose2D

from ..navigation import Obstacle, segment_clear
from ..context.domains.field import is_ball_inside_field
from ...param import CHASE_BEHIND_M
from ...utils.geometry import clamp, heading_to


def attack_approach_target(ctx, kick_target: tuple[float, float]) -> Pose2D | None:
    """Choose a legal position behind the ball. Face the ball if it is out of bounds."""
    ball = ctx.ball
    dx, dy = kick_target[0] - ball.field_x, kick_target[1] - ball.field_y
    distance = math.hypot(dx, dy)
    if distance < 1e-3:
        return None
    desired = Pose2D(
        x=ball.field_x - dx / distance * CHASE_BEHIND_M,
        y=ball.field_y - dy / distance * CHASE_BEHIND_M,
        theta=math.atan2(dy, dx),
    )
    target = constrain_approach_target(ctx, desired, obstacles=[])
    if target is not None and not is_ball_inside_field(ball.field_x, ball.field_y, ctx.field):
        target.theta = heading_to(target.x, target.y, ball.field_x, ball.field_y)
    return target


def ball_escape_target(
    ctx, desired: Pose2D, ball: Obstacle, obstacles: list[Obstacle],
) -> Pose2D | None:
    """Inside the exclusion zone, only retreat along clear paths that never get closer to the ball."""
    pose = ctx.self_pose
    bounds = ctx.field.bounds(margin=0.15) if ctx.field is not None else None
    if (not all(math.isfinite(value) for value in (
            pose.x, pose.y, pose.theta, desired.x, desired.y, desired.theta,
            ball.x, ball.y, ball.clearance, *(bounds or ())))
            or (bounds is not None and (bounds[0] >= bounds[1] or bounds[2] >= bounds[3]))):
        return None
    dx, dy = pose.x - ball.x, pose.y - ball.y
    angles = [math.atan2(desired.y - ball.y, desired.x - ball.x), math.atan2(dy, dx)]
    angles.extend(2.0 * math.pi * index / 32 for index in range(32))
    candidates = []
    radius = ball.clearance + 0.05
    for angle in angles:
        x, y = ball.x + radius * math.cos(angle), ball.y + radius * math.sin(angle)
        # A nonnegative derivative of squared distance rules out cutting through the ball.
        if dx * (x - pose.x) + dy * (y - pose.y) < 0.0:
            continue
        if bounds is not None and not (bounds[0] <= x <= bounds[1] and bounds[2] <= y <= bounds[3]):
            continue
        if segment_clear((pose.x, pose.y), (x, y), obstacles):
            candidates.append(Pose2D(x=x, y=y, theta=pose.theta))
    return min(candidates, key=lambda point: (
        math.hypot(point.x - desired.x, point.y - desired.y),
        math.hypot(point.x - pose.x, point.y - pose.y),
    ), default=None)


def constrain_approach_target(
    ctx, desired: Pose2D, *, obstacles: list[Obstacle] | None = None,
) -> Pose2D | None:
    """Keep the ideal approach point if legal. Otherwise try nearby points and the field boundary. The
    navigator checks occupancy and reachability.
    """
    min_x, max_x, min_y, max_y = ctx.field.bounds(margin=0.15)
    obstacles = ctx.obstacles if obstacles is None else obstacles
    if (not all(math.isfinite(value) for value in (
            desired.x, desired.y, desired.theta, ctx.ball.field_x, ctx.ball.field_y,
            min_x, max_x, min_y, max_y))
            or min_x >= max_x or min_y >= max_y):
        return None

    def inside(point):
        return min_x <= point.x <= max_x and min_y <= point.y <= max_y

    if inside(desired):
        return desired
    candidates = []
    for index in range(32):
        angle = 2.0 * math.pi * index / 32
        candidate = Pose2D(x=ctx.ball.field_x + 0.45 * math.cos(angle),
                           y=ctx.ball.field_y + 0.45 * math.sin(angle),
                           theta=desired.theta)
        point = (candidate.x, candidate.y)
        if inside(candidate) and segment_clear(point, point, obstacles):
            candidates.append(candidate)
    if candidates:
        return min(candidates, key=lambda point: (
            math.hypot(point.x - desired.x, point.y - desired.y),
            math.hypot(point.x - ctx.self_pose.x, point.y - ctx.self_pose.y),
        ))
    field_min_x, field_max_x, field_min_y, field_max_y = ctx.field.bounds()
    if (field_min_x <= ctx.ball.field_x <= field_max_x
            and field_min_y <= ctx.ball.field_y <= field_max_y):
        return None
    candidate = Pose2D(x=clamp(desired.x, min_x, max_x),
                       y=clamp(desired.y, min_y, max_y), theta=desired.theta)
    point = (candidate.x, candidate.y)
    obstacles = [Obstacle(ctx.ball.field_x, ctx.ball.field_y, 0.38), *obstacles]
    return candidate if segment_clear(point, point, obstacles) else None
