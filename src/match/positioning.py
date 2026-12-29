"""Target poses for READY and the basic (non-reference) strategy."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from geometry_msgs.msg import Pose2D

from ..formation import slot_homes
from ..framework.context import Context
from ..framework.context.domains.team import resolve_active_player_ids_for_team
from ..framework.perception.brain.strategy.utils.set_play import restart_clearance
from ..param import (
    ARRIVE_DIST,
    FORWARD_SUPPORT_RETREAT_M,
    MIDFIELDER_SUPPORT_MARGIN_M,
    MIDFIELDER_SUPPORT_SIDE_M,
    STRATEGY_FIELD_MARGIN_M,
    SUPPORT_DIST_M,
    TEAMMATE_STALE_SEC,
)
from ..utils.geometry import clamp, heading_to
from .roles import ball_position_for_team, select_keeper

if TYPE_CHECKING:
    from ..strategy import StrategyState


def clamp_position_to_field(ctx: Context, x: float, y: float) -> tuple[float, float]:
    """Clamp position inside the field with the tactical margin. Leave yaw unchanged."""
    min_x, max_x, min_y, max_y = ctx.field.bounds(margin=STRATEGY_FIELD_MARGIN_M)
    return float(clamp(x, min_x, max_x)), float(clamp(y, min_y, max_y))


def make_ball_facing_pose(ctx: Context, x: float, y: float) -> Pose2D:
    """Return an in-bounds pose facing the ball, or yaw zero if unknown."""
    x, y = clamp_position_to_field(ctx, x, y)
    ball_position = ball_position_for_team(ctx)
    return Pose2D(
        x=x,
        y=y,
        theta=heading_to(x, y, *ball_position) if ball_position is not None else 0.0,
    )


def ready_pose(ctx: Context) -> Pose2D | None:
    """Use fixed READY slots. In 3v3: 1 attacks, 2 supports and 3 keeps goal."""
    if ctx.field is None or ctx.game is None:
        return None
    ids = resolve_active_player_ids_for_team(
        ctx.player_id,
        ctx.team_id,
        ctx.game,
        ctx.teammates,
        teammate_stale_sec=TEAMMATE_STALE_SEC,
        now=ctx.now if ctx.get("studio.simulation") else None,
    )
    if ctx.player_id not in ids:
        return None
    fd = ctx.field
    goalkeeper_id = select_keeper(ctx)
    if goalkeeper_id is None and len(ids) > 1 and ctx.game.players_per_team != 3:
        goalkeeper_id = ids[0]
    if ctx.player_id == goalkeeper_id and (len(ids) > 1 or ctx.game.players_per_team in (3, 5)):
        x, y = -fd.length / 2.0 + fd.goalAreaLength + 0.25, 0.0
    elif ctx.game.players_per_team == 5:
        # Keep READY shirts apart even before teammate communication starts.
        field_ids = [pid for pid in range(1, 6) if pid != goalkeeper_id]
        if ctx.player_id not in field_ids:
            return None
        index = field_ids.index(ctx.player_id)
        x, y = slot_homes(fd, 1)[index]
        if index == 1:
            ours = ctx.game.is_restart_for_team(ctx.team_id)
            x = -fd.circleRadius * (0.95 if ours else 1.6)
        elif index == 3:
            x, y = -fd.length * 0.20, fd.width * 0.24
    else:
        field_ids = [pid for pid in ids if pid != goalkeeper_id]
        # Do not move configured 3v3 slots when players are penalized or offline.
        if ctx.game.players_per_team == 3:
            index = ctx.player_id - 1
        else:
            index = field_ids.index(ctx.player_id) if ctx.player_id in field_ids else 0
        ours = ctx.game.is_restart_for_team(ctx.team_id)
        x = -max(
            fd.circleRadius * (0.95 if ours else 1.6),
            fd.length * (0.12 if ours else 0.20),
        )
        side = min(fd.width / 2.0 - 0.45, max(0.9, fd.width * 0.30))
        x, y = (
            x - (fd.length * 0.16 if index else 0.0),
            (1 if index % 2 else -1) * side if index else 0.0,
        )
    x, y = clamp_position_to_field(ctx, x, y)
    return Pose2D(x=x, y=y, theta=0.0)


def guard_pose(ctx: Context) -> Pose2D | None:
    """Track the ball laterally in front of the goal area while facing it."""
    if ctx.field is None:
        return None
    fd, ball_position = ctx.field, ball_position_for_team(ctx)
    goal_x = -fd.length / 2.0
    y = 0.0
    if ball_position is not None:
        y = clamp(
            ball_position[1] * 0.35,
            -fd.goalAreaWidth / 2.0 + 0.15,
            fd.goalAreaWidth / 2.0 - 0.15,
        )
    return make_ball_facing_pose(ctx, goal_x + fd.goalAreaLength + 0.25, y)


def support_pose(ctx: Context, store: StrategyState) -> Pose2D | None:
    """Support behind the ball toward our goal. Limit 3v3 retreat by jersey and stay behind halfway."""
    if ctx.field is None:
        return None
    fd, ball_position = ctx.field, ball_position_for_team(ctx)
    if ctx.game is not None and ctx.game.players_per_team == 5:
        target = store.formation.targets.get(ctx.player_id)
        return make_ball_facing_pose(ctx, *target) if target is not None else None
    goal_x = -fd.length / 2.0
    if ball_position is None:
        x, y = -fd.length * 0.2, 0.0
    else:
        dx, dy = goal_x - ball_position[0], -ball_position[1]
        length = max(math.hypot(dx, dy), 1e-6)
        x = ball_position[0] + SUPPORT_DIST_M * dx / length
        y = ball_position[1] + SUPPORT_DIST_M * dy / length
    if ctx.game is not None and ctx.game.players_per_team == 3:
        if ctx.player_id == 1:
            x = max(x, -FORWARD_SUPPORT_RETREAT_M)
        elif ctx.player_id == 2:
            x = max(x, goal_x + fd.penaltyAreaLength + MIDFIELDER_SUPPORT_MARGIN_M)
            if store.attacker_id == 3 and ball_position is not None:
                # Prefer positive y to avoid flipping sides as the ball crosses the center axis.
                y = ball_position[1] + MIDFIELDER_SUPPORT_SIDE_M
                if y > fd.width / 2.0 - STRATEGY_FIELD_MARGIN_M:
                    y = ball_position[1] - MIDFIELDER_SUPPORT_SIDE_M
    return make_ball_facing_pose(ctx, min(x, 0.0), y)


def restart_defense_pose(ctx: Context, ball: tuple[float, float]) -> Pose2D | None:
    """Defend throws in 3v3: 1 blocks the lane, 2 covers the middle, 3 guards goal."""
    if ctx.field is None:
        return None
    goal_x = -ctx.field.length / 2.0
    if ctx.player_id == 1:
        # Block the line from ball to own goal just outside the exclusion circle.
        return _restart_circle_pose(ctx, ball, (goal_x, 0.0))
    if ctx.player_id == 2:
        target = make_ball_facing_pose(ctx, goal_x + ctx.field.penaltyAreaLength, 0.0)
    else:
        target = guard_pose(ctx)
        if target is None:
            return None

    # Even a fixed defensive slot must respect the restart distance.
    if math.dist(ball, (target.x, target.y)) < restart_clearance(ctx.field.circleRadius) + ARRIVE_DIST:
        return _restart_circle_pose(ctx, ball, (target.x, target.y))
    return target


def retreat_pose(ctx: Context) -> Pose2D | None:
    """Without a formation, retreat only if too close to the ball."""
    ball = ball_position_for_team(ctx)
    # Use the last SET sighting for retreat only, never to reposition the team.
    if ball is None and ctx.set_phase_ball_pose is not None:
        ball = (ctx.set_phase_ball_pose.x, ctx.set_phase_ball_pose.y)
    if ball is None or ctx.self_pose is None or ctx.field is None:
        return None
    position = (ctx.self_pose.x, ctx.self_pose.y)
    if math.dist(position, ball) >= restart_clearance(ctx.field.circleRadius):
        return None
    return _restart_circle_pose(ctx, ball, position)


def _restart_circle_pose(
    ctx: Context, ball: tuple[float, float], toward: tuple[float, float]
) -> Pose2D | None:
    """Choose the closest legal point on the retreat circle, allowing for arrival tolerance."""
    bx, by = ball
    radius = restart_clearance(ctx.field.circleRadius) + ARRIVE_DIST
    angle = heading_to(bx, by, *toward)
    candidate_positions = [(bx + radius * math.cos(angle), by + radius * math.sin(angle))]
    min_x, max_x, min_y, max_y = ctx.field.bounds(margin=STRATEGY_FIELD_MARGIN_M)
    # Use circle-boundary intersections. Simple clamping can put us back inside the exclusion zone.
    for x in (min_x, max_x):
        remain = radius**2 - (x - bx) ** 2
        if remain >= 0.0:
            candidate_positions.extend((x, by + sign * math.sqrt(remain)) for sign in (-1, 1))
    for y in (min_y, max_y):
        remain = radius**2 - (y - by) ** 2
        if remain >= 0.0:
            candidate_positions.extend((bx + sign * math.sqrt(remain), y) for sign in (-1, 1))
    candidate_positions = [
        (x, y) for x, y in candidate_positions if min_x <= x <= max_x and min_y <= y <= max_y
    ]
    if not candidate_positions:
        return None
    x, y = min(candidate_positions, key=lambda position: math.dist(position, toward))
    return Pose2D(x=float(x), y=float(y), theta=heading_to(x, y, bx, by))
