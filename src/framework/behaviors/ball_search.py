"""Reacquire recent sightings before switching to coordinated scanning and patrol."""

from __future__ import annotations

import math

from geometry_msgs.msg import Pose2D

from ..context.domains.ball.state import BallState, TeamBallState
from ..context.domains.referee.placement import expected_ball_positions
from ..context.domains.referee.state import GameControlState, SetPlay
from ..context import Context
from ..context.domains.field import FieldDimensions
from ...utils.geometry import clamp, heading_to, normalize_rad
from ...param import (
    NAV_FIELD_MARGIN_M, SEARCH_ANGULAR_SPEED, SEARCH_FOCUS_SEC, SEARCH_HEAD_YAW_LIMIT_RAD,
)
from ..navigation import NavigationStatus
from ..perception.brain.reference_perception.coverage import patrol


def search_waypoints(
    self_pose: Pose2D,
    fd: FieldDimensions,
    ball_state: BallState | TeamBallState | None,
    set_phase_ball_pose: Pose2D | None,
    game_state: GameControlState | None,
    team_id: int | None,
    max_waypoints: int = 4,
    *, uncovered=(),
) -> list[Pose2D]:
    """Rank search waypoints using ball memory and game rules."""
    points: list[tuple[float, float, float]] = []

    def add(x: float, y: float, weight: float) -> None:
        if not math.isfinite(x) or not math.isfinite(y):
            return
        margin = 0.35
        points.append((
            clamp(x, -fd.length / 2.0 + margin, fd.length / 2.0 - margin),
            clamp(y, -fd.width / 2.0 + margin, fd.width / 2.0 - margin),
            weight,
        ))

    if ball_state is not None and ball_state.is_known:
        add(ball_state.end_field_x, ball_state.end_field_y, 4.0)
        add(ball_state.field_x, ball_state.field_y, 3.0)
    if set_phase_ball_pose is not None:
        add(set_phase_ball_pose.x, set_phase_ball_pose.y, 2.8)

    if game_state is not None:
        placement_weight = 3.0 if game_state.set_play == SetPlay.NONE else 2.6
        for x, y in expected_ball_positions(fd, game_state, team_id):
            add(x, y, placement_weight)

    for rank, (x, y) in enumerate(uncovered):
        add(x, y, 2. - .1 * rank)
    add(-fd.length / 4.0, 0.0, 1.0)
    add(fd.length / 4.0, 0.0, 1.0)
    add(0.0, fd.width * 0.28, 0.8)
    add(0.0, -fd.width * 0.28, 0.8)

    dedup: dict[tuple[int, int], tuple[float, float, float]] = {}
    for x, y, weight in points:
        key = (round(x * 2), round(y * 2))
        old = dedup.get(key)
        if old is None or weight > old[2]:
            dedup[key] = (x, y, weight)
    ordered = sorted(
        dedup.values(),
        key=lambda item: (-item[2], math.hypot(item[0] - self_pose.x, item[1] - self_pose.y)),
    )
    return [
        Pose2D(x=x, y=y, theta=heading_to(x, y, self_pose.x, self_pose.y))
        for x, y, _ in ordered[:max_waypoints]
    ]


class BallSearchController:
    """Head and body share progress. Only Context supplies historical sightings."""

    def __init__(self, player) -> None:
        self.player = player
        self.omega = SEARCH_ANGULAR_SPEED
        self.focus_duration = SEARCH_FOCUS_SEC
        self.head_yaw_limit = SEARCH_HEAD_YAW_LIMIT_RAD
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.teammates = ()
        self.phase = "idle"
        self.elapsed = 0.0
        self.focus_elapsed = 0.0
        self.waypoints: list[Pose2D] = []
        self.index = 0
        self.accumulated_angle = 0.0
        self.last_theta: float | None = None
        self.target: Pose2D | None = None
        self.focus: Pose2D | None = None
        self.focus_bearing: float | None = None
        self._hint_point: Pose2D | None = None
        self._retargeted_at = -math.inf
        self._blocked_elapsed = 0.0
        self._failed_waypoints = 0

    def _build_waypoints(self, ctx: Context) -> None:
        self.waypoints = search_waypoints(
            self_pose=ctx.self_pose, fd=ctx.field,
            ball_state=ctx.ball_memory,
            set_phase_ball_pose=ctx.set_phase_ball_pose,
            game_state=ctx.game, team_id=ctx.team_id,
            uncovered=patrol(ctx.get("reference.search_coverage", ()), ctx.self_pose, ctx.now, self.teammates),
        ) if ctx.field is not None and ctx.self_pose is not None else []
        self.index = 0
        self.target = None
        self._failed_waypoints = 0

    def _enter(self, phase: str) -> None:
        self.phase = phase
        self.elapsed = 0.0
        self.focus_elapsed = 0.0
        self._blocked_elapsed = 0.0
        self.target = None
        self.focus_bearing = None
        self.last_theta = None
        self.accumulated_angle = 0.0

    def _focus_hint(self, ctx: Context, ball: TeamBallState) -> None:
        # Moving clues must not repeatedly restart the observation phase.
        if self._hint_point is None or self.phase not in ("focus", "walk"):
            self._enter("focus")
        self.focus = Pose2D(x=ball.field_x, y=ball.field_y)
        self._hint_point = Pose2D(x=ball.field_x, y=ball.field_y)
        self.player.stop()
        self._retargeted_at = ctx.now
        self._build_waypoints(ctx)

    def _advance(self, *, failed: bool = False) -> None:
        self.index += 1
        self._failed_waypoints = self._failed_waypoints + 1 if failed else 0
        if self.waypoints and self._failed_waypoints >= len(self.waypoints):
            self.index = 0
            self._failed_waypoints = 0
            self._enter("sweep")
        else:
            self._enter("walk")

    def tick(self, ctx: Context) -> None:
        ball = ctx.ball_memory
        if not self.active:
            self.active = True
            if ball is not None:
                self._focus_hint(ctx, ball)
            else:
                self._enter("sweep")
                if ctx.self_pose is not None:
                    self._build_waypoints(ctx)
        elif ball is None and self._hint_point is not None:
            # Expire old clues so generic search areas remain reachable.
            self.player.stop()
            self._hint_point = None
            self.focus = None
            self._retargeted_at = -math.inf
            self._enter("sweep")
            self._build_waypoints(ctx)
        elif (ball is not None and ctx.now - self._retargeted_at >= 0.75
                and (self._hint_point is None or math.hypot(
                    ball.field_x - self._hint_point.x, ball.field_y - self._hint_point.y) > 0.75)):
            self._focus_hint(ctx, ball)

        self.elapsed += max(0.0, ctx.dt)
        if ctx.self_pose is None:
            self.player.set_velocity(0.0, 0.0, self.omega)
            return
        if self.phase == "focus":
            if ball is None:
                self._enter("sweep")
            else:
                self.focus = Pose2D(x=ball.field_x, y=ball.field_y)
                bearing = normalize_rad(heading_to(
                    ctx.self_pose.x, ctx.self_pose.y, self.focus.x, self.focus.y,
                ) - ctx.self_pose.theta)
                # A rear clue can cross +/- pi at every odometry update.
                # When both directions are nearly equal, finish the same turn.
                if (abs(bearing) > math.pi - .20 and self.focus_bearing is not None
                        and abs(self.focus_bearing) > math.pi - .35):
                    bearing = math.copysign(abs(bearing), self.focus_bearing)
                self.focus_bearing = bearing
                # Keep the body still for visible targets; take the shorter turn for targets behind.
                if abs(bearing) > self.head_yaw_limit:
                    self.player.set_velocity(0.0, 0.0, clamp(bearing, -self.omega, self.omega))
                else:
                    self.player.set_velocity(0.0, 0.0, 0.0)
                    self.focus_elapsed += max(0.0, ctx.dt)
                if self.focus_elapsed >= self.focus_duration or self.elapsed >= 4.0:
                    self._enter("walk")
                return
        if self.phase == "sweep":
            # During a global sweep the body controls yaw and the head changes only pitch.
            self.player.set_velocity(0.0, 0.0, self.omega)
            if self.last_theta is not None:
                delta = normalize_rad(ctx.self_pose.theta - self.last_theta)
                if delta > 0.0:
                    self.accumulated_angle += delta
            self.last_theta = ctx.self_pose.theta
            if self.accumulated_angle >= 2.0 * math.pi or self.elapsed >= 12.0:
                self.player.stop()
                if ctx.get("reference.search_coverage"):
                    self._build_waypoints(ctx)
                self._enter("walk")
            return
        if not self.waypoints:
            self._build_waypoints(ctx)
        if not self.waypoints:
            self._enter("sweep")
            self.player.set_velocity(0.0, 0.0, self.omega)
            return
        if self.index >= len(self.waypoints) and ctx.get("reference.search_coverage"):
            self._build_waypoints(ctx)
        point = self.waypoints[self.index % len(self.waypoints)]
        self.focus = point
        if self.phase == "inspect":
            self.player.set_velocity(0.0, 0.0, 0.0)
            if self.elapsed >= self.focus_duration:
                self._advance()
            return
        if self.target is None:
            distance = math.hypot(point.x - ctx.self_pose.x, point.y - ctx.self_pose.y)
            # Stop short of each candidate to avoid walking past the ball.
            ratio = max(0.0, distance - 0.65) / max(distance, 1e-6)
            x = ctx.self_pose.x + (point.x - ctx.self_pose.x) * ratio
            y = ctx.self_pose.y + (point.y - ctx.self_pose.y) * ratio
            if ctx.field is not None:
                x_min, x_max, y_min, y_max = ctx.field.bounds(margin=NAV_FIELD_MARGIN_M)
                x, y = clamp(x, x_min, x_max), clamp(y, y_min, y_max)
            self.target = Pose2D(x=x, y=y, theta=heading_to(x, y, point.x, point.y))
        result = self.player._walk_to(ctx, self.target, avoid_ball=False)
        status = result.status
        if status == NavigationStatus.ARRIVED:
            self._enter("inspect")
        elif status == NavigationStatus.FAILED:
            self._blocked_elapsed += max(0.0, ctx.dt)
            if self._blocked_elapsed >= 2.0:
                self.player.stop()
                self._advance(failed=True)
        else:
            self._blocked_elapsed = 0.0
        if self.elapsed >= 20.0:
            self.player.stop()
            self._advance(failed=True)
