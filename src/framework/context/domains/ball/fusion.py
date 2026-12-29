"""Filter and cluster local and teammate sightings, then weight samples in the best cluster."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace

from geometry_msgs.msg import Pose2D

from .....utils.geometry import clamp
from ....communication import TeammateState
from ..referee.state import GameState
from .prediction import predict_ball_end
from .state import BallState, TeamBallState


@dataclass(frozen=True, eq=False)
class _Observation:
    """Field observation. Object identity distinguishes samples; quality determines weight."""

    x: float
    y: float
    confidence: float
    variance: float
    age: float
    source: str

    @property
    def weight(self) -> float:
        return self.confidence / self.variance


def _collect(
    ball: BallState | None,
    teammates: Iterable[TeammateState],
    now: float,
    stale_sec: float,
) -> list[_Observation]:
    # Use local tracker quality. Discount teammate positions by distance and time since receipt.
    candidates: list[_Observation] = []
    if (
        ball is not None
        and ball.is_known
        and ball.is_position_consistent
        and math.isfinite(ball.vel_x)
        and math.isfinite(ball.vel_y)
    ):
        candidates.append(
            _Observation(
                ball.field_x,
                ball.field_y,
                ball.confidence,
                ball.position_variance,
                ball.age,
                "self" if ball.is_currently_detected else "self_memory",
            )
        )
    for mate in teammates:
        if not mate.available or not mate.ball_valid:
            continue
        distance = math.hypot(
            mate.ball_field_x - mate.pose_x, mate.ball_field_y - mate.pose_y
        )
        candidates.append(
            _Observation(
                mate.ball_field_x,
                mate.ball_field_y,
                0.5,  # Use moderate confidence for hints with no reported detection score.
                0.03 + 0.015 * distance * distance,
                now - mate.received_at,
                f"p{mate.player_id}",
            )
        )

    observations = []
    for obs in candidates:
        if not 0.0 <= obs.age <= stale_sec:
            continue
        if not all(map(math.isfinite, (obs.x, obs.y, obs.confidence, obs.variance))):
            continue
        confidence = clamp(obs.confidence, 0.0, 1.0) * math.exp(-obs.age / stale_sec)
        if confidence > 0.02:
            observations.append(
                replace(obs, confidence=confidence, variance=max(0.01, obs.variance))
            )
    return observations


def _average(cluster: list[_Observation], field: str) -> float:
    return sum(getattr(obs, field) * obs.weight for obs in cluster) / sum(obs.weight for obs in cluster)


def _cluster(observations: list[_Observation], distance: float) -> list[list[_Observation]]:
    clusters: list[list[_Observation]] = []
    for obs in observations:
        nearest = None
        best_distance = distance
        for cluster in clusters:
            separation = math.hypot(obs.x - _average(cluster, "x"), obs.y - _average(cluster, "y"))
            if separation < best_distance:
                nearest, best_distance = cluster, separation
        if nearest is None:
            clusters.append([obs])
        else:
            nearest.append(obs)
    return clusters


def fuse_team_ball(ball: BallState | None, teammates: Iterable[TeammateState], now: float,
                   stale_sec: float = 2.0, cluster_distance: float = 0.75,
                   disagreement_distance: float = 1.1) -> TeamBallState:
    """Apply the same quality gate to all sources. Never resurrect a rejected local estimate."""
    observations = _collect(ball, teammates, now, stale_sec)
    if not observations:
        return TeamBallState()
    best = max(
        _cluster(observations, cluster_distance),
        key=lambda cluster: (
            len(cluster),
            sum(obs.weight for obs in cluster),
            max(obs.confidence for obs in cluster),
        ),
    )
    x, y, confidence, variance = (
        _average(best, field) for field in ("x", "y", "confidence", "variance")
    )
    # Only the local tracker measures velocity. Do not extrapolate a teammate-only cluster.
    has_local = any(obs.source in ("self", "self_memory") for obs in best)
    vx, vy = (ball.vel_x, ball.vel_y) if ball is not None and has_local else (0.0, 0.0)
    end_x, end_y = predict_ball_end(x, y, vx, vy)
    return TeamBallState(
        is_known=True, field_x=x, field_y=y, vel_x=vx, vel_y=vy,
        end_field_x=end_x, end_field_y=end_y, confidence=confidence,
        position_variance=variance, age=min(obs.age for obs in best),
        source=max(best, key=lambda obs: obs.weight).source,
        sample_count=len(observations), cluster_size=len(best),
        disagreement=any(
            math.hypot(obs.x - x, obs.y - y) > disagreement_distance
            for obs in observations if obs not in best
        ),
    )


class TeamBallObserver:
    """Keep only SET placement across frames. Team fusion is stateless."""

    def __init__(self) -> None:
        self._set_phase_ball_pose = None

    def register_context(self, context) -> None:
        context.register("team_ball", TeamBallState())
        context.register("set_phase_ball_pose")

    def update(self, ctx) -> None:
        teammates = (
            mate for pid, mate in ctx.teammates.items()
            if mate.team_id == ctx.team_id and pid != ctx.player_id
        )
        if ctx.get("reference.active") is not None and ctx.game and ctx.game.players_per_team == 5:
            # Only the session can validate RDT clocks, sequence and origin.
            ctx.set("team_ball", TeamBallState())
        else:
            now = ctx.now if ctx.get("studio.simulation") else time.time()
            ctx.set("team_ball", fuse_team_ball(ctx.ball, teammates, now))

        # Refresh during SET and freeze on exit. Reset on lost ball, INITIAL, missing referee or placement.
        game_state = ctx.game.state if ctx.game else None
        if game_state in (None, GameState.INITIAL):
            self._set_phase_ball_pose = None
        elif game_state == GameState.SET:
            self._set_phase_ball_pose = (
                Pose2D(x=ctx.ball.field_x, y=ctx.ball.field_y)
                if ctx.ball is not None and ctx.ball.is_known else None
            )
        elif ctx.match.repositioned:
            self._set_phase_ball_pose = None
        ctx.set_phase_ball_pose = self._set_phase_ball_pose
