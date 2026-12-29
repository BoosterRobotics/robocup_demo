"""Store only newer sightings. Never feed a prediction back as a fresh observation."""

import math
from dataclasses import dataclass, replace

from .....param import SEARCH_MEMORY_SEC
from ... import Context
from .prediction import propagate_ball
from .state import BallState, TeamBallState


@dataclass(frozen=True)
class SearchObservation:
    ball: BallState | TeamBallState
    observed_at: float  # Actual sighting time for expiry and ordering
    updated_at: float   # Frame time of the stored position for further propagation
    source: str


class BallMemoryObserver:
    def __init__(self, *, deceleration=None) -> None:
        self.deceleration = deceleration
        self.memory: SearchObservation | None = None
        self.memory_duration = SEARCH_MEMORY_SEC
        self._observations_after = -math.inf

    def register_context(self, context: Context) -> None:
        context.register("ball_memory")

    def update(self, ctx: Context) -> None:
        if ctx.get("reference.active") is not None and ctx.game and ctx.game.players_per_team == 5:
            # MatchStrategy supplies the clock-corrected estimate after fusion.
            self.memory = None
            ctx.set("ball_memory", None)
            return
        self.observe(ctx)

    def observe(self, ctx, floor=-math.inf, *, rejected_local_stamp=-math.inf):
        # A delayed independent report can disprove an exposure already
        # cached on the previous tick. Keep any separate team sighting.
        if self.memory is not None and (self.memory.observed_at < floor or (
                self.memory.source in ("self", "self_memory")
                and abs(self.memory.observed_at - rejected_local_stamp) <= 1e-6)):
            self.memory = None
        # MatchObserver handles clock resets, placement and localization changes.
        if ctx.match.ball_replaced or ctx.game is None:
            self.memory = None
            self._observations_after = ctx.now
        elif ctx.match.ball_stopped and self.memory is not None:
            ball = self.memory.ball
            self.memory = replace(self.memory, ball=replace(
                ball, vel_x=0.0, vel_y=0.0,
                end_field_x=ball.field_x, end_field_y=ball.field_y,
            ))
        if ctx.game is None:
            ctx.set("ball_memory", None)
            return
        self._observations_after = max(self._observations_after, floor)
        self._observe(ctx, rejected_local_stamp)
        ctx.set("ball_memory", self._predict(ctx))

    def _observe(self, ctx: Context, rejected_local_stamp) -> None:
        local, team = ctx.ball, ctx.team_ball
        candidates = []
        if (local is not None and local.is_known and local.is_position_consistent
                and abs(ctx.now - local.age - rejected_local_stamp) > 1e-6):
            candidates.append((local, "self" if local.is_currently_detected else "self_memory",
                               self.memory_duration))
        if team is not None and team.is_known:
            candidates.insert(1 if candidates and local.is_currently_detected else 0,
                              (team, team.source, 2.0))
        for ball, source, max_age in candidates:
            if not all(math.isfinite(value) for value in (
                ball.field_x, ball.field_y, ball.vel_x, ball.vel_y,
                ball.end_field_x, ball.end_field_y, ball.confidence, ball.age,
            )) or ball.confidence < 0.05 or not 0.0 <= ball.age <= max_age:
                continue
            observed_at = ctx.now - ball.age
            if observed_at < self._observations_after:
                continue
            # A prediction or confidence update must not renew the observation. Allow for clock rounding.
            if self.memory is not None and observed_at <= self.memory.observed_at + 1e-6:
                continue
            self.memory = SearchObservation(replace(ball), observed_at, ctx.now, source)
            return

    def _predict(self, ctx: Context) -> TeamBallState | None:
        observation = self.memory
        if observation is None:
            return None
        age = ctx.now - observation.observed_at
        if not 0.0 <= age < self.memory_duration:
            self.memory = None
            return None
        ball = observation.ball
        elapsed = ctx.now - observation.updated_at
        x, y, vx, vy = propagate_ball(
            ball.field_x, ball.field_y, ball.vel_x, ball.vel_y,
            elapsed, field_dimensions=ctx.field,
            deceleration=self.deceleration if self.deceleration is not None else 1.1,
        )
        return TeamBallState(
            is_known=True, field_x=x, field_y=y, vel_x=vx, vel_y=vy,
            end_field_x=ball.end_field_x, end_field_y=ball.end_field_y,
            confidence=ball.confidence * math.exp(-elapsed / 4.0),
            age=age, source=observation.source,
        )
