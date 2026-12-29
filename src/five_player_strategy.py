"""Adapt perception observations and Player actions to the reference five-player strategy."""

import secrets
from pathlib import Path

from .framework.context.domains.ball.memory import BallMemoryObserver
from .framework.context.domains.ball.prediction import predict_ball_end
from .framework.context.domains.ball.state import TeamBallState
from .framework.perception.brain.strategy import MatchPolicy, Session, load_policy
from .framework.perception.brain.strategy._runtime import copy_value
from .match.attention import Attention
from .match.decision import Action, Decision
from .match.inputs import BallInput, collect_obstacles, collect_peers, make_frame

__all__ = ["Action", "Decision", "MatchStrategy"]


class MatchStrategy:
    """Adapt one player's context to the tactics engine and publish its observations."""

    def __init__(
        self,
        *,
        camera_half_view: float | None = None,
        platform: str | None = None,
        policy: MatchPolicy | None = None,
    ):
        self._platform = platform
        self.session_policy = policy
        self._camera_half_view = camera_half_view
        self.session = Session(session=secrets.randbelow(2**32 - 1) + 1)
        self.search_memory = BallMemoryObserver()
        self.attention = Attention()
        self.last_frame = None
        self.last_decision = None
        self.last_skill = "idle"
        self._ball_input = BallInput()

    def _publish_world(self, ctx, world):
        # Expose a snapshot only. Never copy a team estimate into the local
        # kick observation or re-broadcast it as a sighting of our own.
        data = self.session.data
        team = TeamBallState(sample_count=data.teamBallSamples, disagreement=data.teamBallAmbiguous)
        if world and world.team_ball:
            b = world.team_ball
            end_x, end_y = predict_ball_end(
                b.x, b.y, b.vx, b.vy, deceleration=self.session.decelerationMps2, field_dimensions=ctx.field
            )
            team = TeamBallState(
                is_known=True,
                field_x=b.x,
                field_y=b.y,
                vel_x=b.vx,
                vel_y=b.vy,
                end_field_x=end_x,
                end_field_y=end_y,
                age=ctx.now - b.seen,
                confidence=data.teamBallConfidence,
                source="team",
                position_variance=data.teamBallVariance,
                sample_count=data.teamBallSamples,
                cluster_size=b.sources,
                disagreement=data.teamBallSamples > b.sources,
            )
        ctx.register("team_ball")
        ctx.register("ball_memory")
        ctx.set("team_ball", team)
        if world is None:
            self.search_memory.memory = None
            ctx.set("ball_memory", None)
        else:
            self.search_memory.observe(
                ctx, self.session.world.ball_floor, rejected_local_stamp=self.session.rejected_ball_stamp
            )

    def suspend(self, now):
        """Observe a missing referee frame without discarding the session."""
        self.last_skill = "suspended"
        self.last_decision = None
        if self.last_frame is not None:
            f = copy_value(self.last_frame)
            f.now, f.state, f.roster = now, 0, 0
            f.motionReady, f.kicking, f.known, f.detected = False, False, False, False
            f.ballUsable, f.flightSample, f.visualExecuting = False, None, False
            self.session.step(f)

    def sent(self):
        """Commit only snapshots actually sent on the team socket."""
        self.session.confirmSend()

    def _publish_associations(self, ctx):
        """Update camera tracks only after the current tick's visual/radio association."""
        tracker = ctx.get("reference.visual_tracker")
        if tracker is not None:
            associations = getattr(self.session, "visualAssociations_", {})
            for track in tracker.tracks:
                track.teammate = associations.get(track.track_id, 0)

    def step(
        self,
        ctx,
        keeper,
        kicking,
        *,
        simulation=False,
        execution=(0, 0, 0),
        backend="bhuman",
        motion_ready=True,
        kick_speed_supported=True,
        visual_acknowledged=None,
        visual_cancel_pending=False,
        upright=True,
        visual_executing=False,
        executed_plan_ns=None,
        kick_step=None,
        monotonic_ns=None,
    ) -> Decision:
        """Run one strategy tick. The caller executes and broadcasts the result."""
        if self.session.policy_override is None:
            platform = self._platform or ("studio" if simulation else "k1")
            self.session.policy_override = self.session_policy or load_policy(
                Path(__file__).resolve().parents[1] / "config", platform
            )
        deceleration = self.session.policy_override.prediction_deceleration
        self.search_memory.deceleration = deceleration
        f = make_frame(ctx, keeper, self.last_frame, simulation=simulation, monotonic_ns=monotonic_ns)
        f.kicking = kicking
        f.visualExecuting = visual_executing
        f.executedPlanNs = executed_plan_ns
        f.kickStep = kick_step
        f.usesBHuman = backend == "bhuman"
        f.motionReady = motion_ready and ctx.field is not None and ctx.self_pose is not None
        f.kickSpeedSupported = kick_speed_supported
        f.visualAcknowledged = visual_acknowledged
        f.visualCancelPending = visual_cancel_pending
        f.upright = upright
        f.adoptedToken, f.requestNs, f.startNs = execution

        reference_ball = self._ball_input.update(ctx, f, deceleration)
        peers = collect_peers(ctx, f.monotonicNs, simulation=f.simulation)
        obstacles = collect_obstacles(ctx)
        self.last_frame = copy_value(f)
        camera = getattr(ctx, "camera", None)
        self.session.config.cameraHalfView = (
            camera.horizontal_half_view if camera is not None else self._camera_half_view
        )
        timing = ctx.get("reference.timing")
        decision = self.session.step(f, peers, obstacles, timing=timing)
        self.last_decision = decision
        self.last_skill = decision.skill
        self._publish_associations(ctx)
        result = Decision.from_strategy(decision)
        result.limited = f.limited
        result.apply_restart_limits(f, self.session)
        self.attention.update(self.session, f, result)
        world = self.session.world.current
        if reference_ball and ctx.game.players_per_team == 5:
            self._publish_world(ctx, world)
        if world is not None:
            result.teammates = world.teammates
        return result
