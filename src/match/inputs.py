"""Convert a read-only match context into the strategy frame and peer observations."""

import math
import time
from dataclasses import fields

from ..framework.context.domains.ball.prediction import propagate_ball
from ..framework.context.domains.field import is_ball_inside_field
from ..framework.context.domains.health import assess
from ..framework.context.domains.referee.link import controller_status
from ..framework.context.domains.referee.state import GamePhase, GameState, Penalty, SetPlay
from ..framework.perception.brain.reference_perception.physics import BALL_RADIUS
from ..framework.perception.brain.reference_perception.timeline import relative
from ..framework.perception.brain.strategy import adapter
from ..framework.perception.brain.strategy._runtime import copy_value
from ..framework.perception.brain.strategy.strategy import Pitch
from ..framework.perception.brain.strategy.strategy import Pose2D as StrategyPose
from ..framework.perception.brain.strategy.utils.active_player import seenThreshold
from ..framework.perception.brain.strategy.utils.play_ball.team_colors import studio_shirt_colors

_STATES = (
    GameState.INITIAL,
    GameState.READY,
    GameState.SET,
    GameState.PLAYING,
    GameState.FINISHED,
)
_RESTARTS = (
    SetPlay.NONE,
    SetPlay.DIRECT_FREE_KICK,
    SetPlay.INDIRECT_FREE_KICK,
    SetPlay.PENALTY_KICK,
    SetPlay.THROW_IN,
    SetPlay.GOAL_KICK,
    SetPlay.CORNER_KICK,
)
_PITCH_FIELDS = tuple(item.name for item in fields(Pitch))


def make_frame(ctx, keeper, previous, *, simulation, monotonic_ns) -> adapter.Frame:
    """Keep the last coordinate system on missing input, but inhibit motion and kicks."""
    game, field, pose = ctx.game, ctx.field, ctx.self_pose
    geometry_ready = field is not None and pose is not None
    if field is not None:
        pitch = Pitch(*(getattr(field, name) for name in _PITCH_FIELDS))
    else:
        pitch = copy_value(previous.pitch) if previous is not None else Pitch()
    if pose is None:
        pose = previous.pose if previous is not None else StrategyPose()
    roster = sum(
        1 << i for i in range(1, min(5, game.players_per_team) + 1) if game.is_active_player(ctx.team_id, i)
    )
    f = adapter.Frame(
        pitch=pitch,
        pose=StrategyPose(pose.x, pose.y, pose.theta),
        now=ctx.now,
        self_id=ctx.player_id,
        team=ctx.team_id,
        keeper=keeper or 0,
        roster=roster,
        state=_STATES.index(game.state),
        restart=_RESTARTS.index(game.set_play),
        kickingTeam=game.kicking_team,
        penalty=game.is_penalty_kick() or game.is_penalty_shootout(),
        shootout=game.is_penalty_shootout(),
        stopped=game.is_stopped() or game.is_timeout(),
        secondary=game.secondary_time,
        version=game.version,
        localized=geometry_ready and ctx.match.localization_valid,
        age=8.0,
    )
    f.remaining, f.firstHalf = game.secs_remaining, game.first_half

    estimate = ctx.get("localization.estimate")
    covariance = getattr(estimate, "covariance", None)
    if covariance and len(covariance) == 9:
        f.poseVariance = max(0.0, covariance[0], covariance[4])
        f.yawVariance = max(0.0, covariance[8])
    f.poseJump = ctx.get("localization.quality") == "jump"
    f.simulation = simulation
    _apply_referee(ctx, f, monotonic_ns)
    return f


def _apply_referee(ctx, f: adapter.Frame, monotonic_ns) -> None:
    game = ctx.game
    f.subState = game.sub_state
    f.restartTeam = game.restart_team
    own_team = game.get_team_state(ctx.team_id)
    other_team = next((t for t in game.teams if t.team_number != ctx.team_id), None)
    if f.shootout:
        shooting = game.get_team_state(game.kicking_team)
        if shooting is None or game.kicking_team == 255 or not own_team:
            f.stopped = True
        else:
            f.shotRound = shooting.penalty_shot
    f.teamColors = (own_team.field_player_colour, own_team.goalkeeper_colour) if own_team else ()
    f.opponentColors = (other_team.field_player_colour, other_team.goalkeeper_colour) if other_team else ()
    if f.simulation and ctx.get("reference.studio_detections", False):
        f.teamColors, f.opponentColors = studio_shirt_colors(f.teamColors, f.opponentColors)
    f.regulation = game.game_phase == GamePhase.NORMAL
    f.score = next((t.score for t in game.teams if t.team_number == ctx.team_id), 0)
    f.opponentScore = next((t.score for t in game.teams if t.team_number != ctx.team_id), 0)
    f.packetNumber, f.refereeNs = game.packet_number, game.arrival_ns
    f.refereeSamples = game.clock_samples
    f.refereeEpoch = game.motion_revocations
    f.whistle = bool(ctx.get("referee.local_whistle", False))
    f.whistleAnchors = ctx.get("referee.whistle_anchors", ()) if f.whistle else ()
    if f.restart or f.secondary > 0:
        f.illegalPosition = bool(
            own_team and any(p.penalty == Penalty.ILLEGAL_POSITIONING for p in own_team.players[:5])
        )
    if monotonic_ns is None:
        monotonic_ns = round(ctx.now * 1e9) if f.simulation else time.monotonic_ns()
    f.monotonicNs = monotonic_ns
    controller = ctx.get("referee.game_controller")
    if not f.simulation and controller is not None:
        status = controller_status(controller, f.monotonicNs)
        if status in ("offline", "resync"):
            f.stopped = True
            f.perceptionReady = False
        elif status == "late":
            f.limited = True


class BallInput:
    """Cache one Studio exposure per player. Never promote a team estimate to a local sighting."""

    def __init__(self):
        self.observed_ball = None

    def _apply_studio_ball_position(self, frame, sample, seen_stamp, deceleration):
        # Keep the field position from the first decision that received this
        # exposure. A later robot pose must not move the same observation.
        if (
            not frame.known
            or not frame.localized
            or sample is None
            or sample.stamp != seen_stamp
            or not 0.0 < seen_stamp <= frame.now
            or frame.now - seen_stamp > seenThreshold
        ):
            self.observed_ball = None
            return
        if self.observed_ball is None or self.observed_ball.stamp != seen_stamp:
            self.observed_ball = sample
        anchor = self.observed_ball
        frame.bx, frame.by, _, _ = propagate_ball(
            anchor.position.x,
            anchor.position.y,
            anchor.velocity.x,
            anchor.velocity.y,
            frame.now - seen_stamp,
            deceleration=deceleration,
        )
        frame.rx, frame.ry, _ = relative(
            (frame.pose.x, frame.pose.y, frame.pose.theta), (frame.bx, frame.by, 0.0)
        )

    def update(self, ctx, f: adapter.Frame, deceleration: float) -> bool:
        """Populate ball and odometry fields; return whether the reference stream is present."""
        field, ball = ctx.field, ctx.ball
        geometry_ready = field is not None and ctx.self_pose is not None
        if ctx.detections is not None:
            stamp = ctx.detections.header.stamp
            f.imageNs = stamp.sec * 10**9 + stamp.nanosec
        reference_ball = ball is not None and getattr(ball, "reference_usable", None) is not None
        if reference_ball:
            f.imageNs = round(ctx.get("reference.capture_stamp", 0.0) * 1e9)
            f.ballMisses = ctx.get("reference.ball_misses", 0)
        if (
            ball
            and ball.is_known
            and ball.is_position_consistent
            and all(
                math.isfinite(value)
                for value in (
                    ball.field_x,
                    ball.field_y,
                    ball.rel_x,
                    ball.rel_y,
                    ball.vel_x,
                    ball.vel_y,
                )
            )
        ):
            age = ball.age
            if not reference_ball and ctx.detections is not None and ball.is_currently_detected:
                stamp = ctx.detections.header.stamp
                age = max(age, ctx.now - (stamp.sec + stamp.nanosec * 1e-9))
            f.bx, f.by, f.rx, f.ry = ball.field_x, ball.field_y, ball.rel_x, ball.rel_y
            f.vx, f.vy, f.age = ball.vel_x, ball.vel_y, min(8.0, max(0.0, age))
            f.known = 0.0 <= age <= (3.0 if reference_ball else 4.0)
            f.detected = f.known and ball.is_currently_detected and age < (1.0 if reference_ball else 0.32)
            f.confidence = 100.0 * ball.confidence
            if f.simulation and reference_ball and ctx.get("reference.studio_detections", False):
                self._apply_studio_ball_position(
                    f, ctx.get("reference.flight_sample"), ball.reference_seen_stamp, deceleration
                )
            f.ballOut = (
                geometry_ready
                and f.detected
                and not is_ball_inside_field(f.bx, f.by, field, radius=BALL_RADIUS)
            )
        if not f.known:
            self.observed_ball = None
        f.ballUsable = getattr(ball, "reference_usable", None) if ball else False

        if reference_ball:
            _apply_reference(ctx, f, ball)
        if not geometry_ready:
            f.known, f.detected, f.ballUsable, f.flightSample = False, False, False, None
            f.keeperRobots = ()
            f.tacticalOpponents = ()

        return reference_ball


def _apply_reference(ctx, f: adapter.Frame, ball) -> None:
    f.ballEstimateTime = ball.reference_estimate_stamp
    f.flightSample = ctx.get("reference.flight_sample")
    f.odomBall = ctx.get("reference.odom_ball")
    f.ballVariance = ball.position_variance
    odom = ctx.get("reference.odometry")
    # The coordinate system survives a missing ball exposure.
    odom_ref = odom[-1] if odom else ball.reference_odometry
    if odom_ref:
        f.odomKey = (odom_ref.get("runtime_id"), odom_ref.get("localization_generation", 0))
    f.keeperRobots = tuple(ctx.get("reference.robots", ()))
    f.tacticalOpponents = ctx.get("reference.tactical_opponents", ())
    if not f.simulation and ctx.get("reference.frames") is not None:
        health = ctx.get("perception.health")
        if health is None:
            frames = ctx.get("reference.frames")
            health = assess(
                ctx, frames[-1]["stamp"] if frames else 0.0, odom[-1]["stamp_ns"] * 1e-9 if odom else 0.0
            )
        f.perceptionReady &= not health.hold
        f.limited |= health.limited


def collect_peers(ctx, monotonic_ns: int, *, simulation=False) -> list[adapter.Peer]:
    """Keep packet age on the receiving clock and give the strategy a stable player order."""
    peers = []
    receipt_now = ctx.now if simulation else time.time()
    for pid, mate in sorted(ctx.teammates.items()):
        received_ns = getattr(mate, "received_monotonic_ns", 0)
        lag = (monotonic_ns - received_ns) * 1e-9 if received_ns else receipt_now - mate.received_at
        if (
            pid == ctx.player_id
            or pid != mate.player_id
            or mate.team_id != ctx.team_id
            or not 1 <= pid <= 5
            or not 0.0 <= lag < 5.0
        ):
            continue
        peers.append(
            adapter.Peer(
                id_=pid,
                lag=lag,
                x=mate.pose_x,
                y=mate.pose_y,
                bx=mate.ball_field_x,
                by=mate.ball_field_y,
                available=mate.available,
                seesBall=mate.ball_valid,
                role=mate.role,
                packet=mate.tactics_packet,
                receivedNs=received_ns,
            )
        )

    return peers


def collect_obstacles(ctx):
    if ctx.get("reference.active", False):
        return ctx.get("reference.tracks") or []
    return [
        adapter.Obstacle(
            o.x,
            o.y,
            max(0.11, o.clearance - 0.35),
            0.0 if o.observed_at is None else ctx.now - o.observed_at,
        )
        for o in ctx.obstacles
        if all(map(math.isfinite, (o.x, o.y, o.clearance)))
    ]
