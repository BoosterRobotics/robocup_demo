"""5v5 session lifecycle and frame pipeline. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from time import perf_counter_ns

from ..reference_perception.physics import ROLL_DECELERATION
from . import strategy
from ._runtime import copy_value, dataclass, field
from .actions import (
    choose,
    keeper_covers_loose_ball,
    kickHeading,
    observeTeamBall,
    openingPassAssigned,
    paceWalk,
    robotOffset,
)
from .ball_conflict import LocalConfirmation, filter_local_ball
from .delivery_guard import withdraw_if_blocked
from .duel_execution import DuelExecution
from .kick_session import apply as apply_kick_session
from .kickoff import KickoffMemory
from .match_frame import (
    Action_hold,
    Action_kick,
    Action_search,
    Action_walk,
    Decision,
    Frame,
    Obstacle,
    Peer,
)
from .match_radio import outgoing_packet, readPeer
from .opponent_release import OpponentRelease
from .pass_protocol import PassSession
from .policy import DEFAULT, SIMULATION, MatchPolicy, validity
from .robocup_common import ball_speed
from .search_cache import SearchCache
from .shootout import Shootout, participants
from .studio_play import StudioPlay
from .utils import restart_touch, team_play, team_radio, team_world, visual_avoidance
from .utils.play_ball import studio_duel

__all__ = [
    "Action_hold",
    "Action_kick",
    "Action_search",
    "Action_walk",
    "Decision",
    "Frame",
    "Obstacle",
    "Peer",
    "Session",
    "Session_confirmSend",
    "choose",
    "keeper_covers_loose_ball",
    "kickHeading",
    "observeTeamBall",
    "openingPassAssigned",
    "paceWalk",
    "readPeer",
    "robotOffset",
    "tick",
]

_GAME_STATES = ("INITIAL", "READY", "SET", "PLAY", "END")


@dataclass
class Session(strategy.Strategy):
    """One player's tactical memory. Reuse it across ticks, never across players."""

    session: int = 0
    sequence: int = 1
    lastClockPacket: int = -1
    lastWhistlePacket: int = -1
    sector_scan: tuple[float, float, float] | None = None
    release_scan_origin: tuple[float, float, int] | None = None
    policy: MatchPolicy = DEFAULT
    policy_override: MatchPolicy | None = None
    origin_epoch: int = 0
    searches: SearchCache = field(default_factory=SearchCache, repr=False)
    transfer: PassSession = field(default_factory=PassSession)
    pass_end_reason: str = ""
    owner_reason: str = "inactive"
    last_election: tuple | None = None
    ownership_phase: str = "unavailable"
    owner_changes: int = 0
    aborted_kicks: int = 0
    outgoing: team_radio.Snapshot = field(default_factory=team_radio.Snapshot)
    referee: team_radio.RefereeClock = field(default_factory=team_radio.RefereeClock)
    penaltyY: float = 0.0
    shootout: Shootout = field(default_factory=Shootout)
    kickoffMemory: KickoffMemory = field(default_factory=KickoffMemory)
    restartRelease: restart_touch.Release = field(default_factory=restart_touch.Release)
    opponentRelease: OpponentRelease = field(default_factory=OpponentRelease)
    kickApproach: visual_avoidance.KickApproach | None = None
    studioApproach: tuple[Frame, Sequence[Obstacle]] | None = field(default=None, repr=False)
    studioDuel: studio_duel.CloseDuel | None = None
    studioShotRetained: bool = False
    studioPlay: StudioPlay = field(default_factory=StudioPlay)
    duel_execution: DuelExecution = field(default_factory=DuelExecution)
    rejected_ball_stamp: float = -math.inf
    local_confirmation: LocalConfirmation | None = None
    ball_conflict: bool = False

    _validity: dict = field(default_factory=dict, repr=False)

    @property
    def shot_range(self) -> float:
        # Studio calibrates free rolling separately from pass delivery.
        decay = self.policy.roll_deceleration
        return ball_speed.shot_range(self.passRolloutDeceleration_ if decay is None else decay)

    def peer_quality(self, index):
        quality = self._validity.get(index)
        if quality is None:
            self._validity[index] = quality = validity(self, self.data.tmStatus[index])
        return quality

    def confirmSend(self):
        """Commit the last outgoing snapshot only after a successful transport send."""
        self.transfer.sent(self, self.outgoing.intent)
        self.lastClockPacket = self.outgoing.refereePacket if self.outgoing.clockKind == 2 else -1
        self.lastWhistlePacket = self.lastClockPacket if self.outgoing.strongWhistle else -1
        self.data.sendTime = strategy.Stamp(self.nowSeconds)
        self.data.sentTeamCoordination = copy_value(self.outgoing.status)
        self.data.sentTeamIntent = copy_value(self.outgoing.intent)
        self.data.sentTeamPose = copy_value(self.data.robotPoseToField)
        self.data.sentTeamLead = bool(self.outgoing.active)
        self.data.sentBallKnown = bool(self.outgoing.ballKnown)
        self.data.sentBall = team_world.BallReport(
            self.config.playerId,
            copy_value(self.outgoing.ball),
            copy_value(self.outgoing.ballVelocity),
            self.outgoing.ballAge,
            0.0,
            self.outgoing.ballRange,
            self.outgoing.confidence,
            self.outgoing.field_variance,
        )
        self.sequence = ((self.sequence + 1) & 0xFFFFFFFF) or 1

    def step(self, frame: Frame, peers=(), obstacles=(), *, timing=None) -> Decision:
        """Advance one tick without I/O. The caller owns sensing, radio and actuation."""
        """Compute the next decision from this robot's own strategy state."""
        return tick(self, frame, peers, obstacles, timing=timing)


Session_confirmSend = Session.confirmSend


def _effective_frame(session: Session, frame: Frame) -> Frame:
    # The raw referee packet remains authoritative for STOP, penalty, etc.
    if session.shootout.update(frame):
        session.referenceKick_ = None
        session.referenceKickContinuous_ = False
        session.penaltyY = 0.0
        session.incomingPass_ = strategy.IncomingPass()
        session.kickoffMemory = KickoffMemory()
        session.data.isKickingOff = session.data.isOpponentKickingOff = False
        session.match.wait_for_opponent_kickoff = False
    if frame.shootout:
        _, keeper = participants(frame.roster, frame.keeper)
        frame = replace(frame, penalty=True, restart=0, restartTeam=None, keeper=keeper)
    # Only tactics sees the effective end of a confirmed restart.
    opponent_free = session.opponentRelease.update(frame)
    if session.restartRelease.update(frame, session.restart_, session.incomingPass_, session.data.tmStatus):
        if session.restart_.owner == frame.self_id:
            session.restartTouch_.begin()
        frame = replace(frame, restart=0, restartTeam=None, kickingTeam=255, subState="PLAY")
    elif opponent_free:
        frame = replace(frame, restart=0, restartTeam=None, kickingTeam=255, secondary=0, subState="PLAY")
    return frame


def _configure(session: Session, frame: Frame, obstacles) -> None:
    session.keeperRobots_ = obstacles if frame.keeperRobots is None else frame.keeperRobots
    session.odomKey_ = frame.odomKey
    session.nowSeconds = frame.now
    session.config.fieldDimensions = copy_value(frame.pitch)
    session.config.playerId = frame.self_id
    session.config.usesBHuman = frame.usesBHuman
    # Studio and K1 share tactics when the reference ball stream reports availability.
    # Legacy frames lack that signal. Keep hardware timing and pass tuning separate.
    session.config.k1Tactics = bool(frame.usesBHuman and frame.ballUsable is not None)
    session.config.physicalK1 = session.config.k1Tactics and not frame.simulation
    studio = bool(session.config.k1Tactics and frame.simulation and session.policy.studio_tactics)
    session.config.studioTactics = studio
    session.studioShotRetained = False
    session.config.cushionPasses = studio or bool(frame.usesBHuman and not frame.simulation)
    # Match the unobstructed stopping distance beyond the receiver (v² / 2a).
    # The launch calculation still uses Studio's separate pass and opening fits.
    session.config.studioCushionScale = (
        math.sqrt(session.decelerationMps2 / ROLL_DECELERATION) if studio else None
    )

    def enabled(setting):
        return bool(frame.usesBHuman and (not frame.simulation if setting is None else setting))

    session.config.coordinateClaims = enabled(session.policy.coordinate_claims)
    session.config.openingTolerance = enabled(session.policy.opening_tolerance)
    session.config.kickSpeedSupported = frame.usesBHuman and frame.kickSpeedSupported
    session.config.motionReady = frame.motionReady
    session.data.teamShirtColors = frame.teamColors
    session.data.opponentShirtColors = frame.opponentColors
    session.passRolloutDeceleration_ = session.policy.pass_deceleration
    session.openingRolloutDeceleration_ = session.policy.opening_deceleration
    # A retry publishes an old aim with a new transport stamp. Only its
    # cognition frame can acknowledge a newly armed contact step.
    adopted = frame.requestNs
    if session.config.physicalK1 and frame.executedPlanNs is not None and not frame.adoptedToken:
        adopted = min(adopted, frame.executedPlanNs)
    session.adoptedKick = strategy.KickExecution(frame.adoptedToken, frame.startNs, adopted)
    if frame.refereeNs > 0:
        for number, stamp in frame.refereeSamples:
            session.referee.observe(number, stamp)
        session.referee.observe(frame.packetNumber, frame.refereeNs)


def _update_opening(session: Session, frame: Frame) -> None:
    # Must run before replacing the previous referee state with this frame.
    plan = session.openingPass_
    memory = session.studioPlay
    if session.config.studioTactics:
        if (
            frame.state in (2, 3)
            and frame.kickingTeam == frame.team
            and not (frame.restart or frame.stopped or frame.penalty or frame.shootout)
        ):
            memory.taker = session.data.kickoffTaker or memory.taker
            memory.opening_until = frame.now + 6.0
        elif frame.kickingTeam != 255 or frame.state != 3 or frame.restart or frame.stopped:
            memory.taker = 0
            memory.opening_until = -1.0
    if (
        session.config.physicalK1
        and frame.state == 2
        and frame.limited
        and frame.refereeNs > 0
        and frame.monotonicNs - frame.refereeNs >= 2_000_000_000
        and frame.regulation
        and frame.kickingTeam == frame.team
        and not frame.stopped
        and not frame.restart
        and not frame.penalty
        and not frame.shootout
        and session.openingKickoff_.playing()
        and plan.receiver
        and not plan.completed
        and not plan.armed
        and not frame.kicking
        and not frame.visualExecuting
    ):
        # A late controller temporarily exposes the original SET under a
        # verified whistle. Keep only the assignment and its original clock.
        # SET still suppresses motion and radio authority; recovery needs a
        # newly sent invitation and ACK, or the checked timeout outlet.
        if plan.requestedAfter:
            session.openingPass_ = strategy.OpeningPass(
                receiver=plan.receiver, nominal=plan.nominal, at=plan.at, blockedAt=plan.blockedAt
            )
        return
    prepared_own_pass = (
        session.openingKickoff_.preparing(frame.kickingTeam == frame.team)
        and session.data.kickoffTaker > 0
        and session.openingPass_.receiver > 0
    )
    # Some referee streams go directly from our SET to PLAY/255.
    # Retain only an already assigned opening with the ball still at centre.
    free_opening = (
        frame.state == 3
        and frame.kickingTeam == 255
        and not frame.stopped
        and not frame.restart
        and not frame.penalty
        and not frame.shootout
        and session.match.gc_game_state == "SET"
        and session.match.gc_is_kickoff_side
        and session.openingKickoff_.preparing(True)
        and session.data.kickoffTaker
        and session.openingPass_.receiver
        and 0.0 <= frame.now - session.kickoffMemory.own_since < 0.6
        and frame.known
        and frame.detected
        and frame.ballUsable
        and 0.0 <= frame.age < 0.22
        and math.hypot(frame.bx, frame.by) <= 0.45
        and math.hypot(frame.vx, frame.vy) <= 0.35
    )
    if session.openingKickoff_.referee(
        int(frame.state),
        frame.regulation,
        not frame.penalty and (not frame.restart),
        frame.firstHalf,
        frame.kickingTeam == frame.team or free_opening,
        frame.score,
        frame.opponentScore,
        frame.stopped,
    ):
        session.openingPass_ = strategy.OpeningPass()
        session.incomingPass_ = strategy.IncomingPass()
        session.kickoffAimValid_ = False
        session.data.kickoffTaker = 0
        session.data.kickoffTargetValid = False
        session.data.openingPassTakerPose = False
        session.kickoffMemory.ready_locked_target = None
    if free_opening and session.openingKickoff_.playing():
        session.kickoffMemory.free_pass_until = frame.now + 2.0
    if prepared_own_pass and session.openingKickoff_.playing() and frame.roster & (1 << frame.self_id):
        session.data.isKickingOff = True
        session.data.isOpponentKickingOff = False
        session.kickoffMemory.own_since = frame.now


def _update_observations(session: Session, frame: Frame, obstacles) -> None:
    session.referenceBallUsable_ = frame.ballUsable
    session.flightSample_ = copy_value(frame.flightSample)
    session.odomBall_ = frame.odomBall
    session.ballVisibility_.missed = frame.ballMisses
    session.data.teamSecondsRemaining = frame.remaining
    session.data.robotPoseToField = copy_value(frame.pose)
    session.data.activeGoaliePlayerId = frame.keeper
    session.data.tmImAlive = bool(frame.localized and frame.roster & 1 << frame.self_id)
    session.data.upright = frame.upright
    session.data.tmImInVisualKick = frame.visualExecuting if frame.usesBHuman else bool(frame.kicking)
    session.data.ball.posToField = strategy.Point(frame.bx, frame.by)
    session.data.ball.posToRobot = strategy.Point(frame.rx, frame.ry)
    session.data.ball.range_ = math.hypot(frame.rx, frame.ry)
    session.data.ball.yawToRobot = math.atan2(frame.ry, frame.rx)
    session.data.ball.timePoint = strategy.Stamp(frame.now - frame.age)
    session.data.ballDetected = bool(frame.detected)
    session.data.lose_ball = bool(not frame.known)
    session.data.ballEstVelX = frame.vx
    session.data.ballEstVelY = frame.vy
    session.data.ballEstSpeed = math.hypot(frame.vx, frame.vy)
    session.data.restartKind = int(frame.restart)
    for index in range(5):
        session.data.penalty[index] = 0 if frame.roster & (1 << (index + 1)) else 1
    session.match.gc_game_state = _GAME_STATES[frame.state]
    session.match.gc_set_play = frame.restart
    session.match.gc_protocol_version = frame.version
    session.match.gc_secondary_time = frame.secondary
    session.match.gc_game_sub_state = "STOP" if frame.stopped else frame.subState
    if not session.match.gc_game_sub_state:
        session.match.gc_game_sub_state = (
            "GET_READY" if frame.restart and frame.kickingTeam != frame.team else "PLAY"
        )
    session.match.gc_game_sub_state_type = "FREE_KICK" if frame.restart else "NONE"
    session.match.gc_is_kickoff_side = bool(frame.team == frame.kickingTeam)
    session.match.gc_is_sub_state_kickoff_side = (
        frame.team == frame.restartTeam if frame.restartTeam is not None else session.match.gc_is_kickoff_side
    )
    session.match.gc_play_stopped = bool(frame.stopped)
    session.match.penalty_kick_active = bool(frame.penalty)
    session.match.penalty_shootout = frame.shootout
    session.match.ball_out = bool(frame.ballOut)
    session.match.ball_location_known = bool(frame.known)
    session.match.player_role = "goal_keeper" if frame.keeper == frame.self_id else "striker"
    session.kickoffMemory.update(session, frame)
    session.data.robots.clear()
    for robot in obstacles:
        if 0.0 <= robot.age < 2.2:
            session.data.robots.append(
                strategy.Ball(
                    posToField=strategy.Point(robot.x, robot.y, robot.radius),
                    timePoint=strategy.Stamp(frame.now - robot.age),
                    color=robot.color,
                    label=robot.label,
                    teammate=robot.teammate,
                    sightings=robot.sightings,
                    # A wide partial crop is a physical guard, not a new
                    # challenger. It has no confirmed fall's two-second lifetime.
                    fallen=robot.fallen or robot.partial,
                    post=robot.post,
                    track_id=robot.track_id,
                    confidence=robot.confidence,
                    velocity=robot.velocity,
                    expected_misses=robot.expected_misses,
                )
            )


def _kick_scene(session: Session, frame: Frame, obstacles):
    return visual_avoidance.kick_bodies(
        frame, obstacles, session.world.current, True, observations=session.world.observations
    )


def _update_tactics(session: Session, frame: Frame, peers, timing, start, obstacles) -> int:
    session.updateSharedBall(peers)
    session.world.update(session, frame, peers)
    if session.config.studioTactics:
        session.studioPlay.update(session, frame)
    session.duel_execution.guards = (
        _kick_scene(session, frame, obstacles) if session.duel_execution.current else None
    )
    session.updateFieldIntercept(frame.now if frame.simulation else frame.ballEstimateTime)
    if timing is not None:
        world_done = perf_counter_ns()
        timing["world_ms"] = (world_done - start) * 1e-6
    strategy_now = frame.monotonicNs * 1e-9 if not frame.simulation and frame.monotonicNs else frame.now
    if frame.shootout:
        taker, keeper = participants(frame.roster, frame.keeper)
        owner = taker if frame.team == frame.kickingTeam else keeper
    else:
        owner = session.electActivePlayer(peers, strategy_now)
    session.data.tmImLead = session.data.tmImAlive and frame.self_id == owner
    if session.previousBallOwner_ and owner and session.previousBallOwner_ != owner:
        session.owner_changes += 1
    session.previousBallOwner_ = owner
    session.updatePassReception(peers, owner)
    if timing is not None:
        assigned = perf_counter_ns()
        timing["election_receive_ms"] = (assigned - world_done) * 1e-6
    session.updateTeamTactics(owner, peers)
    if timing is not None:
        timing["tactics_ms"] = (perf_counter_ns() - assigned) * 1e-6
    return owner


def _prepare_kick(session: Session, frame: Frame, decision: Decision, obstacles, kickoff: bool) -> None:
    open_approach = (
        session.data.tmImLead
        and not session.data.restartPlan
        and not frame.penalty
        and not kickoff
        and not frame.restart
    )
    if (
        open_approach
        and session.data.interceptRollingBall
        and frame.known
        and frame.age <= 0.22
        and math.hypot(frame.vx, frame.vy) >= 0.3
    ):
        decision.interceptSeconds = session.data.rollingInterceptTime
    decision.kickHeading = kickHeading(session, frame, decision)
    session.data.publishedKickDirection = decision.kickHeading
    open_strike = (
        open_approach
        and session.config.k1Tactics
        and not decision.token
        and frame.self_id != frame.keeper
        and frame.ballUsable
    )
    speed = math.hypot(frame.vx, frame.vy)
    eligible = (
        open_strike
        and frame.state == 3
        and frame.kickingTeam == 255
        and not session.data.passReady
        and not frame.visualCancelPending
        and frame.known
    )
    open_contact = eligible and (not decision.interceptSeconds or session.duel_execution.rolling_contact)
    live_duel = open_contact and frame.detected and 0.0 <= frame.age <= 0.15 and speed < 0.55
    studio_local = (
        session.config.studioTactics
        and live_duel
        and session.duelActive_
        and studio_duel.eligible(frame)
        and not session.data.receiveActive
        and not session.data.interceptRollingBall
        and decision.skill in studio_duel.CONTEST
    )
    stalled = studio_local and session.studioDuel is not None and session.studioDuel.stalled
    step = session.finalKickStep_
    ball_range = math.hypot(frame.rx, frame.ry)
    if not session.config.studioTactics:
        if session.duel_execution.finishing_shot:
            decision.justHit = session.duel_execution.current.pose.kick.justHit
        elif (
            not session.duel_execution.controlling
            and open_contact
            and session.duelActive_
            and decision.skill in ("shoot", "clear")
        ):
            # PlayBall may enter the duel with a still playable non-duel aim.
            # Keep its direction, but use Zweikampf's justHitTheBall precision.
            decision.justHit = True
    # A standing opponent at the virtual waiting pose can otherwise
    # prevent motion from ever acknowledging an already checked final step.
    contact = (
        open_contact
        and step.finishing(frame.now)
        and step.playable(
            frame.age,
            ball_range,
            speed,
            ((frame.bx - frame.pose.x) * frame.vx + (frame.by - frame.pose.y) * frame.vy)
            / max(0.01, ball_range),
            False,
        )
    )
    finishing = session.duel_execution.finishing_shot or (contact and step.canPrepare(ball_range))
    if open_approach:
        # Never carry a detour or motion confirmation across requests.
        memory = session.kickApproach
        if memory is None or memory.token != decision.token or not 0.0 <= frame.now - memory.stamp <= 0.3:
            memory = session.kickApproach = visual_avoidance.KickApproach(token=decision.token)
        memory.stamp = frame.now
        if frame.visualExecuting and frame.requestNs > 0 and frame.adoptedToken == decision.token:
            memory.lastExecution = frame.now
    # A steal has already checked the side pocket. At toe range the
    # opponent's projected feet and the ball can occupy the same disk.
    # Only continue a live, unaddressed tackle, never approach through it.
    contact_steal = (
        open_contact
        and session.duelActive_
        and decision.skill == "duel_steal"
        and decision.justHit
        and frame.kicking
        and frame.visualAcknowledged
        and 0.0 <= frame.now - memory.lastExecution <= 0.34
        and 0.0 <= frame.age <= 0.15
        and speed < 0.55
        and ball_range <= 0.32
        and (frame.detected or session.playBall_.duelPose.kick.forwardSteal)
    )
    rough_duel = (
        open_contact
        and frame.detected
        and 0.0 <= frame.age <= 0.15
        and speed < 1.15
        and not frame.ballMisses
        and session.duelActive_
        and decision.justHit
        and ball_range <= 1.20
    )
    early_contact = (
        session.config.studioTactics
        and rough_duel
        and contact
        and not finishing
        and not session.data.interceptRollingBall
    )
    local = session.duel_execution.guards
    if local is None:
        local = _kick_scene(session, frame, obstacles)
    for body in local:
        if not (rough_duel or (finishing or contact_steal) and not body.anonymous):
            body.roughSetup = False
    decision.arm_mask = visual_avoidance.nearbyArms(local) if frame.self_id != frame.keeper else 0
    ball = team_play.Point(frame.rx, frame.ry)
    if open_approach:
        direct_contact = (
            session.policy.first_touch_priority
            and open_contact
            and not session.data.receiveActive
            and not decision.interceptSeconds
            and frame.detected
            and not frame.ballMisses
            and not frame.poseJump
            and 0.0 <= frame.age <= 0.15
            and step.canPrepare(ball_range)
            and decision.skill
            in ("shoot", "duel_shot", "duel_steal", "clear", "duel_clear", "defensive_clear")
        )
        issued = session.duel_execution.current
        adopted_shot = (
            direct_contact
            and issued is not None
            and issued.pose.kick.action == decision.skill
            and decision.skill in ("shoot", "duel_shot")
            and 0 < step.firstShotRequest <= session.adoptedKick.request_ns
            and abs(team_play.angle(issued.heading - decision.kickHeading)) < math.radians(8.0)
            and speed < 0.55
        )
        previous_side = memory.side
        if stalled:
            memory.side = 0
        committed = (
            session.openPass_.armed and session.openPass_.executionUntil > frame.now
            if session.data.passReady
            else session.finalKickStep_.adopted and session.finalKickStep_.until > frame.now
        )
        decision.avoidanceSide = visual_avoidance.walkingKickApproachSide(
            local,
            ball,
            team_play.angle(decision.kickHeading - frame.pose.theta),
            frame.self_id == frame.keeper,
            committed,
            memory=memory,
            simulation=frame.simulation,
            finishingContact=finishing or adopted_shot,
            studioDuel=session.config.studioTactics and rough_duel,
            earlyContact=early_contact,
            contactSteal=contact_steal,
            directContact=direct_contact,
        )
    else:
        session.kickApproach = None
        decision.avoidanceSide = visual_avoidance.ballApproachSide(local, ball)
    decision.avoidanceSide, decision.approach = visual_avoidance.constrain_approach(
        local,
        ball,
        decision.avoidanceSide,
        studio=studio_local and memory.close,
        pose=frame.pose,
        pitch=frame.pitch,
    )
    if open_contact and session.duelActive_:
        decision.duelPath = visual_avoidance.duel_path(local, ball, decision.avoidanceSide, memory)
        if not frame.detected or frame.ballMisses or frame.poseJump:
            decision.duelPath = "step" if decision.avoidanceSide else ""
        # A foot already at the ball need not back up to the virtual
        # pose. Only drop a purely rear setup conflict on an active strike.
        if (
            decision.duelPath == "setup"
            and not decision.approach
            and live_duel
            and decision.justHit
            and session.duel_execution.current
            and visual_avoidance.rear_setup(local, ball, decision.kickHeading - frame.pose.theta, memory)
        ):
            decision.avoidanceSide = memory.side = 0
            decision.duelPath = "clear"
    if (
        live_duel
        and open_contact
        and session.duelActive_
        and frame.kicking
        and frame.visualAcknowledged
        and frame.localized
        and decision.avoidanceSide == 2
        and not frame.ballMisses
        and decision.skill in ("duel_steal", "duel_clear", "duel_shot", "defensive_clear")
    ):
        decision.approach = memory.unpin(local, ball, frame.pose, frame.pitch) or decision.approach
    elif open_approach and decision.avoidanceSide == 0 and frame.visualExecuting:
        memory.separation_side = 0
    if (
        live_duel
        and not decision.approach
        and decision.avoidanceSide in (-1, 1)
        and decision.skill in ("duel_steal", "duel_clear", "duel_shot")
    ):
        decision.avoidanceSide, decision.approach = visual_avoidance.race_tangent(
            local,
            ball,
            decision.avoidanceSide,
            previous_side,
            studio=studio_local and memory.close,
            kick_direction=team_play.angle(decision.kickHeading - frame.pose.theta),
            pose=frame.pose,
            pitch=frame.pitch,
            stalled=stalled,
        )
        memory.side = decision.avoidanceSide
        if studio_local and decision.avoidanceSide == 2:
            decision.duelPath = "step"
    if decision.approach or decision.arm_mask:
        decision.interceptSeconds = 0.0
    if (
        decision.interceptSeconds
        and session.duel_execution.rolling_contact
        and decision.duelPath == "clear"
        and decision.skill in ("duel_shot", "duel_clear", "duel_steal", "defensive_clear")
    ):
        decision.duelPath = "contact"
    if session.config.physicalK1 and open_approach and frame.kickingTeam == 255:
        final_step = eligible and session.policy.first_touch_priority and step.finishing(frame.now)
        track = (
            session.policy.first_touch_priority
            if decision.skill in ("shoot", "clear")
            else session.duelActive_
        )
        if eligible and (track or final_step):
            session.duel_execution.publish(
                frame, decision, session.playBall_.duelPose, step if final_step else None
            )
    if session.config.k1Tactics and open_approach and frame.kickingTeam == 255:
        session.finalKickStep_.rememberShot(
            strategy.Stamp(frame.now).nanoseconds(), team_play.Point(frame.bx, frame.by), decision
        )
    else:
        session.finalKickStep_.firstShotRequest = 0


def _apply_policy(session: Session, frame: Frame) -> Frame:
    """Narrow motion and roster eligibility before the world model consumes the frame."""
    if not frame.perceptionReady:
        frame = replace(frame, motionReady=False, localized=False, stopped=True)
    elif frame.limited:
        frame = replace(frame, ballUsable=False, kickSpeedSupported=False)
    session.policy = session.policy_override or (SIMULATION if frame.simulation else DEFAULT)
    session.decelerationMps2 = session.policy.prediction_deceleration
    fielded = session.policy.fielded_players
    if fielded and not frame.simulation and not frame.shootout:
        # The same effective roster must drive election, formation, restarts
        # and radio. A practice list can exclude shirts, never undo penalties.
        frame = replace(frame, roster=frame.roster & sum(1 << p for p in fielded))
    return frame


def tick(session: Session, frame: Frame, peer_reports, obstacles, *, timing=None) -> Decision:
    """Advance one observation frame and return an independently owned decision."""
    if len(peer_reports) > 4:
        raise ValueError("Invalid 5v5 match frame: more than four peers")
    if not (1 <= frame.self_id <= 5 and 0 <= frame.state <= 4 and 0 <= frame.restart <= 6):
        raise ValueError("Invalid 5v5 match frame")

    frame = _apply_policy(session, frame)
    previous_step = session.finalKickStep_
    frame = session.world.begin(session, frame)
    # Keep the official restart boundary even on an early tactical release.
    open_play = not frame.restart and frame.kickingTeam == 255
    if not open_play:
        frame = session.world.apply_boundary(frame)
    frame = _effective_frame(session, frame)
    _configure(session, frame, obstacles)
    _update_opening(session, frame)
    start = perf_counter_ns() if timing is not None else None
    peers = []
    if not frame.shootout:
        for peer in peer_reports:
            readPeer(session, peer, peers, frame)
    session._validity.clear()
    session.ball_conflict = False
    if open_play:
        filtered = filter_local_ball(session, frame, obstacles, peers)
        session.ball_conflict = bool(frame.known and not filtered.known)
        frame = session.world.apply_boundary(filtered)
    # Keep the tactical channel out of navigation, ball filtering and kick approach guards.
    tactical = ()
    if session.config.studioTactics:
        if open_play:
            tactical = session.studioPlay.tactical_rivals(frame, obstacles)
        else:
            session.studioPlay.challenge = None
    if tactical:
        session.keeperRobots_ = (*session.keeperRobots_, *tactical)
    _update_observations(session, frame, (*obstacles, *tactical) if tactical else obstacles)
    session.studioApproach = (frame, obstacles) if session.config.studioTactics else None
    if session.studioDuel and (not session.config.studioTactics or not session.studioDuel.advance(frame)):
        session.studioDuel = None
    session.duel_execution.observe(frame, previous_step)
    kickoff = session.data.isKickingOff
    session.pass_end_reason = ""
    session.owner_reason = "shootout" if frame.shootout else "inactive"
    session.last_election = None
    session.ownership_phase = "unavailable"
    owner = _update_tactics(session, frame, peers, timing, start, obstacles)
    session.studioApproach = None
    # Team tactics can hand off the ball before BallPlay runs.
    if previous_step.command and previous_step is not session.finalKickStep_:
        reason = "role_changed" if owner != frame.self_id else "handoff"
        if frame.state != 3 or frame.restart or frame.stopped or frame.ballOut or frame.penalty:
            reason = "referee"
        elif frame.poseJump or previous_step.odomKey != frame.odomKey:
            reason = "pose_reset"
        elif not frame.known or not frame.ballUsable:
            reason = "lost"
        session.duel_execution.release(previous_step, reason)
    if timing is not None:
        start = perf_counter_ns()
    decision = _select_action(session, frame, owner, obstacles, kickoff)
    if session.config.studioTactics:
        track = decision.action == Action_kick or decision.skill == "duel_block" or frame.visualCancelPending
        session.studioDuel = (
            studio_duel.remember(session, frame, decision) if owner == frame.self_id and track else None
        )
    decision.packet = outgoing_packet(session, frame, decision)
    session.transfer.update(session, decision)
    if not session.data.tmImAlive or not frame.motionReady or frame.stopped:
        session.ownership_phase = "unavailable"
    elif session.data.receiveActive:
        session.ownership_phase = "receiving"
    if timing is not None:
        timing["action_radio_ms"] = (perf_counter_ns() - start) * 1e-6
    return decision


def _select_action(session: Session, frame: Frame, owner: int, obstacles, kickoff: bool) -> Decision:
    """Resolve the proposed action and its safety gates before constructing a radio report."""
    session.kickObservationGate = ""
    decision = choose(session, frame, owner)
    if (
        not frame.perceptionReady
        or frame.stopped
        or (frame.limited and (decision.action == Action_kick or decision.skill in ("receive", "chase")))
    ):
        decision = Decision()
    if frame.limited or not frame.perceptionReady or frame.stopped:
        session.referenceKick_ = None
        session.referenceKickContinuous_ = False
    else:
        decision = apply_kick_session(session, frame, decision, owner)
    if withdraw_if_blocked(session, frame, decision, obstacles):
        session.aborted_kicks += 1
        session.referenceKick_ = None
        session.referenceKickContinuous_ = False
        decision = Decision(owner=owner)
    if decision.action != Action_kick:
        if session.finalKickStep_.command is not None:
            session.duel_execution.release(
                session.finalKickStep_, session.kickObservationGate or decision.skill
            )
        session.kickApproach = None
        session.duel_execution.sent.clear()
        session.finalKickStep_.firstShotRequest = 0
    if decision.action == Action_walk:
        paceWalk(
            decision, frame, session.data, session.match.tm_ball_pos_reliable, studio=session.config.studioTactics
        )
    elif decision.action == Action_kick:
        _prepare_kick(session, frame, decision, obstacles, kickoff)
    return decision
