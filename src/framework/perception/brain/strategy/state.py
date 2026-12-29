"""Per-player state records and measurements. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from ..... import param
from ..reference_perception.physics import ROLL_DECELERATION
from .world_model import WorldModel
from ._runtime import (
    Record,
    any_of,
    copy_value,
    dataclass,
    field,
    iter_begin,
    iter_end,
    lround,
    math,
)
from .utils import active_player as _utils_active_player
from .utils import bhuman_play_ball as _utils_bhuman_play_ball
from .utils import formation as _utils_formation
from .utils import opening_pass as _utils_opening_pass
from .utils import pass_plan as _utils_pass_plan
from .utils.play_ball import contact_step as _utils_play_ball_contact_step
from .utils import restart_touch as _utils_restart_touch
from .utils import set_play as _utils_set_play
from .utils import team_play as _utils_team_play
from .utils import team_radio as _utils_team_radio
from .utils import team_world as _utils_team_world


@dataclass
class Point(Record):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class Pose2D(Record):
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0


@dataclass
class Stamp(Record):
    value: float = 0.0

    def seconds(self):
        return self.value

    def nanoseconds(self):
        return lround(self.value * 1000000000.0)


Stamp_seconds = Stamp.seconds
Stamp_nanoseconds = Stamp.nanoseconds


@dataclass
class Ball(Record):
    posToField: Point = field(default_factory=lambda: Point())
    posToRobot: Point = field(default_factory=lambda: Point())
    timePoint: Stamp = field(default_factory=lambda: Stamp())
    confidence: float = 0.0
    range_: float = 0.0
    yawToRobot: float = 0.0
    color: str = ""
    label: str = "Robot"
    teammate: int = 0
    sightings: int = 1
    fallen: bool = False
    post: bool = False
    track_id: int = 0
    velocity: tuple[float, float] = (0., 0.)
    expected_misses: int = 0


@dataclass
class Pitch(Record):
    length: float = 0.0
    width: float = 0.0
    penaltyDist: float = 0.0
    goalWidth: float = 0.0
    circleRadius: float = 0.0
    penaltyAreaLength: float = 0.0
    penaltyAreaWidth: float = 0.0
    goalAreaLength: float = 0.0
    goalAreaWidth: float = 0.0


@dataclass
class TMStatus(Record):
    robotPoseToField: Pose2D = field(default_factory=lambda: Pose2D())
    ballPosToField: Point = field(default_factory=lambda: Point())
    ballVelocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    trackedPosition: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    walkingVelocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    ballAge: float = 8.0
    ballConfidence: float = 0.0
    ballRange: float = 0.0
    trustedSourceTime: bool = False
    isInVisualKick: bool = False
    ballDetected: bool = False
    ballLocationKnown: bool = False
    isAlive: bool = False
    isLead: bool = False
    modernRadio: bool = False
    role: str = ""
    timeLastCom: Stamp = field(default_factory=lambda: Stamp())
    intent: _utils_team_play.Intent = field(
        default_factory=lambda: _utils_team_play.Intent()
    )
    coordination: _utils_team_world.Status = field(
        default_factory=lambda: _utils_team_world.Status()
    )
    radioSequence: _utils_team_radio.Sequence = field(
        default_factory=lambda: _utils_team_radio.Sequence()
    )
    last_packet: tuple[int, bytes] | None = None
    pending_reference: tuple | None = None
    clock_status: str = "missing"
    shared_reference: tuple[int, int] | None = None
    clock: _utils_team_radio.PeerClock = field(default_factory=_utils_team_radio.PeerClock)
    walk_target: tuple[float, float] | None = None
    walk_speed: float = 0.
    field_variance: float = 0.
    origin_epoch: int | None = None
    sent_ns: int = 0
    pose_jump_until: float = -math.inf
    receivedNs: int = 0
    ageOnArrival: float = 0.0
    simSourceTime: float = -1.0
    waitingForKickoff: bool = False


@dataclass
class Match(Record):
    gc_game_state: str = ""
    gc_game_sub_state: str = ""
    gc_game_sub_state_type: str = ""
    player_role: str = ""
    gc_protocol_version: int = 0
    gc_secondary_time: int = 0
    gc_set_play: int = 0
    gc_play_stopped: bool = False
    gc_is_kickoff_side: bool = False
    gc_is_sub_state_kickoff_side: bool = False
    team_restart_look_known: bool = False
    ball_location_known: bool = False
    ball_out: bool = False
    penalty_kick_active: bool = False
    penalty_shootout: bool = False
    wait_for_opponent_kickoff: bool = False
    tm_ball_pos_reliable: bool = False
    penalty_taker_allowed: bool = False
    team_receive_active: bool = False
    team_restart_active: bool = False
    team_restart_kick: bool = False
    team_restart_receive: bool = False


PENALTY_NONE = 0


@dataclass
class TeamData(Record):
    ball: Ball = field(default_factory=lambda: Ball())
    tmBall: Ball = field(default_factory=lambda: Ball())
    robotPoseToField: Pose2D = field(default_factory=lambda: Pose2D())
    sentTeamPose: Pose2D = field(default_factory=lambda: Pose2D())
    kickoffTarget: Pose2D = field(default_factory=lambda: Pose2D())
    kickoffBallTarget: Pose2D = field(default_factory=lambda: Pose2D())
    passTarget: Pose2D = field(default_factory=lambda: Pose2D())
    receiveTarget: Pose2D = field(default_factory=lambda: Pose2D())
    receiveLook: Pose2D = field(default_factory=lambda: Pose2D())
    restartTarget: Pose2D = field(default_factory=lambda: Pose2D())
    rollingInterceptTarget: Pose2D = field(default_factory=lambda: Pose2D())
    shotTarget: Pose2D = field(default_factory=lambda: Pose2D())
    supportTarget: Pose2D = field(default_factory=lambda: Pose2D())
    keeperGoalBlock: Pose2D = field(default_factory=lambda: Pose2D())
    restartLook: Pose2D = field(default_factory=lambda: Pose2D())
    supportLook: Pose2D = field(default_factory=lambda: Pose2D())
    rollingInterceptTime: float = 0.0
    receiveInterceptTime: float = 0.0
    publishedKickDirection: float = 0.0
    teamSecondsRemaining: int = 0
    openingPassTakerPose: bool = False
    keeperGoalThreat: bool = False
    openingPassHolding: bool = False
    openingPassReady: bool = False
    plannedKickJustHit: bool = False
    plannedPassJustHit: bool = False
    receiveRequested: bool = False
    restartReceiving: bool = False
    restartStagingWaypoint: bool = False
    restartLookValid: bool = False
    supportWalk: bool = False
    tmImLead: bool = False
    yieldingPassLane: bool = False
    robots: list = field(default_factory=lambda: [])
    teamShirtColors: tuple = ()
    opponentShirtColors: tuple = ()
    tmStatus: list = field(default_factory=lambda: [TMStatus() for _ in range(5)])
    penalty: list = field(default_factory=lambda: [0 for _ in range(5)])
    teamIntent: _utils_team_play.Intent = field(
        default_factory=lambda: _utils_team_play.Intent()
    )
    sentTeamIntent: _utils_team_play.Intent = field(
        default_factory=lambda: _utils_team_play.Intent()
    )
    teamCoordination: _utils_team_world.Status = field(
        default_factory=lambda: _utils_team_world.Status()
    )
    sentTeamCoordination: _utils_team_world.Status = field(
        default_factory=lambda: _utils_team_world.Status()
    )
    sentBall: _utils_team_world.BallReport = field(
        default_factory=lambda: _utils_team_world.BallReport()
    )
    tmBallVelocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    sendTime: Stamp = field(default_factory=lambda: Stamp())
    ballEstSpeed: float = 0.0
    ballEstVelX: float = 0.0
    ballEstVelY: float = 0.0
    teamBallAge: float = 8.0
    teamBallSources: int = 0
    teamBallSamples: int = 0
    teamBallVariance: float = 0.
    teamBallConfidence: float = 0.
    teamBallAmbiguous: bool = False
    plannedKickLength: float = 0.0
    plannedPassLength: float = 0.0
    robotBallAngleToField: float = 0.0
    tmMyCost: float = 99.0
    activeGoaliePlayerId: int = 0
    kickoffTaker: int = 0
    penaltyTaker: int = 0
    teamOutletSide: int = 0
    tmMyCostRank: int = 0
    tmMyStrikerCostRank: int = 0
    searchPlayer: int = 0
    ballDetected: bool = False
    interceptRollingBall: bool = False
    isFreekickKickingOff: bool = False
    isKickingOff: bool = False
    isOpponentKickingOff: bool = False
    kickoffBallTargetValid: bool = False
    kickoffTargetValid: bool = False
    lose_ball: bool = False
    observeTeamBall: bool = False
    passDeparted: bool = False
    passReady: bool = False
    plannedKickStrong: bool = False
    receiveActive: bool = False
    receiveClaim: bool = False
    receiveFlight: bool = False
    restartDirect: bool = False
    restartKick: bool = False
    restartMove: bool = False
    restartPlan: bool = False
    sentBallKnown: bool = False
    sentTeamLead: bool = False
    shotTargetValid: bool = False
    supportTargetValid: bool = False
    tmImAlive: bool = False
    tmImInVisualKick: bool = False
    upright: bool = False
    plannedKickAction: str = "advance"
    restartKind: object = field(default_factory=lambda: _utils_set_play.Kind_none)

    def teammateAt(self, point):

        def _lambda_1(m):
            return (
                m.isAlive
                and m.coordination.poseValid
                and (
                    math.hypot(
                        point.x - m.robotPoseToField.x, point.y - m.robotPoseToField.y
                    )
                    < 0.46
                )
            )

        return bool(
            any_of(iter_begin(self.tmStatus), iter_end(self.tmStatus), _lambda_1)
        )


TeamData_teammateAt = TeamData.teammateAt
decelerationMps2 = ROLL_DECELERATION


@dataclass
class StrategyState(Record):
    world: WorldModel = field(default_factory=WorldModel, init=False, repr=False, compare=False)
    config: Config = field(default_factory=lambda: Config())
    data: TeamData = field(default_factory=lambda: TeamData())
    match: Match = field(default_factory=lambda: Match())
    nowSeconds: float = 0.0
    decelerationMps2: float = field(default=ROLL_DECELERATION, init=False)
    passRolloutDeceleration_: float = ROLL_DECELERATION
    openingRolloutDeceleration_: float = ROLL_DECELERATION
    adoptedKick: KickExecution = field(default_factory=lambda: KickExecution())
    positionRole_: _utils_formation.SupportState = field(
        default_factory=lambda: _utils_formation.SupportState()
    )
    restartPositionRole_: _utils_formation.SupportState = field(
        default_factory=lambda: _utils_formation.SupportState()
    )
    cornerSecondBall_: _utils_set_play.CornerSecondBall = field(
        default_factory=lambda: _utils_set_play.CornerSecondBall()
    )
    incomingPass_: IncomingPass = field(default_factory=lambda: IncomingPass())
    restart_: Restart = field(default_factory=lambda: Restart())
    restartTouch_: _utils_restart_touch.Guard = field(
        default_factory=lambda: _utils_restart_touch.Guard()
    )
    playBall_: _utils_bhuman_play_ball.PlayBall = field(
        default_factory=lambda: _utils_bhuman_play_ball.PlayBall()
    )
    openPass_: OpenPassTelemetry = field(default_factory=lambda: OpenPassTelemetry())
    # Optional per-frame diagnostics, configured only by the MuJoCo adapter.
    passTrace_: dict | None = None
    canceledPass_: OpenPassTelemetry = field(
        default_factory=lambda: OpenPassTelemetry()
    )
    canceledPassUntil_: float = 0.0
    finalKickStep_: _utils_play_ball_contact_step.ContactStep = field(
        default_factory=lambda: _utils_play_ball_contact_step.ContactStep()
    )
    kickoffAimValid_: bool = False
    kickoffAim_: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    openingKickoff_: _utils_opening_pass.Opening = field(
        default_factory=lambda: _utils_opening_pass.Opening()
    )
    openingPass_: OpeningPass = field(default_factory=lambda: OpeningPass())
    restartPassUntil_: float = 0.0
    restartPassOrigin_: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    teamPassSequence_: int = 0
    previousBallOwner_: int = 0
    activeRoles_: _utils_active_player.RoleHistory = field(
        default_factory=lambda: _utils_active_player.RoleHistory()
    )
    ballVisibility_: _utils_active_player.BallVisibility = field(
        default_factory=lambda: _utils_active_player.BallVisibility()
    )
    fieldIntercept_: _utils_active_player.FieldIntercept = field(
        default_factory=lambda: _utils_active_player.FieldIntercept()
    )
    interceptFrame_: float = -1.0
    duelActive_: bool = False
    dribbleClose_: bool = False
    lastUprightAt_: list = field(default_factory=lambda: [0.0 for _ in range(5)])
    activeBallAgreement_: list = field(
        default_factory=lambda: [_utils_active_player.BallAgreement() for _ in range(5)]
    )
    teamTactic_: _utils_team_world.Tactic = field(
        default_factory=lambda: _utils_team_world.Tactic()
    )

    def msecsSince(self, stamp):
        return (self.nowSeconds - stamp.value) * 1000.0

    def bhumanBallUsable(self):
        if getattr(self, "referenceBallUsable_", None) is not None:
            return bool(self.referenceBallUsable_)
        return bool(
            self.match.ball_location_known
            and self.data.ballDetected
            and (self.msecsSince(self.data.ball.timePoint) < 320.0)
        )

    def updateRelativePos(self, ball):
        pose = copy_value(self.data.robotPoseToField)
        dx = ball.posToField.x - pose.x
        dy = ball.posToField.y - pose.y
        ball.posToRobot = Point(
            dx * math.cos(pose.theta) + dy * math.sin(pose.theta),
            dy * math.cos(pose.theta) - dx * math.sin(pose.theta),
        )
        ball.range_ = math.hypot(dx, dy)
        ball.yawToRobot = math.atan2(ball.posToRobot.y, ball.posToRobot.x)

    def strategyBallAge(self):
        return self.nowSeconds - self.data.ball.timePoint.value

    def teamReportAge(self, m):
        return self.nowSeconds - m.timeLastCom.value

    def flightObservation(self):
        sample = getattr(self, "flightSample_", None)
        if sample is not None:
            return copy_value(sample)
        if getattr(self, "referenceBallUsable_", None) is not None:
            # No accepted camera sample: never relabel an extrapolated estimate.
            return FlightSample(stamp=-1.)
        return FlightSample(
            _utils_team_play.Point(
                self.data.ball.posToField.x, self.data.ball.posToField.y
            ),
            _utils_team_play.Point(self.data.ballEstVelX, self.data.ballEstVelY),
            self.data.ball.timePoint.value,
        )


@dataclass
class Config(Record):
    fieldDimensions: Pitch = field(default_factory=lambda: Pitch())
    playerId: int = 0
    numOfPlayers: int = 5
    vxLimit: float = 2.0
    vyLimit: float = 1.5
    vthetaLimit: float = 1.8
    enableCom: bool = True
    usesBHuman: bool = True
    physicalK1: bool = False
    studioTactics: bool = False
    k1Tactics: bool = False
    cushionPasses: bool = False
    studioCushionScale: float | None = None
    coordinateClaims: bool = False
    openingTolerance: bool = False
    kickSpeedSupported: bool = True
    motionReady: bool = True
    cameraHalfView: float | None = None
    attackingRestartTransfer: float | None = None
    preferSetPlayPass: bool = field(default_factory=lambda: param.PREFER_SET_PLAY_PASS)

    @property
    def observationTactics(self):
        return self.physicalK1 or self.studioTactics


msecsSince = StrategyState.msecsSince
bhumanBallUsable = StrategyState.bhumanBallUsable
updateRelativePos = StrategyState.updateRelativePos
strategyBallAge = StrategyState.strategyBallAge
teamReportAge = StrategyState.teamReportAge


@dataclass
class FlightSample(Record):
    position: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    velocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    stamp: float = 0.0


flightObservation = StrategyState.flightObservation


@dataclass
class KickExecution(Record):
    token: int = 0
    start_ns: int = 0
    request_ns: int = 0


@dataclass
class IncomingPass(Record):
    sender: int = 0
    token: int = 0
    session: int = 0
    sequence: int = 0
    origin_epoch: int | None = None
    target: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    origin: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    lastAnnouncement: float = 0.0
    yieldAt: float = -1.
    flyingAt: float = 0.0
    capturedAt: float = 0.0
    lastOnRoute: float = 0.0
    nearContactAt: float = 0.0
    trapSeenAt: float = -1.0
    openingPlayAt: float = -1.0
    arrival: _utils_pass_plan.PassArrival = field(default_factory=_utils_pass_plan.PassArrival)
    laneSeenAt: float = -1.0
    trajectoryAt: float = 0.0
    lastInterceptAt: float = 0.0
    lastInterceptEta: float = 0.0
    lastInterceptPose: Pose2D = field(default_factory=lambda: Pose2D())
    previousVelocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    heldWhileActive: bool = False
    launch: _utils_pass_plan.ReceiveLaunch = field(
        default_factory=lambda: _utils_pass_plan.ReceiveLaunch()
    )
    armedAt: float = -1.0
    armed: bool = False
    setPlay: bool = False
    opening: bool = False
    control: _utils_team_play.PassControl = field(
        default_factory=lambda: _utils_team_play.PassControl()
    )
    finished: bool = False
    confirmedFlight: bool = False


@dataclass
class Restart(Record):
    kind: object = field(default_factory=lambda: _utils_set_play.Kind_none)
    own: bool = False
    anchorKnown: bool = False
    departed: bool = False
    passLaunched: bool = False
    restartingStop: bool = False
    direct: bool = False
    strong: bool = False
    passArmed: bool = False
    owner: int = 0
    sideline_claim: tuple[int, float, float, float] | None = None
    receiver: int = 0
    secondsRemaining: int = 0
    searchSide: int = 0
    searchX: float = 0.
    approachSide: int = 0
    wallPlayer: int = 0
    wall: _utils_set_play.FreeKickWall = field(
        default_factory=lambda: _utils_set_play.FreeKickWall()
    )
    token: int = 0
    unpaused: float = 0.0
    readySince: float = 0.0
    offerSince: float = 0.0
    placementEpoch: float = 0.0
    anchorTime: float = 0.0
    departedAt: float = 0.0
    approachOdom: tuple | None = None
    approachOdomKey: object = None
    kickOrigin: tuple | None = None
    departureSample: float = -1.
    stagedAt: float = 0.0
    # Near-ball waiting is independent of the current receiver and token.
    nearSince: float = 0.
    nearSeen: float = -1.
    nearOrigin: tuple | None = None
    withdrawnAt: float = -1.
    withdrawalBall: tuple | None = None
    withdrawalOdom: tuple | None = None
    withdrawalKey: object = None
    withdrawalSeen: float = -1.
    stableSince: float = -1.
    displacedAt: float = -1.
    withdrawalExecuted: bool = False
    shortOutlet: bool = False
    outlet_reconsidered: bool = False
    restartGate: str = ""
    passLength: float = 0.0
    kickHeading: float = 0.0
    planAt: float = 0.0
    planChangedAt: float = 0.0
    approachProgressAt: float = 0.0
    approachProgressRange: float = 0.0
    requestedAfter: int = 0
    passRating: float = 0.0
    anchor: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    target: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    launch: _utils_pass_plan.LaunchEvidence = field(
        default_factory=lambda: _utils_pass_plan.LaunchEvidence()
    )


@dataclass
class OpenPassTelemetry(Record):
    receiver: int = 0
    token: int = 0
    started: float = 0.0
    releasedAt: float = 0.0
    launchCandidateAt: float = -1.0
    interruptedAt: float = -1.0
    lastSampleAt: float = -1.0
    lastSampleRange: float = 0.0
    executionUntil: float = 0.0
    usedFinalStepWindow: bool = False
    requestedAfter: int = 0
    adoption: _utils_pass_plan.KickAdoption = field(
        default_factory=lambda: _utils_pass_plan.KickAdoption()
    )
    armed: bool = False
    quick: bool = False
    length: float = 0.0
    origin: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    target: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    initialVelocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    lastSampleVelocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    evidence: _utils_pass_plan.LaunchEvidence = field(
        default_factory=lambda: _utils_pass_plan.LaunchEvidence()
    )


@dataclass
class OpeningPass(Record):
    blockedAt: float = -1.0
    receiver: int = 0
    completed: bool = False
    at: float = -1.0
    offeredAt: float = -1.0
    flightAt: float = -1.0
    stopAt: float = -1.0
    length: float = 0.0
    requestedAfter: int = 0
    armed: bool = False
    nominal: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    origin: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    target: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    departure: _utils_pass_plan.LaunchEvidence = field(
        default_factory=lambda: _utils_pass_plan.LaunchEvidence()
    )
    direct: bool = False
