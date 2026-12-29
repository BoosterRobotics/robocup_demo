"""5v5 observation and decision types. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from . import strategy
from ._runtime import Record, dataclass, field
from .utils import pass_plan, team_play, team_radio
from .utils.visual_avoidance import ApproachConstraint


@dataclass
class Obstacle(Record):
    """Field-space body or post. Distances are metres, age is seconds."""

    x: float = 0.0
    y: float = 0.0
    radius: float = 0.0
    age: float = 0.0
    color: str = ""
    label: str = "Robot"
    teammate: int = 0
    sightings: int = 1
    fallen: bool = False
    post: bool = False
    track_id: int = 0
    confidence: float = 0.0
    velocity: tuple[float, float] = (0.0, 0.0)
    expected_misses: int = 0
    span: tuple[float, float] | None = None
    partial: bool = False  # wide, cropped body awaiting an independent exposure


@dataclass
class Peer(Record):
    """One teammate's report. Preserve its receipt timestamp across cached reads."""

    id_: int = 0
    lag: float = 0.0
    x: float = 0.0
    y: float = 0.0
    bx: float = 0.0
    by: float = 0.0
    available: int = 0
    seesBall: int = 0
    role: int = 0
    packet: bytes | list[int] = field(default_factory=lambda: [0] * team_radio.packetSize)
    receivedNs: int = 0


@dataclass
class Frame(Record):
    """Inputs for a single decision.

    Field +x points toward the opponent goal; robot +x is forward and +y left.
    bx/by and rx/ry describe the same ball in those respective frames. Use
    metres, seconds and radians. Receipt timestamps use simulation time in
    Studio and the local monotonic clock on K1.
    The roster is a bit mask with bit n set for eligible player n (1 through 5).
    """

    pitch: strategy.Pitch = field(default_factory=strategy.Pitch)
    pose: strategy.Pose2D = field(default_factory=strategy.Pose2D)
    now: float = 0.0
    bx: float = 0.0
    by: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    age: float = 0.0
    confidence: float = 0.0
    self_id: int = 0
    team: int = 0
    keeper: int = 0
    roster: int = 0
    state: int = 0
    restart: int = 0
    kickingTeam: int = 0
    penalty: int = 0
    stopped: int = 0
    secondary: int = 0
    version: int = 20
    known: int = 0
    detected: int = 0
    ballOut: int = 0
    kicking: int = 0
    remaining: int = 0
    firstHalf: int = 0
    regulation: int = 0
    score: int = 0
    opponentScore: int = 0
    packetNumber: int = 0
    simulation: int = 0
    adoptedToken: int = 0
    requestNs: int = 0
    startNs: int = 0
    refereeNs: int = 0
    monotonicNs: int = 0
    imageNs: int = 0
    usesBHuman: bool = True
    motionReady: bool = True
    perceptionReady: bool = True
    kickSpeedSupported: bool = True
    teamColors: tuple = ()
    opponentColors: tuple = ()
    ballUsable: bool | None = None
    visualAcknowledged: bool | None = None
    visualCancelPending: bool = False
    subState: str = ""
    restartTeam: int | None = None
    upright: bool = True
    keeperRobots: tuple | None = None
    flightSample: strategy.FlightSample | None = None
    shootout: bool = False
    shotRound: int = 0
    ballEstimateTime: float | None = None
    localized: bool = True
    visualExecuting: bool = False
    executedPlanNs: int | None = None  # None: legacy runner without a cognition stamp
    kickStep: dict | None = None
    ballMisses: int = 0
    odomBall: tuple | None = None
    odomKey: tuple | None = None
    ballVariance: float = 0.0
    poseVariance: float = 0.0
    yawVariance: float = 0.0
    poseJump: bool = False
    refereeEpoch: int = 0
    refereeSamples: tuple[tuple[int, int], ...] = ()
    illegalPosition: bool = False
    whistle: bool = False
    limited: bool = False
    whistleAnchors: tuple[tuple[int, int], ...] = ()
    tacticalOpponents: tuple[Obstacle, ...] = ()


Action_hold = 0
Action_walk = 1
Action_search = 2
Action_kick = 3


@dataclass
class Decision(Record):
    """Requested action and candidate radio packet, not proof of either execution."""

    action: int = 0
    owner: int = 0
    taker: int = 0
    slot: int = 0
    receive: int = 0
    tactic: int = 0
    avoidBall: int = 1
    target: strategy.Pose2D = field(default_factory=strategy.Pose2D)
    look: team_play.Point = field(default_factory=team_play.Point)
    length: float = 0.0
    speed: float = 0.0
    strong: int = 0
    justHit: int = 0
    avoidanceSide: int = 0
    token: int = 0
    focus: int = 0
    paced: int = 0
    velocity: pass_plan.FocusWalk = field(default_factory=pass_plan.FocusWalk)
    skill: str = "hold"
    packet: list[int] = field(default_factory=lambda: [0] * team_radio.packetSize)
    interceptSeconds: float = 0.0
    kickHeading: float | None = None
    ballObstacle: team_play.Point | None = None  # Field coordinates, metres.
    # Local ball segment, optionally followed by the permitted inward direction.
    restartBallPath: tuple[team_play.Point, ...] | None = None
    arm_mask: int = field(default=0, repr=False)
    approach: ApproachConstraint | None = field(default=None, repr=False)
    duelPath: str = ""
