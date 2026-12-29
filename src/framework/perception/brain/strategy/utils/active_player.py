"""Python implementation of utils/active_player. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from ...reference_perception.physics import BALL_RADIUS, field_details
from .._runtime import (
    Pair,
    Record,
    clamp,
    copy_value,
    dataclass,
    deref,
    divide,
    field,
    math,
    replace,
)
from . import team_play as _utils_team_play
from .team_world import MAX_ROLL_PREDICTION
from ..ownership import resolve_claims as resolve_claims

seenThreshold = 1.0
lostThreshold = 4.0
stability = 0.5
observePenalty = 2.0
getUpDuration = 5.0


@dataclass
class Ball(Record):
    position: _utils_team_play.Point = field(default_factory=lambda: _utils_team_play.Point())
    velocity: _utils_team_play.Point = field(default_factory=lambda: _utils_team_play.Point())
    age: float = 8.0
    known: bool = False
    disappeared: bool = True


BallVisibility_expectedMisses = 7


@dataclass
class BallVisibility(Record):
    missed: int = 0

    def observe(self, seen, expected):
        if seen:
            self.missed = 0
        elif expected and self.missed < BallVisibility_expectedMisses:
            self.missed += 1

    def disappeared(self):
        return bool(self.missed >= BallVisibility_expectedMisses)


BallVisibility.expectedMisses = BallVisibility_expectedMisses
BallVisibility_observe = BallVisibility.observe
BallVisibility_disappeared = BallVisibility.disappeared


@dataclass
class Agent(Record):
    id_: int = 0
    position: _utils_team_play.Point = field(default_factory=lambda: _utils_team_play.Point())
    yaw: float = 0.0
    ball: Ball = field(default_factory=lambda: Ball())
    keeper: bool = False
    upright: bool = True
    wasActive: bool = False
    wasObserver: bool = False
    disagrees: bool = False
    lastKicker: bool = False
    downFor: float = 0.0
    disagreementFor: float = 0.0
    disappearedFor: float = 0.0
    ageAtReport: float = -1.0
    reportLag: float = 0.0
    interceptReference: object = None
    finalPassStep: bool = False
    reportedActive: bool = False
    releasing: bool = False
    vx: float = 0.
    vy: float = 0.
    kicking: bool = False


@dataclass
class Field(Record):
    halfLength: float = 0.0
    halfWidth: float = 0.0
    penaltyLength: float = 0.0
    penaltyHalfWidth: float = 0.0
    goalAreaHalfWidth: float = 0.0
    penaltyMark: float = 0.0
    goalHalfWidth: float = 1.3
    carpetBorder: float = 1.0
    lineWidth: float = 0.05

    @classmethod
    def from_pitch(cls, pitch):
        details = field_details(pitch.length, pitch.width)
        return cls(
            pitch.length / 2, pitch.width / 2, pitch.penaltyAreaLength,
            pitch.penaltyAreaWidth / 2, pitch.goalAreaWidth / 2,
            pitch.penaltyDist, pitch.goalWidth / 2,
            carpetBorder=details.carpet_border, lineWidth=details.line_width,
        )


@dataclass
class Selection(Record):
    player: int = 0
    observer: int = 0
    previous: int = 0
    myTime: float = 99.0
    selectedTime: float = 99.0
    rollingWeight: float = 0.0
    myRank: int = 0
    myFieldRank: int = 0
    reference: _utils_team_play.Point = field(default_factory=lambda: _utils_team_play.Point())
    contest: object = field(default_factory=lambda: Selection_Contest_approach)
    bids: list = field(default_factory=lambda: [])


Selection_Contest_approach = 0
Selection_Contest_close = 1
Selection_Contest_rolling = 2


@dataclass
class HandoffConfirmation(Record):
    owner: int = 0
    since: float = 0.0

    def retain(self, choice, incumbent, agents, ordinaryPlay, now, *, challenger=None):

        def decide():
            replace(self, HandoffConfirmation())
            return False

        if not ordinaryPlay or not incumbent or (not choice.player) or (choice.player == incumbent):
            return decide()
        rolling = bool(choice.contest == Selection_Contest_rolling or choice.rollingWeight >= 0.8)
        approach = not rolling and choice.contest == Selection_Contest_approach
        if rolling and choice.selectedTime < 0.65:
            return decide()

        old = next((a for a in agents if a.id_ == incumbent), None)
        if (
            old is None
            or not old.upright
            or old.lastKicker
            or (not old.ball.known)
            or old.ball.disappeared
            or old.disagrees
            or (old.reportLag > 0.75)
            or (old.ball.age > 0.8)
            or (_utils_team_play.distance(old.position, choice.reference) > (2.0 if rolling or approach else 1.25))
        ):
            return decide()
        # While approaching a slow ball, don't start a new kick session for
        # one noisy winning bid against a teammate still reporting control.
        # Never prolong our own request or delay a loose-ball interception.
        if approach and (
            not challenger or challenger.id_ != choice.player or challenger.keeper or old.keeper
            or old.releasing or not old.reportedActive or old.reportLag > .50
            or choice.rollingWeight or challenger.ball.age > .23
            or math.hypot(challenger.ball.velocity.x, challenger.ball.velocity.y) > .5
            or _utils_team_play.distance(challenger.position, challenger.ball.position) < .75
            or _utils_team_play.distance(old.ball.position, challenger.ball.position) > .50
        ):
            return decide()
        # A delayed teammate pose can move a rolling-ball bid by a few
        # tenths. Confirm only near-ties; give a real interception priority.
        if rolling and (
            old.ball.age > 0.4
            or old.reportLag > 0.35
            or _utils_team_play.distance(old.position, old.ball.position) > 2.2
        ):
            return decide()

        bid = next((b for b in choice.bids if b.first == incumbent), None)
        if bid is None or bid.second - choice.selectedTime > (0.22 if rolling else 0.35):
            return decide()
        if self.owner != incumbent or now < self.since:
            self.owner = incumbent
            self.since = now
        elif now - self.since >= 0.12:
            return decide()
        choice.player = incumbent
        choice.selectedTime = bid.second
        return True


HandoffConfirmation_retain = HandoffConfirmation.retain


@dataclass
class RoleHistory(Record):
    reports: list = field(default_factory=lambda: [RoleHistory_Report() for _ in range(6)])
    handoff: HandoffConfirmation = field(default_factory=lambda: HandoffConfirmation())
    yielding: tuple[int, int, int, float, float, float] | None = None

    def accept(self, id_, stamp, role):
        if stamp > self.reports[id_].stamp:
            self.reports[id_] = RoleHistory_Report(stamp, role)

    def role(self, id_):
        return self.reports[id_].role

    def commit(self, active, observer):
        id_ = 1
        while id_ < int(len(self.reports)):
            self.reports[id_].role = (
                RoleHistory_Role_playBall
                if id_ == active
                else (RoleHistory_Role_observe if id_ == observer else RoleHistory_Role_position)
            )
            id_ += 1


RoleHistory_Role_position = 0
RoleHistory_Role_playBall = 1
RoleHistory_Role_observe = 2


@dataclass
class RoleHistory_Report(Record):
    stamp: int = 0
    role: object = field(default_factory=lambda: RoleHistory_Role_position)


RoleHistory_accept = RoleHistory.accept
RoleHistory_role = RoleHistory.role
RoleHistory_commit = RoleHistory.commit


def approach_priority(session, choice, agents, me, deceleration, contact):
    """Resolve simultaneous approach claims without changing a first touch."""
    roles = session.activeRoles_
    now, ball = session.nowSeconds, me.ball.position
    distance = _utils_team_play.distance(me.position, ball)
    if distance < .70 or contact == me.id_ or not choice.player:
        roles.yielding = None
        return ""
    candidates = []
    for peer in agents:
        if (peer is me or peer.keeper or not peer.upright or peer.disagrees
                or peer.lastKicker or peer.releasing or not peer.reportedActive
                or not peer.ball.known or peer.ball.disappeared
                or not 0. <= peer.reportLag <= min(.65, session.policy.claim_age)
                or not 0. <= peer.ageAtReport <= .23
                or math.hypot(peer.ball.velocity.x, peer.ball.velocity.y) >= 1.25):
            continue
        mate = session.data.tmStatus[peer.id_ - 1]
        if (not mate.modernRadio or not mate.ballDetected or mate.ballConfidence < 50.
                or not .05 <= mate.ballRange <= 2.40
                or abs(_utils_team_play.distance(mate.robotPoseToField, peer.ball.position) - mate.ballRange) > .30):
            continue
        projected = _utils_team_play.advanceBall(peer.ball.position, peer.ball.velocity, peer.reportLag, deceleration)
        gap = _utils_team_play.distance(peer.position, ball)
        if _utils_team_play.distance(projected, ball) > .60 or gap > 2.50:
            continue
        if choice.player == peer.id_ and peer.kicking and gap <= 1.35 and mate.ballRange <= 1.05:
            # Record only a peer we actually yielded to on a matching
            # observation. A cached packet never extends this interval.
            roles.yielding = (peer.id_, mate.radioSequence.session, session.origin_epoch, mate.timeLastCom.value,
                              projected.x, projected.y)
        if choice.player != me.id_ or contact or distance > 2.65 or gap > distance + .35:
            continue
        bid = next((b.second for b in choice.bids if b.first == peer.id_), None)
        if bid is None or bid > choice.selectedTime + .90:
            continue
        # Use the same evidence both players have actually advertised.
        # Local hysteresis and the peer age penalty otherwise favour self
        # on both sides when one camera is an exposure ahead.
        sent = session.data.sentBall
        if (not me.reportedActive or not session.data.sentBallKnown or sent.age > .23
                or sent.confidence < 50. or not 0. <= session.msecsSince(session.data.sendTime) <= 750.
                or sent.range_ <= .05 or _utils_team_play.distance(sent.position, ball) > .80):
            continue
        if mate.ballRange + .40 < sent.range_ or (
                abs(mate.ballRange - sent.range_) <= .40 and peer.id_ < me.id_):
            candidates.append((mate.ballRange, peer.id_, bid))
    if candidates:
        _, choice.player, choice.selectedTime = min(candidates)
        return "shared_approach"
    if roles.yielding:
        number, run, origin, stamp, x, y = roles.yielding
        mate = session.data.tmStatus[number - 1]
        if (not 0. <= now - stamp <= min(.75, session.policy.claim_age)
                or origin != session.origin_epoch or math.hypot(ball.x-x, ball.y-y) > .55
                or mate.radioSequence.session != run or session.data.penalty[number - 1]
                or (mate.timeLastCom.value > stamp and mate.isAlive and mate.trustedSourceTime)):
            roles.yielding = None
        elif (choice.player == me.id_ and not me.kicking and distance <= 1.40
              and 0. <= now - mate.timeLastCom.value <= .30
              and not (mate.isAlive and mate.trustedSourceTime)):
            # A short GC dropout can withdraw the teammate before it has
            # physically cleared the ball. Wait a fraction of a stride,
            # without re-electing an unavailable player or reviving its bid.
            choice.player = 0
            return "handoff_gap"
    return ""


def finite(p):
    return bool(math.isfinite(p.x) and math.isfinite(p.y))


def disagrees(self_id, peer, selfRange, peerRange, previously):
    blend = clamp(divide(max(selfRange, peerRange) - 2.5, 12.5), 0.0, 1.0)
    return bool(
        _utils_team_play.distance(self_id, peer)
        > 0.777 + blend * (3.0 - 0.777) + (0.0 if previously else 0.222)
    )


@dataclass
class BallAgreement(Record):
    report: int = 0
    since: float = 0.0
    error: float = 0.0
    different: bool = False

    def accept(self, stamp, now, local, peer, lag, selfPose, peerPose, deceleration):
        if stamp <= self.report:
            return
        self.report = stamp
        peerNow = _utils_team_play.advanceBall(peer.position, peer.velocity, lag, deceleration)
        self.error = _utils_team_play.distance(local.position, peerNow)
        self.different = bool(
            local.known
            and peer.known
            and (local.age >= 0.0)
            and (peer.age - lag >= 0.0)
            and (local.age <= seenThreshold)
            and (peer.age - lag <= seenThreshold)
            and disagrees(
                local.position,
                peerNow,
                _utils_team_play.distance(selfPose, local.position),
                _utils_team_play.distance(peerPose, peerNow),
                self.different,
            )
        )
        if not self.different or self.since <= 0.0:
            self.since = now - peer.age


BallAgreement_accept = BallAgreement.accept


def stopPoint(ball, deceleration):
    return _utils_team_play.advanceBall(
        ball.position,
        ball.velocity,
        divide(math.hypot(ball.velocity.x, ball.velocity.y), max(0.05, deceleration)),
        deceleration,
    )


def clipToCarpet(p, field):
    x = field.halfLength + field.carpetBorder
    y = field.halfWidth + field.carpetBorder
    return _utils_team_play.Point(clamp(p.x, -x, x), clamp(p.y, -y, y))


@dataclass
class Crossing(Record):
    valid: bool = False
    seconds: float = 0.0
    intercept: _utils_team_play.Point = field(default_factory=lambda: _utils_team_play.Point())


@dataclass
class FieldIntercept(Record):
    crossing: Crossing = field(default_factory=lambda: Crossing())
    reference: _utils_team_play.Point = field(default_factory=lambda: _utils_team_play.Point())
    predicted: bool = False
    valid: bool = False
    motionCrossing: Crossing = field(default_factory=lambda: Crossing())


def crossing(a, deceleration, field, continuing=False):
    range_ = _utils_team_play.distance(a.position, a.ball.position)
    speed = math.hypot(a.ball.velocity.x, a.ball.velocity.y)
    fwd = _utils_team_play.Point(math.cos(a.yaw), math.sin(a.yaw))
    side = _utils_team_play.Point(-fwd.y, fwd.x)
    rel = _utils_team_play.Point(a.ball.position.x - a.position.x, a.ball.position.y - a.position.y)
    vx = _utils_team_play.dot(fwd, a.ball.velocity)
    bx = _utils_team_play.dot(fwd, rel)
    if (
        not a.upright
        or not a.ball.known
        or a.ball.age < 0.0
        or (a.ball.age > (0.15 if continuing else 0.1))
        or (range_ > 5.0)
        or (bx <= 0.0)
        or (vx >= 0.0)
        or (speed <= 0.05)
    ):
        return Crossing()
    decel = max(0.05, deceleration)
    if a.ball.velocity.x > 0.0:
        goalTime = divide(field.halfLength - a.ball.position.x, a.ball.velocity.x)
        if (
            goalTime > 0.0
            and goalTime * speed < divide(speed * speed, 2.0 * decel)
            and (abs(a.ball.position.y + goalTime * a.ball.velocity.y) < field.goalHalfWidth)
        ):
            return Crossing()
    travel = divide(-bx * speed, vx)
    disc = speed * speed - 2.0 * decel * travel
    if disc <= 0.0:
        return Crossing()
    time = divide(2.0 * travel, speed + math.sqrt(disc))
    atAxis = _utils_team_play.Point(
        a.ball.position.x + travel * a.ball.velocity.x / speed,
        a.ball.position.y + travel * a.ball.velocity.y / speed,
    )
    width = abs(side.x * (atAxis.x - a.position.x) + side.y * (atAxis.y - a.position.y))
    # Existing interceptions may finish the current block even after entering
    # the final 100 ms. Only a new interception needs the full lead time.
    if (
        time < (0.02 if continuing else 0.1)
        or time > (4.0 if continuing else 3.0)
        or width > (2.2 if continuing else 2.0)
    ):
        return Crossing()
    projected = clamp(
        divide(-_utils_team_play.dot(rel, a.ball.velocity), speed * speed),
        0.0,
        divide(speed, 2.0 * decel),
    )
    nearest = _utils_team_play.Point(
        a.ball.position.x + projected * a.ball.velocity.x,
        a.ball.position.y + projected * a.ball.velocity.y,
    )
    lineAllowance = BALL_RADIUS + field.lineWidth / 2
    for point in (atAxis, nearest):
        if not (
            abs(point.x) <= field.halfLength + lineAllowance
            and abs(point.y) <= field.halfWidth + lineAllowance
        ):
            return Crossing()
    return Crossing(True, time, nearest)


def fieldIntercept(a, deceleration, field, previous=FieldIntercept()):
    range_ = _utils_team_play.distance(a.position, a.ball.position)
    end = stopPoint(a.ball, deceleration)
    blend = clamp(range_ - 0.5, 0.0, 1.0)
    result = FieldIntercept()
    result.valid = bool(a.ball.known and finite(a.ball.position))
    result.reference = clipToCarpet(
        _utils_team_play.Point(
            a.ball.position.x + blend * (end.x - a.ball.position.x),
            a.ball.position.y + blend * (end.y - a.ball.position.y),
        ),
        field,
    )
    fwd = _utils_team_play.Point(math.cos(a.yaw), math.sin(a.yaw))
    delta = _utils_team_play.Point(a.ball.position.x - a.position.x, a.ball.position.y - a.position.y)
    motionEnd = _utils_team_play.Point(
        clamp(end.x, -field.halfLength - 0.15, field.halfLength + 0.15),
        clamp(end.y, -field.halfWidth - 0.15, field.halfWidth + 0.15),
    )
    x = _utils_team_play.dot(delta, fwd)
    endX = _utils_team_play.dot(
        _utils_team_play.Point(motionEnd.x - a.position.x, motionEnd.y - a.position.y),
        fwd,
    )
    angle = abs(_utils_team_play.angle(math.atan2(delta.y, delta.x) - a.yaw))
    minX = 0.4 - 0.2 * clamp(divide(angle - 0.17453, 0.87266), 0.0, 1.0)
    # B-Human distinguishes a predicted interception reference from an
    # actual walking interception. Use the same latched result for both.
    continuing = bool(previous.crossing.valid or previous.predicted)
    candidate = crossing(a, deceleration, field, continuing)
    if candidate.valid and (continuing or x > minX):
        # InterceptBallInformation sends both an actual and a predicted block to motion.
        if endX < (0.3 if previous.crossing.valid else 0.2):
            result.crossing = copy_value(candidate)
        result.predicted = bool(not result.crossing.valid and endX < (1.2 if previous.predicted else 1.0))
        if (result.crossing.valid or result.predicted) and (previous.motionCrossing.valid or range_ > 0.7):
            result.motionCrossing = copy_value(candidate)
    if a.keeper:
        result.reference = copy_value(a.ball.position)
    else:
        bid = candidate if result.crossing.valid or not continuing else crossing(a, deceleration, field)
        if bid.valid:
            result.reference = copy_value(bid.intercept)
    return result


def localIntercept(a, deceleration, field):
    return copy_value(
        deref(a.interceptReference)
        if a.interceptReference
        else fieldIntercept(a, deceleration, field).reference
    )


def keeperArea(ball, field, incumbent):
    offset = 0.0 if incumbent else -0.3
    return bool(
        ball.x < -field.halfLength + field.penaltyLength + offset
        and abs(ball.y) < 0.5 * (field.penaltyHalfWidth + field.goalAreaHalfWidth) + 0.15 + offset
    )


@dataclass
class WalkRate(Record):
    forward: float = 0.0
    lateral: float = 0.0
    rotation: float = 0.0


kApplicationWalkRate = WalkRate(2.0, 1.5, 2.0943951023931953)
kElectionWalkRate = WalkRate(1.0, 0.5, 2.0943951023931953)


def reachPose(from_, yaw, target, heading, rate=copy_value(kApplicationWalkRate)):
    delta = _utils_team_play.Point(target.x - from_.x, target.y - from_.y)
    range_ = math.hypot(delta.x, delta.y)
    bearing = _utils_team_play.angle(math.atan2(delta.y, delta.x) - yaw)
    rotation = _utils_team_play.angle(heading - yaw)
    blend = clamp(divide(range_ - 0.1, 0.9), 0.0, 1.0)
    linear = (
        divide(range_, rate.forward)
        if range_ > 0.4
        else range_
        * (divide(abs(math.cos(bearing)), rate.forward) + divide(abs(math.sin(bearing)), rate.lateral))
    )
    turn = (1.0 - blend) * abs(rotation) + blend * (
        abs(bearing) + abs(_utils_team_play.angle(rotation - bearing))
    )
    return linear + divide(turn, rate.rotation)


def timeToBall(a, ball, field, opponentRestart):
    goal = _utils_team_play.Point(
        (-field.halfLength + field.penaltyMark if opponentRestart else field.halfLength + 0.2),
        0.0,
    )
    heading = math.atan2(goal.y - ball.y, goal.x - ball.x) + (3.141592653589793 if opponentRestart else 0.0)
    offset = 1.1 if opponentRestart else 0.17
    return reachPose(
        a.position,
        a.yaw,
        _utils_team_play.Point(ball.x - offset * math.cos(heading), ball.y - offset * math.sin(heading)),
        heading,
        kElectionWalkRate,
    )


def rollingReference(ball, deceleration, field, horizon=1.5):
    # There is no useful final pose beyond the next touchline or goal line.
    # Out to that boundary, keep the projected point on the trajectory.
    end = _utils_team_play.advanceBall(ball.position, ball.velocity, horizon, deceleration)
    delta = _utils_team_play.Point(end.x - ball.position.x, end.y - ball.position.y)
    fraction = 1.0
    if delta.x != 0.0:
        fraction = min(
            fraction,
            divide(
                (field.halfLength if delta.x > 0.0 else -field.halfLength) - ball.position.x,
                delta.x,
            ),
        )
    if delta.y != 0.0:
        fraction = min(
            fraction,
            divide(
                (field.halfWidth if delta.y > 0.0 else -field.halfWidth) - ball.position.y,
                delta.y,
            ),
        )
    fraction = clamp(fraction, 0.0, 1.0)
    return _utils_team_play.Point(ball.position.x + fraction * delta.x, ball.position.y + fraction * delta.y)


def interceptionTime(a, ball, deceleration, field):
    # Use B-Human's lateral-axis crossing for every candidate on the same
    # field trajectory. Keep it only if the robot can actually reach it.
    receiver = copy_value(a)
    receiver.ball = copy_value(ball)
    receiver.ball.age = 0.0
    # freshness checked once for the common trajectory
    hit = crossing(receiver, deceleration, field)
    if not hit.valid:
        # A player already across the trajectory can block before a walking step starts.
        if (
            a.reportLag > 0.20
            or a.ball.age > 0.30
            or not a.ball.known
            or a.ball.disappeared
            or _utils_team_play.distance(a.ball.velocity, ball.velocity) > 0.65
        ):
            return None
        reported = _utils_team_play.advanceBall(a.ball.position, a.ball.velocity, a.reportLag, deceleration)
        if _utils_team_play.distance(reported, ball.position) > 0.85:
            return None
        hit = crossing(receiver, deceleration, field, continuing=True)
        if (
            not hit.valid
            or hit.seconds >= 0.10
            or _utils_team_play.distance(a.position, hit.intercept) > 0.18
        ):
            return None
        if abs(hit.intercept.x) <= field.halfLength and abs(hit.intercept.y) <= field.halfWidth:
            return hit.seconds
        return None
    if abs(hit.intercept.x) > field.halfLength or abs(hit.intercept.y) > field.halfWidth:
        return None
    forward = _utils_team_play.Point(math.cos(a.yaw), math.sin(a.yaw))
    lateral = _utils_team_play.Point(-forward.y, forward.x)
    delta = _utils_team_play.Point(hit.intercept.x - a.position.x, hit.intercept.y - a.position.y)
    stepTime = math.hypot(
        divide(_utils_team_play.dot(delta, forward), kElectionWalkRate.forward),
        divide(_utils_team_play.dot(delta, lateral), kElectionWalkRate.lateral),
    )
    return hit.seconds if stepTime <= hit.seconds + 0.18 else None


def elect(
    agents,
    self_id,
    teamBall,
    field,
    deceleration,
    opponentRestart,
    ordinaryPlay=True,
    *,
    physical=False,
):
    return Election(agents, self_id, teamBall, field, deceleration, opponentRestart,
                    ordinaryPlay, physical).run()


class Election:
    """One decision tick. Only the session owns persistent behavior state."""

    def __init__(self, agents, self_id, teamBall, field, deceleration, opponentRestart, ordinaryPlay,
                 physical=False):
        self.agents = agents
        self.self_id = self_id
        self.team_ball = teamBall
        self.field = field
        self.deceleration = deceleration
        self.opponent_restart = opponentRestart
        self.ordinary_play = ordinaryPlay
        self.physical = physical

    def run(self):
        self.collect()
        self.compare_balls()
        self.keeper_cover()
        self.rolling_contest()
        self.close_contest()
        return self.select()

    def collect(self):
        self.result = Selection()
        self.me = None
        for a in self.agents:
            if a.id_ == self.self_id:
                self.me = a
            if a.wasActive and (not self.result.previous or a.id_ < self.result.previous):
                self.result.previous = a.id_
        self.team_valid = bool(
            self.team_ball.known and finite(self.team_ball.position) and finite(self.team_ball.velocity)
        )

    def compare_balls(self):
        self.self_eligible = bool(
            self.me and self.can_play(self.me, self.me.id_ == self.result.previous, True)
        )
        # FieldInterceptBallProvider prefers the current ball when it is close.
        # Use the same current-ball contest for *all* bids once a fresh candidate
        # is close, instead of letting a nearby robot use its interception point
        # while another rates the same ball at its distant predicted stop.
        selfHasFreshBall = bool(
            self.self_eligible and self.me.ball.age <= 0.3 and (not self.me.ball.disappeared)
        )
        freshTeam = bool(self.team_valid and self.team_ball.age >= 0.0 and (self.team_ball.age <= 0.35))
        agreedTeam = bool(
            freshTeam
            and selfHasFreshBall
            and (_utils_team_play.distance(self.team_ball.position, self.me.ball.position) < 0.35)
            and (_utils_team_play.distance(self.team_ball.velocity, self.me.ball.velocity) < 0.65)
        )
        # A similarly timed and moving fused report gives different robot views
        # a common trajectory. A delayed report from before a touch must not
        # overwrite that new touch in our local observation.
        self.contest_ball = (
            self.team_ball
            if agreedTeam
            else self.me.ball
            if selfHasFreshBall
            else self.team_ball
            if freshTeam
            else None
        )

    def keeper_cover(self):
        # Do not bid the keeper back onto its departing clearance just because
        # the current ball is still in the keeper zone. A field player must
        # see the same trajectory and be able to meet it. If radio or vision
        # is stale, or nobody can intercept, preserve the normal keeper bid.
        self.covering_keeper = 0
        if (
            self.ordinary_play
            and (not self.opponent_restart)
            and self.contest_ball
            and (self.contest_ball.velocity.x > 1.25)
            and keeperArea(self.contest_ball.position, self.field, True)
        ):
            end = rollingReference(self.contest_ball, self.deceleration, self.field)

            def seesRoll(a):
                return (
                    self.same_ball(a)
                    and (not a.disagrees)
                    and (a.reportLag <= 0.45)
                    and (a.ball.age <= 0.55)
                    and (_utils_team_play.distance(a.ball.velocity, self.contest_ball.velocity) < 0.65)
                )

            if not keeperArea(end, self.field, True):

                def covers_goal(a):
                    return (
                        a.keeper
                        and seesRoll(a)
                        and (self.contest_ball.position.x > a.position.x + 0.25)
                        and (_utils_team_play.distance(a.position, self.contest_ball.position) > 0.55)
                    )

                keeper = next((a for a in self.agents if covers_goal(a)), None)

                def can_intercept(a):
                    if a.keeper or not seesRoll(a):
                        return False
                    eta = interceptionTime(a, self.contest_ball, self.deceleration, self.field)
                    return (
                        eta
                        and eta <= 1.5
                        and (
                            not keeperArea(
                                _utils_team_play.advanceBall(
                                    self.contest_ball.position,
                                    self.contest_ball.velocity,
                                    eta,
                                    self.deceleration,
                                ),
                                self.field,
                                True,
                            )
                        )
                    )

                if keeper is not None and any(can_intercept(a) for a in self.agents):
                    self.covering_keeper = keeper.id_

    def rolling_contest(self):
        self.self_can_play = bool(self.self_eligible and self.self_id != self.covering_keeper)
        self.rolling_weight = 0.0
        self.approach_weight = 0.0
        self.delay_weight = 0.0
        self.roll_horizon = 1.5
        if self.ordinary_play and (not self.opponent_restart) and self.contest_ball:
            rollingSpeed = 1.25
            transitionWidth = 0.45
            speed = math.hypot(self.contest_ball.velocity.x, self.contest_ball.velocity.y)
            nearest = 1.5
            for a in self.agents:
                if self.same_ball(a):
                    nearest = min(nearest, _utils_team_play.distance(a.position, self.contest_ball.position))

            def can_contest(a):
                return (
                    not a.keeper
                    and a.upright
                    and (a.reportLag < 1.2)
                    and (_utils_team_play.distance(a.position, self.contest_ball.position) < 5.0)
                )

            canRoll = bool(
                speed >= rollingSpeed
                and abs(self.contest_ball.position.x) <= self.field.halfLength
                and (abs(self.contest_ball.position.y) <= self.field.halfWidth)
                and any(can_contest(a) for a in self.agents)
            )
            # FieldInterceptBallProvider rates the current position inside 0.5 m
            # and blends it toward the predicted end position out to 1.5 m.
            # Apply that distance blend to the shared bids too: a one-frame
            # velocity impulse cannot switch us to a remote intercept at the
            # feet, while a ball that has actually left is rated immediately.
            if canRoll:
                predictionWeight = clamp(nearest - 0.5, 0.0, 1.0)

                # Like the native provider's interception override, a reachable
                # incoming crossing is more useful than the interpolation. A
                # distant team's estimated meeting point cannot supersede a ball
                # already under someone's feet.
                def sees_rolling_ball(a):
                    return (
                        self.same_ball(a)
                        and interceptionTime(a, self.contest_ball, self.deceleration, self.field) is not None
                    )

                if (
                    predictionWeight > 0.0
                    and predictionWeight < 1.0
                    and any(sees_rolling_ball(a) for a in self.agents)
                ):
                    # Local and fused positions can agree yet differ by up to
                    # .35 m. Crossing the .50 m contact radius by a centimetre
                    # must not replace the entire close-ball bid with the
                    # distant receiver's interception time. Bring that reachable
                    # interception to full weight across the agreement band.
                    predictionWeight = min(1.0, divide(predictionWeight, 0.35))
                self.rolling_weight = (
                    clamp(divide(speed - rollingSpeed, transitionWidth), 0.0, 1.0) * predictionWeight
                )
            if self.rolling_weight == 1.0 or (nearest >= 1.5 and self.rolling_weight > 0.0):
                self.result.contest = Selection_Contest_rolling
            elif nearest < 1.5:
                self.result.contest = Selection_Contest_close
            self.delay_weight = float(self.result.contest != Selection_Contest_approach)
            if (self.physical and self.self_can_play and not self.me.keeper and self.me.ball.age <= .30
                    and not self.me.ball.disappeared):
                # A rolling bid blends travel costs with interception times.
                # Its travel point must not jump from the predicted stop back
                # to the current ball at 1.25 m/s (2.6 m at match friction).
                # Keep contact at the ball, then use the same bounded forecast
                # on both sides of the speed threshold for every bidder.
                self.roll_horizon = MAX_ROLL_PREDICTION
                self.approach_weight = clamp((nearest - 1.10) / .40, 0., 1.)
                # Apply the extra close/interception uncertainty continuously
                # too: on a delayed radio both robots otherwise outbid the other.
                self.delay_weight = max(1. - self.approach_weight, self.rolling_weight)

    def close_contest(self):
        self.result.rollingWeight = self.rolling_weight
        if self.result.contest == Selection_Contest_close:
            # Like the native 'one previously active agent' rule, favor one
            # credible on-ball owner, not every robot's previous local guess.
            # Use known motor adoption before ordinary lead claims; comparable
            # claims use the shirt number on both the sender and receiver.
            claim = None
            for a in self.agents:
                if not self.close_contact(a) or not (a.reportedActive or (a.wasActive and a.kicking)):
                    continue
                if not claim or (a.kicking if a.kicking != claim.kicking else a.id_ < claim.id_):
                    claim = a
            if claim:
                self.result.previous = claim.id_
        self.rolling = bool(self.result.contest == Selection_Contest_rolling)
        self.close = bool(self.result.contest == Selection_Contest_close)
        self.common = bool(self.rolling or self.close)
        self.rolling_target = (
            rollingReference(self.contest_ball, self.deceleration, self.field, self.roll_horizon)
            if self.rolling_weight > 0.0 or self.approach_weight > 0.0
            else _utils_team_play.Point()
        )

    def select(self):
        mayObserve = bool(
            not self.self_eligible
            and self.me
            and self.team_valid
            and self.can_play(self.me, self.me.wasObserver, False)
        )
        local = _utils_team_play.Point()
        if self.approach_weight > 0.0:
            p = self.contest_ball.position
            local = _utils_team_play.Point(
                p.x + self.approach_weight * (self.rolling_target.x - p.x),
                p.y + self.approach_weight * (self.rolling_target.y - p.y),
            )
        elif self.common:
            local = self.contest_ball.position
        elif self.self_can_play:
            local = localIntercept(self.me, self.deceleration, self.field)
        fused = stopPoint(self.team_ball, self.deceleration) if mayObserve else _utils_team_play.Point()
        self.result.reference = copy_value(
            self.rolling_target
            if self.rolling and self.rolling_weight == 1.0
            else local
            if self.self_can_play or self.common
            else fused
        )
        best = float("inf")
        observerTime = best
        observer = 0
        # Red initializes both contests with self. Strict comparison retains
        # self on a tie and does not import teammates' reported cost scalars.
        if self.self_can_play:
            best = self.score(self.me, local, self.me.id_ == self.result.previous, True)
            self.result.bids.append(Pair(self.self_id, best))
            self.result.player = self.self_id
            self.result.myTime = max(0.0, best)
        elif mayObserve:
            observer = self.self_id
            observerTime = self.score(self.me, fused, self.me.wasObserver, False)
        for a in self.agents:
            if a.id_ == self.self_id:
                continue
            if a.id_ != self.covering_keeper and self.can_play(a, a.id_ == self.result.previous, True):
                t = self.score(
                    a,
                    local if self.self_can_play or self.common else stopPoint(a.ball, self.deceleration),
                    a.id_ == self.result.previous,
                    True,
                )
                self.result.bids.append(Pair(a.id_, t))
                if not self.self_can_play or t < self.result.myTime:
                    self.result.myRank += 1
                    if not a.keeper:
                        self.result.myFieldRank += 1
                if t < best:
                    best = t
                    self.result.player = a.id_
            elif mayObserve and self.can_play(a, a.wasObserver, False):
                t = self.score(a, fused, a.wasObserver, False)
                if t < observerTime:
                    observerTime = t
                    observer = a.id_
        if self.result.player:
            self.result.selectedTime = best
            if self.common:
                # Use a narrow tie band only for a common reference. A
                # small pose rounding difference must not elect both players.
                minimum = best
                for id_, t in self.result.bids:
                    if t > minimum + 0.12 or (
                        self.result.player == self.result.previous and id_ != self.result.previous
                    ):
                        continue
                    if id_ == self.result.previous or id_ < self.result.player:
                        self.result.player = id_
                        self.result.selectedTime = t
        if observer and observerTime + observePenalty < best:
            self.result.observer = observer
        return self.result

    def can_play(self, a, incumbent, needsBall):
        if (
            a.lastKicker
            or not finite(a.position)
            or (not math.isfinite(a.yaw))
            or (not a.upright and (not incumbent))
            or (a.disagrees and (not self.me or not self.me.keeper))
        ):
            return False
        age = a.ageAtReport if a.ageAtReport >= 0.0 else a.ball.age
        if a.keeper and (
            self.opponent_restart
            or (needsBall and not keeperArea(a.ball.position, self.field, incumbent))
            or (not incumbent and age > seenThreshold and (needsBall or not self.team_valid))
        ):
            return False
        return not needsBall or (
            a.ball.known
            and finite(a.ball.position)
            and finite(a.ball.velocity)
            and (age >= 0.0)
            and (age <= lostThreshold)
            and (a.ball.age <= lostThreshold)
        )

    def same_ball(self, a):
        if (
            not self.contest_ball
            or not a.upright
            or a.lastKicker
            or a.ball.disappeared
            or (a.reportLag > 0.75)
            or (a.ball.age > 0.8)
            or (not self.can_play(a, a.id_ == self.result.previous, True))
        ):
            return False
        seen = _utils_team_play.advanceBall(a.ball.position, a.ball.velocity, a.reportLag, self.deceleration)
        return _utils_team_play.distance(seen, self.contest_ball.position) < 0.85

    def close_contact(self, a):
        return self.same_ball(a) and _utils_team_play.distance(a.position, self.contest_ball.position) < 1.1

    def score(self, a, ball, incumbent, useBall):
        t = timeToBall(a, ball, self.field, self.opponent_restart)
        if self.rolling_weight > 0.0 and useBall:
            # Reaching the fallback reference pose does not imply arriving
            # before the ball. A credible actual intercept ranks ahead of it.
            rollingTime = (timeToBall(a, self.rolling_target, self.field, self.opponent_restart)
                           + self.roll_horizon)
            if a.reportLag <= 0.75 and a.ball.age <= 0.8 and (not a.ball.disappeared):
                intercept = interceptionTime(a, self.contest_ball, self.deceleration, self.field)
                if intercept:
                    rollingTime = deref(intercept)
            t += self.rolling_weight * (rollingTime - t)
        age = a.ageAtReport if a.ageAtReport >= 0.0 else a.ball.age
        if useBall and (age > seenThreshold or a.ball.disappeared or a.disagrees):
            t += 3.0 + (a.disagreementFor if a.disagrees else 0.0)
        if incumbent:
            t -= stability + self.rolling_weight * (0.15 - stability)
            if self.close and a.kicking and self.close_contact(a):
                t -= 0.7 * (1.0 - self.rolling_weight)
            elif a.finalPassStep and a.upright and (not a.ball.disappeared) and (not a.disagrees):
                t -= 0.36
        # Search accepts bids based on a lost ball. Penalize every stale
        # bid, or a player that just yielded can immediately win back the
        # role with the same observation. Only the incumbent gets the bonus above.
        if useBall and a.ball.disappeared:
            t += 2.0 * max(0.0, a.disappearedFor - seenThreshold)
        if self.delay_weight and useBall:
            # Ball visibility at report time and uncertainty in the old pose
            # are different. Don't treat an old comparable challenger pose as
            # better than a fresh one by a few milliseconds.
            t += self.delay_weight * (min(0.6, 0.45 * a.reportLag)
                                      + 0.8 * clamp(divide(a.ball.age - 0.45, 0.4), 0.0, 1.0))
        if not a.upright:
            t += max(getUpDuration * 0.1, getUpDuration - a.downFor)
        if a.keeper and (not keeperArea(a.ball.position, self.field, incumbent)):
            t *= 2.0
        return t
