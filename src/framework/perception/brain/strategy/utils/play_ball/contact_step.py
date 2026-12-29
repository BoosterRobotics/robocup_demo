"""Python implementation of utils/play_ball/contact_step. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
import math
from ..._runtime import Record, copy_value, dataclass, field
from .. import team_play as _utils_team_play

ContactStep_acknowledgementTime = 0.14
ContactStep_stepTime = 0.34
ContactStep_maximumTime = 0.44
ContactStep_resetDistance = 0.26
STUDIO_OCCLUDED_SHOT_LIMIT = 0.75


def studioEarlyContact(ballRange, forward, rivalDistance, bodyTurn):
    """Geometry shared by the Studio support step and its approach check."""
    return (0. < ballRange < .75 and forward > 0. and rivalDistance < 1.35
            and abs(_utils_team_play.angle(bodyTurn)) < math.radians(65.))


@dataclass(frozen=True)
class ContactCommand:
    """Only the strike is committed. Ball position and walking guards stay live."""

    stamp: int
    skill: str
    heading: float
    length: float
    speed: float
    strong: bool
    just_hit: bool
    target: tuple[float, float]

    @classmethod
    def capture(cls, stamp, decision):
        return cls(stamp, decision.skill, decision.kickHeading, decision.length, decision.speed,
                   decision.strong, decision.justHit, (decision.target.x, decision.target.y))

    def matches(self, issued):
        if not issued or issued.stamp < self.stamp:
            return False
        actual = issued.command
        return (actual.skill == self.skill and actual.strong == self.strong and actual.just_hit == self.just_hit
                and actual.length == self.length and actual.speed == self.speed
                and abs(_utils_team_play.angle(actual.heading - self.heading)) < 1e-5)


@dataclass
class ContactStep(Record):
    command: ContactCommand | None = None
    detour: bool = False
    requestedAfter: int = 0
    odomOrigin: tuple | None = None
    odomKey: tuple | None = None
    began: float = -1.0
    adoptBy: float = -1.0
    until: float = -1.0
    direction: float = 0.0
    used: bool = False
    adopted: bool = False
    retried: bool = False
    lateRedirect: bool = False
    usedLateRedirect: bool = False
    requestedShot: bool = False
    firstShotRequest: int = 0
    publishedHeading: float = 0.
    publishedMode: tuple = ()
    stabilizingShot: bool = False
    studioClearStart: tuple[float, float] | None = None
    origin: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )

    def rememberShot(self, stamp, ball, decision):
        """Anchor to the final request after action and handoff gates."""
        if decision.skill not in ("shoot", "duel_shot") or decision.token:
            self.firstShotRequest = 0
            return
        if not self.firstShotRequest or stamp < self.firstShotRequest:
            self.firstShotRequest = stamp
        if not self.used:
            self.origin = copy_value(ball)
        self.publishedHeading = decision.kickHeading
        self.publishedMode = (decision.skill, decision.justHit, decision.strong, decision.length)

    def holdShotChange(self, now, request, ball, distance, kick, heading):
        """Share the single late redirect with pass and fallback proposals."""
        if (not self.firstShotRequest or request < max(self.firstShotRequest, self.requestedAfter)
                or not 0. <= distance <= .35 or self.usedLateRedirect or self.active()):
            return False
        mode = (kick.action, kick.justHit, kick.strong, kick.length)
        if mode == self.publishedMode and abs(_utils_team_play.angle(heading - self.publishedHeading)) <= math.radians(8.):
            return False
        self.stabilizingShot = self.finishAdoptedShot(now, request, ball, self.publishedHeading)
        return self.stabilizingShot

    @staticmethod
    def playable(age, range_, speed, outwardSpeed, entering):
        return bool(
            age >= 0.0
            and age < (0.22 if entering else 0.27)
            and (range_ >= 0.0)
            and (range_ < (0.78 if entering else 0.84))
            and (speed >= 0.0)
            and (speed < (1.15 if entering else 1.35))
            and (outwardSpeed < (0.45 if entering else 0.6))
        )

    @staticmethod
    def canPrepare(range_):
        return bool(range_ < 0.5)

    @staticmethod
    def keepShotBeforePass(range_, turn, kickingShot, shotLaneClear):
        return bool(
            range_ < 0.35
            and kickingShot
            and shotLaneClear
            and (abs(_utils_team_play.angle(turn)) > 0.44)
        )

    def keepShotBeforeFallback(
        self,
        now,
        next_,
        ballX,
        range_,
        turn,
        speedDrop,
        executionRequest,
        shotLaneClear,
    ):
        return bool(
            (next_ == "duel_clear" or next_ == "duel_dribble" or next_ == "advance")
            and ballX > 0.0
            and self.canPrepare(range_)
            and self.adopted
            and self.requestedShot
            and (not self.usedLateRedirect)
            and (now >= self.began)
            and (now - self.began <= ContactStep_maximumTime + ContactStep_stepTime)
            and (self.requestedAfter > 0)
            and (executionRequest >= self.requestedAfter)
            and shotLaneClear
            and (speedDrop > 0.35 or abs(_utils_team_play.angle(turn)) > 0.44)
        )

    def start(
        self, now, request, ball, heading, waitingMotionHasStarted=False, shot=False, *, odom=None, key=None
    ):
        ball = copy_value(ball)
        # A real interception or detour can run longer than the first ACK
        # window. Allow one retry once motion switches to kicking the same
        # ball. An adopted step must never extend itself by starting over.
        if (
            self.active()
            or request <= 0
            or (
                self.used
                and (self.adopted or self.retried or (not waitingMotionHasStarted))
            )
        ):
            return False
        self.retried = bool(self.used)
        self.studioClearStart = None
        self.requestedShot = bool(shot)
        self.requestedAfter = request
        self.began = now
        self.odomOrigin, self.odomKey = odom, key
        self.adoptBy = now + ContactStep_acknowledgementTime
        self.origin = copy_value(ball)
        self.direction = heading
        self.used = True
        return True

    def active(self):
        return bool(self.adoptBy >= 0.0 or self.until >= 0.0)

    @property
    def phase(self):
        if self.command is None:
            return "free"
        if self.detour:
            return "path_wait"
        return "adopted" if self.adopted else "pending"

    def finishing(self, now):
        """One deadline for planning and walking, including the ACK wait."""
        return self.began <= now < max(self.adoptBy, self.until)

    def matchesShot(self, stamp, heading, kick):
        """A late ACK cannot commit a new direction, mode or power."""
        if not self.firstShotRequest or stamp < max(self.firstShotRequest, self.requestedAfter):
            return False
        if self.active() and (not (self.requestedShot or self.lateRedirect)
                              or abs(_utils_team_play.angle(self.direction - heading)) >= 1e-5):
            return False
        return (self.publishedMode == (kick.action, kick.justHit, kick.strong, kick.length)
                and abs(_utils_team_play.angle(heading - self.publishedHeading)) < 1e-5)

    def acknowledge(self, now, request):
        if (
            self.adoptBy < 0.0
            or self.adoptBy < now
            or now < self.began
            or (request < self.requestedAfter)
        ):
            return False
        self.adopted = True
        self.adoptBy = -1.0
        self.until = min(
            now + ContactStep_stepTime, self.began + ContactStep_maximumTime
        )
        return True

    def finishAdoptedShot(self, now, request, ball, heading):
        ball = copy_value(ball)
        if self.usedLateRedirect or self.active() or request <= 0:
            return False
        # Retrying a missing acknowledgement and finishing an acknowledged
        # shot are distinct events. Neither may repeat for the same ball.
        self.usedLateRedirect = True
        self.odomOrigin = self.odomKey = None
        self.adopted = self.usedLateRedirect
        self.used = self.adopted
        self.lateRedirect = True
        self.requestedAfter = request
        self.began = now
        self.until = now + 0.24
        self.origin = copy_value(ball)
        self.direction = heading
        return True

    def displacement(self, ball, odom, key, *, slow=False):
        field_shift = _utils_team_play.distance(ball, self.origin)
        if self.odomOrigin is None or self.odomKey is None:
            return field_shift
        if key != self.odomKey:
            return math.inf
        if odom is None:
            return field_shift
        measured = math.dist(odom, self.odomOrigin)
        # The measured position survives a small localization correction,
        # but also remains unchanged on a miss. Never mask a fast roll.
        if slow and measured < .10 and field_shift < .45:
            return measured
        return max(field_shift, measured)

    def retained(self, now, ball, playableBall, laneOpen, *, shift=None):
        ball = copy_value(ball)
        return bool(
            self.finishing(now)
            and playableBall
            and laneOpen
            and (
                (shift if shift is not None else _utils_team_play.distance(ball, self.origin))
                < ContactStep_resetDistance
            )
        )

    def close(self):
        self.command = None
        self.detour = False
        self.until = -1.0
        self.adoptBy = self.until
        self.lateRedirect = False
        self.stabilizingShot = False


ContactStep.acknowledgementTime = ContactStep_acknowledgementTime
ContactStep.stepTime = ContactStep_stepTime
ContactStep.maximumTime = ContactStep_maximumTime
ContactStep.resetDistance = ContactStep_resetDistance
ContactStep_playable = ContactStep.playable
ContactStep_canPrepare = ContactStep.canPrepare
ContactStep_keepShotBeforePass = ContactStep.keepShotBeforePass
ContactStep_keepShotBeforeFallback = ContactStep.keepShotBeforeFallback
ContactStep_start = ContactStep.start
ContactStep_active = ContactStep.active
ContactStep_acknowledge = ContactStep.acknowledge
ContactStep_finishAdoptedShot = ContactStep.finishAdoptedShot
ContactStep_retained = ContactStep.retained
ContactStep_close = ContactStep.close
