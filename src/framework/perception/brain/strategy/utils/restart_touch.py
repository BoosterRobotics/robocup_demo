"""Python implementation of utils/restart_touch. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from .._runtime import (
    Record,
    clamp,
    copy_value,
    dataclass,
    divide,
    field,
    math,
    replace,
)
from . import team_play as _utils_team_play


@dataclass
class Release(Record):
    """Local evidence of play resuming before the GC clears our restart."""
    kind: int = 0
    owner: int = 0
    reason: str = ""
    last_time: float = 0.
    stamp: float = -1.
    previous: tuple | None = None
    executed: bool = False

    def update(self, f, plan, incoming, teammates):
        from . import set_play

        team = f.kickingTeam if f.restartTeam is None else f.restartTeam
        eligible = (f.state == 3 and not f.stopped and not f.penalty and not f.shootout
                    and f.subState not in ("STOP", "GET_READY", "SET") and team == f.team
                    and f.restart in (set_play.Kind_throwIn, set_play.Kind_goalKick, set_play.Kind_corner))
        if not eligible or f.restart != self.kind or f.now < self.last_time:
            if self.kind or eligible:
                replace(self, Release(kind=f.restart if eligible else 0, last_time=f.now))
            return False
        self.last_time = f.now
        if self.reason:
            return True
        if (not plan.own or plan.kind != f.restart or not plan.owner or not plan.anchorKnown
                or not plan.unpaused or not f.localized or not f.upright or not f.motionReady):
            return False
        if plan.owner != self.owner:
            self.owner, self.previous, self.executed = plan.owner, None, False
        taker = f.self_id == plan.owner
        if taker:
            if not plan.readySince and not plan.withdrawalExecuted:
                return False
            self.executed |= bool(plan.withdrawalExecuted or plan.passArmed or f.visualExecuting or (
                f.startNs > 0 and f.requestNs >= plan.requestedAfter > 0
                and (not plan.token or f.adoptedToken == plan.token)))
        elif (incoming.setPlay and incoming.sender == plan.owner and incoming.capturedAt > plan.unpaused
              and incoming.flyingAt and 0. <= f.now - incoming.capturedAt < .5
              and f.known and f.ballUsable and not f.ballOut):
            self.reason = "received"
            return True
        elif not incoming.flyingAt:
            # The last kicker broadcasts the existing double-touch guard.
            # Ignore reports from an earlier restart or a different taker.
            sender = teammates[plan.owner - 1]
            sent = sender.timeLastCom.seconds()
            if (sender.isAlive and sender.trustedSourceTime and sender.coordination.poseValid
                    and sent > plan.unpaused and 0. <= f.now - sent <= .5
                    and _utils_team_play.restartYield(sender.intent)
                    and not sender.coordination.restart):
                self.reason = "teammate"
                return True

        # Require distinct, recent exposures. A single pose correction, predicted
        # ball or starting the kick policy is not evidence of a physical touch.
        if not (f.known and f.ballUsable and f.detected and not f.ballOut and 0. <= f.age <= .23):
            return False
        sample = f.flightSample
        stamp = sample.stamp if sample else f.now - f.age
        if stamp <= max(self.stamp, plan.unpaused) or not 0. <= f.now - stamp <= .23:
            return False
        pos = (sample.position.x, sample.position.y) if sample else (f.bx, f.by)
        distance = math.dist(pos, (plan.anchor.x, plan.anchor.y))
        if taker:
            moved = plan.departed and (self.executed or plan.passLaunched)
        else:
            moved = (incoming.setPlay and incoming.sender == plan.owner and incoming.flyingAt
                     and not incoming.finished and incoming.flyingAt >= plan.unpaused)
        previous, dt = self.previous, stamp - self.stamp
        self.stamp = stamp
        self.previous = pos if moved and distance > .40 else None
        if (self.previous and previous and dt <= .25 and math.dist(previous, pos) <= .15 + 6.*dt
                and (not taker or plan.passLaunched or math.hypot(f.rx, f.ry) > .70)):
            self.reason = "departure" if taker else "arrival"
        return bool(self.reason)


def supportDetour(pose, target, ball, future, pitch):
    """Make progress along a tangent when the direct route approaches the ball."""
    here = _utils_team_play.Point(ball.x - pose.x, ball.y - pose.y)
    ahead = _utils_team_play.Point(future.x - pose.x, future.y - pose.y)
    best, gain = None, .0
    for p in (here, ahead):
        for side in (-1., 1.):
            step = _utils_team_play.Point(-side*p.y - .08*p.x, side*p.x - .08*p.y)
            if not safeSupport(step, here, ahead):
                continue
            scale = .7 / math.hypot(step.x, step.y)
            x, y = pose.x + scale*step.x, pose.y + scale*step.y
            if abs(x) > pitch.length*.5 or abs(y) > pitch.width*.5:
                continue
            progress = math.hypot(target.x-pose.x, target.y-pose.y) - math.hypot(target.x-x, target.y-y)
            if progress > gain:
                best, gain = _utils_team_play.Point(x, y), progress
    return best


def safeSupport(command, ball, future, inward=None):
    command = copy_value(command)
    ball = copy_value(ball)
    future = copy_value(future)
    path = _utils_team_play.Point(future.x - ball.x, future.y - ball.y)
    length2 = _utils_team_play.dot(path, path)
    if not math.isfinite(length2) or not math.isfinite(
        _utils_team_play.dot(command, command)
    ):
        return False
    u = (
        clamp(divide(-_utils_team_play.dot(ball, path), length2), 0.0, 1.0)
        if length2 > 1e-08
        else 0.0
    )
    clearance = math.hypot(ball.x + u * path.x, ball.y + u * path.y)
    if (inward is not None and clearance > 2.5 and _utils_team_play.dot(path, ball) > .05
            and _utils_team_play.dot(command, inward) > 0.
            and math.hypot(command.x, command.y) <= .71):
        # The taker is outside the touchline. Even a full 70 cm return
        # leaves >1.8 m to the entire departing ball segment. This permits
        # walking back in, never a second kick or a chase down the lane.
        return True
    return bool(
        clearance > 1.5
        and _utils_team_play.dot(command, ball) <= 0.0
        and (_utils_team_play.dot(command, future) <= 0.0)
    )


def inwardStep(pose, halfWidth):
    if abs(pose.y) <= halfWidth:
        return None
    sign = -math.copysign(1., pose.y)
    return _utils_team_play.Point(sign * math.sin(pose.theta), sign * math.cos(pose.theta))


def touchlineReturn(pose, ball, future, halfLength):
    """An inward step for a taker outside the touchline, in field coordinates."""
    # The requested support slot can lie toward the ball even after the
    # pass is far away. Try straight in, then either tangent to the swept
    # path, biased slightly away to leave room for walk heading errors.
    here = _utils_team_play.Point(ball.x - pose.x, ball.y - pose.y)
    ahead = _utils_team_play.Point(future.x - pose.x, future.y - pose.y)
    inward = -math.copysign(1., pose.y)
    choices = [_utils_team_play.Point(0., inward)]
    for p in (here, ahead):
        side = math.copysign(1., inward * p.x)
        choices.append(_utils_team_play.Point(-side * p.y - .10 * p.x,
                                              side * p.x - .10 * p.y))
    for step in choices:
        length = math.hypot(step.x, step.y)
        if not (step.y * inward > .25 * length and safeSupport(step, here, ahead)):
            continue
        x = pose.x + .70 * step.x / length
        if abs(x) < halfLength - .28:
            return _utils_team_play.Point(x, pose.y + .70 * step.y / length)
    return None


@dataclass
class Guard(Record):
    waiting: bool = False
    previous: Guard_Frame = field(default_factory=lambda: Guard_Frame())
    impulse: Guard_Frame = field(default_factory=lambda: Guard_Frame())

    @staticmethod
    def finite(p):
        p = copy_value(p)
        return bool(math.isfinite(p.x) and math.isfinite(p.y))

    def begin(self):
        replace(self, Guard())
        self.waiting = True

    def forgetVision(self):
        self.previous = Guard_Frame()
        self.impulse = Guard_Frame()

    def observe(self, f, self_id, otherRange):
        f = copy_value(f)
        self_id = copy_value(self_id)
        if not self.waiting:
            return False
        if (
            not math.isfinite(f.stamp)
            or f.stamp < 0.0
            or (not self.finite(f.ball))
            or (not self.finite(f.velocity))
            or (not self.finite(self_id))
        ):
            self.forgetVision()
            return False
        if f.stamp == self.previous.stamp:
            return False
        dt = f.stamp - self.previous.stamp
        if self.previous.stamp < 0.0 or dt < 0.0 or dt > 0.22:
            self.forgetVision()
            self.previous = copy_value(f)
            return False

        def norm(p):
            return math.hypot(p.x, p.y)

        speed = norm(f.velocity)
        oldSpeed = norm(self.previous.velocity)
        away = bool(
            _utils_team_play.distance(self_id, self.previous.ball) > 0.7
            and _utils_team_play.distance(self_id, f.ball) > 0.7
        )
        # A single stopped/rolling model switch is not a touch. The
        # subsequent capture must actually move along the new trajectory.
        if self.impulse.stamp >= 0.0 and away:
            travel = _utils_team_play.Point(
                f.ball.x - self.impulse.ball.x, f.ball.y - self.impulse.ball.y
            )
            age = f.stamp - self.impulse.stamp
            if (
                age <= 0.3
                and age >= 0.035
                and (
                    _utils_team_play.dot(travel, self.impulse.velocity)
                    > 0.065 * norm(self.impulse.velocity)
                )
                and (speed > 0.4)
                and (
                    _utils_team_play.dot(f.velocity, self.impulse.velocity)
                    > 0.7 * speed * norm(self.impulse.velocity)
                )
            ):
                replace(self, Guard())
                return True
            if age > 0.3:
                self.impulse = Guard_Frame()
        else:
            self.impulse = Guard_Frame()
        turn = bool(
            oldSpeed > 0.45
            and _utils_team_play.dot(self.previous.velocity, f.velocity)
            < 0.45 * oldSpeed * speed
        )
        contact = bool(otherRange >= 0.0 and otherRange < 0.65)
        if (
            self.impulse.stamp < 0.0
            and away
            and contact
            and (speed > 0.65)
            and (speed - oldSpeed > 0.65 or turn)
            and (
                _utils_team_play.distance(self.previous.ball, f.ball)
                < 0.1 + dt * max(oldSpeed, speed)
            )
        ):
            self.impulse = copy_value(f)
        self.previous = copy_value(f)
        return False


@dataclass
class Guard_Frame(Record):
    stamp: float = -1.0
    ball: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    velocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )


Guard_finite = Guard.finite
Guard_begin = Guard.begin
Guard_forgetVision = Guard.forgetVision
Guard_observe = Guard.observe
