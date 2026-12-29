"""Python implementation of utils/pass_plan. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from .._runtime import (
    Pair,
    Record,
    clamp,
    copy_value,
    dataclass,
    divide,
    erase,
    field,
    iter_begin,
    iter_end,
    math,
    reverse_begin,
    reverse_end,
    sort_range,
)
from . import team_play as _utils_team_play


@dataclass
class GoalSector(Record):
    target: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    opening: float = 0.0


def goalSector(ball, goalX, goalWidth, blockers):
    ball = copy_value(ball)
    best = GoalSector(_utils_team_play.Point(goalX, 0.0), 0.0)
    if goalX - ball.x < 0.08 or goalWidth < 0.5:
        return copy_value(best)
    inset = 0.19
    low = math.atan2(-goalWidth * 0.5 + inset - ball.y, goalX - ball.x)
    high = math.atan2(goalWidth * 0.5 - inset - ball.y, goalX - ball.x)
    sectors = []
    for p in blockers:
        range_ = _utils_team_play.distance(ball, p)
        if p.x < ball.x + 0.06 or p.x > goalX + 0.12 or range_ < 0.1:
            continue
        center = math.atan2(p.y - ball.y, p.x - ball.x)
        margin = math.asin(min(1.0, divide(0.31, range_)))
        if center + margin > low and center - margin < high:
            sectors.append(Pair(max(low, center - margin), min(high, center + margin)))
    sort_range(iter_begin(sectors), iter_end(sectors))
    start = low

    def consider(end):
        if end - start <= best.opening:
            return
        best.opening = end - start
        best.target = _utils_team_play.Point(
            goalX, ball.y + (goalX - ball.x) * math.tan((start + end) * 0.5)
        )

    for interval in sectors:
        consider(interval.first)
        start = max(start, interval.second)
    consider(high)
    return copy_value(best)


def shotClearance(ball, target, obstacles):
    ball = copy_value(ball)
    target = copy_value(target)
    aim = math.atan2(target.y - ball.y, target.x - ball.x)
    clearance = 3.14
    for p in obstacles:
        range_ = _utils_team_play.distance(p, ball)
        if range_ < 0.08 or p.x < ball.x + 0.06 or p.x > target.x + 0.12:
            continue
        angle = abs(
            _utils_team_play.angle(math.atan2(p.y - ball.y, p.x - ball.x) - aim)
        )
        clearance = min(
            clearance, max(0.0, angle - math.asin(min(1.0, divide(0.3, range_))))
        )
    return clearance


def kickoffTarget(field, opponents):
    field = copy_value(field)
    # DirectKickOff: choose an open sector near the forward direction.
    length = math.hypot(field.x * 0.5, field.y * 0.5)
    best = _utils_team_play.Point(length, 0.0)
    score = -1000000000.0
    for a in [0.0, 0.24, -0.24, 0.43, -0.43, 0.68, -0.68]:
        end = _utils_team_play.Point(length * math.cos(a), length * math.sin(a))
        value = min(
            1.7,
            _utils_team_play.laneClearance(_utils_team_play.Point(), end, opponents),
        ) - 0.26 * abs(a)
        if value > score:
            score = value
            best = copy_value(end)
    return copy_value(best)


def passKickLength(length, angleOrigin, target, receiver):
    angleOrigin = copy_value(angleOrigin)
    target = copy_value(target)
    receiver = copy_value(receiver)
    error = abs(
        _utils_team_play.angle(
            math.atan2(receiver.y - angleOrigin.y, receiver.x - angleOrigin.x)
            - math.atan2(target.y - angleOrigin.y, target.x - angleOrigin.x)
        )
    )
    blend = clamp(divide(error, divide(15.0 * 3.141592653589793, 180.0)), 0.0, 1.0)
    return (1.0 - blend) * max(10.0, 3.0 * length) + blend * length


def kickLength(ball, target, receiver):
    ball = copy_value(ball)
    target = copy_value(target)
    receiver = copy_value(receiver)
    return passKickLength(
        _utils_team_play.distance(ball, target), ball, target, receiver
    )


def nativePassKickLength(fieldBall, relativeBall, target, receiver):
    fieldBall = copy_value(fieldBall)
    relativeBall = copy_value(relativeBall)
    target = copy_value(target)
    receiver = copy_value(receiver)
    # Keep the release's two origins: updateKickParameters uses field
    # distance, while scaleKickStrength subtracts positionRelative from
    # both field endpoints. Changing this changes the shots sent by the
    # same PassToTeammate situation on different parts of the pitch.
    return passKickLength(
        _utils_team_play.distance(fieldBall, target), relativeBall, target, receiver
    )


def receivePosition(ball, target, halfField, nativeMinimum=True):
    ball = copy_value(ball)
    target = copy_value(target)
    halfField = copy_value(halfField)
    # ReceivePass walks to the communicated point, at least four metres down the ray.
    length = _utils_team_play.distance(ball, target)
    if nativeMinimum and length > 1e-06 and (length < 4.0):
        target = _utils_team_play.Point(
            ball.x + divide((target.x - ball.x) * 4.0, length),
            ball.y + divide((target.y - ball.y) * 4.0, length),
        )
    return _utils_team_play.Point(
        clamp(target.x, -halfField.x + 0.18, halfField.x - 0.18),
        clamp(target.y, -halfField.y + 0.18, halfField.y - 0.18),
    )


def faceBall(robot, ball, fallback):
    robot = copy_value(robot)
    ball = copy_value(ball)
    return (
        math.atan2(ball.y - robot.y, ball.x - robot.x)
        if _utils_team_play.distance(robot, ball) > 0.1
        else fallback
    )


@dataclass
class FocusWalk(Record):
    vx: float = 0.0
    vy: float = 0.0
    yaw: float = 0.0


WalkIntent_position = 0
WalkIntent_receive = 1
WalkIntent_restart = 2
WalkIntent_guard = 3
WalkIntent_keeperGuard = 4


@dataclass
class WalkLimits(Record):
    forward: float = 0.0
    lateral: float = 0.0
    yaw: float = 0.0


kK1WalkLimits = WalkLimits(2.0, 1.5, 1.8)


def focusWalk(
    x, y, turn, intent, limits, ballRange=float("inf"), stagingWaypoint=False, *, longCover=False, duel=False
):
    limits = copy_value(limits)
    restart = bool(intent == WalkIntent_restart)
    receiving = bool(intent == WalkIntent_receive)

    def band(value, begin, end):
        t = clamp(divide(value - begin, end - begin), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def mix(near, far, blend):
        return near + (far - near) * blend

    distance = math.hypot(x, y)
    space = band(ballRange, 0.75, 2.3)
    far = band(distance, 0.55, 2.2) * space
    forward = 0.8
    backward = 0.48
    side = 0.55
    rotation = 1.35
    if intent == WalkIntent_position:
        forward = mix(forward, limits.forward, far)
        side = mix(side, limits.lateral, far)
        backward = mix(backward, min(1.0, limits.forward), far)
        rotation = mix(rotation, limits.yaw, far)
        # WalkToPoseEngine: travel diagonally toward a distant position
        # within the target-of-interest cone; close to arrival face the ball.
        bearing = math.atan2(y, x)
        fromFacing = _utils_team_play.angle(bearing - turn)
        # An already aligned robot can strafe immediately. Only turn away
        # from the ball when it avoids a long, slow backward route.
        travelTurn = math.copysign(0.7 * band(abs(fromFacing), 1.25, 2.55), fromFacing)
        turn = _utils_team_play.angle(turn + far * travelTurn)
    elif receiving:
        room = band(distance, 0.4, 1.35) * space
        forward = mix(0.72, 1.0, room)
        backward = mix(0.43, 0.6, room)
        # Use the same 1 m/s ceiling in any direction, so a receiver
        # can prepare sideways at distance without running through a ball.
        side = mix(0.53, 1.0, room)
        rotation = limits.yaw
    elif restart:
        # Blend into the usual restart pace before the final positioning
        # steps, keeping the existing turn rate and the ball in view.
        room = band(distance, 1.25, 2.8) * space if longCover and not stagingWaypoint else 0.
        forward = mix(0.65, 1.0, room)
        backward = 0.43
        side = mix(0.43, 0.7, room)
        rotation = 0.88
    elif intent == WalkIntent_keeperGuard:
        # Ordinary goal coverage stays quiet near the standing point.
        # A longer trip across the goal need not use the duel-block cap.
        forward = 1.0
        backward = 0.55
        side = mix(0.5, 0.9, band(distance, 0.25, 1.2))
        rotation = limits.yaw
    else:
        forward = 1.0
        backward = 0.5
        side = 0.5
        rotation = limits.yaw
    forward = min(forward, limits.forward)
    backward = min(backward, limits.forward)
    side = min(side, limits.lateral)
    magnitude = abs(turn)
    faceScale = clamp(divide(1.75 - magnitude, 1.3), 0.1 if receiving else 0.32, 1.0)
    # A checked restart detour may need a final few centimetres before the
    # next safe chord opens up. Only the destination uses the wider stop band.
    settled = bool(
        distance < 0.025
        if restart and stagingWaypoint or duel
        else abs(x) < 0.1 and abs(y) < 0.1
    )
    yawLimit = min(rotation, limits.yaw)
    yaw = (
        0.0 if settled and magnitude < 0.14 else clamp(2.0 * turn, -yawLimit, yawLimit)
    )
    if settled:
        return FocusWalk(0.0, 0.0, yaw)
    if intent == WalkIntent_position:
        # Blend out the extra near-pose rotation penalty only on long,
        # visible routes with a modest heading correction. MotionCore
        # still limits translation using the requested turn rate.
        faceScale = mix(faceScale, 1.0, far * (1.0 - band(magnitude, 0.65, 1.15)))
        # Stop within the remaining travel at the K1 walk ramp's nominal
        # deceleration instead of asking for a full step through the target.
        brake = math.sqrt(2.0 * max(0.0, distance - 0.06))
        forward = min(forward, brake)
        backward = min(backward, brake)
        side = min(side, brake)
    along = forward if x >= 0.0 else backward
    vx = 1.45 * x if along > 0.0 else 0.0
    vy = 1.45 * y if side > 0.0 else 0.0
    combined = max(
        1.0,
        math.hypot(
            divide(vx, along) if along > 0.0 else 0.0,
            divide(vy, side) if side > 0.0 else 0.0,
        ),
    )
    scale = min(
        divide(faceScale, combined),
        divide(1.0, math.hypot(vx, vy)) if receiving else 1.0,
    )
    return FocusWalk(vx * scale, vy * scale, yaw)


def flightTime(metres, speed, deceleration):
    arrivalSquared = speed * speed - 2.0 * deceleration * metres
    if arrivalSquared < 0.0 or speed <= 0.0:
        return float("inf")
    return divide(2.0 * metres, speed + math.sqrt(arrivalSquared))


def receiveFallbackTime(eta, speed, modelDecay, passDecay):
    """Retain a field-intercept stance only if this pass can reach it in time."""
    if not (eta > 0 and speed > 0 and modelDecay > 0 and passDecay > 0) or eta > speed / modelDecay:
        return 0.0
    if modelDecay == passDecay:
        return eta
    travel = (speed - 0.5 * modelDecay * eta) * eta
    arrival = flightTime(travel, speed, passDecay)
    return arrival if math.isfinite(arrival) and arrival + 0.02 >= eta else 0.0


def settledReceiver(origin, target, robot, angleError):
    """A short restart cannot compensate for a large cross-track miss."""
    dx, dy = target.x - origin.x, target.y - origin.y
    across = abs(dx * (robot.y - target.y) - dy * (robot.x - target.x))
    return (across <= .24 * math.hypot(dx, dy)
            and _utils_team_play.distance(robot, target) < .45 and abs(angleError) < .45)


def onReceiveCourse(origin, target, ball):
    origin = copy_value(origin)
    target = copy_value(target)
    ball = copy_value(ball)
    ray = _utils_team_play.Point(target.x - origin.x, target.y - origin.y)
    length = math.hypot(ray.x, ray.y)
    if length < 0.4:
        return False
    delta = _utils_team_play.Point(ball.x - origin.x, ball.y - origin.y)
    along = divide(_utils_team_play.dot(ray, delta), length)
    lateral = divide(abs(ray.x * delta.y - ray.y * delta.x), length)
    return bool(along > 0.28 and lateral < 0.55 + 0.42 * along)


def rollingOnRoute(origin, target, ball, velocity):
    origin = copy_value(origin)
    target = copy_value(target)
    ball = copy_value(ball)
    velocity = copy_value(velocity)
    route = _utils_team_play.Point(target.x - origin.x, target.y - origin.y)
    progress = _utils_team_play.Point(ball.x - origin.x, ball.y - origin.y)
    length = math.hypot(route.x, route.y)
    speed = math.hypot(velocity.x, velocity.y)
    return bool(
        length > 0.5
        and speed > 0.27
        and (_utils_team_play.dot(route, velocity) > 0.55 * length * speed)
        and (_utils_team_play.dot(route, progress) < (length + 1.2) * length)
        and onReceiveCourse(origin, target, ball)
    )


def collectableStop(origin, target, ball, velocity, receiver):
    origin = copy_value(origin)
    target = copy_value(target)
    ball = copy_value(ball)
    velocity = copy_value(velocity)
    receiver = copy_value(receiver)
    route = _utils_team_play.Point(target.x - origin.x, target.y - origin.y)
    length = math.hypot(route.x, route.y)
    progress = _utils_team_play.Point(ball.x - origin.x, ball.y - origin.y)
    return bool(
        length > 0.5
        and math.hypot(velocity.x, velocity.y) < 0.54
        and (_utils_team_play.distance(receiver, ball) < 2.8)
        and (_utils_team_play.dot(route, progress) > length * min(1.0, 0.38 * length))
        and (_utils_team_play.dot(route, progress) < (length + 0.95) * length)
        and onReceiveCourse(origin, target, ball)
    )


def receiveFlightPosition(origin, target, ball, velocity, deceleration):
    origin = copy_value(origin)
    target = copy_value(target)
    ball = copy_value(ball)
    velocity = copy_value(velocity)
    if not onReceiveCourse(origin, target, ball):
        return copy_value(target)
    ray = _utils_team_play.Point(target.x - origin.x, target.y - origin.y)
    length = _utils_team_play.distance(origin, target)
    speed = math.hypot(velocity.x, velocity.y)
    if _utils_team_play.dot(ray, velocity) < -0.15 * length:
        return copy_value(target)
    stop = _utils_team_play.advanceBall(
        ball, velocity, divide(speed, deceleration), deceleration
    )
    remaining = _utils_team_play.Point(target.x - stop.x, target.y - stop.y)
    # With a confirmed pass, advance toward a short ball instead of
    # moving the rendezvous another four metres away from the ball.
    return copy_value(
        stop
        if _utils_team_play.dot(ray, remaining) > 0.55 * length
        and onReceiveCourse(origin, target, stop)
        else target
    )


@dataclass
class ReceiveContact(Record):
    stance: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    yaw: float = 0.0
    seconds: float = 0.0
    valid: bool = False


def interceptLateralReach(limits):
    limits = copy_value(limits)
    # A velocity request is not guaranteed real displacement. Leave some
    # room for gait, support-foot switches and control/vision delay.
    return max(0.01, 0.73 * limits.lateral)


def receiveContact(
    robot,
    yaw,
    ball,
    velocity,
    deceleration,
    half,
    imminent=False,
    limits=copy_value(kK1WalkLimits),
):
    robot = copy_value(robot)
    ball = copy_value(ball)
    velocity = copy_value(velocity)
    half = copy_value(half)
    limits = copy_value(limits)
    speed = math.hypot(velocity.x, velocity.y)
    if speed < 0.32 or deceleration <= 0.0:
        return ReceiveContact()
    ray = _utils_team_play.Point(divide(velocity.x, speed), divide(velocity.y, speed))
    side = _utils_team_play.Point(-ray.y, ray.x)
    rel = _utils_team_play.Point(robot.x - ball.x, robot.y - ball.y)
    lateral = _utils_team_play.dot(rel, side)
    toeSide = math.copysign(0.065, lateral) if abs(lateral) > 0.04 else 0.065
    limit = min(3.0, divide(speed, deceleration))
    facing = math.atan2(-ray.y, -ray.x)
    turn = abs(_utils_team_play.angle(facing - yaw))
    forward = _utils_team_play.Point(math.cos(yaw), math.sin(yaw))
    left = _utils_team_play.Point(-forward.y, forward.x)
    t = 0.1
    while t <= limit + 0.001:
        s = (speed - 0.5 * deceleration * t) * t
        hit = _utils_team_play.Point(ball.x + s * ray.x, ball.y + s * ray.y)
        stance = _utils_team_play.Point(
            hit.x + 0.2 * ray.x + toeSide * side.x,
            hit.y + 0.2 * ray.y + toeSide * side.y,
        )
        if abs(stance.x) > half.x or abs(stance.y) > half.y:
            break
        step = _utils_team_play.Point(stance.x - robot.x, stance.y - robot.y)
        x = _utils_team_play.dot(step, forward)
        y = _utils_team_play.dot(step, left)
        forwardSpeed = max(0.01, min(0.5 if x < 0.0 else 0.9, limits.forward))
        translation = math.hypot(
            divide(x, forwardSpeed), divide(y, interceptLateralReach(limits))
        )
        if translation <= max(0.0, t - 0.13) + 0.17 and (
            imminent
            or divide(turn, max(0.01, limits.yaw)) <= t + 0.35
            or _utils_team_play.distance(robot, stance) < 0.28
        ):
            return ReceiveContact(copy_value(stance), facing, t, True)
        t += 0.08
    return ReceiveContact()


def interceptWalk(x, y, turn, seconds, limits=copy_value(kK1WalkLimits)):
    limits = copy_value(limits)
    # WalkToPoint's target of interest stays on the arriving ball. For a
    # time-critical block translate and orient simultaneously.
    gain = clamp(divide(1.0, max(0.3, seconds - 0.1)), 1.45, 3.3)
    # Near contact prefer a planted step to running forwards through
    # the ball. Keep the lateral command available for the final block.
    near = bool(seconds < 0.38 and abs(x) < 0.3)
    forward = max(0.0, min(limits.forward, 0.26 if near else 1.1))
    backward = max(0.0, min(limits.forward, 0.18 if near else 0.58))
    side = max(0.0, limits.lateral)
    yawLimit = max(0.0, limits.yaw)
    yaw = 0.0 if abs(turn) < 0.08 else clamp(1.8 * turn, -yawLimit, yawLimit)
    vx = 0.0 if abs(x) < 0.045 else clamp(gain * x, -backward, forward)
    vy = 0.0 if abs(y) < 0.045 else clamp(gain * 1.2 * y, -side, side)
    along = backward if vx < 0.0 else forward
    turnDemand = divide(abs(yaw), yawLimit) if yawLimit > 0.0 else 0.0
    scale = divide(
        1.0 - 0.22 * turnDemand,
        max(
            1.0,
            math.hypot(
                divide(vx, along) if along > 0.0 else 0.0,
                divide(vy, side) if side > 0.0 else 0.0,
            ),
        ),
    )
    return FocusWalk(vx * scale, vy * scale, yaw)


def useInterceptStep(x, y, seconds):
    # Walk to a distant interception stance at normal gait first. The
    # phase override solves the next foot placement; use it for the final
    # step or to keep an already nearby ball from slipping between feet.
    return bool(seconds > 0.0 and (seconds <= 0.75 or math.hypot(x, y) <= 0.55))


def receiveKeepsMotion(established, rolling, collect, grace):
    return bool(established and (rolling or collect or grace))


ReceiveFlight_pending = 0
ReceiveFlight_inferred = 1
ReceiveFlight_reported = 2


def replacesReceive(held, same, newer, validOffer, inFlight, armed, sentAt, impulse):
    if same or not newer:
        return False
    # A trusted departure supersedes a different requested receiver. A
    # published flight survives the sender's normal return to PlayBall.
    if held == ReceiveFlight_pending or (validOffer and inFlight):
        return True
    if held == ReceiveFlight_reported:
        return False
    # The inference is provisional. A newer armed route or a withdrawal
    # sent before the observed impulse disproves the old receiver identity.
    return bool(validOffer and armed or (impulse >= 0.0 and sentAt < impulse))


def receiveOverridesPlayBall(
    established, locallyArriving, reachableBlock, completingBlock
):
    return bool(established and (locallyArriving and reachableBlock or completingBlock))


def receiveTakesMotion(
    established,
    locallyArriving,
    reachableBlock,
    completingBlock,
    collecting,
    executingNearKick,
    eta,
):
    imminent = bool(eta > 0.0 and eta <= 0.2)
    return bool(
        receiveOverridesPlayBall(
            established,
            locallyArriving,
            reachableBlock and (not executingNearKick or imminent),
            completingBlock,
        )
        or (collecting and (not executingNearKick))
    )


def continueReceiveBlock(
    observationAge, sincePlan, eta, range_, rollingAndApproaching, opponentAtBall
):
    # Do not start a new intercept on stale vision. If a single frame is
    # missing, finish the recent near intercept pose rather than issuing a
    # kick command between two observations of the same arriving pass.
    return bool(
        observationAge > 0.15
        and observationAge < 0.24
        and (sincePlan >= 0.0)
        and (sincePlan < 0.16)
        and (eta >= -0.07)
        and (eta < 0.48)
        and (range_ < 1.75)
        and rollingAndApproaching
        and (not opponentAtBall)
    )


def finishCloseReceiveStep(sincePlan, eta, range_, speed, contested, radialSpeed=0.0):
    # Passing the torso's projected center can happen before the swing foot
    # reaches the ball. Keep one recent, close step; do not lock play to a
    # missed or contested ball once it leaves the immediate contact area.
    return bool(
        not contested
        and sincePlan >= 0.0
        and (sincePlan < 0.22)
        and (eta >= -0.06)
        and (eta <= 0.38)
        and (range_ < 0.57)
        and (speed > 0.32)
        and (speed < 2.6)
        and (radialSpeed <= 0.2)
    )


def observedTrap(before, after, dt, decay):
    incoming = math.hypot(before.x, before.y)
    outgoing = math.hypot(after.x, after.y)
    return (0. < dt <= .22 and incoming >= .75 and outgoing < 1.45
            and incoming - outgoing > decay * dt + .30
            and _utils_team_play.distance(before, after) > .55)


def playableAfterTrap(elapsed, relative, velocity):
    if not (0. <= elapsed <= .85 and relative.x >= -.04 and abs(relative.y) < .30
            and math.hypot(relative.x, relative.y) < .52 and math.hypot(velocity.x, velocity.y) <= .80):
        return False
    if _utils_team_play.dot(relative, velocity) < -.02:
        return False
    x, y = relative.x + .20 * velocity.x, relative.y + .20 * velocity.y
    return x >= -.04 and abs(y) < .30 and math.hypot(x, y) < .62


def retrieveAfterContact(secondsSinceNear, range_, speed, owner):
    return bool(
        secondsSinceNear >= 0.0
        and secondsSinceNear < (2.6 if owner else 0.7)
        and (range_ < (2.05 if owner else 1.05))
        and (speed < 1.75)
    )


def bracketsKick(before, after, adopted):
    return bool(
        adopted > 0.0
        and before >= adopted
        and (after > before)
        and (after - before < 0.22)
    )


finalStepRange = 0.55
finalStepWindow = 0.34


def translatedPassTarget(origin, target, ball):
    origin = copy_value(origin)
    target = copy_value(target)
    ball = copy_value(ball)
    return _utils_team_play.Point(
        ball.x + (target.x - origin.x), ball.y + (target.y - origin.y)
    )


@dataclass
class KickAdoption(Record):
    before: list = field(default_factory=lambda: [])
    at: float = -1.0

    def remember(self, stamp, velocity):
        velocity = copy_value(velocity)
        if stamp < 0.0 or (not not self.before and stamp <= self.before[-1].stamp):
            return
        if self.at >= 0.0 and stamp >= self.at:
            return
        self.before.append(KickAdoption_Sample(stamp, copy_value(velocity)))
        while len(self.before) > 28 or stamp - self.before[0].stamp > 0.45:
            erase(self.before, iter_begin(self.before))

    def newLaunch(self, observed, origin, target, velocity, initial):
        origin = copy_value(origin)
        target = copy_value(target)
        velocity = copy_value(velocity)
        initial = copy_value(initial)
        if self.at < 0.0 or observed <= self.at:
            return False
        old = copy_value(initial)
        ray = _utils_team_play.Point(target.x - origin.x, target.y - origin.y)
        s = reverse_begin(self.before)
        while s != reverse_end(self.before):
            if s.stamp >= self.at:
                s += 1
                continue
            if self.at - s.stamp <= 0.24:
                old = copy_value(s.velocity)
            break
            s += 1
        length = _utils_team_play.distance(origin, target)
        if length < 0.25:
            return False
        return bool(
            _utils_team_play.dot(
                _utils_team_play.Point(velocity.x - old.x, velocity.y - old.y), ray
            )
            > 0.34 * length
            and _utils_team_play.dot(velocity, ray) > 0.35 * length
        )


@dataclass
class KickAdoption_Sample(Record):
    stamp: float = 0.0
    velocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )


KickAdoption_remember = KickAdoption.remember
KickAdoption_newLaunch = KickAdoption.newLaunch
Departure_still = 0
Departure_onRoute = 1
Departure_offRoute = 2


def classify(origin, target, now, velocity):
    origin = copy_value(origin)
    target = copy_value(target)
    now = copy_value(now)
    velocity = copy_value(velocity)
    route = _utils_team_play.Point(target.x - origin.x, target.y - origin.y)
    delta = _utils_team_play.Point(now.x - origin.x, now.y - origin.y)
    length = math.hypot(route.x, route.y)
    moved = _utils_team_play.distance(now, origin)
    if length < 0.5 or moved < 0.22:
        return Departure_still
    unit = _utils_team_play.Point(divide(route.x, length), divide(route.y, length))
    forward = _utils_team_play.dot(delta, unit)
    across = abs(delta.x * unit.y - delta.y * unit.x)
    if (
        forward > 0.22
        and across < 0.23 + 0.58 * forward
        and (_utils_team_play.dot(velocity, unit) > 0.16 or forward > 0.45)
    ):
        return Departure_onRoute
    if moved > 0.52 or (
        moved > 0.31 and math.hypot(velocity.x, velocity.y) > 0.55 and (forward < 0.12)
    ):
        return Departure_offRoute
    return Departure_still


@dataclass
class LaunchEvidence(Record):
    pending: object = field(default_factory=lambda: Departure_still)
    since: float = 0.0
    last: float = 0.0

    def observe(self, result, stamp):
        if stamp <= self.last:
            return Departure_still
        if result != self.pending or stamp - self.last > 0.23:
            self.pending = result
            self.since = stamp
        self.last = stamp
        return (
            result
            if result != Departure_still and self.last - self.since >= 0.045
            else Departure_still
        )


LaunchEvidence_observe = LaunchEvidence.observe


def launchImpulse(origin, target, before, after, alignment=0.72):
    origin = copy_value(origin)
    target = copy_value(target)
    before = copy_value(before)
    after = copy_value(after)
    ray = _utils_team_play.Point(target.x - origin.x, target.y - origin.y)
    len_ = _utils_team_play.distance(target, origin)
    speed = math.hypot(after.x, after.y)
    if len_ < 0.5 or speed < 0.35:
        return False
    return bool(
        _utils_team_play.dot(
            _utils_team_play.Point(after.x - before.x, after.y - before.y), ray
        )
        > 0.34 * len_
        and _utils_team_play.dot(after, ray) > alignment * speed * len_
    )


def observeLaunch(evidence, origin, target, ball, velocity, stamp):
    origin = copy_value(origin)
    target = copy_value(target)
    ball = copy_value(ball)
    velocity = copy_value(velocity)
    measured = classify(origin, target, ball, velocity)
    length = _utils_team_play.distance(origin, target)
    ray = _utils_team_play.Point(target.x - origin.x, target.y - origin.y)
    # A localization jump can satisfy the displacement test. Require
    # movement in the advertised direction as well, including when
    # confirming the last command after the strategy has been changed.
    if (
        measured == Departure_onRoute
        and _utils_team_play.dot(velocity, ray) < 0.24 * length
    ):
        measured = Departure_still
    return evidence.observe(measured, stamp)


@dataclass
class ReceiveLaunch(Record):
    last: float = -1.0
    impulse: float = -1.0
    position: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    velocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    motion: LaunchEvidence = field(default_factory=lambda: LaunchEvidence())

    def observe(self, origin, target, point, speed, stamp, armedAt):
        origin = copy_value(origin)
        target = copy_value(target)
        point = copy_value(point)
        speed = copy_value(speed)
        if stamp < armedAt or stamp <= self.last:
            return False
        if self.last < 0.0 or stamp - self.last > 0.23:
            self.impulse = -1.0
            self.motion = LaunchEvidence()
        # Without a departure report, a kick on a nearby ray may actually
        # be a new pass to another receiver. Require closer agreement here.
        elif _utils_team_play.distance(self.position, origin) < 0.65 and launchImpulse(
            origin, target, self.velocity, speed, 0.9
        ):
            self.impulse = stamp
            self.motion = LaunchEvidence()
        self.last = stamp
        self.position = copy_value(point)
        self.velocity = copy_value(speed)
        if self.impulse < 0.0 or stamp - self.impulse > 0.42:
            return False
        return bool(
            observeLaunch(self.motion, origin, target, point, speed, stamp)
            == Departure_onRoute
        )


ReceiveLaunch_observe = ReceiveLaunch.observe


@dataclass
class PassArrival(Record):
    """Recognize a pass near its intended receiver from two distinct local exposures."""
    previous: _utils_team_play.Point = field(default_factory=_utils_team_play.Point)
    first: float = -1.
    last: float = -1.

    def observe(self, origin, target, robot, ball, velocity, stamp, now, decay, reachable=None):
        if not (math.isfinite(now) and 0. <= stamp <= now and now - stamp <= .15):
            self.first = -1.
            return False
        if stamp <= self.last:
            return False
        self.last = stamp
        dx, dy = target.x - origin.x, target.y - origin.y
        length, speed = math.hypot(dx, dy), math.hypot(velocity.x, velocity.y)
        if not (length > .65 and .40 <= speed <= 6. and math.isfinite(decay) and decay > 0.
                and _utils_team_play.distance(robot, target) <= 1.15):
            self.first = -1.
            return False
        ux, uy = velocity.x / speed, velocity.y / speed
        px, py = ball.x - origin.x, ball.y - origin.y
        along = (px * dx + py * dy) / length
        across = abs(dx * py - dy * px) / length
        rx, ry = robot.x - ball.x, robot.y - ball.y
        distanceToUs = rx * ux + ry * uy
        if not (.45 < along < length + .25 and across < .30 + .10 * along
                and dx * ux + dy * uy > .84 * length and .08 < distanceToUs <= 2.55):
            self.first = -1.
            return False
        toFeet = max(0., distanceToUs - .20)
        endSpeed2 = speed * speed - 2. * decay * toFeet
        if endSpeed2 >= 0.:
            eta = 2. * toFeet / (speed + math.sqrt(endSpeed2))
        else:
            rollout = .5 * speed * speed / decay
            if not (math.hypot(rx - rollout * ux, ry - rollout * uy) <= .80
                    and reachable and reachable.valid and reachable.seconds > 0.):
                self.first = -1.
                return False
            eta = reachable.seconds
        if eta > 1.75 or abs(rx * uy - ry * ux) > .22 + min(.46, .65 * eta):
            self.first = -1.
            return False
        dt = stamp - self.first
        if self.first < 0. or dt > .25:
            self.first, self.previous = stamp, copy_value(ball)
            return False
        if dt < .045:
            return False
        dx, dy = ball.x - self.previous.x, ball.y - self.previous.y
        moved, forward = math.hypot(dx, dy), dx * ux + dy * uy
        if forward >= .045 and forward > .80 * moved and forward >= .30 * speed * dt and moved <= .09 + 1.7 * speed * dt:
            return True
        if forward < 0. or moved >= .045 or dt >= .20:
            self.first, self.previous = stamp, copy_value(ball)
        return False


def inOpeningLane(origin, target, robot, ball, velocity):
    if _utils_team_play.distance(robot, target) > 1.15:
        return False
    if _utils_team_play.distance(origin, ball) <= .90 and math.hypot(velocity.x, velocity.y) < .55:
        return True
    return (rollingOnRoute(origin, target, ball, velocity)
            and velocity.x * (robot.x - ball.x) + velocity.y * (robot.y - ball.y) > 0.)
