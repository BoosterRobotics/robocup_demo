"""Python implementation of utils/team_play. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from .._runtime import (
    Record,
    clamp,
    copy_value,
    dataclass,
    divide,
    field,
    iter_begin,
    iter_end,
    lround,
    math,
    next_permutation,
    signed,
    sort_range,
)


@dataclass
class Point(Record):
    x: float = 0.0
    y: float = 0.0

    def __deepcopy__(self, memo):
        if type(self) is not Point or len(self.__dict__) != 2:
            return super().__deepcopy__(memo)
        clone = Point(self.x, self.y)
        memo[id(self)] = clone
        return clone


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def dot(a, b):
    return a.x * b.x + a.y * b.y


def angle(a):
    return math.remainder(a, 6.283185307179586)


def advanceBall(ball, velocity, seconds, deceleration):
    speed = math.hypot(velocity.x, velocity.y)
    if speed < 0.05 or seconds <= 0.0:
        return copy_value(ball)
    a = max(0.05, deceleration)
    t = min(seconds, divide(speed, a))
    k = t - divide(0.5 * a * t * t, speed)
    return Point(ball.x + k * velocity.x, ball.y + k * velocity.y)


def reachTime(from_, yaw, target, heading):
    dx = target.x - from_.x
    dy = target.y - from_.y
    d = math.hypot(dx, dy)
    travel = angle(math.atan2(dy, dx) - yaw)
    turn = angle(heading - yaw)
    blend = clamp(divide(d - 0.1, 0.9), 0.0, 1.0)
    translation = (
        divide(d, 0.85)
        if d > 0.4
        else d
        * (divide(abs(math.cos(travel)), 0.85) + divide(abs(math.sin(travel)), 0.55))
    )
    return translation + divide(
        (1.0 - blend) * abs(turn) + blend * (abs(travel) + abs(angle(turn - travel))),
        1.5,
    )


def timeToBall(robot, yaw, ball, goal, opponentRestart=False):
    heading = math.atan2(goal.y - ball.y, goal.x - ball.x)
    back = 1.1 if opponentRestart else 0.17
    return reachTime(
        robot,
        yaw,
        Point(ball.x - back * math.cos(heading), ball.y - back * math.sin(heading)),
        heading,
    )


def intercept(receiver, yaw, target, ball, velocity, deceleration, halfField):
    receiver = copy_value(receiver)
    target = copy_value(target)
    ball = copy_value(ball)
    velocity = copy_value(velocity)
    halfField = copy_value(halfField)
    speed = math.hypot(velocity.x, velocity.y)
    if speed < 0.25 or not math.isfinite(speed) or (not math.isfinite(deceleration)):
        return copy_value(target)
    dir_ = Point(divide(velocity.x, speed), divide(velocity.y, speed))
    if dot(dir_, Point(receiver.x - ball.x, receiver.y - ball.y)) < -0.55:
        return copy_value(target)
    best = copy_value(target)
    bestCost = 1000000000.0
    i = 1
    while i <= 30:
        t = 0.1 * i
        hit = advanceBall(ball, velocity, t, deceleration)
        if abs(hit.x) > halfField.x or abs(hit.y) > halfField.y:
            break
        # Stand behind the predicted impact point and face the incoming
        # ball. Translation is in walking axes, with the sideways limit.
        feet = Point(hit.x + 0.22 * dir_.x, hit.y + 0.22 * dir_.y)
        delta = Point(feet.x - receiver.x, feet.y - receiver.y)
        face = math.atan2(-dir_.y, -dir_.x)
        walk = math.hypot(
            divide(dot(delta, Point(math.cos(yaw), math.sin(yaw))), 0.6),
            divide(dot(delta, Point(-math.sin(yaw), math.cos(yaw))), 0.56),
        )
        arrival = max(walk, divide(abs(angle(face - yaw)), 1.15)) + 0.16
        depth = abs(dot(delta, dir_))
        cost = (
            4.0 * max(0.0, arrival - t)
            + 0.13 * t
            + 1.05 * depth
            + 0.12 * distance(feet, target)
        )
        if cost < bestCost:
            bestCost = cost
            best = copy_value(feet)
        i += 1
    return copy_value(best)


def controlledPass(range_, speed, towards):
    return bool(
        range_ < 0.65
        and (speed < 0.48 or (range_ < 0.39 and speed < 1.1 and (towards <= 0.0)))
    )


@dataclass
class PassControl(Record):
    start: Point = field(default_factory=lambda: Point())
    since: float = 0.0
    last: float = 0.0

    def observe(self, ball, time, controllable):
        ball = copy_value(ball)
        if not controllable:
            self.last = 0.0
            self.since = self.last
            return False
        # After a deflection the velocity filter can report zero briefly.
        # Require the ball to remain close over multiple camera frames.
        if (
            self.since == 0.0
            or time - self.last > 0.2
            or distance(ball, self.start) > 0.035 + 0.42 * (time - self.since)
        ):
            self.start = copy_value(ball)
            self.since = time
        self.last = time
        return bool(time - self.since >= 0.14)


PassControl_observe = PassControl.observe


@dataclass
class Player(Record):
    id_: int = 0
    pose: Point = field(default_factory=lambda: Point())
    previous: int = -1
    yaw: float = 0.0


@dataclass
class Intent(Record):
    capability: int = 0
    tactic: int = 0
    offerTo: int = 0
    token: int = 0
    targetX: int = 0
    targetY: int = 0
    readyToken: int = 0


protocol = 168
legacyProtocol = 167


def supported(intent):
    return bool(intent.capability == protocol)


tacticMask = 7
slotMask = 7
uprightBit = 64
flightBit = 128


def tactic(i):
    return i.tactic & tacticMask if supported(i) else i.tactic


def slot(i):
    return (i.tactic >> 3 & slotMask) - 1 if supported(i) else -1


def upright(i):
    return bool(not supported(i) or i.tactic & uprightBit)


def inFlight(i):
    return bool(supported(i) and i.tactic & flightBit)


observingBallToken = 127
studioRunMarker = -128  # Outside coordinate()'s range, only when offerTo and token are zero.


def acknowledged(i):
    return 0 if i.readyToken == observingBallToken else i.readyToken & 127


def possession(i):
    return bool(supported(i) and i.readyToken & 128 and acknowledged(i))


def observingBall(i):
    return bool(supported(i) and i.readyToken == observingBallToken)


def restartYield(i):
    return bool(supported(i) and i.readyToken == 128)


def status(tactic, slot, upright):
    return (
        tactic & tacticMask
        | (slot + 1 & slotMask) << 3
        | (uprightBit if upright else 0)
    ) & 255


def target(i):
    return Point(divide(i.targetX, 8.0), divide(i.targetY, 8.0))


def coordinate(value):
    return signed(lround(clamp(value, -15.875, 15.875) * 8.0), 8)


def assign(players, slots, face=Point()):
    face = copy_value(face)
    if not players or len(players) != len(slots) or len(players) > 4:
        return []
    order = []
    best = []
    i = 0
    while i < len(players):
        order.append(int(i))
        i += 1
    bestCost = []
    while True:
        cost = []
        i = 0
        while i < len(players):
            target = copy_value(slots[order[i]])
            cost.append(
                reachTime(
                    players[i].pose,
                    players[i].yaw,
                    target,
                    math.atan2(face.y - target.y, face.x - target.x),
                )
                + (
                    0.9
                    if players[i].previous >= 0 and players[i].previous != order[i]
                    else 0.0
                )
            )
            i += 1
        sort_range(iter_begin(cost), iter_end(cost), True)
        if not best or cost < bestCost:
            best = copy_value(order)
            bestCost = copy_value(cost)
        if not next_permutation(iter_begin(order), iter_end(order)):
            break
    return copy_value(best)


def constrainToSlot(point, own, slots):
    point = copy_value(point)
    home = copy_value(slots[own])
    fraction = 1.0
    delta = Point(point.x - home.x, point.y - home.y)
    i = 0
    while i < len(slots):
        if int(i) == own:
            i += 1
            continue
        other = Point(slots[i].x - home.x, slots[i].y - home.y)
        along = dot(delta, other)
        if along > 0.0:
            fraction = min(fraction, divide(0.43 * dot(other, other), along))
        i += 1
    return Point(home.x + fraction * delta.x, home.y + fraction * delta.y)


def laneClearance(a, b, obstacles):
    a = copy_value(a)
    b = copy_value(b)
    clearance = 10.0
    dx = b.x - a.x
    dy = b.y - a.y
    distance2 = dx * dx + dy * dy
    if distance2 < 0.01:
        return 0.0
    for obs in obstacles:
        t = clamp(divide((obs.x - a.x) * dx + (obs.y - a.y) * dy, distance2), 0.0, 1.0)
        clearance = min(clearance, distance(Point(a.x + t * dx, a.y + t * dy), obs))
    return clearance


@dataclass
class Chance(Record):
    target: Point = field(default_factory=lambda: Point())
    rating: float = 0.0


def goalChance(from_, goalX, goalWidth, obstacles):
    from_ = copy_value(from_)
    best = Chance(Point(goalX, 0.0), 0.0)
    if from_.x >= goalX - 0.08:
        return copy_value(best)
    for fraction in [0.0, -0.18, 0.18, -0.32, 0.32, -0.4, 0.4]:
        target = Point(goalX, goalWidth * fraction)
        dist = distance(from_, target)
        width = clamp(divide(goalX - from_.x, dist), 0.05, 1.0)
        clear = laneClearance(from_, target, obstacles)
        opening = 0.09 + 0.91 * clamp(divide(clear - 0.14, 0.54), 0.0, 1.0)
        rating = divide(opening * width, 1.0 + 0.09 * dist * dist) * (
            1.0 - 0.35 * abs(fraction)
        )
        if rating > best.rating:
            best = Chance(copy_value(target), rating)
    return copy_value(best)
