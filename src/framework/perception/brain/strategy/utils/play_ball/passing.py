"""Python implementation of utils/play_ball/passing. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from ..._runtime import (
    Record,
    any_of,
    clamp,
    copy_value,
    dataclass,
    deref,
    divide,
    field,
    identity,
    iter_begin,
    iter_end,
    math,
    set_attr,
)
from ...robocup_common import ball_speed as _robocup_common_ball_speed
from .. import pass_plan as _utils_pass_plan
from . import geometry as _utils_play_ball_geometry
from . import shot as _utils_play_ball_shot
from . import types as _utils_play_ball_types
from .. import team_play as _utils_team_play


@dataclass
class Pass(Record):
    target: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    rating: float = 0.0
    free: bool = False
    retained: bool = False


def passRating(ball, target, f, opponents):
    if not _utils_play_ball_geometry.inside(target, f):
        return 0.0
    u = _utils_play_ball_geometry.scale(
        ball.x, -f.x + f.goalAreaLength, -f.x + f.goalAreaLength + 3.0
    )
    targetFree = 1.0
    lineFree = 1.0
    for p in opponents:
        d = _utils_team_play.distance(ball, p)
        factor = _utils_play_ball_geometry.scale(d, 0.75, 3.0)
        shifted = _utils_play_ball_geometry.polar(
            ball, d + min(0.2, d), _utils_play_ball_geometry.bearing(ball, p)
        )
        targetFree = min(
            targetFree,
            _utils_play_ball_geometry.scale(
                _utils_team_play.distance(shifted, target), 0.0, 0.05 + 0.95 * factor
            ),
        )
        lineFree = min(
            lineFree,
            _utils_play_ball_geometry.scale(
                _utils_play_ball_geometry.edgeDistance(ball, target, shifted),
                0.1,
                1.0 - 0.5 * u + 0.5 * factor,
            ),
        )
    edge = min(f.x - abs(target.x), f.y - abs(target.y))
    far = max(0.0, _utils_team_play.distance(ball, target) - 20.0)
    x = _utils_play_ball_geometry.scale(
        max(ball.x, target.x), -f.x + f.penaltyLength, -f.circleRadius
    )
    y = 1.0 - _utils_play_ball_geometry.scale(abs(ball.y), 0.5, 1.0)
    cross = 1.0
    if x < 1.0 and y < 1.0:
        a = _utils_play_ball_geometry.bearing(
            ball, _utils_team_play.Point(-f.circleRadius, 0.0)
        )
        off = math.sin(a) * (target.x - ball.x) - math.cos(a) * (target.y - ball.y)
        if ball.y * off >= 0.0:
            cross = 1.0 - _utils_play_ball_geometry.scale(abs(off), 0.0, 0.5) * (
                1.0 - max(x, y)
            )
    return max(
        0.01,
        targetFree
        * lineFree
        * _utils_play_ball_geometry.scale(edge, 0.0, 0.8)
        * math.exp(-0.5 * far * far)
        * cross,
    )


PassReject_none = 0
PassReject_receiver = 1
PassReject_range_ = 2
PassReject_field = 3
PassReject_receiverLate = 4
PassReject_ownGoal = 5
PassReject_departureBlocked = 6
PassReject_departureRace = 7
PassReject_laneBlocked = 8
PassReject_intercepted = 9
PassReject_targetLost = 10


def passRejectName(why):
    _switch = why
    while True:
        if _switch == PassReject_none:
            return "ok"
        elif _switch == PassReject_receiver:
            return "receiver_unavailable"
        elif _switch == PassReject_range_:
            return "range"
        elif _switch == PassReject_field:
            return "field"
        elif _switch == PassReject_receiverLate:
            return "receiver_late"
        elif _switch == PassReject_ownGoal:
            return "own_goal_route"
        elif _switch == PassReject_departureBlocked:
            return "departure_blocked"
        elif _switch == PassReject_departureRace:
            return "departure_race"
        elif _switch == PassReject_laneBlocked:
            return "lane_blocked"
        elif _switch == PassReject_intercepted:
            return "intercept_race"
        elif _switch == PassReject_targetLost:
            return "target_race"
        break
    return "unknown"


@dataclass
class PassDelivery(Record):
    target: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    length: float = 0.0
    speed: float = 0.0
    race: float = 0.0
    reject: object = field(default_factory=lambda: PassReject_range_)
    range_: float = 0.0
    mateTime: float = 0.0
    ballTime: float = 0.0
    exitMargin: float = 9.0

    def valid(self):
        return bool(self.reject == PassReject_none)


PassDelivery_valid = PassDelivery.valid


def passDeliveryMaxTravel(deceleration, quick=False, goalKick=False):
    transfer = .88 if quick else .94
    arrival = 0.85 if goalKick else 1.0
    return divide(
        pow(transfer * _robocup_common_ball_speed.maxSpeed, 2) - arrival * arrival,
        2.0 * max(0.05, deceleration),
    )


def rival_arrival(rival, target, reaction):
    # A defender running toward this point is already moving during the
    # reaction interval. Only shorten their ETA; turning back remains possible.
    dx, dy = target.x - rival.x, target.y - rival.y
    distance = math.hypot(dx, dy)
    if hasattr(rival, "vx"):
        moving = math.hypot(dx - rival.vx * reaction, dy - rival.vy * reaction)
        distance = min(distance, moving)
    return reaction + max(0., distance - .26) / 1.1


def passDelivery(
    ball,
    requested,
    receiver,
    f,
    opponents,
    friction,
    quick=False,
    goalKick=False,
    fixed=False,
    obstacles=(),
    receiverId=0,
    fixedSpeed=0.0,
    *,
    restart=False,
    attackingRestartTransfer=None,
    cushion=False,
    studioScale=None,
    opening=False,
):
    d = PassDelivery()

    def fail(reason):
        d.reject = reason
        return d

    decay = max(0.05, friction)
    # Opening rollLength already accounts for the short contact profile.
    transfer = 1. if opening else .88 if quick else .94
    arrival = 0.85 if goalKick else 1.0
    maxTravel = passDeliveryMaxTravel(decay, quick, goalKick)
    heading = _utils_play_ball_geometry.bearing(ball, requested)
    wanted = _utils_team_play.distance(ball, requested)
    range_ = set_attr(d, "range_", wanted if fixed else min(wanted, maxTravel))
    d.target = copy_value(requested) if fixed else _utils_play_ball_geometry.polar(ball, range_, heading)
    if range_ < (.48 if opening else 1.15 if goalKick else .85) or (fixed and range_ > maxTravel + 0.18):
        return fail(PassReject_range_)
    if not _utils_play_ball_geometry.inside(d.target, f):
        return fail(PassReject_field)
    danger = bool(goalKick or ball.x < -f.x + f.penaltyLength + 0.7)
    if danger and (
        d.target.x < ball.x - 0.2
        or (
            goalKick
            and d.target.x < ball.x + 0.45
            and (abs(d.target.y) < abs(ball.y) + 0.55)
        )
    ):
        return fail(PassReject_ownGoal)
    if goalKick:
        # A lost first touch here leaves a shot from the middle of our box.
        # Wide relief is still possible when no long pass is available.
        boxFront = -f.x + f.penaltyLength
        # Shrinking a blocked pass can summon an advancing outlet back
        # into our box, then hold it there while the keeper waits. Keep
        # wide relief, and don't move a previously agreed endpoint.
        if (not fixed and d.target.x < min(boxFront - .1, receiver.x - .20)
                and abs(d.target.y) < f.penaltyHalfWidth - .1):
            return fail(PassReject_ownGoal)
        if d.target.x < boxFront and abs(d.target.y) < .5 * f.goalWidth + .35:
            return fail(PassReject_ownGoal)
        if ball.y * d.target.y < 0.:
            crossing = ball.x + (d.target.x - ball.x) * ball.y / (ball.y - d.target.y)
            if crossing < -f.x + f.goalAreaLength + .65:
                return fail(PassReject_ownGoal)

    ray_x, ray_y = math.cos(heading), math.sin(heading)

    def considerSpace(p, width):
        along = (p.x - ball.x) * ray_x + (p.y - ball.y) * ray_y
        across = _utils_play_ball_geometry.edgeDistance(ball, d.target, p)
        exit = bool(along <= 1.05)
        margin = 0.5 * width + (0.11 + 0.12 * max(0.0, along) if exit else 0.1)
        if along > 0.035 and along < range_ + 0.07 and (across < margin):
            return PassReject_departureBlocked if exit else PassReject_laneBlocked
        return PassReject_none

    for o in obstacles:
        if receiverId > 0 and o.teammate == receiverId:
            continue
        hit = considerSpace(o.position, o.width)
        if hit != PassReject_none:
            return fail(hit)
    for o in opponents:
        hit = considerSpace(o, 0.36)
        if hit != PassReject_none:
            return fail(hit)
    if fixedSpeed > 0.0:
        d.speed = fixedSpeed
        # Only at commitment: keep the already agreed endpoint and rollout
        # time, and recheck the first metre below using the reduced request.
        # Don't extend passing range or soften a kick against a nearby wall.
        if (attackingRestartTransfer and restart and fixed and not quick and not goalKick
                and ball.x > 0. and fixedSpeed >= 2.8
                and all(_utils_team_play.distance(o, ball) > 1.35 for o in opponents)):
            d.speed *= transfer / attackingRestartTransfer
            transfer = attackingRestartTransfer
    else:
        # On the K1 grass model, a 1.65 m/s floor rolls well past a short
        # outlet. Plan a catchable arrival before checking ETA and the race.
        # Keep the existing range, contested, clearance and committed speeds.
        soft = (cushion and not quick and not danger
                and all(_utils_play_ball_geometry.edgeDistance(ball, d.target, p) > 1.35
                        for p in opponents)
                and all((o.teammate == receiverId and receiverId > 0) or
                        _utils_play_ball_geometry.edgeDistance(ball, d.target, o.position) > 1.35
                        for o in obstacles))
        if soft:
            # A short throw-in is already close to the receiver's reaction
            # distance. Preserve the quick/contested and own-box profiles.
            arrival = .55 if restart and range_ <= 2. else .70
            if studioScale is not None:
                arrival = min(1., arrival * studioScale)
        launch = math.sqrt(2.0 * decay * range_ + arrival * arrival)
        floor = (1.20 if restart else 1.35) if soft else 1.8 if goalKick else 1.65
        d.speed = clamp(launch / transfer, floor, _robocup_common_ball_speed.maxSpeed)
    d.length = d.speed ** 2 / (2.0 * _robocup_common_ball_speed.nativeBallDeceleration)
    launch = d.speed * transfer
    flight = set_attr(d, "ballTime", _utils_pass_plan.flightTime(range_, launch, decay))
    if not math.isfinite(flight):
        return fail(PassReject_range_)
    mateDistance = _utils_team_play.distance(receiver, d.target)
    mateArrival = set_attr(
        d, "mateTime", 0.15 + divide(max(0.0, mateDistance - 0.2), 0.9)
    )
    if mateDistance > min(1.35 if goalKick else 1.65, 0.42 + 0.88 * flight):
        return fail(PassReject_receiverLate)
    exitSpeed = (0.6 if quick else 0.73) * d.speed
    race = 1.0
    for o in opponents:
        along = (o.x - ball.x) * ray_x + (o.y - ball.y) * ray_y
        near = _utils_team_play.distance(ball, o)
        if along <= -0.12 or (along < 0.04 and near > 0.5):
            continue

        def rivalArrival(p, exit):
            return rival_arrival(o, p, .07 if exit and near < 1.35 else .18)

        for x in [0.14, 0.28, 0.44, 0.63, 0.83, 1.02]:
            if x > range_:
                break
            p = _utils_team_play.Point(ball.x + x * ray_x, ball.y + x * ray_y)
            t = _utils_pass_plan.flightTime(x, exitSpeed, decay)
            if not math.isfinite(t):
                break
            # short/soft pass; later samples use the nominal rollout
            rival = rivalArrival(p, True)
            d.exitMargin = min(d.exitMargin, rival - t)
            if rival + 0.03 < t and rival + 0.08 < 0.15 + divide(
                max(0.0, _utils_team_play.distance(receiver, p) - 0.2), 0.9
            ):
                return fail(PassReject_departureRace)
            if rival < t + 0.12:
                race = min(race, 0.74)
        atTarget = rivalArrival(d.target, False)
        if atTarget + 0.14 < mateArrival:
            return fail(PassReject_targetLost)
        # A defender arriving before the ball has not necessarily beaten
        # the receiver. Keep a discounted outlet if the receiver is close,
        # can arrive first and has space to control. Still test the lane below.
        if (restart and atTarget + .20 < flight and
                (mateDistance > .70 or atTarget < mateArrival + .25
                 or _utils_team_play.distance(o, d.target) < .85)):
            return fail(PassReject_targetLost)
        # At a goal kick the receiver also needs time to stop the rebound.
        if goalKick and atTarget < flight + 0.45:
            return fail(PassReject_targetLost)
        if atTarget < flight + 0.14:
            race = min(race, 0.62 if danger else 0.76)
        x = 1.1
        while x < range_ - 0.22:
            p = _utils_team_play.Point(ball.x + x * ray_x, ball.y + x * ray_y)
            t = _utils_pass_plan.flightTime(x, launch, decay)
            rival = rivalArrival(p, False)
            if rival + 0.12 < t and rival + 0.15 < 0.15 + divide(
                max(0.0, _utils_team_play.distance(receiver, p) - 0.2), 0.9
            ):
                if danger or quick or restart:
                    return fail(PassReject_intercepted)
                race = min(race, 0.55)
            x += 0.42
    d.race = race
    d.reject = PassReject_none
    return d


def passSectors(ball, base, receiver, f, mates, opponents, restart):
    blocked = []
    ballWidth = 0.19 if restart else 0.38
    for p in opponents:
        if p.x <= f.x + 0.5 * f.goalDepth:
            _utils_play_ball_geometry.addSector(
                blocked, ball, p, 0.25 + ballWidth + 0.25, base
            )
    for m in mates:
        if m.id_ != receiver and m.position.x <= f.x + 0.5 * f.goalDepth:
            _utils_play_ball_geometry.addSector(
                blocked, ball, m.position, 0.2 + ballWidth + 0.25, base
            )
    return _utils_play_ball_geometry.freeSectors(
        identity(blocked),
        -180.0 * _utils_play_ball_types.degree,
        180.0 * _utils_play_ball_types.degree,
    )


def evaluate(
    ball, target, receiver, f, mates, opponents, restart=False, announced=None
):
    length = _utils_team_play.distance(ball, target)
    if length < 0.1:
        return Pass()
    base = _utils_play_ball_geometry.bearing(ball, target)
    free = passSectors(ball, base, receiver, f, mates, opponents, restart)
    goalSide = (
        -1.0
        if _utils_team_play.angle(
            base
            - _utils_play_ball_geometry.bearing(ball, _utils_team_play.Point(f.x, 0.0))
        )
        > 0.0
        else 1.0
    )
    next_ = Pass(copy_value(target))
    margin = 5
    while margin >= 0:
        found = False
        combined = -1.0
        angle = base
        for sign in [goalSide, -goalSide]:
            ideal = bool(sign == goalSide)
            maxOffset = (25.0 if ideal else 10.0) * _utils_play_ball_types.degree
            nearest = float("inf")
            for lo, hi in free:
                if hi - lo < 10.0 * _utils_play_ball_types.degree:
                    continue
                limit = min(margin * _utils_play_ball_types.degree, (hi - lo) * 0.5)
                # findNextFreeAngle corrects only the edge in the direction
                # of the search. The opposite edge stays a valid candidate.
                if sign > 0.0 and hi >= 0.0:
                    nearest = min(nearest, max(0.0, lo + limit))
                if sign < 0.0 and lo <= 0.0:
                    nearest = min(nearest, max(0.0, -hi + limit))
            if nearest > maxOffset:
                continue
            p = _utils_play_ball_geometry.polar(ball, length, base + sign * nearest)
            rating = passRating(ball, p, f, opponents)
            merit = (
                rating
                * _utils_play_ball_shot.goalRating(p, f, opponents, True)
                * (1.0 if ideal else 0.6)
                * (1.0 - divide(nearest, maxOffset))
            )
            if merit > combined or (not ideal and merit == 0.0 and (combined == 0.0)):
                angle = base + sign * nearest
                combined = merit
                found = True
        if found:
            shifted = _utils_play_ball_geometry.polar(ball, length, angle)
            # PlayBall rates the raw PassTargetEvaluator landing point.
            # PassToTeammate later clips the executed endpoint to the field.
            next_ = Pass(
                _utils_play_ball_geometry.clip(shifted, f, 0.8),
                passRating(ball, shifted, f, opponents),
                True,
            )
            break
        margin -= 1
    # Like PassTargetEvaluator, keep an announced point while its angle
    # and rating still agree with the current free sector.
    if (
        announced
        and _utils_play_ball_geometry.inside(deref(announced), f)
        and (_utils_team_play.distance(deref(announced), next_.target) < 1.0)
    ):
        previousHeading = _utils_play_ball_geometry.bearing(ball, deref(announced))
        offset = _utils_team_play.angle(previousHeading - base)

        def _lambda_1(interval):
            return (
                interval.second - interval.first >= 10.0 * _utils_play_ball_types.degree
                and offset > interval.first
                and (offset < interval.second)
            )

        angleFree = bool(any_of(iter_begin(free), iter_end(free), _lambda_1))
        if (
            abs(
                _utils_team_play.angle(
                    previousHeading
                    - _utils_play_ball_geometry.bearing(ball, next_.target)
                )
            )
            < 6.0 * _utils_play_ball_types.degree
            and angleFree
        ):
            value = passRating(ball, deref(announced), f, opponents)
            if value > 0.01 and value >= 0.85 * next_.rating:
                return Pass(copy_value(deref(announced)), value, True, True)
    return copy_value(next_)


def goalKickValue(ball, delivery, field):
    """Prefer a longer outlet beyond the box, only on an already safe lane."""
    target = delivery.target
    progress = _utils_play_ball_geometry.scale(target.x - ball.x, .45, 4.)
    length = _utils_play_ball_geometry.scale(delivery.range_, 1.5, 4.5)
    outside = _utils_play_ball_geometry.scale(target.x + field.x - field.penaltyLength, -.4, .25)
    return .45 * progress + .30 * length + .25 * outside


def searchDelivery(
    ball,
    mate,
    field,
    mates,
    rivals,
    obstacles,
    decay,
    quick,
    goalKick=False,
    old=None,
    oldSpeed=0.0,
    restart=False,
    *,
    cushion=False,
    studioScale=None,
):
    nominal = evaluate(
        ball, mate.position, mate.id_, field, mates, rivals, goalKick or restart, old
    )
    best = PassDelivery()
    score = -1.0

    aim = mate.lead if mate.lead is not None and not old else mate.position

    def merit(p):
        if goalKick:
            return (p.race * (.60 * goalKickValue(ball, p, field)
                              + .40 * passRating(ball, p.target, field, rivals))
                    - .08 * _utils_team_play.distance(aim, p.target))
        return p.race * (
            0.58 + 0.42 * passRating(ball, p.target, field, rivals)
        ) - 0.13 * _utils_team_play.distance(aim, p.target)

    if old:
        best = passDelivery(
            ball,
            deref(old),
            mate.position,
            field,
            rivals,
            decay,
            quick,
            goalKick,
            True,
            obstacles,
            mate.id_,
            oldSpeed,
            restart=restart,
            cushion=cushion,
            studioScale=studioScale,
        )
        # A small rating gain is not worth moving a teammate who already
        # saw this point. The old ray still has to pass the same safety checks.
        if best.valid():
            score = merit(best) + 0.15

    def test(target, speed=0.):
        nonlocal best, score
        if restart:
            target = _utils_play_ball_geometry.clip(target, field, 0.8)
        p = passDelivery(
            ball,
            target,
            mate.position,
            field,
            rivals,
            decay,
            quick,
            goalKick,
            False,
            obstacles,
            mate.id_,
            fixedSpeed=speed,
            restart=restart,
            cushion=cushion,
            studioScale=studioScale,
        )
        if p.valid():
            canonical = _utils_team_play.Point(
                divide(_utils_team_play.coordinate(p.target.x), 8.0),
                divide(_utils_team_play.coordinate(p.target.y), 8.0),
            )
            p = passDelivery(
                ball,
                canonical,
                mate.position,
                field,
                rivals,
                decay,
                quick,
                goalKick,
                True,
                obstacles,
                mate.id_,
                fixedSpeed=speed,
                restart=restart,
                cushion=cushion,
                studioScale=studioScale,
            )
        if not p.valid():
            if not best.valid() and best.range_ == 0.0:
                best = copy_value(p)
            return
        value = merit(p)
        if value > score:
            score = value
            best = copy_value(p)

    range_ = _utils_team_play.distance(ball, mate.position)
    test(mate.position)
    if aim is not mate.position:
        test(aim)
    if goalKick:
        # Search beyond the current pose too. Every lead point is checked
        # against the receiver's reach, wire quantization and opposing races.
        for lead in (.60, 1.15):
            test(_utils_team_play.Point(mate.position.x + lead, mate.position.y))
        for lead in (.25, .75):
            for side in (-1., 1.):
                test(_utils_team_play.Point(mate.position.x + lead, mate.position.y + side * .85))
        for offset in (.0, .50):
            test(_utils_team_play.Point(-field.x + field.penaltyLength + offset,
                                        -math.copysign(.65 * field.penaltyHalfWidth, ball.y)))
        # One radio grid step beyond the box and inside the 0.8 m
        # sideline margin, on the near side of the pressing player.
        test(_utils_team_play.Point(-field.x + field.penaltyLength + .125,
                                    math.copysign(field.y - .875, ball.y)))
    # first concrete rejection is useful when no option survives
    if nominal.free and _utils_team_play.distance(mate.position, nominal.target) > 0.08:
        test(nominal.target)
    forward = _utils_play_ball_geometry.bearing(ball, mate.position)
    for shortBy in [0.0, 0.45, 0.9]:
        if range_ - shortBy < (1.15 if goalKick else 0.85):
            continue
        for a in [0.0, 7.0, -7.0, 14.0, -14.0, 21.0, -21.0]:
            if a == 0.0 and shortBy == 0.0:
                continue
            test(
                _utils_play_ball_geometry.polar(
                    ball, range_ - shortBy, forward + a * _utils_play_ball_types.degree
                )
            )
    # This emergency goal-kick profile is calibrated only for physical K1.
    if goalKick and restart and cushion and studioScale is None and not quick and rivals and not best.valid():
        # A slow trap can lose the race even on a clear diagonal. Try a
        # firmer delivery just to either side of the *current* receiver
        # before abandoning the outlet. Check the actual quantized target
        # and retain the same lane, arrival-time and goal-mouth constraints.
        for shift in (0., .50, -.50):
            point = _utils_team_play.Point(mate.position.x - shift * math.sin(forward),
                                           mate.position.y + shift * math.cos(forward))
            point = _utils_play_ball_geometry.clip(point, field, .8)
            distance = _utils_team_play.distance(ball, point)
            if distance < 3. or _utils_team_play.distance(point, mate.position) > .55:
                continue
            # Limit expected arrival speed, not just the kick request.
            speed = min(2.75, math.sqrt(2 * decay * distance + 1.85**2) / .94)
            test(point, speed)
    return copy_value(best)
