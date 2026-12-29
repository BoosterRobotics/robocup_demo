"""Python implementation of utils/play_ball/shot. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from ....reference_perception.physics import BALL_RADIUS
from ..._runtime import (
    Pair,
    Record,
    clamp,
    dataclass,
    deref,
    divide,
    field,
    identity,
    math,
)
from ...robocup_common import ball_speed as _robocup_common_ball_speed
from . import geometry as _utils_play_ball_geometry
from . import types as _utils_play_ball_types
from .. import team_play as _utils_team_play


def goalAngles(ball, f):
    dx = f.x - ball.x
    right, left = -f.goalWidth * .5 - ball.y, f.goalWidth * .5 - ball.y
    margin = BALL_RADIUS + f.postRadius
    return Pair(
        math.atan2(right, dx) + math.asin(min(1., margin / max(.001, math.hypot(dx, right)))),
        math.atan2(left, dx) - math.asin(min(1., margin / max(.001, math.hypot(dx, left)))),
    )


def opening(ball, f, opponents):
    low, high = goalAngles(ball, f)
    if high < low:
        return 0.0
    if ball.x >= f.x - BALL_RADIUS - f.postRadius:
        return (
            180.0 * _utils_play_ball_types.degree
            if abs(ball.y) < f.goalWidth * 0.5 + BALL_RADIUS + f.postRadius
            else 0.0
        )
    # Both posts are ahead of the ball here. With a half-angle below
    # pi/2, a sector shifted by +/- 2*pi cannot intersect this aperture.
    blocked = []
    limit = f.x + .5 * f.goalDepth
    for p in opponents:
        if p.x > limit:
            continue
        dx, dy = p.x - ball.x, p.y - ball.y
        # A disk completely behind this forward goal aperture cannot cast a shadow.
        if dx <= -.22:
            continue
        distance = math.hypot(dx, dy)
        offset = math.sqrt(max(1e-6, distance * distance - .22 * .22))
        if offset < BALL_RADIUS:
            continue
        center = math.atan2(dy, dx)
        radius = math.atan(.22 / offset)
        if center + radius > low and center - radius < high:
            blocked.append((center - radius, center + radius))
    widest = 0.
    blocked.sort()
    for start, end in blocked:
        widest = max(widest, start - low)
        low = max(low, end)
    return max(widest, high - low)


def xg(metres, f):
    if metres < f.goalWidth * 0.5 - f.postRadius:
        return 1.0
    # Both posts are symmetric on the central xG reference ray.
    dx, dy = f.x - (f.x - metres), f.goalWidth*.5
    margin = BALL_RADIUS + f.postRadius
    high = math.atan2(dy, dx) - math.asin(min(1., margin / max(.001, math.hypot(dx,dy))))
    angle = max(0.0, high + high)
    a = math.tanh(-0.0182828 + 0.0995936 * metres - 2.10128 * angle)
    b = math.tanh(-0.137664 + 0.903687 * metres - 2.10898 * angle)
    return divide(1.0, 1.0 + math.exp(-(0.153333 - 2.7232 * a - 1.07426 * b)))


def goalRating(ball, f, opponents, useDistance, small=False):
    return max(
        0.01,
        _utils_play_ball_geometry.scale(
            opening(ball, f, opponents),
            0.0,
            (5.0 if small else 20.0) * _utils_play_ball_types.degree,
        )
        * (
            xg(
                0.5 * _utils_team_play.distance(ball, _utils_team_play.Point(f.x, 0.0)),
                f,
            )
            if useDistance
            else 1.0
        ),
    )


def opponentRating(ball, f):
    return 1.0 - _utils_play_ball_geometry.scale(
        opening(_utils_team_play.Point(-ball.x, -ball.y), f, []),
        10.0 * _utils_play_ball_types.degree,
        40.0 * _utils_play_ball_types.degree,
    )


def shot(ball, f, obstacles, wasStrong, oldTarget=None, restart=False, duel=False, *, physical=False,
         duel_range=None, studio=False, max_range=math.inf, issued_heading=None):
    center = _utils_play_ball_geometry.bearing(ball, _utils_team_play.Point(f.x, 0.0))
    old = (
        _utils_team_play.angle(
            _utils_play_ball_geometry.bearing(ball, deref(oldTarget)) - center
        )
        if oldTarget
        else 0.0
    )
    ballRadius = BALL_RADIUS
    if issued_heading is not None:
        old = _utils_team_play.angle(issued_heading - center)
    postClearance = f.postRadius + ballRadius
    goalLine = f.x + f.lineWidth * 0.5 + ballRadius
    if ball.x >= goalLine or goalLine - ball.x > max_range:
        return _utils_play_ball_types.Kick()
    inMouth = bool(
        ball.x > f.x - postClearance - (0.3 if oldTarget else 0.0)
        and abs(ball.y)
        < f.goalWidth * 0.5 - postClearance - (0.0 if oldTarget else 0.3)
    )
    if inMouth and not duel and (not physical or restart):
        return _utils_play_ball_types.Kick(
            _utils_team_play.Point(
                goalLine,
                clamp(
                    ball.y,
                    -f.goalWidth * 0.5 + postClearance,
                    f.goalWidth * 0.5 - postClearance,
                ),
            ),
            _robocup_common_ball_speed.maximum,
            90.0 * _utils_play_ball_types.degree,
            True,
            "shoot",
        )
    rightAngle, leftAngle = goalAngles(ball, f)
    buffer = math.radians(2.) if duel else 0.
    nearGoal = 0.
    if physical and not restart and ball.x > f.x - f.goalAreaLength:
        # Close to a post the centre of the visible mouth is very different
        # from the bearing to (goalLine, 0). As in KickAtGoalEvaluationProvider,
        # clip in field coordinates and keep both post margins. Blend into the
        # angular centre instead of switching to straight ahead on one frame.
        low = max(-math.pi/2, rightAngle + buffer) - center
        high = min(math.pi/2, leftAngle - buffer) - center
        nearGoal = _utils_play_ball_geometry.scale(
            ball.x, f.x - f.goalAreaLength, f.x - min(.45, .5*f.goalAreaLength)
        )
    else:
        low = max(-math.pi/2, _utils_team_play.angle(rightAngle - center) + buffer)
        high = min(math.pi/2, _utils_team_play.angle(leftAngle - center) - buffer)
    if high <= low:
        return _utils_play_ball_types.Kick()
    blockers = []
    nearest = None
    if physical and duel and duel_range is not None:
        nearest = min((o for o in obstacles if not o.static and not o.own_shirt and not o.teammate
                       and 0. <= o.age <= .65),
                      key=lambda o: _utils_team_play.distance(ball, o.position), default=None)
    for obstacle in obstacles:
        p = obstacle.position
        if p.x > f.x + 0.5 * f.goalDepth:
            continue
        width = (obstacle.width + (2.0 if duel else 2.5) * ballRadius) * (
            1.0 - _utils_play_ball_geometry.scale(obstacle.age, 1.0, 5.0)
        )
        if (studio and not restart and ball.x > 0. and not obstacle.static
                and not obstacle.teammate and not obstacle.own_shirt and 0. <= obstacle.age <= .25
                and p.x > max(ball.x, f.x - f.goalAreaLength) and abs(p.y) < f.goalWidth * .5 + .35):
            # Allow a goalmouth defender to take a lateral step during ball flight.
            width += min(.32, .10 * (p.x - ball.x))
        d = _utils_team_play.distance(ball, p)
        effective = math.sqrt(max(0.0, d * d - width * width * 0.25))
        if physical and duel and (obstacle.duelSector or obstacle.shifted):
            effective = d
        if obstacle is nearest and d > .30:
            # Zweikampf::calcObstacleInSector projects the challenger
            # towards the ball during our approach.
            projected = math.sqrt(max(.30 ** 2, d * d - duel_range * duel_range))
            effective = min(effective, projected)
        if width <= 0.0 or (not physical and not duel and effective < ballRadius):
            continue
        if (duel or physical) and d < 1e-6:
            return _utils_play_ball_types.Kick()
        b = _utils_team_play.angle(_utils_play_ball_geometry.bearing(ball, p) - center)
        a = math.atan2(width * 0.5, effective)
        angles = Pair(b - a, b + a)
        blockers.append(
            Blocker(
                angles,
                p.x
                + (
                    0.3
                    if oldTarget and old > angles.first and (old < angles.second)
                    else 0.0
                ),
                p.x,
            )
        )

    blockers.sort(key=lambda blocker: blocker.x)
    penaltySpot = f.x - f.penaltyMark
    cullX = penaltySpot + (f.x - penaltySpot) * _utils_play_ball_geometry.scale(
        ball.x, 0.0, max(0.1, penaltySpot)
    )
    minOpening = math.radians(1. if duel else 4.)
    # At midfield even a one degree error costs more than 10 cm.
    # Bias the aim towards the centre of the selected sector there.
    longShot = physical and ball.x <= f.circleRadius
    while True:
        sectors = []
        for b in blockers:
            for wrap in [
                -360.0 * _utils_play_ball_types.degree,
                0.0,
                360.0 * _utils_play_ball_types.degree,
            ]:
                sectors.append(Pair(b.angles.first + wrap, b.angles.second + wrap))
        best = Pair(0, 0)
        merit = -1.0
        for a, b in _utils_play_ball_geometry.freeSectors(identity(sectors), low, high):
            incumbent = bool(oldTarget and old > a and (old < b))
            minimum = minOpening
            if incumbent and not duel:
                # KickAtGoalEvaluationProvider: acquire a 4 degree opening,
                # keep an existing target down to 1 degree inside its sector.
                minimum *= .25
            if b - a < minimum:
                continue
            # An old sliver next to a post should not beat a much wider lane.
            bonus = math.radians(10.) if incumbent else 0.
            if studio and not restart:
                bonus = min(bonus, .5 * (b - a))
            value = b - a + bonus
            if value > merit:
                merit = value
                best = Pair(a, b)
        if merit >= 0.0:
            width = best.second - best.first
            # Leave angular room for K1's strike error on both sides of a
            # narrow window. Never push the aim out of the selected sector.
            shift = 0.2 * width
            if physical:
                shift = max(shift, min(math.radians(5.), .5 * width))
            offset = clamp(0.0, best.first + shift, best.second - shift)
            if studio and not restart:
                # Maximise angular tolerance to both posts and the current
                # blockers. Retain a prior aim only in the middle third.
                offset = clamp(old, best.first + width / 3., best.second - width / 3.) if (
                    oldTarget and best.first < old < best.second
                ) else .5 * (best.first + best.second)
            elif restart or longShot:
                offset = 0.5 * (offset + 0.5 * (best.first + best.second))
            elif nearGoal:
                offset += nearGoal * (.5 * (best.first + best.second) - offset)
            # Keep the field angle, not the old intersection with the
            # goal line. The selected sector and strike margin must still
            # admit it after accounting for the current ball and bodies.
            if (issued_heading is not None and abs(offset - old) < math.radians(10.)
                    and best.first + shift <= old <= best.second - shift):
                offset = old
            direction = center + offset
            forward = bool(math.cos(direction) > 0.001)
            if not forward or (goalLine - ball.x) / math.cos(direction) > max_range:
                return _utils_play_ball_types.Kick()
            clearance = 180.0 * _utils_play_ball_types.degree
            for b in blockers:
                nearest = min(
                    abs(_utils_team_play.angle(b.angles.first - offset)),
                    abs(_utils_team_play.angle(b.angles.second - offset)),
                )
                extra = (
                    10.0
                    * _utils_play_ball_types.degree
                    * _utils_play_ball_geometry.scale(
                        b.positionX,
                        -f.x + 0.5 * (f.goalAreaLength + f.penaltyLength),
                        -f.x + f.penaltyLength + 1.0,
                    )
                )
                clearance = min(clearance, nearest + extra)
            return _utils_play_ball_types.Kick(
                _utils_team_play.Point(
                    goalLine, ball.y + (goalLine - ball.x) * math.tan(direction)
                ),
                10.0 if duel else _robocup_common_ball_speed.maximum,
                best.second - best.first,
                bool(
                    duel
                    or clearance
                    >= (5.0 if wasStrong else 10.0) * _utils_play_ball_types.degree
                ),
                "duel_shot" if duel else "shoot",
                bool(duel),
            )
        if physical or duel or not blockers or blockers[-1].x <= cullX:
            return _utils_play_ball_types.Kick()
        blockers.pop()


@dataclass
class Blocker(Record):
    angles: object = field(default_factory=lambda: Pair(0, 0))
    x: float = 0.0
    positionX: float = 0.0
