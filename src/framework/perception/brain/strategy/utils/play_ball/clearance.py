"""Python implementation of utils/play_ball/clearance. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from ..._runtime import Pair, clamp, copy_value, divide, identity, math
from ...robocup_common import ball_speed as _robocup_common_ball_speed
from .. import active_player as _utils_active_player
from . import geometry as _utils_play_ball_geometry
from .duel import clearanceExitRisk
from . import shot as _utils_play_ball_shot
from . import types as _utils_play_ball_types
from .. import team_play as _utils_team_play


def nearOwnPost(ball, f):
    ball = copy_value(ball)
    f = copy_value(f)
    return _utils_team_play.Point(
        min(-f.x, ball.x - f.postRadius), math.copysign(f.goalWidth * 0.5, ball.y)
    )


def ownGoalMouth(ball, f, wasActive=False):
    ball = copy_value(ball)
    f = copy_value(f)
    return bool(
        _utils_team_play.distance(ball, nearOwnPost(ball, f))
        < (0.6 if wasActive else 0.5)
    )


def ownGoalClear(ball, robot, yaw, f, obstacles, *, emergency=False, failed_heading=None):
    ball = copy_value(ball)
    robot = copy_value(robot)
    f = copy_value(f)
    # HandleBallAtOwnGoalPost uses rlKickDynamic with the default
    # (maximum) length and justHitTheBall, choosing a pose by reach time.
    blocked = []
    for p in obstacles:
        if p.x > -f.x + 0.3 and _utils_team_play.distance(ball, p) < 3.0:
            _utils_play_ball_geometry.addSector(blocked, ball, p, 0.74, 0.0)
    out = 1.0 if ball.y >= 0.0 else -1.0
    post = nearOwnPost(ball, f)
    tangent = _utils_play_ball_geometry.bearing(ball, post) - out * math.asin(
        min(
            1.0,
            divide(
                f.postRadius + 0.195, max(0.001, _utils_team_play.distance(ball, post))
            ),
        )
    )
    postBearing = _utils_team_play.angle(_utils_play_ball_geometry.bearing(post, ball))
    postMargin = (
        math.asin(
            min(
                1.0,
                divide(
                    f.postRadius + 0.05,
                    max(0.001, _utils_team_play.distance(ball, post)),
                ),
            )
        )
        + 21.0 * _utils_play_ball_types.degree
    )
    for wrap in [
        -360.0 * _utils_play_ball_types.degree,
        0.0,
        360.0 * _utils_play_ball_types.degree,
    ]:
        blocked.append(
            Pair(postBearing + wrap - postMargin, postBearing + wrap + postMargin)
        )
        bound = _utils_team_play.angle(tangent)
        if bound * out > 0.0:
            if out > 0.0:
                blocked.append(
                    Pair(bound + wrap, 180.0 * _utils_play_ball_types.degree + wrap)
                )
            else:
                blocked.append(
                    Pair(-180.0 * _utils_play_ball_types.degree + wrap, bound + wrap)
                )

    def byTime(heading):
        pose = _utils_play_ball_geometry.polar(ball, -0.4, heading)
        cost = _utils_active_player.reachPose(robot, yaw, pose, heading)
        if not emergency:
            return cost + (0.3 if out * heading < 0.0 else 0.0)
        if (abs(heading) > math.radians(75.) or ball.y * heading < 0.
                or _utils_team_play.distance(pose, post) < f.postRadius + .20):
            return math.inf
        if failed_heading is not None and abs(heading - failed_heading) < math.radians(18.):
            cost += 3.
        return cost + .4 * abs(abs(heading) - math.radians(32.))

    best = float("inf")
    heading = 0.0
    for a, b in _utils_play_ball_geometry.freeSectors(
        identity(blocked),
        -89.0 * _utils_play_ball_types.degree,
        89.0 * _utils_play_ball_types.degree,
    ):
        if b - a < 4.0 * _utils_play_ball_types.degree:
            continue
        lo = a + 2.0 * _utils_play_ball_types.degree
        hi = b - 2.0 * _utils_play_ball_types.degree
        candidates = [lo, hi, (lo + hi) * .5, clamp(_utils_team_play.angle(yaw), lo, hi)]
        if emergency:
            candidates.extend(clamp(out * math.radians(a), lo, hi) for a in (0, 20, 35, 55, 70))
        for candidate in candidates:
            score = byTime(candidate)
            if score < best:
                best = score
                heading = candidate
    if not math.isfinite(best):
        return _utils_play_ball_types.Kick()
    return _utils_play_ball_types.Kick(
        _utils_play_ball_geometry.polar(ball, 4.0, heading),
        _robocup_common_ball_speed.maximum,
        0.0,
        False,
        "goal_mouth_clear",
        True,
    )


def clear(ball, f, mates, opponents, oldHeading, decay=_robocup_common_ball_speed.nativeBallDeceleration):
    # Score where the ball can actually stop. Kick.length is expressed in
    # metres on the native surface, not necessarily the playing surface.
    reach = math.floor(_robocup_common_ball_speed.shot_range(decay))
    blocked = []
    for p in opponents:
        if p.x > -f.x + 0.3:
            _utils_play_ball_geometry.addSector(blocked, ball, p, 0.94, 0.0)
    for m in mates:
        if m.position.x > -f.x + 0.3:
            _utils_play_ball_geometry.addSector(blocked, ball, m.position, 0.89, 0.0)
    best = _utils_play_ball_types.Kick()
    fieldFactor = 1.0 - _utils_play_ball_geometry.scale(
        ball.x, -f.x + f.penaltyLength, 0.0
    )
    # Each ray has a constant bias. goalRating is in [0, 1] and the
    # nearest-team bonus is at most .1. Ties keep the first endpoint.
    degree = _utils_play_ball_types.degree
    positions = [mate.position for mate in mates]
    for a, b in _utils_play_ball_geometry.freeSectors(blocked, -90 * degree, 90 * degree):
        if b - a < 4 * degree:
            continue
        pieces = max(1, math.ceil((b - a) / (5 * degree)))
        for i in range(pieces):
            heading = a + (i + .5) * (b - a) / pieces
            hysteresis = 0.
            if math.isfinite(oldHeading):
                delta = abs(_utils_team_play.angle(heading - oldHeading))
                hysteresis = .15 * (1. - _utils_play_ball_geometry.scale(delta, 5 * degree, 15 * degree))
            upper_bound = fieldFactor + hysteresis + .1
            if best.rating >= upper_bound:
                continue
            dx, dy = math.cos(heading), math.sin(heading)
            for length in range(2, reach + 1):
                x, y = ball.x + length * dx, ball.y + length * dy
                if x > f.x - .5 or (abs(y) > f.y and y * dy >= 0.):
                    break
                if abs(y) > f.y or x < ball.x:
                    continue
                # Only the nearest side matters. Compare squared distances and
                # stop at the first rival that beats or ties our best teammate.
                our = 1e12
                for pos in positions:
                    sx, sy = x - pos.x, y - pos.y
                    d = sx * sx + sy * sy
                    if d < our:
                        our = d
                bonus = .1 if positions else 0.
                for pos in opponents:
                    sx, sy = x - pos.x, y - pos.y
                    if sx * sx + sy * sy <= our:
                        bonus = 0.
                        break
                if fieldFactor + hysteresis + bonus <= best.rating:
                    continue
                target = _utils_team_play.Point(x, y)
                quality = _utils_play_ball_shot.goalRating(target, f, opponents, True, True) if fieldFactor else 0.
                rating = fieldFactor * quality + hysteresis + bonus
                if rating > best.rating:
                    request = length * decay / _robocup_common_ball_speed.nativeBallDeceleration
                    best = _utils_play_ball_types.Kick(target, request, rating, False, "clear")
                    if rating >= upper_bound:
                        break
    return best


def attackingCornerOutlet(ball, f, mates, rivals, rolloutDecay, exitChallengers=()):
    """Cut an unaddressed kick-in back into the field near the far goal line."""
    speed = _robocup_common_ball_speed
    decay = max(.05, rolloutDecay)
    side = -math.copysign(1., ball.y)
    distance = _utils_team_play.distance
    outlets = [m.position for m in mates if m.available and not m.keeper]
    maximum = min(speed.maxSpeed ** 2 / (2. * decay), f.y * .90, f.x * .60)
    best = None
    # Even with 10 degrees of heading error and an overhit, the ball
    # should travel away from both lines. A one-metre dribble aim is not
    # the stopping point of a pass from a placed ball.
    for degrees in range(110, 156, 5):
        heading = side * math.radians(degrees)
        for travel in (min(2.5, maximum), min(3.5, maximum)):
            end = _utils_play_ball_geometry.polar(ball, travel, heading)
            length = travel * decay / speed.nativeBallDeceleration
            lane = min((_utils_play_ball_geometry.edgeDistance(ball, end, p) for p in rivals),
                       default=2.)
            us = min((distance(end, p) for p in outlets), default=4.)
            them = min((distance(end, p) for p in rivals), default=4.)
            score = (min(1., lane) + .35 * clamp(them - us, -2., 2.)
                     - .12 * min(us, 4.) - .01 * abs(degrees - 130)
                     - clearanceExitRisk(ball, heading, length, decay, exitChallengers))
            if best is None or score > best.rating:
                best = _utils_play_ball_types.Kick(end, length, score, False, "clear")
    return best


def deepRestartClear(ball, f, mates, rivals, rolloutDecay, exitChallengers=(), *, goalKick=False):
    """Unaddressed kick: rate where the chosen speed actually stops the ball."""
    speed = _robocup_common_ball_speed
    decay = max(0.05, rolloutDecay)
    max_range = speed.maxSpeed ** 2 / (2.0 * decay)
    if goalKick:
        # No one acknowledged this ball: leave a speed reserve for
        # overruns instead of selecting the maximum possible roll.
        max_range *= .94 ** 2

    def candidate(end, rating):
        distance = _utils_team_play.distance(ball, end)
        length = clamp(distance * decay / speed.nativeBallDeceleration, speed.minimum, speed.maximum)
        return _utils_play_ball_types.Kick(end, length, rating, False, "clear")

    forward = min(max_range, f.x - .40 - ball.x)
    best = None
    pressed = any(_utils_team_play.distance(ball, p) < .85 for p in rivals)
    for degrees in range(-70, 71, 5):
        heading = math.radians(degrees)
        side = math.sin(heading)
        if not pressed and abs(ball.y) >= f.goalWidth / 2 and ball.y * side > 0.:
            # No receiver to stop an outward clearance. From a wide start use
            # the space straight upfield or across the pitch instead.
            continue
        travel = min(max_range, forward / math.cos(heading))
        # Reserve lateral room against errors in both speed and direction,
        # not only overrun on the nominal ray. At the touchline a feasible
        # ray must enter the field, even at the edge of its heading allowance.
        margin = math.radians(0. if pressed else 10.)
        for ray in (heading-margin, heading+margin):
            lateral = math.sin(ray)
            if abs(lateral) >= 1e-6:
                room = max(0., (math.copysign(f.y - .40, lateral) - ball.y) / lateral)
                travel = min(travel, room * (1. if pressed else .60))
        if travel < min(3., max_range):
            continue
        end = _utils_play_ball_geometry.polar(ball, travel, heading)
        # A kick-in can be placed on (or just beyond) the line. A parallel ray
        # is not an infield outlet even when it has enough longitudinal room.
        if abs(end.y) > f.y - .40 + 1e-6:
            continue
        lane, us, them = 2., 4., 4.
        for p in rivals:
            lane = min(lane, _utils_play_ball_geometry.edgeDistance(ball, end, p))
            them = min(them, _utils_team_play.distance(end, p))
        for mate in mates:
            if mate.available:
                lane = min(lane, _utils_play_ball_geometry.edgeDistance(ball, end, mate.position) + .18)
                us = min(us, _utils_team_play.distance(end, mate.position))
        exposed = end.x < -f.x + f.penaltyLength and abs(end.y) < f.penaltyHalfWidth and them <= us + .40
        score = (.48 * lane + .24 * clamp(them - us, -2., 2.)
                 + .30 * _utils_play_ball_geometry.scale(abs(end.y), f.goalWidth * .5, f.y - .65)
                 + .30 * _utils_play_ball_geometry.scale(end.x - ball.x, 0., 4.6)
                 - (.7 if exposed else 0.))
        if goalKick:
            # With no named receiver, avoid a lateral ball across our box.
            # Keep the lane and overrun margins; reward a forward exit.
            score += .65 * _utils_play_ball_geometry.scale(end.x + f.x - f.penaltyLength, -.3, 1.)
            # A weak contact can leave the ball well before the endpoint.
            # Prefer keeping that short rollout outside the posts when the
            # forward lane is clear; do not reward kicking into the wall.
            shortY = ball.y + min(1.6, travel) * side
            score += (.35 * _utils_play_ball_geometry.scale(abs(shortY), .5*f.goalWidth, .5*f.goalWidth + .5)
                      * _utils_play_ball_geometry.scale(lane, .35, .55))
        # A nearby wall can take one step into an otherwise free lane.
        # The geometric obstacle list can also contain teammates or an
        # inferred wall; only price interception by observed opponents.
        if exitChallengers:
            length = travel * decay / speed.nativeBallDeceleration
            score -= clearanceExitRisk(ball, heading, length, decay, exitChallengers)
        if best is None or score > best.rating:
            best = candidate(end, score)
    return best or candidate(_utils_play_ball_geometry.clip(
        _utils_team_play.Point(ball.x + forward, ball.y), f, .40), -1.)
