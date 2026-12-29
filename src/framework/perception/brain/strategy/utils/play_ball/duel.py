"""Python implementation of utils/play_ball/duel. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from enum import IntEnum

from ....reference_perception.physics import BALL_RADIUS
from ..._runtime import (
    Record,
    clamp,
    copy_value,
    dataclass,
    deref,
    divide,
    field,
    identity,
    math,
)
from ...robocup_common import ball_speed as _robocup_common_ball_speed
from . import geometry as _utils_play_ball_geometry
from . import shot as _utils_play_ball_shot
from . import types as _utils_play_ball_types
from .. import team_play as _utils_team_play
from ..pass_plan import flightTime
from .duel_rating import DuelEndpointRating, DuelField


def duel(ball, pose, yaw, obstacles, seenAge, active):
    ballAngle = _utils_team_play.angle(
        _utils_play_ball_geometry.bearing(pose, ball) - yaw
    )
    range_ = _utils_team_play.distance(pose, ball)
    if active and math.cos(ballAngle) * range_ > 2.5:
        return False
    if not active and (
        seenAge > 0.3
        or abs(ballAngle) >= 80.0 * _utils_play_ball_types.degree
        or math.cos(ballAngle) * range_ >= 2.0
        or (abs(math.sin(ballAngle) * range_) >= 0.5)
    ):
        return False
    closest = float("inf")
    angle = 0.0
    closeAngle = 180.0 * _utils_play_ball_types.degree
    for p in obstacles:
        d = _utils_team_play.distance(ball, p)
        direction = abs(
            _utils_team_play.angle(_utils_play_ball_geometry.bearing(pose, p) - yaw)
        )
        if active and d < 2.4 * (
            1.0 - divide(direction, 360.0 * _utils_play_ball_types.degree)
        ):
            return True
        if d < closest:
            closest = d
            angle = direction
            if d < 2.0:
                closeAngle = min(closeAngle, direction)
    return bool(
        not active
        and closeAngle <= 100.0 * _utils_play_ball_types.degree
        and (
            closest < 2.0 * (1.0 - divide(angle, 300.0 * _utils_play_ball_types.degree))
        )
    )


def toBoundary(p, heading, f, inset=0.0):
    x = math.cos(heading)
    y = math.sin(heading)
    tx = 1000000.0 if abs(x) < 1e-06 else divide(math.copysign(f.x - inset, x) - p.x, x)
    ty = 1000000.0 if abs(y) < 1e-06 else divide(math.copysign(f.y - inset, y) - p.y, y)
    return max(0.0, min(tx, ty))


def distanceBeforeBlocker(ball, heading, available, obstacles, receiver=0, *, goal=False):
    c, s = math.cos(heading), math.sin(heading)
    for o in obstacles:
        if receiver and o.teammate == receiver:
            continue
        dx, dy = o.position.x - ball.x, o.position.y - ball.y
        if dx*dx + dy*dy < 1e-12:
            return 0.0
        along = dx*c + dy*s
        cross = abs(dx*s - dy*c)
        radius = o.width * 0.5 + BALL_RADIUS
        if along <= 0.0 or cross >= radius:
            continue
        if o.duelSector or (goal and o.shifted):
            # Zweikampf's sector wheel records centre distance and a half
            # angle atan(radius / d). An inflated disk instead masks a full
            # half-plane when a challenger's feet overlap the ball.
            distance = math.hypot(dx, dy)
            if cross * distance <= radius * along:
                available = min(available, distance)
            continue
        available = min(
            available, max(0.0, along - math.sqrt(radius * radius - cross * cross))
        )
    return available


def duelLane(ball, heading, f, obstacles, receiver=0):
    return distanceBeforeBlocker(
        ball, heading, toBoundary(ball, heading, f), obstacles, receiver
    )


def clearGoalRay(ball, heading, f, obstacles):
    heading = _utils_team_play.angle(heading)
    right, left = _utils_play_ball_shot.goalAngles(ball, f)
    if ball.x >= f.x or not right < heading < left or math.cos(heading) <= 0.001:
        return False
    travel = (f.x + 0.5 * f.lineWidth + BALL_RADIUS - ball.x) / math.cos(heading)
    return distanceBeforeBlocker(ball, heading, travel, obstacles, goal=True) >= travel


def duelObstacles(ball, yaw, seenAge, obstacles, *, physical=False):
    if seenAge >= 1.5:
        return copy_value(obstacles)
    # Zweikampf::shiftObstacleBackward normalizes overlaps near the ball.
    # Only adjust the tactical copy; walking always uses the actual tracks.
    corrected = copy_value(obstacles)
    for obstacle in corrected:
        if obstacle.static or (physical and (obstacle.teammate or obstacle.own_shirt)):
            continue
        obstacle.duelSector = physical
        range_ = _utils_team_play.distance(ball, obstacle.position)
        local = _utils_team_play.angle(
            _utils_play_ball_geometry.bearing(ball, obstacle.position) - yaw
        )
        x = range_ * math.cos(local)
        y = range_ * math.sin(local)
        if (physical or range_ > 1e-6) and range_ <= 0.3 and -.3 < x < .1:
            shifted = _utils_play_ball_geometry.polar(
                ball, max(BALL_RADIUS, abs(y)), yaw + math.atan2(y, BALL_RADIUS)
            )
            # The simulator blends the correction at the outer edge.
            weight = 1. if physical else _utils_play_ball_geometry.scale(x, -.30, -.30 + BALL_RADIUS)
            obstacle.shifted = _utils_team_play.distance(obstacle.position, shifted) * weight > 1e-6
            obstacle.position = _utils_team_play.Point(
                obstacle.position.x + weight * (shifted.x - obstacle.position.x),
                obstacle.position.y + weight * (shifted.y - obstacle.position.y),
            )
    return corrected


def duelMinLength(ball, f):
    penaltyX = f.x - f.penaltyLength
    blend = _utils_play_ball_geometry.scale(
        ball.x, f.circleRadius, max(f.circleRadius + 0.1, penaltyX)
    )
    return (1.0 - blend) * clamp(
        f.x - f.goalAreaLength - 0.5 * penaltyX, 0.5, 5.0
    ) + blend * 0.5


def duelEndpoint(ball, end, f):

    def inPenalty(p):
        return p.x < -f.x + f.penaltyLength and abs(p.y) < f.penaltyHalfWidth

    return bool(
        not (not inPenalty(ball) and inPenalty(end))
        and (not (end.x < -f.x + f.penaltyMark and end.x < ball.x))
    )


def duelFieldRating(ball, end, robot, f, obstacles, mates, requested) -> DuelEndpointRating:
    """Single-point entry for a pass outlet outside the main candidate search."""
    return DuelField(ball, robot, f, obstacles, mates, requested).rate(end)


@dataclass
class DuelPassRequest(Record):
    ignored: int = 0
    ignoredAt: float = -1.0

    def accept(self, receiver, now, heading, yaw, pressure):
        # Zweikampf ignores the same difficult back pass for two seconds.
        # A request addressed to another player is considered immediately.
        if not receiver:
            return False
        if now < self.ignoredAt or now - self.ignoredAt >= 2.0:
            self.ignored = 0
        if receiver == self.ignored:
            return False
        if (
            abs(_utils_team_play.angle(heading)) > 45.0 * _utils_play_ball_types.degree
            and pressure < 0.6
            and (
                abs(_utils_team_play.angle(heading - yaw))
                > 20.0 * _utils_play_ball_types.degree
            )
        ):
            self.ignored = receiver
            self.ignoredAt = now
            return False
        return True


DuelPassRequest_accept = DuelPassRequest.accept


def duelContinuity(heading, previous):
    if not math.isfinite(previous):
        return 0.0
    return 0.1 + 0.1 * (
        1.0
        - _utils_play_ball_geometry.scale(
            abs(_utils_team_play.angle(heading - previous)),
            0.0,
            15.0 * _utils_play_ball_types.degree,
        )
    )


class TargetType(IntEnum):
    """Zweikampf ranks target classes before comparing their ratings."""

    SHOT = 0
    DRIBBLE_SHOT = 1
    STEAL = 2
    PASS = 3
    CLEAR = 4
    EMPTY = 5


_TARGETS = {
    "duel_shot": TargetType.SHOT,
    "duel_dribble_shot": TargetType.DRIBBLE_SHOT,
    "duel_steal": TargetType.STEAL,
    "duel_pass": TargetType.PASS,
    "duel_outlet": TargetType.PASS,
    "duel_clear": TargetType.CLEAR,
    "defensive_clear": TargetType.CLEAR,
}


def duelPriority(kick):
    return _TARGETS.get(kick.action, TargetType.EMPTY)


def duelTurnCost(rotation, ballRange, pressure, outlet):
    urgency = (1.0 - _utils_play_ball_geometry.scale(ballRange, 0.35, 1.15)) * (
        1.0 - _utils_play_ball_geometry.scale(pressure, 0.45, 1.65)
    )
    turnTime = divide(rotation, 120.0 * _utils_play_ball_types.degree)
    return (0.08 if outlet else 0.2) * urgency * max(0.0, turnTime - 0.25)


def clearanceExitRisk(ball, heading, length, decay, obstacles):
    """Soft first-metre intercept cost for an unaddressed clearance (demo duel.h)."""
    c, s = math.cos(heading), math.sin(heading)
    speed = _robocup_common_ball_speed.nativeSpeedForLength(length)
    risk = 0.
    for obstacle in obstacles:
        if obstacle.static or obstacle.teammate or obstacle.own_shirt or obstacle.age > .45:
            continue
        x, y = obstacle.position.x-ball.x, obstacle.position.y-ball.y
        along = x*c + y*s
        if along <= 0. or x*x + y*y > 1.35**2:
            continue
        travel = min(along, length * _robocup_common_ball_speed.nativeBallDeceleration / decay, 1.02)
        arrival = flightTime(travel, speed, decay)
        gap = math.hypot(x-travel*c, y-travel*s) - (obstacle.width*.5 + BALL_RADIUS)
        rival = .07 + max(0., gap)/1.10
        risk = max(risk, _utils_play_ball_geometry.scale(arrival-rival, -.05, .25))
    return risk


def duelSteal(ball, robot, yaw, pitch, bodies, previous, decay, opponentDistance, *, continuing=False):
    """K1 shoulder release (robocup_demo duel.h), before the long field search."""
    reach = .75 if continuing else .50
    if (opponentDistance > reach or _utils_team_play.distance(robot, ball) > (.90 if continuing else .75)
            or not _utils_play_ball_geometry.inside(ball, pitch)
            or abs(_utils_team_play.angle(_utils_play_ball_geometry.bearing(robot, ball) - yaw)) > math.radians(80)):
        return None
    near = []
    challenger = False
    for o in bodies:
        d = _utils_team_play.distance(ball, o.position)
        if d > .75:
            continue
        half = math.asin(min(1., (.5 * o.width + BALL_RADIUS) / max(1e-6, d)))
        near.append((_utils_play_ball_geometry.bearing(ball, o.position), half))
        if (d <= reach and 0. <= o.age <= .30 and not o.static and not o.teammate and not o.own_shirt
                and abs(_utils_team_play.angle(_utils_play_ball_geometry.bearing(robot, o.position) - yaw)) <= math.pi/2):
            challenger = True
    if not challenger:
        return None

    best, bestScore = None, -math.inf
    degrees = _utils_play_ball_types.degree
    for heading in (previous, *_STEAL_ANGLES):
        if not math.isfinite(heading) or abs(heading) > 95.*degrees + 1e-6:
            continue
        turn = abs(_utils_team_play.angle(heading - yaw))
        if turn > 110.*degrees:
            continue
        lane = duelLane(ball, heading, pitch, bodies)
        travel = min(2.4, lane - .15, toBoundary(ball, heading, pitch, .15) - .40,
                     toBoundary(ball, heading, pitch) - .65)
        length = travel * decay / _robocup_common_ball_speed.nativeBallDeceleration
        if travel < .85 or length < _robocup_common_ball_speed.minimum:
            continue
        end = _utils_play_ball_geometry.polar(ball, travel, heading)
        if (not duelEndpoint(ball, end, pitch) or end.x < -pitch.x + pitch.penaltyLength + .25
                or _setupBlocked(robot, ball, heading, bodies)):
            continue
        margin = min(abs(_utils_team_play.angle(heading - center)) - half for center, half in near)
        continuity = (.35 * (1. - _utils_play_ball_geometry.scale(
            abs(_utils_team_play.angle(heading - previous)), 0., 20.*degrees))
            if math.isfinite(previous) else 0.)
        risk = clearanceExitRisk(ball, heading, length, decay, bodies)
        if risk >= .75:
            continue
        score = (.55 * math.cos(heading) - .35 * turn + .18 * travel
                 + .35 * _utils_play_ball_geometry.scale(margin, 0., 10.*degrees)
                 + continuity - risk)
        if score > bestScore:
            bestScore = score
            best = _utils_play_ball_types.Kick(end, length, 0., False, "duel_steal", True)
    return best


_STEAL_ANGLES = tuple(math.radians(a) for a in range(-95, 96, 5))


def _setupBlocked(robot, ball, heading, bodies):
    """Score the approach to the same 40 cm setup pose as walkingKickApproachSide.

    This is a preference only. The actual walk still checks the complete
    local scene, predicted motion, fallen bodies, posts and teammates.
    """
    x = ball.x - robot.x - .4 * math.cos(heading)
    y = ball.y - robot.y - .4 * math.sin(heading)
    length = math.hypot(x, y)
    if length < .08:
        return False
    for body in bodies:
        dx, dy = body.position.x - robot.x, body.position.y - robot.y
        if (0. < dx*x + dy*y <= length*length
                and abs(dx*y - dy*x) < length * (.5*body.width + .08*min(1., length/.9))):
            return True
    return False


def safeShortClear(ball, end, pitch):
    """A short diagonal may turn infield only after escaping our box."""
    edge = -pitch.x + pitch.penaltyLength
    dx, dy = end.x - ball.x, end.y - ball.y
    if ball.x < edge + .25 or dx < .75 or not duelEndpoint(ball, end, pitch):
        return False
    # Move away from our goal throughout the roll. Do not square the
    # ball across the centre until it is well beyond the penalty area.
    return ((ball.x + pitch.x) * dx + ball.y * dy > 0.
            and (ball.y * dy >= 0. or abs(ball.y) * dx >= (edge + 1. - ball.x) * abs(dy)))


def _reachGap(ball, ballRange, rival):
    # K1 foot length in Zweikampf::calculateDuel, measured from the hip.
    return _utils_team_play.distance(ball, rival.position) - max(0., ballRange - .118 - BALL_RADIUS)


def forwardSteal(ball, robot, yaw, pitch, obstacles, previous, protect, *, settled=False):
    """Rate the 400 mm walkForwardSteal, then convert it to an RL dynamic kick."""
    ballRange = _utils_team_play.distance(robot, ball)
    continuing = (previous and previous.kick.forwardSteal
                  and _utils_team_play.distance(previous.ball, ball) < .35)
    if ballRange > (2.5 if continuing else 2.) or not _utils_play_ball_geometry.inside(ball, pitch):
        return None
    approach = _utils_play_ball_geometry.bearing(robot, ball)
    if abs(_utils_team_play.angle(approach - yaw)) >= math.radians(80.):
        return None
    wall, fading, others = [], [], []
    for o in obstacles:
        # Once selected, a challenger still within the 750 mm steal
        # radius need not win the 500 mm reach comparison a second time.
        d = _utils_team_play.distance(ball, o.position)
        holding = continuing and d < .75
        if (o.duelSector and 0. <= o.age <= (.50 if holding else .30) and d < 1.35
                and (holding or _reachGap(ball, ballRange, o) <= (.60 if continuing else .50))):
            (wall if o.age <= .30 else fading).append(o)
        else:
            others.append(o)
    # A lingering track can be part of an overlapping wall, but cannot
    # establish a tackle on its own after the visual miss window.
    if not wall:
        return None
    rival = min(wall, key=lambda o: _utils_team_play.distance(ball, o.position))
    # During the approach use the race to the ball, not a 1.5 m switch
    # from a long clearance to a tackle. Only a fresh challenger already
    # at the ball can establish the steal this early.
    early = not continuing and ballRange > 1.5
    cone = 40.
    if early:
        if (protect or rival.age > .15 or not previous
                or _utils_team_play.distance(previous.ball, ball) > .15):
            return None
        # When a rival seals our goal sector, consider a shoulder release
        # before taking a temporary long clearance. Allow for the width of
        # the ball and the previous-direction sector, but only on settled
        # balls with room for the 400 mm pocket beside the touchline.
        old = _utils_play_ball_geometry.bearing(previous.ball, previous.kick.target)
        screened = (settled and previous.kick.action == "duel_shot" and abs(ball.y) < pitch.y - .40
                    and not clearGoalRay(ball, old, pitch, obstacles))
        if not screened and previous.kick.action != "duel_clear":
            return None
        if _utils_team_play.distance(ball, rival.position) >= (.55 if screened else .50):
            return None
        if screened:
            cone += 10.
    for o in fading:
        if _utils_team_play.distance(o.position, rival.position) > .5 * (o.width + rival.width):
            others.append(o)
        else:
            wall.append(o)
    gap = _reachGap(ball, ballRange, rival)
    bearing = _utils_play_ball_geometry.bearing(ball, rival.position)
    if continuing:
        cone = 110. - 30. * clamp((gap + BALL_RADIUS) / .1, 0., 1.)
    # Zweikampf tests the nearest player's cone but the entire sector wheel
    # for a wall straight ahead. The track nearest the ball can be off-axis.
    if (abs(bearing) > math.radians(cone)
            and math.isinf(distanceBeforeBlocker(ball, yaw, math.inf, wall))):
        return None
    preferred = -math.copysign(1., bearing)
    if (continuing and (abs(bearing) <= math.radians(10.)
            or 0. <= previous.updatedAt - previous.forwardSince < .50
            and _utils_team_play.distance(ball, rival.position) < .75)):
        preferred = math.copysign(1., _utils_play_ball_geometry.bearing(previous.ball, previous.kick.target))
    # Search the previous shoulder first, including small corrections
    # around the issued direction. Check the pocket AND the converted
    # K1 ray for every offset before switching feet.
    offsets = (0., -5., 5., -2.5, 2.5) if continuing else (0.,)
    sides = (preferred, -preferred)
    if continuing and not protect:
        # In defence prefer the full-length clearance on either foot.
        # Elsewhere the last two trials close the remaining gap to 0°.
        trials = ((s, a) for s in sides for a in (*offsets, -7.5, -10.))
    else:
        trials = ((s, a) for a in offsets for s in sides)
    for side, offset in trials:
        kick = _stealPocket(ball, yaw, pitch, obstacles, others, protect, side, offset)
        if kick is not None:
            if early:
                new = _utils_play_ball_geometry.bearing(ball, kick.target)
                if abs(_utils_team_play.angle(new - old)) > math.radians(15.):
                    continue
            return kick
    return None


def _stealPocket(ball, yaw, pitch, obstacles, others, protect, side, offset):
    pocket = side * math.radians(90. + offset)
    if (duelLane(ball, pocket, pitch, obstacles) < .40
            or toBoundary(ball, pocket, pitch) < .40 + BALL_RADIUS):
        return None
    # The network has no V-kick. As in convertKick, shift the selected
    # shoulder 80 degrees towards goal. Do not reject the converted
    # direction merely because it points at the tackled player.
    heading = pocket - side * math.radians(80.)
    if ball.x > pitch.x - 4.:
        right, left = _utils_play_ball_shot.goalAngles(ball, pitch)
        if right < left:
            heading = clamp(heading, right, left)
    if (abs(_utils_team_play.angle(heading - yaw)) > math.radians(105.)
            or (protect and not safeDefensiveRay(ball, heading, pitch))):
        return None
    border = toBoundary(ball, heading, pitch)
    length = min(duelMinLength(ball, pitch), max(1., math.sqrt(max(0., border**2 - .01)) - 3.))
    end = _utils_play_ball_geometry.polar(ball, length, heading)
    if (end.x <= ball.x or not duelEndpoint(ball, end, pitch)
            or border < length + BALL_RADIUS or duelLane(ball, heading, pitch, others) < length):
        return None
    return _utils_play_ball_types.Kick(end, length, 0., False, "duel_steal", True, forwardSteal=True)


def _exitAngles(ball, yaw, approach, bodies, raw, previous, lateral, near_line, fine):
    angles = [yaw, approach, 0., math.radians(-80), math.radians(80)]
    if lateral:
        angles.extend(math.radians(a) for a in (-95, -90, -85, 85, 90, 95))
    if near_line:
        angles.extend(math.copysign(math.radians(a), -ball.y) for a in (100, 105, 110))
    if math.isfinite(previous):
        angles.append(previous)
    # Both shapes can define the limiting tangent, including an anonymous
    # teammate standing beside the challenger.
    for body in (*raw, *bodies):
        d = _utils_team_play.distance(ball, body.position)
        if not BALL_RADIUS < d <= 1.35:
            continue
        center = _utils_play_ball_geometry.bearing(ball, body.position)
        # Stay clear of the silhouette even if the next box shifts a few cm.
        tangent = math.asin(min(1., (.5*body.width + BALL_RADIUS + .06)/d)) + math.radians(4.)
        angles.extend((center - tangent, center + tangent))
    angles.extend(math.radians(a) for a in range(-75, 76, 15))
    if fine:
        angles.extend(math.radians(a) for a in range(-70, 71, 5))
    return angles


def _shortExit(ball, robot, yaw, approach, pitch, bodies, raw, decay, previous, best,
               *, first_touch=False, defensive=False, steals=(), only_steals=False, reachable=None, opening=False):
    """Compare dynamic kicks past either shoulder with the long-range field choice."""
    if ((best.receiver and not (only_steals and best.action == "duel_outlet"))
            or ball.x < -pitch.x + pitch.penaltyLength + .25):
        return best
    if not first_touch and not defensive and best.rating >= 0. and best.target.x > ball.x and best.length > .5:
        return best
    # A blocked or backwards kick can use the full escape search. An
    # otherwise usable kick only yields to a verified faster steal.
    lateral = not first_touch and not defensive and (best.rating < 0. or best.length <= .5)
    near_line = lateral and abs(ball.y) > pitch.y - 1.35
    # If a defender steps across a side kick, follow the tangent infield
    # on the same foot. Limit backward travel, not just the field angle.
    turn_in = (lateral and best.rating < 0. and abs(ball.y) > pitch.y * .5
               and _utils_team_play.distance(robot, ball) < .5 and yaw * ball.y < 0.
               and any(
                   not o.static and not o.teammate and not o.own_shirt and 0. <= o.age < .2
                   and _utils_team_play.distance(ball, o.position) < .5 for o in raw))
    angles = list(steals)
    if not only_steals:
        angles.extend(_exitAngles(ball, yaw, approach, bodies, raw, previous, lateral, near_line,
                                  first_touch or defensive))
        if turn_in:
            angles.extend(math.copysign(math.radians(a), -ball.y) for a in range(100, 121, 5))
    score = -math.inf
    # A checked defensive touch uses the same turn bound as the ordinary
    # clearance; do not discard it at 90 degrees and stop in front of the ball.
    max_turn = math.radians(105.) if defensive else math.pi / 2
    rotation = math.inf
    at_line = first_touch and abs(ball.y) > pitch.y - 1.5
    if opening:
        max_turn = math.radians(125.)
    elif (first_touch or defensive) and best.rating >= 0.:
        requested = _utils_play_ball_geometry.bearing(ball, best.target)
        rotation = abs(_utils_team_play.angle(requested - yaw))
        # Match the close-clearance limit when facing our own end. The
        # 90 degree cutoff otherwise sends a side touch back to a U-turn
        # as soon as the robot rotates a few more degrees at the line.
        if at_line and rotation > math.radians(135.):
            max_turn = math.radians(105.)
            # The legal sector between the turn limit and the touchline
            # can be narrower than one grid step. Include both edges.
            if not only_steals:
                angles.extend((yaw - max_turn, yaw + max_turn))
        max_turn = min(max_turn, rotation - math.radians(15.))
    for angle in dict.fromkeys(angles):
        angle = _utils_team_play.angle(angle)
        turn = abs(_utils_team_play.angle(angle - yaw))
        inward = angle * ball.y < 0. and (
            (near_line and abs(angle) <= math.radians(110.)) or
            (turn_in and abs(angle) <= math.radians(120.) and turn < math.radians(60.)))
        selected = angle in steals
        if selected:
            # At +/-180 either shoulder can be reached in one quarter-turn.
            if turn > min(math.radians(105.), rotation - math.radians(15.)):
                continue
        elif inward:
            if turn > math.radians(105.):
                continue
        elif abs(angle) > math.radians(95. if lateral else 80.) or turn > max_turn:
            continue
        lane = min(duelLane(ball, angle, pitch, raw), duelLane(ball, angle, pitch, bodies))
        travel = min(2.6, lane - .25, toBoundary(ball, angle, pitch) - .65)
        if inward and math.cos(angle) < 0.:
            travel = min(travel, .5 / -math.cos(angle))
        # A runner facing back along a touchline can play a one-step
        # forward touch without first turning all the way around. Keep
        # the full sideline inset even when shortening that touch.
        minimum = 1. if lateral or selected else 1.35
        if at_line and math.cos(angle) >= .30:
            minimum = .75
        if travel < minimum or _setupBlocked(robot, ball, angle, raw):
            continue
        end = _utils_play_ball_geometry.polar(ball, travel, angle)
        if not duelEndpoint(ball, end, pitch) or end.x < -pitch.x + pitch.penaltyLength + .25:
            continue
        if defensive and not safeShortClear(ball, end, pitch):
            continue
        if first_touch and abs(end.y) > pitch.y - .35 and abs(end.y) > abs(ball.y):
            continue
        length = travel * decay / _robocup_common_ball_speed.nativeBallDeceleration
        if length < _robocup_common_ball_speed.minimum:
            continue
        risk = clearanceExitRisk(ball, angle, length, decay, raw)
        if risk >= .75:
            continue
        value = (.45 * (end.x - ball.x) - .52 * turn - risk
                 - .2 * abs(_utils_team_play.angle(angle - approach))
                 + 2. * duelContinuity(angle, previous))
        if lateral and math.isfinite(previous):
            value -= .3 * abs(_utils_team_play.angle(angle - previous))
        if first_touch or defensive:
            value -= .45 * turn
        if opening:
            value -= 1.25 * (abs(end.y) - abs(ball.y))
            if abs(end.y) > abs(ball.y) + .35:
                continue
        if selected and end.x >= ball.x:
            value += .10
        if value > score and (reachable is None or reachable(angle)):
            best = _utils_play_ball_types.Kick(end, length, 0., False, "duel_steal", True)
            score = value
    return best


def openingExit(ball, robot, yaw, pitch, bodies, raw, decay, fallback):
    """Prefer a safe forward or inside touch after the lateral kickoff pass."""
    return _shortExit(ball, robot, yaw, _utils_play_ball_geometry.bearing(robot, ball),
                      pitch, bodies, raw, decay, math.nan, fallback, first_touch=True, opening=True)


def reachableExit(ball, robot, yaw, pitch, bodies, raw, decay, reachable):
    """Retry the full short, upfield search without rewarding the stalled approach."""
    return _shortExit(ball, robot, yaw, _utils_play_ball_geometry.bearing(robot, ball),
                      pitch, bodies, raw, decay, math.nan, _utils_play_ball_types.Kick(),
                      first_touch=True, reachable=reachable)


def firstTouch(ball, robot, yaw, pitch, obstacles, decay, goal, previous):
    """Try a checked, upfield touch before turning our back on a midfield ball."""
    direction = _utils_play_ball_geometry.bearing(ball, goal.target)
    turn = abs(_utils_team_play.angle(direction - yaw))
    # Do not resume the long shot as soon as the torso starts turning.
    if turn <= math.radians(85. if math.isfinite(previous) else 105.):
        return goal
    approach = _utils_play_ball_geometry.bearing(robot, ball)
    return _shortExit(ball, robot, yaw, approach, pitch, obstacles, obstacles,
                      decay, previous, goal, first_touch=True)


@dataclass
class DuelPose(Record):
    kick: _utils_play_ball_types.Kick = field(
        default_factory=lambda: _utils_play_ball_types.Kick()
    )
    receiver: int = 0
    ball: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    updatedAt: float = -1.0
    emptySince: float = -1.0
    emptyBall: _utils_team_play.Point = field(default_factory=_utils_team_play.Point)
    blockedAt: float = -1.0
    blockedPercept: float = -1.0
    reopenedAt: float = -1.0
    blockedVelocity: _utils_team_play.Point = field(default_factory=_utils_team_play.Point)
    blockedBall: _utils_team_play.Point = field(default_factory=_utils_team_play.Point)
    clearTurnSince: float = -1.
    clearMotionStart: float = -1.
    exitSince: float = -1.
    exitPercept: float = -1.
    exitReceiver: int = 0
    exitAction: str = ""
    exitHeading: float = 0.
    exitSpeed: float = 0.
    forwardSince: float = -1.

    def confirmClearTurn(self, candidate, ball, velocity, ballRange, now, motionStart,
                         pitch, obstacles, rawObstacles, rolloutDecay, *, robot=None, yaw=None,
                         contested=False):
        # Near the foot, a blocker on the edge of two clear lanes can make
        # their ratings trade places every exposure. Keep the old direction
        # or a small correction only if the entire forward ray is still safe.
        # The runner converts a steady start to wall time for every status.
        # Two reports of one execution need not be bit-identical.
        same_execution = 0 < motionStart <= now + .002 and abs(motionStart - self.clearMotionStart) <= .002
        self.clearMotionStart = motionStart
        if (same_execution and 0 <= now - self.updatedAt < .1 and 0 <= ballRange < .65
                and math.hypot(velocity.x, velocity.y) < .25
                and self.kick.action == candidate.action == "duel_clear"
                and _utils_team_play.distance(self.ball, ball) < .08):
            original = heading = _utils_play_ball_geometry.bearing(self.ball, self.kick.target)
            turn = _utils_team_play.angle(_utils_play_ball_geometry.bearing(ball, candidate.target) - heading)
            travel = _utils_team_play.distance(self.ball, self.kick.target)
            # At the edge of a close rival's footprint the old ray may
            # start inside the blocked sector. Never keep that ray. Before
            # reversing to a minimum-length tap, try a small outward turn
            # with the same power, subject to all the lane checks below.
            if (ball.x > -pitch.x + pitch.penaltyLength + .25
                    and abs(turn) > math.pi/2 and abs(heading) < math.pi/2
                    and candidate.length <= .5 < self.kick.length):
                for o in rawObstacles:
                    if o.static or o.teammate or o.own_shirt or o.age > .15:
                        continue
                    if not BALL_RADIUS < _utils_team_play.distance(ball, o.position) <= .5*o.width + BALL_RADIUS:
                        continue
                    bearing = _utils_play_ball_geometry.bearing(ball, o.position)
                    gap = _utils_team_play.angle(heading - bearing)
                    # At least 3° away from the tangent, at most 15° from
                    # the previous direction. Larger turns need a new plan.
                    if math.radians(78.) <= abs(gap) < math.pi/2:
                        heading = _utils_team_play.angle(bearing + math.copysign(math.radians(93.), gap))
                        break
            # During a contest only the tangent correction belongs here.
            # A second hold on the old heading would keep resetting
            # confirmExit before the replacement can be adopted.
            if ((not contested or heading != original)
                    and abs(turn) > math.radians(40) and abs(heading) < math.pi/2
                    and (yaw is None or abs(_utils_team_play.angle(heading - yaw)) <= math.radians(105))
                    and (robot is None or not _setupBlocked(robot, ball, heading, rawObstacles))
                    and 0 < travel <= toBoundary(ball, heading, pitch) - 1.):
                end = _utils_play_ball_geometry.polar(ball, travel, heading)
                if (duelEndpoint(ball, end, pitch)
                        and distanceBeforeBlocker(ball, heading, travel, obstacles) >= travel
                        and distanceBeforeBlocker(ball, heading, travel, rawObstacles) >= travel
                        and clearanceExitRisk(ball, heading, self.kick.length, rolloutDecay, rawObstacles) < .75):
                    if self.clearTurnSince < 0 or self.clearTurnSince > now:
                        self.clearTurnSince = now
                    if now - self.clearTurnSince < .060:
                        retained = copy_value(self.kick)
                        retained.target = end
                        return retained
        self.clearTurnSince = -1.
        return candidate

    def checkReopening(self, candidate, ball, velocity, ballRange, now, percept,
                       motionStart, oldShotOpen, pitch, obstacles, rawObstacles):
        near = (ball.x > 0 and 0 <= ballRange < 0.60 and percept >= 0
                and 0 < motionStart <= now + 0.002 and math.hypot(velocity.x, velocity.y) < 1.25)
        if near and self.kick.action == "duel_shot" and candidate.action == "duel_clear" and not oldShotOpen:
            self.blockedAt, self.blockedPercept = now, percept
            self.blockedVelocity = copy_value(velocity)
            self.blockedBall = copy_value(ball)
            self.reopenedAt = -1.0
            return candidate
        # A new exposure need not mean a new situation: with a nearly
        # stationary ball, centimetres of blocker jitter can alternate the
        # same post-side sliver on/off. Keep the bounded confirmation below
        # across such exposures, but never bridge a deflection or relocation.
        stationary = (percept > self.blockedPercept
                      and math.hypot(velocity.x, velocity.y) < 0.20
                      and math.hypot(self.blockedVelocity.x, self.blockedVelocity.y) < 0.20
                      and _utils_team_play.distance(self.blockedBall, ball) < 0.06)
        if (not near or self.blockedAt < 0 or not 0 <= now - self.blockedAt <= 0.26
                or (percept != self.blockedPercept and not stationary) or motionStart > self.blockedAt + 0.002
                or _utils_team_play.distance(velocity, self.blockedVelocity) > 0.35
                or _utils_team_play.distance(self.ball, ball) > 0.18 or self.kick.action != "duel_clear"
                or candidate.action not in ("duel_clear", "duel_shot")):
            self.blockedAt = self.reopenedAt = -1.0
            return candidate
        if candidate.action == "duel_clear":
            self.reopenedAt = -1.0
            return candidate
        heading = _utils_play_ball_geometry.bearing(self.ball, self.kick.target)
        travel = _utils_team_play.distance(self.ball, self.kick.target)
        endpoint = _utils_play_ball_geometry.polar(ball, travel, heading)
        turn = _utils_team_play.angle(_utils_play_ball_geometry.bearing(ball, candidate.target) - heading)
        if (0 < candidate.rating < math.radians(3) and (stationary or abs(turn) < math.radians(12))
                and 0 < travel <= toBoundary(ball, heading, pitch) - 1 and duelEndpoint(ball, endpoint, pitch)
                and distanceBeforeBlocker(ball, heading, travel, obstacles) >= travel
                and distanceBeforeBlocker(ball, heading, travel, rawObstacles) >= travel):
            if self.reopenedAt < 0:
                self.reopenedAt = now
            if now - self.reopenedAt < 0.060:
                retained = copy_value(self.kick)
                retained.target = endpoint
                return retained
        self.blockedAt = self.reopenedAt = -1.0
        return candidate

    def checkedExit(self, ball, yaw, pitch, bodies, corrected, decay, robot, protect,
                    *, heading=None, max_turn=math.radians(105.), check_setup=True):
        """Keep the field direction if it is still playable at this ball position."""
        previous = self.kick
        if previous.action not in ("duel_steal", "duel_clear", "defensive_clear"):
            return None
        if previous.forwardSteal:
            if robot is None:
                return None
            return forwardSteal(ball, robot, yaw, pitch, corrected, self, protect)
        if heading is None:
            heading = _utils_play_ball_geometry.bearing(self.ball, previous.target)
        if check_setup and robot is not None and _setupBlocked(robot, ball, heading, bodies):
            return None
        # Defensive power describes a speed, not the distance to the aim point.
        travel = _utils_team_play.distance(self.ball, previous.target)
        length = previous.length
        if previous.action == "duel_steal":
            # The original outlet can end exactly on the field inset.
            # Refit the roll, not the angle, as the ball approaches it.
            available = toBoundary(ball, heading, pitch) - .65
            # A small correction of a side steal can also reach the
            # half-metre backward limit. Refit as in _shortExit before
            # rechecking the opponent's arrival at the reduced speed.
            if not protect and math.cos(heading) < 0.:
                available = min(available, .50 / -math.cos(heading))
            if available < travel - 1e-9:
                if available < 1. or travel - available > .20:
                    return None
                travel = available
                length = travel * decay / _robocup_common_ball_speed.nativeBallDeceleration
        end = _utils_play_ball_geometry.polar(ball, travel, heading)
        # The field search may already have selected an infield clearance
        # to escape a pin against the touchline. Recheck that actual kick
        # with the same rotation limit instead of discarding it at 105°.
        infield = (previous.action == "duel_clear" and not protect
                   and abs(ball.y) > pitch.y - .50 and abs(end.y) < abs(ball.y) - .50
                   and 0. < end.x < ball.x and robot is not None
                   and _utils_team_play.distance(robot, ball) < .50)
        side_steal = (not protect and previous.action == "duel_steal"
                      and math.radians(88.) <= abs(heading) <= math.radians(95.) + 1e-6
                      and abs(yaw) > math.radians(70.) and robot is not None
                      and abs(_utils_play_ball_geometry.bearing(robot, ball)) > math.radians(45.))
        if abs(_utils_team_play.angle(heading - yaw)) > (math.radians(170.) if infield or side_steal else max_turn):
            return None
        if previous.action == "defensive_clear":
            if not safeDefensiveRay(ball, heading, pitch, allowInfield=True):
                return None
            required = 1.05
        else:
            steal = previous.action == "duel_steal"
            if protect and (not steal or not safeShortClear(ball, end, pitch)):
                return None
            lateral = (previous.length > .5 and end.x >= ball.x - (.501 if steal else .60)
                       and end.x >= -pitch.x + pitch.penaltyLength + .25)
            # A clipped outlet can land exactly on the inset. Converting
            # the endpoint back to polar must not invalidate it by one ULP.
            if ((end.x <= ball.x and not (lateral or infield)) or not duelEndpoint(ball, end, pitch)
                    or travel > toBoundary(ball, heading, pitch) - (.65 if steal else 1.) + 1e-9):
                return None
            required = travel
        if (duelLane(ball, heading, pitch, bodies) < required
                or duelLane(ball, heading, pitch, corrected) < required
                or clearanceExitRisk(ball, heading, length, decay, bodies) >= .75):
            return None
        held = copy_value(previous)
        held.length = length
        held.target = end
        return held

    def confirmExit(self, candidate, ball, yaw, now, percept, pitch, bodies, decay, *,
                    contested, corrected=(), covered=False, robot=None, protect=False,
                    continuing=False, winning_clear=False):
        """Debounce a new opening, never a new obstruction."""
        previous = self.kick
        # An urgent tackle preempts the clearance. If we still win the
        # race and motion already has the ball, compare both exits first.
        if candidate.forwardSteal and not winning_clear:
            self.exitSince = -1.
            return candidate
        reopening = previous.action == "duel_block" and (
            candidate.action in ("defensive_clear", "duel_clear", "duel_steal")
            or (covered and candidate.action == "duel_shot")
        )
        defensive = previous.action == "defensive_clear"
        outlet = previous.action in ("duel_clear", "duel_steal")
        redirect = ((defensive and candidate.action == "defensive_clear")
                    or (outlet and candidate.action in ("duel_clear", "duel_steal"))
                    or (protect and {previous.action, candidate.action} == {"defensive_clear", "duel_steal"}))
        # A cleared goal sector can look wide for one exposure when the
        # challenger drops out. A large change in power counts even if the
        # directions of the two kicks are almost identical.
        resuming_shot = (continuing and candidate.action == "duel_shot"
                         and ball.x < pitch.x - pitch.goalAreaLength)
        upgrade = (outlet and (candidate.receiver or (
            candidate.action == "duel_shot" and candidate.rating < math.radians(12.)
        ))) or ((outlet or defensive) and resuming_shot)
        max_shift = .20 if outlet or covered and reopening else .14
        if (not contested or not (reopening or redirect or upgrade)
                or not 0 <= now - self.updatedAt <= (.32 if continuing else .20)
                or _utils_team_play.distance(ball, self.ball) > (.26 if continuing else max_shift)):
            self.exitSince = -1.
            return candidate


        proposed = _utils_play_ball_geometry.bearing(ball, candidate.target)
        speed = _robocup_common_ball_speed.nativeSpeedForLength
        requested = speed(candidate.length, candidate.strong)
        if reopening:
            # Stop immediately on obstruction. A reopening after blocking
            # needs confirmation; the first available clearance does not.
            held = duelBlock(ball, pitch)
            delay = .06
            # If even a small heading error hits a body, wait for one
            # more stable observation than for a wide defensive exit.
            if candidate.action == "duel_steal" or any(
                duelLane(ball, proposed + delta, pitch, bodies) < 1.05
                for delta in (-math.radians(5.), math.radians(5.))
            ):
                delay = .10
        else:
            heading = _utils_play_ball_geometry.bearing(self.ball, previous.target)
            turn = _utils_team_play.angle(proposed - heading)
            # A runner turning away from the touchline may see a route
            # along it for just one frame. Before reversing the setup,
            # try the infield normal within the existing lateral sector.
            # This is a new ray: check its full path and arrival below.
            max_turn = math.radians(105.)
            inward = -math.copysign(math.pi / 2, ball.y)
            if (not protect and robot is not None and abs(ball.y) > pitch.y - .65
                    and .65 < _utils_team_play.distance(robot, ball) < 1.5
                    and previous.action == candidate.action == "duel_clear" and previous.length > .5
                    and abs(heading - inward) <= math.radians(15.) and abs(turn) > math.radians(45.)):
                heading = inward
                max_turn = math.radians(145.)
            small_change = (redirect and previous.action == candidate.action and abs(turn) < math.radians(15)
                            and abs(speed(previous.length, previous.strong) - requested) < .45)
            held = None if small_change else self.checkedExit(
                ball, yaw, pitch, bodies, corrected, decay, robot, protect,
                heading=heading, max_turn=max_turn,
            )
            if (held is None and continuing and not small_change and (defensive or (not protect and outlet))
                    and not previous.forwardSteal and previous.length > .5
                    and (redirect or resuming_shot)):
                # A closing opponent can invalidate the exact ray without
                # invalidating the kick. Search the same +/-10 degree arc
                # as Zweikampf before swapping sides or changing power.
                step = math.copysign(math.radians(10.) / 3., turn)
                for delta in (step, -step, 2*step, -2*step, 3*step, -3*step):
                    held = self.checkedExit(
                        ball, yaw, pitch, bodies, corrected, decay, robot, protect,
                        heading=_utils_team_play.angle(heading + delta),
                    )
                    if held is not None:
                        break
            if held is None:
                self.exitSince = -1.
                return candidate
            delay = .10 if duelPriority(previous) < duelPriority(candidate) else .12
            if resuming_shot:
                delay = .06

        # Compare with the first proposal, not the previous tick: otherwise
        # a rotating sequence or two opposite clears (both receiver 0) can
        # inherit each other's confirmation time. Keep kicking down the
        # checked lane while a replacement is still uncertain.
        if (self.exitSince < 0 or now < self.exitSince or self.exitReceiver != candidate.receiver
                or self.exitAction != candidate.action
                or abs(_utils_team_play.angle(proposed - self.exitHeading)) > math.radians(20)
                or abs(requested - self.exitSpeed) >= .45):
            self.exitSince, self.exitPercept = now, percept
            self.exitReceiver = candidate.receiver
            self.exitAction, self.exitHeading, self.exitSpeed = candidate.action, proposed, requested
        if now - self.exitSince < delay or percept <= self.exitPercept:
            return held
        self.exitSince = -1.
        return candidate

    def update(self, next_, nextReceiver, currentBall, now, receiverUsable, shotLaneClear=False,
               *, allowClearGrace=True, checkedFallback=None, nearBall=False):
        next_ = copy_value(next_)
        currentBall = copy_value(currentBall)
        nextPriority = duelPriority(next_)
        priority = duelPriority(self.kick)
        empty = nextPriority == TargetType.EMPTY
        hold = (.25 if priority == TargetType.STEAL else .20) if empty else .10
        if next_.rating >= 0.0 and not empty:
            self.emptySince = -1.0
        elif self.emptySince < 0.0 or now < self.emptySince:
            self.emptySince, self.emptyBall = now, copy_value(currentBall)
        # Like robocup_demo, keep the issued kick for one support transfer.
        # Never re-anchor it to the current ball/time on a provisional hold.
        clearance = nextPriority in (TargetType.CLEAR, TargetType.STEAL)
        marginal = nextPriority == TargetType.SHOT and (currentBall.x < 0. or next_.rating < math.radians(4.))
        if (nearBall and checkedFallback is not None and self.exitSince < 0. and not next_.forwardSteal
                and (clearance or marginal)
                and 0. <= now - self.updatedAt < .18 and _utils_team_play.distance(self.ball, currentBall) < .18):
            return checkedFallback
        if priority < nextPriority and 0. <= now - self.updatedAt < hold:
            # Only an actual selection advances updatedAt. Replaying a
            # checked request must never renew the no-candidate deadline.
            if checkedFallback is not None and (empty or priority == TargetType.STEAL and clearance):
                return checkedFallback
            if priority == TargetType.SHOT and shotLaneClear:
                return copy_value(self.kick)
            if ((priority == TargetType.PASS and receiverUsable)
                    or (allowClearGrace and self.kick.action in ("duel_clear", "duel_steal", "duel_dribble_shot"))):
                retained = copy_value(self.kick)
                retained.target = _utils_play_ball_geometry.polar(
                    currentBall, self.kick.length, _utils_play_ball_geometry.bearing(self.ball, self.kick.target),
                )
                return retained
        if not next_.forwardSteal:
            self.forwardSince = -1.
        elif not self.kick.forwardSteal or not 0. <= now - self.updatedAt <= .2:
            self.forwardSince = now
        self.kick = copy_value(next_)
        self.receiver = nextReceiver
        self.ball = copy_value(currentBall)
        # A checked correction is the new reference direction, but it
        # must not renew its own deadline while awaiting confirmation.
        if self.exitSince < 0.:
            self.updatedAt = now
        return copy_value(self.kick)

    def forcedDribble(self, now):
        return bool(
            self.emptySince >= 0.0
            and now - self.emptySince >= 2.0
            and (now - self.emptySince < 5.0)
        )


DuelPose_update = DuelPose.update
DuelPose_forcedDribble = DuelPose.forcedDribble


def duelBlock(ball, f):
    ball = copy_value(ball)
    f = copy_value(f)
    direction = _utils_play_ball_geometry.bearing(
        _utils_team_play.Point(-f.x, 0.0), ball
    )
    return _utils_play_ball_types.Kick(
        _utils_play_ball_geometry.polar(ball, -0.3, direction),
        0.0,
        -1.0,
        False,
        "duel_block",
    )


def protectOwnEnd(ball, f, keeper, contested, *, clearing=False):
    # Near our penalty area, weigh the next touch before the far goal.
    # Don't apply this override to an unpressured field player building up.
    boundary = -f.x + max(f.penaltyLength + 0.65, 0.53 * f.x)
    return (keeper or contested) and ball.x < boundary + (.25 if clearing else 0.)


def safeDefensiveRay(ball, heading, f, *, allowInfield=False):
    """Prefer the near side. A diagonal fallback must pass outside our box."""
    dx, dy = math.cos(heading), math.sin(heading)
    if dx <= .12 or toBoundary(ball, heading, f, .12) <= .9:
        return False
    if ball.y * dy >= 0.:
        return True
    # The endpoint may be upfield even if the ball cuts across our box
    # on the way there. Check where it passes the front of the box.
    toBoxEdge = -f.x + f.penaltyLength - ball.x
    outside = abs(ball.y) >= f.penaltyHalfWidth
    if outside and toBoxEdge > 0. and abs(ball.y) - toBoxEdge * abs(dy) / dx < f.penaltyHalfWidth + BALL_RADIUS:
        return False
    return abs(ball.y) < .28 or abs(dy) < .28 or (allowInfield and (toBoxEdge <= 0. or outside))


def defensiveClear(ball, yaw, f, obstacles, previousHeading, underPressure,
                   rolloutDecay=_robocup_common_ball_speed.nativeBallDeceleration, opponentDistance=math.inf,
                   *, continuingRobot=None, duelRobot=None, quick=False):
    best = None
    bestRank = (False, False, False, -math.inf)
    urgency = 1.0 - _utils_play_ball_geometry.scale(opponentDistance, 0.85, 1.65)
    decay = max(0.05, rolloutDecay)
    # A receiver facing infield from the wing can escape diagonally.
    # The ray must still miss the entire penalty area on its way upfield.
    infield = (quick and abs(ball.y) > f.penaltyHalfWidth
               and (abs(yaw) > math.pi / 2 or previousHeading * ball.y < 0.))
    degrees = -84.0
    while degrees <= 84.0:
        heading = degrees * _utils_play_ball_types.degree
        if not safeDefensiveRay(ball, heading, f, allowInfield=infield):
            degrees += 3.0
            continue
        turn = abs(_utils_team_play.angle(heading - yaw))
        # Prefer a small turn, but don't switch from kick to walk and
        # back at 105 degrees. Zweikampf keeps a larger rotation as a
        # last resort if the setup is reachable and the ray stays open.
        needsTurn = underPressure and turn > math.radians(105)
        if needsTurn:
            if duelRobot is not None:
                limit = 170. + 10. * _utils_play_ball_geometry.scale(opponentDistance, .1, .8)
                if turn > math.radians(limit) or _setupBlocked(duelRobot, ball, heading, obstacles):
                    degrees += 3.
                    continue
            elif opponentDistance < 1.65:
                degrees += 3.
                continue
        lane = duelLane(ball, heading, f, obstacles)
        if lane < 1.05:
            degrees += 3.0
            continue
        lateral = math.sin(heading)
        sideRoom = math.inf if abs(lateral) < 1e-6 else max(0.0, (math.copysign(f.y, lateral) - ball.y) / lateral - 0.35)
        controlled = clamp(math.sqrt(decay * sideRoom), 1.20, 2.35)
        speed = controlled + urgency * (2.35 - controlled)
        if quick:
            # Urgency may raise power, but a short turn towards the line
            # still needs room for the ball to stop after the first touch.
            speed = min(speed, math.sqrt(2. * decay * sideRoom))
        travel = min(3.2, lane - 0.2, speed * speed / (2 * decay))
        target = _utils_play_ball_geometry.polar(ball, travel, heading)
        score = (
            0.36 * min(lane, 4.0)
            + 0.24 * abs(math.sin(heading))
            + 0.08 * math.cos(heading)
            - (0.9 if underPressure and (duelRobot is not None or not needsTurn) else 0.35) * turn
            + (
                0.22
                * (
                    1.0
                    - _utils_play_ball_geometry.scale(
                        abs(_utils_team_play.angle(heading - previousHeading)),
                        0.0,
                        24.0 * _utils_play_ball_types.degree,
                    )
                )
                if math.isfinite(previousHeading)
                else 0.0
            )
        )
        length = _robocup_common_ball_speed.lengthForArrival(
            0.0, speed, _robocup_common_ball_speed.nativeBallDeceleration
        )
        # A geometrically open ray can still be cut off in the first metre.
        # Use the requested speed, not the (shorter) clipped aiming distance.
        # Only discount the route: keep an emergency exit if all are contested.
        risk = (clearanceExitRisk(ball, heading, length, decay, obstacles)
                if opponentDistance < 1.35 else 0.)
        if needsTurn and duelRobot is not None and risk >= .75:
            degrees += 3.
            continue
        # At contact, prefer a reachable correction inside Zweikampf's
        # previous-direction sector over changing feet for a longer lane.
        nearby = (continuingRobot is not None and math.isfinite(previousHeading)
                  and abs(_utils_team_play.angle(heading - previousHeading)) <= math.radians(20.)
                  and risk < .50 and not _setupBlocked(continuingRobot, ball, heading, obstacles))
        # When every ray requires a large turn, prefer the nearest
        # open shoulder over rotating almost 180 degrees for more power.
        if quick:
            # The first metre is the urgent part of a close clearance. A
            # longer roll is of little value if we must turn away from it.
            aligned = turn <= math.radians(65.) and risk < .50
            rank = (not needsTurn, aligned, nearby,
                    score - .60 * (2.35 - speed) - risk - .75 * turn)
        elif needsTurn and duelRobot is not None:
            rank = (False, nearby, False, -turn - risk)
        else:
            rank = (not needsTurn, nearby, score >= 0, score - 1.8 * (2.35 - speed) - risk)
        if rank > bestRank:
            best = _utils_play_ball_types.Kick(
                copy_value(target),
                length,
                score,
                False,
                "defensive_clear",
                True,
            )
            bestRank = rank
        degrees += 3.0
    # Negative utility from rotation is not the "no legal ray" sentinel.
    # Keep the lane, boundary and opponent-arrival gates above intact.
    if best is None:
        return duelBlock(ball, f)
    best.rating = max(0., best.rating)
    return best


def duelShot(ball, f, obstacles, dribble, previous=None, *, physical=False, duel_range=None,
             adopted_goal=None, studio=False, max_range=math.inf):
    ball = copy_value(ball)
    f = copy_value(f)
    dribble = copy_value(dribble)
    # Zweikampf clips its working ball 10 mm inside the field. A ball
    # straddling the paint is still live. Clip only for the sector search;
    # check the actual ray below and leave ball-out decisions to the referee.
    origin = ball
    if physical and abs(ball.x) < f.x and abs(ball.y) < f.y + BALL_RADIUS + .5 * f.lineWidth:
        origin = _utils_play_ball_geometry.clip(ball, f, .01)
    if not _utils_play_ball_geometry.inside(origin, f):
        return _utils_play_ball_types.Kick()
    oldGoal = (
        previous.kick.target if previous and previous.kick.action == "duel_shot" else None
    )
    previousHeading = (
        _utils_play_ball_geometry.bearing(previous.ball, deref(oldGoal))
        if oldGoal
        else 0.0
    )
    keep_heading = (physical and oldGoal is not None and origin == ball
                    and _utils_team_play.distance(previous.ball, ball) < .25)
    goal = _utils_play_ball_shot.shot(origin, f, obstacles, True, oldGoal or adopted_goal, False, True,
                                      physical=physical, studio=studio, duel_range=duel_range,
                                      issued_heading=previousHeading if keep_heading else None)
    if goal.rating < 0.0:
        return _utils_play_ball_types.Kick()
    direction = _utils_play_ball_geometry.bearing(ball, goal.target)
    if physical and not clearGoalRay(ball, direction, f, obstacles):
        return _utils_play_ball_types.Kick()
    range_ = _utils_team_play.distance(ball, goal.target)
    margin = (
        0.5
        * (
            1.0
            - _utils_play_ball_geometry.scale(
                abs(_utils_team_play.angle(direction - previousHeading)),
                0.0,
                20.0 * _utils_play_ball_types.degree,
            )
        )
        if oldGoal
        else 0.0
    )
    # shot() checks the post angles and projects its target far enough
    # past the goal line for the whole ball to cross. Unlike a clearance,
    # this ray can travel through the goal mouth. A fixed allowance on the
    # ordinary boundary clips oblique shots and can hide a real blocker.
    if not physical and distanceBeforeBlocker(ball, direction, range_, obstacles) < range_:
        return _utils_play_ball_types.Kick()
    reach = min(max_range, _robocup_common_ball_speed.maximum + margin)
    if range_ <= reach:
        return copy_value(goal)
    dribbleAngle = _utils_play_ball_geometry.bearing(ball, dribble)
    if (
        range_ < reach + 1.0
        and abs(dribbleAngle) < 45.0 * _utils_play_ball_types.degree
    ):
        return _utils_play_ball_types.Kick(
            _utils_play_ball_geometry.polar(ball, 1.0, dribbleAngle),
            0.75,
            0.0,
            False,
            "duel_dribble_shot",
            True,
        )
    return _utils_play_ball_types.Kick()


_DUEL_LENGTHS = tuple(.5 + 19.5 * i / 38. for i in range(39))


def duelKick(
    ball,
    robot,
    yaw,
    f,
    obstacles,
    dribble,
    receiver,
    previous=None,
    lineup=(),
    safeOutlets=None,
    protect=False,
    rolloutDecay=_robocup_common_ball_speed.nativeBallDeceleration,
    opponentDistance=math.inf,
    *,
    pressed=False,
    rawObstacles=(),
    physical=False,
    studio=False,
    first_touch=False,
    close_duel=False,
    quick_clear=False,
    free_touch=False,
    contest_touch=False,
    defensive_turn=False,
    allow_shot=True,
    max_shot_range=None,
    departing=False,
    settled=False,
    executing_goal=False,
    clear_heading=None,
    adopted_goal=None,
    touch_cost=None,
    initial_release=False,
    prefer_goal=False,
):
    ball = copy_value(ball)
    robot = copy_value(robot)
    f = copy_value(f)
    dribble = copy_value(dribble)
    requested = receiver.id_ if receiver else 0
    standalone = [deref(receiver)] if receiver and not lineup else []
    empty = []
    mates = empty if safeOutlets is not None else standalone if not lineup else lineup
    previousHeading = (
        _utils_play_ball_geometry.bearing(previous.ball, previous.kick.target)
        if previous and duelPriority(previous.kick) != TargetType.EMPTY
        else float("nan")
    )
    # A free goal sector on the far side of the robot can still lose the
    # first touch. Test the nearest fresh challenger, not a teammate or post.
    ballRange = _utils_team_play.distance(robot, ball)
    approach = _utils_play_ball_geometry.bearing(robot, ball) if ballRange > .20 else yaw
    rival = None
    if physical and (first_touch or close_duel or free_touch or pressed):
        rival = min((o for o in rawObstacles if not o.static and not o.teammate and not o.own_shirt
                     and 0. <= o.age <= .20), key=lambda o: _utils_team_play.distance(o.position, ball),
                    default=None)
    challenger = rival is not None and _utils_team_play.distance(rival.position, ball) < 1.35
    steals = ()
    # Avoid a side steal for a marginal change of torso rotation when
    # the forward steal is already lined up. Still test both shoulders.
    sideTurn = 80. if previous and previous.kick.forwardSteal else 70.
    if (challenger and pressed and not protect and not requested and ballRange < 1.5
            and not (previous and previous.kick.action == "duel_shot" and opponentDistance > .5
                     and abs(_utils_team_play.angle(previousHeading - yaw)) <= math.radians(95.))
            and _reachGap(ball, ballRange, rival) < .45 and abs(yaw) > math.radians(sideTurn)
            and abs(approach) > math.radians(45) and ball.x > -.5 * f.x):
        steals = tuple(math.radians(a) for a in (-95, -90, -88, 88, 90, 95))
    race = (challenger and pressed and first_touch and not protect and not requested
            and opponentDistance < min(1.35, ballRange + .30))
    # Reaching the ball does not end the race. A running VisualKick can
    # still be circling the ball when an opponent steps into its lane.
    contact = challenger and close_duel and opponentDistance < .90
    rushed = studio and contact and ballRange < .8 and opponentDistance < .75

    # Only the adopted, contested last step supplies a time comparison.
    # Preserve Zweikampf's class ordering on approach and for addressed passes.
    def quickest(best, alternative):
        if alternative is None or alternative is best or not touch_cost or best.receiver:
            return best
        a = _utils_play_ball_geometry.bearing(ball, best.target)
        b = _utils_play_ball_geometry.bearing(ball, alternative.target)
        return alternative if touch_cost(alternative, b) + .02 < touch_cost(best, a) else best

    deferred_goal = None
    narrow_goal = None
    if not protect and allow_shot:
        # Project the nearest obstacle on acquisition (Zweikampf's
        # calcObstacleInSector). A projection must not interrupt a shot
        # when the current measured ray is still open.
        shooting = adopted_goal is not None or (previous and previous.kick.action == "duel_shot")
        project = physical and not shooting and math.isfinite(opponentDistance)
        if max_shot_range is None:
            max_shot_range = _robocup_common_ball_speed.shot_range(rolloutDecay)
        goal = duelShot(ball, f, obstacles, dribble, previous, physical=physical, studio=studio,
                        duel_range=ballRange if project else None, adopted_goal=adopted_goal,
                        max_range=max_shot_range)
        if goal.rating >= 0. and departing:
            # Keep the goal as a last resort. A rolling ball can reveal a
            # brief gap while we are still chasing the previous clearance.
            deferred_goal = goal
        elif goal.rating >= 0.:
            direction = _utils_play_ball_geometry.bearing(ball, goal.target)
            turn = abs(_utils_team_play.angle(direction - yaw))
            # Demo duelKick: take a good open goal before searching for
            # a shoulder release. Never acquire a shot across a body or
            # replace an addressed pass or a kick already in its swing.
            if (prefer_goal and not requested and goal.action == "duel_shot" and goal.rating >= math.radians(4.)
                    and (ball.x >= 0. or turn <= math.pi/2)
                    and turn <= math.radians(120. if shooting else 90.)
                    and clearGoalRay(ball, direction, f, rawObstacles)):
                return goal
            exiting = ((pressed or contest_touch and ballRange > .50 and opponentDistance < 1.35) and previous
                       and TargetType.STEAL <= duelPriority(previous.kick) <= TargetType.CLEAR)
            screened = exiting and any(
                not o.static and not o.teammate and not o.own_shirt and o.age <= .30
                and o.position.x > ball.x and _utils_team_play.distance(ball, o.position) < 1.35
                and _utils_play_ball_geometry.edgeDistance(ball, goal.target, o.position) < .5*o.width + .36
                for o in obstacles
            )
            # WalkingEngine's active ball network can finish a lined-up
            # strike even when the torso rotates through the approach
            # limit. Do not acquire a new behind-the-body shot this way.
            lined_up = (executing_goal and shooting and math.isfinite(previousHeading) and opponentDistance >= .30
                        and abs(_utils_team_play.angle(direction - previousHeading)) < math.radians(15.)
                        and clearGoalRay(ball, direction, f, rawObstacles))
            limit = 120. if lined_up else 105. if shooting else 85.
            wrong_way = physical and pressed and ball.x < 0. and turn > math.radians(limit)
            if (studio and contact and not shooting and not screened and not wrong_way
                    and goal.rating < math.radians(4.) and ball.x < f.x - f.goalAreaLength):
                # A narrow gap can disappear during setup. Prefer an
                # executable steal, keeping the shot if both sides fail.
                narrow_goal = goal
            elif not screened and not wrong_way:
                taking_side = previous and previous.kick.action == "duel_steal"
                # A challenge can arrive *after* the approach was adopted.
                # Compare a shorter turn without waiting for another kick start.
                large_turn = turn > math.radians(65. if taking_side or rushed else 95.)
                if (lined_up and turn <= math.radians(limit) or not (race or steals or rushed)
                        or ball.x >= f.x - f.goalAreaLength
                        or not (large_turn or (steals and turn > math.radians(45.)
                                               and _setupBlocked(robot, ball, direction, rawObstacles)))):
                    if (touch_cost and contact and not requested and not lined_up
                            and goal.action == "duel_shot" and turn > math.radians(45.)):
                        outlet = _shortExit(ball, robot, yaw, approach, f, obstacles, rawObstacles,
                                            rolloutDecay, previousHeading, goal, first_touch=True, steals=steals)
                        return quickest(goal, outlet)
                    return goal
                outlet = _shortExit(ball, robot, yaw, approach, f, obstacles, rawObstacles,
                                    rolloutDecay, previousHeading, goal, first_touch=True, steals=steals,
                                    only_steals=not ((race or rushed) and large_turn))
                # A U-turn into a close challenge with less than the 5°
                # shot buffer on either side needs a reachable setup first.
                if (outlet is not goal or not steals or turn <= math.radians(135.)
                        or goal.rating >= math.radians(10.) or opponentDistance >= .60):
                    return outlet
                deferred_goal = goal
    # A foot-to-foot challenge is a separate kick class, not a fallback
    # after scoring long clearances. Its geometry does not depend on a
    # single frame of estimated ball velocity.
    forward = None
    if physical and contest_touch and not steals and (deferred_goal is None or departing):
        forward = forwardSteal(ball, robot, yaw, f, obstacles, previous, protect, settled=settled)
        if forward is not None and not (studio and protect):
            # A departing ball can expose a forward pocket behind a
            # previously obstructing player. Do not cross the ball again
            # if the current side still wins the race to that outlet.
            if (departing and previous and previous.kick.action == "duel_steal"
                    and not previous.kick.forwardSteal and opponentDistance > .75
                    and _utils_team_play.distance(previous.ball, ball) < .25):
                side = previous.checkedExit(ball, yaw, f, rawObstacles, obstacles, rolloutDecay, robot, protect)
                if side is not None:
                    return side
            # The converted heading is not the V-shaped foot path.
            # Do not rank a side step ahead of a verified front pocket
            # on the basis of that heading alone.
            return forward
    if physical and contest_touch and not protect:
        steal = duelSteal(ball, robot, yaw, f, obstacles, previousHeading, rolloutDecay, opponentDistance,
                          continuing=(previous and previous.kick.action == "duel_steal"
                                      and _utils_team_play.distance(previous.ball, ball) < .35))
        if steal is not None:
            return steal
    if narrow_goal is not None:
        return narrow_goal
    if safeOutlets is not None:
        safeOutlets = tuple(safeOutlets)
    searchField = not protect
    if protect:
        if clear_heading is not None:
            previousHeading = clear_heading
        best = defensiveClear(ball, yaw, f, obstacles, previousHeading, True, rolloutDecay, opponentDistance,
                              continuingRobot=robot if clear_heading is not None else None,
                              duelRobot=robot if defensive_turn else None, quick=studio and quick_clear)
        # The converted V-kick points almost through the challenger. In
        # our end, prefer a clear route unless the tackle saves a turn.
        if forward is not None:
            turn = abs(_utils_team_play.angle(_utils_play_ball_geometry.bearing(ball, best.target) - yaw))
            tackle = abs(_utils_team_play.angle(_utils_play_ball_geometry.bearing(ball, forward.target) - yaw))
            if best.rating < 0. or (turn > math.radians(65.) and tackle + math.radians(20.) < turn):
                return forward
        if contact and (best.rating < 0. or abs(_utils_team_play.angle(
                _utils_play_ball_geometry.bearing(ball, best.target) - yaw)) > math.radians(65. if rushed else 85.)):
            outlet = _shortExit(ball, robot, yaw, approach, f, obstacles, rawObstacles,
                                rolloutDecay, previousHeading, best, defensive=True)
            best = quickest(best, outlet) if touch_cost and best.rating >= 0. else outlet
        # The narrow defensive fan is a preference, not Zweikampf's
        # no-kick condition. Try its full angle/range table before blocking.
        searchField = physical and defensive_turn and best.rating < 0.
        if not searchField and not safeOutlets:
            return best
    minLength = duelMinLength(ball, f)
    directions = [
        yaw,
        0.0,
        yaw + 90.0 * _utils_play_ball_types.degree,
        yaw - 90.0 * _utils_play_ball_types.degree,
    ]
    center = (
        previousHeading
        if math.isfinite(previousHeading)
        else (
            _utils_play_ball_geometry.bearing(ball, receiver.position)
            if receiver
            else _utils_play_ball_geometry.bearing(
                ball, _utils_team_play.Point(f.x, 0.0)
            )
        )
    )
    directions.append(center)
    i = divide(10.0 * _utils_play_ball_types.degree, 3.0)
    while i < 10.0 * _utils_play_ball_types.degree:
        directions.extend((center + i, center - i))
        i += divide(10.0 * _utils_play_ball_types.degree, 3.0)
    i = 0
    while i < 5:
        directions.extend(
            [
                center + (10.0 + 34.0 * i) * _utils_play_ball_types.degree,
                center - (10.0 + 34.0 * i) * _utils_play_ball_types.degree,
            ],
        )
        i += 1
    if receiver:
        passAngle = _utils_play_ball_geometry.bearing(ball, receiver.position)
        directions.append(passAngle)
        i = divide(10.0 * _utils_play_ball_types.degree, 3.0)
        while i < 10.0 * _utils_play_ball_types.degree:
            directions.extend((passAngle + i, passAngle - i))
            i += divide(10.0 * _utils_play_ball_types.degree, 3.0)
    else:
        clippedBall = _utils_team_play.Point(max(ball.x, -0.5 * f.x - 0.5), ball.y)
        for mate in mates:
            if (
                mate.id_ > 0
                and mate.position.x >= -0.5 * f.x - 0.5
                and (mate.position.x >= clippedBall.x - 1.3)
                and (_utils_team_play.distance(mate.position, clippedBall) > 0.5)
            ):
                endpoint = _utils_team_play.Point(
                    max(clippedBall.x + 0.3, mate.position.x + 0.3), mate.position.y
                )
                if (
                    _utils_team_play.distance(endpoint, clippedBall)
                    - _utils_team_play.distance(endpoint, mate.position)
                    >= 0.5
                ):
                    directions.append(_utils_play_ball_geometry.bearing(ball, endpoint))
    closest = float("inf")
    blocked = []
    for obstacle in obstacles:
        gap = _utils_team_play.distance(ball, obstacle.position)
        closest = min(closest, gap)
        if (pressed and not obstacle.static and not obstacle.teammate and not obstacle.own_shirt
                and obstacle.age <= .15 and BALL_RADIUS < gap <= .5 * obstacle.width + BALL_RADIUS):
            # Inside the inflated footprint the sector boundary can
            # disappear. Try the two outward tangents with 3° of slack.
            bearing = _utils_play_ball_geometry.bearing(ball, obstacle.position)
            directions.extend((bearing - math.radians(93.), bearing + math.radians(93.)))
        _utils_play_ball_geometry.addSector(
            blocked, ball, obstacle.position, obstacle.width + 2 * BALL_RADIUS, 0.0,
            includeOverlap=physical, duelSector=obstacle.duelSector,
        )
    for a, b in _utils_play_ball_geometry.freeSectors(
        identity(blocked),
        -180.0 * _utils_play_ball_types.degree,
        180.0 * _utils_play_ball_types.degree,
    ):
        margin = min(3.0 * _utils_play_ball_types.degree, 0.25 * (b - a))
        directions.extend(
            [
                a + 0.01 * _utils_play_ball_types.degree,
                b - 0.01 * _utils_play_ball_types.degree,
                a + margin,
                b - margin,
            ],
        )
    maxRotation = (
        170.0 + 10.0 * _utils_play_ball_geometry.scale(closest, 0.1, 0.8)
    ) * _utils_play_ball_types.degree
    if searchField:
        best = _utils_play_ball_types.Kick()
        bestScore = float("inf")
        field = DuelField(ball, robot, f, obstacles, mates, requested)
        lengths = [r for r in _DUEL_LENGTHS if r >= minLength]
        # Zweikampf rewards the same kick and a similar angle. On K1
        # several different powers share one dynamic kick type. Score
        # continuity in native speed, after checking each reachable range.
        repeat = (physical and previous and previous.kick.action == "duel_clear" and ballRange < 1.5
                  and not protect and previous.kick.length > .5
                  and not any(o.static and _utils_team_play.distance(ball, o.position) < .85 for o in rawObstacles)
                  and _utils_team_play.distance(previous.ball, ball) < .35)
        speed = _robocup_common_ball_speed.nativeSpeedForLength
        previousSpeed = speed(previous.kick.length) if repeat else None
        receiver_angle = _utils_play_ball_geometry.bearing(ball, receiver.position) if receiver else None
        # Repeated directions (e.g. yaw and straight) have identical scores.
        for heading in dict.fromkeys(map(_utils_team_play.angle, directions)):
            if protect and not safeDefensiveRay(ball, heading, f, allowInfield=True):
                continue
            rotation = abs(_utils_team_play.angle(heading - yaw))
            passAngle = (receiver_angle is not None and
                         abs(_utils_team_play.angle(heading - receiver_angle)) <= 20. * _utils_play_ball_types.degree)
            tooMuchRotation = bool(rotation > maxRotation)
            if tooMuchRotation and (not passAngle):
                continue
            boundary = toBoundary(ball, heading, f)
            if boundary - 1. < minLength:
                continue
            lane = distanceBeforeBlocker(ball, heading, boundary, obstacles)
            rangeLimit = min(lane, boundary - 1.)
            localScore = float("inf")
            length = 0.0
            endpoint = _utils_team_play.Point()
            mate = 0
            dx, dy = math.cos(heading), math.sin(heading)
            similar = repeat and abs(_utils_team_play.angle(heading - previousHeading)) <= math.radians(30.)
            for range_ in lengths:
                if range_ > rangeLimit:
                    break
                end = _utils_team_play.Point(ball.x + range_ * dx, ball.y + range_ * dy)
                if not duelEndpoint(ball, end, f):
                    continue
                bonus = .20 * max(0., 1. - abs(speed(range_) - previousSpeed) / .6) if similar else 0.
                rating = field.rate(end, localScore + bonus)
                if rating is not None and not rating.teammate and bonus:
                    rating.value -= bonus
                if rating is not None and rating.value < localScore:
                    localScore = rating.value
                    endpoint = end
                    mate = rating.teammate
                    length = range_
            if length <= 0.0 or (tooMuchRotation and (not mate)):
                continue
            if mate:
                action = "duel_pass" if mate == requested else "duel_outlet"
            else:
                action = "defensive_clear" if protect else "duel_clear"
            original_length = length
            if endpoint.x < 0.0 and endpoint.x < ball.x:
                # A nearly lateral escape crossing 90 degrees by a few
                # degrees must not suddenly become a 0.5 m tap. Require
                # the whole nominal route to stay well above our box.
                lateral = (pressed and endpoint.x >= ball.x - .60
                           and endpoint.x > -f.x + f.penaltyLength + .25
                           and distanceBeforeBlocker(ball, heading, length, rawObstacles) >= length)
                if not mate and not lateral:
                    if physical and ballRange < .85 and closest < 1.35 and (
                            dx < -.25 or rotation > math.radians(110)):
                        continue
                    length = 0.5
                    endpoint = _utils_play_ball_geometry.polar(ball, length, heading)
                    if physical:
                        # A half-metre tap cannot inherit the utility or
                        # receiver of the long-range endpoint it replaced.
                        if not duelEndpoint(ball, endpoint, f):
                            continue
                        localScore = duelFieldRating(ball, endpoint, robot, f, obstacles, (), 0).value
                        # A backwards minimum tap is a last resort. It
                        # must not beat a useful infield clearance just
                        # because the discarded long kick had a small turn.
                        if ballRange >= .85 and closest < 1.65 and dx < -.25:
                            localScore += 1.
                    elif pressed:
                        localScore += .4
                localScore += .2
            localScore += .2 * _utils_play_ball_geometry.scale(
                length if physical else original_length, lane - 1.5, lane
            )
            localScore += duelTurnCost(rotation, ballRange, closest, mate != 0)
            if tooMuchRotation:
                localScore += .3 * (rotation - maxRotation) / maxRotation * (.3 if mate else 1.)
            if not mate and closest < 1.35:
                localScore += clearanceExitRisk(ball, heading, length, rolloutDecay, obstacles)
            if physical and (pressed or protect) and not mate:
                # Arrival at the ball is not enough: an obstructed setup
                # forces the runner back to walk on the very next update.
                localScore += 1.0 * _setupBlocked(robot, ball, heading, rawObstacles)
                if abs(ball.y) > f.y - .50 and dx < 0.:
                    # A back pass along the line leaves the next touch
                    # trapped too. Prefer a reachable diagonal infield.
                    localScore += _utils_play_ball_geometry.scale(abs(endpoint.y), f.y - .85, f.y - .35)
                localScore += .23 * abs(_utils_team_play.angle(heading - approach))
                if (not protect and rotation > math.radians(105.) and ballRange < .90
                        and abs(ball.y) < f.y - .65):
                    localScore += (rotation - math.radians(105.)) * 1.5
                if (previous and previous.kick.action in ("duel_clear", "duel_steal")
                        and previous.kick.length > .5 and previous.kick.target.x >= previous.ball.x
                        and _utils_team_play.distance(previous.ball, ball) < .2):
                    # A nearby alternative on the same side costs less
                    # footwork than crossing the ball for a similar rating.
                    localScore += .30 * min(math.pi/2, abs(_utils_team_play.angle(heading - previousHeading)))
            next_ = _utils_play_ball_types.Kick(
                endpoint, length, 0.0, False, action, True, mate
            )
            if touch_cost and not mate:
                localScore += touch_cost(next_, heading)
            if previous and duelPriority(previous.kick) == duelPriority(next_):
                localScore -= duelContinuity(heading, previousHeading)
            if duelPriority(next_) < duelPriority(best) or (
                duelPriority(next_) == duelPriority(best) and localScore < bestScore
            ):
                best = next_
                bestScore = localScore
    if safeOutlets:
        # Rate the delivered point, not the rating map's raw range.
        passMates = standalone if not lineup else lineup
        outletScore = float("inf")
        for id_, plan in deref(safeOutlets):
            if not plan.valid() or not duelEndpoint(ball, plan.target, f):
                continue
            angle = _utils_play_ball_geometry.bearing(ball, plan.target)
            if protect and (
                not safeDefensiveRay(ball, angle, f)
                or abs(_utils_team_play.angle(angle - yaw))
                > 95.0 * _utils_play_ball_types.degree
            ):
                continue
            lane = duelLane(ball, angle, f, obstacles, id_)
            if physical:
                lane = min(lane, duelLane(ball, angle, f, rawObstacles, id_))
            if lane + 0.15 < plan.range_:
                continue
            rotation = abs(_utils_team_play.angle(angle - yaw))
            # The first metre needs time for the turn as well as the
            # delivery. Don't alternate between marginal receivers when
            # the opponent can reach the departure lane in one step.
            if pressed and (plan.exitMargin < .12 or rotation > math.radians(95.)
                            or abs(_utils_team_play.angle(angle - approach)) > math.pi/2):
                continue
            if rotation > maxRotation and id_ != requested:
                continue
            # Zweikampf labels a viable kick as a pass only when the
            # field rating attributes this endpoint to a teammate.
            # A deliverable ray alone must not outrank a clearance.
            potential = duelFieldRating(
                ball, plan.target, robot, f, obstacles, passMates, requested
            )
            # The release's range table is a kick input, not a measured
            # rollout. Use the corresponding length for its minimum.
            if potential.teammate != id_ or plan.length < minLength:
                continue
            score = (
                potential.value
                + 0.2 * _utils_play_ball_geometry.scale(plan.range_, lane - 1.5, lane)
                + 0.25 * (1.0 - plan.race)
                + duelTurnCost(rotation, ballRange, closest, True)
                - duelContinuity(angle, previousHeading)
            )
            if score < outletScore:
                best = _utils_play_ball_types.Kick(
                    copy_value(plan.target),
                    plan.length,
                    0.0,
                    False,
                    "duel_pass" if id_ == requested else "duel_outlet",
                    True,
                    id_,
                )
                outletScore = score
    # An uncommitted outlet can yield to the higher-priority steal only
    # if it saves a substantial turn. Never override an addressed pass.
    if (steals and free_touch and best.action == "duel_outlet"
            and abs(_utils_team_play.angle(_utils_play_ball_geometry.bearing(ball, best.target) - yaw))
            > math.radians(45.)):
        return _shortExit(ball, robot, yaw, approach, f, obstacles, rawObstacles,
                          rolloutDecay, previousHeading, best, first_touch=True, steals=steals, only_steals=True)
    if (race or contact or steals or initial_release) and best.action == "duel_clear" and best.rating >= 0.:
        heading = _utils_play_ball_geometry.bearing(ball, best.target)
        turn = abs(_utils_team_play.angle(heading - yaw))
        urgent = ((race or contact) and (turn > math.radians(65. if rushed else 95.)
                  or (contact and turn > math.radians(65.) and previous and previous.kick.action == "duel_steal")))
        # A recent foot occlusion may leave no eligible V-steal or new
        # shot. Before committing to a backwards clearance, compare a
        # shorter outlet against both measured and corrected obstacles.
        if initial_release and best.target.x < ball.x and turn > math.radians(60.) and not requested:
            urgent = True
        if urgent or (steals and (turn > math.radians(45.) or _setupBlocked(robot, ball, heading, rawObstacles))):
            best = _shortExit(ball, robot, yaw, approach, f, obstacles, rawObstacles,
                              rolloutDecay, previousHeading, best, first_touch=True, steals=steals,
                              only_steals=not urgent)
            if (best.action == "duel_clear" and turn > math.radians(135.)
                    and opponentDistance < .45 and ballRange > .75 and best.target.x < ball.x
                    and _setupBlocked(robot, ball, heading, rawObstacles)):
                # The only release is backwards and requires crossing the
                # challenger to reach the support foot. Contest goal-side.
                return duelBlock(ball, f)
    # The long-range table cannot represent a short steal below its
    # midfield minimum. Re-evaluate the old shoulder as a real candidate
    # before choosing a clearance back towards our own goal.
    if (physical and contest_touch and pressed and not protect and not requested
            and best.action == "duel_clear" and best.target.x < ball.x - .60
            and previous and previous.kick.action == "duel_steal"
            and _utils_team_play.distance(previous.ball, ball) < .35):
        steal = previous.checkedExit(ball, yaw, f, rawObstacles, obstacles, rolloutDecay, robot, False)
        if steal is not None:
            return steal
    # A single velocity spike during a tackle must not restore the long
    # midfield minimum and replace a legal outlet with a backwards tap.
    reverse = (best.action == "duel_clear" and best.target.x < ball.x and ballRange < 1.5
               and (best.length <= .5 or (best.target.x < ball.x - .60 and closest < 1.35
                                          and previous and previous.kick.action == "duel_steal")))
    if (physical and (pressed or reverse) and not protect and not best.receiver
            and best.action != "duel_steal" and (closest < .90 or steals or reverse)):
        best = _shortExit(ball, robot, yaw, approach, f, obstacles, rawObstacles,
                          rolloutDecay, previousHeading, best, steals=steals, only_steals=closest >= .90 and not reverse)
        if best.rating >= 0. and best.length <= .5 and best.target.x < ball.x:
            heading = _utils_play_ball_geometry.bearing(ball, best.target)
            if ((best.target.x < ball.x - .35 and abs(_utils_team_play.angle(yaw - approach)) > math.radians(60))
                    or (contact and _setupBlocked(robot, ball, heading, rawObstacles))):
                # Reposition instead of asking for a reverse tap that
                # requires stepping through the challenger's feet.
                return duelBlock(ball, f)
    if best.rating >= 0.:
        return copy_value(best)
    return deferred_goal if deferred_goal is not None else duelBlock(ball, f)
