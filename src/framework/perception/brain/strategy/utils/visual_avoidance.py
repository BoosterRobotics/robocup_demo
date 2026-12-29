"""Python implementation of utils/visual_avoidance. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from ...reference_perception.physics import BALL_RADIUS, field_details
from .._runtime import Record, clamp, copy_value, dataclass, divide, field, math
from . import team_play as _utils_team_play
from .play_ball import team_colors
from .play_ball.contact_step import studioEarlyContact


@dataclass
class Obstacle(Record):
    center: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    bodyRadius: float = 0.0
    padding: float = 0.0
    fallen: bool = False
    fixed: bool = False
    vx: float = 0.
    vy: float = 0.
    virtual: bool = False
    roughSetup: bool = False
    track_id: int = 0
    anonymous: bool = False
    observed: bool = False
    teammate: bool = False
    age: float = 0.


def avoidance_age(fallen):
    return 2.0 if fallen else .65


def body_padding(radius, fallen):
    # B-Human pathPlannerProvider: 850 mm for a fallen body, including
    # the walker's footprint. Keep at least 30 cm beyond a wide projection.
    return max(.30, .85 - radius) if fallen else .18


def track_velocity(track):
    """Only successive, recent sightings support velocity, regardless of shirt."""
    vx, vy = getattr(track, "velocity", (0., 0.))
    if (not track.fallen and not getattr(track, "post", False)
            and track.age <= .25 and getattr(track, "sightings", 0) >= 4
            and getattr(track, "confidence", 0.) >= 60.
            and .18 <= math.hypot(vx, vy) <= 1.65):
        return vx, vy
    return 0., 0.


def local_body(track, pose, *, ready=False):
    """One field-to-body conversion and lifetime for walking, intercepts and kicks."""
    if not 0. <= track.age <= avoidance_age(track.fallen):
        return None
    c, sn = math.cos(pose.theta), math.sin(pose.theta)
    dx, dy = track.x - pose.x, track.y - pose.y
    vx, vy = track_velocity(track)
    post = getattr(track, "post", False)
    guarded = track.fallen or getattr(track, "partial", False)
    wide = ready and not post
    return Obstacle(
        _utils_team_play.Point(c * dx + sn * dy, c * dy - sn * dx),
        max(.34, track.radius) if wide else track.radius,
        .36 if wide and not guarded else body_padding(track.radius, guarded),
        guarded, post, c * vx + sn * vy, c * vy - sn * vx,
        track_id=getattr(track, "track_id", 0),
        age=track.age,
        observed=(track.age <= .15 and getattr(track, "sightings", 0) >= 3
                  and getattr(track, "confidence", 0.) >= 60. and not getattr(track, "expected_misses", 0)),
    )


@dataclass(frozen=True)
class ApproachConstraint:
    kind: str
    x: float
    y: float
    radius: float
    clearance: float
    speed_limit: float
    waypoint_x: float
    waypoint_y: float
    guards: tuple[tuple[float, float, float], ...] = ()


def _hard_guard(o):
    return (o.fixed or o.fallen) and math.hypot(o.center.x, o.center.y) <= 3.0


def _studio_fallen_step(obstacles, body, ball, distance, side, pose, pitch):
    """Shorten an already safe detour while escaping a single inflated disk."""
    nearby = [o for o in obstacles if o is not body and math.hypot(o.center.x, o.center.y) <= 3.]
    if len(nearby) > 8 or any(o.fixed or o.fallen or o.virtual for o in nearby):
        return None
    p = body.center
    bearing = math.atan2(ball.y, ball.x)

    def safe(vx, vy):
        speed = math.hypot(vx, vy)
        # Increase separation even before MotionCore brakes the command.
        if p.x*vx + p.y*vy >= -.15 * speed * math.hypot(p.x, p.y):
            return False
        angle = math.atan2(vy, vx)
        scale = min(1., .22 / speed)
        return (_inside_pitch(pose, pitch, angle, .28) and clearance(nearby, angle) >= .28
                and all(math.isinf(collision_time(o, vx*scale, vy*scale)) for o in nearby))

    for shift in (.55, .70, .85, 1., 1.15, 1.30):
        angle = bearing + side * shift
        direction = _utils_team_play.Point(math.cos(angle), math.sin(angle))
        if _touchesSegment(ball, direction, .18, BALL_RADIUS + .1185 + .035):
            continue
        # With a large turn below 74 cm, MotionCore clips the radial
        # component of 1.45 * waypoint. Check both possible commands.
        vx, vy = 1.45*.18*direction.x, 1.45*.18*direction.y
        trim = max(0., 1.45*.18*math.cos(shift) - clamp(1.25*(distance-.50), -.23, .23))
        if safe(vx, vy) and safe(vx-trim*ball.x/distance, vy-trim*ball.y/distance):
            guards = tuple((o.center.x, o.center.y, o.bodyRadius + o.padding) for o in nearby)
            return .18*direction.x, .18*direction.y, guards
    return None


def constrain_approach(obstacles, ball, side, *, studio=False, pose=None, pitch=None):
    """Protect a fallen body or post even during a committed near-ball kick.

    Recheck MotionCore's actual tangent, not just the direction to the ball.
    An obstructed tangent cannot authorize an intercept or a soft detour.
    """
    if not obstacles:
        return side, None
    distance = math.hypot(ball.x, ball.y)
    hard = [o for o in obstacles if _hard_guard(o)]
    if not side and distance >= .08:
        # Never give a post the "opponent beyond the ball" duel exemption.
        unit = _utils_team_play.Point(ball.x/distance, ball.y/distance)
        if not any(_touchesSegment(o.center, unit, min(1.6, distance + .10),
                                   o.bodyRadius + o.padding) for o in hard):
            return side, None
        side = _detourSide(obstacles, math.atan2(ball.y, ball.x), distance)
    if not hard:
        return side, None
    hard.sort(key=lambda o: math.hypot(o.center.x, o.center.y) - o.bodyRadius - o.padding)
    closest = hard[0]
    guards = tuple((o.center.x, o.center.y, o.bodyRadius + o.padding) for o in hard[1:9])
    p = closest.center
    radius = closest.bodyRadius + closest.padding
    gap = math.hypot(p.x, p.y) - radius
    if distance < .08:
        # Both path planners omit a direction for a ball between our feet.
        # A kick is still unsafe if a body overlaps the support foot or ball.
        if gap > .08:
            return 0, None
        side = 2
    wx = wy = speed = 0.
    if side in (-1, 1) and distance >= .08:
        wx = .15 * ball.x - .68 * side * ball.y / distance
        wy = .15 * ball.y + .68 * side * ball.x / distance
        ray = clearance(obstacles, math.atan2(wy, wx))
        if ray < .28 or any(math.isfinite(collision_time(o, wx, wy, .45)) for o in hard):
            side, wx, wy = 2, 0., 0.
        else:
            speed = min(.65, .22 + .7 * max(0., gap), .85 * ray)
            if (studio and closest.fallen and gap < 0. and .35 < distance < .74
                    and ball.x > 0. and pose is not None and pitch is not None):
                step = _studio_fallen_step(obstacles, closest, ball, distance, side, pose, pitch)
                if step:
                    wx, wy, guards = step
    return side, ApproachConstraint("fallen" if closest.fallen else "post", p.x, p.y,
                                    radius, gap, speed, wx, wy, guards)


def _studio_setup_angle(near, ball, distance, kick_direction):
    """Only a confirmed rival in the actual step or kick setup starts a shortcut."""
    x = ball.x - .4 * math.cos(kick_direction)
    y = ball.y - .4 * math.sin(kick_direction)
    length = math.hypot(x, y)
    if not .08 < length <= 1.:
        return None
    target = _utils_team_play.Point(x / length, y / length)
    forward = _utils_team_play.Point(ball.x / distance, ball.y / distance)
    blocked = False
    for o in near:
        if o.vx or o.vy:
            return None
        if not (_blocksSetup(o, target, length, forward, distance, True)
                or _touchesSegment(o.center, forward, .27, o.bodyRadius)):
            continue
        if not o.roughSetup or o.anonymous or o.teammate:
            return None
        blocked = True
    return math.atan2(y, x) if blocked else None


def _studio_edge_offsets(guards, heading):
    """Edges of all overlapping forbidden arcs, relative to the ball ray."""
    for x, y, radius in guards:
        distance = math.hypot(x, y)
        if distance <= radius or distance >= .95 + radius:
            continue
        center = math.atan2(y, x) - heading
        # Leave one centimetre outside the inflated disk at the tangent.
        half = math.asin(min(1., (radius + .01) / distance))
        for offset in (center - half, center + half):
            yield _utils_team_play.angle(offset)


def _inside_pitch(pose, pitch, heading, length):
    x = pose.x + length * math.cos(pose.theta + heading)
    y = pose.y + length * math.sin(pose.theta + heading)
    return abs(x) <= .5 * pitch.length - .30 and abs(y) <= .5 * pitch.width - .30


def race_tangent(obstacles, ball, side, previous, *, studio=False, kick_direction=0.,
                 pose=None, pitch=None, stalled=False):
    """Shorter same-margin K1 approach around an upright challenger.

    The ordinary detour aims mostly sideways at 1–2 m. Search from the
    ball ray outwards like LibWalk, keeping a full stopping envelope.
    Motion rechecks the inflated disks as the robot moves.
    """
    distance = math.hypot(ball.x, ball.y)
    studio = studio and .75 <= distance <= 1.20
    if side not in (-1, 1) or not (studio or .85 < distance < 2.40) or ball.x < .8 * distance:
        return side, None
    near = [o for o in obstacles if math.hypot(o.center.x, o.center.y) < 2.5]
    if not near or len(near) > 9 or any(o.fixed or o.fallen or o.virtual for o in near):
        return side, None
    # The last approach to a standing challenger can still use a shorter
    # tangent. Keep the standard detour for an unconfirmed or moving body,
    # and leave the final support step to the contact policy.
    if studio:
        setup = _studio_setup_angle(near, ball, distance, kick_direction)
        if setup is None or pose is None or pitch is None:
            return side, None
    elif distance <= 1.20 and any(not o.roughSetup or o.anonymous or o.vx or o.vy for o in near):
        return side, None
    guards = [(o.center.x, o.center.y, o.bodyRadius + o.padding) for o in near]
    x, y, radius = guards[0]
    heading = math.atan2(ball.y, ball.x)
    # A faster route must make more progress than the standard tangent,
    # including the runner's speed reduction near the obstacle.
    minimum = .65 * math.cos(math.atan2(.68, .15 * distance)) + .05
    best = (-math.inf, minimum) if studio else (False, minimum)
    result = side, None
    # The original two waypoint checks must also pass on the alternate
    # side: runners without waypoint support still execute that tangent.
    sides = (side, -side) if _detourSide(obstacles, heading, distance, -side) == -side else (side,)
    shifts = (.22, .35, .50, .65, .80, .95)
    if studio:
        # Both the exact waypoint and the legacy signed fallback must fit.
        tangent = math.atan2(.68, .15 * distance)
        reach = math.hypot(.68, .15 * distance)
        sides = tuple(sign for sign in sides
                      if _inside_pitch(pose, pitch, heading + sign * tangent, reach))
        if not sides:
            return 2, None
        result = sides[0], None
        # Reopen all guards after the rough pass. Try each additional
        # clearance angle on both sides before scoring the feasible rays.
        shifts += tuple(abs(offset) for offset in _studio_edge_offsets(guards, heading)
                        if 0. < abs(offset) < tangent)
    for shift in shifts:
        for sign in sides:
            angle = heading + sign * shift
            c, s = math.cos(angle), math.sin(angle)
            if c <= 0. or clearance(near, angle) < .95:
                continue
            if studio:
                if not _inside_pitch(pose, pitch, angle, .68):
                    continue
                if _touchesSegment(ball, _utils_team_play.Point(c, s), .68, BALL_RADIUS + .1185):
                    continue
            speed = min(.65, 1. / math.hypot(c / .78, s / .50))
            for px, py, r in guards:
                dist = math.hypot(px, py)
                toward = px*c + py*s
                if toward > 0.:
                    gap = max(0., dist - r)
                    speed = min(speed, min(.85 * gap, braking_speed(gap)) * dist / toward)
            progress = speed * math.cos(shift)
            # LibWalk's 90 degree same-side bonus exceeds this entire
            # angular search. Prefer continuity *among* feasible routes,
            # never trade stopping clearance or forward progress for it.
            score = (sign == previous, progress)
            if studio:
                offset = abs(_utils_team_play.angle(angle - setup))
                if offset >= math.pi / 2:
                    continue
                bonus = math.pi / 2 if not stalled and sign == previous else 0.
                score = (bonus - offset, progress)
            if (progress <= minimum or score <= best
                    or any(math.isfinite(collision_time(o, speed*c, speed*s)) for o in near)):
                continue
            best = score
            result = sign, ApproachConstraint(
                "upright", x, y, radius, math.hypot(x, y) - radius, speed,
                .68 * c, .68 * s, tuple(guards[1:]),
            )
    return result


def can_step_in_place(obstacles):
    """Allow a live support phase only with room for both feet."""
    return all(math.hypot(o.center.x, o.center.y) > o.bodyRadius + o.padding + .08
               and math.isinf(collision_time(o, 0., 0., .34)) for o in obstacles)


def separate_at_ball(obstacles, ball):
    """Both forward tangents blocked: only walk *away* from an upright overlap.

    Never discard a second disk as a duplicate here. A pure lateral step
    must increase the clearance to every overlapping disk, including an
    anonymous teammate. MotionCore rechecks the guards in live odometry.
    """
    distance = math.hypot(ball.x, ball.y)
    if not .35 < distance < .95 or ball.x < .85 * distance:
        return None
    near = [o for o in obstacles if math.hypot(o.center.x, o.center.y) <= 3.]
    if not near or len(near) > 9:
        return None
    for o in near:
        d = math.hypot(o.center.x, o.center.y)
        if (o.fallen or o.virtual or o.vx or o.vy or (o.fixed and d < 2.5)
                or (not o.observed and d < o.bodyRadius + o.padding + .30)):
            return None
    guards = sorted(((o.center.x, o.center.y, o.bodyRadius + o.padding) for o in near),
                    key=lambda p: math.hypot(p[0], p[1]) - p[2])
    x, y, radius = guards[0]
    gap = math.hypot(x, y) - radius
    if gap >= 0. or x < .12 or abs(y) < .06:
        return None
    sign = -math.copysign(1., y)
    if (any(sign * py > -.04 for px, py, r in guards if math.hypot(px, py) < r + .08)
            or clearance(near, sign * math.pi / 2) < .55):
        return None
    return ApproachConstraint("separate", x, y, radius, gap, .20, 0., sign * .20, tuple(guards[1:]))


def collision_time(o, vx, vy, horizon=.85):
    """First contact on the relative trajectory, including the body margin."""
    x, y = o.center.x, o.center.y
    dx, dy = o.vx - vx, o.vy - vy
    closing = -(x * dx + y * dy)
    if closing <= 0.:
        return math.inf
    squared = dx * dx + dy * dy
    closest = min(horizon, closing / squared)
    radius = o.bodyRadius + o.padding
    if (x + dx * closest)**2 + (y + dy * closest)**2 >= radius**2:
        return math.inf
    gap = x*x + y*y - radius*radius
    return max(0., (closing - math.sqrt(max(0., closing*closing - squared*gap))) / squared)


def safe_scale(moving, vx, vy):
    # A slower ray can be *less* safe when someone crosses behind us.
    # Test actual candidates, never assume that safety is monotone.
    if moving:
        for factor in (1., .7, .4, .2):
            if all(math.isinf(collision_time(o, factor*vx, factor*vy)) for o in moving):
                return factor
        return 0.
    return 1.


def clearance(obstacles, heading, *, memory=None):
    dir_ = _utils_team_play.Point(math.cos(heading), math.sin(heading))
    distance = 20.0
    for o in obstacles:
        along = _utils_team_play.dot(dir_, o.center)
        lateral = dir_.x * o.center.y - dir_.y * o.center.x
        r = o.bodyRadius + o.padding
        # Let the robot move away from a nearby obstacle.
        if along <= 0.0 or abs(lateral) >= r:
            continue
        gap = max(0.0, along - math.sqrt(r * r - lateral * lateral))
        if gap < distance:
            distance = gap
            if memory is not None:
                memory.record(o, "corridor")
    return distance


def nearbyArms(obstacles, yaw=0.):
    """Bits 0/1: left/right. Cover both edges, including a turning arm.

    Low bodies are foot hazards. Virtual exclusion zones are never contacts.
    """
    mask = 0
    angle = clamp(yaw, -1.8, 1.8) * .24
    c, s = math.cos(angle), math.sin(angle)
    for o in obstacles:
        if o.fallen or o.virtual:
            continue
        x, y, radius = o.center.x, o.center.y, o.bodyRadius
        if math.hypot(x, y) - radius > .40:
            continue
        for u, v in ((x, y), (c*x+s*y, c*y-s*x)) if angle else ((x, y),):
            if u < -.38-radius:
                continue
            width = max(.08, abs(u)*.414214)
            if v + radius > width:
                mask |= 1
            if radius - v > width:
                mask |= 2
        if mask == 3:
            break
    return mask


def braking_speed(distance, delay=.15, deceleration=1.):
    """v*delay + v²/(2a) <= free distance after the inflated footprint."""
    a = deceleration
    return math.sqrt((a*delay)**2 + 2*a*max(0.,distance)) - a*delay


def local_bodies(track, pose, *, ready=False):
    body = local_body(track, pose, ready=ready)
    if body is None:
        return
    yield body
    axis = getattr(track, "span", None)
    if body.fallen and axis:
        # Overlapping disks extend the measured silhouette; never shrink
        # the original safety disk on a partial or oblique observation.
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        x, y = c*axis[0]+s*axis[1], c*axis[1]-s*axis[0]
        for sign in (-1,1):
            p = _utils_team_play.Point(body.center.x+sign*x, body.center.y+sign*y)
            yield Obstacle(p, .24, .36, fallen=True)


def goal_frame(pose, pitch):
    """Known posts, side rails and net. Works even when the post is occluded."""
    if not pitch or pitch.length <= 0 or pitch.goalWidth <= 0:
        return
    if abs(abs(pose.x) - pitch.length*.5) > 3.4:
        return
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    side = 1 if pose.x > 0 else -1
    x, half = side * pitch.length * .5, pitch.goalWidth * .5
    details = field_details(pitch.length, pitch.width)

    def points():
        for y in (-half, half):
            yield 0., y, details.post_radius + .035
            for step in range(1, math.ceil(details.goal_depth / .18)):
                yield step * .18, y, .11
        y = -half
        while y <= half:
            yield details.goal_depth, y, .11
            y += .18

    for depth, y, r in points():
        dx, dy = x + side * depth - pose.x, y - pose.y
        if dx*dx+dy*dy < 2.8**2:
            yield Obstacle(_utils_team_play.Point(c*dx+s*dy, c*dy-s*dx), r, .20, fixed=True)


@dataclass
class Route(Record):
    heading: float = 0.0
    scale: float = 0.0
    side: int = 0


def steer(obstacles, heading, speed, lastSide, *, keep_side=False, allowed=None):
    normalLook = clamp(0.45 + 0.55 * speed, 0.45, 1.05)
    # A fast position request needs to start avoiding bodies before the
    # usual low-speed corridor. Keep the original lookahead for slow walking.
    look = clamp(0.22 + 0.15 * speed + 0.5 * speed * speed, normalLook, 2.5)
    direct = clearance(obstacles, heading)
    moving = [o for o in obstacles if o.vx or o.vy]

    def checked(h, scale):
        if allowed and scale and not allowed(h):
            return 0.
        if moving and scale:
            v = speed * scale
            return scale * safe_scale(moving, v * math.cos(h), v * math.sin(h))
        return scale

    best = Route(heading, checked(heading, clamp(divide(direct - .08, look), 0., 1.)), 0)
    if direct > look + .18 and best.scale == 1.:
        return best
    bestScore = best.scale
    # When already inside the READY margin, a forward tangent no longer
    # exists. Permit a slight retreat instead of inching into the body.
    shifts = (.28, .52, .79, 1.1, 1.4)
    if keep_side:
        shifts += (1.65,)
    for shift in shifts:
        for side in [-1, 1]:
            h = heading + side * shift
            d = clearance(obstacles, h)
            scale = clamp(divide(d - 0.12, look), 0.0, 1.0)
            scale = checked(h, .82 * scale) / .82
            preference = .32 if keep_side else .11
            score = scale - 0.3 * shift + (preference if side == lastSide else 0.0)
            if scale > 0.08 and score > bestScore:
                best = Route(h, scale * 0.82, side)
                bestScore = score
    return copy_value(best)


def kick_bodies(frame, obstacles, world, allow_rough, *, observations=()):
    """Shared physical step guards, in robot coordinates, after radio association."""
    rivals = ()
    teammates = {
        track.track_id
        for track, _, _, shirt in observations
        if track.track_id and (track.teammate or shirt == team_colors.Shirt_own)
    }
    if world:
        # Use the team's current shirt association, never the detector's "Opponent" label.
        rivals = {
            p.visual_id
            for p in world.opponents
            if p.trusted and p.visual_id and p.visual_id not in world.closing
        }
    # LibWalk does not require a shirt for the virtual setup check.
    # Keep unknowns out of toe-contact exemptions and out of the radio
    # opponent list. A physical body in the step still has priority.
    anonymous = {
        track.track_id
        for track, _, age, shirt in observations
        if shirt == team_colors.Shirt_unknown
        and not track.teammate
        and track.track_id
        and not track.fallen
        and track.sightings >= 4
        and age <= 0.15
    }
    local = []
    c, sn = math.cos(frame.pose.theta), math.sin(frame.pose.theta)
    for obstacle in obstacles:
        offset = len(local)
        local.extend(local_bodies(obstacle, frame.pose))
        if len(local) == offset:
            continue
        body = local[offset]
        body.teammate = bool(obstacle.teammate or obstacle.track_id in teammates)
        if (
            allow_rough
            and (obstacle.track_id in rivals or obstacle.track_id in anonymous)
            and not body.teammate
            and not (body.fixed or body.fallen or body.vx or body.vy)
            and body.observed
        ):
            # Test the actual setup pose even before the first kick ACK.
            # A moving body's projected position below remains a full guard.
            body.roughSetup = True
            body.anonymous = obstacle.track_id in anonymous
        if body.vx or body.vy:
            t = obstacle.age + min(0.4, 0.4 * math.hypot(frame.rx, frame.ry))
            future = _utils_team_play.Point(body.center.x + t * body.vx, body.center.y + t * body.vy)
            local.append(Obstacle(future, obstacle.radius, 0.18, track_id=obstacle.track_id))
    if world:
        for mate in world.teammates:
            if not mate.trusted or frame.now - mate.stamp > 0.55:
                continue
            dx, dy = mate.x - frame.pose.x, mate.y - frame.pose.y
            if math.hypot(dx, dy) > 2.5:
                continue
            p = _utils_team_play.Point(c * dx + sn * dy, c * dy - sn * dx)
            covered = False
            for body in local:
                if _utils_team_play.distance(p, body.center) < 0.42:
                    # If this visual disk also covers a radio teammate, keep full protection.
                    body.roughSetup = False
                    body.teammate = True
                    covered = True
            if not covered:
                local.append(Obstacle(p, 0.27, 0.23, teammate=True))
    if frame.localized:
        local.extend(goal_frame(frame.pose, frame.pitch))
    return local


def ballApproachSide(obstacles, ball, roughClose=False, *, lastSide=0, memory=None):
    ball = copy_value(ball)
    range_ = math.hypot(ball.x, ball.y)
    if range_ < 0.08:
        return 0
    direction = _utils_team_play.Point(divide(ball.x, range_), divide(ball.y, range_))
    look = (
        0.92 + 1.15 * clamp(divide(range_ - 1.6, 1.6), 0.0, 1.0) if roughClose else 0.92
    )
    corridor = look + 0.43
    nearby = []
    for o in obstacles:
        along = _utils_team_play.dot(direction, o.center)
        # An upright opponent at or beyond the ball is a duel. Only send
        # a walking detour for an obstacle between us and the ball.
        # A fallen robot can physically cover the ball itself.
        if o.fallen or o.fixed:
            if _touchesSegment(o.center, direction, min(range_ + .1, max(look, 1.6)),
                               o.bodyRadius + o.padding):
                nearby.append(o)
            continue
        if along <= 0.0 or along >= min(corridor, range_ - .1):
            continue
        if roughClose and (not o.fallen) and (not o.fixed) and (range_ < 1.0):
            # Like LibWalk's rough close walk, only a body actually in the
            # short path causes a detour. Keep full margins on posts and
            # fallen robots; padding alone must not turn an adjacent duel
            # into a walking orbit while the ball is already at our feet.
            padding = o.padding * clamp(divide(range_ - 0.55, 0.45), 0.0, 1.0)
            cross = abs(direction.x * o.center.y - direction.y * o.center.x)
            if cross >= o.bodyRadius + padding:
                continue
            rough = copy_value(o)
            rough.padding = padding
            nearby.append(copy_value(rough))
        else:
            nearby.append(copy_value(o))
    bearing = math.atan2(ball.y, ball.x)
    hard = next((o for o in nearby if o.fallen or o.fixed), None)
    if hard:
        if memory is not None:
            memory.record(hard, "corridor")
        return _detourSide(obstacles, bearing, range_, lastSide)
    if clearance(nearby, bearing, memory=memory) >= min(look, range_):
        return 0
    return _detourSide(obstacles, bearing, range_ if roughClose else 0., lastSide)


@dataclass
class KickApproach(Record):
    """LibWalk state for one uninterrupted open-play kick request."""
    token: int = 0
    stamp: float = 0.
    close: bool = False
    keeperClose: bool = False
    side: int = 0
    lastExecution: float = -1.
    blocker: int = 0
    reason: str = ""
    radii: tuple = ()
    separation_start: float = -1.
    separation_side: int = 0

    def record(self, body, segment):
        self.blocker = body.track_id
        self.reason = "fallen" if body.fallen else "post" if body.fixed else segment
        self.radii = (body.bodyRadius, body.bodyRadius + body.padding)

    def unpin(self, obstacles, ball, pose, pitch):
        """One support transfer per obstruction; never oscillate between sides."""
        step = separate_at_ball(obstacles, ball)
        if not step:
            return None
        side = 1 if step.waypoint_y > 0. else -1
        # Check the whole prospective waypoint plus a footprint margin.
        x = pose.x - math.sin(pose.theta) * step.waypoint_y
        y = pose.y + math.cos(pose.theta) * step.waypoint_y
        if not pitch or abs(x) > .5 * pitch.length - .30 or abs(y) > .5 * pitch.width - .30:
            return None
        if not self.separation_side:
            self.separation_start, self.separation_side = self.stamp, side
        if side == self.separation_side and 0. <= self.stamp - self.separation_start < .34:
            return step
        return None


def duel_path(obstacles, ball, side, memory):
    """Only a virtual setup conflict may finish a step under motion grace."""
    if not side:
        return "clear"
    distance = math.hypot(ball.x, ball.y)
    if side == 2 or memory.reason not in ("setup", "step") or not .08 < distance < .72:
        return "step"
    unit = _utils_team_play.Point(ball.x / distance, ball.y / distance)
    # A tangent grazing the outermost 2 cm of a stationary upright
    # silhouette is still a detour. Preserve the ordinary 65 ms handoff
    # for that case only; never suppress a foot or teammate obstruction.
    grazing = memory.reason == "step"
    for o in obstacles:
        if math.hypot(o.center.x, o.center.y) > distance + o.bodyRadius + o.padding + .15:
            continue
        if o.vx or o.vy or o.fixed or o.fallen or o.virtual:
            return "step"
        pad = o.padding if o.teammate else .05
        if not _touchesSegment(o.center, unit, distance - .07, o.bodyRadius + pad):
            continue
        lateral = abs(unit.x * o.center.y - unit.y * o.center.x)
        if not grazing or o.teammate or o.age > .25 or lateral < max(.20, o.bodyRadius - .02):
            return "step"
    if grazing:
        return ""  # ordinary signed detour
    return "setup"


def rear_setup(obstacles, ball, direction, memory):
    """Only after duel_path has cleared the entire physical step."""
    distance = math.hypot(ball.x, ball.y)
    return (distance < .35 and ball.x > .85 * distance and math.cos(direction) > .5
            and memory.blocker and any(o.track_id == memory.blocker and o.center.x < 0.
                                       and not o.teammate for o in obstacles))


def _detourSide(obstacles, bearing, ballRange=0., lastSide=0):
    left = clearance(obstacles, bearing + 1.1)
    right = clearance(obstacles, bearing - 1.1)
    if ballRange > 0.:
        # MotionCore steers toward .15 * ball +/- .68 * unit normal.
        # Check that tangent as well as the existing forward approach rays.
        tangent = math.atan2(.68, .15 * ballRange)
        left = min(left, clearance(obstacles, bearing + tangent))
        right = min(right, clearance(obstacles, bearing - tangent))
    if max(left, right) < .28:
        return 2
    if lastSide in (-1, 1):
        # Adapt LibWalk's same-side angular bonus to two discrete waypoints.
        # Ignore differences beyond the waypoint, never prefer a blocked side.
        horizon = math.hypot(.68, .15 * ballRange)
        previous = left if lastSide == 1 else right
        if previous >= .28 and previous + .08 >= min(horizon, max(left, right)):
            return lastSide
    if left == right and ballRange > 0.:
        # Both waypoints clear. LibWalk takes the shorter angular detour,
        # rather than defaulting to the right even for a blocker on the
        # right. Use the nearest disk crossing the approach corridor.
        c, s = math.cos(bearing), math.sin(bearing)
        nearest = ballRange
        side = -1
        for o in obstacles:
            along = c * o.center.x + s * o.center.y
            lateral = c * o.center.y - s * o.center.x
            if 0. < along < nearest and abs(lateral) < o.bodyRadius + o.padding:
                nearest = along
                side = 1 if lateral < 0. else -1
        return side
    return 1 if left > right else -1


def _touchesSegment(center, direction, length, radius):
    along = _utils_team_play.dot(direction, center)
    if along <= 0. or length <= 0.:
        return False
    nearest = min(along, length)
    return math.hypot(center.x - nearest * direction.x,
                      center.y - nearest * direction.y) < radius


def _blocksSetup(o, setupDir, distance, ballDir, ballRange, simulation, release=0.):
    center = o.center
    along = _utils_team_play.dot(setupDir, center)
    if not 0. < along <= distance + release:
        return False
    margin = min(o.padding, .08) * min(1., distance / .9)
    if abs(setupDir.x * center.y - setupDir.y * center.x) >= o.bodyRadius + margin + release:
        return False
    # LibWalk's rough pass drops an upright opponent if both edges are
    # farther than the kick pose. Keep unclassified and predicted bodies.
    if not simulation and not o.roughSetup:
        return True
    # A body between us and the ball can obstruct both paths, even if its
    # edges are just beyond the setup pose. Keep that physical obstruction.
    if (0. < _utils_team_play.dot(ballDir, center) < ballRange - .1
            and abs(ballDir.x * center.y - ballDir.y * center.x) < o.bodyRadius):
        return True
    return not _outsideRoughSetup(o, distance)


def _outsideRoughSetup(o, distance):
    # LibWalkProvider only considers bodies within 800 mm and with at
    # least one silhouette edge no farther away than the setup pose.
    squared = _utils_team_play.dot(o.center, o.center)
    return squared >= .8 ** 2 or squared + o.bodyRadius ** 2 > distance ** 2


def _onlyApproachPadding(obstacles, ball, ballRange, target, distance, kickDirection):
    # A turn can move the virtual pose across the planner boundary while
    # the kick policy is already in control. Recheck each disk, keeping
    # full padding on the actual next step and the whole setup segment.
    ballDir = _utils_team_play.Point(ball.x / ballRange, ball.y / ballRange)
    setupDir = _utils_team_play.Point(target.x / distance, target.y / distance)
    if (ballDir.x < .85 or _utils_team_play.dot(ballDir, setupDir) < .85
            or math.cos(kickDirection - math.atan2(ball.y, ball.x)) < .5):
        return False
    grazing = False
    for o in obstacles:
        radius = o.bodyRadius + o.padding
        if _hard_guard(o) or _touchesSegment(o.center, setupDir, distance, radius):
            return False
        if not _touchesSegment(o.center, ballDir, ballRange, radius):
            continue
        if (not o.roughSetup or not _outsideRoughSetup(o, distance)
                or _touchesSegment(o.center, ballDir, .27, radius)
                or _touchesSegment(o.center, ballDir, ballRange, o.bodyRadius + .10)):
            return False
        grazing = True
    return grazing


def _beyondSetup(o, ball, ballDir, ballRange, kickDirection, distance, release):
    # The 40 cm offset is a virtual waiting pose, not the path of the feet.
    # Apply LibWalk's two-edge test only when kicking away from a confirmed
    # rival beyond the ball. Keep the next 27 cm clear in *every* direction.
    p = o.center
    squared = _utils_team_play.dot(p, p)
    return (
        ballRange <= .70 and ballDir.x >= .85
        and _utils_team_play.dot(ballDir, p) >= ballRange + .05
        and squared >= (o.bodyRadius + .30) ** 2
        and squared + o.bodyRadius ** 2 > (distance + release) ** 2
        and (p.x - ball.x) * math.cos(kickDirection) + (p.y - ball.y) * math.sin(kickDirection) < -.04
    )


def _earlyStepClear(obstacles, rival, ball, ballDir, ballRange, kickDirection):
    """Check the direct approach and space for either support foot at contact."""
    if (rival.virtual or rival.vx or rival.vy or ballDir.x < .85
            or not studioEarlyContact(ballRange, ball.x, _utils_team_play.distance(rival.center, ball),
                                      kickDirection)):
        return False
    # K1 hip offset and sole corners from intercept_step.hpp and MotionCore::soleHeight.
    # The 40 cm waiting pose may overlap the rival even when both feet fit
    # on the approach and there is room to turn the toe behind the ball.
    half_width, toe = .096 + .035, .1185
    turn_radius = math.hypot(half_width, toe)
    hip_x = ball.x - (toe + BALL_RADIUS) * math.cos(kickDirection)
    hip_y = ball.y - (toe + BALL_RADIUS) * math.sin(kickDirection)
    for o in obstacles:
        radius = o.bodyRadius + (0. if o is rival else o.padding)
        if (math.hypot(o.center.x, o.center.y) <= radius + half_width
                or _touchesSegment(o.center, ballDir, ballRange - .07, radius + half_width)
                or math.hypot(o.center.x - hip_x, o.center.y - hip_y) <= radius + turn_radius):
            return False
    return True


def walkingKickApproachSide(
    obstacles, ball, kickDirection, goalie, finishingStep=False, *, memory=None, simulation=False,
    finishingContact=False, studioDuel=False, earlyContact=False, contactSteal=False, directContact=False,
):
    if memory is None:
        memory = KickApproach()
    memory.blocker, memory.reason, memory.radii = 0, "", ()
    ballRange = math.hypot(ball.x, ball.y)
    if ballRange < .08:
        memory.close = memory.keeperClose = False
        memory.side = 0
        return 0

    target = _utils_team_play.Point(
        ball.x - .4 * math.cos(kickDirection), ball.y - .4 * math.sin(kickDirection)
    )
    distance = math.hypot(target.x, target.y)
    # GoToBallAndKick switches on distance to the kick pose, not the ball.
    if simulation or (not goalie and any(o.roughSetup for o in obstacles)):
        memory.close = distance < .9 or (memory.close and distance <= 1.)
        memory.keeperClose = goalie and (distance < .5 or (memory.keeperClose and distance <= .6))
    else:
        # Keep the full approach corridor for unconfirmed tracks.
        memory.close = distance < (.5 if goalie else .9)
        memory.keeperClose = goalie and memory.close
    # Demo stops planning a return to the virtual 40 cm pose as soon
    # as a contact step is requested. Keep the full physical segment.
    direct = (directContact and finishingContact and ballRange < .50 and not goalie and not simulation
              and ball.x > .04 and ball.x*math.cos(kickDirection) + ball.y*math.sin(kickDirection) > 0.
              and not any(o.vx or o.vy for o in obstacles))
    compact = finishingStep and ballRange < .43
    # In a confirmed Studio duel use the same checked approach margins as
    # K1. A hard guard or an actual body on the path still forces a detour.
    check_margin = not simulation or studioDuel
    if not memory.close and not (compact or direct):
        # A new aim can move the virtual setup pose across the close/far
        # threshold while the physical obstacle is still in the same place.
        memory.side = ballApproachSide(obstacles, ball, True, lastSide=memory.side, memory=memory)
        if (check_margin and not goalie and memory.side in (-1, 1)
                and ballRange <= 1.20 and distance <= 1.20 and any(o.roughSetup for o in obstacles)
                and _onlyApproachPadding(obstacles, ball, ballRange, target, distance, kickDirection)):
            memory.side = 0
        return memory.side

    ballDir = _utils_team_play.Point(ball.x / ballRange, ball.y / ballRange)
    setupDir = (_utils_team_play.Point(target.x / distance, target.y / distance)
                if distance > .08 else None)
    # At contact check the whole path to 7 cm before the ball, even
    # during the interval between a final step request and its ACK.
    immediate = ballRange - .07 if finishingContact else min(.27, ballRange - .07)
    checkStandingSetup = setupDir is not None and not memory.keeperClose and not compact
    # On a close K1 turn a few cm of silhouette jitter can alternate a
    # tangent and a direct setup every exposure. Require a little extra
    # room to *leave* an existing detour. Never delay a newly blocked path,
    # extrapolate a missing body, or reuse a side without checking it.
    release = .03 if check_margin and memory.side in (-1, 1) and ballRange < .85 else 0.
    # LibWalk's rough check uses the kick pose, not a walk to the
    # centre of the ball. The K1 toe can reach a ball already between
    # the feet without taking that additional forward step.
    at_toe = (contactSteal and ballDir.x >= .85 and ballRange <= .32
              and math.cos(kickDirection) > .45 and not goalie
              and sum(math.hypot(o.center.x, o.center.y) < .55 for o in obstacles) == 1)
    for o in obstacles:
        rough = False
        setup = False
        if o.fixed or o.fallen:
            # Keep the full padded segments, even on a committed final step.
            radius = o.bodyRadius + o.padding
            blocked = (
                _touchesSegment(o.center, ballDir, ballRange + (.1 if o.fallen else 0.), radius)
                or (setupDir is not None and _touchesSegment(o.center, setupDir, distance, radius))
            )
        else:
            if (at_toe and o.roughSetup and not o.anonymous and not (o.vx or o.vy)
                    and _utils_team_play.dot(o.center, ballDir) >= max(.118, ballRange - BALL_RADIUS)
                    and _utils_team_play.distance(o.center, ball) <= .20
                    and (setupDir is None or _utils_team_play.dot(o.center, setupDir) <= 0.
                         or _outsideRoughSetup(o, distance))):
                continue
            # The rough filter only applies to the virtual setup pose. A body
            # touching our actual next step always takes precedence.
            reach = immediate
            if (o.roughSetup and not o.anonymous and not (o.vx or o.vy) and ballDir.x >= .85 and ballRange < .75
                    and _utils_team_play.dot(o.center, ballDir) >= ballRange + .05):
                # A confirmed rival on the far side of the ball is not
                # between us and it. The hip need only advance until the
                # toe reaches the near surface of the ball (K1: 118 mm).
                reach = min(reach, max(.08, ballRange - .118 - BALL_RADIUS))
            blocked = _touchesSegment(o.center, ballDir, reach, o.bodyRadius)
            if not blocked and checkStandingSetup and not (direct and not o.teammate and not o.virtual):
                blocked = _blocksSetup(o, setupDir, distance, ballDir, ballRange, simulation, release)
                setup = blocked
                rough = o.roughSetup
        if blocked:
            # Reconsider *all* obstacles for the detour, including those
            # discarded by the rough pass. Release the moment the path clears.
            side = _detourSide(obstacles, math.atan2(ball.y, ball.x), ballRange, memory.side)
            if rough and not o.anonymous and finishingContact and side != 2:
                continue
            if (rough and not o.anonymous and side != 2 and simulation and studioDuel and earlyContact and not goalie
                    and _earlyStepClear(obstacles, o, ball, ballDir, ballRange, kickDirection)):
                continue
            if (rough and not o.anonymous and side != 2
                    and _beyondSetup(o, ball, ballDir, ballRange, kickDirection, distance, release)
                    and not any(_hard_guard(other) for other in obstacles)):
                continue
            memory.record(o, "setup" if setup else "step")
            memory.side = side
            return memory.side
    memory.side = 0
    return 0
