"""Python implementation of utils/formation. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from functools import lru_cache
from itertools import permutations

from .._runtime import (
    Normal,
    Random,
    Record,
    clamp,
    copy_value,
    dataclass,
    deref,
    divide,
    equal_range,
    field,
    find_value,
    identity,
    iter_begin,
    iter_end,
    math,
)
from .play_ball import geometry as _utils_play_ball_geometry
from .play_ball import passing as _utils_play_ball_passing
from .play_ball import shot as _utils_play_ball_shot
from .play_ball import types as _utils_play_ball_types
from . import team_play as _utils_team_play

Role_defender = 0
Role_midfielder = 1
Role_forward = 2


@dataclass
class Slot(Record):
    home: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    role: int = 0
    priority: int = 0


@dataclass
class Assignment(Record):
    slots: list = field(default_factory=lambda: [])
    indices: list = field(default_factory=lambda: [])
    costs: list = field(default_factory=lambda: [])
    mirrored: bool = False


@lru_cache(maxsize=64)
def _slot_orders(n, priorities):
    """Cache only immutable combinatorics; never cache poses or assignments."""
    m = len(priorities)
    subsets = []
    for mask in range(1, 1 << m):
        if mask.bit_count() != n:
            continue
        selected = tuple(i for i in range(m) if mask & (1 << i))
        priority = max(0, *(priorities[i] for i in selected))
        if all(i in selected or value >= priority for i, value in enumerate(priorities)):
            subsets.extend(permutations(selected))

    return tuple(subsets)


def assign(players, slots, requiredMirror=-1):
    n, m = len(players), len(slots)
    if not 0 < n <= m <= 4:
        return Assignment()

    # Rebuild owned slots every frame: restart support may move a home point.
    roster = tuple((p.id_, p.pose.x, p.pose.y, p.previous) for p in players)
    homes = tuple((slot.home.x, slot.home.y, slot.priority) for slot in slots)
    order, costs, mirrored = _solve(roster, homes, requiredMirror)
    if not order:
        return Assignment()
    layout = [Slot(_utils_team_play.Point(slot.home.x, -slot.home.y if mirrored else slot.home.y),
                   slot.role, slot.priority) for slot in slots]
    return Assignment(layout, list(order), list(costs), mirrored)


@lru_cache(maxsize=64)
def _solve(roster, homes, required_mirror):
    """Memoize only the immutable solution for identical bids and geometry."""
    owner = {}
    for pid, _, _, previous in roster:
        owner.setdefault(previous, pid)
    orders = _slot_orders(len(roster), tuple(home[2] for home in homes))
    best, lowest, reflected = (), (), False
    for mirror in (False, True):
        if required_mirror >= 0 and mirror != bool(required_mirror):
            continue
        costs = [[math.hypot(px - x, py - (-y if mirror else y))
                  - (1.0 if owner.get(i) == pid else 0.0)
                  for i, (x, y, _) in enumerate(homes)] for pid, px, py, _ in roster]
        for order in orders:
            # Preserve reference permutation order for exact ties.
            cost = tuple(sorted((costs[j][i] for j, i in enumerate(order)), reverse=True))
            if not lowest or cost < lowest:
                best, lowest, reflected = order, cost, mirror
    return best, lowest, reflected


def gaussian(d, sigma):
    return math.exp(divide(-0.5 * d * d, sigma * sigma))


def lineDistance(p, from_, to):
    x = to.x - from_.x
    y = to.y - from_.y
    return divide(
        abs(x * (p.y - from_.y) - y * (p.x - from_.x)), max(0.01, math.hypot(x, y))
    )


def lineSide(p, from_, to):
    return (to.x - from_.x) * (p.y - from_.y) - (to.y - from_.y) * (p.x - from_.x)


def voronoi(layout, own, field, *, skip_forward=False):
    field = copy_value(field)
    region = [
        _utils_team_play.Point(-field.x, -field.y),
        _utils_team_play.Point(field.x, -field.y),
        _utils_team_play.Point(field.x, field.y),
        _utils_team_play.Point(-field.x, field.y),
    ]
    home = copy_value(layout.slots[own].home)
    # Player permutation can change without changing the occupied slots.
    # Use slot order so equivalent cells have the same vertex order.
    i = 0
    while i < len(layout.slots):
        if int(i) == own or find_value(
            iter_begin(layout.indices), iter_end(layout.indices), int(i)
        ) == iter_end(layout.indices):
            i += 1
            continue
        if skip_forward and layout.slots[i].role == Role_forward:
            i += 1
            continue
        other = copy_value(layout.slots[i].home)
        toward = _utils_team_play.Point(other.x - home.x, other.y - home.y)
        if math.hypot(toward.x, toward.y) < 1e-06:
            i += 1
            continue
        mid = _utils_team_play.Point((other.x + home.x) * 0.5, (other.y + home.y) * 0.5)

        def signedSide(p):
            return _utils_team_play.dot(
                toward, _utils_team_play.Point(p.x - mid.x, p.y - mid.y)
            )

        clipped = []
        previous = region[-1]
        prevSide = signedSide(previous)
        for current in region:
            curSide = signedSide(current)
            if (prevSide > 0.0) != (curSide > 0.0):
                t = divide(prevSide, prevSide - curSide)
                clipped.append(
                    _utils_team_play.Point(
                        previous.x + t * (current.x - previous.x),
                        previous.y + t * (current.y - previous.y),
                    )
                )
            if curSide <= 0.0:
                clipped.append(copy_value(current))
            previous = copy_value(current)
            prevSide = curSide
        region = identity(clipped)
        if not region:
            break
        i += 1
    return copy_value(region)


def contains(region, p):
    if len(region) < 3:
        return False
    i = 0
    while i < len(region):
        if lineSide(p, region[i], region[(i + 1) % len(region)]) < -1e-08:
            return False
        i += 1
    return True


def clipTo(region, p):
    p = copy_value(p)
    if not region or contains(region, p):
        return copy_value(p)
    best = region[0]
    dist = _utils_team_play.distance(best, p)
    i = 0
    while i < len(region):
        a = region[i]
        b = region[(i + 1) % len(region)]
        ap = _utils_team_play.Point(p.x - a.x, p.y - a.y)
        ab = _utils_team_play.Point(b.x - a.x, b.y - a.y)
        t = clamp(
            divide(
                _utils_team_play.dot(ap, ab), max(1e-12, _utils_team_play.dot(ab, ab))
            ),
            0.0,
            1.0,
        )
        candidate = _utils_team_play.Point(a.x + t * ab.x, a.y + t * ab.y)
        d = _utils_team_play.distance(candidate, p)
        if d < dist:
            dist = d
            best = copy_value(candidate)
        i += 1
    return copy_value(best)


def edgeAlongRay(region, base, p):
    if _utils_team_play.distance(base, p) < 1e-08:
        return float("inf")
    exit = float("inf")
    border = exit
    i = 0
    while i < len(region):
        a = region[i]
        b = region[(i + 1) % len(region)]
        if _utils_team_play.distance(a, b) < 1e-08:
            i += 1
            continue
        from_ = lineSide(base, a, b)
        to = lineSide(p, a, b)
        if to >= from_:
            i += 1
            continue
        fraction = divide(from_, from_ - to)
        if fraction < exit:
            exit = fraction
            border = lineDistance(p, a, b)
        i += 1
    return border


def nearestTeammate(p, teammates):
    dist = float("inf")
    for t in teammates:
        dist = min(dist, _utils_team_play.distance(p, t))
    return dist


SupportState_sampleCount = 20


@dataclass
class SupportState(Record):
    random: Random = field(default_factory=lambda: Random())
    seeded: bool = False
    engaged: bool = False
    receiving_run: bool = False
    walking: bool = False
    role: object = field(default_factory=lambda: Role_defender)
    region: list = field(default_factory=lambda: [])
    position: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    target: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    total: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    samples: list = field(
        default_factory=lambda: [_utils_team_play.Point() for _ in range(20)]
    )
    count: int = 0
    next_: int = 0
    searchAt: float = 0.0

    def reset(self):
        self.receiving_run = False
        self.walking = False
        self.engaged = self.walking
        self.next_ = 0
        self.count = self.next_
        self.total = _utils_team_play.Point()

    def add(self, p):
        p = copy_value(p)
        if self.count == SupportState_sampleCount:
            self.total.x -= self.samples[self.next_].x
            self.total.y -= self.samples[self.next_].y
        else:
            self.count += 1
        self.samples[self.next_] = copy_value(p)
        self.next_ = (self.next_ + 1) % SupportState_sampleCount
        self.total.x += p.x
        self.total.y += p.y
        return copy_value(
            _utils_team_play.Point(
                divide(self.total.x, self.count), divide(self.total.y, self.count)
            )
            if self.count == SupportState_sampleCount
            else p
        )


SupportState.sampleCount = SupportState_sampleCount
SupportState_reset = SupportState.reset
SupportState_add = SupportState.add


def shouldWalk(
    role, wasWalking, inside, offset, yawError, targetRating, selfRating, nearest, *, receiving_run=False
):
    offset = copy_value(offset)
    if targetRating <= 0.0:
        return bool(wasWalking or not inside)
    start = 0.3 if role == Role_defender else 0.7 if role == Role_midfielder else 0.75
    stop = 0.1 if role == Role_defender else 0.3 if role == Role_midfielder else 0.6
    if receiving_run:
        start, stop = .28, .09
    gain = divide(targetRating - selfRating, targetRating)
    turn = abs(_utils_team_play.angle(yawError))
    if not wasWalking:
        return bool(
            not inside
            or turn > 35.0 * _utils_play_ball_types.degree
            or (gain > start and (abs(offset.x) > 0.25 or abs(offset.y) > 0.25))
        )
    done = bool(
        inside
        and turn < 20.0 * _utils_play_ball_types.degree
        and (
            nearest >= 1.5
            and gain < stop
            or (abs(offset.x) < 0.15 and abs(offset.y) < 0.15)
        )
    )
    return bool(not done)


def ascend(p, home, region, rating):
    p = copy_value(p)
    home = copy_value(home)
    original = clipTo(region, p)
    iterations = 10
    i = 0
    while i < iterations:
        p = clipTo(region, p)
        ratio = 1.0 - divide(float(i), iterations)
        delta = 0.1 * ratio
        xdir = 1.0 if p.x < home.x else -1.0
        ydir = 1.0 if p.y < home.y else -1.0
        value = rating(p)
        dx = xdir * (rating(_utils_team_play.Point(p.x + xdir * delta, p.y)) - value)
        dy = ydir * (rating(_utils_team_play.Point(p.x, p.y + ydir * delta)) - value)
        n = math.hypot(dx, dy)
        if n > 0.0:
            p.x += divide(0.1 * ratio * dx, n)
            p.y += divide(0.1 * ratio * dy, n)
        i += 1
    return copy_value(p if contains(region, p) else original)


@dataclass
class Support(Record):
    position: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    yaw: float = 0.0
    targetRating: float = 0.0
    selfRating: float = 0.0
    walk: bool = False


def throwInScreen(home, cell, ball, field, receivers, teammates):
    home = copy_value(home)
    ball = copy_value(ball)
    field = copy_value(field)
    best = copy_value(home)
    bestCost = float("inf")
    for receiver in receivers:
        if (
            not math.isfinite(receiver.x)
            or not math.isfinite(receiver.y)
            or abs(receiver.x) > field.x
            or (abs(receiver.y) > field.y)
            or (receiver.x > field.circleRadius)
            or (abs(receiver.y) >= abs(ball.y) - 0.6)
        ):
            continue
        range_ = _utils_team_play.distance(ball, receiver)
        if (
            range_ < field.circleRadius + 0.65
            or nearestTeammate(receiver, teammates) < 0.65
        ):
            continue
        mark = _utils_team_play.Point(
            receiver.x + divide(0.6 * (ball.x - receiver.x), range_),
            receiver.y + divide(0.6 * (ball.y - receiver.y), range_),
        )
        target = clipTo(cell, mark)
        if _utils_team_play.distance(target, mark) > 0.55:
            continue
        # another cell owns this lane
        cost = _utils_team_play.distance(
            receiver, _utils_team_play.Point(-field.x, 0.0)
        ) + 0.5 * _utils_team_play.distance(home, target)
        if cost < bestCost:
            bestCost = cost
            best = copy_value(target)
    # A central runner can be behind the screen's camera until the kick.
    # With nobody to mark in this cell, move towards the inside passing
    # lane, but keep half the depth to home plus a goal-side step. Going
    # all the way to the thrower's x leaves the cutback behind us open.
    if not math.isfinite(bestCost) and -field.x + field.penaltyLength <= ball.x <= -.5 * field.circleRadius:
        inside = clipTo(cell, _utils_team_play.Point(
            max(home.x, .5 * (home.x + ball.x) - .30),
            math.copysign(.55 * field.circleRadius, ball.y),
        ))
        if nearestTeammate(inside, teammates) >= .85:
            best = inside
    return copy_value(best)


@dataclass
class StudioRun:
    reach: float
    forward_on_ball: bool


def _studio_base(run, home, middle, ball, goal, left):
    """Shift the passing options without changing the voted shirt assignments."""
    if middle:
        # The two t121 homes differ in depth by one centre-circle radius.
        # Preserve that stagger and width as both follow the attack.
        x = home.x + .65 * max(0., ball.x)
        y = home.y * 1.45 + .45 * ball.y
        # The high midfielder can run beyond a ball-playing forward.
        # The deeper midfielder stays available for a return pass.
        if run.forward_on_ball and home.x == 0.:
            x = clamp(ball.x + 1.7, 0., goal.x - 1.25)
    else:
        # Drop towards midfield for a clearance, then offer a diagonal
        # ahead of the ball, on the robot's current side of the shot.
        x = clamp(home.x + .55 * ball.x, 0., goal.x - 1.25)
        line_y = ball.y * min(1., (goal.x - x) / max(.1, goal.x - ball.x))
        y = line_y + (1.55 if left else -1.55)
    return _utils_team_play.Point(x, y)


def support(
    state,
    layout,
    own,
    robot,
    yaw,
    ball,
    ballKnown,
    field,
    teammates,
    opponents,
    now,
    robotSeed,
    advertised,
    ownRestart=False,
    outletRange=0.0,
    throwInReceivers=None,
    *,
    studio_run: StudioRun | None = None,
):
    robot = copy_value(robot)
    ball = copy_value(ball)
    field = copy_value(field)
    advertised = copy_value(advertised)
    home = copy_value(layout.slots[own].home)
    # Split the active forward's vacant cell between midfielders while
    # preserving the voted assignment, defender coverage and radio slots.
    middle = layout.slots[own].role == Role_midfielder
    split = middle and studio_run is not None and studio_run.forward_on_ball
    region = voronoi(layout, own, _utils_team_play.Point(field.x, field.y), skip_forward=split)
    if len(region) < 3:
        state.reset()
        return Support(copy_value(home), yaw, 0.0, 0.0, True)

    def _lambda_1(a, b):
        return _utils_team_play.distance(a, b) < 1e-06

    changed = bool(
        not state.engaged
        or state.receiving_run != (studio_run is not None)
        or layout.slots[own].role != state.role
        or len(state.region) != len(region)
        or (
            not equal_range(
                iter_begin(state.region),
                iter_end(state.region),
                iter_begin(region),
                _lambda_1,
            )
        )
    )
    if changed or now < state.searchAt:
        state.reset()
        state.engaged = True
        state.receiving_run = studio_run is not None
        state.role = layout.slots[own].role
        state.position = copy_value(robot)
        state.target = clipTo(region, robot)
        state.region = identity(region)
    if not state.seeded:
        state.random.seed(1380013125 + robotSeed)
        state.seeded = True
    ourGoal = _utils_team_play.Point(-field.x, 0.0)
    theirGoal = _utils_team_play.Point(field.x, 0.0)
    center = clipTo(state.region, home)
    defend = bool(layout.slots[own].role == Role_defender)
    screenThrow = middle and ballKnown and not ownRestart and throwInReceivers is not None
    left = bool(lineSide(robot, ball, theirGoal) > 0.0)
    base = center
    if studio_run:
        base = clipTo(state.region, _studio_base(studio_run, home, middle, ball, theirGoal, left))
        # Studio's V4 packet carries only the last pose. Use the last
        # walking target for continuity instead of rewarding standing still.
        advertised = state.target if state.count else base
    elif screenThrow:
        base = throwInScreen(center, state.region, ball, field, deref(throwInReceivers), teammates)
    elif middle and ballKnown and not ownRestart and ball.x > 0.:
        base = clipTo(state.region, _utils_team_play.Point(
            home.x + 0.5 * ball.x, home.y + (ball.y - home.y) * min(0.5, ball.x)
        ))
    farthest = 0.0
    if middle and ballKnown and not studio_run:
        for p in state.region:
            farthest = max(farthest, _utils_team_play.distance(ball, p))
    ballMin = min(0.5 * farthest, 3.0)

    # The opponent's goal-side mark and threat do not depend on the
    # candidate. Compute them once per frame, not at every gradient sample.
    marks = []
    if defend and ballKnown and outletRange <= 0.:
        for o in opponents:
            r = _utils_team_play.distance(o, ourGoal)
            if r >= .01:
                mark = _utils_team_play.Point(o.x + divide((ourGoal.x-o.x)*.75,r), o.y - divide(o.y*.75,r))
                marks.append((mark, .8*(1.-_utils_play_ball_shot.opponentRating(o, field))))

    def rating(p):
        if not contains(state.region, p):
            return 0.0
        border = max(0.0, min(field.x - abs(p.x), field.y - abs(p.y)))
        spacing = 1.0 - gaussian(nearestTeammate(p, teammates), 1.0)
        homeRating = gaussian(_utils_team_play.distance(p, base), 1.25 if studio_run else 2.0)
        continuity = 0.5 + 0.5 * gaussian(_utils_team_play.distance(p, advertised), 1.0)
        borderRating = 1.0 - gaussian(border, 0.6)
        if not ballKnown:
            return homeRating * spacing * borderRating
        if screenThrow:
            return (
                gaussian(_utils_team_play.distance(p, base), 0.7)
                * spacing
                * borderRating
            )
        if p.x >= ball.x and (lineSide(p, ball, theirGoal) > 0.0) != left:
            return 0.0
        range_ = _utils_team_play.distance(ball, p)
        if outletRange > 0.0:
            # Use the native position's cell and hill-climbing search,
            # constrained to where the restart can actually pass.
            reachable = _utils_play_ball_geometry.scale(range_, 1.05, 1.6) * (
                1.0
                - _utils_play_ball_geometry.scale(
                    range_, outletRange - 0.45, outletRange
                )
            )
            return (
                reachable
                * homeRating
                * spacing
                * borderRating
                * _utils_play_ball_passing.passRating(ball, p, field, opponents)
            )
        if defend:
            marking = 0.2
            for mark, weight in marks:
                marking += weight * gaussian(_utils_team_play.distance(mark,p), .5)
            screen = (
                0.2 + 0.8 * gaussian(lineDistance(p, ball, ourGoal), 0.75)
                if p.x < ball.x
                else 0.2
            )
            restartSpacing = (
                0.25 + 0.75 * gaussian(range_ - 4.0, 1.0) if ownRestart else 1.0
            )
            return (
                homeRating
                * spacing
                * borderRating
                * screen
                * min(1.0, marking)
                * continuity
                * restartSpacing
            )
        pass_ = _utils_play_ball_passing.passRating(ball, p, field, opponents)
        cellRating = 1.0 - gaussian(edgeAlongRay(state.region, center, p), 0.05)
        if studio_run:
            # Use the same travel limit as passDelivery. Leave room for the
            # owner's approach and prefer a clear shooting lane through goal.
            near = _utils_play_ball_geometry.scale(range_, 1.1, 2.1)
            far = gaussian(max(0., range_ - studio_run.reach + .45), 1.2)
            lane = _utils_play_ball_geometry.edgeDistance(ball, theirGoal, p)
            ballRating = (.05 + .95 * near) * (.15 + .85 * far) * (1. - gaussian(lane, .55))
        elif middle:
            ballRatio = (
                0.1 + 0.9 * _utils_play_ball_geometry.scale(range_, ballMin * 0.5, ballMin)
                if ballMin > 0.001
                else 1.0
            )
            ballRating = (0.5 + 0.5 * gaussian(range_ - 5.0, 1.0)) * ballRatio
        else:
            ballRating = 1.0 - gaussian(range_, 1.0)
        if middle:
            if ownRestart:
                return (
                    ballRating
                    * cellRating
                    * homeRating
                    * pass_
                    * (
                        0.5
                        + 0.5
                        * _utils_play_ball_shot.goalRating(p, field, opponents, True)
                    )
                )
            return (
                ballRating
                * spacing
                * homeRating
                * borderRating
                * cellRating
                * continuity
                * pass_
            )
        goal = _utils_play_ball_shot.goalRating(p, field, opponents, True)
        value = (
            homeRating
            * spacing
            * borderRating
            * cellRating
            * pass_
            * ballRating
            * continuity
        )
        return 0.99999 * value * goal + divide(1e-05, 8.0) * (
            homeRating
            + goal
            + pass_
            + ballRating
            + borderRating
            + cellRating
            + continuity
            + spacing
        )

    # Use one sample per available cognition frame. ROS may tick several
    # times between adjacent simulator snapshots; never smooth duplicates.
    if state.count == 0 or now - state.searchAt >= 0.016:
        normal = Normal(0.0, 1.0)
        origin = base if studio_run else home
        sample = clipTo(
            state.region,
            _utils_team_play.Point(
                origin.x + normal(state.random), origin.y + normal(state.random)
            ),
        )
        old = copy_value(state.position)
        previousScore = 1.2 * rating(old)
        selfScore = rating(robot)
        sampleScore = rating(sample)
        seed = copy_value(
            old
            if previousScore > selfScore and previousScore > sampleScore
            else robot if selfScore > sampleScore else sample
        )
        if (screenThrow or studio_run) and rating(base) > max([previousScore, selfScore, sampleScore]):
            seed = copy_value(base)
        if outletRange > 0.0 and rating(center) > max(
            [previousScore, selfScore, sampleScore]
        ):
            seed = copy_value(center)
        state.position = ascend(seed, center, state.region, rating)
        state.target = state.add(state.position)
        state.searchAt = now
    target = copy_value(state.target)
    targetYaw = (
        math.atan2(ball.y - robot.y, ball.x - robot.x)
        if ballKnown and _utils_team_play.distance(ball, robot) > 0.001
        else yaw
    )
    targetRating = rating(target)
    selfRating = rating(robot)
    state.walking = bool(
        shouldWalk(
            layout.slots[own].role,
            state.walking,
            contains(state.region, robot),
            _utils_team_play.Point(target.x - robot.x, target.y - robot.y),
            targetYaw - yaw,
            targetRating,
            selfRating,
            nearestTeammate(robot, teammates),
            receiving_run=studio_run is not None,
        )
    )
    return Support(
        copy_value(target), targetYaw, targetRating, selfRating, bool(state.walking)
    )


@dataclass
class LaneTarget(Record):
    position: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    walk: bool = False


def restrictPassYield(region, robot, adjusted, origin, target):
    robot = copy_value(robot)
    adjusted = copy_value(adjusted)
    origin = copy_value(origin)
    target = copy_value(target)
    clipped = clipTo(region, adjusted)
    segment = _utils_team_play.Point(target.x - origin.x, target.y - origin.y)
    length = math.hypot(segment.x, segment.y)
    if length < 1.0:
        return LaneTarget(
            copy_value(clipped), bool(_utils_team_play.distance(robot, clipped) > 0.025)
        )
    ray = _utils_team_play.Point(divide(segment.x, length), divide(segment.y, length))
    relative = _utils_team_play.Point(clipped.x - origin.x, clipped.y - origin.y)
    along = _utils_team_play.dot(ray, relative)
    across = ray.x * relative.y - ray.y * relative.x
    width = 0.49 + 0.1 * clamp(along, 0.4, 5.0)
    if along >= 0.4 and along <= length and (abs(across) < width):
        return LaneTarget(copy_value(robot), False)
    return LaneTarget(
        copy_value(clipped), bool(_utils_team_play.distance(robot, clipped) > 0.025)
    )
