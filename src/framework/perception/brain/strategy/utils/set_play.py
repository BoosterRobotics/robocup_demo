"""Python implementation of utils/set_play. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from ...reference_perception.physics import field_details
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
from . import active_player as _utils_active_player
from . import formation as _utils_formation
from . import team_play as _utils_team_play

Kind_none = 0
Kind_direct = 1
Kind_indirect = 2
Kind_penalty = 3
Kind_throwIn = 4
Kind_goalKick = 5
Kind_corner = 6


_MODERN = {
    1: Kind_direct,
    2: Kind_indirect,
    3: Kind_penalty,
    4: Kind_throwIn,
    5: Kind_goalKick,
    6: Kind_corner,
}
_LEGACY = {
    4: Kind_direct,
    5: Kind_indirect,
    6: Kind_penalty,
    7: Kind_corner,
    8: Kind_goalKick,
    9: Kind_throwIn,
}
_NAMES = {
    Kind_throwIn: "throw_in",
    Kind_goalKick: "goal_kick",
    Kind_corner: "corner",
    Kind_direct: "direct_free_kick",
    Kind_indirect: "indirect_free_kick",
}


def decode(modern, legacy, v20):
    return _MODERN.get(modern, Kind_none) if v20 else _LEGACY.get(legacy, Kind_none)


def name(k):
    return _NAMES.get(k, "none")


def opponentKickoffOver(coordinated, ordinaryPlay, waitForBallFree, timedOut):
    return bool(ordinaryPlay and (not waitForBallFree) if coordinated else timedOut)


@dataclass
class Pitch(Record):
    x: float = 0.0
    y: float = 0.0
    penX: float = 0.0
    penY: float = 0.0
    boxX: float = 0.0
    boxY: float = 0.0
    mark: float = 0.0
    post: float = 0.0
    circle: float = 0.0

    @classmethod
    def from_pitch(cls, pitch):
        x = pitch.length / 2
        return cls(
            x, pitch.width / 2, x - pitch.penaltyAreaLength, pitch.penaltyAreaWidth / 2,
            x - pitch.goalAreaLength, pitch.goalAreaWidth / 2,
            x - pitch.penaltyDist, pitch.goalWidth / 2, pitch.circleRadius,
        )


def restart_clearance(circle_radius):
    """Keep a body margin beyond the restart circle, including on small pitches."""
    return max(1.2, circle_radius + 0.15)


def corner_reach(half_length, half_width):
    # Allow for placement and localization error, even on a pitch without arcs.
    return field_details(2 * half_length, 2 * half_width).corner_radius + .24


def cornerObservation(b, p, own):
    dx, dy = p.x - (b.x if own else -b.x), p.y - abs(b.y)
    return dx >= -.24 and dy >= -.24 and math.hypot(dx, dy) <= corner_reach(p.x, p.y)


def placedBall(kind, b, p, own, seenAt, resumedAt):
    if (
        not math.isfinite(b.x)
        or not math.isfinite(b.y)
        or (not math.isfinite(seenAt))
        or (not math.isfinite(resumedAt))
        or (resumedAt <= 0.0)
        or (seenAt < resumedAt)
    ):
        return False
    x = -b.x if own else b.x
    y = abs(b.y)
    if kind == Kind_goalKick:
        return p.penX - 0.45 <= x <= p.x + 0.15 and y <= p.penY + 0.45
    if kind == Kind_corner:
        return cornerObservation(b, p, own)
    if kind == Kind_throwIn:
        return abs(b.x) <= p.x + 0.24 and p.y - 0.92 <= y <= p.y + 0.22
    if kind in (Kind_direct, Kind_indirect):
        return abs(b.x) <= p.x + 0.25 and y <= p.y + 0.25
    return False


@dataclass
class Layout(Record):
    slots: list = field(default_factory=lambda: [])
    tactic: int = 0
    intended: int = -1
    keeperStart: bool = False


def layout(kind, own, ball, p):
    defender = _utils_formation.Role_defender
    midfielder = _utils_formation.Role_midfielder
    forward = _utils_formation.Role_forward
    ourHalf = bool(ball.x <= 0.0)
    if own:
        _switch = kind
        while True:
            if _switch == Kind_goalKick:
                return Layout(
                    [
                        _utils_formation.Slot(_utils_team_play.Point(0.0, -p.y + 0.7), midfielder, 0),
                        _utils_formation.Slot(_utils_team_play.Point(-p.penX, -p.penY), defender, 1),
                        _utils_formation.Slot(_utils_team_play.Point(p.x * 0.5, p.circle), forward, 2),
                        _utils_formation.Slot(_utils_team_play.Point(0.0, 1.0), midfielder, 3),
                    ],
                    2,
                    keeperStart=True,
                )
            elif _switch == Kind_corner:
                return Layout(
                    [
                        _utils_formation.Slot(_utils_team_play.Point(p.circle, p.circle), midfielder, 0),
                        _utils_formation.Slot(_utils_team_play.Point(p.penX, p.penY), forward, 1),
                        _utils_formation.Slot(_utils_team_play.Point(-p.penX, 0.35), defender, 2),
                        _utils_formation.Slot(_utils_team_play.Point(p.penX, 0.0), midfielder, 3),
                    ],
                    2,
                    1,
                )
            elif _switch == Kind_throwIn:
                if ourHalf:
                    return Layout(
                        [
                            _utils_formation.Slot(_utils_team_play.Point(-p.circle, p.penY), midfielder, 0),
                            _utils_formation.Slot(_utils_team_play.Point(p.circle, -p.penY), midfielder, 1),
                            _utils_formation.Slot(_utils_team_play.Point(-p.penX, p.boxY), defender, 2),
                            _utils_formation.Slot(_utils_team_play.Point(p.penX, p.y - 0.2), forward, 3),
                        ],
                        2,
                        0,
                    )
                if ball.x <= p.x - 1.0:
                    return Layout(
                        [
                            _utils_formation.Slot(_utils_team_play.Point(p.circle, p.penY), midfielder, 0),
                            _utils_formation.Slot(_utils_team_play.Point(0.0, 0.0), midfielder, 1),
                            _utils_formation.Slot(_utils_team_play.Point(-0.5 * p.penX, 0.0), defender, 2),
                            _utils_formation.Slot(_utils_team_play.Point(p.penX, 0.0), forward, 3),
                        ],
                        2,
                        0,
                    )
                break
            else:
                break
            break
    else:
        _switch = kind
        while True:
            if _switch == Kind_goalKick:
                if ball.x < p.boxX - 1.0 or abs(ball.y) > p.boxY + 1.0:
                    break
                return Layout(
                    [
                        _utils_formation.Slot(_utils_team_play.Point(0.0, 0.0), midfielder, 0),
                        _utils_formation.Slot(_utils_team_play.Point(-p.x * 0.5, p.penY), defender, 1),
                        _utils_formation.Slot(_utils_team_play.Point(p.penX - 0.6, p.boxY), forward, 2),
                        _utils_formation.Slot(_utils_team_play.Point(-p.penX, -p.boxY), defender, 3),
                    ],
                    1,
                )
            elif _switch == Kind_corner:
                return Layout(
                    [
                        _utils_formation.Slot(_utils_team_play.Point(-p.penX, 0.45 * p.post), defender, 0),
                        _utils_formation.Slot(_utils_team_play.Point(-p.penX, p.penY), defender, 1),
                        _utils_formation.Slot(_utils_team_play.Point(-p.mark, -p.post), defender, 2),
                        _utils_formation.Slot(_utils_team_play.Point(-p.boxX, p.penY), defender, 3),
                    ],
                    1,
                )
            elif _switch == Kind_throwIn:
                if abs(ball.y) < p.penY:
                    break
                if ourHalf and ball.x >= -p.boxX:
                    return Layout(
                        [
                            _utils_formation.Slot(_utils_team_play.Point(-p.x * 0.5, 0.0), midfielder, 0),
                            _utils_formation.Slot(_utils_team_play.Point(-p.mark, p.boxY), defender, 1),
                            _utils_formation.Slot(_utils_team_play.Point(p.circle, 0.0), forward, 2),
                            _utils_formation.Slot(_utils_team_play.Point(-p.penX, -p.boxY), defender, 3),
                        ],
                        1,
                    )
                if not ourHalf and ball.x <= p.mark:
                    return Layout(
                        [
                            _utils_formation.Slot(_utils_team_play.Point(0.0, 0.0), midfielder, 0),
                            _utils_formation.Slot(
                                _utils_team_play.Point(-p.x * 0.5, p.y * 0.6),
                                defender,
                                1,
                            ),
                            _utils_formation.Slot(_utils_team_play.Point(p.x * 0.5, -p.post), forward, 2),
                            _utils_formation.Slot(_utils_team_play.Point(-p.penX, -p.boxY), defender, 3),
                        ],
                        1,
                    )
                break
            elif _switch == Kind_direct or _switch == Kind_indirect:
                if ourHalf and ball.x >= -p.penX and (abs(ball.y) <= p.penY + 1.0):
                    return Layout(
                        [
                            _utils_formation.Slot(
                                _utils_team_play.Point(-p.x * 0.5, p.boxY - 0.2),
                                midfielder,
                                0,
                            ),
                            _utils_formation.Slot(_utils_team_play.Point(-p.x * 0.7, p.post), defender, 1),
                            _utils_formation.Slot(_utils_team_play.Point(0.0, p.circle), forward, 2),
                            _utils_formation.Slot(_utils_team_play.Point(-p.x * 0.7, -p.post), defender, 3),
                        ],
                        1,
                    )
                if not ourHalf and ball.x <= p.penX and (abs(ball.y) <= p.penY):
                    return Layout(
                        [
                            _utils_formation.Slot(_utils_team_play.Point(p.x * 0.1, p.boxY), midfielder, 0),
                            _utils_formation.Slot(_utils_team_play.Point(-p.x * 0.4, p.boxY), defender, 1),
                            _utils_formation.Slot(_utils_team_play.Point(p.x * 0.2, -p.post), forward, 2),
                            _utils_formation.Slot(_utils_team_play.Point(-p.x * 0.6, -p.boxY), defender, 3),
                        ],
                        1,
                    )
                break
            else:
                break
            break
    if ball.x > 1.0:
        return Layout(
            [
                _utils_formation.Slot(_utils_team_play.Point(-p.penX + p.circle, 0.35), defender, 1),
                _utils_formation.Slot(_utils_team_play.Point(p.x * 0.5, 0.0), forward, 2),
                _utils_formation.Slot(_utils_team_play.Point(0.0, 1.0), midfielder, 3),
                _utils_formation.Slot(_utils_team_play.Point(-p.circle, -1.0), midfielder, 3),
            ],
            2,
        )
    return Layout(
        [
            _utils_formation.Slot(_utils_team_play.Point(-p.penX + p.circle, -p.post), defender, 1),
            _utils_formation.Slot(_utils_team_play.Point(p.x * 0.5, 0.0), forward, 2),
            _utils_formation.Slot(_utils_team_play.Point(-p.penX, p.post), defender, 3),
            _utils_formation.Slot(_utils_team_play.Point(-p.circle, 0.0), midfielder, 4),
        ],
        1,
    )


def wallTarget(kind, ball, pitch):
    # The dedicated wall has its own target on the ball-to-goal vector.
    towardMark = _utils_team_play.Point(-pitch.mark - ball.x, -ball.y)
    range_ = max(pitch.circle + 0.55, 3.2 if kind == Kind_goalKick else 1.3)
    dist = math.hypot(towardMark.x, towardMark.y)
    if dist < 0.01:
        return _utils_team_play.Point(ball.x - range_, ball.y)
    return _utils_team_play.Point(
        ball.x + divide(range_ * towardMark.x, dist),
        ball.y + divide(range_ * towardMark.y, dist),
    )


def throwInScreenLook(robot, ball, pitch, camera_half_view=None):
    """Keep the placed ball and the short inside receiving lane in one view."""
    bx, by = ball.x - robot.x, ball.y - robot.y
    ball_range = math.hypot(bx, by)
    if ball_range < pitch.circle + 0.35:
        return ball  # backing out of the exclusion circle
    # A short diagonal pass can advance towards our goal as it comes infield.
    # Looking at the same x as the thrower can instead steer *away* from the
    # receiver when the screen starts just goal-side of the ball (e.g. t=58.9).
    lane_x = max(-pitch.x, ball.x - pitch.circle)
    lx, ly = lane_x - robot.x, -robot.y
    if math.hypot(lx, ly) < 0.30:
        return ball
    bearing = math.atan2(by, bx)
    gap = _utils_team_play.angle(math.atan2(ly, lx) - bearing)
    # Leave 10° to the nearer calibrated image edge; retain the previous
    # conservative cap until the robot receives valid CameraInfo.
    limit = (
        math.radians(25.0)
        if camera_half_view is None
        else clamp(camera_half_view - math.radians(10.0), 0.0, math.radians(40.0))
    )
    separation = abs(gap)
    glance = min(separation * 0.5, max(math.radians(25.0), separation - math.radians(45.0)), limit)
    bearing += math.copysign(glance, gap)
    return _utils_team_play.Point(
        robot.x + ball_range * math.cos(bearing), robot.y + ball_range * math.sin(bearing)
    )


def cornerCover(roles, slot, anchor, p, opponents, departing=None):
    home = roles.slots[slot].home
    best = copy_value(home)
    bestCost = float("inf")
    for o in opponents:
        if (
            not _utils_active_player.finite(o)
            or o.x > -0.2 * p.x
            or o.x < -p.x
            or (abs(o.y) > p.y)
            or (_utils_team_play.distance(o, anchor) < p.circle + 0.35)
        ):
            continue
        owner = -1
        closest = float("inf")
        for i in roles.indices:
            d = _utils_team_play.distance(roles.slots[i].home, o)
            if d < closest or (d == closest and i < owner):
                closest = d
                owner = i
        if owner != slot or closest > 2.2:
            continue
        range_ = _utils_team_play.distance(o, anchor)
        mark = _utils_team_play.Point(
            o.x + divide(0.55 * (anchor.x - o.x), range_),
            o.y + divide(0.55 * (anchor.y - o.y), range_),
        )
        cost = 0.6 * closest + _utils_team_play.distance(o, _utils_team_play.Point(-p.x, 0.0))
        if cost >= bestCost:
            continue
        bestCost = cost
        limit = 0.6 if slot == 2 else 0.9
        gain = min(1.0, divide(limit, max(0.001, _utils_team_play.distance(mark, home))))
        best = _utils_team_play.Point(home.x + gain * (mark.x - home.x), home.y + gain * (mark.y - home.y))
    if math.isfinite(bestCost) or slot not in (0, 1) or not all(i in roles.indices for i in (0, 1, 2)):
        return best
    side = math.copysign(1.0, anchor.y)
    if slot == 1:
        # A receiver up the touchline is often behind this defender. If
        # the centre and far post are covered, screen the outlet a step
        # beyond the box. Stay close enough to return for an inside pass.
        width = max(0.0, side * (anchor.y - home.y))
        best.x += min(0.80, 0.22 * (p.x - p.penX))
        shift = min(0.35, width * 0.25)
        best.y += side * shift
    if departing is not None and departing.x - anchor.x > 0.4:
        # The caller verified fresh, directed travel. Slide laterally
        # to cover its crossing, never chasing it toward the taker.
        slope = (departing.y - anchor.y) / (departing.x - anchor.x)
        crossing = side * (anchor.y + (best.x - anchor.x) * slope)
        if slot == 1:
            best.y = home.y + side * clamp(crossing - side * home.y, -0.65, min(0.9, width))
        elif 0.0 <= crossing <= p.penY + 0.25:
            # On an inside pass the central screen closes the return
            # shooting lane, without following the wide player to the line.
            best.y = side * clamp(crossing * 0.6, 0.0, p.post + 0.20)
    return best


def restartBallLeaving(anchor, ball, v, age, p):
    """Fresh, directed travel justifies a gaze change; only the referee releases play."""
    if (
        not (age >= 0.0 and age <= 0.23)
        or not _utils_active_player.finite(ball)
        or (not _utils_active_player.finite(v))
        or (abs(ball.x) > p.x + 0.15)
        or (abs(ball.y) > p.y + 0.15)
    ):
        return False
    delta = _utils_team_play.Point(ball.x - anchor.x, ball.y - anchor.y)
    speed = math.hypot(v.x, v.y)
    range_ = math.hypot(delta.x, delta.y)
    return bool(
        range_ >= 0.3
        and speed >= 0.55
        and (_utils_team_play.dot(delta, v) > 0.78 * range_ * speed)
        and (abs(delta.x * v.y - delta.y * v.x) < 0.65 * speed)
    )


@dataclass
class CornerSecondBall(Record):
    slot: int = -1
    mark: _utils_team_play.Point = field(default_factory=lambda: _utils_team_play.Point())
    lastMoving: float = -1.0
    releasedAt: float = -1.0

    def observe(self, coverSlot, target, now):
        if (coverSlot == 0 or coverSlot == 1) and _utils_active_player.finite(target) and math.isfinite(now):
            replace(self, CornerSecondBall(coverSlot, target, now, -1.0))

    def release(self, now):
        if self.slot < 0 or not math.isfinite(now) or now < self.lastMoving or (now - self.lastMoving > 0.6):
            replace(self, CornerSecondBall())
        else:
            self.releasedAt = now

    def pending(self, now, freshBall, ball, boxFront, halfWidth):
        ball = copy_value(ball)
        if self.slot < 0:
            return False
        if (
            self.releasedAt < 0.0
            or not math.isfinite(now)
            or now < self.releasedAt
            or (now - self.releasedAt > 3.5)
            or (
                freshBall
                and (
                    not _utils_active_player.finite(ball)
                    or ball.x > boxFront + 0.75
                    or abs(ball.y) > halfWidth
                )
            )
        ):
            replace(self, CornerSecondBall())
            return False
        return bool(freshBall)


CornerSecondBall_observe = CornerSecondBall.observe
CornerSecondBall_release = CornerSecondBall.release
CornerSecondBall_pending = CornerSecondBall.pending


def opponentGoalKickWall(ball, pitch):
    # Reserve the likely pressing position even while our receiver occludes
    # it. FreeKickWall places a player along the line to its own penalty mark.
    wall = wallTarget(Kind_goalKick, _utils_team_play.Point(-ball.x, -ball.y), pitch)
    return _utils_team_play.Point(-wall.x, -wall.y)


@dataclass
class WallCandidate(Record):
    id_: int = 0
    pose: _utils_team_play.Point = field(default_factory=lambda: _utils_team_play.Point())
    yaw: float = 0.0
    seesPlacement: bool = False


def wallProposal(players, incumbent, ball, pitch):
    heading = math.atan2(ball.y, ball.x + pitch.mark)
    reference = _utils_team_play.Point(ball.x - 1.1 * math.cos(heading), ball.y - 1.1 * math.sin(heading))
    best = 0
    time = float("inf")
    for p in players:
        bid = (
            _utils_active_player.reachPose(
                p.pose,
                p.yaw,
                reference,
                heading,
                _utils_active_player.kElectionWalkRate,
            )
            + (0.0 if p.seesPlacement else 3.0)
            - (_utils_active_player.stability if p.id_ == incumbent else 0.0)
        )
        if bid < time or (bid == time and p.id_ < best):
            best = p.id_
            time = bid
    return best


def agreedWall(players, incumbent, proposals, electorate):

    for player in players:
        if proposals.count(player.id_) > electorate // 2:
            return player.id_
    return incumbent if any(p.id_ == incumbent for p in players) else 0


@dataclass
class FreeKickWall(Record):
    point: _utils_team_play.Point = field(default_factory=lambda: _utils_team_play.Point())
    valid: bool = False

    def update(self, kind, ball, pitch):
        ball = copy_value(ball)
        target = wallTarget(kind, ball, pitch)
        change = _utils_team_play.Point(target.x - self.point.x, target.y - self.point.y)
        dir_ = math.atan2(-ball.y, -pitch.mark - ball.x)
        along = _utils_team_play.Point(math.cos(dir_), math.sin(dir_))
        if (
            not self.valid
            or abs(_utils_team_play.dot(change, along)) > 0.5
            or abs(_utils_team_play.dot(change, _utils_team_play.Point(-along.y, along.x))) > 0.3
        ):
            self.point = copy_value(target)
            self.valid = True
        return copy_value(self.point)


FreeKickWall_update = FreeKickWall.update


def directAllowed(kind):
    # IndirectKickProvider resets on kick-ins and indirect free kicks,
    # whereas goal kicks, corners, and direct free kicks may go straight in.
    return bool(kind == Kind_goalKick or kind == Kind_corner or kind == Kind_direct)


def waitRating(elapsed, secondsRemaining):
    # PassToTeammate tapers the 0.7 target quality to zero by state end.
    total = elapsed + max(0, secondsRemaining)
    return max(
        0.01,
        0.7 * (1.0 - clamp(divide(elapsed, total), 0.0, 1.0) if total > 0.0 else 1.0),
    )


def kickInReplyWindow(
    halfSeconds, restartSeconds, sinceFirstOffer, hasReceiver, ready, *, sinceChange=None, stagedWait=0.0
):
    reserve = 7.0
    if (
        not hasReceiver
        or ready
        or halfSeconds <= reserve
        or (restartSeconds <= reserve)
        or (not sinceFirstOffer >= 0.0)
    ):
        return False
    budget = min(2.7, 0.1 * halfSeconds)
    # A late lane change invalidates the old ACK. Give the replacement
    # time to turn and reply, but don't let repeated changes reset the
    # normal four-second wait indefinitely or consume the kick reserve.
    if stagedWait >= 5.5:
        return False
    if sinceChange is not None and stagedWait > 0.0 and 0.0 <= sinceChange < sinceFirstOffer:
        return sinceChange < budget
    return sinceFirstOffer < budget


def goalKickOutlets(layout, ball, maxTravel, pitch):
    """Bring both midfielders within rollout range, on opposite sides of the wall."""
    # Positive-side template, mirrored by assign(). The secondary outlet
    # is a covering defender at the far edge of the penalty area.
    reach = clamp(maxTravel - 0.35, 1.6, min(pitch.x, 4.75))
    # The near-side player stays level with the edge of the wall, so a
    # wider pass can still beat it when the long diagonal is marked.
    for slot, angle in ((0, -math.radians(46.0)), (3, math.radians(56.0))):
        layout.slots[slot].home = _utils_team_play.Point(
            min(pitch.x - 0.8, ball.x + reach * math.cos(angle)),
            clamp(ball.y + reach * math.sin(angle), -pitch.y + 0.8, pitch.y - 0.8),
        )
    layout.slots[1].home = _utils_team_play.Point(-pitch.penX + 0.20, -min(pitch.y - 0.8, 0.65 * pitch.penY))


def passOutlet(ball, home, maxTravel, pitch, goalKick):
    ball = copy_value(ball)
    home = copy_value(home)
    # Reserve one rated role as a practical, in-bounds outlet when its
    # native home is beyond the current carpet's maximum rolling distance.
    border = 0.8

    def clip(p):
        return _utils_team_play.Point(
            clamp(p.x, -pitch.x + border, pitch.x - border),
            clamp(p.y, -pitch.y + border, pitch.y - border),
        )

    radius = clamp(maxTravel - 0.65, 1.8, 4.5)
    aim = math.atan2(home.y - ball.y, home.x - ball.x)
    best = clip(home)
    cost = float("inf")
    for turn in [
        0.0,
        0.26,
        -0.26,
        0.52,
        -0.52,
        0.79,
        -0.79,
        1.05,
        -1.05,
        1.57,
        -1.57,
        2.35,
        -2.35,
        3.14,
    ]:
        candidate = clip(
            _utils_team_play.Point(
                ball.x + radius * math.cos(aim + turn),
                ball.y + radius * math.sin(aim + turn),
            )
        )
        range_ = _utils_team_play.distance(candidate, ball)
        if range_ > maxTravel - 0.2 or range_ < 1.6 or (goalKick and candidate.x < ball.x + 0.65):
            continue
        value = _utils_team_play.distance(candidate, home) + 0.45 * abs(turn)
        if value < cost:
            cost = value
            best = copy_value(candidate)
    return copy_value(best)


def legalSupport(desired, ball, f, radius):

    def clip(p):
        return _utils_team_play.Point(
            clamp(p.x, -f.x + 0.28, f.x - 0.28), clamp(p.y, -f.y + 0.28, f.y - 0.28)
        )

    desired = clip(desired)
    if _utils_team_play.distance(desired, ball) >= radius:
        return desired
    best = desired
    cost = 1000000.0
    i = 0
    while i < 32:
        a = divide(i * 6.283185307179586, 32.0)
        p = clip(
            _utils_team_play.Point(
                ball.x + (radius + 0.08) * math.cos(a),
                ball.y + (radius + 0.08) * math.sin(a),
            )
        )
        if _utils_team_play.distance(p, ball) < radius:
            i += 1
            continue
        d = _utils_team_play.distance(p, desired)
        if d < cost:
            cost = d
            best = p
        i += 1
    return best


def keepClearOnRoute(from_, to, ball, pitch, radius):
    seg = _utils_team_play.Point(to.x - from_.x, to.y - from_.y)
    len2 = _utils_team_play.dot(seg, seg)
    start = _utils_team_play.distance(from_, ball)
    if start < radius:
        return legalSupport(from_, ball, pitch, radius + 0.06)
    if len2 < 0.02:
        return copy_value(to)
    t = clamp(
        divide(
            _utils_team_play.dot(_utils_team_play.Point(ball.x - from_.x, ball.y - from_.y), seg),
            len2,
        ),
        0.0,
        1.0,
    )
    if (
        _utils_team_play.distance(_utils_team_play.Point(from_.x + t * seg.x, from_.y + t * seg.y), ball)
        > radius - 0.04
    ):
        return copy_value(to)
    a = math.atan2(from_.y - ball.y, from_.x - ball.x)
    best = copy_value(from_)
    cost = 1000000000.0
    for turn in [-0.5, 0.5, -0.85, 0.85]:
        p = legalSupport(
            _utils_team_play.Point(
                ball.x + (radius + 0.24) * math.cos(a + turn),
                ball.y + (radius + 0.24) * math.sin(a + turn),
            ),
            ball,
            pitch,
            radius + 0.09,
        )
        step = _utils_team_play.Point(p.x - from_.x, p.y - from_.y)
        step2 = _utils_team_play.dot(step, step)
        if step2 < 0.02:
            continue
        q = clamp(
            divide(
                _utils_team_play.dot(_utils_team_play.Point(ball.x - from_.x, ball.y - from_.y), step),
                step2,
            ),
            0.0,
            1.0,
        )
        if (
            _utils_team_play.distance(
                _utils_team_play.Point(from_.x + q * step.x, from_.y + q * step.y), ball
            )
            < radius - 0.04
        ):
            continue
        d = _utils_team_play.distance(to, p) + 0.18 * _utils_team_play.distance(from_, p)
        if d < cost:
            best = copy_value(p)
            cost = d
    return copy_value(best)


@dataclass
class DefenseArea(Record):
    pitch: Pitch = field(default_factory=lambda: Pitch())
    ball: _utils_team_play.Point = field(default_factory=lambda: _utils_team_play.Point())
    radius: float = 0.0
    front: float = 0.0
    side: float = 0.0
    box: bool = False

    def __init__(self, kind, placement, p, known=True):
        self.pitch = p
        self.ball = copy_value(placement)
        self.radius = restart_clearance(p.circle) if known else 0.0
        self.front = p.penX - 0.16
        self.side = p.penY + 0.16
        self.box = kind == Kind_goalKick or (known and placement.x >= p.penX and (abs(placement.y) <= p.penY))

    def inBox(self, p):
        return bool(self.box and p.x > self.front and (abs(p.y) < self.side))

    def legal(self, p):
        return bool(not self.inBox(p) and _utils_team_play.distance(p, self.ball) >= self.radius)

    def segment(self, a, b):
        delta = _utils_team_play.Point(b.x - a.x, b.y - a.y)
        norm = _utils_team_play.dot(delta, delta)
        t = (
            clamp(
                divide(
                    _utils_team_play.dot(
                        _utils_team_play.Point(self.ball.x - a.x, self.ball.y - a.y),
                        delta,
                    ),
                    norm,
                ),
                0.0,
                1.0,
            )
            if norm > 1e-09
            else 0.0
        )
        if _utils_team_play.distance(
            _utils_team_play.Point(a.x + t * delta.x, a.y + t * delta.y), self.ball
        ) + 1e-06 < min(self.radius, _utils_team_play.distance(a, self.ball)):
            return False
        if not self.box or self.inBox(a):
            return True
        # when inside, a straight segment exits the convex area once
        first = 0.0
        last = 1.0

        def cut(start, direction, limit):
            nonlocal first, last
            if abs(direction) < 1e-09:
                return start > limit
            cross = divide(limit - start, direction)
            if direction > 0.0:
                first = max(first, cross)
            else:
                last = min(last, cross)
            return first < last

        return bool(
            not (
                cut(a.x, delta.x, self.front)
                and cut(a.y, delta.y, -self.side)
                and cut(-a.y, -delta.y, -self.side)
            )
        )

    def route(self, from_, desired):

        def clip(p):
            return _utils_team_play.Point(
                clamp(p.x, -self.pitch.x + 0.28, self.pitch.x - 0.28),
                clamp(p.y, -self.pitch.y + 0.28, self.pitch.y - 0.28),
            )

        desired = clip(desired)
        if self.legal(desired) and self.segment(from_, desired):
            return desired
        nodes = []

        def add(p):
            p = clip(p)
            if self.legal(p):
                nodes.append(p)

        add(desired)
        margin = 0.08
        if self.box:
            for y in [
                clamp(desired.y, -self.side, self.side),
                clamp(from_.y, -self.side, self.side),
                self.side + margin,
                -self.side - margin,
            ]:
                add(_utils_team_play.Point(self.front - margin, y))
            for edge in [self.side + margin, -self.side - margin]:
                add(_utils_team_play.Point(from_.x, edge))
                add(_utils_team_play.Point(desired.x, edge))
        if self.radius > 0.0:
            i = 0
            while i < 24:
                a = divide(i * 6.283185307179586, 24.0)
                add(
                    _utils_team_play.Point(
                        self.ball.x + (self.radius + 0.12) * math.cos(a),
                        self.ball.y + (self.radius + 0.12) * math.sin(a),
                    )
                )
                i += 1
        if not nodes:
            return copy_value(from_)

        target = min(range(len(nodes)), key=lambda i: _utils_team_play.distance(nodes[i], desired))
        if self.segment(from_, nodes[target]):
            return nodes[target]
        distanceTo = [math.inf] * len(nodes)
        visited = [False] * len(nodes)
        distanceTo[target] = 0.0
        best = float("inf")
        waypoint = copy_value(from_)
        step = 0
        while step < len(nodes):
            next_ = len(nodes)
            i = 0
            while i < len(nodes):
                if not visited[i] and (next_ == len(nodes) or distanceTo[i] < distanceTo[next_]):
                    next_ = i
                i += 1
            if next_ == len(nodes) or distanceTo[next_] >= best:
                break
            visited[next_] = True
            cost = distanceTo[next_] + _utils_team_play.distance(from_, nodes[next_])
            if cost < best and self.segment(from_, nodes[next_]):
                best = cost
                waypoint = nodes[next_]
            i = 0
            while i < len(nodes):
                if not visited[i]:
                    cost = distanceTo[next_] + _utils_team_play.distance(nodes[next_], nodes[i])
                    if cost < distanceTo[i] and self.segment(nodes[next_], nodes[i]):
                        distanceTo[i] = cost
                i += 1
            step += 1
        if (
            not math.isfinite(best)
            and abs(from_.y) > self.pitch.y
            and _utils_team_play.distance(from_, self.ball) < self.radius
        ):
            # A player outside the touchline can be trapped behind a newly
            # placed kick-in. Every clipped node may initially get closer to
            # the ball. Move parallel to the line first, then rejoin the
            # normal graph. Never increase the distance outside the field.
            for sign in (-1.0, 1.0):
                exit_ = _utils_team_play.Point(self.ball.x + sign * (self.radius + 0.12), from_.y)
                if abs(exit_.x) > self.pitch.x - 0.28:
                    continue
                if self.legal(exit_) and self.segment(from_, exit_):
                    cost = _utils_team_play.distance(from_, exit_) + _utils_team_play.distance(exit_, desired)
                    if cost < best:
                        best, waypoint = cost, exit_
        return waypoint


DefenseArea_inBox = DefenseArea.inBox
DefenseArea_legal = DefenseArea.legal
DefenseArea_segment = DefenseArea.segment
DefenseArea_route = DefenseArea.route


def yieldPassLane(from_, to, ball, target, pitch):
    length = _utils_team_play.distance(ball, target)
    if length < 1.0:
        return copy_value(to)
    ray = _utils_team_play.Point(divide(target.x - ball.x, length), divide(target.y - ball.y, length))
    normal = _utils_team_play.Point(-ray.y, ray.x)

    def coordinates(p):
        p = _utils_team_play.Point(p.x - ball.x, p.y - ball.y)
        return _utils_team_play.Point(_utils_team_play.dot(p, ray), _utils_team_play.dot(p, normal))

    start = coordinates(from_)
    end = coordinates(to)
    if max(start.x, end.x) < 0.4 or min(start.x, end.x) > length:
        return copy_value(to)
    # Keep the current side when moving toward a support slot that would
    # cross the announced ray. Widen the corridor with distance to allow
    # for heading error and pose uncertainty on K1.
    side = math.copysign(1.0, start.y if abs(start.y) > 0.08 else end.y)
    width = 0.49 + 0.1 * clamp(max(start.x, end.x), 0.4, 5.0)
    if start.y * side >= width and end.y * side >= width:
        return copy_value(to)
    inside = bool(start.x >= 0.4 and start.x <= length and (abs(start.y) < width))
    along = start.x if inside else clamp(end.x, 0.4, length)
    center = _utils_team_play.Point(ball.x + along * ray.x, ball.y + along * ray.y)
    return legalSupport(
        _utils_team_play.Point(
            center.x + side * (width + 0.1) * normal.x,
            center.y + side * (width + 0.1) * normal.y,
        ),
        ball,
        pitch,
        1.05,
    )


stagingClearance = 0.5
stagingOffset = 0.6


def clipToCarpet(p, pitch):
    return _utils_team_play.Point(
        clamp(p.x, -pitch.x - 0.7, pitch.x + 0.7),
        clamp(p.y, -pitch.y - 0.7, pitch.y + 0.7),
    )


def outsideCornerPocket(p, ball, pitch):
    # If the exclusion circle meets both outer edges, the small area past
    # both edges of the ball cannot be reached from the field side.
    room = stagingClearance + 0.03
    return bool(
        pitch.x + 0.7 - abs(ball.x) < room
        and pitch.y + 0.7 - abs(ball.y) < room
        and ((p.x - ball.x) * ball.x > 0.0)
        and ((p.y - ball.y) * ball.y > 0.0)
    )


def waitingPose(ball, heading, pitch):
    ball = copy_value(ball)

    # GoToBallWaitAndKick places the robot behind the ball, facing the goal.
    # Leave another 100 mm for K1 walking feet before transferring to the kick.
    def pose(a):
        return clipToCarpet(
            _utils_team_play.Point(
                ball.x - stagingOffset * math.cos(a),
                ball.y - stagingOffset * math.sin(a),
            ),
            pitch,
        )

    best = pose(heading)

    def valid(p):
        return _utils_team_play.distance(p, ball) >= stagingClearance + 0.04 and (
            not outsideCornerPocket(p, ball, pitch)
        )

    # At a corner a small field-pose error can put part of the ideal waiting
    # pose beyond the carpet. Shift sideways just enough to keep clear.
    if valid(best):
        return copy_value(best)
    for a in [0.2, 0.4, 0.6, 0.8, 1.05, 1.3, 1.57]:
        for side in [1, -1]:
            alternate = pose(heading + side * a)
            if valid(alternate):
                return copy_value(alternate)
            if not outsideCornerPocket(alternate, ball, pitch) and (
                outsideCornerPocket(best, ball, pitch)
                or _utils_team_play.distance(alternate, ball) > _utils_team_play.distance(best, ball)
            ):
                best = copy_value(alternate)
    return copy_value(best)


def stagingSegmentClearance(from_, to, ball):
    # Read-only, called for every candidate edge. Avoid allocating six
    # temporary points and their deepcopy dictionaries per obstacle.
    dx, dy = to.x - from_.x, to.y - from_.y
    len2 = dx * dx + dy * dy
    t = 0.0
    if len2 > 1e-9:
        t = ((ball.x - from_.x) * dx + (ball.y - from_.y) * dy) / len2
        t = min(1.0, max(0.0, t))
    return math.hypot(from_.x + t * dx - ball.x, from_.y + t * dy - ball.y)


def waitingPoseReached(from_, target, ball, error, alreadyWaiting):
    return bool(
        _utils_team_play.distance(from_, ball) >= stagingClearance
        and _utils_team_play.distance(from_, target) < (0.23 if alreadyWaiting else 0.16)
        and (abs(error) < (30.0 if alreadyWaiting else 20.0) * 0.0174532925199433)
    )


def isStagingWaypoint(next_, destination):
    return bool(_utils_team_play.distance(next_, destination) > 0.02)


def stagingHeading(from_, waypoint, target, ball, finalHeading):
    # WalkToPoseEngine keeps the target of interest within ±40 degrees of
    # the travel heading, then interpolates to the final pose over 300–500 mm.
    range_ = _utils_team_play.distance(from_, target)
    if range_ <= 0.3 or _utils_team_play.distance(from_, ball) < 0.02:
        return finalHeading
    focus = math.atan2(ball.y - from_.y, ball.x - from_.x)
    travel = (
        focus
        if _utils_team_play.distance(from_, waypoint) < 0.025
        else math.atan2(waypoint.y - from_.y, waypoint.x - from_.x)
    )
    focusCone = 0.6981317007977318
    heading = focus + clamp(_utils_team_play.angle(travel - focus), -focusCone, focusCone)
    return _utils_team_play.angle(
        finalHeading
        + clamp(divide(range_ - 0.3, 0.2), 0.0, 1.0) * _utils_team_play.angle(heading - finalHeading)
    )


class _Node(NamedTuple):
    x: float
    y: float


_STAGING_OFFSETS = tuple(
    (r * math.cos(i * (math.tau / 24)), r * math.sin(i * (math.tau / 24)))
    for r in (0.70, 1.15)
    for i in range(24)
)


@lru_cache(maxsize=16)
def _staging_nodes(bx, by, half_length, half_width, outer):
    """Immutable circle geometry only. Never share obstacle costs or routes."""
    pitch, ball = _Node(half_length, half_width), _Node(bx, by)
    points = []
    for dx, dy in _STAGING_OFFSETS[: 48 if outer else 24]:
        p = clipToCarpet(_Node(bx + dx, by + dy), pitch)
        if (
            not outsideCornerPocket(p, ball, pitch)
            and _utils_team_play.distance(p, ball) >= stagingClearance + 0.035
        ):
            points.append(_Node(p.x, p.y))
    return tuple(points)


def approachWaitingPose(from_, target, ball, pitch, side, obstacles=()):
    """Return the next waypoint and the detour side to retain for the next frame."""

    nearby = [o for o in obstacles if _utils_team_play.distance(o, ball) <= 3.5]

    def obstacleCost(a, b):
        cost = 0.0
        for o in nearby:
            clearance = stagingSegmentClearance(a, b, o)
            # Soft cost: a player next to us must not prevent retreating.
            cost += 3.2 * clamp(divide(0.8 - clearance, 0.56), 0.0, 1.0)
        return cost

    directClear = bool(stagingSegmentClearance(from_, target, ball) >= stagingClearance)
    if directClear and obstacleCost(from_, target) < 0.2:
        return copy_value(target), 0
    range_ = _utils_team_play.distance(from_, ball)
    inside = bool(range_ < stagingClearance)
    start = (
        math.atan2(from_.y - ball.y, from_.x - ball.x)
        if range_ > 0.001
        else math.atan2(target.y - ball.y, target.x - ball.x)
    )
    nodes = (target, *_staging_nodes(ball.x, ball.y, pitch.x, pitch.y, bool(obstacles)))
    count = len(nodes)
    if inside:
        escape = from_
        cost = float("inf")
        i = 1
        while i < count:
            if stagingSegmentClearance(from_, nodes[i], ball) < range_ - 1e-06:
                i += 1
                continue
            yaw = math.atan2(nodes[i].y - ball.y, nodes[i].x - ball.x)
            score = (
                abs(_utils_team_play.angle(yaw - start))
                + 0.16 * _utils_team_play.distance(nodes[i], target)
                + obstacleCost(from_, nodes[i])
            )
            if score < cost:
                cost = score
                escape = nodes[i]
            i += 1
        return _utils_team_play.Point(escape.x, escape.y), side
    # Search both sides of the exclusion circle all the way to the target.
    # A greedy next point can lead into a dead end after carpet clipping.
    remain = [float("inf")] * count
    remain[0] = 0.0
    visited = [False] * count
    step = 0
    while step < count:
        node = -1
        i = 0
        while i < count:
            if not visited[i] and math.isfinite(remain[i]) and (node < 0 or remain[i] < remain[node]):
                node = i
            i += 1
        if node < 0:
            break
        visited[node] = True
        i = 1
        while i < count:
            if visited[i] or remain[node] >= remain[i]:
                i += 1
                continue
            # A non-negative obstacle penalty cannot improve a path
            # already longer than the best one to this node.
            length = remain[node] + _utils_team_play.distance(nodes[node], nodes[i])
            if (
                length < remain[i]
                and stagingSegmentClearance(nodes[node], nodes[i], ball) >= stagingClearance
            ):
                remain[i] = min(remain[i], length + obstacleCost(nodes[i], nodes[node]))
            i += 1
        step += 1
    best = target if directClear else from_
    bestSide = side
    cost = (
        _utils_team_play.distance(from_, target) + obstacleCost(from_, target)
        if directClear
        else float("inf")
    )
    i = 1
    while i < count:
        advance = _utils_team_play.distance(from_, nodes[i])
        if advance < 0.04 or stagingSegmentClearance(from_, nodes[i], ball) < stagingClearance:
            i += 1
            continue
        yaw = math.atan2(nodes[i].y - ball.y, nodes[i].x - ball.x)
        turn = -1 if _utils_team_play.angle(yaw - start) < 0.0 else 1
        score = advance + remain[i] + obstacleCost(from_, nodes[i]) + (0.11 if side and turn != side else 0.0)
        if score < cost:
            cost = score
            best = nodes[i]
            bestSide = turn
        i += 1
    return _utils_team_play.Point(best.x, best.y), bestSide
