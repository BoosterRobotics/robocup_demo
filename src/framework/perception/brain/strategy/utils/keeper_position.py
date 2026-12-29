"""Python implementation of utils/keeper_position. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from .._runtime import Record, clamp, copy_value, dataclass, divide, field, math
from . import active_player as _utils_active_player
from . import pass_plan as _utils_pass_plan
from . import team_play as _utils_team_play


@dataclass
class Pose(Record):
    point: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    yaw: float = 0.0


@dataclass
class Shot(Record):
    line: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    seconds: float = 0.0
    valid: bool = False


def timeAtX(ball, velocity, x, friction):
    ball = copy_value(ball)
    velocity = copy_value(velocity)
    if velocity.x >= -0.1 or x > ball.x:
        return float("inf")
    speed = math.hypot(velocity.x, velocity.y)
    travel = divide((x - ball.x) * speed, velocity.x)
    remaining = speed * speed - 2.0 * max(0.05, friction) * travel
    if remaining <= 0.0:
        return float("inf")
    return divide(2.0 * travel, speed + math.sqrt(remaining))


def ownGoalShot(ball, velocity, goalX, halfGoal, decay):
    ball = copy_value(ball)
    velocity = copy_value(velocity)
    if not _utils_active_player.finite(ball) or not _utils_active_player.finite(
        velocity
    ):
        return Shot()
    time = timeAtX(ball, velocity, goalX, decay)
    if not math.isfinite(time) or time > 3.0:
        return Shot()
    y = ball.y + divide((goalX - ball.x) * velocity.y, velocity.x)
    return Shot(_utils_team_play.Point(goalX, y), time, bool(abs(y) < halfGoal + 0.06))


@dataclass
class Block(Record):
    pose: Pose = field(default_factory=lambda: Pose())
    seconds: float = 0.0
    reachable: bool = False


def goalBlock(
    shot,
    ball,
    velocity,
    robot,
    yaw,
    halfGoal,
    areaLength,
    decay,
    limits=copy_value(_utils_pass_plan.kK1WalkLimits),
):
    shot = copy_value(shot)
    ball = copy_value(ball)
    velocity = copy_value(velocity)
    robot = copy_value(robot)
    limits = copy_value(limits)
    goalX = shot.line.x
    heading = math.atan2(-velocity.y, -velocity.x)
    goalSideX = goalX + 0.31
    baseline = max(goalSideX, goalX + areaLength - 0.15)
    sameDepth = clamp(robot.x, goalSideX, baseline)
    # Hold the guard baseline while a shot estimate settles. Faster shots
    # are covered at our current depth; if the ball has passed that depth
    # the fallback goes back toward the line.
    fast = bool(velocity.x < -3.2 and shot.seconds < 1.35)
    fallbackX = sameDepth if fast and sameDepth < ball.x - 0.09 else goalSideX
    fallbackY = (
        shot.line.y + divide((fallbackX - goalX) * velocity.y, velocity.x)
        if shot.valid
        else shot.line.y
    )
    best = Block(
        Pose(
            _utils_team_play.Point(
                fallbackX, clamp(fallbackY, -halfGoal - 0.12, halfGoal + 0.12)
            ),
            heading,
        )
    )
    if not shot.valid:
        return copy_value(best)
    # An unreachable primary block is still urgent. Pass the time to the
    # last safe goal-line stance rather than falling back to guard speed.
    # When the ball has passed that stance, use the remaining goal ETA.
    lastSafeTime = timeAtX(ball, velocity, best.pose.point.x, decay)
    best.seconds = min(
        shot.seconds,
        (
            lastSafeTime
            if math.isfinite(lastSafeTime) and lastSafeTime > 0.05
            else shot.seconds
        ),
    )
    latestDepth = (sameDepth if fast else baseline) + 0.19 * math.cos(heading)
    x = min(ball.x - 0.06, latestDepth)
    while x > goalX + 0.28:
        time = timeAtX(ball, velocity, x, decay)
        if not math.isfinite(time) or time < 0.05 or time > 2.0:
            x -= 0.1
            continue
        hit = _utils_team_play.Point(
            x, ball.y + divide((x - ball.x) * velocity.y, velocity.x)
        )
        # Keep the footprint in front of the line. The final choice of
        # swing leg and toe offset belongs to InterceptBall in MotionCore.
        stance = _utils_team_play.Point(
            max(goalX + 0.21, hit.x - 0.19 * math.cos(heading)),
            hit.y - 0.19 * math.sin(heading),
        )
        diff = _utils_team_play.Point(stance.x - robot.x, stance.y - robot.y)
        lateral = abs(-math.sin(yaw) * diff.x + math.cos(yaw) * diff.y)
        longitudinal = math.cos(yaw) * diff.x + math.sin(yaw) * diff.y
        xRate = max(0.01, min(limits.forward, 0.58 if longitudinal < 0.0 else 1.1))
        reach = math.hypot(
            divide(max(0.0, abs(longitudinal) - 0.1), xRate),
            divide(
                max(0.0, lateral - 0.12), _utils_pass_plan.interceptLateralReach(limits)
            ),
        )
        if reach + 0.07 <= time and abs(stance.y) <= halfGoal + 0.55:
            return Block(Pose(copy_value(stance), heading), time, True)
        x -= 0.1
    return copy_value(best)


def coverInsteadOfChase(ball, keeper, opponentRange, goalX, goalAreaLength, committed):
    ball = copy_value(ball)
    keeper = copy_value(keeper)
    if (
        not _utils_active_player.finite(ball)
        or not _utils_active_player.finite(keeper)
        or (not opponentRange <= 1.3)
    ):
        return False
    range_ = _utils_team_play.distance(keeper, ball)
    if ball.x < goalX + 0.55 and range_ < 0.65:
        return False
    # immediate goal-mouth touch
    goalSide = bool(keeper.x < ball.x - 0.06)
    if (
        goalSide
        and range_ < (0.4 if committed else 0.35)
        and (opponentRange >= range_ - 0.05)
    ):
        return False
    # a reachable clearance, not a race to the ball
    ourTravel = max(0.0, range_ - 0.2)
    theirTravel = max(0.0, opponentRange - 0.2)
    return bool(
        ourTravel + (0.08 if committed else 0.18) >= theirTravel
        or (not goalSide and keeper.x > goalX + goalAreaLength - 0.15)
    )


def blockWalk(x, y, turn, seconds, limits):
    limits = copy_value(limits)
    walk = _utils_pass_plan.interceptWalk(x, y, turn, seconds, limits)
    if (
        seconds >= 0.95
        or abs(y) <= 0.18
        or abs(turn) >= 1.05
        or (limits.lateral <= 0.0)
    ):
        return copy_value(walk)
    urgency = (
        clamp(divide(0.95 - seconds, 0.55), 0.0, 1.0)
        * clamp(divide(abs(y) - 0.18, 0.28), 0.0, 1.0)
        * clamp(divide(1.05 - abs(turn), 0.6), 0.0, 1.0)
    )
    gain = clamp(divide(1.0, max(0.3, seconds - 0.1)), 1.45, 3.3)
    near = bool(seconds < 0.38 and abs(x) < 0.3)
    xLimit = max(
        0.0,
        min(
            limits.forward,
            (0.18 if near else 0.58) if x < 0.0 else 0.26 if near else 1.1,
        ),
    )
    vy = clamp(gain * 1.2 * y, -limits.lateral, limits.lateral)
    ratio = divide(vy, limits.lateral)
    vxLimit = xLimit * math.sqrt(max(0.0, 1.0 - ratio * ratio))
    vx = 0.0 if abs(x) < 0.045 else clamp(gain * x, -vxLimit, vxLimit)
    return _utils_pass_plan.FocusWalk(
        walk.vx + urgency * (vx - walk.vx),
        walk.vy + urgency * (vy - walk.vy),
        walk.yaw * (1.0 - 0.75 * urgency),
    )


def needsRecovery(ball, keeper, guard, goalX, penaltyLength):
    ball = copy_value(ball)
    keeper = copy_value(keeper)
    guard = copy_value(guard)
    return bool(
        _utils_active_player.finite(ball)
        and ball.x < goalX + penaltyLength + 0.9
        and (keeper.x > guard.x + 0.3 or abs(keeper.y - guard.y) > 0.65)
    )


def recoverWalk(x, y, turn, limits):
    limits = copy_value(limits)
    distance = math.hypot(x, y)
    settled = _utils_pass_plan.focusWalk(
        x, y, turn, _utils_pass_plan.WalkIntent_keeperGuard, limits
    )
    if distance <= 0.35:
        return copy_value(settled)
    turnRate = min(limits.yaw, 1.2)
    yaw = clamp(1.5 * turn, -turnRate, turnRate)
    # An open goal needs translation even when the keeper is still turning
    # after a clearance. Brake into the regular guard as the gap closes.
    brake = clamp(1.4 * (distance - 0.15), 0.3, 1.0)
    maxX = min(limits.forward, 0.8 if x < 0.0 else 1.0) * brake
    maxY = min(limits.lateral, 1.15) * brake
    vx = clamp(2.2 * x, -maxX, maxX)
    vy = clamp(2.2 * y, -maxY, maxY)
    scale = divide(
        1.0,
        max(
            1.0,
            math.hypot(
                divide(vx, maxX) if maxX > 0.0 else 0.0,
                divide(vy, maxY) if maxY > 0.0 else 0.0,
            ),
        ),
    )
    blend = clamp(divide(distance - 0.35, 0.4), 0.0, 1.0)
    return _utils_pass_plan.FocusWalk(
        settled.vx + blend * (vx * scale - settled.vx),
        settled.vy + blend * (vy * scale - settled.vy),
        settled.yaw + blend * (yaw - settled.yaw),
    )


def leaveClearanceSpace(target, keeper, ball, halfGoal):
    """Guard on this side of a teammate's clearance, never across the ball."""
    # The ordinary angle bisector can run right through a ball on our line.
    # Leave the walker's ball envelope plus room to brake. If the keeper is
    # caught between the ball and the near post, don't send it past the post.
    side = keeper.y - ball.y
    if abs(side) < .05:
        side = -ball.y
    y = ball.y + math.copysign(.55, side)
    y = max(target.y, y) if y > ball.y else min(target.y, y)
    return _utils_team_play.Point(target.x, clamp(y, -halfGoal, halfGoal))


def guard(ball, goalX, halfGoal, goalAreaLength, halfFieldWidth):
    ball = copy_value(ball)
    minX = goalX + 0.35
    maxX = max(minX, goalX + goalAreaLength - 0.15)
    ball.x = max(ball.x, minX)
    ball.y = clamp(ball.y, -halfFieldWidth, halfFieldWidth)
    left = math.atan2(halfGoal - ball.y, goalX - ball.x)
    right = math.atan2(-halfGoal - ball.y, goalX - ball.x)
    yaw = _utils_team_play.angle(
        left + 0.5 * _utils_team_play.angle(right - left) + math.pi
    )
    sign = 1.0 if yaw > 0.0 else -1.0
    postYaw = yaw + divide(sign * 2.0 * math.pi, 3.0)
    postY = sign * halfGoal
    sinOpen = math.sin(postYaw - yaw)
    travel = divide(
        (goalX - ball.x) * math.sin(postYaw) - (postY - ball.y) * math.cos(postYaw),
        sinOpen,
    )
    rawX = ball.x + travel * math.cos(yaw)
    cutX = min(rawX, maxX)
    cutY = ball.y + (cutX - ball.x) * math.tan(yaw)
    return Pose(_utils_team_play.Point(max(cutX, minX), cutY), yaw)
