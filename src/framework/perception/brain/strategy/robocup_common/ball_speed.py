"""Python implementation of robocup_common/ball_speed. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from ...reference_perception.physics import ROLL_DECELERATION
from .._runtime import clamp, divide, math

minimum = 0.5
maximum = 20.0
minSpeed = 0.5
maxSpeed = 3.4
modelFactor = 0.1
nativeBallDeceleration = ROLL_DECELERATION


def speedForLength(length, deceleration, strong=False):
    if strong:
        return maxSpeed
    return clamp(
        math.sqrt(2.0 * deceleration * clamp(length, minimum, maximum)),
        minSpeed,
        maxSpeed,
    )


def nativeSpeedForLength(length, strong=False):
    return speedForLength(length, nativeBallDeceleration, strong)


def shot_range(deceleration):
    """Maximum rolling distance on this surface at the robot's speed limit."""
    return maxSpeed**2 / (2 * max(.05, deceleration))


def dribbleRequest(ballX, distance, pitch, wasClose):
    """Use DribbleToGoal's same range switch when planning and issuing the kick."""
    close = distance < (2.0 if wasClose else 1.5)
    return close, nativeDribbleLength(
        ballX, pitch.length * .5, pitch.penaltyAreaLength, pitch.goalAreaLength, close
    )


def nativeDribbleLength(ballX, halfField, penaltyDepth, goalAreaDepth, close):
    if not close:
        return 0.75
    # GoToBallAndDribble default
    begin = (halfField - penaltyDepth) * 0.5
    end = halfField - goalAreaDepth
    t = clamp(divide(ballX - begin, max(0.01, end - begin)), 0.0, 1.0)
    far = min(5.0, end - begin)
    return far + (0.5 - far) * t


def validSpeed(mps):
    return bool(math.isfinite(mps) and mps >= minSpeed and (mps <= maxSpeed + 1e-06))


def lengthForArrival(distance, arrivalSpeed, deceleration):
    return distance + divide(arrivalSpeed * arrivalSpeed, 2.0 * max(0.05, deceleration))
