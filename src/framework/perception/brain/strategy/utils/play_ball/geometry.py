"""Python implementation of utils/play_ball/geometry. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from ....reference_perception.physics import BALL_RADIUS
from ..._runtime import (
    Pair,
    clamp,
    divide,
    math,
)
from . import types as _utils_play_ball_types
from .. import team_play as _utils_team_play


def scale(x, a, b):
    return clamp(divide(x - a, b - a), 0.0, 1.0)


def bearing(from_, to):
    return math.atan2(to.y - from_.y, to.x - from_.x)


def polar(from_, range_, angle):
    return _utils_team_play.Point(
        from_.x + range_ * math.cos(angle), from_.y + range_ * math.sin(angle)
    )


def clip(p, f, margin=0.0):
    return _utils_team_play.Point(
        clamp(p.x, -f.x + margin, f.x - margin), clamp(p.y, -f.y + margin, f.y - margin)
    )


def inside(p, f):
    return bool(abs(p.x) <= f.x and abs(p.y) <= f.y)


def edgeDistance(base, target, p):
    dx, dy = target.x - base.x, target.y - base.y
    along = (p.x - base.x) * dx + (p.y - base.y) * dy
    t = clamp(along / max(1e-6, dx * dx + dy * dy), 0.0, 1.0)
    return math.hypot(p.x - (base.x + t * dx), p.y - (base.y + t * dy))


def addSector(blocked, base, p, width, reference, *, includeOverlap=False, duelSector=False):
    d = _utils_team_play.distance(base, p)
    half = width * 0.5
    offset = d if duelSector else math.sqrt(max(0., d * d - half * half))
    if not includeOverlap and offset < BALL_RADIUS:
        return
    angle = _utils_team_play.angle(bearing(base, p) - reference)
    radius = math.atan2(half, offset)
    for wrap in [
        -2.0 * 180.0 * _utils_play_ball_types.degree,
        0.0,
        2.0 * 180.0 * _utils_play_ball_types.degree,
    ]:
        blocked.append(Pair(angle + wrap - radius, angle + wrap + radius))


def freeSectors(blocked, low, high):
    result = []
    start = low
    for a, b in sorted(blocked):
        if a >= high:
            break
        if b <= start:
            continue
        if a > start:
            result.append(Pair(start, a))
        start = b
    if start < high:
        result.append(Pair(start, high))
    return result
