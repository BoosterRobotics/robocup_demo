"""Python implementation of utils/play_ball/dribble. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
import math
from ..._runtime import clamp
from . import geometry as _utils_play_ball_geometry
from . import types as _utils_play_ball_types
from .. import team_play as _utils_team_play


def dribbleTarget(ball, f, obstacles):
    # Ten steps of the same potential field without allocating intermediate
    # vector records. Only points on the final ray escape the search.
    p = _utils_play_ball_geometry.clip(ball, f, .001)
    x, y = p.x, p.y
    left, right = -f.x + .001, f.x - .001
    bottom, top = -f.y + .001, f.y - .001
    goal = f.x + .2
    for _ in range(10):
        dx, dy = goal - x, -y
        norm = max(.001, math.hypot(dx, dy))
        fx, fy = dx / norm, dy / norm
        for obstacle in obstacles:
            dx, dy = x - obstacle.x, y - obstacle.y
            distance = math.hypot(dx, dy)
            if distance < 1.2:
                norm = max(.001, distance)
                weight = 1. - max(0., distance - .2)
                fx += (dx / norm) * weight
                fy += (dy / norm) * weight
        norm = max(.001, math.hypot(fx, fy))
        x = clamp(x + .1 * (fx / norm), left, right)
        y = clamp(y + .1 * (fy / norm), bottom, top)
    p.x, p.y = x, y
    nominal = _utils_play_ball_geometry.bearing(ball, p)
    blocked = []
    for obstacle in obstacles:
        if _utils_team_play.distance(ball, obstacle) < 1.5:
            _utils_play_ball_geometry.addSector(blocked, ball, obstacle, 0.44, nominal)
    best = float("inf")
    target = p
    for a, b in _utils_play_ball_geometry.freeSectors(
        blocked,
        -180.0 * _utils_play_ball_types.degree,
        180.0 * _utils_play_ball_types.degree,
    ):
        margin = min(3.0 * _utils_play_ball_types.degree, (b - a) * 0.5)
        for shift in [
            clamp(0.0, a + margin, max(a + margin, b - margin)),
            a + margin,
            b - margin,
        ]:
            candidate = _utils_play_ball_geometry.polar(ball, 1.0, nominal + shift)
            if _utils_play_ball_geometry.inside(candidate, f) and abs(shift) < best:
                target = candidate
                best = abs(shift)
    return target
