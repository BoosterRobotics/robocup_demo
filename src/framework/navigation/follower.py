"""Follow a cached path, replanning when blocked. Never issue control commands."""

import math

from ...param import NAV_RETARGET_DIST_M
from .planner import plan_path, segment_clear
from .types import Bounds, Obstacle, Point


class PathFollower:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._planned_target: Point | None = None
        self._bounds: Bounds | None = None
        self._remaining: list[Point] = []
        self._failed_input = None
        self.path: list[Point] = []

    def update(self, position: Point, target: Point, obstacles: list[Obstacle], *,
               bounds: Bounds | None = None) -> Point | None:
        """Return the next directly reachable waypoint or None if the caller must stop."""
        if (self._planned_target is None or bounds != self._bounds
                or math.dist(target, self._planned_target) > NAV_RETARGET_DIST_M):
            self.reset()
            self._planned_target, self._bounds = target, bounds
        elif self._remaining:
            # Keep the path for small target corrections. Recheck all segments including the new endpoint.
            self._remaining[-1] = target

        if (not all(math.isfinite(v) for v in (*position, *target))
                or (bounds is not None and not (
                    all(math.isfinite(v) for v in bounds)
                    and bounds[0] < bounds[1] and bounds[2] < bounds[3]
                    and bounds[0] <= target[0] <= bounds[1]
                    and bounds[2] <= target[1] <= bounds[3]))):
            self._remaining = []
            self.path = []
            return None

        if segment_clear(position, target, obstacles):
            # Resume direct travel as soon as the obstacle clears.
            self._remaining = [target]
            self._planned_target = target
            self._failed_input = None
        else:
            points = [position, *self._remaining]
            valid = self._remaining and all(
                segment_clear(a, b, obstacles) for a, b in zip(points, points[1:]))
            if not valid:
                signature = (position, target, bounds,
                             tuple((o.x, o.y, o.clearance) for o in obstacles))
                if signature == self._failed_input:
                    return None
                path = plan_path(position, target, obstacles, bounds=bounds)
                if path is None:
                    self._remaining = []
                    self.path = []
                    self._failed_input = signature
                    return None
                self._remaining = path[1:]
                self._planned_target = target
                self._failed_input = None

            # Skip ahead only to a waypoint reachable from the current pose.
            for index in range(len(self._remaining) - 1, 0, -1):
                if segment_clear(position, self._remaining[index], obstacles):
                    self._remaining = self._remaining[index:]
                    break

        self.path = [position, *self._remaining]
        return self._remaining[0]
