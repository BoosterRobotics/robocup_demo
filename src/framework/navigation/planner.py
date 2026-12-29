"""A* around circular obstacles, independent of Context and hardware."""

from __future__ import annotations

import heapq
import math
from ...utils.geometry import point_segment_distance
from .types import Bounds, Obstacle, Point


def segment_clear(start: Point, end: Point, obstacles: list[Obstacle]) -> bool:
    """Check the entire segment including endpoints, diagonals and smoothed shortcuts."""
    for obstacle in obstacles:
        radius = obstacle.clearance
        if not all(math.isfinite(v) for v in (obstacle.x, obstacle.y, radius)):
            return False
        if radius <= 0.0:
            continue
        if point_segment_distance((obstacle.x, obstacle.y), start, end) <= radius:
            return False
    return True


def plan_path(start: Point, target: Point, obstacles: list[Obstacle], *,
              bounds: Bounds | None = None, resolution: float = 0.25,
              max_nodes: int = 20000) -> list[Point] | None:
    """Return a collision-free polyline including start and goal, or None. Allow entry from outside the
    bounds but require the goal inside. Without bounds use the extent of endpoints and obstacles.
    """
    if resolution <= 0.0 or not math.isfinite(resolution):
        raise ValueError("path resolution must be positive and finite")
    if not all(math.isfinite(v) for v in (*start, *target)):
        return None
    if not segment_clear(start, start, obstacles) or not segment_clear(target, target, obstacles):
        return None
    if bounds is None:
        xs = [start[0], target[0]]
        ys = [start[1], target[1]]
        for obstacle in obstacles:
            radius = max(0.0, obstacle.clearance)
            xs.extend((obstacle.x - radius, obstacle.x + radius))
            ys.extend((obstacle.y - radius, obstacle.y + radius))
        bounds = (min(xs) - 1.0, max(xs) + 1.0, min(ys) - 1.0, max(ys) + 1.0)
    min_x, max_x, min_y, max_y = bounds
    if (not all(math.isfinite(v) for v in bounds) or min_x >= max_x or min_y >= max_y
            or not (min_x <= target[0] <= max_x and min_y <= target[1] <= max_y)):
        return None
    min_x, max_x = min(min_x, start[0]), max(max_x, start[0])
    min_y, max_y = min(min_y, start[1]), max(max_y, start[1])
    if segment_clear(start, target, obstacles):
        return [start, target]

    def position(index: tuple[int, int]) -> Point:
        return start[0] + index[0] * resolution, start[1] + index[1] * resolution

    def heuristic(point: Point) -> float:
        return math.hypot(point[0] - target[0], point[1] - target[1])

    origin = (0, 0)
    frontier = [(heuristic(start), 0, origin)]
    costs = {origin: 0.0}
    parents: dict[tuple[int, int], tuple[int, int]] = {}
    closed = set()
    order = 0
    while frontier and len(closed) < max_nodes:
        _, _, current = heapq.heappop(frontier)
        if current in closed:
            continue
        closed.add(current)
        point = position(current)
        if heuristic(point) <= resolution * math.sqrt(2.0) and segment_clear(point, target, obstacles):
            path = [target, point]
            while current in parents:
                current = parents[current]
                path.append(position(current))
            path.reverse()
            return _simplify(path, obstacles)
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1),
                       (1, 1), (-1, 1), (-1, -1), (1, -1)):
            neighbor = (current[0] + dx, current[1] + dy)
            if neighbor in closed:
                continue
            end = position(neighbor)
            if not (min_x <= end[0] <= max_x and min_y <= end[1] <= max_y):
                continue
            if not segment_clear(point, end, obstacles):
                continue
            cost = costs[current] + resolution * math.hypot(dx, dy)
            if cost >= costs.get(neighbor, math.inf):
                continue
            costs[neighbor] = cost
            parents[neighbor] = current
            order += 1
            heapq.heappush(frontier, (cost + heuristic(end), order, neighbor))
    return None


def _simplify(path: list[Point], obstacles: list[Obstacle]) -> list[Point]:
    """Remove redundant waypoints only when the shortcut passes collision checks."""
    result = [path[0]]
    index = 0
    while index < len(path) - 1:
        next_index = len(path) - 1
        while next_index > index + 1 and not segment_clear(path[index], path[next_index], obstacles):
            next_index -= 1
        result.append(path[next_index])
        index = next_index
    return result
