"""Convert the current local grid to field-space disks without retaining history."""

from __future__ import annotations

import math
from collections import deque

from geometry_msgs.msg import Pose2D
from nav_msgs.msg import OccupancyGrid

from .....utils.geometry import transform_point_2d
from ....navigation import Obstacle
from ..ball.state import BallState


class ObstacleGridParser:
    """Group connected occupied cells and add a perception margin."""

    def __init__(self, occupied_threshold: int = 50, clearance: float = 0.35,
                 max_obstacles: int = 24) -> None:
        self.occupied_threshold = occupied_threshold
        self.clearance = clearance
        self.max_obstacles = max_obstacles

    def parse(self, msg: OccupancyGrid, pose: Pose2D | None,
              ball: BallState | None = None) -> list[Obstacle]:
        if pose is None:
            return []
        width, height = int(msg.info.width), int(msg.info.height)
        resolution = float(msg.info.resolution)
        if width <= 0 or height <= 0 or resolution <= 0 or len(msg.data) < width * height:
            return []
        occupied = {i for i, value in enumerate(msg.data[:width * height])
                    if value >= self.occupied_threshold}
        components = []
        while occupied:
            first = occupied.pop()
            queue = deque([first])
            cells = [first]
            while queue:
                current = queue.popleft()
                x, y = current % width, current // width
                for nx, ny in ((x - 1, y - 1), (x, y - 1), (x + 1, y - 1),
                               (x - 1, y), (x + 1, y),
                               (x - 1, y + 1), (x, y + 1), (x + 1, y + 1)):
                    if 0 <= nx < width and 0 <= ny < height:
                        index = ny * width + nx
                        if index in occupied:
                            occupied.remove(index)
                            queue.append(index)
                            cells.append(index)
            components.append(cells)
        ox, oy = msg.info.origin.position.x, msg.info.origin.position.y
        result = []
        for cells in components:
            points = [(ox + (i % width + 0.5) * resolution,
                       oy + (i // width + 0.5) * resolution) for i in cells]
            cx = sum(p[0] for p in points) / len(points)
            cy = sum(p[1] for p in points) / len(points)
            radius = max(resolution * 0.5,
                         max(math.hypot(x - cx, y - cy) for x, y in points))
            field_x, field_y = transform_point_2d(cx, cy, pose.x, pose.y, pose.theta)
            if (ball is not None and ball.is_currently_detected
                    and math.hypot(field_x - ball.field_x, field_y - ball.field_y) < 0.30
                    and radius < 0.18):
                continue
            result.append((math.hypot(cx, cy), Obstacle(field_x, field_y, radius + self.clearance)))
        result.sort(key=lambda item: item[0])
        return [item[1] for item in result[:self.max_obstacles]]
