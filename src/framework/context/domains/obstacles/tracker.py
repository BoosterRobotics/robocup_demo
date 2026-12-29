"""Associate observations, retain recent obstacles and filter the ball for ctx.obstacles. Grid parsing
belongs to grid.py and navigation remains independent.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from geometry_msgs.msg import Pose2D
from nav_msgs.msg import OccupancyGrid

from .....utils.geometry import inverse_transform_point_2d
from ....navigation import Obstacle
from ..ball.state import BallState
from .grid import ObstacleGridParser


@dataclass
class _ObstacleTrack:
    """One short-lived obstacle observation in field coordinates."""

    x: float
    y: float
    clearance: float
    last_seen: float
    missed_frames: int = 0
    observed_free_misses: int = 0


class ObstacleTracker:
    """Keep obstacle input stable through short depth-camera blind spots.

    The grid parser is stateless. This class is the only stateful
    part: it matches nearby observations, keeps an obstacle briefly when the
    grid is unknown, and removes it after explicit free evidence. It has no
    ROS node or callback lifecycle.
    """

    def __init__(self, parser: ObstacleGridParser | None = None, *,
                 track_match_distance: float = 0.60,
                 memory_keep_time: float = 3.0,
                 memory_keep_misses: int = 90,
                 memory_clear_free_misses: int = 2,
                 ball_exclusion_radius: float = 0.30,
                 ball_component_max_radius: float = 0.18,
                 ball_filter_max_age: float = 0.5) -> None:
        self.parser = parser or ObstacleGridParser()
        self.track_match_distance = track_match_distance
        self.memory_keep_time = memory_keep_time
        self.memory_keep_misses = memory_keep_misses
        self.memory_clear_free_misses = memory_clear_free_misses
        self.ball_exclusion_radius = ball_exclusion_radius
        self.ball_component_max_radius = ball_component_max_radius
        self.ball_filter_max_age = ball_filter_max_age
        self._tracks: list[_ObstacleTrack] = []

    @property
    def tracks(self) -> list[Obstacle]:
        """Return a copy of the currently remembered obstacles."""
        return [Obstacle(track.x, track.y, track.clearance, track.last_seen) for track in self._tracks]

    def clear(self) -> None:
        self._tracks.clear()

    def update(self, msg: OccupancyGrid, pose: Pose2D | None, ball: BallState | None = None,
               *, now: float | None = None) -> list[Obstacle]:
        """Parse and stabilize one grid frame.

        ``now`` is injectable so the memory policy can be tested without
        sleeping. When pose is unavailable there is no safe field transform;
        existing tracks are retained for the next valid pose but not published.
        """
        detections = self.parser.parse(msg, pose, ball)
        if pose is None:
            return []
        now = time.monotonic() if now is None else float(now)
        used_tracks: set[int] = set()
        next_tracks: list[_ObstacleTrack] = []

        # Match close observations first so one old track cannot be claimed by
        # multiple grid components.
        detections.sort(key=lambda item: math.hypot(item.x - pose.x, item.y - pose.y))
        for detection in detections:
            index = self._find_match(detection, used_tracks)
            if index is None:
                next_tracks.append(_ObstacleTrack(
                    x=detection.x, y=detection.y,
                    clearance=detection.clearance, last_seen=now))
                continue
            track = self._tracks[index]
            track.x = detection.x
            track.y = detection.y
            track.clearance = detection.clearance
            track.last_seen = now
            track.missed_frames = 0
            track.observed_free_misses = 0
            used_tracks.add(index)
            next_tracks.append(track)

        for index, track in enumerate(self._tracks):
            if index in used_tracks:
                continue
            track.missed_frames += 1
            if (now - track.last_seen > self.memory_keep_time
                    or track.missed_frames > self.memory_keep_misses):
                continue
            if self._is_observed_free(track, msg, pose):
                track.observed_free_misses += 1
            else:
                track.observed_free_misses = 0
            if track.observed_free_misses < self.memory_clear_free_misses:
                next_tracks.append(track)

        next_tracks.sort(key=lambda item: math.hypot(item.x - pose.x, item.y - pose.y))
        self._tracks = [
            track for track in next_tracks[:self.parser.max_obstacles]
            if not self._looks_like_ball(track, ball)
        ]
        return self.tracks

    def _find_match(self, detection: Obstacle, used_tracks: set[int]) -> int | None:
        best_index = None
        best_distance = self.track_match_distance
        for index, track in enumerate(self._tracks):
            if index in used_tracks:
                continue
            distance = math.hypot(detection.x - track.x, detection.y - track.y)
            if distance < best_distance:
                best_index, best_distance = index, distance
        return best_index

    def _looks_like_ball(self, track: _ObstacleTrack, ball: BallState | None) -> bool:
        if ball is None or not ball.is_known:
            return False
        if not ball.is_currently_detected and ball.age > self.ball_filter_max_age:
            return False
        object_radius = max(0.0, track.clearance - self.parser.clearance)
        return (
            math.hypot(track.x - ball.field_x, track.y - ball.field_y)
            <= self.ball_exclusion_radius
            and object_radius <= self.ball_component_max_radius
        )

    @staticmethod
    def _is_observed_free(track: _ObstacleTrack, msg: OccupancyGrid,
                          pose: Pose2D) -> bool:
        width, height = int(msg.info.width), int(msg.info.height)
        resolution = float(msg.info.resolution)
        if width <= 0 or height <= 0 or resolution <= 0.0:
            return False
        if len(msg.data) < width * height:
            return False

        local_x, local_y = inverse_transform_point_2d(
            track.x, track.y, pose.x, pose.y, pose.theta)
        gx = int(math.floor((local_x - msg.info.origin.position.x) / resolution))
        gy = int(math.floor((local_y - msg.info.origin.position.y) / resolution))
        if gx < 0 or gx >= width or gy < 0 or gy >= height:
            return False

        saw_free = False
        for y in range(max(0, gy - 1), min(height, gy + 2)):
            for x in range(max(0, gx - 1), min(width, gx + 2)):
                value = int(msg.data[y * width + x])
                if value >= 50:
                    return False
                if value == 0:
                    saw_free = True
        return saw_free

class ObstacleContextObserver:
    """Derive current field obstacles from the registered occupancy grid."""

    def __init__(self, tracker: ObstacleTracker | None = None) -> None:
        self.tracker = tracker or ObstacleTracker()

    def register_context(self, context) -> None:
        context.register("obstacle_grid", None)
        context.register("obstacles", [])

    def update(self, ctx) -> None:
        grid = ctx.get("obstacle_grid")
        if grid is not None:
            ctx.obstacles = self.tracker.update(grid, ctx.self_pose, ctx.ball, now=ctx.now)
