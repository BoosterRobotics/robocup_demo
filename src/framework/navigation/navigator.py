"""Compute paths, velocities and progress without sending device commands."""

import math

from ...param import (
    ANGULAR_GAIN,
    ARRIVE_ANGLE,
    ARRIVE_ANGLE_HYSTERESIS,
    ARRIVE_DIST,
    ARRIVE_DIST_HYSTERESIS,
    LINEAR_GAIN,
    MAX_ANGULAR,
    MAX_LINEAR,
    MIN_ANGULAR,
    MIN_LINEAR,
    NEAR_DIST,
    NEAR_HYSTERESIS,
    TURN_THRESHOLD,
    WAYPOINT_NEAR_DIST,
    WAYPOINT_NEAR_HYSTERESIS,
)
from ...utils.geometry import clamp, normalize_rad
from .follower import PathFollower
from .types import (
    Bounds,
    NavigationResult,
    NavigationSnapshot,
    NavigationStatus,
    Obstacle,
    Pose,
    Velocity,
)


class Navigator:
    def __init__(
        self,
        arrive_distance: float = ARRIVE_DIST,
        arrive_angle: float = ARRIVE_ANGLE,
        min_linear_vel: float = MIN_LINEAR,
        max_linear_vel: float = MAX_LINEAR,
        min_angular_vel: float = MIN_ANGULAR,
        max_angular_vel: float = MAX_ANGULAR,
        kp_linear: float = LINEAR_GAIN,
        kp_angular: float = ANGULAR_GAIN,
        near_distance: float = NEAR_DIST,
        near_hysteresis: float = NEAR_HYSTERESIS,
        turn_threshold: float = TURN_THRESHOLD,
        waypoint_near_distance: float = WAYPOINT_NEAR_DIST,
        waypoint_near_hysteresis: float = WAYPOINT_NEAR_HYSTERESIS,
        arrive_distance_hysteresis: float = ARRIVE_DIST_HYSTERESIS,
        arrive_angle_hysteresis: float = ARRIVE_ANGLE_HYSTERESIS,
    ) -> None:
        self.arrive_distance = arrive_distance
        self.arrive_angle = arrive_angle
        self.arrive_distance_hysteresis = arrive_distance_hysteresis
        self.arrive_angle_hysteresis = arrive_angle_hysteresis
        self.min_linear_vel = min_linear_vel
        self.max_linear_vel = max_linear_vel
        self.min_angular_vel = min_angular_vel
        self.max_angular_vel = max_angular_vel
        self.kp_linear = kp_linear
        self.kp_angular = kp_angular
        self.near_distance = near_distance
        self.near_hysteresis = near_hysteresis
        self.turn_threshold = turn_threshold
        self.waypoint_near_distance = waypoint_near_distance
        self.waypoint_near_hysteresis = waypoint_near_hysteresis
        self._follower = PathFollower()
        self._current_arrive_distance = arrive_distance
        self._current_arrive_angle = arrive_angle
        self.cancel()

    def set_target(
        self,
        target: Pose,
        arrive_distance: float | None = None,
        arrive_angle: float | None = None,
    ) -> None:
        """Start a new route and clear the previous path and arrival state."""
        self.cancel()
        self.update_target(target, arrive_distance, arrive_angle)

    def update_target(
        self,
        target: Pose,
        arrive_distance: float | None = None,
        arrive_angle: float | None = None,
    ) -> None:
        """Update the goal. PathFollower decides whether to replan."""
        target = Pose(x=target.x, y=target.y, theta=target.theta)
        distance = (
            arrive_distance if arrive_distance is not None else self.arrive_distance
        )
        angle = (
            arrive_angle if arrive_angle is not None else self.arrive_angle
        )
        if (target == self._target and distance == self._current_arrive_distance
                and angle == self._current_arrive_angle):
            return
        self._target = target
        self._current_arrive_distance = distance
        self._current_arrive_angle = angle
        # Require the new goal to satisfy the entry tolerance before applying arrival hysteresis.
        self._status = NavigationStatus.RUNNING

    def cancel(self) -> None:
        """Clear the route without issuing a stop or any other command."""
        self._target: Pose | None = None
        self._waypoint: Pose | None = None
        self._follower.reset()
        self._in_near_mode = False
        self._mode = "idle"
        self._status = NavigationStatus.IDLE

    @property
    def status(self) -> NavigationStatus:
        return self._status

    @property
    def target(self) -> Pose | None:
        return self._target

    @property
    def path(self) -> tuple[Pose, ...]:
        return tuple(Pose(x=x, y=y) for x, y in self._follower.path)

    @property
    def waypoint(self) -> Pose | None:
        return self._waypoint

    def snapshot(self) -> NavigationSnapshot:
        return NavigationSnapshot(
            self.target, self.path, self.waypoint, self.status, self._mode
        )

    def tick(
        self,
        current_pose: Pose,
        obstacles: list[Obstacle] | None = None,
        *,
        bounds: Bounds | None = None,
    ) -> NavigationResult:
        """Stop at the goal, resume after significant drift and return no command after cancellation."""
        if self._target is None:
            return NavigationResult(self._status)
        if not all(
            math.isfinite(v)
            for v in (
                current_pose.x,
                current_pose.y,
                current_pose.theta,
                self._target.x,
                self._target.y,
                self._target.theta,
            )
        ):
            self._follower.reset()
            return self._blocked()
        point = self._follower.update(
            (current_pose.x, current_pose.y),
            (self._target.x, self._target.y),
            obstacles or [],
            bounds=bounds,
        )
        if point is None:
            return self._blocked()
        immediate = Pose(x=point[0], y=point[1])
        if (
            self._waypoint is None
            or math.hypot(
                immediate.x - self._waypoint.x, immediate.y - self._waypoint.y
            )
            > 0.01
        ):
            self._in_near_mode = False
        self._waypoint = immediate
        was_arrived = self._status == NavigationStatus.ARRIVED
        self._status = NavigationStatus.RUNNING
        has_waypoint = point != (self._target.x, self._target.y)
        dx = immediate.x - current_pose.x
        dy = immediate.y - current_pose.y
        dist = math.hypot(dx, dy)

        target_dist = math.hypot(
            self._target.x - current_pose.x, self._target.y - current_pose.y
        )
        final_theta_error = normalize_rad(self._target.theta - current_pose.theta)
        distance_limit = self._current_arrive_distance
        angle_limit = self._current_arrive_angle
        if was_arrived:
            distance_limit += self.arrive_distance_hysteresis
            angle_limit += self.arrive_angle_hysteresis
        if target_dist < distance_limit and abs(final_theta_error) < angle_limit:
            self._follower.reset()
            self._waypoint = None
            self._in_near_mode = False
            self._mode = "idle"
            self._status = NavigationStatus.ARRIVED
            return NavigationResult(self._status, Velocity())
        if target_dist < self._current_arrive_distance:
            self._mode = "align_final"
            return NavigationResult(
                self._status, Velocity(vt=self._omega(final_theta_error))
            )

        angle_to_target = math.atan2(dy, dx)
        angle_error = normalize_rad(angle_to_target - current_pose.theta)
        raw_speed = clamp(self.kp_linear * dist, 0.0, self.max_linear_vel)
        speed = clamp(raw_speed, self.min_linear_vel, self.max_linear_vel)
        near_distance = (
            self.waypoint_near_distance if has_waypoint else self.near_distance
        )
        near_hysteresis = (
            self.waypoint_near_hysteresis if has_waypoint else self.near_hysteresis
        )
        if not self._in_near_mode and dist < near_distance:
            self._in_near_mode = True
        elif self._in_near_mode and dist > near_distance + near_hysteresis:
            self._in_near_mode = False

        if self._in_near_mode:
            self._mode = "path_near_omni" if has_waypoint else "near_omni"
            vx = speed * math.cos(angle_error)
            vy = speed * math.sin(angle_error)
            # Intermediate waypoints control translation. Apply the final yaw near the goal.
            omega = (
                0.0
                if has_waypoint
                else self._omega(normalize_rad(self._target.theta - current_pose.theta))
            )
        else:
            self._mode = (
                "path_far_turn_then_forward"
                if has_waypoint
                else "far_turn_then_forward"
            )
            vx = 0.0 if abs(angle_error) > self.turn_threshold else speed
            vy = 0.0
            omega = self._omega(angle_error)
        return NavigationResult(self._status, Velocity(vx, vy, omega))

    def _omega(self, error: float) -> float:
        omega = clamp(
            self.kp_angular * error, -self.max_angular_vel, self.max_angular_vel
        )
        if abs(omega) < self.min_angular_vel and omega != 0:
            omega = self.min_angular_vel if omega > 0 else -self.min_angular_vel
        return omega

    def _blocked(self) -> NavigationResult:
        self._waypoint = None
        self._mode = "blocked"
        self._status = NavigationStatus.FAILED
        return NavigationResult(self._status, Velocity())
