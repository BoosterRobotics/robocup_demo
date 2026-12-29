"""Render decision state as RViz markers for players, balls, field lines, navigation, search and obstacles.
Visualization never feeds back into strategy.
"""
from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .context import Context
    from .navigation import NavigationSnapshot

from rclpy.node import Node

from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from .perception.brain.reference_perception.physics import BALL_RADIUS, field_details
from .marker_worker import MarkerScene, marker_worker
from .context.domains.ball.detection import DetectionClass, MARKER_CLASS_SET

_REFERENCE_MARKS = {"LCross": DetectionClass.LCROSS.value, "TCross": DetectionClass.TCROSS.value,
                    "XCross": DetectionClass.XCROSS.value, "PenaltyPoint": DetectionClass.PENALTY_POINT.value}

# ──────────────────────────────────────────────────────────────────────────────
# Marker IDs
# ──────────────────────────────────────────────────────────────────────────────

# Local robot
_ROBOT_MARKER_ID          = 0
_BALL_MARKER_ID           = 1
_BALL_END_MARKER_ID       = 2
_TEAM_BALL_MARKER_ID      = 3

# Static field map
_FIELD_CENTER_LINE_ID      = 100
_FIELD_CENTER_CIRCLE_ID    = 101
_FIELD_BOUNDARY_ID         = 102
_FIELD_GOAL_AREA_OUR_ID    = 103
_FIELD_GOAL_AREA_OPP_ID    = 104
_FIELD_PENALTY_AREA_OUR_ID = 105
_FIELD_PENALTY_AREA_OPP_ID = 106
_FIELD_PENALTY_POINT_OUR_ID = 107
_FIELD_PENALTY_POINT_OPP_ID = 108

# Teammates
_TEAMMATE_MARKER_ID_BASE      = 1000
_TEAMMATE_BALL_MARKER_ID_BASE = 2000

# Dynamic observations
_OBSERVED_MARK_POINT_ID_START = 5000
_MAX_OBSERVED_MARKS           = 100

# Motion goals and waypoints
_MOTION_TARGET_MARKER_ID  = 10
_MOTION_WAYPOINTS_LINE_ID = 11
_MOTION_WAYPOINTS_DOT_ID_START = 200  # 200-299: one dot per waypoint
_MAX_WAYPOINTS            = 100
_MOTION_WAYPOINT_MARKER_ID = 12
_OBSTACLE_MARKER_ID_START = 300
_MAX_OBSTACLES            = 100

# Palette
_ROBOT_COLOR  = (0.0, 1.0, 0.0)   # Green
_BALL_COLOR   = (1.0, 1.0, 0.0)   # Yellow
_LINE_COLOR   = (1.0, 1.0, 1.0)   # White
_TARGET_COLOR = (1.0, 0.5, 0.0)   # Orange
_WAYPT_COLOR  = (0.0, 1.0, 1.0)   # Cyan
_WAYPOINT_COLOR    = (1.0, 0.0, 1.0)   # Magenta
_OBSTACLE_COLOR = (1.0, 0.0, 0.0) # Red

_ROLE_COLORS = {
    0: (1.0, 0.25, 0.1),   # ATTACKER
    1: (0.1, 0.55, 1.0),
    2: (0.2, 0.8, 0.4),
    3: (1.0, 0.85, 0.15),
    4: (0.7, 0.3, 0.9),
    5: (1.0, 0.5, 0.3),
    6: (0.45, 0.45, 0.45),
}


# ──────────────────────────────────────────────────────────────────────────────

def _color(r: float, g: float, b: float, a: float = 1.0) -> ColorRGBA:
    """Create an RGBA message."""
    c = ColorRGBA()
    c.r = float(r)
    c.g = float(g)
    c.b = float(b)
    c.a = float(a)
    return c


def _pt(x: float, y: float, z: float = 0.0) -> Point:
    """Build a geometry_msgs point for a marker or polyline."""
    p = Point()
    p.x = float(x)
    p.y = float(y)
    p.z = float(z)
    return p


def _quaternion_from_yaw(yaw: float):
    """Convert yaw about the z axis to an (x, y, z, w) quaternion."""
    half = yaw * 0.5
    return (0.0, 0.0, math.sin(half), math.cos(half))


# ──────────────────────────────────────────────────────────────────────────────

class VisualizationPublisher:
    """Publish RViz markers. In background mode call close before destroying the node."""

    def __init__(self, node: Node, *, rerun_live=None, background=False, simulation=False) -> None:
        """Publish markers from the create_* helpers to booster_soccer/visualization_markers."""
        self._node = node
        self._rerun = rerun_live
        self._simulation = simulation
        self._last_frame_time = 0.
        self._last_field_time = 0.

        self._marker_pub = node.create_publisher(
            MarkerArray, "booster_soccer/visualization_markers", 10)

        self._waypoint_marker_counts: dict[str, int] = {}
        self._background = background
        self._worker = None
        self._next_ros = 0.
        self._next_field = 0.
        self._stamp = None

    # Marker helpers

    @staticmethod
    def get_color(r: float, g: float, b: float, a: float = 1.0) -> ColorRGBA:
        """Expose the shared color factory for custom markers."""
        return _color(r, g, b, a)

    def _now(self):
        """Return the ROS timestamp for marker headers."""
        if self._stamp is not None:
            return self._stamp
        return self._node.get_clock().now().to_msg()

    def _base_marker(self, ns: str, marker_id: int,
                     marker_type: int, frame_id: str) -> Marker:
        """Create an ADD marker with namespace, ID, type and timestamp."""
        m = Marker()
        m.header.frame_id = frame_id
        m.header.stamp = self._now()
        m.ns = ns
        m.id = marker_id
        m.type = marker_type
        m.action = Marker.ADD
        return m

    # Robot and ball

    def create_robot_marker(self, x: float, y: float, theta: float,
                            frame_id: str = "map") -> Marker:
        """Draw an arrow at the local pose."""
        m = self._base_marker("robot", _ROBOT_MARKER_ID, Marker.ARROW, frame_id)
        arrow_length = 0.3
        m.pose.position = _pt(x - arrow_length * math.cos(theta),
                              y - arrow_length * math.sin(theta))
        qx, qy, qz, qw = _quaternion_from_yaw(theta)
        m.pose.orientation.x = qx
        m.pose.orientation.y = qy
        m.pose.orientation.z = qz
        m.pose.orientation.w = qw
        m.scale.x = arrow_length
        m.scale.y = 0.1
        m.scale.z = 0.1
        m.color = _color(*_ROBOT_COLOR)
        return m

    def create_ball_marker(self, x: float, y: float, z: float = BALL_RADIUS,
                           frame_id: str = "map",
                           is_detected: bool = True) -> Marker:
        """Use yellow for a current detection and white for a remembered ball."""
        m = self._base_marker("ball", _BALL_MARKER_ID, Marker.SPHERE, frame_id)
        m.pose.position = _pt(x, y, z)
        m.pose.orientation.w = 1.0
        m.scale.x = 2 * BALL_RADIUS
        m.scale.y = 2 * BALL_RADIUS
        m.scale.z = 2 * BALL_RADIUS
        m.color = _color(*_BALL_COLOR) if is_detected else _color(1.0, 1.0, 1.0)
        return m

    def delete_ball_marker(self, frame_id: str = "map") -> Marker:
        """Remove the local marker when the ball becomes unknown."""
        m = self._base_marker("ball", _BALL_MARKER_ID, Marker.SPHERE, frame_id)
        m.action = Marker.DELETE
        return m

    def create_ball_end_marker(self, x: float, y: float, frame_id: str = "map") -> Marker:
        """Mark the predicted stopping point."""
        m = self._base_marker("ball", _BALL_END_MARKER_ID, Marker.SPHERE, frame_id)
        m.pose.position = _pt(x, y, 0.035)
        m.pose.orientation.w = 1.0
        m.scale.x = 0.10
        m.scale.y = 0.10
        m.scale.z = 0.10
        m.color = _color(1.0, 1.0, 0.0, 0.45)
        return m

    def delete_ball_end_marker(self, frame_id: str = "map") -> Marker:
        """Remove the predicted stopping point."""
        m = self._base_marker("ball", _BALL_END_MARKER_ID, Marker.SPHERE, frame_id)
        m.action = Marker.DELETE
        return m

    def create_team_ball_marker(self, x: float, y: float, frame_id: str = "map") -> Marker:
        """Mark the fused team ball."""
        m = self._base_marker("team_ball", _TEAM_BALL_MARKER_ID, Marker.SPHERE, frame_id)
        m.pose.position = _pt(x, y, 0.055)
        m.pose.orientation.w = 1.0
        m.scale.x = 0.16
        m.scale.y = 0.16
        m.scale.z = 0.16
        m.color = _color(0.2, 0.8, 1.0, 0.75)
        return m

    def delete_team_ball_marker(self, frame_id: str = "map") -> Marker:
        """Remove the fused team ball."""
        m = self._base_marker("team_ball", _TEAM_BALL_MARKER_ID, Marker.SPHERE, frame_id)
        m.action = Marker.DELETE
        return m

    # Field geometry

    def create_field_boundary_marker(self, field_length: float, field_width: float,
                                     frame_id: str = "map") -> Marker:
        """Draw the field boundary."""
        m = self._base_marker("field", _FIELD_BOUNDARY_ID, Marker.LINE_STRIP, frame_id)
        hl, hw = field_length / 2.0, field_width / 2.0
        for p in [_pt(-hl, -hw), _pt(hl, -hw), _pt(hl, hw), _pt(-hl, hw), _pt(-hl, -hw)]:
            m.points.append(p)
        m.scale.x = 0.05
        m.color = _color(*_LINE_COLOR)
        m.lifetime.sec = 0
        return m

    def create_field_center_line_marker(self, field_width: float,
                                        frame_id: str = "map") -> Marker:
        """Draw the halfway line."""
        m = self._base_marker("field", _FIELD_CENTER_LINE_ID, Marker.LINE_STRIP, frame_id)
        m.points.append(_pt(0.0, -field_width / 2.0))
        m.points.append(_pt(0.0,  field_width / 2.0))
        m.scale.x = 0.05
        m.color = _color(*_LINE_COLOR)
        m.lifetime.sec = 0
        return m

    def create_field_center_circle_marker(self, center_radius: float,
                                          frame_id: str = "map") -> Marker:
        """Draw the center circle."""
        m = self._base_marker("field", _FIELD_CENTER_CIRCLE_ID, Marker.LINE_STRIP, frame_id)
        segments = 64
        for i in range(segments + 1):
            angle = 2.0 * math.pi * i / segments
            m.points.append(_pt(center_radius * math.cos(angle),
                                center_radius * math.sin(angle)))
        m.scale.x = 0.05
        m.color = _color(*_LINE_COLOR)
        m.lifetime.sec = 0
        return m

    def create_goal_area_marker(self, is_our_side: bool, field_length: float,
                                goal_area_length: float, goal_area_width: float,
                                frame_id: str = "map") -> Marker:
        """Draw the specified goal area."""
        marker_id = _FIELD_GOAL_AREA_OUR_ID if is_our_side else _FIELD_GOAL_AREA_OPP_ID
        m = self._base_marker("field", marker_id, Marker.LINE_STRIP, frame_id)
        x_pos = -field_length / 2.0 if is_our_side else field_length / 2.0
        x_end = x_pos + goal_area_length if is_our_side else x_pos - goal_area_length
        hw = goal_area_width / 2.0
        for p in [_pt(x_pos, -hw), _pt(x_end, -hw), _pt(x_end, hw), _pt(x_pos, hw)]:
            m.points.append(p)
        m.scale.x = 0.05
        m.color = _color(*_LINE_COLOR)
        m.lifetime.sec = 0
        return m

    def create_penalty_area_marker(self, is_our_side: bool, field_length: float,
                                   penalty_area_length: float, penalty_area_width: float,
                                   frame_id: str = "map") -> Marker:
        """Draw the specified penalty area."""
        marker_id = _FIELD_PENALTY_AREA_OUR_ID if is_our_side else _FIELD_PENALTY_AREA_OPP_ID
        m = self._base_marker("field", marker_id, Marker.LINE_STRIP, frame_id)
        x_pos = -field_length / 2.0 if is_our_side else field_length / 2.0
        x_end = x_pos + penalty_area_length if is_our_side else x_pos - penalty_area_length
        hw = penalty_area_width / 2.0
        for p in [_pt(x_pos, -hw), _pt(x_end, -hw), _pt(x_end, hw), _pt(x_pos, hw)]:
            m.points.append(p)
        m.scale.x = 0.05
        m.color = _color(*_LINE_COLOR)
        m.lifetime.sec = 0
        return m

    def create_penalty_point_marker(self, is_our_side: bool, field_length: float,
                                    penalty_dist: float,
                                    frame_id: str = "map") -> Marker:
        """Mark the specified penalty spot."""
        marker_id = _FIELD_PENALTY_POINT_OUR_ID if is_our_side else _FIELD_PENALTY_POINT_OPP_ID
        m = self._base_marker("field", marker_id, Marker.SPHERE, frame_id)
        x_pos = (-field_length / 2.0 + penalty_dist
                 if is_our_side else field_length / 2.0 - penalty_dist)
        m.pose.position = _pt(x_pos, 0.0)
        m.pose.orientation.w = 1.0
        m.scale.x = 0.15
        m.scale.y = 0.15
        m.scale.z = 0.05
        m.color = _color(*_LINE_COLOR)
        m.lifetime.sec = 0
        return m

    # Teammates

    def create_teammate_marker(
        self, team_id: int, player_id: int, x: float, y: float, frame_id: str = "map"
    ) -> Marker:
        """Show position only. An arrow would imply a heading the report does not supply."""
        mid = _TEAMMATE_MARKER_ID_BASE + team_id * 100 + player_id
        m = self._base_marker("teammates", mid, Marker.CYLINDER, frame_id)
        m.pose.position = _pt(x, y, 0.05)
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = 0.20
        m.scale.z = 0.10
        m.color = _color(0.0, 0.5, 1.0)
        m.lifetime.sec = 0
        return m

    def create_teammate_ball_marker(self, team_id: int, player_id: int,
                                    x: float, y: float, z: float = BALL_RADIUS,
                                    frame_id: str = "map") -> Marker:
        """Show a teammate's local ball observation."""
        mid = _TEAMMATE_BALL_MARKER_ID_BASE + team_id * 100 + player_id
        m = self._base_marker("teammate_balls", mid, Marker.SPHERE, frame_id)
        m.pose.position = _pt(x, y, z)
        m.pose.orientation.w = 1.0
        m.scale.x = 0.08
        m.scale.y = 0.08
        m.scale.z = 0.08
        m.color = _color(1.0, 0.5, 0.0)
        m.lifetime.sec = 0
        return m

    # Observed landmarks

    _MARK_COLORS = {
        DetectionClass.XCROSS.value: (1.0, 0.0, 0.0),
        DetectionClass.TCROSS.value: (0.0, 0.0, 1.0),
        DetectionClass.LCROSS.value: (1.0, 0.5, 0.0),
        DetectionClass.PENALTY_POINT.value: (1.0, 0.0, 1.0),
    }

    def create_observed_mark_point_markers(
        self,
        mark_points: list[tuple[float, float, str]],
        frame_id: str = "map",
    ) -> list[Marker]:
        """Clear the previous frame and draw the current visual landmarks."""
        markers: list[Marker] = []

        # Clear stale markers.
        del_m = Marker()
        del_m.header.frame_id = frame_id
        del_m.header.stamp = self._now()
        del_m.ns = "observed_marks"
        del_m.id = 0
        del_m.action = Marker.DELETEALL
        markers.append(del_m)

        for idx, (x, y, mark_type) in enumerate(mark_points):
            if idx >= _MAX_OBSERVED_MARKS:
                self._node.get_logger().warning(
                    f"Observed mark points exceed maximum limit ({_MAX_OBSERVED_MARKS})")
                break
            m = self._base_marker("observed_marks",
                                  _OBSERVED_MARK_POINT_ID_START + idx,
                                  Marker.CYLINDER, frame_id)
            m.pose.position = _pt(x, y, 0.05)
            m.pose.orientation.w = 1.0
            m.scale.x = 0.1
            m.scale.y = 0.1
            m.scale.z = 0.1
            r, g, b = self._MARK_COLORS.get(mark_type, (1.0, 0.0, 0.0))
            m.color = _color(r, g, b)
            m.lifetime.sec = 0
            markers.append(m)

        return markers

    # Motion goals

    def create_motion_target_marker(self, x: float, y: float, theta: float,
                                    frame_id: str = "map") -> Marker:
        """Draw the current target pose as an orange arrow."""
        m = self._base_marker("motion_target", _MOTION_TARGET_MARKER_ID,
                              Marker.ARROW, frame_id)
        arrow_length = 0.4
        m.pose.position = _pt(x - arrow_length * math.cos(theta),
                              y - arrow_length * math.sin(theta), 0.05)
        qx, qy, qz, qw = _quaternion_from_yaw(theta)
        m.pose.orientation.x = qx
        m.pose.orientation.y = qy
        m.pose.orientation.z = qz
        m.pose.orientation.w = qw
        m.scale.x = arrow_length
        m.scale.y = 0.12
        m.scale.z = 0.12
        m.color = _color(*_TARGET_COLOR)
        return m

    def delete_motion_target_marker(self, frame_id: str = "map") -> Marker:
        """Remove a stale arrow when the target is None."""
        m = self._base_marker("motion_target", _MOTION_TARGET_MARKER_ID,
                              Marker.ARROW, frame_id)
        m.action = Marker.DELETE
        return m

    def create_waypoints_markers(self, waypoints,
                                 frame_id: str = "map", *,
                                 namespace: str = "motion_path") -> list[Marker]:
        """Connect navigation or search waypoints with a cyan line and mark each (x, y) with a dot."""
        self._waypoint_marker_counts[namespace] = min(len(waypoints), _MAX_WAYPOINTS)
        markers: list[Marker] = []
        if not waypoints:
            return markers

        # Polyline
        line = self._base_marker(namespace, _MOTION_WAYPOINTS_LINE_ID,
                                 Marker.LINE_STRIP, frame_id)
        for wp in waypoints[:_MAX_WAYPOINTS]:
            line.points.append(_pt(wp.x, wp.y, 0.02))
        line.scale.x = 0.04
        line.color = _color(*_WAYPT_COLOR, 0.8)
        markers.append(line)

        # Waypoint dots
        for idx, wp in enumerate(waypoints[:_MAX_WAYPOINTS]):
            dot = self._base_marker(namespace,
                                    _MOTION_WAYPOINTS_DOT_ID_START + idx,
                                    Marker.CYLINDER, frame_id)
            dot.pose.position = _pt(wp.x, wp.y, 0.01)
            dot.pose.orientation.w = 1.0
            dot.scale.x = 0.12
            dot.scale.y = 0.12
            dot.scale.z = 0.02
            dot.color = _color(*_WAYPT_COLOR, 0.9)
            markers.append(dot)

        return markers

    def delete_waypoints_markers(self, frame_id: str = "map", *,
                                 namespace: str = "motion_path") -> list[Marker]:
        """Delete only this group, leaving other navigation and application markers intact."""
        markers = []
        count = self._waypoint_marker_counts.pop(namespace, 0)
        for marker_id in [_MOTION_WAYPOINTS_LINE_ID, *range(
                _MOTION_WAYPOINTS_DOT_ID_START, _MOTION_WAYPOINTS_DOT_ID_START + count)]:
            marker = self._base_marker(namespace, marker_id, Marker.LINE_STRIP, frame_id)
            marker.action = Marker.DELETE
            markers.append(marker)
        return markers

    def create_waypoint_marker(self, x: float, y: float,
                               frame_id: str = "map") -> Marker:
        """Mark the active navigation waypoint in magenta."""
        m = self._base_marker("motion_waypoint", _MOTION_WAYPOINT_MARKER_ID,
                              Marker.CUBE, frame_id)
        m.pose.position = _pt(x, y, 0.05)
        m.pose.orientation.w = 1.0
        m.scale.x = 0.18
        m.scale.y = 0.18
        m.scale.z = 0.06
        m.color = _color(*_WAYPOINT_COLOR)
        return m

    def delete_waypoint_marker(self, frame_id: str = "map") -> Marker:
        """Remove the active waypoint when navigation ends."""
        m = self._base_marker("motion_waypoint", _MOTION_WAYPOINT_MARKER_ID,
                              Marker.CUBE, frame_id)
        m.action = Marker.DELETE
        return m

    def create_obstacle_markers(self, obstacles: list,
                                frame_id: str = "map") -> list[Marker]:
        """Draw the obstacles used for avoidance as red cylinders."""
        markers: list[Marker] = []
        current_count = min(len(obstacles), _MAX_OBSTACLES)
        for idx, obstacle in enumerate(obstacles[:current_count]):
            marker = self._base_marker(
                "obstacles",
                _OBSTACLE_MARKER_ID_START + idx,
                Marker.CYLINDER,
                frame_id,
            )
            marker.pose.position = _pt(obstacle.x, obstacle.y, 0.05)
            marker.pose.orientation.w = 1.0
            diameter = max(0.1, obstacle.clearance * 2.0)
            marker.scale.x = diameter
            marker.scale.y = diameter
            marker.scale.z = 0.1
            marker.color = _color(*_OBSTACLE_COLOR, 0.35)
            markers.append(marker)
        return markers

    def delete_obstacle_markers(self, frame_id: str = "map") -> list[Marker]:
        """Clear stale markers in the obstacles namespace."""
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = self._now()
        marker.ns = "obstacles"
        marker.id = 0
        marker.action = Marker.DELETEALL
        return [marker]

    def create_role_markers(self, ctx, team_roles, frame_id: str = "map") -> list[Marker]:
        """Label the robot with the role supplied by the caller."""
        markers = self._delete_namespace("team_roles", frame_id)
        for pid, role in sorted(team_roles.items()):
            if pid == ctx.player_id:
                pose = ctx.self_pose
                if pose is None:
                    continue
                x, y = pose.x, pose.y
            else:
                mate = ctx.teammates.get(pid)
                if mate is None or not mate.available:
                    continue
                x, y = mate.pose_x, mate.pose_y
            label = self._base_marker("team_roles", pid, Marker.TEXT_VIEW_FACING, frame_id)
            label.pose.position = _pt(x, y, 0.7)
            label.pose.orientation.w = 1.0
            label.scale.z = 0.16
            label.color = _color(*_ROLE_COLORS.get(role, _ROLE_COLORS[6]))
            label.text = f"P{pid} {role.name}"
            markers.append(label)
        return markers

    # Publishing

    def publish_markers(self, markers: MarkerArray) -> None:
        """Publish a batch of markers."""
        self._marker_pub.publish(markers)

    def _sample_time(self):
        if self._simulation:
            return self._node.get_clock().now().nanoseconds / 1e9
        return time.monotonic()

    def needs_frame(self) -> bool:
        """Skip navigation/path snapshots unless RViz or Rerun needs one."""
        now = self._sample_time()
        if self._simulation and now < self._last_frame_time:
            self._next_ros = 0.
        self._last_frame_time = now
        if now >= self._next_ros:
            if self._marker_pub.get_subscription_count():
                return True
            self._next_ros = now + .25
        return self._rerun is not None and self._rerun.sample_due("visual_hz", consume=False)

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close(timeout=2.)
            self._worker = None

    def publish_context(self, ctx: Context, navigation: NavigationSnapshot, frame_id: str = "map", *,
                        team_roles=None, search_points=()) -> None:
        """Submit RViz independently of the nonblocking Rerun socket."""
        now = self._sample_time()
        publish_ros = now >= self._next_ros and self._marker_pub.get_subscription_count() != 0
        log_scene = self._rerun is not None and self._rerun.sample_due("visual_hz")
        if not (publish_ros or log_scene):
            return
        marks = self._extract_mark_points(ctx)
        if log_scene:
            try:
                self._rerun.scene(ctx, navigation, team_roles or {}, search_points, marks)
            except Exception as exc:
                self._rerun.disable(exc)
        if not publish_ros:
            return
        scene = MarkerScene.capture(ctx, navigation, frame_id, team_roles, search_points, marks)
        if not self._background:
            self._render(scene)
            return
        self._next_ros = now + 1. / 15.
        if self._worker is None:
            self._worker = marker_worker(self._render, self._node.get_logger())
        self._worker.submit(scene)

    def _render(self, scene: MarkerScene) -> None:
        # All markers in this array describe the same frame.
        self._stamp = self._now()
        try:
            self._publish_scene(scene)
        finally:
            self._stamp = None

    def _publish_scene(self, ctx: MarkerScene) -> None:
        frame_id, navigation = ctx.frame_id, ctx.navigation
        now = self._sample_time()
        ros_field = now >= self._next_field or (self._simulation and now < self._last_field_time)
        self._last_field_time = now
        if ctx.field is not None and ros_field:
            self.publish_field_markers(
                field_length=ctx.field.length, field_width=ctx.field.width,
                penalty_dist=ctx.field.penaltyDist,
                goal_area_length=ctx.field.goalAreaLength,
                goal_area_width=ctx.field.goalAreaWidth,
                penalty_area_length=ctx.field.penaltyAreaLength,
                penalty_area_width=ctx.field.penaltyAreaWidth,
                center_radius=ctx.field.circleRadius, frame_id=frame_id, publish_ros=ros_field)
            self._next_field = now + 2.

        arr = MarkerArray()
        if ctx.self_pose is not None:
            arr.markers.append(self.create_robot_marker(
                ctx.self_pose.x, ctx.self_pose.y, ctx.self_pose.theta, frame_id))
        if ctx.ball.is_known:
            arr.markers.append(self.create_ball_marker(
                ctx.ball.field_x, ctx.ball.field_y, frame_id=frame_id,
                is_detected=ctx.ball.is_currently_detected))
            arr.markers.append(self.create_ball_end_marker(
                ctx.ball.end_field_x, ctx.ball.end_field_y, frame_id))
        else:
            arr.markers.extend([self.delete_ball_marker(frame_id),
                                self.delete_ball_end_marker(frame_id)])
        if ctx.team_ball is not None and ctx.team_ball.is_known:
            arr.markers.append(self.create_team_ball_marker(
                ctx.team_ball.field_x, ctx.team_ball.field_y, frame_id))
        else:
            arr.markers.append(self.delete_team_ball_marker(frame_id))

        arr.markers.extend(self.create_role_markers(ctx, ctx.team_roles, frame_id))

        arr.markers.extend(self._delete_namespace("teammates", frame_id))
        arr.markers.extend(self._delete_namespace("teammate_balls", frame_id))
        for player_id, teammate in ctx.teammates.items():
            if teammate.available:
                arr.markers.append(
                    self.create_teammate_marker(
                        teammate.team_id,
                        player_id,
                        teammate.pose_x,
                        teammate.pose_y,
                        frame_id,
                    )
                )
            if teammate.ball_valid:
                arr.markers.append(self.create_teammate_ball_marker(
                    teammate.team_id, player_id, teammate.ball_field_x,
                    teammate.ball_field_y, frame_id=frame_id))
        arr.markers.extend(self.create_observed_mark_point_markers(ctx.marks, frame_id))
        if navigation.target is not None:
            arr.markers.append(self.create_motion_target_marker(
                navigation.target.x, navigation.target.y, navigation.target.theta, frame_id))
        else:
            arr.markers.append(self.delete_motion_target_marker(frame_id))
        arr.markers.extend(self.delete_waypoints_markers(frame_id))
        arr.markers.extend(self.create_waypoints_markers(navigation.path, frame_id))
        arr.markers.extend(self.delete_waypoints_markers(frame_id, namespace="search_points"))
        arr.markers.extend(self.create_waypoints_markers(
            ctx.search_points, frame_id, namespace="search_points"))
        arr.markers.append(self.create_waypoint_marker(
            navigation.waypoint.x, navigation.waypoint.y, frame_id)
            if navigation.waypoint is not None else self.delete_waypoint_marker(frame_id))
        arr.markers.extend(self.delete_obstacle_markers(frame_id))
        arr.markers.extend(self.create_obstacle_markers(ctx.obstacles, frame_id))
        self.publish_markers(arr)

    def _extract_mark_points(self, ctx) -> list[tuple[float, float, str]]:
        if ctx.self_pose is None:
            return []
        points = []
        ct, st = math.cos(ctx.self_pose.theta), math.sin(ctx.self_pose.theta)
        if ctx.detections is None:
            frames = ctx.get("reference.frames")
            if frames and 0. <= ctx.now - frames[-1]["stamp"] <= .23:
                for obj in frames[-1]["objects"]:
                    label = _REFERENCE_MARKS.get(obj["label"])
                    if label:
                        x, y = obj["position"]
                        points.append((ctx.self_pose.x + x*ct - y*st,
                                       ctx.self_pose.y + x*st + y*ct, label))
            return points
        try:
            for detection in ctx.detections.detections:
                if not detection.results:
                    continue
                result = detection.results[0]
                class_id = result.hypothesis.class_id
                if class_id not in MARKER_CLASS_SET:
                    continue
                p = result.pose.pose.position
                points.append((ctx.self_pose.x + p.x * ct - p.y * st,
                               ctx.self_pose.y + p.x * st + p.y * ct,
                               class_id))
        except (AttributeError, IndexError, TypeError):
            return []
        return points

    def _delete_namespace(self, namespace: str, frame_id: str) -> list[Marker]:
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = self._now()
        marker.ns = namespace
        marker.action = Marker.DELETEALL
        return [marker]


    # Complete field map

    def publish_field_markers(self, field_length: float, field_width: float,
                              penalty_dist: float,
                              goal_area_length: float, goal_area_width: float,
                              penalty_area_length: float, penalty_area_width: float,
                              center_radius: float,
                              frame_id: str = "map", *, publish_ros: bool = True) -> MarkerArray:
        """Publish persistent field lines, areas and penalty marks. Call once when dimensions become
        available or refresh on each tick.
        """
        arr = MarkerArray()
        arr.markers.append(self.create_field_boundary_marker(field_length, field_width, frame_id))
        arr.markers.append(self.create_field_center_line_marker(field_width, frame_id))
        arr.markers.append(self.create_field_center_circle_marker(center_radius, frame_id))
        arr.markers.append(self.create_goal_area_marker(True,  field_length, goal_area_length, goal_area_width, frame_id))
        arr.markers.append(self.create_goal_area_marker(False, field_length, goal_area_length, goal_area_width, frame_id))
        arr.markers.append(self.create_penalty_area_marker(True,  field_length, penalty_area_length, penalty_area_width, frame_id))
        arr.markers.append(self.create_penalty_area_marker(False, field_length, penalty_area_length, penalty_area_width, frame_id))
        line_width = field_details(field_length, field_width).line_width
        for line in arr.markers:
            line.scale.x = line_width
        arr.markers.append(self.create_penalty_point_marker(True,  field_length, penalty_dist, frame_id))
        arr.markers.append(self.create_penalty_point_marker(False, field_length, penalty_dist, frame_id))
        if publish_ros:
            self.publish_markers(arr)
        return arr
