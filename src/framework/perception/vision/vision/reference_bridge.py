"""Preserve reference vision capture stamps and metadata across ROS messages."""

import json
import math
import os
from pathlib import Path
import signal
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseArray
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from vision_interface.msg import Detections, LineSegments

# Keep the native labels in reference observations, but publish the class IDs
# used by the soccer localization and strategy consumers on Detection2DArray.
SOCCER_LABELS = {
    "LCross": "L_cross", "TCross": "T_cross", "XCross": "X_cross",
    "PenaltyPoint": "Penalty_point", "BRMarker": "BR_marker",
}


class ReferenceVisionBridge(Node):
    def __init__(self):
        super().__init__("reference_vision_bridge")
        self._first_frame = True
        self._last_frame = time.monotonic()
        self.create_timer(5., self.report_stall)
        self.detections = self.create_publisher(
            Detection2DArray, "soccer/vision/detections", 2
        )
        self.observations = self.create_publisher(
            String, "soccer/reference/observations", 2
        )
        self.lines = self.create_publisher(PoseArray, "soccer/vision/field_lines", 2)
        self.create_subscription(
            Detections, "/booster_vision/detection", self.detect, 2
        )
        self.create_subscription(
            LineSegments, "/booster_vision/line_segments", self.segment, 2
        )

    def report_stall(self):
        if time.monotonic() - self._last_frame >= 5.:
            self.get_logger().warning("No detection frames for 5s; check Camera Perf in vision.log")

    def detect(self, msg):
        bridge_start = time.time_ns()
        out = Detection2DArray(header=msg.header)
        # Source matches read the native observations directly. Keep the
        # compatibility JSON topic available to independent ROS subscribers.
        send_metadata = self.observations.get_subscription_count() != 0
        objects = []
        for obj in msg.detected_objects:
            position = obj.position_projection
            radius = float(obj.target_uv[2]) if len(obj.target_uv) > 2 else 0.0
            # A singular projection must not make JSON serialization terminate
            # the bridge, or discard the other valid percepts in this frame.
            values = (*position[:2], obj.confidence, radius,
                      *obj.position_covariance, *obj.position_covariance_stand)
            if len(position) < 2 or not all(math.isfinite(v) for v in values):
                continue
            d = Detection2D(header=msg.header)
            result = ObjectHypothesisWithPose()
            result.hypothesis.class_id = SOCCER_LABELS.get(obj.label, obj.label)
            result.hypothesis.score = obj.confidence * 0.01
            result.pose.pose.position.x, result.pose.pose.position.y = map(
                float, position[:2]
            )
            covariance = list(obj.position_covariance)
            for i, j in enumerate((0, 1, 6, 7)):
                result.pose.covariance[j] = covariance[i]
            d.results = [result]
            d.bbox.center.position.x = (obj.xmin + obj.xmax) * 0.5
            d.bbox.center.position.y = (obj.ymin + obj.ymax) * 0.5
            d.bbox.size_x, d.bbox.size_y = float(obj.xmax - obj.xmin), float(
                obj.ymax - obj.ymin
            )
            out.detections.append(d)
            if not send_metadata:
                continue
            objects.append(
                dict(
                    label=obj.label,
                    color=obj.color,
                    confidence=obj.confidence,
                    position=list(position[:2]),
                    covariance=covariance,
                    covariance_stand=list(obj.position_covariance_stand),
                    bbox=[obj.xmin, obj.ymin, obj.xmax, obj.ymax],
                    radius=radius,
                )
            )
        if send_metadata:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            data = dict(stamp=stamp, objects=objects, _bridge_start_ns=bridge_start,
                        _bridge_ready_ns=time.time_ns())
            self.observations.publish(String(data=json.dumps(data, allow_nan=False)))
        self.detections.publish(out)
        self._last_frame = time.monotonic()
        if getattr(self, "_first_frame", False):
            self._first_frame = False
            self.get_logger().info(f"First detection frame: {len(out.detections)} projected objects")
            if folder := os.getenv("SOCCER_READY_DIR"):
                (Path(folder) / "vision").touch()

    def segment(self, msg):
        out = PoseArray(header=msg.header)
        # Reference lines carry four ground coordinates per segment.
        for i in range(0, len(msg.coordinates) - 3, 4):
            if not all(math.isfinite(v) for v in msg.coordinates[i : i + 4]):
                continue
            for j in (i, i + 2):
                pose = Pose()
                pose.position.x, pose.position.y = map(
                    float, msg.coordinates[j : j + 2]
                )
                out.poses.append(pose)
        self.lines.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ReferenceVisionBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Both the scope and ROS launch may send SIGINT during shutdown.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        rclpy.try_shutdown()
