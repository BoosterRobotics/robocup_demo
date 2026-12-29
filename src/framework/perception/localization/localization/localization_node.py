from __future__ import annotations

import math
import json
import os
import signal
import time
import threading
from collections import Counter, deque
from contextlib import nullcontext
from dataclasses import dataclass

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rclpy.time import Time
from rclpy.action import ActionServer, GoalResponse, CancelResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup

from builtin_interfaces.msg import Time as TimeMsg
from std_msgs.msg import Float64MultiArray, String
from geometry_msgs.msg import Pose2D, PoseArray, TransformStamped
from vision_msgs.msg import Detection2DArray
from soccer_interfaces.action import EnterField
from tf2_ros import TransformBroadcaster

from localization.field_dimensions import DEFAULT_FIELD_TYPE, FIELD_PRESETS, FieldMarker, calc_field_markers
from localization.field_codec import field_dimensions_from_json
from localization.particle_filter import ParticleFilter, PoseBox2D
from localization.particle_filter import Pose2D as PFPose2D
from localization.feature_locator import FeatureLocator, DetectedLine


@dataclass
class _OdomSnapshot:
    """Arrival time and pose in the odometry frame."""

    stamp: Time
    x: float
    y: float
    theta: float


def _trans_coord(
    x_in: float,
    y_in: float,
    theta_in: float,
    tx: float,
    ty: float,
    ttheta: float,
) -> tuple[float, float, float]:
    """Apply the transform (tx, ty, ttheta) to (x_in, y_in, theta_in)."""
    c, s = math.cos(ttheta), math.sin(ttheta)
    xo = c * x_in - s * y_in + tx
    yo = s * x_in + c * y_in + ty
    to = theta_in + ttheta
    return xo, yo, to


class LocalizationNode(Node):
    """Estimate and publish field pose using odometry, landmark detections and lines. Odometry accumulates
    robot motion and drifts. Particle filtering and feature matching correct the odom-to-field transform.
    Composing both transforms yields the robot pose in field coordinates.
    """

    ODOM_BUFFER_SIZE = 200  # About 2 seconds of exposure-time history at 100 Hz.
    # DDS holds work still to be processed, not the interpolation history.
    # At ~100 Hz 32 pending callbacks can already exceed the 250 ms pose
    # deadline. Keep a short burst and retain processed samples separately.
    REAL_ODOM_QUEUE_DEPTH = 4
    ENTER_FIELD_MAX_ATTEMPTS = 300
    ENTER_FIELD_TIMEOUT_SEC = 10.0  # Limit wall time to 10 seconds even if no markers arrive.
    CORRECTION_INTERVAL_NS = 500_000_000  # 500ms

    def __init__(self) -> None:
        super().__init__("localization")

        namespace = self.get_namespace()
        robot_name = namespace.lstrip("/") if namespace and namespace != "/" else None

        field_type = self.declare_parameter("field_type", DEFAULT_FIELD_TYPE).value
        if field_type not in FIELD_PRESETS:
            raise ValueError(f"Unknown field_type {field_type!r}; choose from {', '.join(FIELD_PRESETS)}")
        self._field_dimensions = FIELD_PRESETS[field_type]

        self.declare_parameter("sim_detection", False)
        self._sim_detection: bool = self.get_parameter("sim_detection").value
        self.declare_parameter("sim_ground_truth", False)
        self._sim_ground_truth = self.get_parameter("sim_ground_truth").value
        self._ground_truth_pose = None
        if self._sim_ground_truth and not (robot_name and self.get_parameter("use_sim_time").value):
            raise ValueError("Physical ground-truth localization requires a namespaced simulation")

        self._tf_broadcaster = TransformBroadcaster(self)

        # Particle filter
        self._particle_filter = ParticleFilter(self._field_dimensions)

        # Landmark corrections
        self._feature_locator = FeatureLocator(
            self._field_dimensions, self._particle_filter
        )

        # Frame transforms
        self._odom_to_field = PFPose2D(0.0, 0.0, 0.0)
        self._odom_buffer: deque[_OdomSnapshot] = deque(
            maxlen=self.ODOM_BUFFER_SIZE
        )
        self._odom_buffer_lock = threading.Lock()
        self._latest_odom: _OdomSnapshot | None = None
        self._latest_markers_r: list[FieldMarker] = []
        self._last_correction_ns: int = 0

        # Publishers
        self._pose_pub = self.create_publisher(
            Pose2D, "soccer/localization/robot_pose", 10
        )

        detection_topic = (
            "soccer/sim/vision/detections"
            if self._sim_detection
            else "soccer/vision/detections"
        )
        field_line_topic = (
            "soccer/sim/vision/field_lines"
            if self._sim_detection
            else "soccer/vision/field_lines"
        )
        self.get_logger().info(f"Subscribing to detection topic: {detection_topic}")
        self.get_logger().info(
            f"Subscribing to field line topic: {field_line_topic}"
        )

        # Subscriptions
        self._det_sub = self.create_subscription(
            Detection2DArray,
            detection_topic,
            self._detections_callback,
            1,
        )
        self._fieldline_sub = self.create_subscription(
            PoseArray,
            field_line_topic,
            self._fieldline_callback,
            1,
        )

        self.declare_parameter("motion_backend", os.environ.get("SOCCER_MOTION_BACKEND", "booster"))
        motion_backend = self.get_parameter("motion_backend").value
        self._uses_bhuman_odometry = motion_backend == 'bhuman'
        self._real_bhuman = self._uses_bhuman_odometry and not self.get_parameter("use_sim_time").value
        # Only the real K1 receives odometry concurrently with visual localization.
        self._real_odom_lock = threading.Lock() if self._real_bhuman else nullcontext()
        self._estimate_pub = (self.create_publisher(String, "soccer/localization/estimate", 1)
                              if self._real_bhuman else None)
        self._origin_generation = None
        self._reference_field = None
        self._reference_localization_context = {}
        self._safe_from = 0.
        self._field_stats = Counter()
        self._next_field_log = 0.
        if self._uses_bhuman_odometry:
            from reference_perception.field import FieldTracking
            self._reference_field = FieldTracking()
            self.create_subscription(String, "soccer/reference/localization_context",
                self._reference_localization_callback, 1)
        self._motion_runtime = None
        self._motion_generation = 0
        self._motion_min_stamp_ns = 0
        self._motion_rebase_field = None
        self._motion_last_field = None
        self._motion_last_stamp_ns = -1
        self._motion_retired_runtimes = set()
        if motion_backend == "bhuman":
            self._motion_simulation = bool(self.get_parameter("use_sim_time").value)
            if bool(robot_name) != self._motion_simulation:
                raise ValueError("B-Human simulation needs a namespace; real K1 needs an empty namespace")
            self._motion_clock_ns = None
            from booster_msgs.msg import RpcRespMsg
            self._odom_group = MutuallyExclusiveCallbackGroup() if self._real_bhuman else None
            self._bhuman_odom_sub = self.create_subscription(
                RpcRespMsg, "bhuman_motion/odometry" if self._motion_simulation else "/bhuman_motion/odometry",
                self._real_bhuman_odometry_callback if self._real_bhuman else self._bhuman_odometry_callback,
                QoSProfile(depth=self.REAL_ODOM_QUEUE_DEPTH if self._real_bhuman else 1,
                           reliability=ReliabilityPolicy.BEST_EFFORT),
                callback_group=self._odom_group,
            )
        elif motion_backend == "booster":
            from booster_robotics_sdk_python import ChannelFactory, B1OdometerStateSubscriber
            ChannelFactory.Instance().Init(0)
            self._odometer_subscriber = B1OdometerStateSubscriber(self._odometer_callback)
            if robot_name:
                self._odometer_subscriber.InitChannelWithName(robot_name)
            else:
                self._odometer_subscriber.InitChannel()
        else:
            raise ValueError(f"Unsupported motion backend: {motion_backend!r}")

        # Publish the selected preset for the strategy.
        self._field_dim_pub = self.create_publisher(
            Float64MultiArray,
            "soccer/localization/field_dimensions",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self._publish_field_dimensions()

        # Always initialize the enter_field action state.
        self._enter_field_goal: ServerGoalHandle | None = None
        self._enter_field_lock = threading.RLock()
        self._enter_field_event = threading.Event()
        self._enter_field_attempt = 0

        if self._sim_ground_truth:
            params = json.loads(os.environ.get("BOOSTER_AGENT_START_PARAMS", "{}"))
            sim_robot_name = robot_name.rsplit("/", 1)[-1]
            team = os.environ.get("SOCCER_TEAM_ID") or params.get("team_id")
            if team is None:
                team = 1 if int(sim_robot_name.removeprefix("robot")) <= 5 else 2
            topic = f"/team{int(team)}/{sim_robot_name}/soccer/sim/ground_truth/robot_pose"
            self._ground_truth_sub = self.create_subscription(
                Pose2D, topic, self._ground_truth_callback,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
            )
            self.get_logger().info(f"Localization source: physics_ground_truth ({topic})")

        # The action server waits for visual localization.
        self._enter_field_action = ActionServer(
            self,
            EnterField,
            "soccer/localization/enter_field",
            execute_callback=self._enter_field_execute,
            goal_callback=self._enter_field_goal_cb,
            cancel_callback=self._enter_field_cancel_cb,
            callback_group=ReentrantCallbackGroup(),
        )

        # Only Studio can replace the pitch. Hardware vision uses the startup preset.
        if self.get_parameter("use_sim_time").value:
            self._field_info_sub = self.create_subscription(
                String,
                "/soccer/field_info",
                self._field_info_callback,
                QoSProfile(
                    depth=1,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL,
                    reliability=ReliabilityPolicy.RELIABLE,
                ),
            )

        self.get_logger().info(
            f"LocalizationNode started ("
            f"length={self._field_dimensions.length}, "
            f"width={self._field_dimensions.width})"
        )

    def destroy_node(self):
        if hasattr(self, "_odometer_subscriber"):
            self._odometer_subscriber.CloseChannel()
        super().destroy_node()

    # ------------------------------------------------------------------
    # Frame transforms
    # ------------------------------------------------------------------

    def _calibrate_odom(
        self, field_x: float, field_y: float, field_theta: float, odom: _OdomSnapshot
    ) -> None:
        """Compute odom-to-field from a localization fix and odometry at the same instant."""
        c, s = math.cos(odom.theta), math.sin(odom.theta)
        x_or = -c * odom.x - s * odom.y
        y_or = s * odom.x - c * odom.y
        theta_or = -odom.theta
        fx, fy, ft = _trans_coord(x_or, y_or, theta_or, field_x, field_y, field_theta)
        self._odom_to_field = PFPose2D(fx, fy, ft)
        if getattr(self, '_reference_field', None) is not None:
            self._reference_field.clear()
        self.get_logger().info(
            f"Calibrated odom->field: ({fx:.3f}, {fy:.3f}, {math.degrees(ft):.1f}°)"
        )

    def _odom_to_field_pose(self, odom: _OdomSnapshot) -> tuple[float, float, float]:
        """Transform an odometry pose to field coordinates."""
        return _trans_coord(
            odom.x,
            odom.y,
            odom.theta,
            self._odom_to_field.x,
            self._odom_to_field.y,
            self._odom_to_field.theta,
        )

    def _find_odom_at(self, stamp: Time) -> _OdomSnapshot | None:
        """Find the buffered odometry snapshot closest to the requested timestamp."""
        if stamp.nanoseconds < self._motion_min_stamp_ns:
            return None
        with self._odom_buffer_lock:
            if not self._odom_buffer:
                return None
            if self._uses_bhuman_odometry:
                # Ordered capture stamps. Most exposures are only a few
                # samples behind the head of the history; avoid walking
                # through two seconds of old samples under the odometry lock.
                if stamp.nanoseconds > self._odom_buffer[-1].stamp.nanoseconds:
                    return None
                after = None
                for before in reversed(self._odom_buffer):
                    if before.stamp.nanoseconds == stamp.nanoseconds:
                        return _OdomSnapshot(stamp, before.x, before.y, before.theta)
                    if before.stamp.nanoseconds < stamp.nanoseconds:
                        break
                    after = before
                else:
                    return None
                left = stamp.nanoseconds - before.stamp.nanoseconds
                right = after.stamp.nanoseconds - stamp.nanoseconds
                if max(left, right) > 85_000_000:
                    return None
                t = left / (left + right)
                return _OdomSnapshot(stamp, before.x+t*(after.x-before.x), before.y+t*(after.y-before.y),
                    before.theta+t*math.remainder(after.theta-before.theta, 2.*math.pi))
            best: _OdomSnapshot | None = None
            best_dt = float("inf")
            stamp_ns = stamp.nanoseconds
            for snap in self._odom_buffer:
                dt = abs(snap.stamp.nanoseconds - stamp_ns)
                if dt < best_dt:
                    best_dt = dt
                    best = snap
            if self._uses_bhuman_odometry and best_dt > 100_000_000:
                return None
            return best

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    def _field_info_callback(self, msg: String) -> None:
        try:
            dimensions = field_dimensions_from_json(msg.data)
        except ValueError as exc:
            self.get_logger().warning(f"Ignoring invalid /soccer/field_info: {exc}")
            return
        if dimensions == self._field_dimensions:
            return

        # Regenerate both landmark and line caches whenever dimensions change.
        self._particle_filter = ParticleFilter(dimensions)
        self._feature_locator = FeatureLocator(dimensions, self._particle_filter)
        self._last_correction_ns = 0
        self._field_dimensions = dimensions
        if self._reference_field is not None:
            with self._real_odom_lock:
                self._reference_field.clear()
        self._publish_field_dimensions()
        self.get_logger().info(
            f"Updated field dimensions from /soccer/field_info: "
            f"length={dimensions.length}, width={dimensions.width}"
        )

    def _publish_field_dimensions(self) -> None:
        msg = Float64MultiArray()
        msg.data = self._field_dimensions.to_list()
        self._field_dim_pub.publish(msg)
        self.get_logger().info("Published field dimensions.")

    def _publish_robot_pose(self, x: float, y: float, theta: float) -> None:
        msg = Pose2D()
        msg.x = x
        msg.y = y
        msg.theta = theta
        self._pose_pub.publish(msg)

    def _publish_odom_to_map_tf(
        self,
        stamp: Time,
        robot_field_x: float,
        robot_field_y: float,
        robot_field_theta: float,
    ) -> None:
        """Publish the reference map-to-odom TF. Despite the inherited method name, map is the parent and
        odom is the child. The message describes the odometry frame in map coordinates.
        """
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp.to_msg()
        tf_msg.header.frame_id = "map"
        tf_msg.child_frame_id = "odom"
        tf_msg.transform.translation.x = float(robot_field_x)
        tf_msg.transform.translation.y = float(robot_field_y)
        tf_msg.transform.translation.z = 0.0

        half_yaw = robot_field_theta * 0.5
        tf_msg.transform.rotation.x = 0.0
        tf_msg.transform.rotation.y = 0.0
        tf_msg.transform.rotation.z = math.sin(half_yaw)
        tf_msg.transform.rotation.w = math.cos(half_yaw)
        self._tf_broadcaster.sendTransform(tf_msg)

    # ------------------------------------------------------------------
    # Subscription callbacks
    # ------------------------------------------------------------------

    def _ground_truth_callback(self, msg: Pose2D) -> None:
        if not all(math.isfinite(v) for v in (msg.x, msg.y, msg.theta)):
            return
        stamp = self.get_clock().now()
        self._ground_truth_pose = (msg, stamp.nanoseconds)
        self._publish_robot_pose(msg.x, msg.y, msg.theta)
        self._publish_odom_to_map_tf(stamp, msg.x, msg.y, msg.theta)

    def _odometer_callback(self, msg) -> None:
        """Cache odometry, transform it to the field and publish robot_pose."""
        snap = _OdomSnapshot(
            stamp=self.get_clock().now(),
            x=msg.x,
            y=msg.y,
            theta=msg.theta,
        )
        self._accept_odometry(snap)

    def _real_bhuman_odometry_callback(self, msg) -> None:
        with self._real_odom_lock:
            self._bhuman_odometry_callback(msg)

    def _bhuman_odometry_callback(self, msg) -> None:
        try:
            data = json.loads(msg.body)
            now = self.get_clock().now().nanoseconds if self._motion_simulation else time.time_ns()
            if self._motion_simulation and self._motion_clock_ns is not None and now < self._motion_clock_ns:
                self._safe_from = 0.
                self._reference_localization_context = {}
                if getattr(self, '_reference_field', None) is not None:
                    self._reference_field.clear()
                self._motion_runtime = None
                self._motion_retired_runtimes.clear()
                self._motion_rebase_field = None
                self._motion_last_field = None
                self._motion_last_stamp_ns = -1
                self._odom_to_field = PFPose2D(0., 0., 0.)
                self._latest_odom = None
                with self._odom_buffer_lock:
                    self._odom_buffer.clear()
                self._latest_markers_r = []
                self._last_correction_ns = 0
                self._motion_min_stamp_ns = now
                self._motion_generation += 1
            self._motion_clock_ns = now
            age = (now - data["stamp_ns"]) * 1e-9
            pose = data["pose"]
            if (bool(data.get("simulation", False)) != self._motion_simulation
                    or data["protocol"] != 1 or not -0.1 <= age <= 0.3
                    or len(pose) != 3 or not all(math.isfinite(v) for v in pose)):
                return
            if data['runtime_id'] in self._motion_retired_runtimes:
                return
            if self._motion_runtime != data["runtime_id"]:
                if getattr(self, '_reference_field', None) is not None:
                    self._reference_field.clear()
                if self._motion_runtime is not None:
                    self._motion_retired_runtimes.add(self._motion_runtime)
                    if self._latest_odom is not None:
                        self._motion_rebase_field = self._odom_to_field_pose(self._latest_odom)
                    elif self._motion_last_field is not None:
                        self._motion_rebase_field = self._motion_last_field
                    self._motion_generation += 1
                with self._odom_buffer_lock:
                    self._odom_buffer.clear()
                self._latest_odom = None
                self._latest_markers_r = []
                self._last_correction_ns = 0
                self._motion_min_stamp_ns = data['stamp_ns']
                self._motion_last_stamp_ns = -1
                self._motion_runtime = data["runtime_id"]
                self._origin_generation = None
            generation = data.get("localization_generation", 0)
            if self._origin_generation is not None and generation < self._origin_generation:
                return
            if data['stamp_ns'] <= self._motion_last_stamp_ns:
                return
            if self._origin_generation is not None and generation != self._origin_generation:
                self._motion_generation += 1
                self._motion_min_stamp_ns = data["stamp_ns"]
                with self._odom_buffer_lock:
                    self._odom_buffer.clear()
                self._latest_odom = None
                if self._reference_field is not None:
                    self._reference_field.clear()
            self._origin_generation = generation
            self._motion_last_stamp_ns = data['stamp_ns']
            if data.get('odometry_valid', True) is not True:
                if getattr(self, '_reference_field', None) is not None:
                    self._reference_field.clear()
                with self._odom_buffer_lock:
                    self._odom_buffer.clear()
                self._latest_odom = None
                self._latest_markers_r = []
                self._motion_min_stamp_ns = max(self._motion_min_stamp_ns, data['stamp_ns'])
                return
            if self._latest_odom is None:
                self._motion_min_stamp_ns = max(self._motion_min_stamp_ns, data['stamp_ns'])
            snap = _OdomSnapshot(
                stamp=Time(nanoseconds=data["stamp_ns"], clock_type=self.get_clock().clock_type),
                x=pose[0], y=pose[1], theta=pose[2],
            )
            if self._latest_odom and snap.stamp.nanoseconds <= self._latest_odom.stamp.nanoseconds:
                return
            if self._motion_rebase_field is not None:
                # Preserve the last field pose across a process/odom-origin
                # restart: T_field_newodom = T_field_robot * inv(T_newodom_robot).
                # Demo still performs its normal visual relocalization.
                self._calibrate_odom(*self._motion_rebase_field, snap)
                self._motion_rebase_field = None
            self._accept_odometry(snap)
            self._motion_last_field = self._odom_to_field_pose(snap)
        except (ValueError, TypeError, KeyError):
            return

    def _accept_odometry(self, snap: _OdomSnapshot) -> None:
        with self._odom_buffer_lock:
            self._odom_buffer.append(snap)
        self._latest_odom = snap

        if self._sim_ground_truth:
            return

        fx, fy, ft = self._odom_to_field_pose(snap)
        if getattr(self, "_estimate_pub", None) is not None:
            # One atomic association of the transform, its time and the
            # odometry origin. Pose2D remains available to existing tools.
            tracker = self._reference_field
            stamp_ns = snap.stamp.nanoseconds
            estimate = dict(stamp_ns=stamp_ns, runtime_id=self._motion_runtime,
                            generation=self._origin_generation, pose=(fx, fy, ft),
                            odom=(snap.x, snap.y, snap.theta),
                            quality=tracker.quality(stamp_ns * 1e-9),
                            covariance=tracker.covariance, ambiguous=tracker.ambiguous,
                            last_match=tracker.last_match)
            self._estimate_pub.publish(String(data=json.dumps(estimate, allow_nan=False)))
        self._publish_robot_pose(fx, fy, ft)
        self._publish_odom_to_map_tf(snap.stamp, fx, fy, ft)

    def _detections_callback(self, msg: Detection2DArray) -> None:
        """Extract landmarks. Field entry localization takes priority over incremental correction."""
        if self._sim_ground_truth:
            return
        if self._uses_bhuman_odometry and (self._latest_odom is None or
                Time.from_msg(msg.header.stamp).nanoseconds < self._motion_min_stamp_ns):
            return
        markers_r = self._extract_markers(msg)
        self._latest_markers_r = markers_r

        if not markers_r:
            return

        if self._enter_field_goal is not None:
            self._try_enter_field_locate(msg.header.stamp, markers_r)
            return

        if getattr(self, '_reference_field', None) is not None:
            self._reference_observe('marks', msg.header.stamp, [],
                [(m.x, m.y, {'L':0, 'T':1, 'X':2, 'P':3}[m.type])
                 for m in sorted(markers_r, key=lambda m: -m.confidence)
                 if m.type in ('L','T','X','P') and m.confidence >= .55
                 and math.isfinite(m.x) and math.isfinite(m.y)])
        else:
            self._try_feature_correction(msg.header.stamp, markers_r)

    def _reference_localization_callback(self, msg):
        try:
            value = json.loads(msg.data)
            if (isinstance(value.get('stamp'), (int,float)) and math.isfinite(value['stamp'])
                    and isinstance(value.get('enabled'), bool)):
                # Cut at the first safe report, not the last unsafe one: a
                # camera exposure can fall between these two reports.
                previous = self._reference_localization_context
                if previous.get('motion_safe') is False and value.get('motion_safe') is True:
                    self._safe_from = value['stamp']
                self._reference_localization_context = value
                if not value['enabled']:
                    with self._real_odom_lock:
                        self._reference_field.clear()
        except (ValueError, TypeError):
            pass

    def _reference_observe(self, source, stamp_msg, lines, marks):
        from reference_perception.field import turning_fast
        from reference_perception.timeline import compose, relative

        now = self.get_clock().now().nanoseconds * 1e-9
        stamp = Time.from_msg(stamp_msg)
        exposure = stamp.nanoseconds * 1e-9
        stats = self._field_stats
        if self._real_bhuman and now >= self._next_field_log:
            if stats:
                self.get_logger().info(
                    f"[field_tracking] lines={stats['lines']} marks={stats['marks']} "
                    f"matched_lines={stats['matched_lines']} matched_marks={stats['matched_marks']} "
                    f"no_odom={stats['no_odom']} disabled={stats['disabled']} "
                    f"unsafe={stats['unsafe']} turning={stats['turning']} "
                    f"odom_behind={stats['odom_behind']} max_odom_lag_ms={stats['odom_lag_ms']:.1f} "
                    f"max_shift_m={stats['shift']:.3f} max_turn_deg={stats['angle']:.2f} "
                    f"relocalized={self._reference_field.relocalized}")
                stats.clear()
            self._next_field_log = now + 1.
        stats[source] += len(lines) + len(marks)
        with self._real_odom_lock:
            permission = self._reference_localization_context
            if not (permission.get('enabled') and 0. <= now-permission.get('stamp', -1.) <= .5):
                stats['disabled'] += 1
                self._reference_field.clear()
                return
            if permission.get('motion_safe') is False or exposure < self._safe_from:
                stats['unsafe'] += 1
                return
            odom = self._find_odom_at(stamp)
            if odom is None:
                stats['no_odom'] += 1
                if self._latest_odom is not None:
                    lag = stamp.nanoseconds - self._latest_odom.stamp.nanoseconds
                    if lag > 0:
                        stats['odom_behind'] += 1
                        stats['odom_lag_ms'] = max(stats['odom_lag_ms'], lag * 1e-6)
                return
            # Protect both ends of the camera pipeline: no update during a
            # fast turn, and no delayed, blurred frames after it has ended.
            latest = self._latest_odom
            if (turning_fast(odom.theta, stamp.nanoseconds, self._odom_buffer)
                    or (latest.stamp.nanoseconds > stamp.nanoseconds
                        and turning_fast(latest.theta, latest.stamp.nanoseconds, self._odom_buffer))):
                stats['turning'] += 1
                return
            kinds = {'L':0, 'T':1, 'X':2, 'P':3}
            map_marks = [(m.x,m.y,kinds[m.type]) for m in calc_field_markers(self._field_dimensions)]
            result = self._reference_field.observe(source, exposure, now,
                self._odom_to_field_pose(odom), (odom.x,odom.y,odom.theta), lines, marks,
                self._field_dimensions, map_marks, True)
            if result:
                field, reference_odom = result
                stats['matched_' + source] += self._reference_field.accepted
                old = self._odom_to_field
                predicted = compose((old.x, old.y, old.theta), reference_odom)
                dx, dy, dyaw = relative(predicted, field)
                stats['shift'] = max(stats['shift'], math.hypot(dx, dy))
                stats['angle'] = max(stats['angle'], abs(math.degrees(math.remainder(dyaw, math.tau))))
                transform = compose(field, relative(reference_odom, (0.,0.,0.)))
                self._odom_to_field = PFPose2D(*transform)

    def _try_feature_correction(
        self, det_stamp: TimeMsg, markers_r: list[FieldMarker]
    ) -> None:
        """Correct the current pose using a local feature pattern."""
        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self._last_correction_ns < self.CORRECTION_INTERVAL_NS:
            return

        stamp = Time.from_msg(det_stamp)
        odom = self._find_odom_at(stamp)
        if odom is None:
            return

        fx, fy, ft = self._odom_to_field_pose(odom)
        current_pose = PFPose2D(fx, fy, ft)

        result = self._feature_locator.try_correct(markers_r, current_pose)
        debug = "; ".join(self._feature_locator.debug_log)

        if result is None:
            self.get_logger().debug(f"Feature correction: no match | {debug}")
            return

        new_x = current_pose.x + result.dx
        new_y = current_pose.y + result.dy
        self._calibrate_odom(new_x, new_y, current_pose.theta, odom)
        self._last_correction_ns = now_ns
        self.get_logger().info(
            f"Feature correction [{result.method}]: "
            f"drift={result.drift:.3f}, pose=({new_x:.2f}, {new_y:.2f}) | {debug}"
        )

    def _fieldline_callback(self, msg: PoseArray) -> None:
        """Apply a correction from field line detections."""
        if self._sim_ground_truth:
            return
        if self._uses_bhuman_odometry and (self._latest_odom is None or
                Time.from_msg(msg.header.stamp).nanoseconds < self._motion_min_stamp_ns):
            return
        if self._enter_field_goal is not None:
            return

        if getattr(self, '_reference_field', None) is not None:
            lines = [(a.position.x, a.position.y, b.position.x, b.position.y)
                for a, b in zip(msg.poses[::2], msg.poses[1::2])]
            self._reference_observe('lines', msg.header.stamp, lines, [])
            return

        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self._last_correction_ns < self.CORRECTION_INTERVAL_NS:
            return

        odom = self._latest_odom
        if odom is None:
            return

        fx, fy, ft = self._odom_to_field_pose(odom)
        current_pose = PFPose2D(fx, fy, ft)

        lines_field = self._parse_field_lines(msg, current_pose)
        if not lines_field:
            return

        result = self._feature_locator.try_line_correct(
            lines_field,
            current_pose,
            self._latest_markers_r,
        )
        debug = "; ".join(self._feature_locator.debug_log)

        if result is None:
            self.get_logger().debug(f"Line correction: no match | {debug}")
            return

        new_x = current_pose.x + result.dx
        new_y = current_pose.y + result.dy
        self._calibrate_odom(new_x, new_y, current_pose.theta, odom)
        self._last_correction_ns = now_ns
        self.get_logger().info(
            f"Line correction [{result.method}]: "
            f"drift={result.drift:.3f}, pose=({new_x:.2f}, {new_y:.2f}) | {debug}"
        )

    def _parse_field_lines(
        self,
        msg: PoseArray,
        current_pose: PFPose2D,
    ) -> list[DetectedLine]:
        """Transform consecutive PoseArray pairs into field-space DetectedLine segments."""
        poses = msg.poses
        lines: list[DetectedLine] = []
        c, s = math.cos(current_pose.theta), math.sin(current_pose.theta)
        for i in range(0, len(poses) - 1, 2):
            p0, p1 = poses[i], poses[i + 1]
            conf = min(p0.orientation.w, p1.orientation.w)
            # robot frame → field frame
            rx0, ry0 = p0.position.x, p0.position.y
            rx1, ry1 = p1.position.x, p1.position.y
            fx0 = c * rx0 - s * ry0 + current_pose.x
            fy0 = s * rx0 + c * ry0 + current_pose.y
            fx1 = c * rx1 - s * ry1 + current_pose.x
            fy1 = s * rx1 + c * ry1 + current_pose.y
            lines.append(DetectedLine(fx0, fy0, fx1, fy1, conf))
        return lines

    # ------------------------------------------------------------------
    # EnterField Action
    # ------------------------------------------------------------------

    def _enter_field_goal_cb(self, goal_request) -> GoalResponse:
        if self._enter_field_goal is not None:
            self.get_logger().warn("enter_field: rejecting new goal, already active")
            return GoalResponse.REJECT
        self.get_logger().info("enter_field: goal accepted")
        return GoalResponse.ACCEPT

    def _enter_field_cancel_cb(self, goal_handle: ServerGoalHandle) -> CancelResponse:
        self.get_logger().info("enter_field: cancel requested")
        return CancelResponse.ACCEPT

    def _enter_field_execute(self, goal_handle: ServerGoalHandle) -> EnterField.Result:
        """Wait for the detection callback to localize or exhaust the attempt budget."""
        with self._real_odom_lock, self._enter_field_lock:
            self._enter_field_attempt = 0
            self._enter_field_event.clear()
            motion_generation = self._motion_generation
            self._enter_field_generation = motion_generation
            self._enter_field_goal = goal_handle
        _deadline = self.get_clock().now().nanoseconds + int(
            self.ENTER_FIELD_TIMEOUT_SEC * 1e9
        )

        self.get_logger().info("enter_field: waiting for localization input...")

        while not self._enter_field_event.is_set():
            if motion_generation != self._motion_generation:
                with self._enter_field_lock:
                    if self._enter_field_goal is None:
                        break
                    self._enter_field_goal = None
                goal_handle.abort()
                res = EnterField.Result()
                res.success = False
                res.message = 'motion odometry origin changed; retry localization'
                return res
            if goal_handle.is_cancel_requested:
                with self._enter_field_lock:
                    self._enter_field_goal = None
                goal_handle.canceled()
                res = EnterField.Result()
                res.success = False
                res.message = "canceled by client"
                return res

            if self._sim_ground_truth and self._ground_truth_pose is not None:
                pose, stamp_ns = self._ground_truth_pose
                age_ns = self.get_clock().now().nanoseconds - stamp_ns
                if 0 <= age_ns <= 500_000_000:
                    with self._enter_field_lock:
                        self._enter_field_goal = None
                    res = EnterField.Result()
                    res.success = True
                    res.x, res.y, res.theta = pose.x, pose.y, pose.theta
                    res.residual = 0.0
                    res.message = "physics_ground_truth"
                    goal_handle.succeed()
                    return res

            if self._enter_field_attempt >= self.ENTER_FIELD_MAX_ATTEMPTS:
                with self._enter_field_lock:
                    if self._enter_field_goal is None:
                        # The localization callback owns the request. Wait for its event.
                        break
                    self._enter_field_goal = None
                goal_handle.abort()
                res = EnterField.Result()
                res.success = False
                res.message = f"failed after {self.ENTER_FIELD_MAX_ATTEMPTS} attempts"
                return res

            if self.get_clock().now().nanoseconds >= _deadline:
                with self._enter_field_lock:
                    if self._enter_field_goal is None:
                        break
                    self._enter_field_goal = None
                goal_handle.abort()
                res = EnterField.Result()
                res.success = False
                res.message = f"timed out after {self.ENTER_FIELD_TIMEOUT_SEC:.0f}s waiting for localization input"
                self.get_logger().warn(f"enter_field: {res.message}")
                return res

            self._enter_field_event.wait(timeout=0.5)

        # Wait until _try_enter_field_locate has stored the result.
        self._enter_field_event.wait()
        return self._enter_field_result

    def _try_enter_field_locate(
        self, det_stamp: TimeMsg, markers_r: list[FieldMarker]
    ) -> None:
        """Try entry localization in the detection callback and signal the action thread on success."""
        goal_handle = self._enter_field_goal
        if goal_handle is None:
            return

        self._enter_field_attempt += 1

        fd = self._field_dimensions
        constraints = PoseBox2D(
            xmin=-fd.length / 2,
            xmax=-fd.circle_radius,
            ymin=-fd.width / 2 - 1.0,
            ymax=fd.width / 2 + 1.0,
            thetamin=-math.pi / 2 - math.pi / 6,
            thetamax=math.pi / 2 + math.pi / 6,
        )
        locate_result = self._particle_filter.locate(markers_r, constraints)

        feedback = EnterField.Feedback()
        feedback.attempt = self._enter_field_attempt
        feedback.marker_count = len(markers_r)
        feedback.status = locate_result.message
        goal_handle.publish_feedback(feedback)

        self.get_logger().info(
            f"enter_field [{self._enter_field_attempt}]: {locate_result.message} "
            f"(markers={len(markers_r)}, residual={locate_result.residual:.3f}, "
            f"{locate_result.msecs:.1f}ms)"
        )

        if not locate_result.success:
            return

        if self._real_bhuman:
            with self._real_odom_lock, self._enter_field_lock:
                if (self._enter_field_goal is not goal_handle or goal_handle.is_cancel_requested
                        or self._motion_generation != self._enter_field_generation):
                    return
                self._finish_enter_field_locate(goal_handle, det_stamp, locate_result)
        else:
            self._finish_enter_field_locate(goal_handle, det_stamp, locate_result)

    def _finish_enter_field_locate(self, goal_handle, det_stamp, locate_result) -> None:
        stamp = Time.from_msg(det_stamp)
        odom = self._find_odom_at(stamp)
        if odom is None:
            self.get_logger().warn(
                "enter_field: no matching odom for detection timestamp"
            )
            return

        self._calibrate_odom(
            locate_result.pose.x, locate_result.pose.y, locate_result.pose.theta, odom
        )

        res = EnterField.Result()
        res.success = True
        res.x = locate_result.pose.x
        res.y = locate_result.pose.y
        res.theta = locate_result.pose.theta
        res.message = locate_result.message
        res.residual = locate_result.residual

        # Claim the goal atomically to exclude timeouts, aborts and later frames.
        with self._enter_field_lock:
            if self._enter_field_goal is None:
                return  # Discard this result if an abort or timeout already claimed the goal.
            self._enter_field_goal = None

        goal_handle.succeed()
        self._enter_field_result = res
        self._enter_field_event.set()

    # ------------------------------------------------------------------
    # Landmark extraction
    # ------------------------------------------------------------------

    _CLASS_TO_MARKER_TYPE: dict[str, str] = {
        "L_cross": "L",
        "T_cross": "T",
        "X_cross": "X",
        "Penalty_point": "P",
    }

    def _extract_markers(self, msg: Detection2DArray) -> list[FieldMarker]:
        """Extract usable robot-relative landmarks from Detection2DArray."""
        markers: list[FieldMarker] = []
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0]
            mt = self._CLASS_TO_MARKER_TYPE.get(hyp.hypothesis.class_id)
            if mt is None:
                continue
            pos = hyp.pose.pose.position
            markers.append(FieldMarker(mt, pos.x, pos.y, hyp.hypothesis.score))
        return markers


def main(args=None):
    rclpy.init(args=args)
    node = LocalizationNode()
    # The blocking EnterField action, vision and odometry each need a worker.
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=3 if node._real_bhuman else None)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # ROS launch and the systemd match scope both interrupt this process.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
