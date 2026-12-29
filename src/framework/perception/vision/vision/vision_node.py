"""Run object detection and field line segmentation on camera frames in one ROS node. Select real or
simulation defaults at launch. Override topics, models, thresholds, inference device and per-model rate
limits through ROS parameters.
"""

from __future__ import annotations

import os

# Keep native math libraries from creating one worker per host CPU in every
# robot process. The launch files set the same values before Python starts;
# these defaults also cover direct `ros2 run` invocations.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import rclpy
import rclpy.parameter
from rclpy.node import Node
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
import threading
from sensor_msgs.msg import Image, CompressedImage, CameraInfo
from geometry_msgs.msg import Pose, PoseStamped
from vision_msgs.msg import (
    Detection2DArray,
    Detection2D,
    ObjectHypothesisWithPose,
)
from geometry_msgs.msg import PoseArray, Pose as PoseMsg
from cv_bridge import CvBridge  # Bridge ROS images and OpenCV arrays.

from vision.projection import CameraProjector, DEFAULT_CALIBRATION_PATH
from vision.scheduling import LatestFrameScheduler

import numpy as np
import cv2

from dataclasses import dataclass
from pathlib import Path
from vision.inference import YOLORunner
from ament_index_python.packages import get_package_share_directory


# Geometry and image helpers


def _fit_line_endpoints(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit segment endpoints by PCA to an (M, 2) mask contour. Return floating-point endpoints."""
    if len(pts) < 2:
        return None
    center = pts.mean(axis=0)
    centered = pts - center
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    projections = centered @ direction
    p1 = center + projections.min() * direction
    p2 = center + projections.max() * direction
    return p1, p2


def _line_inside_ratio(
    p1: np.ndarray,
    p2: np.ndarray,
    mask_pts: np.ndarray,
    n_samples: int = 20,
) -> float:
    """Return the fraction of n_samples evenly spaced along the fit that lie inside the mask polygon."""
    ts = np.linspace(0, 1, n_samples)
    samples = p1 + ts[:, np.newaxis] * (p2 - p1)
    contour = mask_pts.reshape(-1, 1, 2).astype(np.float32)
    inside = sum(
        cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0
        for pt in samples
    )
    return inside / n_samples


def _nv12_to_bgr(
    data: bytes | bytearray | memoryview | np.ndarray,
    width: int,
    height: int,
    step: int = 0,
) -> np.ndarray:
    """Decode NV12 into a BGR image of shape (H, W, 3). The first H rows contain luma and the remaining H/2
    rows contain interleaved UV.
    """
    raw = (
        np.frombuffer(data, dtype=np.uint8)
        if not isinstance(data, np.ndarray)
        else data
    )
    stride = step if step >= width else width
    expected_stride_size = int(height * 1.5 * stride)
    expected_min_size = int(height * 1.5 * width)

    if len(raw) >= expected_stride_size:
        nv12 = raw[:expected_stride_size].reshape((int(height * 1.5), stride))
        bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
        if stride > width:
            bgr = bgr[:, :width]
        return bgr
    elif len(raw) >= expected_min_size:
        nv12 = raw[:expected_min_size].reshape((int(height * 1.5), width))
        return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
    else:
        raise ValueError(
            f"Buffer length ({len(raw)} bytes) is smaller than expected NV12 size "
            f"({expected_min_size} bytes for {width}x{height})"
        )


# Defaults
# Resolve share/vision/models from the installed package
# through ament_index so the workspace can move.

_MODELS_DIR = str(Path(get_package_share_directory("vision")) / "models")
BALL_RADIUS = 0.1  # Ball radius in meters for range correction
FIELDLINE_MIN_CONF = 0.5  # Line detection confidence threshold
FIELDLINE_MIN_LENGTH = 1.0  # Minimum field line length in meters to reject fragments
FIELDLINE_INSIDE_SAMPLES = 20  # Samples per fitted line
FIELDLINE_INSIDE_RATIO = 0.8  # Minimum fraction of samples inside the source mask
FIELDLINE_OVERLAP_RATIO = 0.8  # Reject lines with this much overlap in a different mask


@dataclass
class VisionConfig:
    """Resolved settings passed to the vision pipeline."""

    image_topic: str
    image_is_compressed: bool
    object_model_path: str
    fieldline_model_path: str
    camera_info_topic: str = "/camera/camera_info"
    head_pose_topic: str = "/head_pose"
    confidence_threshold: float = 0.5
    device: str = "cpu"
    object_detection_fps: int = 0
    fieldline_detection_fps: int = 0
    head_pose_stamped_topic: str = ""
    max_pose_time_diff: float = 0.05


# Hardware defaults normally use GPU acceleration.
REAL_DEFAULTS = VisionConfig(
    image_topic="/boostercamera/head/rgb",
    object_model_path=f"{_MODELS_DIR}/obj_det.engine",
    fieldline_model_path=f"{_MODELS_DIR}/field_line.engine",
    camera_info_topic="/boostercamera/head/rgb/camera_info",
    head_pose_topic="/head_pose",
    head_pose_stamped_topic="/head_pose_stamped",
    device="cuda",
    image_is_compressed=False,
)

# Simulation prefers GPU with a CPU provider fallback.
SIM_DEFAULTS = VisionConfig(
    image_topic="rgbd_camera/rgb/image_compressed",
    object_model_path=f"{_MODELS_DIR}/obj_det_sim.onnx",
    fieldline_model_path=f"{_MODELS_DIR}/field_line_sim.onnx",
    camera_info_topic="rgbd_camera/rgb/camera_info",
    head_pose_topic="head_pose",
    device="auto",
    image_is_compressed=True,
)

class ImageFrame:
    """Original timestamp and a lazily decoded image shared by both workers."""

    def __init__(self, message, decode, epoch: int = 0) -> None:
        self.header = message.header
        self.epoch = epoch
        self._message = message
        self._decode = decode
        self._lock = threading.Lock()
        self._decoded = False
        self._image = None

    def image(self) -> np.ndarray | None:
        with self._lock:
            if not self._decoded:
                self._decoded = True
                self._image = self._decode(self._message)
                self._message = None
            return self._image


# ROS 2 node


class VisionNode(Node):
    def __init__(self) -> None:
        super().__init__("vision")

        # Declare ROS parameters with defaults.
        self._declare_parameters()

        # Apply user overrides to the selected mode.
        cfg = self._build_config()

        # Validate calibration before loading models. Simulation uses a fixed optical-to-head transform.
        mode = self.get_parameter("mode").value
        calibration_path = self.get_parameter("camera_calibration_path").value
        self._projector = CameraProjector(
            mode=mode, calibration_path=calibration_path,
            max_pose_time_diff=cfg.max_pose_time_diff,
        )
        self._epoch = 0
        self._epoch_lock = threading.Lock()
        self.get_logger().info(
            f"Camera extrinsics: {calibration_path if mode == 'real' else 'simulation defaults'}"
        )

        # Use the simulation clock automatically.
        self._simulation = mode == "sim"
        if self._simulation:
            self.set_parameters(
                [
                    rclpy.parameter.Parameter(
                        "use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True
                    )
                ]
            )
            self._clock_jump_handle = self.get_clock().create_jump_callback(
                JumpThreshold(
                    min_forward=None, min_backward=Duration(nanoseconds=-1),
                    on_clock_change=True,
                ),
                pre_callback=self._reset_time_epoch,
            )
        self._conf_threshold = cfg.confidence_threshold
        self._device = cfg.device
        self._bridge = CvBridge()

        try:
            opencv_threads = max(1, int(os.environ.get("VISION_OPENCV_THREADS", "1")))
        except ValueError:
            opencv_threads = 1
        cv2.setNumThreads(opencv_threads)
        if hasattr(cv2, "ocl"):
            cv2.ocl.setUseOpenCL(False)

        # Load both models directly through ONNX Runtime or TensorRT.
        self._object_model = YOLORunner(
            cfg.object_model_path,
            task="detect",
            device=cfg.device,
        )
        self._fieldline_model = YOLORunner(
            cfg.fieldline_model_path,
            task="segment",
            device=cfg.device,
        )

        # Connect subscriptions and publishers.
        # Update intrinsics from camera_info and extrinsics from head_pose.
        self._camera_info_sub = self.create_subscription(
            CameraInfo, cfg.camera_info_topic, self._camera_info_callback, 10
        )
        if cfg.head_pose_stamped_topic:
            self._head_pose_sub = self.create_subscription(
                PoseStamped, cfg.head_pose_stamped_topic,
                self._head_pose_stamped_callback, 10,
            )
        else:
            self._head_pose_sub = self.create_subscription(
                Pose, cfg.head_pose_topic, self._head_pose_callback, 10,
            )
            self.get_logger().warning(
                "head_pose has no capture timestamp; using receipt time. "
                "Configure head_pose_stamped_topic for source-time matching."
            )
        # Choose Image or CompressedImage according to image_is_compressed.
        if cfg.image_is_compressed:
            self._image_sub = self.create_subscription(
                CompressedImage, cfg.image_topic, self._compressed_image_callback, 1
            )
        else:
            self._image_sub = self.create_subscription(
                Image, cfg.image_topic, self._image_callback, 1
            )
        # Publish standard vision_msgs object detections.
        self._detection_pub = self.create_publisher(
            Detection2DArray, "soccer/vision/detections", 10
        )
        # In the line PoseArray each consecutive pair describes one segment.
        # position: (ground_x, ground_y, 0)  orientation: (x=u, y=v, z=0, w=0)
        # For wire compatibility, the first two orientation fields carry image coordinates (u, v).
        self._fieldline_pub = self.create_publisher(
            PoseArray, "soccer/vision/field_lines", 10
        )

        # Start workers only after publishers/subscriptions are initialized.
        self._scheduler = LatestFrameScheduler(
            {
                "detection": (cfg.object_detection_fps, self._detect_frame),
                "fieldline": (cfg.fieldline_detection_fps, self._segment_frame),
            },
            on_error=lambda name, exc: self.get_logger().error(
                f"{name} worker failed: {exc!r}"
            ),
        )

        self.get_logger().info(
            f"VisionNode started | mode={self.get_parameter('mode').value}"
            f" | device={cfg.device}"
            f" | object_max_fps={cfg.object_detection_fps}"
            f" | fieldline_max_fps={cfg.fieldline_detection_fps}"
            f" | opencv_threads={opencv_threads}"
        )

    # Parameter handling

    def _declare_parameters(self) -> None:
        """Declare parameters. Empty strings and confidence_threshold=-1 select mode defaults. The two rate
        limits are nonnegative integer frequencies in Hz; zero means unlimited.
        """
        self.declare_parameter("mode", "real")
        self.declare_parameter("image_topic", "")
        self.declare_parameter("object_model_path", "")
        self.declare_parameter("fieldline_model_path", "")
        self.declare_parameter("device", "")
        self.declare_parameter("camera_info_topic", "")
        self.declare_parameter("head_pose_topic", "")
        self.declare_parameter("camera_calibration_path", DEFAULT_CALIBRATION_PATH)
        self.declare_parameter("confidence_threshold", -1.0)
        self.declare_parameter(
            "image_is_compressed", ""
        )  # String boolean; empty inherits the mode default
        self.declare_parameter("object_detection_fps", 0)
        self.declare_parameter("fieldline_detection_fps", 0)
        self.declare_parameter("head_pose_stamped_topic", "")
        self.declare_parameter("max_pose_time_diff", 0.05)

    def _build_config(self) -> VisionConfig:
        """Start with REAL_DEFAULTS or SIM_DEFAULTS and apply individual overrides."""
        mode = self.get_parameter("mode").value
        defaults = REAL_DEFAULTS if mode == "real" else SIM_DEFAULTS

        def str_param(name: str, default: str) -> str:
            """Only nonempty strings override defaults."""
            val = self.get_parameter(name).value
            return val if val else default

        def float_param(name: str, default: float) -> float:
            """Nonnegative numbers override defaults. A value of -1 is unset."""
            val = self.get_parameter(name).value
            return val if val >= 0 else default

        def fps_param(name: str) -> int:
            value = self.get_parameter(name).value
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be an integer >= 0 (0 is unlimited)")
            return value

        def bool_param(name: str, default: bool) -> bool:
            """An empty string inherits the default boolean."""
            val = self.get_parameter(name).value
            if not val:
                return default
            return val.lower() == "true"

        return VisionConfig(
            image_topic=str_param("image_topic", defaults.image_topic),
            object_model_path=str_param(
                "object_model_path", defaults.object_model_path
            ),
            fieldline_model_path=str_param(
                "fieldline_model_path", defaults.fieldline_model_path
            ),
            camera_info_topic=str_param(
                "camera_info_topic", defaults.camera_info_topic
            ),
            head_pose_topic=str_param("head_pose_topic", defaults.head_pose_topic),
            device=str_param("device", defaults.device),
            confidence_threshold=float_param(
                "confidence_threshold", defaults.confidence_threshold
            ),
            image_is_compressed=bool_param(
                "image_is_compressed", defaults.image_is_compressed
            ),
            object_detection_fps=fps_param("object_detection_fps"),
            fieldline_detection_fps=fps_param("fieldline_detection_fps"),
            head_pose_stamped_topic=str_param(
                "head_pose_stamped_topic", defaults.head_pose_stamped_topic,
            ),
            max_pose_time_diff=float(self.get_parameter("max_pose_time_diff").value),
        )

    def destroy_node(self):
        # No worker may publish or access the node after its ROS entities die.
        if hasattr(self, "_clock_jump_handle"):
            self._clock_jump_handle.unregister()
        if hasattr(self, "_scheduler"):
            self._scheduler.close()
        return super().destroy_node()

    def _reset_time_epoch(self) -> None:
        # A clock-jump callback must not query the clock or wait for inference.
        with self._epoch_lock:
            self._epoch += 1
            self._projector.clear_pose_history()
            if hasattr(self, "_scheduler"):
                self._scheduler.discard_pending()

    def _publish_in_epoch(self, publisher, message, epoch: int) -> None:
        with self._epoch_lock:
            if epoch == self._epoch:
                publisher.publish(message)

    # Camera callbacks

    def _camera_info_callback(self, msg: CameraInfo) -> None:
        """Refresh the projection intrinsics from CameraInfo."""
        self._projector.update_intrinsics(msg)

    def _head_pose_callback(self, msg: Pose) -> None:
        """Use the node clock for headerless head poses, including in simulation."""
        stamp = self.get_clock().now().nanoseconds * 1e-9
        with self._epoch_lock:
            self._projector.update_head_pose(msg, stamp)

    def _head_pose_stamped_callback(self, msg: PoseStamped) -> None:
        """Use the publisher's sampling time, never substitute receipt time."""
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp <= 0.0:
            self.get_logger().warning("Ignoring head pose with missing sampling timestamp")
            return
        with self._epoch_lock:
            self._projector.update_head_pose(msg.pose, stamp)

    # Image callbacks and inference

    def _convert_image_msg(self, msg: Image) -> np.ndarray | None:
        """Convert NV12 and common ROS Image encodings to BGR arrays."""
        encoding = msg.encoding.strip().lower() if msg.encoding else ""
        try:
            if encoding in ("nv12", "yuv420sp"):
                return _nv12_to_bgr(msg.data, msg.width, msg.height, msg.step)
            return self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().error(
                f"Failed to convert Image (encoding='{msg.encoding}', {msg.width}x{msg.height}): {exc}"
            )
            return None

    def _submit_image(self, msg, decode) -> None:
        with self._epoch_lock:
            frame = ImageFrame(msg, decode, self._epoch)
            if self._simulation:
                stamp = msg.header.stamp
                self._scheduler.submit(frame, sim_time_ns=stamp.sec * 1_000_000_000 + stamp.nanosec)
            else:
                self._scheduler.submit(frame)

    def _image_callback(self, msg: Image) -> None:
        self._submit_image(msg, self._convert_image_msg)

    def _compressed_image_callback(self, msg: CompressedImage) -> None:
        self._submit_image(msg, self._decode_compressed_image)

    def _decode_compressed_image(self, msg: CompressedImage) -> np.ndarray | None:
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self.get_logger().warning("Failed to decode compressed camera image")
        return image

    def _detect_frame(self, frame: ImageFrame) -> None:
        image = frame.image()
        if image is not None:
            self._run_object_detection(frame.header, image, frame.epoch)

    def _segment_frame(self, frame: ImageFrame) -> None:
        image = frame.image()
        if image is not None:
            self._run_field_line_detection(frame.header, image, frame.epoch)

    def _run_object_detection(self, header, image, epoch: int) -> None:
        """Publish YOLO object detections as Detection2DArray."""
        img_stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
        with self._epoch_lock:
            if epoch != self._epoch:
                return
            projection = self._projector.snapshot(img_stamp)
        results = self._object_model.predict(
            image,
            conf=self._conf_threshold,
            device=self._device,
            verbose=False,
        )
        array = Detection2DArray()
        array.header = header

        # All boxes for this frame
        for box in results[0].boxes:
            # xywh stores center (cx, cy) followed by width and height.
            cx, cy, w, h = box.xywh[0].tolist()

            d = Detection2D()
            d.header = header

            # Class ID and confidence per detection
            hyp = ObjectHypothesisWithPose()
            class_name = results[0].names[int(box.cls[0])]
            hyp.hypothesis.class_id = class_name
            hyp.hypothesis.score = float(box.conf[0])

            # Store the projected ground position in pose.
            pix = (cx, cy)
            z = 0
            if (
                class_name == "Goalpost"
                or class_name == "Opponent"
                or class_name == "Person"
            ):
                pix = (
                    cx,
                    cy + h / 2,
                )  # For upright objects project the center of the lower edge, not the box center.
            if class_name == "Ball":
                z = BALL_RADIUS

            ground = projection.pixel_to_ground(pix[0], pix[1], z) if projection else None
            if ground is None:
                continue  # Reject detections above the horizon.

            hyp.pose.pose.position.x = ground[0]
            hyp.pose.pose.position.y = ground[1]
            hyp.pose.pose.position.z = 0.0

            d.results.append(hyp)

            # Store the box in center format.
            d.bbox.center.position.x = cx
            d.bbox.center.position.y = cy
            d.bbox.size_x = w
            d.bbox.size_y = h

            array.detections.append(d)

        self._publish_in_epoch(self._detection_pub, array, epoch)

        if not array.detections:
            self.get_logger().debug("No detections.")

    def _run_field_line_detection(self, header, image, epoch: int) -> None:
        """Run YOLO field line segmentation and publish endpoint pairs."""
        img_stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
        with self._epoch_lock:
            if epoch != self._epoch:
                return
            projection = self._projector.snapshot(img_stamp)
        results = self._fieldline_model.predict(
            image,
            conf=self._conf_threshold,
            device=self._device,
            verbose=False,
        )
        result = results[0]

        msg = PoseArray()
        msg.header = header

        if result.masks is not None and projection is not None:
            # First pass: collect candidates that pass the basic filters.
            candidates = []  # list of (p1_uv, p2_uv, pts, g1, g2, conf)
            for mask_xy, conf in zip(result.masks.xy, result.boxes.conf):
                if float(conf) < FIELDLINE_MIN_CONF:
                    continue

                pts = np.array(mask_xy, dtype=np.float32)
                endpoints = _fit_line_endpoints(pts)
                if endpoints is None:
                    continue
                p1_uv, p2_uv = endpoints

                if _line_inside_ratio(p1_uv, p2_uv, pts) < FIELDLINE_INSIDE_RATIO:
                    continue

                g1 = projection.pixel_to_ground(
                    float(p1_uv[0]), float(p1_uv[1])
                )
                g2 = projection.pixel_to_ground(
                    float(p2_uv[0]), float(p2_uv[1])
                )
                if g1 is None or g2 is None:
                    continue

                length = np.hypot(g2[0] - g1[0], g2[1] - g1[1])
                if length < FIELDLINE_MIN_LENGTH:
                    continue

                candidates.append((p1_uv, p2_uv, pts, g1, g2, float(conf)))

            # Second pass: retain the larger mask in each strongly overlapping pair.
            n = len(candidates)
            rejected = [False] * n
            areas = [cv2.contourArea(c[2].reshape(-1, 1, 2)) for c in candidates]
            for i in range(n):
                if rejected[i]:
                    continue
                for j in range(i + 1, n):
                    if rejected[j]:
                        continue
                    p1_i, p2_i, pts_j = (
                        candidates[i][0],
                        candidates[i][1],
                        candidates[j][2],
                    )
                    p1_j, p2_j, pts_i = (
                        candidates[j][0],
                        candidates[j][1],
                        candidates[i][2],
                    )
                    i_in_j = _line_inside_ratio(
                        p1_i, p2_i, pts_j, FIELDLINE_INSIDE_SAMPLES
                    )
                    j_in_i = _line_inside_ratio(
                        p1_j, p2_j, pts_i, FIELDLINE_INSIDE_SAMPLES
                    )
                    if (
                        i_in_j >= FIELDLINE_OVERLAP_RATIO
                        or j_in_i >= FIELDLINE_OVERLAP_RATIO
                    ):
                        # Drop the smaller region.
                        if areas[i] <= areas[j]:
                            rejected[i] = True
                            break
                        else:
                            rejected[j] = True

            for (p1_uv, p2_uv, _, g1, g2, conf), skip in zip(candidates, rejected):
                if skip:
                    continue
                for (gx, gy), uv in ((g1, p1_uv), (g2, p2_uv)):
                    pose = PoseMsg()
                    pose.position.x = gx
                    pose.position.y = gy
                    pose.orientation.x = float(uv[0])  # u
                    pose.orientation.y = float(uv[1])  # v
                    pose.orientation.w = conf  # Detection confidence
                    msg.poses.append(pose)

        self._publish_in_epoch(self._fieldline_pub, msg, epoch)
        n = len(msg.poses) // 2
        self.get_logger().debug(f"Field lines: {n} detected.")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)  # Process callbacks until shutdown.
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
