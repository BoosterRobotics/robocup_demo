"""
Depth-based local obstacle grid publisher.

The node converts depth image samples into base-frame points, filters obvious
non-obstacles, and publishes a local nav_msgs/OccupancyGrid. It intentionally
does not depend on object detection classes, because robot/person detections are
not reliable inputs for obstacle avoidance.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

# Avoid multiplying BLAS/OpenMP worker pools across six robot processes.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import rclpy
import rclpy.parameter
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from vision.projection import CameraProjector, DEFAULT_CALIBRATION_PATH


@dataclass
class ObstacleGridConfig:
    """Dimensions and depths are in meters. Resolution is meters per cell.

    The grid spans [0, max_x) forward and [-max_y, max_y) laterally. Exclude
    the robot's legs. A cell needs occupancy_threshold valid depth hits in
    the height band to count as occupied.
    """

    depth_topic: str
    camera_info_topic: str
    head_pose_topic: str
    output_topic: str
    frame_id: str
    sample_step: int
    resolution: float
    max_x: float
    max_y: float
    obstacle_min_height: float
    obstacle_max_height: float
    min_depth: float
    max_depth: float
    exclusion_x: float
    exclusion_y: float
    occupancy_threshold: int
    publish_unknown: bool
    max_processing_fps: float


REAL_DEFAULTS = ObstacleGridConfig(
    depth_topic="/boostercamera/head/depth",
    camera_info_topic="/boostercamera/head/depth/camera_info",
    head_pose_topic="head_pose",
    output_topic="soccer/vision/obstacle_grid",
    frame_id="odom",
    sample_step=12,
    resolution=0.2,
    max_x=4.0,
    max_y=2.5,
    obstacle_min_height=0.05,
    obstacle_max_height=1.6,
    min_depth=0.15,
    max_depth=5.0,
    exclusion_x=0.4,
    exclusion_y=0.5,
    occupancy_threshold=5,
    publish_unknown=True,
    max_processing_fps=10.0,
)

SIM_DEFAULTS = ObstacleGridConfig(
    depth_topic="rgbd_camera/depth/image_raw",
    camera_info_topic="rgbd_camera/depth/camera_info",
    head_pose_topic="head_pose",
    output_topic="soccer/vision/obstacle_grid",
    frame_id="odom",
    sample_step=12,
    resolution=0.2,
    max_x=4.0,
    max_y=2.5,
    obstacle_min_height=0.05,
    obstacle_max_height=1.6,
    min_depth=0.15,
    max_depth=5.0,
    exclusion_x=0.4,
    exclusion_y=0.5,
    occupancy_threshold=5,
    publish_unknown=True,
    max_processing_fps=5.0,
)


class ObstacleNode(Node):
    def __init__(self) -> None:
        super().__init__("obstacle_node")

        self._declare_parameters()
        cfg = self._build_config()

        self._simulation = self.get_parameter("mode").value == "sim"
        self._last_sim_time = 0.0
        if self._simulation:
            self.set_parameters([rclpy.parameter.Parameter(
                "use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True
            )])

        self._cfg = cfg
        self._bridge = CvBridge()
        mode = self.get_parameter("mode").value
        calibration_path = self.get_parameter("camera_calibration_path").value
        self._projector = CameraProjector(mode=mode, calibration_path=calibration_path)
        self.get_logger().info(
            f"Camera extrinsics: {calibration_path if mode == 'real' else 'simulation defaults'}"
        )
        self._grid_width = max(1, int(np.ceil(cfg.max_x / cfg.resolution)))
        self._grid_height = max(1, int(np.ceil((2.0 * cfg.max_y) / cfg.resolution)))
        self._processing_period = (
            0.0 if cfg.max_processing_fps <= 0.0 else 1.0 / cfg.max_processing_fps
        )
        self._next_process_at = 0.0
        self._sample_grid_cache: dict[
            tuple[int, int, int], tuple[np.ndarray, np.ndarray]
        ] = {}
        self._ray_masks = self._build_ray_masks()

        self._camera_info_sub = self.create_subscription(
            CameraInfo, cfg.camera_info_topic, self._camera_info_callback, 10
        )
        self._head_pose_sub = self.create_subscription(
            Pose, cfg.head_pose_topic, self._head_pose_callback, 10
        )
        self._depth_sub = self.create_subscription(
            Image, cfg.depth_topic, self._depth_callback, 1
        )
        self._grid_pub = self.create_publisher(
            OccupancyGrid, cfg.output_topic, 10
        )

        self.get_logger().info(
            "ObstacleNode started"
            f" | depth={cfg.depth_topic}"
            f" | output={cfg.output_topic}"
            f" | grid={self._grid_width}x{self._grid_height}"
            f" | resolution={cfg.resolution:.2f}"
            f" | sample_step={cfg.sample_step}"
            f" | max_fps={cfg.max_processing_fps:.1f}"
        )

    def _declare_parameters(self) -> None:
        self.declare_parameter("mode", "real")
        self.declare_parameter("depth_topic", "")
        self.declare_parameter("camera_info_topic", "")
        self.declare_parameter("head_pose_topic", "")
        self.declare_parameter("camera_calibration_path", DEFAULT_CALIBRATION_PATH)
        self.declare_parameter("output_topic", "")
        self.declare_parameter("frame_id", "")
        self.declare_parameter("sample_step", -1)
        self.declare_parameter("resolution", -1.0)
        self.declare_parameter("max_x", -1.0)
        self.declare_parameter("max_y", -1.0)
        self.declare_parameter("obstacle_min_height", -1.0)
        self.declare_parameter("obstacle_max_height", -1.0)
        self.declare_parameter("min_depth", -1.0)
        self.declare_parameter("max_depth", -1.0)
        self.declare_parameter("exclusion_x", -1.0)
        self.declare_parameter("exclusion_y", -1.0)
        self.declare_parameter("occupancy_threshold", -1)
        self.declare_parameter("publish_unknown", "")
        self.declare_parameter("max_processing_fps", -1.0)

    def _build_config(self) -> ObstacleGridConfig:
        mode = self.get_parameter("mode").value
        defaults = REAL_DEFAULTS if mode == "real" else SIM_DEFAULTS

        def str_param(name: str, default: str) -> str:
            value = self.get_parameter(name).value
            return value if value else default

        def int_param(name: str, default: int) -> int:
            value = self.get_parameter(name).value
            return int(value) if int(value) >= 0 else default

        def float_param(name: str, default: float) -> float:
            value = self.get_parameter(name).value
            return float(value) if float(value) >= 0.0 else default

        return ObstacleGridConfig(
            depth_topic=str_param("depth_topic", defaults.depth_topic),
            camera_info_topic=str_param(
                "camera_info_topic", defaults.camera_info_topic),
            head_pose_topic=str_param("head_pose_topic", defaults.head_pose_topic),
            output_topic=str_param("output_topic", defaults.output_topic),
            frame_id=str_param("frame_id", defaults.frame_id),
            sample_step=max(1, int_param("sample_step", defaults.sample_step)),
            resolution=max(0.01, float_param("resolution", defaults.resolution)),
            max_x=max(0.1, float_param("max_x", defaults.max_x)),
            max_y=max(0.1, float_param("max_y", defaults.max_y)),
            obstacle_min_height=float_param(
                "obstacle_min_height", defaults.obstacle_min_height),
            obstacle_max_height=float_param(
                "obstacle_max_height", defaults.obstacle_max_height),
            min_depth=float_param("min_depth", defaults.min_depth),
            max_depth=float_param("max_depth", defaults.max_depth),
            exclusion_x=float_param("exclusion_x", defaults.exclusion_x),
            exclusion_y=float_param("exclusion_y", defaults.exclusion_y),
            occupancy_threshold=max(
                1, int_param("occupancy_threshold", defaults.occupancy_threshold)),
            publish_unknown=self._bool_param("publish_unknown", defaults.publish_unknown),
            max_processing_fps=float_param(
                "max_processing_fps", defaults.max_processing_fps),
        )

    def _camera_info_callback(self, msg: CameraInfo) -> None:
        self._projector.update_intrinsics(msg)

    def _head_pose_callback(self, msg: Pose) -> None:
        stamp = self.get_clock().now().nanoseconds * 1e-9
        self._projector.update_head_pose(msg, stamp)

    def _depth_callback(self, msg: Image) -> None:
        if self._simulation:
            now = self.get_clock().now().nanoseconds / 1e9
            if now < self._last_sim_time:
                self._next_process_at = 0.0
            self._last_sim_time = now
            if now <= 0:
                return
        else:
            now = time.monotonic()
        if self._processing_period > 0.0 and now < self._next_process_at:
            return
        self._next_process_at = now + self._processing_period
        depth = self._bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        self._process_depth(msg.header, depth)

    def _process_depth(self, header, depth_image: np.ndarray) -> None:
        if not self._projector.is_ready():
            self.get_logger().debug("Waiting for camera_info/head_pose")
            return

        # Normalize uint16 millimeters or floating-point meters before projection.
        depth_m = self._depth_to_meters(depth_image)
        if depth_m is None:
            return

        cfg = self._cfg
        uu, vv = self._sample_grid(depth_m.shape)
        samples = depth_m[vv, uu]
        valid = np.isfinite(samples)
        valid &= samples >= cfg.min_depth
        valid &= samples <= cfg.max_depth
        valid &= samples > 0.0
        if not np.any(valid):
            empty = np.zeros(
                (self._grid_height, self._grid_width),
                dtype=np.uint8,
            )
            self._publish_grid(empty, empty.astype(bool))
            return

        # The head pose nearest the exposure transforms optical depth into
        # base coordinates: x forward, y left, z up.
        img_stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
        points = self._projector.pixels_to_base_points(
            uu[valid], vv[valid], samples[valid], img_stamp
        )
        if points is None or points.size == 0:
            return

        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]

        in_range = (
            (x >= 0.0) & (x < cfg.max_x)
            & (y >= -cfg.max_y) & (y < cfg.max_y)
        )
        height_ok = (
            (z >= cfg.obstacle_min_height)
            & (z <= cfg.obstacle_max_height)
        )
        self_body = (
            (x >= -cfg.exclusion_x) & (x <= cfg.exclusion_x)
            & (y >= -cfg.exclusion_y) & (y <= cfg.exclusion_y)
        )
        keep = in_range & height_ok & ~self_body

        #   shape=(grid_height, grid_width)
        counts = np.zeros((self._grid_height, self._grid_width), dtype=np.uint16)
        observed = np.zeros((self._grid_height, self._grid_width), dtype=bool)

        # Floor hits reveal free space too. Self-occlusion tells us nothing
        # about cells beyond the body.
        ray_endpoints = in_range & ~self_body
        if np.any(ray_endpoints):
            self._mark_observed_rays(observed, x[ray_endpoints], y[ray_endpoints], cfg)

        if np.any(keep):
            # The grid starts at (0, -max_y). Half-open bounds exclude the
            # far edge; use add.at because many pixels can hit one cell.
            gx = np.floor(x[keep] / cfg.resolution).astype(np.int32)
            gy = np.floor((y[keep] + cfg.max_y) / cfg.resolution).astype(np.int32)
            inside = (
                (gx >= 0) & (gx < self._grid_width)
                & (gy >= 0) & (gy < self._grid_height)
            )
            np.add.at(counts, (gy[inside], gx[inside]), 1)

        occupied = counts >= cfg.occupancy_threshold
        self._publish_grid(occupied.astype(np.uint8), observed)

    def _mark_observed_rays(
        self,
        observed: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
        cfg: ObstacleGridConfig,
    ) -> None:
        """Mark cells traversed by rays from the robot to base-frame depth samples.

        Unobserved cells must stay unknown. When the head turns to the ball,
        a previous obstacle leaving the field of view has not necessarily moved.
        """
        end_gx = np.floor(xs / cfg.resolution).astype(np.int32)
        end_gy = np.floor((ys + cfg.max_y) / cfg.resolution).astype(np.int32)
        inside = (
            (end_gx >= 0) & (end_gx < self._grid_width)
            & (end_gy >= 0) & (end_gy < self._grid_height)
        )

        endpoint_ids = np.unique(
            end_gy[inside] * self._grid_width + end_gx[inside]
        )
        if endpoint_ids.size:
            # All possible robot-to-cell rays are precomputed once. Reducing
            # their boolean masks replaces hundreds of Python Bresenham loops
            # per depth frame with one NumPy operation.
            np.logical_or.reduce(
                self._ray_masks[endpoint_ids], axis=0, out=observed)

    def _sample_grid(
        self, shape: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (int(shape[0]), int(shape[1]), self._cfg.sample_step)
        cached = self._sample_grid_cache.get(key)
        if cached is not None:
            return cached
        rows = np.arange(0, key[0], key[2])
        cols = np.arange(0, key[1], key[2])
        grid = tuple(np.meshgrid(cols, rows))
        self._sample_grid_cache[key] = grid
        return grid

    def _build_ray_masks(self) -> np.ndarray:
        masks = np.zeros(
            (
                self._grid_width * self._grid_height,
                self._grid_height,
                self._grid_width,
            ),
            dtype=bool,
        )
        start_gx = 0
        start_gy = int(np.floor(self._cfg.max_y / self._cfg.resolution))
        start_gy = int(np.clip(start_gy, 0, self._grid_height - 1))
        for gy in range(self._grid_height):
            for gx in range(self._grid_width):
                endpoint_id = gy * self._grid_width + gx
                self._mark_grid_line(
                    masks[endpoint_id], start_gx, start_gy, gx, gy)
        return masks

    @staticmethod
    def _mark_grid_line(
        grid: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
    ) -> None:
        """Mark every cell crossed by a Bresenham line."""
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        x = x0
        y = y0

        while True:
            if 0 <= x < grid.shape[1] and 0 <= y < grid.shape[0]:
                grid[y, x] = True
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x += sx
            if e2 <= dx:
                err += dx
                y += sy

    def _depth_to_meters(self, depth_image: np.ndarray) -> np.ndarray | None:
        if depth_image is None:
            return None
        if depth_image.dtype == np.uint16:
            return depth_image.astype(np.float32) * 0.001
        if depth_image.dtype == np.float32 or depth_image.dtype == np.float64:
            return depth_image.astype(np.float32, copy=False)
        self.get_logger().warning(
            f"Unsupported depth dtype {depth_image.dtype}; expected uint16 or float32"
        )
        return None

    def _publish_grid(
        self,
        occupied: np.ndarray,
        observed: np.ndarray,
    ) -> None:
        cfg = self._cfg
        # RViz needs a current map-to-odom transform for this local grid.
        now = self.get_clock().now().to_msg()
        msg = OccupancyGrid()
        msg.header.stamp = now
        msg.header.frame_id = cfg.frame_id
        msg.info.map_load_time = now
        msg.info.resolution = float(cfg.resolution)
        msg.info.width = int(self._grid_width)
        msg.info.height = int(self._grid_height)
        msg.info.origin.position.x = 0.0
        msg.info.origin.position.y = -float(cfg.max_y)
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0

        fill_value = -1 if cfg.publish_unknown else 0
        data = np.full(
            (self._grid_height, self._grid_width),
            fill_value,
            dtype=np.int8,
        )
        if cfg.publish_unknown:
            # Only observed cells may erase remembered obstacles.
            data[observed.astype(bool)] = 0
        data[occupied.astype(bool)] = 100
        msg.data = data.reshape(-1).astype(np.int8).tolist()
        self._grid_pub.publish(msg)

    def _bool_param(self, name: str, default: bool) -> bool:
        value = self.get_parameter(name).value
        if value == "":
            return default
        if isinstance(value, bool):
            return value
        return str(value).lower() == "true"


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ObstacleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
