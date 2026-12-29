"""Project optical pixels onto planes in base_footprint (ground at z=0). Optical axes point right, down and
forward; head and base follow ROS REP-103. T_B_A maps points from A into B. Compose the exposure-time head
pose with the calibrated camera transform: T_base_optical = T_base_head @ T_head_optical.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from bisect import bisect_left, bisect_right
from threading import Lock
from pathlib import Path
from typing import NamedTuple
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import CameraInfo
from geometry_msgs.msg import Pose
import yaml

_POSE_CACHE_DURATION = 1.0   # Keep one second of head poses.
DEFAULT_CALIBRATION_PATH = "/opt/booster/vision.yaml"
_PERCEPTION_INFO_PATH = Path("/opt/booster/perception_info.yaml")
_AUTO_CALIBRATION_SHARE = Path(
    "/opt/booster/BoosterAutoHandeyeCalib/install/auto_handeye_calib"
    "/share/auto_handeye_calib"
)
# Match the reference C++ auto-calibration. Verify the head_pose origin for other models.
_AUTO_CALIBRATION_URDFS = {"k1": "K1_22dof.urdf", "t1": "T1_23dof.urdf"}
_CAMERA_LINKS = {
    "BoosterMipi": "head_booster_stereo_rgb_link",
    "RealsenseD455": "head_realsense_rgb_link",
    "Zed2i": "head_realsense_rgb_link",
    "OrbbecGemini335L": "head_realsense_rgb_link",
}


# Optical (right, down, forward) to head (forward, left, up)
# head_x = optical_z, head_y = -optical_x, head_z = -optical_y
# Simulation assumes zero translation. Hardware replaces the full transform with calibration.
T_HEAD_OPTICAL = np.array([
    [ 0,  0,  1,  0],
    [-1,  0,  0,  0],
    [ 0, -1,  0,  0],
    [ 0,  0,  0,  1],
], dtype=np.float64)


def _load_T_head_camera_link() -> np.ndarray:
    """Transform the nominal URDF camera link to the headpoint reported by /head_pose."""
    try:
        result = subprocess.run(
            ["booster-cli", "robot_info"],
            capture_output=True, text=True, check=True, timeout=5,
            env={**os.environ, "LD_LIBRARY_PATH": ""},
        )
        robot_info = json.loads(result.stdout)
        model = str(robot_info.get("Model", "")).lower()
        urdf_name = next(
            (name for key, name in _AUTO_CALIBRATION_URDFS.items() if key in model),
            None,
        )
        if urdf_name is None:
            raise ValueError(f"unsupported auto-calibration robot Model: {model!r}")

        with _PERCEPTION_INFO_PATH.open(encoding="utf-8") as stream:
            perception = yaml.safe_load(stream)
        camera_type = perception.get("Camera") if isinstance(perception, dict) else None
        camera_link = _CAMERA_LINKS.get(camera_type)
        if camera_link is None:
            raise ValueError(f"unsupported perception Camera: {camera_type!r}")

        urdf_path = _AUTO_CALIBRATION_SHARE / urdf_name
        root = ET.parse(urdf_path).getroot()
        joints = [
            joint for joint in root.findall("joint")
            if joint.find("child") is not None
            and joint.find("child").get("link") == camera_link
        ]
        if len(joints) != 1:
            raise ValueError(f"expected one joint for {camera_link} in {urdf_path}")
        joint = joints[0]
        parent, origin = joint.find("parent"), joint.find("origin")
        if (
            joint.get("type") != "fixed" or parent is None
            or parent.get("link") != "aahead_pitch_link" or origin is None
        ):
            raise ValueError(f"expected fixed aahead_pitch_link joint for {camera_link}")
        xyz, rpy = (
            np.array([float(v) for v in origin.get(key, "0 0 0").split()])
            for key in ("xyz", "rpy")
        )
        if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite([xyz, rpy]).all():
            raise ValueError(f"invalid joint origin for {camera_link} in {urdf_path}")
        T_pitch_camera_link = np.eye(4)
        T_pitch_camera_link[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        T_pitch_camera_link[:3, 3] = xyz
        # Reference T_pitch_headpoint translation in meters; axes are aligned.
        T_headpoint_pitch = np.eye(4)
        T_headpoint_pitch[:3, 3] = [-0.0613, 0.0, -0.108]
        return T_headpoint_pitch @ T_pitch_camera_link
    except (OSError, subprocess.SubprocessError, ET.ParseError,
            yaml.YAMLError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Failed to resolve auto-calibration camera frame: {exc}") from exc


def _load_T_head_optical(path: str) -> np.ndarray:
    """Read legacy full extrinsics or convert an automatic optical-to-camera-link transform to the head
    frame.
    """
    try:
        with Path(path).open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, dict) or not isinstance(config.get("camera"), dict):
            raise ValueError("expected a camera mapping")
        camera = config["camera"]
        if "extrin" not in camera:
            raise ValueError("missing camera.extrin")
        extrin = np.asarray(camera["extrin"], dtype=np.float64)
        if extrin.shape != (4, 4) or not np.isfinite(extrin).all():
            raise ValueError("camera.extrin must be a finite 4x4 matrix")
        if not np.allclose(extrin[3], [0, 0, 0, 1], rtol=0, atol=1e-6):
            raise ValueError("camera.extrin last row must be [0, 0, 0, 1]")
        rotation = extrin[:3, :3]
        if not (
            np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-3)
            and np.isclose(np.linalg.det(rotation), 1.0, rtol=0, atol=1e-3)
        ):
            raise ValueError("camera.extrin rotation must be orthonormal with determinant +1")

        calibration = config.get("calibration", {})
        if not isinstance(calibration, dict):
            raise ValueError("expected a calibration mapping")
        auto_calibrate = calibration.get("auto_calibrate", False)
        if not isinstance(auto_calibrate, bool):
            raise ValueError("calibration.auto_calibrate must be a boolean")
        if auto_calibrate:
            # Automatic extrinsics target the nominal camera link. Ignore legacy offsets as in C++.
            return _load_T_head_camera_link() @ extrin

        pitch, yaw, z = (
            float(camera.get(name, 0.0))
            for name in ("pitch_compensation", "yaw_compensation", "z_compensation")
        )
        if not np.isfinite([pitch, yaw, z]).all():
            raise ValueError("camera compensation values must be finite")
        # Match Pose(0, 0, z, 0, pitch, yaw): Rz(yaw) @ Ry(pitch).
        # Angles are in degrees. Height and extrinsic translations are in meters.
        compensation = np.eye(4)
        compensation[:3, :3] = Rotation.from_euler(
            "xyz", [0.0, pitch, yaw], degrees=True
        ).as_matrix()
        compensation[2, 3] = z
        return compensation @ extrin
    except (OSError, UnicodeError, yaml.YAMLError, TypeError, ValueError) as exc:
        raise ValueError(f"Failed to load camera calibration from {path}: {exc}") from exc


class _PoseSample(NamedTuple):
    """Owned numeric pose; defer matrix allocation until an image uses it."""

    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]

    @classmethod
    def from_pose(cls, pose: Pose) -> _PoseSample:
        p, q = pose.position, pose.orientation
        quaternion = (q.x, q.y, q.z, q.w)
        # Reject invalid rotations on receipt, rather than poisoning a later
        # worker lookup. Rotation.from_quat normalizes valid inputs on demand.
        norm_squared = sum(value * value for value in quaternion)
        if not math.isfinite(norm_squared) or norm_squared <= 0.0:
            raise ValueError("Head pose quaternion must have a finite, nonzero norm")
        return cls((p.x, p.y, p.z), quaternion)

    def as_transform(self) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(self.quaternion).as_matrix()
        transform[:3, 3] = self.position
        return transform


class PoseTimeline:
    """Bounded, sample-time ordered head poses with translation/SLERP lookup."""

    def __init__(self, duration: float = _POSE_CACHE_DURATION, max_samples: int = 500):
        self._duration = duration
        self._max_samples = max_samples
        self._stamps: list[float] = []
        self._poses: list[_PoseSample] = []
        self._lock = Lock()

    def add(self, stamp: float, pose: Pose) -> None:
        sample = _PoseSample.from_pose(pose)
        if not math.isfinite(stamp) or stamp < 0:
            return
        with self._lock:
            index = bisect_left(self._stamps, stamp)
            if index < len(self._stamps) and self._stamps[index] == stamp:
                self._poses[index] = sample
            else:
                self._stamps.insert(index, stamp)
                self._poses.insert(index, sample)
            oldest = self._stamps[-1] - self._duration
            trim = max(bisect_left(self._stamps, oldest), len(self._stamps) - self._max_samples)
            if trim > 0:
                del self._stamps[:trim]
                del self._poses[:trim]

    def lookup(self, stamp: float | None, tolerance: float | None) -> np.ndarray | None:
        with self._lock:
            if not self._stamps:
                return None
            if stamp is None:
                before = after = self._poses[-1]
                fraction = 0.0
            else:
                if not math.isfinite(stamp) or (tolerance is not None and stamp <= 0):
                    return None
                index = bisect_right(self._stamps, stamp)
                candidates = [i for i in (index - 1, index) if 0 <= i < len(self._stamps)]
                nearest = min(candidates, key=lambda i: abs(self._stamps[i] - stamp))
                if tolerance is not None and abs(self._stamps[nearest] - stamp) > tolerance:
                    return None
                before = after = self._poses[nearest]
                fraction = 0.0
                if 0 < index < len(self._stamps) and self._stamps[nearest] != stamp:
                    t0, t1 = self._stamps[index - 1:index + 1]
                    # Do not interpolate across a missing-data gap.
                    if tolerance is None or max(stamp - t0, t1 - stamp) <= tolerance:
                        before, after = self._poses[index - 1:index + 1]
                        fraction = (stamp - t0) / (t1 - t0)
        # Immutable samples can outlive replacement/pruning. Do all rotation
        # work outside the history lock so pose ingestion stays lightweight.
        if before is after:
            return before.as_transform()
        result = np.eye(4)
        result[:3, 3] = [
            a + fraction * (b - a) for a, b in zip(before.position, after.position)
        ]
        result[:3, :3] = Slerp(
            [0.0, 1.0], Rotation.from_quat([before.quaternion, after.quaternion])
        )([fraction]).as_matrix()[0]
        return result

    def clear(self) -> None:
        with self._lock:
            self._stamps.clear()
            self._poses.clear()


class FrameProjection:
    """Fixed intrinsics and image-time transform used by one inference task."""

    def __init__(self, inverse_intrinsics: np.ndarray, transform: np.ndarray):
        self._K_inv = inverse_intrinsics
        self._T_base_optical = transform

    def pixels_to_base_points(
        self,
        u: np.ndarray,
        v: np.ndarray,
        depth: np.ndarray,
    ) -> np.ndarray | None:
        """Back-project pixel arrays u and v with optical Z depth in meters into an (N, 3) base-frame point
        cloud.
        """
        T_base_optical = self._T_base_optical

        u_arr, v_arr, d_arr = np.broadcast_arrays(
            np.asarray(u, dtype=np.float64),
            np.asarray(v, dtype=np.float64),
            np.asarray(depth, dtype=np.float64),
        )
        u_flat = u_arr.reshape(-1)
        v_flat = v_arr.reshape(-1)
        d_flat = d_arr.reshape(-1)
        if u_flat.size == 0:
            return np.empty((0, 3), dtype=np.float64)

        pixels = np.vstack((u_flat, v_flat, np.ones_like(u_flat)))
        rays_optical = self._K_inv @ pixels
        points_optical = rays_optical * d_flat.reshape(1, -1)
        points_optical_h = np.vstack((
            points_optical,
            np.ones(points_optical.shape[1], dtype=np.float64),
        ))

        points_base_h = T_base_optical @ points_optical_h
        return points_base_h[:3, :].T

    def pixel_to_ground(
        self, u: float, v: float, z: float = 0.0
    ) -> tuple[float, float] | None:
        """Intersect the ray through (u, v) with a horizontal plane at height z in base coordinates. Return
        (x, y) in meters or None for an invalid intersection. Use z=0 for the ground or the object center
        height for a ball.
        """
        T_base_optical = self._T_base_optical

        # Normalize the pixel ray in the optical frame.
        d_optical = self._K_inv @ np.array([u, v, 1.0])

        # Rotate the direction into the base frame without applying translation.
        R_base_optical = T_base_optical[:3, :3]
        d_base = R_base_optical @ d_optical

        # Read the optical center from the translation column.
        cam_pos = T_base_optical[:3, 3]

        # Intersect with the requested plane.
        if d_base[2] >= 0:
            return None  # The ray is parallel to or points away from the plane.

        t = (z - cam_pos[2]) / d_base[2]
        if t <= 0:
            return None  # Intersection behind the camera

        pos_base = cam_pos + t * d_base
        return (float(pos_base[0]), float(pos_base[1]))


class CameraProjector:
    """Project pixels onto the ground in base coordinates. Update intrinsics from CameraInfo, buffer
    timestamped head poses and call pixel_to_ground with the image time.
    """

    def __init__(
        self, *, mode: str = "sim", calibration_path: str = DEFAULT_CALIBRATION_PATH,
        max_pose_time_diff: float | None = None,
    ) -> None:
        if mode not in ("sim", "real"):
            raise ValueError(f"Unsupported camera projection mode: {mode!r}")
        if max_pose_time_diff is not None and (
            not math.isfinite(max_pose_time_diff) or max_pose_time_diff < 0
        ):
            raise ValueError("max_pose_time_diff must be finite and nonnegative")
        self._max_pose_time_diff = max_pose_time_diff
        self._intrinsics_lock = Lock()
        self._K_inv: np.ndarray | None = None
        self._intrinsics_key: tuple[float, ...] | None = None
        self._T_head_optical: np.ndarray = (
            _load_T_head_optical(calibration_path)
            if mode == "real" else T_HEAD_OPTICAL.copy()
        )
        self._timeline = PoseTimeline()

    def update_intrinsics(self, camera_info: CameraInfo) -> None:
        """Cache K and its inverse from the nine row-major entries in CameraInfo.k. K maps normalized optical
        coordinates to pixels.
        """
        # Only K is used by this projector; header changes must not trigger a
        # matrix inverse. Copy the values so a reused message cannot mutate it.
        key = tuple(camera_info.k)
        with self._intrinsics_lock:
            if key == self._intrinsics_key:
                return
            K = np.array(key, dtype=np.float64).reshape(3, 3)
            inverse = np.linalg.inv(K)
            self._K_inv = inverse
            self._intrinsics_key = key

    def update_head_pose(self, head_pose: Pose, stamp: float) -> None:
        """Buffer T_base_head at the pose sample time in seconds on the image clock. For a legacy headerless
        Pose, use arrival time as an approximation.
        """
        # Interpolate the head pose before applying the camera's rigid offset.
        self._timeline.add(stamp, head_pose)

    def _get_transform_at(self, stamp: float | None) -> np.ndarray | None:
        head = self._timeline.lookup(stamp, self._max_pose_time_diff)
        return head @ self._T_head_optical if head is not None else None

    def clear_pose_history(self) -> None:
        """Clear samples when the source clock starts a new epoch."""
        self._timeline.clear()

    def snapshot(self, stamp: float | None) -> FrameProjection | None:
        """Freeze one image-time pose and intrinsics, without retaining history."""
        with self._intrinsics_lock:
            inverse = self._K_inv
        if inverse is None:
            return None
        transform = self._get_transform_at(stamp)
        return FrameProjection(inverse, transform) if transform is not None else None

    def is_ready(self) -> bool:
        return self.snapshot(None) is not None

    def pixels_to_base_points(
        self, u: np.ndarray, v: np.ndarray, depth: np.ndarray,
        stamp: float | None = None,
    ) -> np.ndarray | None:
        projection = self.snapshot(stamp)
        return projection.pixels_to_base_points(u, v, depth) if projection else None

    def pixel_to_ground(
        self, u: float, v: float, z: float = 0.0, stamp: float | None = None,
    ) -> tuple[float, float] | None:
        projection = self.snapshot(stamp)
        return projection.pixel_to_ground(u, v, z) if projection else None
