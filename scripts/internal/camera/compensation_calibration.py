"""Fit absolute K1 neck offsets against the same pitch preset used by EnterField."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation

from src.framework.perception.localization.localization.field_dimensions import (
    FD_M_FIELD, calc_field_markers,
)

# (name, pitch, yaw) in degrees; commands and feedback use radians.
# Approach the 10° row from 30° and hold pitch across all three views.
# Approaching 10° from opposite directions can give different optical tilt
# relative to the measured neck angle. Change only one axis between views.
HEAD_PRESETS = tuple(
    (name, math.radians(pitch), math.radians(yaw))
    for name, pitch, yaw in (
        ("center_high", 30, 0),
        ("right_high", 30, -25),
        ("right_low", 10, -25),
        ("center_low", 10, 0),
        ("left_low", 10, 25),
        ("left_high", 30, 25),
    )
)
LIMIT_DEG = 20.


@dataclass(frozen=True)
class Detection:
    kind: str
    u: float
    v: float
    confidence: float


@dataclass(frozen=True)
class CameraSample:
    stamp_ns: int
    preset: str
    head_translation: tuple[float, float, float]
    head_quaternion: tuple[float, float, float, float]
    detections: tuple[Detection, ...]  # undistorted pixel coordinates


@dataclass(frozen=True)
class CalibrationResult:
    pitch_deg: float
    yaw_deg: float
    residual_px: float
    residual_m: float
    inliers: int
    observations: int
    viewpoints: int


def robot_pose(side: str, field=FD_M_FIELD) -> tuple[float, float, float]:
    if side not in ("left", "right"):
        raise ValueError("Select --left or --right")
    sign = 1 if side == "left" else -1
    return -field.length / 2 + field.penalty_dist, sign * field.width / 2, -sign * math.pi / 2


def _rotation(angles):
    # VisionNode: head_to_ground * [Rz(yaw) Ry(pitch), (0,0,z)] * extrin.
    return Rotation.from_euler("yz", angles, degrees=True).as_matrix()


def _project(head_xyz, rotation, extrin, k):
    # Row vectors: inverse rotation = right-multiply by the forward rotation.
    eye = (head_xyz @ rotation - extrin[:3, 3]) @ extrin[:3, :3]
    depth = eye[..., 2:]
    uv = eye[..., :2] * k[:2] / np.maximum(depth, .05) + k[2:]
    return np.where(depth > .05, uv, 1e5)


def _initial_angles(views, extrin, k):
    """Coarse search independent of any previous robot's YAML angles."""
    grid = np.arange(-LIMIT_DEG, LIMIT_DEG + 1, 2.)
    candidates = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    rotations = _rotation(candidates)
    costs = np.zeros(len(candidates))
    # One representative frame per view is enough to initialize associations.
    for name, _, _ in HEAD_PRESETS:
        group = [v for v in views if v[0] == name]
        if not group:
            raise ValueError(f"{name}: no usable markers")
        _, xyz, uv, compatible, _ = max(group, key=lambda v: len(v[2]))
        projected = _project(xyz, rotations, extrin, k)
        delta = projected[:, None, :, :] - uv[None, :, None, :]
        squared = np.sum(delta**2, axis=-1)
        best = np.where(compatible, squared, np.inf).min(axis=2)
        costs += np.minimum(best, 16.**2).mean(axis=1)
    return candidates[np.argmin(costs)]


def _associate(views, angles, extrin, k, gate):
    rotation = _rotation(angles)
    matches = []
    for name, xyz, uv, compatible, normal in views:
        predicted = _project(xyz, rotation, extrin, k)
        distance = np.linalg.norm(uv[:, None] - predicted, axis=-1)
        # Each detection can opt out. A false positive must not steal a valid
        # correspondence by forcing an assignment to a distant map point.
        cost = np.where(compatible, distance, np.inf)
        padded = np.column_stack((cost, np.full((len(uv), len(uv)), gate)))
        rows, cols = linear_sum_assignment(padded)
        for row, col in zip(rows, cols):
            if col < len(xyz):
                matches.append((name, col, xyz[col], uv[row], normal))
    return matches


def solve_compensation(samples: list[CameraSample], side: str, extrin: np.ndarray,
                       intrinsics, z_m: float = 0., *, field=FD_M_FIELD) -> CalibrationResult:
    """Keep the robot pose, optical extrinsic and height correction fixed."""
    k = np.asarray(intrinsics, dtype=float)  # fx, fy, cx, cy
    if k.shape != (4,) or not np.isfinite(k).all() or min(k[:2]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    markers = calc_field_markers(field)
    map_xyz = np.array([(m.x, m.y, 0.) for m in markers])
    map_kind = np.array([m.type for m in markers])
    x, y, theta = robot_pose(side, field)
    robot_xyz = (map_xyz - [x, y, 0.]) @ Rotation.from_euler("z", theta).as_matrix()
    views = []
    for sample in samples:
        if not sample.detections:
            continue
        rotation = Rotation.from_quat(sample.head_quaternion).as_matrix()
        xyz = (robot_xyz - sample.head_translation) @ rotation - [0., 0., z_m]
        uv = np.array([(d.u, d.v) for d in sample.detections])
        compatible = np.array([d.kind for d in sample.detections])[:, None] == map_kind
        views.append((sample.preset, xyz, uv, compatible, rotation[2]))

    angles = _initial_angles(views, extrin, k)
    observations = sum(len(v[2]) for v in views)
    for gate in (18., 10., 7.):
        matches = _associate(views, angles, extrin, k, gate)
        if len(matches) < max(12, observations * .5):
            raise ValueError(f"Only {len(matches)}/{observations} matches; check side, placement and visibility")
        names, ids, xyz, pixels, normals = zip(*matches)
        xyz, pixels = np.array(xyz), np.array(pixels)

        def residual(value):
            return (_project(xyz, _rotation(value), extrin, k) - pixels).ravel()

        fit = least_squares(residual, angles, bounds=(-LIMIT_DEG, LIMIT_DEG),
                            loss="soft_l1", f_scale=2.)
        if not fit.success or np.any(fit.active_mask):
            raise ValueError("No reliable solution within the angle search range")
        angles = fit.x

    for name, _, _ in HEAD_PRESETS:
        unique = {idx for n, idx in zip(names, ids) if n == name}
        if len(unique) < 2:
            raise ValueError(f"{name}: need at least two distinct inlier markers")
    if len(set(ids)) < 4 or len(set(map_kind[list(ids)])) < 2:
        raise ValueError("Not enough distinct landmark positions or types")
    pixel_errors = fit.fun.reshape(-1, 2)
    rms = np.sqrt(np.mean(np.sum(pixel_errors**2, axis=1)))

    def view_errors():
        # A consistent vertical shift within a view can indicate a pitch
        # mismatch even when the joint feedback was steady throughout.
        labels = np.asarray(names)
        return "Median vertical error (projected - detected): " + ", ".join(
            f"{name}={np.median(pixel_errors[labels == name, 1]):+.1f}px"
            for name, _, _ in HEAD_PRESETS)

    if rms > 4.:
        raise ValueError(f"Reprojection RMS {rms:.2f} px too large; check robot stance and field dimensions. "
                         f"{view_errors()}")

    # Intersect in the head frame with the known field plane through each
    # matched landmark. Rigid transforms preserve Euclidean distances.
    rotation = _rotation(angles)
    origin = rotation @ extrin[:3, 3]
    rays = np.column_stack(((pixels - k[2:]) / k[:2], np.ones(len(matches))))
    rays = rays @ (rotation @ extrin[:3, :3]).T
    denom = np.sum(rays * normals, axis=1)
    if np.any(denom >= -1e-5):
        raise ValueError("Inlier ray does not intersect the ground")
    scale = np.sum((xyz - origin) * normals, axis=1) / denom
    errors = origin + rays * scale[:, None] - xyz
    ground_rms = np.sqrt(np.mean(np.sum(errors**2, axis=1)))
    if not np.isfinite(ground_rms) or ground_rms > .6:
        raise ValueError(f"Ground RMS {ground_rms:.3f} m too large (limit 0.600 m); "
                         f"check placement and visibility. {view_errors()}")
    return CalibrationResult(*angles, rms, ground_rms, len(matches), observations, len(set(names)))
