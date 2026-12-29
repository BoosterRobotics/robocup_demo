from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from localization.field_dimensions import (
    FieldDimensions,
    FieldMarker,
    calc_field_markers,
)


@dataclass
class PoseBox2D:
    """Bounds on the pose search space."""

    xmin: float = 0.0
    xmax: float = 0.0
    ymin: float = 0.0
    ymax: float = 0.0
    thetamin: float = -math.pi
    thetamax: float = math.pi


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0


@dataclass
class LocateResult:
    success: bool = False
    message: str = ""
    pose: Pose2D = field(default_factory=Pose2D)
    residual: float = 1e6
    msecs: float = 0.0


def _normalize_angle(a: float) -> float:
    """Normalize angles to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


class ParticleFilter:
    """Sample poses uniformly within the bounds, score landmark residuals and resample by probability until
    convergence. Each row of the N by 6 hypos matrix stores x, y, theta, residual, probability and
    cumulative probability.
    """

    def __init__(
        self,
        fd: FieldDimensions,
        min_marker_cnt: int = 4,
        residual_tolerance: float = 0.4,
        mu_offset: float = 2.0,
    ) -> None:
        self.field_markers = calc_field_markers(fd)
        self.min_marker_cnt = min_marker_cnt
        self.residual_tolerance = residual_tolerance
        self.mu_offset = mu_offset

        self.converge_tolerance = 0.2
        self.max_iteration = 20
        self.num_shrink_ratio = 0.85
        self.offset_shrink_ratio = 0.8

        # Group map markers by type for vectorized nearest-neighbor distances.
        self._map_markers_by_type: dict[str, np.ndarray] = {}
        for m in self.field_markers:
            self._map_markers_by_type.setdefault(m.type, []).append([m.x, m.y])
        for k in self._map_markers_by_type:
            self._map_markers_by_type[k] = np.array(self._map_markers_by_type[k])

        self.hypos: np.ndarray = np.empty((0, 6))
        self.constraints = PoseBox2D()
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.offset_theta = 0.0
        self.best_pose = Pose2D()
        self.best_residual = 1e6

    # ------------------------------------------------------------------
    # Coordinate transforms
    # ------------------------------------------------------------------

    @staticmethod
    def marker_to_field_frame(marker_r: FieldMarker, pose: Pose2D) -> FieldMarker:
        """Project robot-relative landmarks onto the field."""
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        fx = c * marker_r.x - s * marker_r.y + pose.x
        fy = s * marker_r.x + c * marker_r.y + pose.y
        return FieldMarker(marker_r.type, fx, fy, marker_r.confidence)

    # ------------------------------------------------------------------
    # Residuals
    # ------------------------------------------------------------------

    def min_dist_to_map(self, marker: FieldMarker) -> float:
        """Distance to the nearest field landmark of the same type."""
        pts = self._map_markers_by_type.get(marker.type)
        if pts is None or len(pts) == 0:
            return float("inf")
        diffs = pts - np.array([marker.x, marker.y])
        dists = np.sqrt((diffs ** 2).sum(axis=1))
        return float(dists.min())

    def residual(self, markers_r: list[FieldMarker], pose: Pose2D) -> float:
        """Weighted residual across observed landmarks for one pose hypothesis."""
        res = 0.0
        for m in markers_r:
            dist_to_robot = max(math.hypot(m.x, m.y), 0.1)
            m_f = self.marker_to_field_frame(m, pose)
            res += self.min_dist_to_map(m_f) / dist_to_robot * 3.0
        return res

    # ------------------------------------------------------------------
    # Particle operations
    # ------------------------------------------------------------------

    def _gen_initial_particles(self, num: int) -> None:
        """Sample the initial hypotheses uniformly within the bounds."""
        c = self.constraints
        self.hypos = np.zeros((num, 6))
        self.hypos[:, 0] = np.random.uniform(c.xmin, c.xmax, num)
        self.hypos[:, 1] = np.random.uniform(c.ymin, c.ymax, num)
        self.hypos[:, 2] = np.random.uniform(c.thetamin, c.thetamax, num)

    def _resample_particles(self) -> bool:
        """Resample using cumulative probabilities and decreasing noise. Return False on failure."""
        num = int(len(self.hypos) * self.num_shrink_ratio)
        if num <= 0:
            return False

        rands = np.random.uniform(0, 1, num)
        indices = np.searchsorted(self.hypos[:, 5], rands)
        indices = np.clip(indices, 0, len(self.hypos) - 1)

        new_hypos = np.zeros((num, 6))
        new_hypos[:, :3] = self.hypos[indices, :3]

        self.offset_x *= self.offset_shrink_ratio
        self.offset_y *= self.offset_shrink_ratio
        self.offset_theta *= self.offset_shrink_ratio

        new_hypos[:, 0] += np.random.uniform(-self.offset_x, self.offset_x, num)
        new_hypos[:, 1] += np.random.uniform(-self.offset_y, self.offset_y, num)
        new_hypos[:, 2] += np.random.uniform(-self.offset_theta, self.offset_theta, num)

        c = self.constraints
        new_hypos[:, 0] = np.clip(new_hypos[:, 0], c.xmin, c.xmax)
        new_hypos[:, 1] = np.clip(new_hypos[:, 1], c.ymin, c.ymax)
        new_hypos[:, 2] = np.clip(new_hypos[:, 2], c.thetamin, c.thetamax)

        self.hypos = new_hypos
        return True

    def _calc_probs(self, markers_r: list[FieldMarker]) -> bool:
        """Update residuals, probabilities and cumulative probabilities. Return False on failure."""
        n = len(self.hypos)
        if n <= 1:
            return False

        for i in range(n):
            pose = Pose2D(self.hypos[i, 0], self.hypos[i, 1], self.hypos[i, 2])
            r = self.residual(markers_r, pose)
            self.hypos[i, 3] = r
            if r < self.best_residual:
                self.best_residual = r
                self.best_pose = pose

        residuals = self.hypos[:, 3]
        sigma = float(np.std(residuals, ddof=1))
        mu = float(residuals.min()) - self.mu_offset * sigma

        if sigma < 1e-8:
            return False

        probs = np.exp(-0.5 * ((residuals - mu) / sigma) ** 2)
        prob_sum = probs.sum()
        if prob_sum < 1e-5:
            return False

        self.hypos[:, 4] = probs / prob_sum
        self.hypos[:, 5] = np.cumsum(self.hypos[:, 4])
        return True

    def _is_converged(self) -> bool:
        """Check whether the particle cloud has converged."""
        tol = self.converge_tolerance
        return bool(
            np.ptp(self.hypos[:, 0]) < tol
            and np.ptp(self.hypos[:, 1]) < tol
            and np.ptp(self.hypos[:, 2]) < tol
        )

    # ------------------------------------------------------------------
    # Localization entry point
    # ------------------------------------------------------------------

    def locate(
        self,
        markers_r: list[FieldMarker],
        constraints: PoseBox2D,
        num_particles: int = 200,
        offset_x: float = 2.0,
        offset_y: float = 2.0,
        offset_theta: float = math.pi / 4,
        record_history: bool = False,
    ) -> LocateResult:
        """Estimate pose from robot-relative markers_r inside constraints. num_particles sets the initial
        population and offset_x, offset_y and offset_theta set initial perturbations. Enable
        record_history to save a snapshot at each iteration.
        """
        t0 = time.perf_counter()
        self.best_residual = 1e6
        self.best_pose = Pose2D()
        self.constraints = constraints
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.offset_theta = offset_theta
        self.history: list[np.ndarray] = []


        def elapsed():
            return (time.perf_counter() - t0) * 1000


        def _snapshot() -> None:
            if record_history:
                self.history.append(self.hypos[:, :3].copy())

        if len(markers_r) < self.min_marker_cnt:
            return LocateResult(
                success=False, msecs=elapsed(),
                message=f"markers too few: {len(markers_r)} < {self.min_marker_cnt}",
            )

        self._gen_initial_particles(num_particles)
        if not self._calc_probs(markers_r):
            return LocateResult(
                success=False, msecs=elapsed(),
                message="calc_probs failed on initial particles (degenerate distribution)",
            )
        _snapshot()

        for it in range(self.max_iteration):
            avg_residual = self.best_residual / len(markers_r)

            if self._is_converged():
                if avg_residual > self.residual_tolerance:
                    return LocateResult(
                        success=False, residual=avg_residual, msecs=elapsed(),
                        message=f"converged but residual too high: {avg_residual:.3f} > {self.residual_tolerance}",
                    )
                pose = Pose2D(
                    self.best_pose.x,
                    self.best_pose.y,
                    _normalize_angle(self.best_pose.theta),
                )
                return LocateResult(
                    success=True, pose=pose,
                    residual=avg_residual, msecs=elapsed(),
                    message=f"converged at iteration {it}",
                )

            if not self._resample_particles():
                return LocateResult(
                    success=False, msecs=elapsed(),
                    message=f"resample failed at iteration {it} (no particles left)",
                )

            if not self._calc_probs(markers_r):
                return LocateResult(
                    success=False, msecs=elapsed(),
                    message=f"calc_probs failed at iteration {it} (degenerate distribution)",
                )
            _snapshot()

        return LocateResult(
            success=False,
            residual=self.best_residual / max(len(markers_r), 1),
            msecs=elapsed(),
            message=f"did not converge after {self.max_iteration} iterations",
        )
