"""Correct field pose by matching observed landmarks and lines to the map. Try pairs of X intersections, two
T junctions, an L/T pair, a single marker and finally field lines, in decreasing order of reliability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from localization.field_dimensions import FieldDimensions, FieldMarker
from localization.particle_filter import ParticleFilter, Pose2D


@dataclass
class CorrectionResult:
    dx: float
    dy: float
    method: str
    drift: float


@dataclass
class DetectedLine:
    """A detected line with two endpoints in field coordinates."""
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float


@dataclass
class _MapLine:
    """Known segment in the field map."""
    x0: float
    y0: float
    x1: float
    y1: float
    type: str           # 'goal', 'touch', 'middle'
    correction_axis: str  # 'x' or 'y'
    known_val: float      # Map coordinate along correction_axis


def _calc_map_lines(fd: FieldDimensions) -> list[_MapLine]:
    """Build the five principal segments used for pose correction."""
    hl, hw = fd.length / 2, fd.width / 2
    return [
        _MapLine(hl, -hw, hl, hw, "goal", "x", hl),
        _MapLine(-hl, -hw, -hl, hw, "goal", "x", -hl),
        _MapLine(-hl, hw, hl, hw, "touch", "y", hw),
        _MapLine(-hl, -hw, hl, -hw, "touch", "y", -hw),
        _MapLine(0, -hw, 0, hw, "middle", "x", 0),
    ]


def _point_min_dist_to_segment(
    px: float, py: float,
    sx0: float, sy0: float, sx1: float, sy1: float,
) -> float:
    """Shortest distance from (px, py) to the segment from (sx0, sy0) to (sx1, sy1)."""
    abx, aby = sx1 - sx0, sy1 - sy0
    apx, apy = px - sx0, py - sy0
    ab_sq = abx * abx + aby * aby
    if ab_sq < 1e-12:
        return math.hypot(apx, apy)
    t = max(0.0, min(1.0, (apx * abx + apy * aby) / ab_sq))
    return math.hypot(px - (sx0 + t * abx), py - (sy0 + t * aby))


def _prob_part_of_line(det: DetectedLine, ml: _MapLine) -> float:
    """Score a detected segment against a map line, favoring closer matches."""
    d0 = _point_min_dist_to_segment(det.x0, det.y0, ml.x0, ml.y0, ml.x1, ml.y1)
    d1 = _point_min_dist_to_segment(det.x1, det.y1, ml.x0, ml.y0, ml.x1, ml.y1)
    return max(0.0, min(1.0, 1 - (d0 + d1) / 6.0))


# (marker_robot_frame, marker_field_frame, range_from_robot)
_MarkerEntry = tuple[FieldMarker, FieldMarker, float]


class FeatureLocator:
    """Correct the current pose using local landmark patterns."""

    def __init__(
        self,
        fd: FieldDimensions,
        pf: ParticleFilter,
        max_dist: float = 3.0,
        max_drift: float = 1.0,
    ) -> None:
        self.fd = fd
        self.pf = pf
        self.max_dist = max_dist
        self.max_drift = max_drift
        self._map_lines = _calc_map_lines(fd)
        self.debug_log: list[str] = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def try_correct(
        self,
        markers_r: list[FieldMarker],
        current_pose: Pose2D,
    ) -> CorrectionResult | None:
        """Return the first valid correction in decreasing order of reliability."""
        self.debug_log = []
        markers_f = [
            self.pf.marker_to_field_frame(m, current_pose) for m in markers_r
        ]

        typed: dict[str, list[_MarkerEntry]] = {}
        for mr, mf in zip(markers_r, markers_f):
            typed.setdefault(mr.type, []).append(
                (mr, mf, math.hypot(mr.x, mr.y))
            )

        counts = {k: len(v) for k, v in typed.items()}
        self.debug_log.append(f"markers: {counts}")

        return (
            self._try_2x(typed, markers_r, current_pose)
            or self._try_2t(typed, markers_r, current_pose)
            or self._try_lt(typed, markers_r, current_pose)
            or self._try_1m(markers_r, markers_f, current_pose)
        )

    # ------------------------------------------------------------------
    # Map lookups
    # ------------------------------------------------------------------

    def _check_and_build(
        self,
        dx: float, dy: float,
        method: str,
        markers_r: list[FieldMarker],
        current_pose: Pose2D,
    ) -> CorrectionResult | None:
        drift = math.hypot(dx, dy)
        if drift > self.max_drift:
            self.debug_log.append(
                f"  {method}: drift {drift:.3f} > max {self.max_drift}"
            )
            return None
        hypo = Pose2D(current_pose.x + dx, current_pose.y + dy, current_pose.theta)
        residual = (
            self.pf.residual(markers_r, hypo) / len(markers_r)
            if markers_r else float("inf")
        )
        if residual > self.pf.residual_tolerance:
            self.debug_log.append(
                f"  {method}: residual {residual:.3f} > tol {self.pf.residual_tolerance}"
            )
            return None
        self.debug_log.append(
            f"  {method}: OK drift={drift:.3f} residual={residual:.3f}"
        )
        return CorrectionResult(dx, dy, method, drift)

    def _nearest_map_offset(self, marker_f: FieldMarker) -> tuple[float, float] | None:
        """Return the offset to the nearest map marker of the same type as marker_f."""
        best_dist = float("inf")
        best_dx = 0.0
        best_dy = 0.0
        for mm in self.pf.field_markers:
            if mm.type != marker_f.type:
                continue
            dx = mm.x - marker_f.x
            dy = mm.y - marker_f.y
            d = math.hypot(dx, dy)
            if d < best_dist:
                best_dist = d
                best_dx = dx
                best_dy = dy
        if best_dist == float("inf"):
            return None
        return best_dx, best_dy

    # ------------------------------------------------------------------
    # 2X: both center-circle crossings
    # The only X markers are at (0, -circleRadius) and (0, +circleRadius).
    # Their midpoint must be the field origin.
    # ------------------------------------------------------------------

    def _try_2x(
        self, typed: dict[str, list[_MarkerEntry]],
        markers_r: list[FieldMarker], pose: Pose2D,
    ) -> CorrectionResult | None:
        xs = typed.get("X", [])
        if len(xs) != 2:
            self.debug_log.append(f"  2x: skip (X count={len(xs)}, need 2)")
            return None
        (_, mf0, r0), (_, mf1, r1) = xs
        if r0 > self.max_dist or r1 > self.max_dist:
            return None
        if abs(mf0.x - mf1.x) > 0.5:
            return None
        y_dist = abs(mf0.y - mf1.y)
        if abs(y_dist - self.fd.circle_radius * 2) > 0.5:
            return None

        dx = -(mf0.x + mf1.x) / 2
        dy = -(mf0.y + mf1.y) / 2
        return self._check_and_build(dx, dy, "2x", markers_r, pose)

    # ------------------------------------------------------------------
    # 2T: penalty and goal area junctions on the same goal line
    # The x coordinates agree and the y gap is half the absolute difference in area widths.
    # Match the midpoint against four known locations.
    # ------------------------------------------------------------------

    def _try_2t(
        self, typed: dict[str, list[_MarkerEntry]],
        markers_r: list[FieldMarker], pose: Pose2D,
    ) -> CorrectionResult | None:
        ts = typed.get("T", [])
        if len(ts) < 2:
            self.debug_log.append(f"  2t: skip (T count={len(ts)}, need >=2)")
            return None

        fd = self.fd
        expected_dy = abs(fd.goal_area_width - fd.penalty_area_width) / 2

        for i, (_, mf0, r0) in enumerate(ts):
            if r0 > self.max_dist:
                continue
            for _, mf1, r1 in ts[i + 1:]:
                if r1 > self.max_dist:
                    continue
                if abs(mf0.x - mf1.x) > 0.3:
                    continue
                if abs(abs(mf0.y - mf1.y) - expected_dy) > 0.3:
                    continue

                ox = (mf0.x + mf1.x) / 2
                oy = (mf0.y + mf1.y) / 2
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        mx = sx * fd.length / 2
                        my = sy * (fd.penalty_area_width + fd.goal_area_width) / 4
                        if math.hypot(ox - mx, oy - my) < self.max_drift:
                            r = self._check_and_build(
                                mx - ox, my - oy, "2t", markers_r, pose
                            )
                            if r is not None:
                                return r
        self.debug_log.append("  2t: no valid pair matched")
        return None

    # ------------------------------------------------------------------
    # LT: goal area corner and T junction
    # The y coordinates agree and the x gap equals goalAreaLength.
    # Match the midpoint against four known locations.
    # ------------------------------------------------------------------

    def _try_lt(
        self, typed: dict[str, list[_MarkerEntry]],
        markers_r: list[FieldMarker], pose: Pose2D,
    ) -> CorrectionResult | None:
        ts = typed.get("T", [])
        ls = typed.get("L", [])
        if not ts or not ls:
            self.debug_log.append(
                f"  lt: skip (T count={len(ts)}, L count={len(ls)})"
            )
            return None

        fd = self.fd

        for _, mf_t, r_t in ts:
            if r_t > self.max_dist:
                continue
            for _, mf_l, r_l in ls:
                if r_l > self.max_dist:
                    continue
                if abs(mf_t.y - mf_l.y) > 0.3:
                    continue
                if abs(abs(mf_t.x - mf_l.x) - fd.goal_area_length) > 0.3:
                    continue

                ox = (mf_t.x + mf_l.x) / 2
                oy = (mf_t.y + mf_l.y) / 2
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        mx = sx * (fd.length / 2 - fd.goal_area_length / 2)
                        my = sy * fd.goal_area_width / 2
                        if math.hypot(ox - mx, oy - my) < self.max_drift:
                            r = self._check_and_build(
                                mx - ox, my - oy, "lt", markers_r, pose
                            )
                            if r is not None:
                                return r
        self.debug_log.append("  lt: no valid T-L pair matched")
        return None

    # ------------------------------------------------------------------
    # 1M: single marker correction
    # Pair the closest observation with the nearest map marker of its type.
    # Compute and validate the offset.
    # ------------------------------------------------------------------

    def _try_1m(
        self,
        markers_r: list[FieldMarker],
        markers_f: list[FieldMarker],
        pose: Pose2D,
    ) -> CorrectionResult | None:
        best_idx = -1
        best_range = float("inf")
        for i, mr in enumerate(markers_r):
            r = math.hypot(mr.x, mr.y)
            if r < best_range and r < self.max_dist:
                best_range = r
                best_idx = i
        if best_idx < 0:
            self.debug_log.append("  1m: skip (no marker within range)")
            return None

        offset = self._nearest_map_offset(markers_f[best_idx])
        if offset is None:
            self.debug_log.append("  1m: skip (no matching map marker)")
            return None
        dx, dy = offset
        return self._check_and_build(dx, dy, "1m", markers_r, pose)

    # ------------------------------------------------------------------
    # Field line correction
    # Match observed lines to map segments to estimate x and y offsets.
    # ------------------------------------------------------------------

    def try_line_correct(
        self,
        lines_field: list[DetectedLine],
        current_pose: Pose2D,
        markers_r: list[FieldMarker],
    ) -> CorrectionResult | None:
        """Use the best touchline for dy and the best goal line or halfway line for dx. Validate the combined
        correction.
        """
        self.debug_log = []
        self.debug_log.append(f"lines: {len(lines_field)} detected")

        best_x: tuple[str, float, float] | None = None  # (type, dx, score)
        best_y: tuple[str, float, float] | None = None  # (type, dy, score)

        for det in lines_field:
            if det.confidence < 0.5:
                continue
            length = math.hypot(det.x1 - det.x0, det.y1 - det.y0)
            if length < 0.5:
                continue

            ml = self._identify_line(det, length)
            if ml is None:
                continue

            if ml.correction_axis == "x":
                avg_x = (det.x0 + det.x1) / 2
                dx = ml.known_val - avg_x
                score = _prob_part_of_line(det, ml) + (0.3 if ml.type == "goal" else 0.0)
                self.debug_log.append(
                    f"  identified {ml.type}: dx={dx:.3f}, score={score:.2f}"
                )
                if best_x is None or score > best_x[2]:
                    best_x = (ml.type, dx, score)
            else:
                avg_y = (det.y0 + det.y1) / 2
                dy = ml.known_val - avg_y
                score = _prob_part_of_line(det, ml)
                self.debug_log.append(
                    f"  identified {ml.type}: dy={dy:.3f}, score={score:.2f}"
                )
                if best_y is None or score > best_y[2]:
                    best_y = (ml.type, dy, score)

        if best_x is None and best_y is None:
            self.debug_log.append("  no line identified")
            return None

        dx = best_x[1] if best_x is not None else 0.0
        dy = best_y[1] if best_y is not None else 0.0
        parts = []
        if best_x is not None:
            parts.append(best_x[0])
        if best_y is not None:
            parts.append(best_y[0])
        method = "line:" + "+".join(parts)

        return self._check_and_build(dx, dy, method, markers_r, current_pose)

    def _identify_line(self, det: DetectedLine, length: float) -> _MapLine | None:
        """Find the best matching map segment."""
        fd = self.fd
        dx_det = det.x1 - det.x0
        dy_det = det.y1 - det.y0

        best_score = 0.3  # Minimum match score
        best_ml: _MapLine | None = None

        for ml in self._map_lines:
            ml_dx = ml.x1 - ml.x0
            ml_dy = ml.y1 - ml.y0
            ml_len = math.hypot(ml_dx, ml_dy)
            if ml_len < 1e-3:
                continue

            cos_angle = abs(dx_det * ml_dx + dy_det * ml_dy) / (length * ml_len)
            if cos_angle < 0.9:
                continue

            score = _prob_part_of_line(det, ml)

            # Distinguish the front of the goal area from the goal line.
            if ml.type == "goal":
                if abs(det.y0) < fd.goal_area_width / 2 + 0.5 and \
                   abs(det.y1) < fd.goal_area_width / 2 + 0.5:
                    score -= 0.3

            # Distinguish penalty area sides from touchlines.
            if ml.type == "touch":
                min_abs_x = min(abs(det.x0), abs(det.x1))
                if min_abs_x > fd.length / 2 - fd.penalty_area_length - 0.5 and \
                   det.x0 * det.x1 > 0:
                    score -= 0.3

            # Discount short segments.
            if length < 1.0:
                score -= 0.1

            if score > best_score:
                best_score = score
                best_ml = ml

        return best_ml
