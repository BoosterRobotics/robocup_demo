"""Independent landmark hypotheses for reacquiring a lost field transform."""

import math
from itertools import combinations

from .timeline import compose, relative


def _compatible(a, b, distance=0.20, yaw=0.10):
    return (
        math.hypot(a[0] - b[0], a[1] - b[1]) <= distance and abs(math.remainder(a[2] - b[2], math.tau)) <= yaw
    )


def _hypothesis(marks, model, prior, field, reach=None, extended=False):
    """Rigid transforms from long baselines. Never disambiguate a half turn by score alone."""
    groups = {}
    for x, y, kind in model:
        groups.setdefault(kind, []).append((x, y))
    observed = [m for m in marks[:8] if m[2] in groups and math.hypot(*m[:2]) <= 6.0]
    if len(observed) < 3 or len({m[2] for m in observed}) < 2:
        return None
    # Bound the work independently of camera clutter and prefer long baselines.
    pairs = sorted(combinations(observed, 2), key=lambda ab: -math.dist(ab[0][:2], ab[1][:2]))
    candidates = []
    for a, b in pairs[:6]:
        length = math.dist(a[:2], b[:2])
        if length < 1.0:
            continue
        bearing = math.atan2(b[1] - a[1], b[0] - a[0])
        for u in groups[a[2]]:
            for v in groups[b[2]]:
                if abs(math.dist(u, v) - length) > 0.20:
                    continue
                yaw = math.remainder(math.atan2(v[1] - u[1], v[0] - u[0]) - bearing, math.tau)
                if abs(math.remainder(yaw - prior[2], math.tau)) > (1.0 if extended else 0.60):
                    continue
                c, s = math.cos(yaw), math.sin(yaw)
                x, y = u[0] - c * a[0] + s * a[1], u[1] - s * a[0] - c * a[1]
                if (
                    abs(x) > field.length / 2
                    or abs(y) > field.width / 2
                    or math.hypot(x - prior[0], y - prior[1]) > (4.5 if extended else 3.0)
                    or (reach and math.hypot(x-reach[0], y-reach[1]) > reach[2])
                ):
                    continue
                used, residual, spread, kinds = set(), 0.0, 0.0, set()
                for ox, oy, k in observed:
                    px, py = x + c * ox - s * oy, y + s * ox + c * oy
                    d, target = min((math.hypot(px - mx, py - my), (mx, my)) for mx, my in groups[k])
                    if target in used or d > 0.16:
                        continue
                    used.add(target)
                    kinds.add(k)
                    residual += d
                    spread = max(
                        spread, abs((px - u[0]) * (v[1] - u[1]) - (py - u[1]) * (v[0] - u[0])) / length
                    )
                if (len(used) >= (4 if extended else 3) and len(kinds) >= (3 if extended else 2)
                        and spread > (.65 if extended else .40) and u in used and v in used):
                    candidates.append((len(used), -residual, (x, y, yaw)))
    if not candidates:
        return None
    count, score, best = max(candidates)
    if any(
        n == count and quality > score - 0.12 and not _compatible(best, pose, 0.35, 0.15)
        for n, quality, pose in candidates
    ):
        return None
    return best


class Recovery:
    """Require four independent, odometry-consistent exposures before reseeding."""

    def __init__(self):
        self.last = -math.inf
        self.reference = None
        self.count = 0
        self.extended = False

    def observe(self, stamp, odom, prior, marks, model, field, *, reach=None, lost_for=0.):
        if stamp - self.last < 0.08:
            return None
        # Permit a wider correction only if a recent, accurate anchor plus
        # odometry still excludes the other half. Never infer a half from score.
        extended = bool(reach and lost_for >= 8. and abs(reach[0]) > reach[2])
        if extended != self.extended:
            self.extended, self.count = extended, 0
        candidate = _hypothesis(marks, model, prior, field, reach, extended)
        if candidate is None:
            self.count = 0
            self.last = stamp
            return None
        transform = compose(candidate, relative(odom, (0.0, 0.0, 0.0)))
        if not self.count or stamp - self.last > 0.45 or not _compatible(self.reference, transform):
            self.reference = transform
            self.count = 0
        self.last = stamp
        self.count += 1
        if self.count < (6 if extended else 4):
            return None
        self.count = 0
        return candidate
