"""Capture-time odometry interpolation; never extrapolate a camera sample."""

from bisect import bisect_left
from collections import deque
import math
from operator import itemgetter

_stamp = itemgetter(0)


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]


def relative(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return c * dx + s * dy, -s * dx + c * dy, b[2] - a[2]


class OdometryTimeline:
    def __init__(self):
        self.samples = deque(maxlen=300)
        self.feet = deque(maxlen=300)
        self.head_angles = deque(maxlen=300)
        self.key = None
        self.retired = deque(maxlen=8)
        self.high_water = -math.inf
        self.revision = 0

    def add(self, packet):
        key = (packet["runtime_id"], packet.get("localization_generation", 0))
        stamp = packet["stamp_ns"] / 1e9
        pose = tuple(packet["pose"])
        if len(pose) != 3 or not all(math.isfinite(x) for x in (*pose, stamp)):
            return False
        if key in self.retired:
            return False
        if self.key and key[0] == self.key[0] and key[1] < self.key[1]:
            return False
        if key != self.key:
            if self.key is not None:
                self.retired.append(self.key)
            self.samples.clear()
            self.feet.clear()
            self.head_angles.clear()
            self.key = key
            self.high_water = -math.inf
            self.revision += 1
        if stamp <= self.high_water:
            return False
        self.high_water = stamp
        if not packet.get("odometry_valid", True):
            self.samples.clear()
            self.feet.clear()
            self.head_angles.clear()
            self.revision += 1
            return False
        self.samples.append((stamp, pose))
        angles = packet.get("head_angles")
        if not (isinstance(angles, (list, tuple)) and len(angles) == 2
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in angles)):
            angles = None
        self.head_angles.append((stamp, angles))
        feet = packet.get("feet")
        if not (packet.get("feet_valid") is True and isinstance(feet, (list, tuple))
                and len(feet) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in feet)):
            feet = None
        self.feet.append((stamp, tuple(feet) if feet is not None else None))
        return True

    def feet_at(self, stamp):
        # Contact speed uses the interval between exposures. Reusing a nearest
        # foot sample would alternately freeze and accelerate a swinging foot.
        return self._interpolate(self.feet, stamp, 0.05, angle_index=None)

    def at(self, stamp, limit=0.05):
        return self._interpolate(self.samples, stamp, limit, angle_index=2)

    def head_at(self, stamp):
        """Measured yaw and pitch bracketing the exposure, in radians."""
        return self._interpolate(self.head_angles, stamp, 0.05, angle_index=0)

    @staticmethod
    def _interpolate(samples, stamp, limit, angle_index):
        i = bisect_left(samples, stamp, key=_stamp)
        if i < len(samples) and abs(samples[i][0] - stamp) < 1e-6:
            return samples[i][1]
        if not 0 < i < len(samples):
            return None
        (before, a), (after, b) = samples[i - 1], samples[i]
        if a is None or b is None or max(stamp - before, after - stamp) > limit:
            return None
        t = (stamp - before) / (after - before)
        delta = [end - start for start, end in zip(a, b)]
        if angle_index is not None:
            delta[angle_index] = math.remainder(delta[angle_index], math.tau)
        return tuple(start + t * change for start, change in zip(a, delta))
