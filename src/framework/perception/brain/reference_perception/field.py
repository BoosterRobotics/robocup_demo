"""Reference continuous field localization, including reordered camera topics."""

import math

from .filters import FieldFilter
from .relocalize import Recovery
from .timeline import compose, relative


_MAX_TURN_RATE = math.radians(50)  # SelfLocator::currentMotionIsUnsafe, rad/s


def turning_fast(theta, stamp_ns, history):
    """K1 odometry yaw is IMU yaw minus a constant. Use ~60 ms of recent samples."""
    rate = 0.
    for sample in reversed(history):
        elapsed = stamp_ns - sample.stamp.nanoseconds
        if elapsed > 85_000_000:
            break
        if elapsed < 20_000_000:
            continue
        # A shorter window is useful just after an odometry restart.
        rate = abs(math.remainder(theta - sample.theta, math.tau)) / (elapsed * 1e-9)
        if elapsed >= 55_000_000:
            break
    return rate > _MAX_TURN_RATE


def map_lines(field):
    hl, hw = field.length * 0.5, field.width * 0.5
    lines = [
        (hl, -hw, hl, hw),
        (-hl, -hw, -hl, hw),
        (-hl, hw, hl, hw),
        (-hl, -hw, hl, -hw),
        (0.0, -hw, 0.0, hw),
    ]
    for sign in (-1.0, 1.0):
        for length, width in (
            (field.goal_area_length, field.goal_area_width),
            (field.penalty_area_length, field.penalty_area_width),
        ):
            x, y = sign * (hl - length), width * 0.5
            lines.extend(((x, -y, x, y), (x, y, sign * hl, y), (x, -y, sign * hl, -y)))
    return lines


class FieldTracking:
    def __init__(self, filter_factory=FieldFilter):
        self.filter = filter_factory()
        self.clear()

    def clear(self):
        self.filter.clear()
        self.seeded = False
        self.recovery = Recovery()
        self.seed_time = 0.
        self.relocalized = 0
        self.anchor = None
        self.travel = 0.
        self.entered = False
        self.stamp = 0.0
        self.last_match = None
        self.covariance = None
        self.ambiguous = False
        self.last = {"lines": 0.0, "marks": 0.0}
        self.odom = None
        self.accepted = 0

    def observe(
        self, source, stamp, now, pose, odom, lines, marks, field, map_marks, enabled
    ):
        self.accepted = 0
        if not enabled:
            self.clear()
            return None
        self.entered |= (
            abs(pose[0]) <= field.length * 0.5 and abs(pose[1]) <= field.width * 0.5
        )
        if (
            not self.entered
            or stamp <= self.last[source]
            or not 0.0 <= now - stamp <= 0.22
        ):
            return None
        self.last[source] = stamp
        if not self.seeded:
            self.filter.seed(pose, odom)
            self.seed_time = stamp
            self.seeded = True
            self.odom, self.stamp = odom, stamp
        if stamp < self.stamp:
            if self.stamp - stamp > 0.070:
                return None
            delta = relative(self.odom, odom)

            def point(p):
                return compose(delta, (*p, 0.0))[:2]

            lines = [(*point(line[:2]), *point(line[2:])) for line in lines]
            marks = [(*point(mark[:2]), mark[2]) for mark in marks]
        else:
            if self.anchor is not None:
                step = math.dist(odom[:2], self.odom[:2])
                if stamp - self.stamp > .50 or step > .25 + 2.5 * (stamp - self.stamp):
                    self.anchor = None
                else:
                    self.travel += step
            self.odom, self.stamp = odom, stamp
        if source == "marks":
            # Never replace a tracking solution on one landmark, or reseed
            # during the entry scan. Use only this exposure's odometry.
            anchor = self.last_match if self.last_match is not None else self.seed_time
            if stamp - anchor > 5. and self.stamp == stamp:
                reach = None
                if self.anchor and 0. <= stamp - self.anchor[2] <= 20.:
                    reach = (*self.anchor[:2], .80 + 1.35*self.travel)
                candidate = self.recovery.observe(stamp, odom, pose, marks, map_marks, field,
                                                   reach=reach, lost_for=stamp-anchor)
                if candidate is not None:
                    self.filter.seed(candidate, odom)
                    self.last_match = None
                    self.seed_time = stamp
                    self.relocalized += 1
                    self.anchor = None
            else:
                self.recovery.count = 0
        # Feed the most informative segment first: each model line is used once.
        lines = sorted((segment for segment in lines if math.dist(segment[:2], segment[2:]) >= .40),
                       key=lambda segment: math.dist(segment[:2], segment[2:]), reverse=True)[:18]
        accepted, result = self.filter.observe(
            self.odom,
            lines,
            marks[:20],
            map_lines(field),
            map_marks,
            field.length * 0.5,
            field.width * 0.5,
            exposure=stamp,  # original exposure, even for delayed lines reprojected into self.odom
        )
        self.accepted = accepted
        if accepted:
            self.last_match = self.stamp
        self.covariance, self.ambiguous = self.filter.quality()
        if accepted >= 2 and self.quality(self.stamp) == "good":
            self.anchor = (*result[:2], self.stamp)
            self.travel = 0.
        return (result, self.odom) if accepted else None

    def quality(self, stamp):
        """Separate a valid entrance seed from a reliable in-field solution."""
        if not self.seeded or self.covariance is None:
            return "seed"
        cov = self.covariance
        std_xy = math.sqrt(max(0., cov[0], cov[4]))
        std_yaw = math.sqrt(max(0., cov[8]))
        if self.ambiguous or std_xy > .65 or std_yaw > .32:
            return "poor"
        if self.last_match is None:
            return "seed"
        age = stamp - self.last_match
        if age > 5.:
            return "poor"
        if age <= 1. and std_xy <= .20 and std_yaw <= .09:
            return "good"
        return "normal"
