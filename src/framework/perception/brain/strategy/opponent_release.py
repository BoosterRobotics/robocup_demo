"""Opponent ball-in-play evidence, following B-Human GameStateProvider.

Only the effective strategy frame is changed. Measurements are stored in
odometry coordinates, never a moving robot frame or predicted team ball.
"""
from collections import deque
from dataclasses import dataclass, field
import math

from ..reference_perception.physics import field_details
from .utils.set_play import Kind_throwIn, Kind_goalKick, Kind_corner


def placement_distance(kind, pitch, x, y):
    """Distance to nearest legal placement in our attacking frame, metres."""
    side = pitch.width * .5
    if kind == Kind_throwIn:
        return abs(abs(y) - side)
    if kind == Kind_goalKick:
        return math.hypot(x - (pitch.length * .5 - pitch.goalAreaLength),
                          abs(y) - pitch.goalAreaWidth * .5)
    if kind == Kind_corner:
        radius = field_details(pitch.length, pitch.width).corner_radius
        return max(0., math.hypot(x + pitch.length * .5, abs(y) - side) - radius)
    return math.hypot(x, y)


@dataclass
class OpponentRelease:
    key: tuple = ()
    start: float = 0.
    stamp: float = -1.
    history: deque = field(default_factory=lambda: deque(maxlen=12))
    outside: int = 0
    close: int = 0
    returned: int = 0
    reason: str = ""
    released: float = 0.
    blocked: bool = False

    def clear(self):
        self.history.clear()
        self.outside = self.close = self.returned = 0
        self.reason = ""

    def update(self, f):
        team = f.kickingTeam if f.restartTeam is None else f.restartTeam
        kind = f.restart
        valid = (f.state == 3 and not f.stopped and not f.penalty and not f.shootout
                 and f.subState not in ("STOP", "GET_READY", "SET")
                 and 0 < team < 255 and team != f.team
                 and kind in (0, Kind_throwIn, Kind_goalKick, Kind_corner)
                 and (kind or f.secondary > 0) and f.localized and f.upright
                 and f.motionReady and f.roster & (1 << f.self_id)
                 and f.pitch.width > 0 and f.pitch.length > 0)
        key = (team, kind, f.firstHalf, f.score, f.opponentScore, f.refereeEpoch, f.odomKey, f.pitch) if valid else ()
        if key != self.key or f.now < self.start or f.now < self.stamp:
            self.key, self.start, self.stamp = key, f.now, -1.
            self.clear()
            self.blocked = False
        if not valid:
            return False
        if f.illegalPosition or (self.reason and kind and f.now - self.released > 3.):
            # The operator still reports the same restart: retract the
            # speculative decision instead of opening a new three-second window.
            self.clear()
            self.blocked = True
        if self.blocked:
            return False
        if f.poseJump and not self.reason:
            self.clear()
            self.start = f.now
            return False
        if not (f.perceptionReady and f.known and f.detected and f.ballUsable
                and not f.ballOut and 0. <= f.age <= .23):
            return bool(self.reason)
        sample = f.flightSample
        if f.odomKey is not None and (sample is None or f.odomBall is None):
            return bool(self.reason)
        stamp = sample.stamp if sample else f.now - f.age
        if stamp <= max(self.start, self.stamp) or not 0. <= f.now-stamp <= .23:
            return bool(self.reason)
        if stamp - self.stamp < .099:
            return bool(self.reason)
        x, y = (sample.position.x, sample.position.y) if sample else (f.bx, f.by)
        vx, vy = (sample.velocity.x, sample.velocity.y) if sample else (f.vx, f.vy)
        point = f.odomBall if f.odomBall is not None else (x, y)
        radius = math.hypot(f.rx, f.ry)
        if not all(map(math.isfinite, (x, y, vx, vy, radius, *point, f.ballVariance))):
            return bool(self.reason)
        if abs(x) > f.pitch.length*.5 + .15 or abs(y) > f.pitch.width*.5 + .15:
            return bool(self.reason)
        gap = stamp - self.stamp
        self.stamp = stamp
        # A half-second interruption is common when the kicker screens
        # the centre ball. Require fresh measurements on both sides of it;
        # never extrapolate across it or carry it into another restart.
        if gap > (.4 if kind else .65):
            self.history.clear()
            self.close = self.returned = 0
        # As in GameStateProvider::updateBallBuffer, evidence that the
        # ball is outside the centre circle is independent of the motion
        # buffer. Keep distinct sightings through a brief occlusion, never
        # a long blind interval or a localization discontinuity.
        if gap > 1.2:
            self.outside = 0

        speed = math.hypot(vx, vy)
        distance = placement_distance(kind, f.pitch, x, y)
        sigma = math.sqrt(max(0., f.ballVariance))
        placement = .30 if kind else .10
        if self.reason:
            self.returned = self.returned + 1 if distance < placement + .10 and speed < .25 else 0
            if kind and self.returned >= 3:
                self.clear()
                self.start = stamp
            return bool(self.reason)

        if not kind and f.pitch.circleRadius > .3:
            self.close = self.close + 1 if (.05 < radius < f.pitch.circleRadius - .30
                                            and distance > .25 and sigma < .2) else 0
            # A far noisy projection must clear the line by more than
            # its uncertainty, not merely cross a fixed distance threshold.
            if distance > f.pitch.circleRadius + max(.32, 3.04 * sigma):
                self.outside += 1
            else:
                self.outside = max(0, self.outside - 1)
            if self.close >= 2:
                self.reason = "close_ball"
            elif self.outside >= 5:
                self.reason = "outside_circle"

        # If we missed the placement, require consistent rolling away
        # from a legal location, not just one apparently illegal position.
        self.history.append((point, radius, distance, speed, sigma))
        if len(self.history) >= 3:
            a, b, c = list(self.history)[-3:]
            ab = math.dist(a[0], b[0])
            bc = math.dist(b[0], c[0])
            travel = math.dist(a[0], c[0])
            if (distance > placement + 3.04 * sigma and distance - a[2] > .18
                    and travel > max(.18, 2. * math.hypot(a[4], sigma))
                    and .04 < ab < .95 and .04 < bc < .95 and travel > .85 * (ab + bc)
                    and min(b[3], speed) > .35):
                self.reason = "left_placement"
        if len(self.history) >= 6:
            data = list(self.history)
            # Median by range, preserving each measured point as a pair.
            first = sorted(data[:3], key=lambda p: p[1])[1]
            last = sorted(data[-3:], key=lambda p: p[1])[1]
            threshold = max(.2 * max(1., min(first[1], last[1])), 3.04 * max(first[4], last[4]))
            if (first[2] <= placement + .35 and math.dist(first[0], last[0]) > threshold
                    and sum(p[3] > .25 for p in data) >= 2):
                self.reason = "median_motion"
        if self.reason:
            self.released = f.now
        return bool(self.reason)
