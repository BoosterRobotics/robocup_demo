"""Odometry-frame visual tracks from the pinned reference brain_team_play.cpp."""

from collections import deque
from dataclasses import dataclass, field
import math
from typing import NamedTuple

from .timeline import compose, relative

# ObstacleModelProvider::teamThreshold. Votes are attached to a track,
# never to an image location or to a player number shared by two teams.
TEAM_THRESHOLD = 4


class _Body(NamedTuple):
    point: tuple
    post: bool
    fallen: bool
    radius: float
    shirt: int
    confidence: float
    color: str
    noise: float
    extent: float
    box: tuple
    source: str


def _same_box(a, b):
    """Two close projections are not duplicates unless the images agree too."""
    if not a or not b:
        return False
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if min(width, height) <= 0.:
        return False
    area = max((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b))
    return width * height >= .70 * area


def _unique_bodies(samples):
    """Consolidate repeated boxes from one exposure, not adjacent players."""
    result = []
    for sample in samples:
        if sample.box and not sample.post and not sample.fallen:
            for i, other in enumerate(result):
                gap = math.dist(other.point, sample.point)
                if other.post or other.fallen or gap > .12 or not _same_box(other.box, sample.box):
                    continue
                # Keep the union of both projections. Conflicting crops
                # provide zero team evidence, not two separate players.
                agree = sample.shirt == other.shirt
                result[i] = other._replace(
                    radius=max(other.radius, sample.radius + gap),
                    shirt=other.shirt if agree else 0,
                    color=other.color if agree else "",
                    confidence=max(other.confidence, sample.confidence),
                    noise=max(other.noise, sample.noise),
                    source="partial" if "partial" in (other.source, sample.source) else "merged",
                )
                break
            else:
                result.append(sample)
        else:
            result.append(sample)
    return result


@dataclass
class VisualTrack:
    track_id: int
    odom: tuple
    stamp: float
    radius: float
    fallen: float
    color: str
    shirt: int
    post: bool = False
    teammate: int = 0
    sightings: int = 1
    confidence: float = 0.
    team_score: int = 0
    shirt_stamp: float = -1.
    # Samples stay in odometry coordinates: localization corrections are
    # not motion. Keep only distinct exposures, independent of tick rate.
    samples: deque = field(default_factory=lambda: deque(maxlen=10))
    velocity: tuple[float, float] = (0., 0.)
    expected_misses: int = 0
    first_miss: float = 0.
    variance: float = .01  # isotropic position uncertainty per axis, m²
    last_fallen: float = -math.inf
    span: tuple[float, float] | None = None
    last_box: tuple = ()
    source: str = ""

    def update_span(self, odom, radius):
        # The measured bottom edge bounds lateral extent only. Keep the
        # central disk for unknown depth; never invent an axial orientation.
        dx, dy = self.odom[0] - odom[0], self.odom[1] - odom[1]
        length = math.hypot(dx, dy)
        if self.fallen > .52 and radius >= .43 and length > .10:
            scale = min(.45, radius * .8) / length
            self.span = (-dy * scale, dx * scale)
        elif self.fallen <= .52:
            self.span = None


    def measure(self, stamp, point, fallen):
        self.expected_misses = 0
        if self.post or fallen or self.fallen > .52:
            self.velocity = (0., 0.)
            self.samples.clear()
            return
        history = self.samples
        if history and stamp - history[-1][0] > .18:
            history.clear()
        while history and stamp - history[0][0] > .45:
            history.popleft()
        if history and stamp - history[-1][0] < .035:
            return
        history.append((stamp, *point))
        self.velocity = (0., 0.)
        n = len(history)
        if n < 4 or history[-1][0] - history[0][0] < .16:
            return
        # Fit a short straight track. Reject jitter, a single identity swap
        # or a turn instead of extrapolating its apparent speed.
        t0, x0, y0 = history[0]
        dt = sum(t - t0 for t, _, _ in history) / n
        x = sum(x for _, x, _ in history) / n
        y = sum(y for _, _, y in history) / n
        tx = ty = tt = 0.
        for stamp, px, py in history:
            t = stamp - t0 - dt
            tx += t * (px - x)
            ty += t * (py - y)
            tt += t * t
        vx, vy = tx / tt, ty / tt
        if not .20 <= math.hypot(vx, vy) <= 1.65:
            return
        if math.hypot(history[-1][1] - x0, history[-1][2] - y0) < .09:
            return
        for stamp, px, py in history:
            t = stamp - t0 - dt
            if math.hypot(px - x - vx * t, py - y - vy * t) > .075:
                return
        self.velocity = (vx, vy)

    def predicted(self, stamp):
        dt = min(.32, max(0., stamp - self.stamp))
        return self.odom[0] + dt * self.velocity[0], self.odom[1] + dt * self.velocity[1]

    def clear_shirt(self):
        self.team_score = self.shirt = self.teammate = 0
        self.shirt_stamp = -1.
        self.color = ""

    def update_shirt(self, shirt, color, stamp):
        if self.shirt_stamp >= 0. and stamp - self.shirt_stamp > .45:
            self.clear_shirt()
        if not shirt:
            return
        # ObstacleHypothesis::determineAndSetType: acquire on first sight,
        # then pass through "some robot" before switching sides. Keep the
        # votes even at zero; resetting them would make the next crop win.
        limit = TEAM_THRESHOLD ** 2
        vote = 1 if shirt == 1 else -1
        self.team_score = max(-limit, min(limit, self.team_score + vote))
        first = self.shirt_stamp < 0.
        self.shirt_stamp = stamp
        if first or shirt == self.shirt or vote * self.team_score >= TEAM_THRESHOLD:
            self.shirt, self.color = shirt, color
            if shirt == 2:
                self.teammate = 0
        elif abs(self.team_score) < TEAM_THRESHOLD:
            self.shirt, self.color, self.teammate = 0, "", 0


class VisualTracker:
    def __init__(self):
        self.tracks = []
        self.next_id = 1
        self.last_exposure = -math.inf
        self.teams = None
        self.last_batch = -math.inf
        self.weak_bodies = []

    def set_teams(self, own, other):
        if self.teams != (own, other):
            self.teams = (own, other)
            for track in self.tracks:
                track.clear_shirt()

    def prune(self, now):
        def lifetime(t):
            if t.fallen > .52:
                return 2. if t.sightings >= 2 or t.confidence >= 75. else .85
            if t.source == "partial":
                return .65
            return 2.2 if not t.post and t.sightings >= 3 and not t.teammate and t.shirt != 1 else .85

        self.tracks = [t for t in self.tracks if 0. <= now - t.stamp <= lifetime(t)]

    def _measurement(self, obj, stamp, now, odom, shirt, image_size):
        label = obj["label"]
        post = label == "Goalpost"
        if label not in ("Robot", "Opponent", "FallenRobot", "Goalpost"):
            return
        x, y = obj["position"]
        box = obj.get("bbox", (0.0, 0.0, 0.0, 1.0))
        width, height = box[2] - box[0], box[3] - box[1]
        # The K1 front end intentionally does not classify a truncated
        # torso as fallen. Do not undo that check using the cropped aspect
        # ratio. Keep a physical disk even for an ambiguous first crop.
        clipped = bool(image_size and width > 0. and height > 0. and (
            min(box[0], box[1]) <= 1 or box[2] >= image_size[0]-1 or box[3] >= image_size[1]-1))
        # Abstaining on a team vote is not positive evidence of a fall.
        wide = (not post and width >= 60 and height >= 16 and width >= 1.8 * height
                and math.hypot(x, y) <= 2.5 and not shirt)
        if clipped and math.hypot(x, y) < 1.2 and label != "FallenRobot":
            # A sliver of the jersey along the image edge is not a new
            # team vote. A previously established shirt expires normally.
            if box[0] <= 1 or box[2] >= image_size[0]-1 or box[3] >= image_size[1]-1:
                shirt = 0
        horizontal = wide or (label == "Opponent" and height > 0 and width > 1.25 * height)
        partial = clipped and horizontal and math.hypot(x, y) <= 2.5
        fallen = label == "FallenRobot" or (not clipped and horizontal)
        if not (0. <= now - stamp <= .30 and .13 <= math.hypot(x,y) <= 5.5
                and math.isfinite(obj["confidence"])):
            return
        point = compose(odom, (x, y, 0.0))[:2]
        weak = obj["confidence"] < (45. if label == "FallenRobot" else 50.)
        if weak or clipped and wide:
            if weak and (shirt or obj["confidence"] < 35. or math.hypot(x, y) > 2.
                         or not (wide or label == "FallenRobot")):
                return
            confirmed = any(.015 <= stamp-t <= .18 and math.dist(point, p) < .18
                            for t, p in self.weak_bodies)
            if len(self.weak_bodies) < 24:
                self.weak_bodies.append((stamp, point))
            if weak and not confirmed:
                return
            fallen = fallen or confirmed
        radius = obj.get("radius", 0.0)
        # A default disk is not a measurement of the lateral extent.
        extent = radius if math.isfinite(radius) and width > height and fallen else 0.
        radius = (
            0.09
            if post
            else (
                max(0.42 if fallen else 0.11, min(0.55 if fallen else 0.27, radius))
                if radius > 0.0
                else 0.46 if fallen else 0.19
            )
        )
        # Projected depth uncertainty grows with range. Do not give a
        # distant, low-confidence box the same gain as a close observation.
        sigma = .035 + .016 * math.hypot(x, y) + .001 * max(0., 90. - obj["confidence"])
        if fallen:
            source = "detector" if label == "FallenRobot" else "repeat" if clipped else "aspect"
        elif partial:
            source = "partial"
            radius = max(.34, radius)
        else:
            source = "edge" if clipped else "full"
        return _Body(point, post, fallen, radius, shirt, obj["confidence"], obj.get("color", ""),
                     sigma**2, extent, tuple(box) if image_size else (), source)

    def observe(self, obj, stamp, now, odom, shirt=0):
        """Single-detection compatibility entry for offline consumers."""
        if stamp < self.last_batch:
            return
        self._associate(((obj, shirt),), stamp, now, odom)

    def observe_frame(self, detections, stamp, now, odom, *, image_size=None):
        if stamp > self.last_batch:
            self._associate(detections, stamp, now, odom, image_size)

    def _associate(self, detections, stamp, now, odom, image_size=None):
        if not 0. <= now - stamp <= .30:
            return
        self.last_batch = stamp
        self.prune(now)
        if self.weak_bodies:
            self.weak_bodies = [(t,p) for t,p in self.weak_bodies if 0. <= stamp-t <= .18]
        samples = sorted(m for obj, shirt in detections
                         if (m := self._measurement(obj, stamp, now, odom, shirt, image_size)) is not None)
        if image_size and len(samples) > 1:
            samples = _unique_bodies(samples)
        # Freeze predictions before matching. Sorting all eligible pairs
        # prevents the first detector box from claiming a closer neighbour.
        edges = []
        for track in self.tracks:
            dt = stamp - track.stamp
            if dt <= 0.:
                continue
            predicted = track.predicted(stamp)
            q = .015 if track.post else .20
            variance = track.variance + q * min(dt, .30)
            for i, sample in enumerate(samples):
                point, post, shirt, noise, box = sample.point, sample.post, sample.shirt, sample.noise, sample.box
                if track.post != post:
                    continue
                error = math.dist(point, predicted)
                if error >= min(.48, 3.5 * math.sqrt(variance + noise)):
                    continue
                clash = bool(shirt and track.shirt and stamp-track.shirt_stamp <= .45 and shirt != track.shirt)
                same_crop = dt < .12 and error < .25 and _same_box(track.last_box, box)
                if clash and not same_crop and (track.sightings < 3 or dt >= .12 or error >= .16):
                    continue
                cost = error * error / (variance + noise)
                edges.append((clash and not same_crop, cost, track.track_id, i, variance, predicted, track))
        taken = set()
        for _, _, _, i, prior, predicted, track in sorted(edges):
            if i in taken or track.stamp == stamp:
                continue
            taken.add(i)
            point, _, fallen, radius, shirt, confidence, color, noise, extent, box, source = samples[i]
            track.last_box, track.source = box, source
            track.measure(stamp, point, fallen)
            gain = prior / (prior + noise)
            track.odom = tuple(a + gain * (b-a) for a, b in zip(predicted, point))
            track.variance = (1. - gain) * prior
            track.stamp = stamp
            track.sightings = min(100, track.sightings + 1)
            if fallen:
                track.last_fallen = stamp
            # Short, conflicting upright views must not immediately collapse
            # the footprint while we pass over the camera's lower blind zone.
            if stamp - track.last_fallen <= .45:
                track.fallen = 1.
                track.radius = max(track.radius, radius)
                track.velocity = (0., 0.)
            else:
                track.radius = .35 * track.radius + .65 * radius
                track.fallen *= .75
            track.update_span(odom, extent)
            track.confidence = confidence
            track.update_shirt(shirt, color, stamp)
        for i, sample in enumerate(samples):
            point, post, fallen, radius, shirt, confidence, color, noise, extent, box, source = sample
            if i in taken or len(self.tracks) >= 22:
                continue
            track = VisualTrack(self.next_id, point, stamp, radius, float(fallen),
                                "", 0, post, confidence=confidence, variance=noise, last_box=box, source=source)
            if fallen:
                track.last_fallen = stamp
            track.measure(stamp, point, fallen)
            track.update_shirt(shirt, color, stamp)
            track.update_span(odom, extent)
            self.tracks.append(track)
            self.next_id += 1

    def finish_exposure(self, stamp, now, odom, head, camera):
        """Age out a track faster only with repeated, unobstructed negative evidence."""
        if stamp <= self.last_exposure:
            return
        gap = stamp - self.last_exposure
        self.last_exposure = stamp
        valid = head is not None and camera is not None and 0. <= now - stamp <= .3
        if not valid or gap > .18:
            for track in self.tracks:
                track.expected_misses = 0
        if not valid:
            return
        half_x = getattr(camera, "horizontal_half_view", None)
        half_y = getattr(camera, "fov_y", 0.) * .5
        if not half_x or half_y <= .12:
            return
        visible = []
        for track in self.tracks:
            if track.stamp == stamp:
                x, y, _ = relative(odom, (*track.odom, 0.))
                distance = math.hypot(x, y)
                visible.append((distance, math.atan2(y, x), math.atan2(track.radius, distance)))
        for track in self.tracks:
            if track.post or track.fallen > .52 or stamp - track.stamp < .30:
                continue
            x, y, _ = relative(odom, (*track.predicted(stamp), 0.))
            distance = math.hypot(x, y)
            bearing = math.atan2(y, x)
            radius = math.atan2(track.radius, distance)
            # Require both the feet and lower body to be inside the image.
            # Skip the image edge, near feet, occlusions and neck turns.
            expected = (
                1. <= distance <= 4.8
                and abs(math.remainder(bearing - head[0], math.tau)) + radius + .10 < half_x
                and abs(math.atan2(.90, distance) - head[1]) + .07 < half_y
                and abs(math.atan2(.48, distance) - head[1]) + .07 < half_y
                and not any(d < distance + .1 and abs(math.remainder(bearing - b, math.tau)) < r + radius + .05
                            for d, b, r in visible)
            )
            if not expected:
                track.expected_misses = 0
                continue
            if not track.expected_misses:
                track.first_miss = stamp
            track.expected_misses += 1
        self.tracks = [t for t in self.tracks if t.expected_misses < 8 or stamp - t.first_miss < .32]

    def field_tracks(self, now, odom, pose):
        self.prune(now)
        return [
            (t, compose(pose, relative(odom, (*t.odom, 0.0)))[:2]) for t in self.tracks
        ]
