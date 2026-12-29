"""Reference perception observer for the BHuman strategy runtime.

Camera observations retain their exposure timestamps. Studio tracks in the
team field frame using paired poses. Other inputs track in local odometry.
"""

import math
import time
from dataclasses import replace
from functools import partial

from ....param import SIM_BALL_ODOMETRY_MAX_AGE_S
from ...perception.brain.reference_perception.coverage import SearchCoverage
from ...perception.brain.reference_perception.filters import BallFilter
from ...perception.brain.reference_perception.physics import BALL_RADIUS, ROLL_DECELERATION
from ...perception.brain.reference_perception.timeline import OdometryTimeline, compose, relative
from ...perception.brain.reference_perception.visual import VisualTracker
from ...perception.brain.strategy.adapter import Obstacle as TacticalObstacle
from ...perception.brain.strategy.strategy import FlightSample
from ...perception.brain.strategy.shootout import participants
from ...perception.brain.strategy.utils.active_player import BallVisibility
from ...perception.brain.strategy.utils.visual_avoidance import avoidance_age, body_padding
from ...perception.brain.strategy.utils.team_play import Point
from ...perception.brain.strategy.utils.play_ball.team_colors import COLOR_NAMES, studio_shirt_colors
from ...perception.brain.strategy.utils.play_ball.team_colors import Shirt_opponent, shirt
from ...navigation import Obstacle
from .ball.prediction import propagate_ball
from .ball.state import BallState
from .health import ODOM_MAX_AGE
from .localization import PoseAlignment
from .referee.state import GameState


# B-Human's "okay" localization margin. We have confirmation, not the
# distinction between "okay" and "superb" needed for the tighter gate.
_FIELD_MARGIN = 2 * .666
_STUDIO_POSE_WAIT_S = .020


def _studio_capture_pose(ctx, frame):
    """Match exactly and apply the same rotation as the 5v5 ground-truth publisher."""
    pose = ctx.get("reference.studio_poses", {}).get(frame.get("stamp_ns"))
    if pose is None or ctx.team_id != 2:
        return pose
    x, y, yaw = pose
    return -x, -y, math.remainder(yaw + math.pi, math.tau)


def _studio_object(obj, own_colors, other_colors):
    """Convert Studio's relative player labels without changing cached ROS frames."""
    label = obj["label"]
    if label == "Teammate":
        color = COLOR_NAMES[own_colors[0]]
    elif label == "Opponent":
        color = COLOR_NAMES[other_colors[0]]
    elif label == "Person":
        color = ""  # Studio could not resolve this robot's team.
    else:
        return obj
    # A standing player at close range often extends above the Studio image.
    # Its truncated height alone must not create a persistent fallen obstacle.
    # Keep explicit fallen labels, unknown bodies and full boxes conservative.
    left, top, right, bottom = obj.get("bbox", (0., 0., 0., 0.))
    width, height = right - left, bottom - top
    fallen = height > 0. and width > 1.25 * height
    if fallen and color and top <= 1.:
        fallen = width >= 1.8 * height
    return dict(obj, label="FallenRobot" if fallen else "Robot", color=color)


def _outside_field(bounds, x, y):
    if bounds is None:
        return False
    return math.hypot(max(0., abs(x) - bounds[0]), max(0., abs(y) - bounds[1])) > _FIELD_MARGIN


def _rolling_prediction(bounds, x, y, vx, vy, receding, deceleration=ROLL_DECELERATION):
    """Search endpoint and speed scale for the separate walk-to-ball forecast."""
    speed = math.hypot(vx, vy)
    if not speed:
        return x, y, 1.
    distance = speed * speed / (2 * deceleration)
    ux, uy = vx / speed, vy / speed
    scale = 1.
    if bounds:
        # Intersect the trajectory with the field, not each coordinate
        # independently. Never pull an observed out-of-bounds ball back in.
        border = min((math.copysign(limit, u) - p) / u
                     for p, u, limit in ((x, ux, bounds[0]), (y, uy, bounds[1])) if u)
        if receding and border < distance:
            # MotionCore forecasts up to 2 s. Bound just that forecast, leaving
            # measured velocity and incoming-ball interception untouched.
            horizon = 2.
            if border <= .5 * deceleration * horizon**2:
                limit = math.sqrt(2 * deceleration * max(0., border))
            else:
                limit = border / horizon + .5 * deceleration * horizon
            scale = min(1., limit / speed)
        distance = min(distance, max(0., border))
    return x + ux * distance, y + uy * distance, scale


def _ball_in_head_view(position, head, camera, *, simulation=False, feet=None):
    """Negative evidence only: a missed exposure never updates the ball."""
    x, y = position
    distance = math.hypot(x, y)
    if x <= 0.13 or distance >= 1.0:
        return False
    # Hardware K1 defaults; Studio requires its own CameraInfo before counting.
    fov_x = camera.fov_x if camera else math.radians(90)
    fov_y = camera.fov_y if camera else math.radians(60)
    yaw, pitch = head
    bearing_error = math.remainder(math.atan2(y, x) - yaw, math.tau)
    pitch_error = math.atan2(0.90, distance) - pitch
    if simulation:
        return abs(bearing_error) < fov_x * .5 and abs(pitch_error) < fov_y * .5

    # K1 has measured foot centres, not a projected B-Human BodyContour.
    # Use the contact radius from BallStateEstimator::integrateFeet. When
    # feet are missing only mask the central strip at the torso boundary.
    contact = BALL_RADIUS + .045
    if feet is not None:
        lx, ly, rx, ry = feet
        if min(math.hypot(x - lx, y - ly), math.hypot(x - rx, y - ry)) <= contact:
            return False
    elif x - BALL_RADIUS <= .13 and abs(y) <= contact:
        return False

    # The whole ball must fit, not just its centre. Use the lens edge on
    # the side of this prediction; rectification may move the principal point.
    half_x, half_y = fov_x * .5, fov_y * .5
    if camera:
        left = camera.cx if bearing_error >= 0. else camera.width - camera.cx
        down = camera.height - camera.cy if pitch_error >= 0. else camera.cy
        half_x = min(half_x, math.atan2(left, camera.fx))
        half_y = min(half_y, math.atan2(down, camera.fy))
    radius = math.asin(BALL_RADIUS / math.hypot(.90, distance))
    return abs(bearing_error) + radius < half_x and abs(pitch_error) + radius < half_y


def _plausible_ball(position, head, camera, *, projected=False):
    x, y = position
    if math.hypot(x, y) > 15.:
        return False
    if projected or x >= -0.5:
        return True
    # K1 can see past the torso's lateral axis when the neck is turned.
    # Only admit a side projection inside the measured exposure-time view.
    if head is None:
        return False
    half_view = camera.fov_x / 2 if camera else math.pi / 4
    return abs(math.remainder(math.atan2(y, x) - head[0], math.tau)) <= half_view


def _studio_truth(studio, obj):
    return studio and 99. <= obj["confidence"] <= 100.


def _select_ball(objects, head, camera, capture_pose, bounds, standing, *, studio=False):
    """Only one observation may consume a timestamp in the native filter."""
    reason = "no_candidate"
    balls = (obj for obj in objects if obj["label"] == "Ball"
             and obj["confidence"] > 0.
             and all(math.isfinite(v) for v in (*obj["position"], obj["confidence"])))
    for obj in sorted(balls, key=lambda o: -o["confidence"]):
        # Studio already clipped the exact projection to the camera's view.
        # A delayed head joint sample must not veto that exposure.
        if not _plausible_ball(obj["position"], head, camera, projected=_studio_truth(studio, obj)):
            reason = "outside_view_or_range"
            continue
        if bounds and _outside_field(bounds, *compose(capture_pose, (*obj["position"], 0.))[:2]):
            reason = "outside_field"
            continue
        cov = obj.get("covariance_stand", obj["covariance"]) if standing else obj["covariance"]
        xx, xy, yx, yy = cov
        if (not all(map(math.isfinite, cov)) or xx <= 0. or yy <= 0.
                or not math.isclose(xy, yx, rel_tol=1e-6, abs_tol=1e-12)
                or xx * yy - xy * yx <= 1e-20):
            reason = "invalid_covariance"
            continue
        return obj, cov, None
    return None, None, reason


class ReferenceContextObserver:
    def __init__(self, *, simulation=False, filter_factory=None, roll_deceleration=None):
        self.simulation = simulation
        self.alignment = PoseAlignment()
        if roll_deceleration is None:
            roll_deceleration = ROLL_DECELERATION
        self.roll_deceleration = roll_deceleration
        self.filter_factory = filter_factory or partial(BallFilter, friction=-roll_deceleration)
        self.ball_filter = None
        self.odometry = OdometryTimeline()
        self._last_odom_packet = None
        self.visual = VisualTracker()
        self.coverage = SearchCoverage()
        self.shot_key = None
        self.shot_odom = None
        self.pending = []
        self._queued_history = None
        self.last_capture = 0.0
        self.aligned_stamp = 0.
        self.last_now = 0.0
        self.last_detection = None
        self.last_result = "waiting_for_frame"
        self.capture_floor = 0.0
        self.standing_since = None
        self.detected = False
        self.visibility = BallVisibility()
        self.flight_sample = None
        self.studio_covariance = None
        self.contact_at = -math.inf
        self.raw_robots = []
        self.players_since_ns = None

    def register_context(self, context):
        for key, default in (
            ("ball", BallState()),
            ("obstacles", []),
            ("reference.tracks", []),
            ("reference.odom_stamp", 0.),
            ("reference.aligned_stamp", 0.),
            ("localization.quality", "normal"),
            ("reference.frames", ()),
            ("reference.odometry", ()),
            ("reference.status", {}),
            ("reference.visual_tracker", None),
            ("reference.capture_stamp", 0.0),
            ("reference.ball_misses", 0),
            ("reference.active", True),
            ("reference.roll_deceleration", self.roll_deceleration),
            ("reference.ball_tracking", "waiting_for_odometry"),
            ("reference.flight_sample", None),
            ("reference.contact_look", None),
            ("reference.odom_ball", None),
            ("reference.robots", ()),
            ("reference.tactical_opponents", ()),
            ("reference.search_coverage", ()),
        ):
            context.register(key, default)

    def reset(self):
        if self.ball_filter is not None:
            self.ball_filter.reset()
        self.visual = VisualTracker()
        self.coverage = SearchCoverage()
        self.pending.clear()
        self._queued_history = None
        self.last_capture = 0.0
        self.aligned_stamp = 0.
        self.last_detection = None
        self.last_result = "waiting_for_frame"
        self.standing_since = None
        self.detected = False
        self.visibility = BallVisibility()
        self.flight_sample = None
        self.studio_covariance = None
        self.contact_at = -math.inf
        self.raw_robots = []

    def _shootout_pose(self, ctx, odom):
        """B-Human's standard placement is a round-local odometry origin.

        Never publish this assumption as a normal localization result.
        """
        game, field = ctx.game, ctx.field
        if (self.simulation or game is None or not game.is_penalty_shootout()
                or game.state not in (GameState.SET, GameState.PLAYING) or not field
                or ctx.get("referee.game_controller") is None):
            self.shot_key = None
            return
        from geometry_msgs.msg import Pose2D
        team = game.get_team_state(ctx.team_id)
        shooting = game.get_team_state(game.kicking_team)
        if not team or not shooting or not game.has_kicking_team() or ctx.match.penalized:
            return
        roster = sum(1 << pid for pid in range(1, min(5, game.players_per_team)+1)
                     if game.is_active_player(ctx.team_id, pid))
        taker, keeper = participants(roster, team.goalkeeper)
        own = game.kicking_team == ctx.team_id
        if ctx.player_id != (taker if own else keeper):
            return
        key = (ctx.team_id, ctx.player_id, game.kicking_team, shooting.penalty_shot,
               game.state, ctx.match.localization_generation)
        if key != self.shot_key:
            self.shot_key = key
            self.shot_odom = (self.odometry.revision, odom)
            self.reset()
            self.capture_floor = ctx.now
        revision, origin = self.shot_odom
        if revision != self.odometry.revision:
            ctx.set("match", replace(ctx.match, localization_valid=False))
            return
        start_x = field.length*.5 - field.penaltyAreaLength if own else -field.length*.5
        x, y, theta = compose((start_x, 0., 0.), relative(origin, odom))
        ctx.self_pose = Pose2D(x=x, y=y, theta=math.remainder(theta, math.tau))
        ctx.set("match", replace(ctx.match, localization_valid=True))

    def _update_odometry(self, ctx):
        # ROS snapshots share the immutable packet objects of a 300-entry
        # rolling history. Consume only the new suffix; a replaced/overflowed
        # history still goes through the timeline's full validation.
        packets = ctx.get("reference.odometry", ())
        start = len(packets)
        while start and packets[start - 1] is not self._last_odom_packet:
            start -= 1
        for packet in packets[start:]:
            if bool(packet.get("simulation", False)) != self.simulation:
                continue
            if self.simulation and packet["stamp_ns"] / 1e9 > ctx.now:
                # A rewound /clock can precede the first new odometry packet.
                # Do not seed the new timeline from the old simulation epoch.
                continue
            self._last_odom_packet = packet
            revision = self.odometry.revision
            self.odometry.add(packet)
            if self.odometry.revision != revision:
                self.reset()
                self.capture_floor = packet["stamp_ns"] / 1e9

    def _queue_exposures(self, frames, now):
        # The ring returns the identical tuple until the next publication.
        # Still retry pending odometry below, and revisit future exposures
        # when the camera runs slightly ahead of the decision clock.
        if frames is self._queued_history:
            return
        known = {frame["stamp"] for frame in self.pending}
        future = False
        added = False
        for frame in frames:
            stamp = frame["stamp"]
            if stamp > now:
                future = True
            elif self.last_capture < stamp and stamp >= self.capture_floor and stamp not in known:
                if "_received_monotonic" not in frame:
                    frame = dict(frame, _received_monotonic=now if self.simulation else time.monotonic())
                self.pending.append(frame)
                known.add(stamp)
                added = True
        if added:
            self.pending.sort(key=lambda f: f["stamp"])
            del self.pending[:-8]
        self._queued_history = frames if isinstance(frames, tuple) and not future else None

    def update(self, ctx):
        if self.ball_filter is None:
            # An absent native library is a startup error; do not substitute
            # the Demo filter while advertising reference perception.
            self.ball_filter = self.filter_factory()
        ctx.ball, ctx.obstacles = BallState(reference_usable=False), []
        ctx.set("reference.active", False)
        ctx.set("reference.tracks", [])
        ctx.set("reference.flight_sample", None)
        ctx.set("reference.contact_look", None)
        ctx.set("reference.odom_ball", None)
        ctx.set("reference.robots", ())
        ctx.set("reference.tactical_opponents", ())
        ctx.set("reference.visual_tracker", self.visual)
        if ctx.now < self.last_now:
            self.odometry = OdometryTimeline()
            self.alignment = PoseAlignment()
            self._last_odom_packet = None
            self.reset()
        self.last_now = ctx.now
        if self.simulation and ctx.get("reference.studio_detections", False):
            since_ns = ctx.get("studio.players_since_ns")
            if since_ns != self.players_since_ns:
                self.players_since_ns = since_ns
                self.raw_robots.clear()
                self.visual.tracks = [track for track in self.visual.tracks if track.post]
                # Re-read unconsumed exposures from the filtered camera ring.
                # An image waiting for its paired pose may still contain players.
                self.pending.clear()
                self._queued_history = None
        self._update_odometry(ctx)
        status = ctx.get("reference.status", {})
        # State-dependent covariance/contact handling requires a fresh status
        # from the same motion runtime, as in RobotClient::motionConnected.
        receipt = status.get("_received_monotonic")
        status_fresh = (
            (
                receipt is not None
                and 0.0 <= (ctx.now if self.simulation else time.monotonic()) - receipt < 0.5
                and status.get("runtime_id") == self.odometry.key[0]
                and -0.1 <= ctx.now - status.get("stamp_ns", 0) / 1e9 <= 0.5
            )
            if self.odometry.key
            else False
        )
        if not status_fresh:
            status = {}
        state = status.get("state", "").split(":", 1)[0]
        if state != "stand":
            self.standing_since = None
        elif self.standing_since is None:
            self.standing_since = status.get("stamp_ns", round(ctx.now * 1e9)) / 1e9
        recovering = status.get("recovery_needed") or status.get("recovery_running")
        if ctx.match.repositioned:
            self.alignment = PoseAlignment()
        if ctx.match.repositioned or recovering or not self.odometry.samples:
            self.reset()
            self.capture_floor = ctx.now
            ctx.set("reference.ball_misses", 0)
            reason = "recovery" if recovering else "no_valid_odometry"
            ctx.set("reference.ball_tracking", "repositioned" if ctx.match.repositioned else reason)
            return
        ctx.set("reference.ball_misses", self.visibility.missed)
        latest_time, odom = self.odometry.samples[-1]
        odom_fresh = -1e-6 <= ctx.now - latest_time <= (SIM_BALL_ODOMETRY_MAX_AGE_S if self.simulation else ODOM_MAX_AGE)
        if odom_fresh:
            self._shootout_pose(ctx, odom)
        if not odom_fresh or ctx.self_pose is None:
            ctx.set("reference.ball_tracking", "odometry_age" if not odom_fresh else "no_pose")
            return
        ctx.set("reference.odom_stamp", latest_time)
        if self.shot_key is not None:
            ctx.set("localization.quality", "placement")
        elif (not self.simulation and ctx.match.localization_valid
              and "localization.estimate" in ctx.registered_keys):
            quality = self.alignment.apply(ctx, self.odometry.key, odom, latest_time)
            ctx.set("localization.quality", quality)
            if quality == "jump" and self.alignment.jump_at == ctx.now:
                self.reset()
                self.capture_floor = ctx.now
                ctx.set("reference.visual_tracker", self.visual)
        ctx.set("reference.active", True)
        pose = (ctx.self_pose.x, ctx.self_pose.y, ctx.self_pose.theta)
        studio = self.simulation and ctx.get("reference.studio_detections", False)
        # Keep a fixed tracking frame even across missing pose packets. Only
        # MotionCore needs the runner's original odometry for its kick reference.
        motion_to_field = compose(pose, relative(odom, (0., 0., 0.)))
        tracking_pose = pose if studio else odom
        odom_to_field = (0., 0., 0.) if studio else motion_to_field
        bounds = None
        if ctx.match.localization_valid and ctx.field is not None:
            dimensions = (ctx.field.length, ctx.field.width)
            if all(math.isfinite(d) and d > 0. for d in dimensions):
                bounds = (dimensions[0] / 2, dimensions[1] / 2)
        if self.coverage.cells and (ctx.match.ball_replaced or not bounds):
            self.coverage = SearchCoverage()
        frames = ctx.get("reference.frames", ())
        ctx.set("reference.capture_stamp", self.last_capture)
        ctx.set("reference.aligned_stamp", self.aligned_stamp)
        self._queue_exposures(frames, ctx.now)
        own = ctx.game.get_team_state(ctx.team_id) if ctx.game else None
        other = (
            next((t for t in ctx.game.teams if t.team_number != ctx.team_id), None)
            if ctx.game
            else None
        )
        own_colors = (own.field_player_colour, own.goalkeeper_colour) if own else ()
        other_colors = (
            (other.field_player_colour, other.goalkeeper_colour) if other else ()
        )
        if studio:
            own_colors, other_colors = studio_shirt_colors(own_colors, other_colors)
        self.visual.set_teams(own_colors, other_colors)
        waiting_for_pose = False
        for frame in list(self.pending):
            stamp = frame["stamp"]
            if ctx.now - stamp > 1.0:
                self.last_result = "frame_age"
                self.pending.remove(frame)
                self.last_capture = max(self.last_capture, stamp)
                continue
            paired_pose = _studio_capture_pose(ctx, frame) if studio else None
            if (studio and paired_pose is None and "stamp_ns" in frame
                    and ctx.now - frame["_received_monotonic"] < _STUDIO_POSE_WAIT_S):
                waiting_for_pose = True
                break
            capture_odom = paired_pose
            if capture_odom is None:
                capture_odom = self.odometry.at(stamp)
                if studio and capture_odom is not None:
                    capture_odom = compose(motion_to_field, capture_odom)
            if (
                capture_odom is None
                and latest_time < stamp
                and (ctx.now if self.simulation else time.monotonic()) - frame["_received_monotonic"] <= 0.05
            ):
                break
            self.pending.remove(frame)
            self.last_capture = stamp
            ctx.set("reference.capture_stamp", stamp)
            if studio:
                ctx.set("reference.studio_pose_stamp_ns", frame["stamp_ns"] if paired_pose is not None else None)
            visual_odom = capture_odom
            if visual_odom is None:
                visual_odom = self.odometry.at(stamp, limit=0.085)
                if studio and visual_odom is not None:
                    visual_odom = compose(motion_to_field, visual_odom)
            if studio:
                frame = dict(frame, objects=[
                    _studio_object(obj, own_colors, other_colors) for obj in frame["objects"]
                ])
            if visual_odom is not None:
                self.aligned_stamp = stamp
                ctx.set("reference.aligned_stamp", stamp)
                # Keep the latest exposure separately from smoothed team tracks.
                self.raw_robots = [
                    (compose(visual_odom, (*o["position"], 0.)), stamp, o)
                    for o in frame["objects"]
                    if o["label"] in ("Robot", "Opponent", "FallenRobot")
                ]
            self.detected = False
            if capture_odom is not None:
                head = self.odometry.head_at(stamp)
                candidate, covariance, rejection = _select_ball(
                    frame["objects"], head, ctx.camera, compose(odom_to_field, capture_odom),
                    bounds, self.standing_since is not None and stamp >= self.standing_since,
                    studio=studio)
            for obj in frame["objects"]:
                if obj["label"] == "Ball":
                    if capture_odom is None or obj is not candidate:
                        continue
                    accepted = self.ball_filter.observe(
                        obj["position"],
                        covariance,
                        stamp,
                        capture_odom,
                        feet=self.odometry.feet_at(stamp),
                        guessed=obj["confidence"] < 60.0,
                        kicking=(
                            state in ("pass", "shoot")
                            or (
                                self.simulation
                                and bool(status.get("visual_active"))
                                and status.get("policy") in ("pass", "shoot")
                            )
                        ),
                    )
                    exact = _studio_truth(studio, obj)
                    if accepted or exact:
                        at_capture = self.ball_filter.estimate(stamp, capture_odom)
                        if not accepted and at_capture.get("reason") != "percept_consistency":
                            continue
                        self.last_detection = obj
                        self.detected = True
                        observed = compose(capture_odom, (*obj["position"], 0.))
                        # The filter needs several observations to bootstrap.
                        # Never attach the previous track's speed to a new sighting.
                        vx, vy = at_capture["velocity"] if accepted else (0., 0.)
                        self.studio_covariance = covariance if exact else None
                        c, s = math.cos(capture_odom[2]), math.sin(capture_odom[2])
                        self.flight_sample = (observed, (c*vx-s*vy, s*vx+c*vy), stamp)
            if visual_odom is not None:
                bodies = ((o, shirt(o.get("color", ""), own_colors, other_colors))
                          for o in frame["objects"] if o["label"] in ("Robot", "Opponent", "FallenRobot", "Goalpost"))
                size = (ctx.camera.width, ctx.camera.height) if ctx.camera and not self.simulation else None
                self.visual.observe_frame(bodies, stamp, ctx.now, visual_odom, image_size=size)
            if capture_odom is not None:
                self.visual.finish_exposure(stamp, ctx.now, capture_odom, head, ctx.camera)
                if (bounds and candidate is None and not self.simulation and ctx.now - stamp <= .22
                        and stamp - self.coverage.last >= .10 and head and ctx.camera
                        and ctx.get("localization.quality") in ("normal", "good")
                        and ctx.game and ctx.game.state == GameState.PLAYING and not ctx.game.is_stopped()):
                    bodies = ((*compose(odom_to_field, (*t.odom, 0.))[:2], t.radius)
                              for t in self.visual.tracks if 0. <= stamp - t.stamp <= .30)
                    self.coverage.observe(bounds, compose(odom_to_field, capture_odom), head,
                                          ctx.camera, bodies, stamp)
            if capture_odom is None:
                self.last_result = "odometry_not_matched"
                continue
            if self.detected:
                self.last_result = "accepted"
                self.visibility.observe(True, False)
            elif candidate is None:
                self.last_result = rejection
                contacts = getattr(self.ball_filter, "contacts", None)
                count = contacts() if contacts else 0
                feet = self.odometry.feet_at(stamp)
                self.ball_filter.miss(stamp, capture_odom, feet=feet)
                if contacts and contacts() > count:
                    self.contact_at = stamp
                if ctx.now - stamp <= 0.23 and (ctx.camera is not None or not self.simulation):
                    if head is not None:
                        predicted = self.ball_filter.estimate(stamp, capture_odom)
                        expected = predicted["valid"] and _ball_in_head_view(
                            predicted["position"], head, ctx.camera, simulation=self.simulation, feet=feet)
                        self.visibility.observe(False, expected)
            else:
                self.last_result = "filter_rejected"
        ctx.set("reference.ball_misses", self.visibility.missed)
        estimate = self.ball_filter.estimate(ctx.now, tracking_pose)
        if studio and self.studio_covariance is not None and self.flight_sample:
            # Use one exposure for the head, decision and motion. During an
            # actual miss keep the native contact forecast if it saw this ball.
            position, velocity, seen = self.flight_sample
            age = ctx.now - seen
            if not estimate["valid"] or estimate["seen"] < seen or (self.detected and age <= .23):
                x, y, vx, vy = propagate_ball(*position[:2], *velocity, age, self.roll_deceleration)
                c, s = math.cos(pose[2]), math.sin(pose[2])
                estimate = dict(estimate, valid=0. <= age <= 1., seen=seen, stamp=ctx.now,
                                position=relative(pose, (x, y, 0.))[:2],
                                velocity=(c*vx+s*vy, c*vy-s*vx), covariance=self.studio_covariance)
        result = self.last_result
        if result == "filter_rejected":
            result = estimate.get("reason", result)
        if waiting_for_pose:
            result = "waiting_for_studio_pose"
        elif self.pending:
            result = "waiting_for_odometry"
        elif not frames or ctx.now - frames[-1]["stamp"] > 1.0:
            result = "no_fresh_frame"
        ctx.set("reference.search_coverage", self.coverage.cells)
        ctx.set("reference.ball_tracking", result)
        self._publish_ball(ctx, estimate, pose, odom, latest_time, odom_to_field, bounds)
        tactical_only = ctx.get("studio.tactical_only", False)
        tactical = []
        ctx.set("reference.robots", () if tactical_only else tuple(
            TacticalObstacle(*compose(odom_to_field, position)[:2],
                age=ctx.now-stamp, color=obj.get("color", ""), label=obj["label"],
                confidence=obj["confidence"])
            for position, stamp, obj in self.raw_robots))
        tracks = []
        c, sn = math.cos(odom_to_field[2]), math.sin(odom_to_field[2])
        for track, (x, y) in self.visual.field_tracks(ctx.now, tracking_pose, pose):
            vx, vy = track.velocity
            body = TacticalObstacle(
                x,
                y,
                track.radius,
                ctx.now - track.stamp,
                track.color,
                (
                    "Goalpost"
                    if track.post
                    else "FallenRobot" if track.fallen > 0.52 else "Robot"
                ),
                track.teammate,
                track.sightings,
                track.fallen > 0.52,
                track.post,
                track.track_id,
                track.confidence,
                velocity=(c * vx - sn * vy, sn * vx + c * vy),
                expected_misses=track.expected_misses,
                partial=track.source == "partial",
                span=((c*track.span[0] - sn*track.span[1], sn*track.span[0] + c*track.span[1])
                      if track.fallen > .52 and track.span else None),
            )
            if tactical_only and not track.post:
                if (0. <= body.age <= .25 and body.sightings >= 3 and body.confidence >= 60.
                        and not body.partial and not body.fallen and not body.expected_misses
                        and shirt(body.color, own_colors, other_colors) == Shirt_opponent):
                    tactical.append(body)
                continue
            tracks.append(body)
            fallen = track.fallen > .52
            if 0.0 <= ctx.now - track.stamp <= avoidance_age(fallen):
                ctx.obstacles.append(
                    Obstacle(
                        x,
                        y,
                        track.radius + body_padding(track.radius, fallen or track.source == "partial"),
                        track.stamp,
                    )
                )
        ctx.set("reference.tactical_opponents", tuple(tactical))
        ctx.set("reference.tracks", tracks)
        ctx.set("reference.visual_tracker", self.visual)

    def _publish_ball(self, ctx, estimate, pose, odom, latest_time, odom_to_field, bounds):
        # A leg contact in one filter hypothesis does not prove a launch.
        # Use the last actual pre-contact sighting only for a short head scan.
        if (self.flight_sample and not self.detected
                and 0. <= ctx.now - self.contact_at < .38):
            position, _, stamp = self.flight_sample
            if (0. <= self.contact_at - stamp <= .23
                    and math.dist(position[:2], odom[:2]) < .95):
                sx, sy, _ = compose(odom_to_field, position)
                if not _outside_field(bounds, sx, sy):
                    ctx.set("reference.contact_look", (sx, sy))
        if not estimate["valid"]:
            return
        x, y = estimate["position"]
        fx, fy, _ = compose(pose, (x, y, 0.0))
        if _outside_field(bounds, fx, fy):
            # Leave the default unknown ball. Do not inject a synthetic
            # boundary observation or reset a track on a localization jump.
            ctx.set("reference.ball_tracking", "estimate_outside_field")
            return
        if self.flight_sample is not None:
            position, velocity, stamp = self.flight_sample
            sx, sy, _ = compose(odom_to_field, position)
            c, s = math.cos(odom_to_field[2]), math.sin(odom_to_field[2])
            vx, vy = velocity
            if 0. <= ctx.now - stamp <= 1. and not _outside_field(bounds, sx, sy):
                ctx.set("reference.flight_sample", FlightSample(
                    Point(sx, sy), Point(c*vx-s*vy, s*vx+c*vy), stamp))
                ctx.set("reference.odom_ball", position[:2])
        vx, vy = estimate["velocity"]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        fvx, fvy = c * vx - s * vy, s * vx + c * vy
        age = ctx.now - estimate["seen"]
        usable = 0.0 <= age <= 1.0 and 0.0 <= ctx.now - estimate["stamp"] <= 0.30
        # Match the team-radio outlier boundary. Preserve a live incoming
        # shot for interception, but don't pursue its stale extrapolation.
        variance = max(estimate["covariance"][0], estimate["covariance"][3])
        uncertain = (not self.simulation and age > .23 and variance > .40**2
                     and math.hypot(x, y) > 2. and x*vx + y*vy >= 0.)
        if uncertain or (age > .15 and math.hypot(vx, vy) > 8.):
            # is_known also drives owner election, support and radio. Leave
            # the frame's default unknown state, without resetting the filter.
            ctx.set("reference.ball_tracking", "uncertain_prediction" if uncertain else "stale_fast_prediction")
            ctx.set("reference.flight_sample", None)
            ctx.set("reference.odom_ball", None)
            return
        end_x, end_y, scale = _rolling_prediction(
            bounds, fx, fy, fvx, fvy, x*vx + y*vy >= 0., self.roll_deceleration
        )
        ctx.ball = BallState(
            is_known=0.0 <= age <= 3.0,
            rel_x=x,
            rel_y=y,
            field_x=fx,
            field_y=fy,
            vel_x=fvx,
            vel_y=fvy,
            end_field_x=end_x,
            end_field_y=end_y,
            reference_approach_scale=scale,
            position_variance=variance,
            confidence=(self.last_detection or {}).get("confidence", 0.0) * 0.01,
            last_seen_time=estimate["seen"],
            age=age,
            is_currently_detected=self.detected and 0. <= age <= .23,
            reference_usable=usable,
            reference_estimate_stamp=estimate["stamp"],
            reference_seen_stamp=estimate["seen"],
            reference_odometry=dict(runtime_id=self.odometry.key[0],
                                    localization_generation=self.odometry.key[1],
                                    stamp_ns=round(latest_time * 1e9), pose=odom),
        )
