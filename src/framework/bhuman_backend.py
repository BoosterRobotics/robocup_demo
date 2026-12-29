"""K1 motion client for the reference wire protocol. Vision, navigation and tactics run in Python. Only the
hardware runner publishes joints and factory RPCs. Recovery from factory Damping/Stand requires a live
strategy and referee permission.
"""
from __future__ import annotations

import json
import math
import threading
import time
import uuid
from concurrent.futures import Future
from dataclasses import dataclass

from ..param import (SIM_BALL_ODOMETRY_MAX_AGE_S, VISUAL_KICK_POWER_SCALE, VISUAL_SHOT_MIN_POWER,
                     VISUAL_SHOT_METERS_PER_POWER, VISUAL_PASS_METERS_PER_POWER)
from .context.domains.referee.state import supports_game_controller_version
from .context.domains.referee.link import STALE_NS, controller_status


def bhuman_kick_command(sdk_power: float) -> tuple[float, bool]:
    """Convert SDK kick power to the target ball speed in m/s."""
    if not math.isfinite(sdk_power) or sdk_power < 0:
        raise ValueError('kick power must be finite and nonnegative')
    nominal = sdk_power / VISUAL_KICK_POWER_SCALE
    strong = nominal >= VISUAL_SHOT_MIN_POWER
    distance = nominal * (VISUAL_SHOT_METERS_PER_POWER if strong else VISUAL_PASS_METERS_PER_POWER)
    return max(0.5, min(3.4, math.sqrt(2.0 * 0.30 * distance))), strong


def _approach_fields(approach, supports_tangent):
    """Translate guarded steps without ever exposing an unguarded escape."""
    fields = dict(controlled_approach=True, intercept_seconds=0.)
    if approach.kind == "separate":
        if not supports_tangent:
            return dict(fields, avoidance_side=2)
        fields["avoidance_side"] = 1 if approach.waypoint_y > 0. else -1
        fields["approach_constraint"] = dict(vars(approach), kind="upright")
    elif approach.kind == "upright" and not supports_tangent:
        # Legacy runners still support the standard signed detour.
        return {}
    else:
        fields["approach_constraint"] = vars(approach)
    return fields


GETUP_ATTEMPTS = 2


@dataclass(frozen=True)
class _FallState:
    is_normal: bool
    is_falling: bool = False
    is_getting_up: bool = False
    has_fallen: bool = False
    recoverable: bool = False


class _GetUpHandle:
    def __init__(self, backend):
        self.backend = backend
        self.started = backend._seconds()
        self.last_send = self.last_progress = self.started
        self.phase = None
        self.key = backend._key
        self.completion = backend._status.get('recovery_completed_stamp_ns', 0)
        self.request_id = uuid.uuid4().hex
        self.error = None
        self.completed = False

    def done(self):
        with self.backend._lock:
            if self.completed or self.error is not None:
                return True
            status = self.backend._fresh_status()
            completed = bool(status and self.backend._key[0] == self.key[0]
                             and status.get('recovery_completed_stamp_ns', 0) > self.completion
                             and self.backend._owns(body=True)
                             and status.get('ready') and not status.get('recovery_needed')
                             and not status.get('recovery_running')
                             and (status.get('recovery_request_id') == self.request_id
                                  or ('recovery_request_id' not in status and not self.backend._simulation)))
            # The reference service renews its lease after settling. Consume
            # that completion before treating a changed lease as interruption.
            if completed:
                self.completed = True
                return True
            # The runner clears fall_detected only after accepting this request.
            # A status received before that ACK must not fail an in-flight get-up.
            pending_fall = bool(status and status.get('fault') == 'fall_detected'
                                and status.get('recovery_phase') == 'fallen'
                                and status.get('recovery_needed')
                                and self.backend._owns(body=True, recovery=True))
            now = self.backend._seconds()
            if status and self.backend._key == self.key:
                phase = (status.get('recovery_phase'), status.get('recovery_attempts', 0))
                if phase != self.phase:
                    self.phase, self.last_progress = phase, now
            if (status and self.backend._key == self.key and self.backend._owns(body=True, recovery=True)
                    and status.get('recovery_needed') and not status.get('recovery_running')
                    and self.backend._recovery_allowed and now < self.backend._permission_until
                    and now - self.last_send >= 0.3):
                self.backend._send(2008, dict(max_attempts=GETUP_ATTEMPTS), request_id=self.request_id)
                self.last_send = now
            if (self.backend._closed or self.backend._key != self.key or
                    now - self.last_progress > 40 or
                    (status and status.get('fault') and not pending_fall)):
                self.error = RuntimeError('B-Human recovery failed, lost its lease, or timed out')
                return True
            return False

    @property
    def status(self):
        return 'SUCCEEDED' if self.done() and self.error is None else 'FAILED' if self.error else 'RUNNING'


class BHumanBackend:
    """Expose the RobotBackend interface through the runtime ROS node."""

    def __init__(self, *, node, logger=None, robot_name=None, simulation=False):
        if node is None or bool(robot_name) != bool(simulation):
            raise ValueError('B-Human requires a ROS node; simulation needs a robot namespace, real K1 needs an empty namespace')
        if simulation and node.get_namespace().strip('/') != robot_name.strip('/'):
            raise ValueError('B-Human node namespace must match the simulated robot')
        if simulation and not node.get_parameter('use_sim_time').value:
            raise ValueError('B-Human simulation requires use_sim_time=true')
        self._simulation = bool(simulation)
        self._last_clock_ns = None
        prefix = '' if simulation else '/'
        from booster_msgs.msg import RpcReqMsg, RpcRespMsg
        from brain.msg import Kick
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from rclpy.qos import QoSProfile, ReliabilityPolicy

        self._node = node
        self._request_type, self._kick_type = RpcReqMsg, Kick
        self._lock = threading.RLock()
        self._session = uuid.uuid4().hex
        self._key = ('', '')
        self._status = {}
        self._pass_token = 0
        self._received = 0.0
        self._odom = None
        self._odom_stamp_ns = -1
        self._closed = False
        self._sequence = self._revocations = self._game_revocations = 0
        self._referee = None
        self._last_heartbeat = None
        self._pulse_stop = threading.Event()
        self._pulse_thread = None
        self._paired_ball = None
        self._goal = (0., 0.)
        self._kick_intercept_seconds = 0.
        self._controlled_approach = True
        self._duel_path = ""
        self._recovery_allowed = False
        self._permission_until = 0.0
        self._context_until = 0.0
        self._movement_allowed = False
        self._pending_visual = None
        self._visual_start_id = None
        self._want_visual = False
        self._ball = None
        self._direction, self._power, self._strong = 0.0, 0.5, False
        self._just_hit, self._avoidance_side, self._approach, self._arm_mask = False, 0, None, 0
        self._subscriptions, self._publishers = [], []
        self._timer = None
        self._mode_future = None
        self._mode_started = 0.
        group = MutuallyExclusiveCallbackGroup()
        try:
            self._request = node.create_publisher(RpcReqMsg, prefix + 'bhuman_motion/request', 10)
            self._publishers.append(self._request)
            self._heartbeat = node.create_publisher(RpcReqMsg, prefix + 'bhuman_motion/heartbeat', 32)
            self._publishers.append(self._heartbeat)
            self._aux = node.create_publisher(RpcReqMsg, prefix + 'bhuman_motion/ball_observation', 10)
            self._publishers.append(self._aux)
            self._kick = node.create_publisher(Kick, prefix + 'kick_ball', 10)
            self._publishers.append(self._kick)
            # Sim status is a full snapshot at 10 Hz. Backlogged snapshots
            # can expire before the strategy learns the runner's current lease.
            self._subscriptions.append(node.create_subscription(
                RpcRespMsg, prefix + 'bhuman_motion/status', self._on_status,
                1, callback_group=group))
            self._subscriptions.append(node.create_subscription(
                RpcRespMsg, prefix + 'bhuman_motion/odometry', self._on_odometry,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), callback_group=group))
            self._timer = node.create_timer(0.1, self._tick, callback_group=MutuallyExclusiveCallbackGroup())
            if not simulation:
                self._pulse_thread = threading.Thread(target=self._monitor_timer, daemon=True,
                                                      name="k1_heartbeat")
                self._pulse_thread.start()
        except Exception:
            self._closed = True
            for sub in self._subscriptions:
                node.destroy_subscription(sub)
            for pub in self._publishers:
                node.destroy_publisher(pub)
            raise

    def _now_ns(self):
        if not self._simulation:
            return time.time_ns()
        # ROS callbacks and the strategy can read the clock concurrently. Compare
        # samples in acquisition order, including when a scene really rewinds.
        with self._lock:
            now = self._node.get_clock().now().nanoseconds
            if self._last_clock_ns is not None and now < self._last_clock_ns:
                self._finish_mode(RuntimeError('Simulation clock reset during mode switch'))
                self._status, self._key, self._odom = {}, ('', ''), None
                self._odom_stamp_ns = -1
                self._visual_start_id = None
                self._pending_visual = self._ball = None
                self._want_visual = self._recovery_allowed = False
                self._permission_until = 0.
                self._game_revocations = self._revocations = 0
                self._referee = self._last_heartbeat = None
                self._context_until = 0.
            self._last_clock_ns = now
            return now

    def _seconds(self):
        return self._now_ns()*1e-9 if self._simulation else time.monotonic()

    def _decode(self, message, protocol):
        data = json.loads(message.body)
        age = (self._now_ns() - data['stamp_ns']) * 1e-9
        if bool(data.get('simulation', False)) != self._simulation or data['protocol'] != protocol or not -0.1 <= age <= 0.5:
            return None
        return data

    @property
    def control_key(self):
        with self._lock:
            return self._key if self._fresh_status() else ("", "")

    @property
    def localization_key(self):
        with self._lock:
            status = self._fresh_status()
            return ((status['runtime_id'], status.get('localization_generation', 0))
                    if status else None)

    def _fresh_status(self):
        if self._closed or self._seconds() - self._received > 0.5:
            return {}
        # Also expire a cached message if its sender timestamp is old.
        age = (self._now_ns() - self._status.get('stamp_ns', 0)) * 1e-9
        return self._status if -0.1 <= age <= 0.5 else {}

    def _owns(self, *, body=False, recovery=False):
        s = self._fresh_status()
        return bool(s and s.get('owner_session') == self._session and s.get('lease')
                    and s.get('owner') in (('strategy',) if body else ('strategy', 'localization'))
                    and s.get('owns_control') and s.get('robot_mode') == 3
                    and not s.get('stand_only', False)
                    and s.get('mode_fresh') and s.get('sensor_fresh') and not s.get('sensor_hold')
                    and (not s.get('fault') or
                         (recovery and s.get('fault') == 'fall_detected'
                          and s.get('recovery_needed') and s.get('recovery_phase') == 'fallen')))

    def _on_status(self, message):
        try:
            data = self._decode(message, 2)
            if not data or data.get('backend') != 'bhuman':
                return
            key = (data['runtime_id'], data['lease'] if data['owner_session'] == self._session else '')
            with self._lock:
                if data['stamp_ns'] <= self._status.get('stamp_ns', 0):
                    return
                if key != self._key:
                    if key[0] != self._key[0]:
                        self._odom = None
                        self._odom_stamp_ns = -1
                        self._context_until = 0.
                    self._key = key
                    self._visual_start_id = None
                    self._pending_visual = None
                    self._want_visual = False
                    self._recovery_allowed = False
                    self._permission_until = 0.0
                    self._revocations = self._game_revocations = 0
                    self._ball = self._paired_ball = self._referee = None
                    self._pass_token = 0
                    self._just_hit, self._avoidance_side, self._approach, self._arm_mask = False, 0, None, 0
                    self._goal = (0., 0.)
                    self._kick_intercept_seconds = 0.
                    self._direction, self._power, self._strong = 0., 0.5, False
                    self._movement_allowed = False
                # An in-flight visual pair cannot survive a sensor hold, even
                # if the lease remains valid when fresh feedback resumes.
                if data.get('sensor_hold'):
                    self._want_visual = self._movement_allowed = False
                    self._visual_start_id = self._pending_visual = None
                    self._ball = self._paired_ball = self._approach = None
                    self._arm_mask = self._pass_token = self._avoidance_side = 0
                    self._just_hit = False
                    self._kick_intercept_seconds = 0.
                self._status, self._received = data, self._seconds()
                self._service_mode()
                if self._pending_visual:
                    request_id, start, _ = self._pending_visual
                    if data.get('visual_command_id') == request_id and data.get('visual_active') == start:
                        self._pending_visual = None
        except (ValueError, KeyError, TypeError, AttributeError):
            return

    def _on_odometry(self, message):
        try:
            data = self._decode(message, 1)
            pose = data['pose'] if data else []
            if len(pose) != 3 or not all(math.isfinite(v) for v in pose):
                return
            with self._lock:
                if data['runtime_id'] != self._key[0]:
                    return
                if data['stamp_ns'] <= self._odom_stamp_ns:
                    return
                self._odom_stamp_ns = data['stamp_ns']
                if data.get('odometry_valid', True) is not True:
                    self._odom = self._ball = None
                    return
                if self._odom is None or data['stamp_ns'] > self._odom['stamp_ns']:
                    self._odom = data
        except (ValueError, TypeError, KeyError, AttributeError):
            return

    def _send(self, api, body, *, request_id=None, publisher=None):
        msg = self._request_type()
        msg.uuid = request_id or uuid.uuid4().hex
        msg.header = json.dumps(dict(api_id=api, session=self._session,
                                     lease=self._key[1], sent_at_ns=self._now_ns()), allow_nan=False)
        msg.body = json.dumps(body, allow_nan=False)
        (publisher or self._request).publish(msg)

    def set_recovery_allowed(self, allowed):
        with self._lock:
            self._set_permission(bool(allowed))
            self._permission_until = self._seconds() + 0.3 if allowed else 0.0

    def _set_permission(self, allowed):
        if self._recovery_allowed and not allowed:
            self._revocations += 1
        self._recovery_allowed = allowed

    def _monitor_timer(self):
        # The ROS timer can be starved by camera/decision callbacks. Only
        # cover a late timer within the original status and frame lifetimes.
        while not self._pulse_stop.wait(.04):
            self._cover_late_timer()

    def _cover_late_timer(self):
        with self._lock:
            now = self._seconds()
            if (self._closed or self._last_heartbeat is None or
                    now - self._last_heartbeat < .13 or now >= self._context_until
                    or now - self._received > .25 or not self._owns(body=True)
                    or self._now_ns() - self._status['stamp_ns'] > 250_000_000):
                return
            self._tick(heartbeat_only=True)

    def _tick(self, *, heartbeat_only=False):
        with self._lock:
            if self._closed:
                return
            if self._seconds() >= self._permission_until:
                self._set_permission(False)
            if not heartbeat_only:
                self._service_mode()
            self._sequence += 1
            now = self._seconds()
            body = dict(heartbeat_seq=self._sequence, recovery_allowed=self._recovery_allowed,
                        getup_attempts=GETUP_ATTEMPTS if self._recovery_allowed else 0,
                        game_revocations=self._game_revocations, recovery_revocations=self._revocations,
                        send_interval_ms=0. if self._last_heartbeat is None else (now-self._last_heartbeat)*1000.)
            self._last_heartbeat = now
            if self._referee and now < self._context_until:
                context, arrival_ns, _ = self._referee
                age = (self._now_ns() if self._simulation else time.monotonic_ns()) - arrival_ns
                if 0 <= age < STALE_NS:
                    if self._simulation:
                        body['sim_penalized'] = context['penalized']
                        body['sim_reentry_allowed'] = self._movement_allowed and context['allowed']
                        body['sim_match_recovery'] = bool(context['allowed'] and not context['penalized']
                                                          and self._recovery_allowed)
                    else:
                        body['penalty_reentry'] = context
            if self._simulation:
                body['walk_requested'] = bool(self._mode_future and not self._mode_future.done())
            elif self._key[0]:
                # Register the live decision loop for a new Walk entry.
                # Factory get-up also needs the separate recovery/GC grant.
                active = self._seconds() < self._context_until
                body['walk_resume'] = dict(runtime_id=self._key[0], stand_allowed=active,
                                           movement_allowed=active and self._movement_allowed)
            self._send(0, body,
                       publisher=self._heartbeat)
            if not heartbeat_only:
                self._service_visual()

    def update_context(self, ctx):
        """Store the estimate and image timestamp. Repeated detections must not refresh the observation."""
        with self._lock:
            self._context_until = self._seconds() + 0.3
            game, match = getattr(ctx, 'game', None), getattr(ctx, 'match', None)
            health = ctx.get("perception.health") if hasattr(ctx, "get") else None
            controller = ctx.get("referee.game_controller") if hasattr(ctx, "get") else None
            permitted = (self._simulation or controller is None or
                         controller_status(controller, time.monotonic_ns()) not in ("offline", "resync"))
            # A fallen robot intentionally has no usable perception. Do not
            # deadlock the separate GC-authorized get-up path on fresh images.
            recovering = health and ctx.get("reference.ball_tracking") == "recovery"
            self._movement_allowed = bool(
                permitted and (recovering or not health or not health.hold)
                and game is not None and match is not None and not match.penalized
                and game.allows_body_motion()
                and not game.is_substitute(ctx.team_id, ctx.player_id))
            previous = self._referee
            old = previous[0] if previous else None
            self._referee = None
            arrival = getattr(game, 'arrival_ns', 0)
            if (arrival and match is not None and self._key[0] and supports_game_controller_version(game.version)
                    and 0 < ctx.player_id <= game.players_per_team
                    and game.get_player_state(ctx.team_id, ctx.player_id) is not None):
                in_match = (game.state.name != 'FINISHED' and not game.is_timeout()
                            and not game.is_substitute(ctx.team_id, ctx.player_id))
                context = dict(runtime_id=self._key[0], context_lease=self._key[1],
                               gc_stamp_ns=game.received_wall_ns, penalized=bool(match.penalized),
                               playing=game.state.name == 'PLAYING',
                               allowed=permitted and in_match and not game.is_stopped(),
                               stop_play=in_match and (not permitted or game.is_stopped()),
                               localized=bool(match.localization_valid))
                self._referee = context, arrival, game.motion_revocations
            if previous and self._referee and self._referee[2] > previous[2]:
                self._game_revocations += self._referee[2] - previous[2]
            elif old and (not self._referee or (old['allowed'] and not self._referee[0]['allowed'])
                        or (not old['penalized'] and self._referee[0]['penalized'])):
                self._game_revocations += 1
            self._controlled_approach = bool(game and (getattr(game, 'has_kicking_team', lambda: False)()
                                             or getattr(game, 'is_set_play_active', lambda: False)()
                                             or getattr(game, 'is_penalty_shootout', lambda: False)()))
            self._ball = None
            ball, pose = ctx.ball, ctx.self_pose
            if ball is None or not ball.is_known or pose is None:
                return
            if getattr(ball, 'reference_usable', None) is not None:
                if not ball.reference_usable:
                    return
                seen_ns = round(ball.reference_seen_stamp * 1e9)
            else:
                if ball.detection2d is None:
                    return
                stamp = ball.detection2d.header.stamp
                seen_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
                if self._simulation and seen_ns == 0:
                    # Studio stamps Detection2DArray but leaves its children at 0.
                    # Only inherit from the array that contains this observation;
                    # a remembered ball must not borrow a newer unrelated frame.
                    detections = getattr(ctx, 'detections', None)
                    if detections is not None and any(
                            item is ball.detection2d or item == ball.detection2d
                            for item in detections.detections):
                        stamp = detections.header.stamp
                        seen_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
            context_ns = round(ctx.now * 1e9)  # same ROS clock domain as the runner
            values = (ball.rel_x, ball.rel_y, ball.vel_x, ball.vel_y, pose.theta, ball.age)
            # Context seconds are float64 (sub-microsecond rounding at Unix epoch).
            if seen_ns <= 0 or seen_ns > context_ns+1_000 or not all(math.isfinite(v) for v in values):
                return
            c, s = math.cos(pose.theta), math.sin(pose.theta)
            # Motion compensates rotation since the estimate. Repeated publications
            # must carry the pose that defined the ball and the requested heading.
            reference_odom = getattr(ball, 'reference_odometry', None)
            sim_reference = bool(self._simulation and getattr(ball, 'reference_usable', False)
                                 and reference_odom)
            estimate_ns = round(ball.reference_estimate_stamp * 1e9) if sim_reference else context_ns
            self._ball = dict(x=ball.rel_x, y=ball.rel_y, odometry=reference_odom or self._odom,
                              sim_reference=sim_reference,
                              approach_scale=getattr(ball, 'reference_approach_scale', 1.),
                              vx=c*ball.vel_x+s*ball.vel_y, vy=-s*ball.vel_x+c*ball.vel_y,
                              estimate_ns=estimate_ns, seen_ns=min(seen_ns, context_ns-round(ball.age*1e9)))

    def _publish_ball(self):
        b, odom = self._ball, self._odom
        now = self._now_ns()
        seen_limit = self._status.get('ball_seen_timeout', 0.65)
        if not isinstance(seen_limit, (float, int)) or not 0 < seen_limit <= 5.:
            return None
        seen_limit_ns = round(seen_limit * 1e9)
        reference = b['odometry'] if b else None
        if (not reference or not odom or reference['runtime_id'] != self._key[0]
                or reference.get('localization_generation', 0) != odom.get('localization_generation', 0)
                or not 0 <= now-b['seen_ns'] < seen_limit_ns
                or not self._status.get('kick_speed_v2')):
            return None
        if b['sim_reference']:
            # The filter already expressed the ball in this odometry pose.
            # Its measurement and the odometry stream have separate lifetimes.
            odom_limit = round(SIM_BALL_ODOMETRY_MAX_AGE_S * 1e9)
            if (not 0 <= now - b['estimate_ns'] <= 300_000_000
                    or not 0 <= now - reference['stamp_ns'] <= odom_limit
                    or not 0 <= now - odom['stamp_ns'] <= odom_limit):
                return None
        elif (not 0 <= now - b['estimate_ns'] <= 200_000_000
              or abs(b['estimate_ns'] - reference['stamp_ns']) > 100_000_000
              or abs(b['estimate_ns'] - odom['stamp_ns']) > 100_000_000):
            return None
        msg = self._kick_type()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(now, 1_000_000_000)
        msg.x, msg.y, msg.dir, msg.power = b['x'], b['y'], self._direction, self._power
        msg.goal_x, msg.goal_y = self._goal
        self._kick.publish(msg)
        scale = b['approach_scale']
        observation = dict(protocol=2, runtime_id=self._key[0], session=self._session, lease=self._key[1],
                           stamp_ns=now, estimate_stamp_ns=b['estimate_ns'],
                           valid_until_ns=min(now+300_000_000, b['seen_ns']+seen_limit_ns),
                           real_ball_age_ms=(now-b['seen_ns'])*1e-6,
                           reference_odometry=reference['pose'], vx=b['vx']*scale, vy=b['vy']*scale,
                           kick_snapshot=[msg.x, msg.y, msg.dir, msg.power, msg.goal_x, msg.goal_y],
                           controlled_approach=self._controlled_approach, intercept_seconds=self._kick_intercept_seconds,
                           kick_units='m/s', kick_strong=self._strong,
                           pass_token=self._pass_token, kick_just_hit=self._just_hit, avoidance_side=self._avoidance_side)
        # Keep vx/vy bounded for the walk forecast and older runners. The
        # kick policy observes the physical velocity, even at the touchline.
        if scale < 1. and self._status.get('kick_velocity_v1'):
            observation['kick_velocity_mps'] = [b['vx'], b['vy']]
        if self._arm_mask:
            observation['arm_clearance_mask'] = self._arm_mask
        if self._duel_path and not self._simulation:
            if self._status.get('duel_path_v1'):
                if self._duel_path != "contact" or self._status.get('duel_contact_v1'):
                    observation['duel_path'] = self._duel_path
            elif self._duel_path == "step":
                # Disable the legacy soft grace on actual foot obstructions.
                observation['controlled_approach'] = True
        if self._approach is not None:
            observation.update(_approach_fields(self._approach, self._status.get("upright_tangent_v1")))
        self._send(0, observation, publisher=self._aux)
        return observation

    def _service_visual(self):
        if not self._owns(body=True):
            return
        # update_context runs before strategy evaluation. In the gap the
        # timer must not pair a new pose with the previous frame's aim.
        observation = (self._publish_ball() if self._want_visual
                       and self._ball is self._paired_ball else None)
        status = self._status
        if self._want_visual and not status.get('visual_active') and not self._pending_visual and observation:
            self._visual_start_id = uuid.uuid4().hex
            self._pending_visual = (self._visual_start_id, True, 0.0)
        if self._pending_visual:
            ident, start, sent = self._pending_visual
            # Retry rejected starts with the same UUID; accepted starts/cancels are idempotent.
            if (not start or observation) and self._seconds()-sent >= (0.1 if start else 0.5):
                body = dict(start=start, walk_to_ball=True)
                if start and self._simulation:
                    # DDS does not order the ball and start across their topics.
                    body['ball_observation'] = observation
                self._send(2038, body, request_id=ident)
                self._pending_visual = (ident, start, self._seconds())

    def set_velocity(self, vx, vy, vyaw, *, intercept_seconds=0., intercept_yaw=0., arm_clearance_mask=0,
                     keeper_mask=0, disable_standing=False):
        with self._lock:
            if not all(math.isfinite(v) for v in (vx, vy, vyaw)):
                vx = vy = vyaw = 0.0
                disable_standing = False
            if self._owns(body=True) and self._status.get('ready'):
                body = dict(vx=max(-2., min(2., vx)), vy=max(-1.5, min(1.5, vy)), vyaw=max(-1.8, min(1.8, vyaw)))
                if disable_standing and not self._controlled_approach and self._status.get('duel_path_v1'):
                    body['disable_standing'] = True
                if arm_clearance_mask:
                    body['arm_clearance_mask'] = int(arm_clearance_mask) & 3
                elif keeper_mask:
                    body['keeper_mask'] = int(keeper_mask) & 3
                ball, odom, now = self._ball, self._odom, self._now_ns()
                reference = ball['odometry'] if ball else None
                if (not arm_clearance_mask and not keeper_mask and self._status.get('intercept_step_v1') and 0 < intercept_seconds <= 4 and math.isfinite(intercept_yaw)
                        and reference and odom and reference['runtime_id'] == self._key[0]
                        and reference.get('localization_generation', 0) == odom.get('localization_generation', 0)
                        and abs(ball['estimate_ns']-reference['stamp_ns']) <= 100_000_000
                        and abs(ball['estimate_ns']-odom['stamp_ns']) <= 100_000_000
                        and 0 <= now-ball['estimate_ns'] <= 200_000_000 and 0 <= now-ball['seen_ns'] <= 250_000_000):
                    body['intercept'] = dict(runtime_id=self._key[0], position=[ball['x'], ball['y']],
                                             velocity=[ball['vx'], ball['vy']], reference_odometry=reference['pose'],
                                             estimate_stamp_ns=ball['estimate_ns'], seen_stamp_ns=ball['seen_ns'],
                                             seconds=intercept_seconds, yaw=intercept_yaw)
                self._send(2001, body)

    def stop(self):
        self.cancel_mode_request()
        self.set_recovery_allowed(False)
        self.disable_visual_based_kick()
        self.set_velocity(0., 0., 0.)

    def cancel_mode_request(self):
        with self._lock:
            self._finish_mode(RuntimeError('Mode switch canceled by stop'))

    def rotate_head(self, pitch, yaw):
        with self._lock:
            if self._owns() and all(math.isfinite(v) for v in (pitch, yaw)):
                self._send(2004, dict(pitch=max(-0.35, min(1.4, pitch)), yaw=max(-1.2, min(1.2, yaw))))

    def enable_visual_based_kick(self):
        with self._lock:
            self._want_visual = True  # defer until the matching ball pair is published

    def disable_visual_based_kick(self):
        with self._lock:
            self._paired_ball = None
            if self._want_visual or self._status.get('visual_active') or self._pending_visual:
                self._want_visual = False
                if not self._pending_visual or self._pending_visual[1]:
                    self._visual_start_id = None
                    self._pending_visual = (uuid.uuid4().hex, False, 0.0)
                self._service_visual()

    def update_visual_kick_command(self, direction, power):
        if not math.isfinite(direction):
            raise ValueError('kick direction must be finite')
        speed, strong = bhuman_kick_command(power)
        with self._lock:
            self._paired_ball = None
            self._direction, self._power, self._strong = direction, speed, strong
            self._duel_path = ""
            self._just_hit, self._avoidance_side, self._approach, self._arm_mask = False, 0, None, 0
            self._pass_token = 0
            self._kick_intercept_seconds = 0.

    def kick_feedback(self):
        """Take the command ACK, execution and source frame from one status packet."""
        with self._lock:
            s = self._fresh_status()
            pending = self._pending_visual
            ack = bool(self._visual_start_id and not pending and self._owns(body=True)
                       and s.get("visual_active") and s.get("visual_command_id") == self._visual_start_id)
            active = (ack and s.get("ready") and s.get("policy") in ("pass", "shoot")
                      and s.get("kick_decision", "active") == "active")
            execution = (s.get("pass_token", s.get("executed_token", 0)),
                         s.get("kick_request_stamp_ns", s.get("executed_request_ns", 0)),
                         s.get("kick_started_ns", s.get("executed_start_ns", 0))) if active else (0, 0, 0)
            return dict(execution=execution, visual_acknowledged=ack, visual_executing=bool(active),
                        visual_cancel_pending=bool(pending and not pending[1]),
                        executed_plan_ns=s.get("executed_plan_ns") if active else None,
                        kick_step=s.get("kick_step") if active else None)

    def kick_execution(self):
        return self.kick_feedback()["execution"]

    def update_planned_kick(self, direction, plan):
        if not math.isfinite(direction) or not 0.5 <= plan.speed <= 3.4:
            raise ValueError("Invalid planned kick direction or speed")
        with self._lock:
            self._paired_ball = None
            self._direction, self._power, self._strong = direction, plan.speed, plan.strong
            self._just_hit, self._avoidance_side = plan.just_hit, plan.avoidance_side
            self._approach = plan.approach
            self._duel_path = plan.duel_path
            self._arm_mask = plan.arm_mask
            self._pass_token = plan.token
            self._kick_intercept_seconds = plan.intercept_seconds

    def update_visual_kick_ball(self, x, y, *, goal=(0., 0.)):
        # The Player's API is retained; only update_context supplies timed, physical ball data.
        with self._lock:
            self._goal = goal
            self._paired_ball = self._ball
            self._service_visual()

    @property
    def visual_kick_executing(self):
        with self._lock:
            status = self._fresh_status()
            return bool(self._visual_start_id and status.get('owner_session') == self._session
                        and status.get('ready') and status.get('visual_active')
                        and status.get('visual_command_id') == self._visual_start_id
                        and status.get('policy') in ('pass', 'shoot'))

    @property
    def visual_exit_pending(self):
        with self._lock:
            return bool(self._pending_visual and not self._pending_visual[1])

    @property
    def visual_acknowledged(self):
        with self._lock:
            return bool(self._fresh_status() and self._status.get('visual_active') and
                        not self._pending_visual)

    @property
    def kick_speed_supported(self):
        with self._lock:
            return bool(self._fresh_status() and self._status.get('kick_speed_v2'))

    def get_mode(self):
        with self._lock:
            return 'walk' if self._owns() and self._status.get('ready') else None

    def request_mode(self, mode):
        with self._lock:
            result = Future()
            if mode == 'walk' and self.get_mode() == 'walk':
                result.set_result(None)
            elif mode == 'walk' and not self._closed:
                if self._mode_future is None or self._mode_future.done():
                    self._mode_future = result
                    self._mode_started = self._seconds()
                    self._tick()  # request runner handoff; never publish factory RPCs here
                return self._mode_future
            else:
                result.set_exception(RuntimeError('Run scripts/internal/motion/change_custom.sh, then authorize with LT+A/B/X'
                                                  if not self._simulation else 'Unsupported simulation mode'))
            return result

    def _finish_mode(self, error=None):
        if self._mode_future is not None and not self._mode_future.done():
            if error is None:
                self._mode_future.set_result(None)
            else:
                self._mode_future.set_exception(error)

    def _service_mode(self):
        if self._mode_future is None or self._mode_future.done():
            return
        if self.get_mode() == 'walk':
            self._finish_mode()
        elif ((self._fresh_status().get('fault') and (self._simulation or self._fresh_status().get('fault') not in
               ('custom_mode_lost', 'damping_requested', 'recovery_external_mode'))) or
              self._fresh_status().get('handoff_error')):
            self._finish_mode(RuntimeError(self._status.get('fault') or self._status['handoff_error']))
        elif self._simulation and self._seconds() - self._mode_started > 15:
            self._finish_mode(TimeoutError('B-Human simulation did not reach stable Custom'))

    def get_fall_down_state(self):
        with self._lock:
            status = self._fresh_status()
            if not status or not status.get('sensor_fresh'):
                return None
            if not self._simulation and status.get('robot_mode') == 0 and not status.get('owns_control'):
                posture = status.get('damping_posture')
                if not status.get('mode_fresh') or posture not in ('standing', 'fallen'):
                    return None
                return _FallState(is_normal=posture == 'standing', has_fallen=posture == 'fallen')
            needed, running = status.get('recovery_needed', False), status.get('recovery_running', False)
            return _FallState(is_normal=not needed and not running and not status.get('fault'),
                              is_getting_up=running, has_fallen=needed and not running,
                              recoverable=bool(status.get('recovery_enabled')
                                               and self._owns(body=True, recovery=True)))

    def get_up(self):
        with self._lock:
            if (not self._owns(body=True, recovery=True) or not self._recovery_allowed
                    or self._seconds() >= self._permission_until):
                raise RuntimeError('B-Human get-up requires current strategy ownership and referee permission')
            handle = _GetUpHandle(self)
            if not self._status.get('recovery_enabled'):
                raise RuntimeError('B-Human get-up models are not deployed')
            self._send(2008, dict(max_attempts=GETUP_ATTEMPTS), request_id=handle.request_id)
            return handle

    def _close(self):
        self._pulse_stop.set()
        if self._pulse_thread is not None:
            self._pulse_thread.join(timeout=.4)
        with self._lock:
            if self._closed:
                return
            try:
                self._context_until = 0.0
                self.stop()
                # Deliver an explicit recovery revocation before stopping heartbeats.
                self._tick()
            finally:
                self._closed = True
                if self._timer is not None:
                    self._timer.cancel()
                    self._node.destroy_timer(self._timer)
                for sub in self._subscriptions:
                    self._node.destroy_subscription(sub)
                for pub in self._publishers:
                    self._node.destroy_publisher(pub)
