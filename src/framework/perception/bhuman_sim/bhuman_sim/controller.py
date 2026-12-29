"""Simulation protocol/state machine. Time arguments always use /clock seconds.

Only the native MotionCore computes walking/kicking joints. The simulator keeps
its own dynamics, camera rendering and low-level SERIAL/parallel conversion.
"""
from __future__ import annotations
import math
from numbers import Real
import uuid


VISUAL_START_ERROR = 'Visual kick requires ready simulation and a fresh paired ball'


def finite(values):
    return all(isinstance(v,Real) and math.isfinite(v) for v in values)


def guard_values(body):
    guard = body.get("approach_constraint")
    if guard is None:
        return []
    if not isinstance(guard, dict):
        raise ValueError("Expected an approach constraint")
    kind = {"fallen": 1, "post": 2}[guard["kind"]]
    values = [kind, *(guard[k] for k in ("x", "y", "radius", "speed_limit", "waypoint_x", "waypoint_y"))]
    guards = guard.get("guards", ())
    if len(guards) > 8 or not finite(values) or values[3] <= 0 or not 0 <= values[4] <= .65:
        raise ValueError("Invalid approach constraint")
    for row in guards:
        if len(row) != 3 or not finite(row) or row[2] <= 0:
            raise ValueError("Invalid secondary obstacle")
        values.extend(row)
    return values


class SimulationController:
    def __init__(self, core, config):
        self.core, self.config = core, config
        self.last_time = None
        self.reset()

    def reset(self):
        self.core.reset()
        self.runtime_id, self.lease = uuid.uuid4().hex, uuid.uuid4().hex
        self.session = ''
        self.heartbeat_at = -math.inf
        self.sequence = self.game_revocations = self.revocations = 0
        self.permission = False
        self.permission_since = None
        self.match_stopped = False
        self.stop_pending = False
        self.resume_ns = -1
        self.walk_requested = False
        self.penalty_observed = False
        self.reentry_allowed = False
        self.match_recovery = False
        self.damping_session = ''
        self.damping_since = None
        self.fall_match_session = ''
        self.sensor = None
        self.mode, self.mode_at = -1, -math.inf
        self.started = self.visual = False
        self.ever_started = False
        self.control_stable_since = None
        self.control_ready = False
        self.velocity, self.velocity_at = [0.,0.,0.], -math.inf
        self.arm_mask = self.keeper_mask = 0
        self.pitch = self.yaw = 0.
        self.pending_kicks, self.pending_aux = {}, {}
        self.ball_until = -math.inf
        self.last_ball_stamp = -1
        self.visual_id = self.start_id = self.exit_id = ''
        self.output = None
        self.fault = self.error = ''
        self.recovery_needed = self.recovery_running = False
        self.recovery_requested = False
        self.recovery_completed = 0
        self.recovery_attempts = 0
        self.max_attempts = 2
        self.retry_after = -math.inf
        self.fell_at = -math.inf
        self.pass_token = 0
        self.execution = (0, 0, 0)
        self.next_policy = 0.
        self.last_policy = None
        self.last_observed = None
        self.getup_started = self.stable_since = None
        self.still_since = None
        self.recovery_phase = 'idle'
        self.recovery_request_id = ''
        self.recovery_yaw_delta = 0.
        self.localization_generation = 0
        self.pre_fall_yaw = 0.
        self.recovery_enabled = bool(self.core.recovery_enabled and self.config['recovery']['enabled'])

    def clear_commands(self, renew=False):
        self.arm_mask = self.keeper_mask = 0
        self.core.clear_arms()
        self.visual = False
        self.velocity, self.velocity_at = [0.,0.,0.], -math.inf
        self.pending_kicks.clear()
        self.pending_aux.clear()
        self.ball_until, self.last_ball_stamp = -math.inf, -1
        self.execution = (0, 0, 0)
        self.pass_token = 0
        self.visual_id = self.start_id = self.exit_id = ''
        self.core.ball()
        self.core.walk_intercept()
        if renew:
            self.lease = uuid.uuid4().hex
            self.permission = False
            self.permission_since = None
            self.game_revocations = self.revocations = 0

    def clock(self, now):
        if self.last_time is not None and now < self.last_time:
            self.reset()
        self.last_time = now

    def set_match_stopped(self, now, stopped):
        """Handle Studio's referee flag independently of the strategy tick."""
        self.clock(now)
        if type(stopped) is not bool or stopped == self.match_stopped:
            return
        self.match_stopped = stopped
        if not stopped:
            # Commands on other DDS topics can arrive after the release packet.
            self.resume_ns = round(now * 1e9)
            return
        self.clear_commands()
        self.stop_pending = self.started and not self.recovery_needed
        self.walk_requested = False
        self.permission = self.match_recovery = self.recovery_requested = False
        self.permission_since = None
        if self.recovery_running:
            self.recovery_running = False
            self.recovery_phase = 'fallen'
            self.still_since = None

    def observe(self, now, q, dq, rpy, gyro):
        if len(q)!=22 or len(dq)!=22 or len(rpy)!=3 or len(gyro)!=3 or not finite((*q,*dq,*rpy,*gyro)):
            self.error = 'Expected finite 22-joint SERIAL feedback and 3-axis IMU'
            return
        self.sensor = (now,list(q),list(dq),list(rpy),list(gyro))

    def mode_feedback(self, now, mode, *, received_at=None):
        # Factory Soccer is 4 in Studio. Every confirmed non-Custom mode must
        # release joints, including factory actions unknown to this adapter.
        if type(mode) is not int or not 0 <= mode <= 255:
            return
        # Keep request time for feedback freshness, but evaluate the current
        # session/heartbeat at receipt. DDS may deliver a newer heartbeat or
        # fall observation while the factory GetMode RPC is in flight.
        authorization_time = now if received_at is None else received_at
        if mode != 0:
            self.damping_session = ''
            self.damping_since = None
        if self.mode == 3 and mode != 3:
            # Mode RPC feedback can arrive just after IMU tilt revoked the
            # pre-fall lease. Match those two observations only within one heartbeat.
            recent_match_fall = (self.recovery_needed and self.fall_match_session == self.session
                                 and 0 <= authorization_time-self.fell_at <= self.config['timing']['heartbeat_timeout'])
            if (mode == 0 and self.started and self.recovery_enabled and self.alive(authorization_time)
                    and ((self.match_recovery and self.permission) or recent_match_fall) and not self.fault):
                self.damping_session = self.session
                self.damping_since = authorization_time
            self.match_recovery = False
            self.fall_match_session = ''
            # Release joints immediately, but keep the IMU/odometry origin as
            # in the reference runner. Only a clock rewind resets the core.
            self.clear_commands(renew=True)
            self.recovery_needed = self.recovery_running = self.recovery_requested = False
            self.recovery_phase = 'idle'
            self.fault = self.error = ''
            self.control_stable_since = self.still_since = None
            self.control_ready = False
            self.localization_generation += 1
        self.mode, self.mode_at = mode, now
        if mode != 3:
            self.started = self.visual = False
            self.output = None
            self.velocity = [0.,0.,0.]

    def sensor_fresh(self, now):
        return self.sensor is not None and 0 <= now-self.sensor[0] <= self.config['timing']['sensor_timeout']

    def alive(self, now):
        return bool(self.session and 0 <= now-self.heartbeat_at <= self.config['timing']['heartbeat_timeout'])

    def owns(self, header, now):
        return self.alive(now) and header.get('session') == self.session and header.get('lease') == self.lease

    @staticmethod
    def fresh_header(header, now):
        return isinstance(header.get('sent_at_ns'),int) and -.1 <= now-header['sent_at_ns']*1e-9 <= .3

    def heartbeat(self, now, header, body):
        self.clock(now)
        if not isinstance(header,dict) or not isinstance(body,dict):
            return
        if header.get('api_id')!=0 or not self.fresh_header(header,now):
            return
        session, sequence = header.get('session'), body.get('heartbeat_seq')
        revocations = body.get('recovery_revocations')
        if (not isinstance(session,str) or not 0<len(session)<=128 or type(sequence) is not int or sequence<=0
                or type(revocations) is not int or revocations<0 or type(body.get('game_revocations')) is not int
                or type(body.get('recovery_allowed')) is not bool):
            return
        if self.session and session != self.session and self.alive(now):
            self.error = 'Multiple strategy clients for this virtual robot'
            return
        if not self.alive(now):
            if session != self.session:
                self.penalty_observed = False
            self.damping_session = self.fall_match_session = ''
            self.match_recovery = False
            self.session, self.lease = session, uuid.uuid4().hex
            self.game_revocations = self.revocations = 0
            self.visual = False
            self.velocity = [0.,0.,0.]
            self.pending_kicks.clear()
            self.pending_aux.clear()
            self.ball_until = -math.inf
            self.last_ball_stamp = -1
            self.execution = (0, 0, 0)
            self.visual_id = self.start_id = self.exit_id = ''
            self.permission = self.recovery_requested = False
            self.permission_since = None
            self.walk_requested = self.reentry_allowed = False
            if self.recovery_running:
                self.fault = 'recovery_authorization_lost'
                self.recovery_running = False
            self.sequence, self.heartbeat_at = sequence, now
            self.core.ball()
            self.core.walk_intercept()
            # This heartbeat still names the previous lease. The client resets
            # its revocation counters when it first receives the new lease.
            return
        if header.get('lease') != self.lease:
            return
        game_epoch = body['game_revocations']
        if sequence <= self.sequence or revocations < self.revocations or game_epoch < self.game_revocations:
            return
        permitted = (not self.match_stopped and body['recovery_allowed']
                     and revocations == self.revocations and game_epoch == self.game_revocations)
        revoked = revocations != self.revocations or game_epoch != self.game_revocations
        self.game_revocations = game_epoch
        self.match_recovery = permitted and body.get('sim_match_recovery') is True
        # After a lease change the status callback and the decision loop can
        # run in either order. Wait one heartbeat timeout for initial context.
        if revoked or body.get('sim_match_recovery') is False:
            self.fall_match_session = ''
        if self.damping_session and not self.match_recovery and (
                revoked or 'sim_match_recovery' in body
                or now-self.damping_since > self.config['timing']['heartbeat_timeout']):
            self.damping_session = ''
        if not permitted or not self.permission or not self.alive(now):
            self.permission_since = now if permitted else None
        self.permission = permitted
        penalized = body.get('sim_penalized')
        if penalized is True:
            self.penalty_observed = True
        elif penalized is False and self.mode == 3 and self.started:
            self.penalty_observed = False
        self.reentry_allowed = (self.penalty_observed and penalized is False
                                and body.get('sim_reentry_allowed') is True)
        self.walk_requested = not self.match_stopped and body.get('walk_requested') is True and penalized is not True
        self.sequence, self.revocations = sequence, revocations
        self.heartbeat_at = now
        if self.recovery_running and not self.permission:
            self.fault = 'recovery_authorization_lost'
            self.recovery_running = False

    def _walk_observation(self, now, header, hint):
        if not isinstance(hint, dict) or hint.get('runtime_id') != self.runtime_id:
            return None
        try:
            p, v, o = hint['position'], hint['velocity'], hint['reference_odometry']
            seen, estimate = hint['seen_stamp_ns']*1e-9, hint['estimate_stamp_ns']*1e-9
            seconds, yaw = hint['seconds'], hint['yaw']
            deadline = min(header['sent_at_ns']*1e-9+.18, estimate+.20, seen+.25)
            if (len(p) == len(v) == 2 and len(o) == 3 and finite((*p,*v,*o,seen,estimate,seconds,yaw))
                    and 0 < seen <= estimate <= now and now < deadline and 0 < seconds <= 4
                    and abs(yaw) <= 3.142 and math.hypot(*p) <= 6 and math.hypot(*v) <= 12):
                return [*p,*v,*o,estimate,seen,deadline,seconds,yaw]
        except (TypeError, ValueError, KeyError, OverflowError):
            pass
        return None

    def request(self, now, ident, header, body):
        self.clock(now)
        if not isinstance(header,dict) or not isinstance(body,dict):
            return
        if not self.fresh_header(header,now) or not self.owns(header,now):
            return
        api = header.get('api_id')
        if (self.match_stopped or header['sent_at_ns'] <= self.resume_ns) and (
                api in (2001, 2004, 2008) or (api == 2038 and body.get('start') is True)):
            return
        try:
            if api==2001:
                values=[body[k] for k in ('vx','vy','vyaw')]
                if not finite(values):
                    raise ValueError('Nonfinite velocity')
                mask, keeper = body.get("arm_clearance_mask", 0), body.get("keeper_mask", 0)
                if (type(mask) is not int or type(keeper) is not int or
                        mask not in range(4) or keeper not in range(4) or (mask and keeper)):
                    return
                self.arm_mask, self.keeper_mask = int(mask), int(keeper)
                limits=self.config['speed']
                self.velocity=[max(-limit,min(limit,v)) for v,limit in zip(values,(limits['forward'],limits['lateral'],limits['yaw']))]
                self.velocity_at=now
                self.core.walk_intercept(self._walk_observation(now, header, body.get('intercept'))
                                         if not self.visual and not mask and not keeper and self.ready(now) else None)
            elif api==2004:
                if not finite((body['pitch'],body['yaw'])):
                    raise ValueError('Nonfinite head angle')
                self.pitch=max(-.35,min(1.4,body['pitch']))
                self.yaw=max(-1.2,min(1.2,body['yaw']))
            elif api==2038:
                start=body['start']
                if type(start) is not bool:
                    raise ValueError('Invalid visual flag')
                if ident==(self.start_id if start else self.exit_id):
                    return
                self.visual_id=ident
                if start and 'ball_observation' in body:
                    self.auxiliary(now, body['ball_observation'])
                if start and (not self.ready(now) or now>=self.ball_until):
                    raise ValueError(VISUAL_START_ERROR)
                if start and self.error == VISUAL_START_ERROR:
                    self.error = ''
                self.core.walk_intercept()
                self.visual=start
                if start:
                    self.start_id=ident
                else:
                    self.exit_id=ident
                    self.pending_kicks.clear()
                    self.pending_aux.clear()
                self.velocity=[0.,0.,0.]
                self.velocity_at=-math.inf
            elif api==2008:
                if not self.recovery_enabled or not self.recovery_needed or not self.permission:
                    raise ValueError('Recovery needs deployed models, a fall and current referee permission')
                if self.recovery_requested or self.recovery_running:
                    return
                attempts = body.get('max_attempts', 2)
                if type(attempts) is not int or not 1 <= attempts <= 10:
                    raise ValueError('Get-up requires 1..10 attempts')
                self.max_attempts = attempts
                self.recovery_requested=True
                self.recovery_request_id=ident
            elif api==2000:
                # Logical walk requests never touch the factory gait. Node owns handoff.
                if body.get('mode')==0:
                    self.fault='damping_requested'
                elif body.get('mode')!=3:
                    raise ValueError('Unsupported logical mode')
            else:
                raise ValueError(f'Unsupported simulation motion API: {api}')
        except (KeyError,TypeError,ValueError) as error:
            self.error=str(error)

    def kick(self, now, stamp, values):
        if self.match_stopped or stamp <= self.resume_ns:
            return
        if 0 <= now-stamp*1e-9 <= .3 and len(values)==4 and finite(values) and .5<=values[3]<=3.400001:
            self.pending_kicks[stamp]=values
            self._pair(now,stamp)

    def auxiliary(self, now, body):
        if self.match_stopped or not isinstance(body,dict):
            return
        try:
            stamp=body['stamp_ns']
            if stamp <= self.resume_ns:
                return
            if (body['protocol']!=2 or body['runtime_id']!=self.runtime_id or body['session']!=self.session
                    or body['lease']!=self.lease or body['kick_units']!='m/s' or type(body['kick_strong']) is not bool
                    or type(body.get('pass_token', 0)) is not int or not 0 <= body.get('pass_token', 0) <= 126
                    or type(body.get('kick_just_hit', False)) is not bool
                    or type(body.get('avoidance_side', 0)) is not int or body.get('avoidance_side', 0) not in (-1,0,1,2)
                    or not finite((body['vx'],body['vy'],body['real_ball_age_ms'],*body['reference_odometry']))
                    or len(body['reference_odometry'])!=3):
                return
            if (type(body.get('controlled_approach', False)) is not bool
                    or not finite((body.get('intercept_seconds', 0.),))
                    or not 0 <= body.get('intercept_seconds', 0.) <= 4):
                return
            if 'kick_velocity_mps' in body:
                velocity = body['kick_velocity_mps']
                if (not isinstance(velocity, list) or len(velocity) != 2
                        or any(type(v) not in (int, float) for v in velocity) or not finite(velocity)):
                    return
            age=body['real_ball_age_ms']*.001
            remaining_ns=body['valid_until_ns']-stamp
            limit = self.config['timing']['ball_seen_timeout']
            if (not 0<=age<limit or not 0<remaining_ns<=300_000_000 or age+remaining_ns*1e-9>limit+.001
                    or not 0<=stamp-body['estimate_stamp_ns']<=300_000_000 or not -.1<=now-stamp*1e-9<=.3):
                return
            if stamp <= self.last_ball_stamp or not self.alive(now):
                return
            if type(body.get("arm_clearance_mask", 0)) is not int or body.get("arm_clearance_mask", 0) not in range(4):
                return
            guards = guard_values(body)
            if 'kick_snapshot' in body:
                sample = body['kick_snapshot']
                if not isinstance(sample, list) or len(sample) != 6 or not finite(sample) or not .5 <= sample[3] <= 3.400001:
                    return
                self.pending_kicks[stamp] = sample[:4]
            self.pending_aux[stamp]=dict(body, guards=guards)
            self._pair(now,stamp)
        except (KeyError,ValueError,TypeError):
            return

    def _pair(self, now, stamp):
        if stamp in self.pending_kicks and stamp in self.pending_aux and stamp > self.last_ball_stamp:
            aux = self.pending_aux[stamp]
            # Different ROS nodes can receive /clock in different orders. A
            # future sample makes MotionCore drop a valid kick for one cycle.
            # Only defer updates to the same unobstructed, executing request.
            defer = (
                now < stamp*1e-9 < self.ball_until and self.visual and self.execution[2]
                and aux.get('pass_token', 0) == self.pass_token == self.execution[0]
                and not (aux['guards'] or aux.get('arm_clearance_mask') or aux.get('avoidance_side')
                         or aux.get('intercept_seconds') or aux.get('controlled_approach'))
            )
            if not defer:
                self._apply_pair(now, stamp)
        for cache in (self.pending_kicks,self.pending_aux):
            for key in sorted(cache)[:-8]:
                cache.pop(key)

    def _apply_pair(self, now, stamp):
        x,y,direction,power=self.pending_kicks.pop(stamp)
        aux=self.pending_aux.pop(stamp)
        if not self.alive(now) or aux['session']!=self.session or aux['lease']!=self.lease:
            return
        # Never fall back to an older queued update, even if this one expired.
        self.last_ball_stamp=stamp
        self.ball_until=aux['valid_until_ns']*1e-9
        for stale in [s for s in self.pending_aux if s < stamp]:
            self.pending_aux.pop(stale)
            self.pending_kicks.pop(stale, None)
        if now >= self.ball_until:
            return
        published=stamp*1e-9
        self.core.ball([x,y,aux['vx'],aux['vy'],direction,power,published,
                        aux['estimate_stamp_ns']*1e-9,published-aux['real_ball_age_ms']*.001,
                        self.ball_until,*aux['reference_odometry']], aux['kick_strong'],
                       aux.get('kick_just_hit', False), aux.get('avoidance_side', 0),
                       aux.get('pass_token', 0), stamp, aux.get('controlled_approach', False),
                       0. if aux.get("arm_clearance_mask") else aux.get('intercept_seconds', 0.),
                       kick_velocity=aux.get('kick_velocity_mps'))
        if aux.get("arm_clearance_mask") or aux["guards"]:
            self.core.ball_guard(aux.get("arm_clearance_mask", 0), aux["guards"])
        self.pass_token=aux.get('pass_token', 0)

    def ready(self, now):
        return bool(self.started and self.mode==3 and now-self.mode_at<=2 and self.sensor_fresh(now)
                    and self.output and not self.output[91] and not self.fault and not self.recovery_needed
                    and self.control_ready)

    def standing(self, rpy, gyro):
        recovery = self.config['recovery']
        return (max(abs(v) for v in rpy[:2]) <= recovery['upright_angle']
                and self.core.snapshot()[3] >= recovery['min_height']
                and max(abs(v) for v in gyro) <= recovery['gyro_limit']
                and max(abs(v) for v in self.sensor[2][10:]) <= .5)

    def odometry_valid(self, now):
        return self.ready(now)

    def damping(self):
        if self.sensor is None:
            return None
        return [*self.sensor[1], *([0.]*22), *self.config['joints']['damping'], *([0.]*22)]

    def tick(self, now):
        self.clock(now)
        if now<=0 or now-self.mode_at>2 or not self.sensor_fresh(now):
            self.control_stable_since = self.still_since = None
            self.control_ready = False
            if self.recovery_running:
                self.fault='recovery_feedback_lost'
                self.recovery_running=False
            self.visual=False
            self.velocity=[0.,0.,0.]
            return self.damping() if self.mode==3 else None
        stamp,q,dq,rpy,gyro=self.sensor
        fallen=max(abs(rpy[0]),abs(rpy[1]))>self.config['fall_angle']
        if stamp!=self.last_observed:
            # Observe factory-mode IMU too, so leaving/reentering Custom does
            # not silently reset yaw. Never integrate fall/get-up translation.
            self.core.observe(max(stamp,1e-9),q,dq,rpy,gyro,
                              self.mode==3 and self.started and not self.recovery_needed and not fallen)
            self.last_observed=stamp
        if self.mode!=3:
            self.stop_pending = False
            return None
        if not self.started:
            (self.core.resume if self.ever_started else self.core.start)(now)
            self.ever_started=True
            self.started=True
            self.last_policy=None
            self.next_policy=now
            self.pitch,self.yaw=q[1],q[0]
        if fallen and not self.recovery_needed:
            self.fall_match_session = self.session if self.alive(now) and self.match_recovery and self.permission else ''
            self.pre_fall_yaw=self.core.snapshot()[2]
            self.clear_commands(renew=True)
            self.recovery_needed=True
            self.recovery_attempts=0
            self.stable_since=None
            self.still_since=self.control_stable_since=None
            self.control_ready=False
            self.retry_after = -math.inf
            self.recovery_request_id = ''
            self.fell_at=now
            self.recovery_phase='fallen'
        if self.fault:
            return self.damping()
        alive=self.alive(now)
        if not alive:
            self.visual=False
            self.velocity=[0.,0.,0.]
            self.recovery_requested=False
            if self.recovery_running:
                self.fault='recovery_heartbeat_lost'
                self.recovery_running=False
                return self.damping()
        if self.recovery_needed:
            self.stop_pending = False
            return self._recover(now,rpy,gyro,alive)
        if self.stop_pending:
            # A zero MOVE alone leaves the velocity ramp and gait running.
            # Re-enter balanced stance once, using fresh joints and preserving odometry.
            if self.output and self.output[92]:  # native walking flag includes kicks
                self.core.resume(now)
                self.last_policy = None
            self.pitch, self.yaw = q[1], q[0]
            self.next_policy = now
            self.stop_pending = False
        if self.visual and self.pending_aux:
            due = max((s for s in self.pending_aux if s > self.last_ball_stamp
                       and s in self.pending_kicks and s*1e-9 <= now), default=None)
            if due is not None:
                self._apply_pair(now, due)
        if now>=self.ball_until:
            self.visual=False
        if now>=self.next_policy:
            velocity=self.velocity if alive and 0<=now-self.velocity_at<=.3 else [0.,0.,0.]
            dt=.02 if self.last_policy is None else max(0.,now-self.last_policy)
            valid_arms = alive and self.ready(now) and 0 <= now-self.velocity_at <= .3
            self.core.arms(self.arm_mask if valid_arms else 0, self.keeper_mask if valid_arms else 0)
            self.output=self.core.step(now,dt,velocity,self.visual,self.pitch,self.yaw)
            if self.visual and self.output[94] in (1, 2):
                token, _, start = self.execution
                self.execution = (self.pass_token, self.last_ball_stamp,
                                  start if start and token == self.pass_token else round(now*1e9))
            else:
                self.execution = (0, 0, 0)
            self.last_policy=now
            self.next_policy=now+.02
        if not self.control_ready:
            if self.output and not self.output[91] and self.standing(rpy,gyro):
                if self.control_stable_since is None:
                    self.control_stable_since=now
                if now-self.control_stable_since>=self.config['recovery']['stable_time']:
                    self.control_ready=True
            else:
                self.control_stable_since=None
        return self.output[:88] if self.output else None

    def _recover(self, now, rpy, gyro, alive):
        recovery=self.config['recovery']
        if not self.recovery_enabled:
            self.error='Get-up models unavailable; reset upright in factory mode, then request walk'
            return self.damping()
        if not alive or not self.permission:
            self.still_since=None
            if now-self.heartbeat_at>recovery['heartbeat_grace']:
                self.fault='recovery_heartbeat_timeout'
            return self.damping()
        if not self.recovery_running and now-self.fell_at>recovery['wait_timeout']:
            self.fault='recovery_wait_timeout'
            return self.damping()
        still=(max(abs(v) for v in gyro)<=recovery['gyro_limit']
               and max(abs(v) for v in self.sensor[2][10:])<=.5)
        if still:
            if self.still_since is None:
                self.still_since=now
        else:
            self.still_since=None
        if not self.recovery_running:
            if now < self.retry_after:
                self.recovery_phase='break_up'
                self.still_since=None
                return self.damping()
            self.recovery_phase='waiting_still'
            if (not self.recovery_requested or now-self.fell_at<recovery['fall_wait']
                    or self.still_since is None or now-self.still_since<recovery['stable_time']
                    or self.permission_since is None or now-self.permission_since<recovery['authorization_stable']):
                return self.damping()
            self.core.getup_start(now,self.recovery_attempts==0)
            self.recovery_attempts+=1
            self.stable_since=None
            self.getup_started=now
            self.recovery_running=True
            self.recovery_phase='bhuman_getup'
        if self.recovery_phase=='settling':
            if max(abs(v) for v in rpy[:2])>self.config['fall_angle']:
                self.recovery_running=False
                self.retry_after=now+2.
                self.recovery_phase='waiting_still'
                self.still_since=None
                if self.recovery_attempts>=self.max_attempts:
                    self.fault='recovery_attempts_exhausted'
                return self.damping()
            if now>=self.next_policy:
                dt=.02 if self.last_policy is None else max(0.,now-self.last_policy)
                self.output=self.core.step(now,dt,[0.,0.,0.],False,self.pitch,self.yaw)
                self.last_policy=now
                self.next_policy=now+.02
            if self.output and not self.output[91] and self.standing(rpy,gyro):
                if self.stable_since is None:
                    self.stable_since=now
                if now-self.stable_since>=recovery['stable_time']:
                    self.recovery_needed=self.recovery_running=self.recovery_requested=False
                    self.recovery_phase='idle'
                    self.recovery_completed=round(self.sensor[0]*1e9)
                    self.recovery_yaw_delta=math.remainder(self.core.snapshot()[2]-self.pre_fall_yaw,2*math.pi)
                    self.control_stable_since=self.stable_since
                    self.control_ready=True
                    self.clear_commands(renew=True)
            else:
                self.stable_since=None
            if now-self.getup_started>recovery['getup_timeout']+self.config['timing']['prepare_seconds']+2:
                self.fault='recovery_custom_not_settled'
            return self.output[:88] if self.output else self.damping()
        standing=self.standing(rpy,gyro)
        state,output=self.core.getup_step(now,standing)
        if state==1:
            self.recovery_phase='settling'
            self.stable_since=None
            self.core.resume(now)
            self.pitch,self.yaw=self.sensor[1][1],self.sensor[1][0]
            self.output=None
            self.last_policy=None
            self.next_policy=now
        else:
            self.stable_since=None
            if state==2 or now-self.getup_started>recovery['getup_timeout']:
                self.recovery_running=False
                self.retry_after=now+2.
                self.still_since=None
                if self.recovery_attempts>=self.max_attempts:
                    self.fault='recovery_attempts_exhausted'
        return output

    def status(self, now):
        ready=self.ready(now)
        arms = self.core.arm_status() if ready else 0
        kick = self.core.kick_status() if ready else {}
        return dict(arm_clearance_v1=True,requested_arm_mask=arms&3,active_arm_mask=(arms>>2)&3,
                    arm_contact_response=self.config["timing"].get("arm_contact_response",False),
                    arm_contact=(arms>>4)&3,keeper_arm_mask=(arms>>6)&3,
                    protocol=2,backend='bhuman',simulation=True,runtime_id=self.runtime_id,
                    stamp_ns=round(now*1e9),owner='strategy' if self.alive(now) else 'manual',
                    owner_session=self.session if self.alive(now) else '',lease=self.lease,
                    robot_mode=self.mode,owns_control=self.started and self.mode==3,
                    mode_fresh=0<=now-self.mode_at<=2,sensor_fresh=self.sensor_fresh(now),
                    ready=ready,intercept_step_v1=True,state='fault' if self.fault else 'recovering' if self.recovery_needed else 'walk' if ready else 'preparing',
                    pass_token=self.execution[0], kick_request_stamp_ns=self.execution[1],
                    kick_started_ns=self.execution[2], ball_seen_timeout=self.config['timing']['ball_seen_timeout'],
                    executed_token=self.execution[0], executed_request_ns=self.execution[1],
                    executed_start_ns=self.execution[2], visual_active=self.visual,visual_command_id=self.visual_id,
                    kick_speed_v2=True, kick_velocity_v1=True,
                    recovery_enabled=self.recovery_enabled,recovery_needed=self.recovery_needed,
                    recovery_running=self.recovery_running,recovery_completed_stamp_ns=self.recovery_completed,
                    recovery_attempts=self.recovery_attempts, recovery_phase=self.recovery_phase,recovery_request_id=self.recovery_request_id,
                    recovery_yaw_delta=self.recovery_yaw_delta,odometry_valid=self.odometry_valid(now),
                    localization_generation=self.localization_generation,
                    policy=('walk','pass','shoot')[int(self.output[94])] if self.output else 'walk',
                    fault=self.fault,error=self.error,**kick)
