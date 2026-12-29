"""Factory-to-Custom handoff; only confirmed mode feedback advances the switch."""
import math


class CustomHandoff:
    def __init__(self):
        self.reset()

    def reset(self):
        self.target = None
        self.sent_at = None
        self.still_since = self.priming_since = None
        self.error = ''
        self.damping_still_since = None
        self.last_mode_stamp = -math.inf

    def feedback(self, sent_at):
        if sent_at <= self.last_mode_stamp:
            return False
        self.last_mode_stamp = sent_at
        return True

    def update(self, now, controller, enabled=True):
        """Return (hold measured joints, mode RPC). Never infer confirmation from an ACK."""
        c = controller
        if self.target is not None:
            if c.mode == self.target and c.mode_at >= self.sent_at:
                self.target = self.sent_at = None
            elif now-self.sent_at > 4:
                # Do not repeatedly enqueue a rejected/uncertain mode switch.
                self.error = 'factory_mode_confirmation_timeout'
                self.target = self.sent_at = None
        if c.mode == 0:
            # Studio-only. An authorized Custom session must actually have
            # entered damping and the same strategy must renew its match grant.
            self.still_since = self.priming_since = None
            if (not enabled or self.target is not None or self.error or not c.alive(now)
                    or not c.damping_session or c.session != c.damping_session or not c.match_recovery
                    or not c.sensor_fresh(now) or now-c.mode_at > .5
                    or now-c.damping_since > c.config['recovery']['wait_timeout']):
                self.damping_still_since = None
                return False, None
            _, _, dq, rpy, gyro = c.sensor
            recovery = c.config['recovery']
            if (max(abs(v) for v in rpy[:2]) < c.config['fall_angle']
                    or max(abs(v) for v in gyro) > recovery['gyro_limit']
                    or max(abs(v) for v in dq[10:]) > .5):
                self.damping_still_since = None
            elif self.damping_still_since is None:
                self.damping_still_since = now
            elif (now-c.damping_since >= recovery['fall_wait']
                  and now-self.damping_still_since >= recovery['stable_time']):
                self.target, self.sent_at = 3, now
                c.damping_session = ''
                return False, 3
            return False, None
        self.damping_still_since = None
        authorized = enabled and c.alive(now) and c.walk_requested
        walk_source = c.mode == 2 or (c.ever_started and c.mode == 4)
        if (self.target == 3 and walk_source and now-c.mode_at <= .5 and c.sensor_fresh(now)
                and self.priming_since is not None
                and max(abs(v) for v in c.sensor[3][:2]) <= c.config['arm_angle']):
            # An already submitted switch must be drained even if the caller
            # cancels; continue posture priming until actual mode confirmation.
            return True, None
        if not authorized or c.mode == 3 or now-c.mode_at > .5 or not c.sensor_fresh(now):
            self.still_since = self.priming_since = None
            if not authorized and self.target is None:
                self.error = ''
            return False, None
        if self.error:
            return False, None
        _, _, dq, rpy, gyro = c.sensor
        upright = max(abs(v) for v in rpy[:2]) <= c.config['arm_angle']
        if not upright:
            self.still_since = self.priming_since = None
            return False, None
        # Only the explicit logical walk request may take Stand to Walk. Never
        # force Damping or an unknown mode into an active factory controller.
        if c.ever_started and c.mode == 1 and not c.reentry_allowed:
            self.still_since = self.priming_since = None
            return False, None
        if self.target is None and ((not c.ever_started and c.mode in (1, 4))
                                    or (c.mode == 1 and c.reentry_allowed)):
            self.target, self.sent_at = 2, now
            return False, 2
        if not walk_source:
            return False, None
        still = max(abs(v) for v in dq[10:]) <= .5 and max(abs(v) for v in gyro) <= .3
        if not still:
            self.still_since = self.priming_since = None
            return False, None
        if self.still_since is None:
            self.still_since = now
        if now-self.still_since < .3:
            return False, None
        if self.priming_since is None:
            self.priming_since = now
        if now-self.priming_since >= .05 and self.target is None:
            self.target, self.sent_at = 3, now
            return True, 3
        # Keep holding the measured posture while Custom confirmation is pending.
        return True, None
