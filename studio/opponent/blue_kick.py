"""Correct and trace delayed K1 ball measurements on the Studio away team."""
from collections import deque
from math import cos, hypot, isfinite, remainder, sin, tau
from threading import Lock


NEAR_MM = 600
FADE_MM = 200
MAX_AGE_MS = 350


def _sole_projection(joints, hip, axis):
    """Project a K1 sole onto one axis in mm. See bhuman_motion/core.cpp
    forwardKinematics() for the corresponding joint sequence and offsets.
    """
    x, y, z = axis
    position = hip * y
    for i, angle in enumerate(joints):
        c, s = cos(angle), sin(angle)
        if i in (0, 3, 4):  # hip, knee and ankle pitch
            x, z = c*x - s*z, s*x + c*z
        elif i in (1, 5):  # hip and ankle roll
            y, z = c*y + s*z, -s*y + c*z
        else:              # hip yaw
            x, y = c*x + s*y, -s*x + c*y
        if i == 0:
            position += 12*x - 26*z
        elif i == 2:
            position -= 14*x + 165.5*z
        elif i == 3:
            position -= 245.19*z
    return position - 38*z, x, y


def _feet(joints, rpy, target_yaw):
    """Sole separation along the final Y axis and lowest-corner height difference."""
    roll, pitch, yaw = rpy
    sr, cr, sp, cp = sin(roll), cos(roll), sin(pitch), cos(pitch)
    s, c = sin(yaw - target_yaw), cos(yaw - target_yaw)
    # Second and third rows of Rz(yaw - target_yaw) Ry(pitch) Rx(roll).
    lateral = (s*cp, s*sp*sr + c*cr, s*sp*cr - c*sr)
    vertical = (-sp, cp*sr, cp*cr)

    def foot(q, hip):
        height, x, y = _sole_projection(q, hip, vertical)
        lowest = height + min(-66.5*x, 118.5*x) - 35*abs(y)
        return _sole_projection(q, hip, lateral)[0], lowest

    left, lh = foot(joints[:6], 96)
    right, rh = foot(joints[6:], -96)
    return left - right, lh - rh


class BlueBallMotion:
    """Estimate lateral self-motion from image exposure to sensor receipt."""

    def __init__(self):
        self.history = deque(maxlen=64)
        self.lock = Lock()

    def observe(self, ms, joints, rpy, upright):
        # Run forward kinematics only on demand in the camera thread.
        with self.lock:
            if not upright or len(joints) != 22 or len(rpy) != 3:
                self.history.clear()
                return
            if self.history and ms < self.history[-1][0]:
                self.history.clear()
            if not self.history or ms - self.history[-1][0] >= 10:
                self.history.append((ms, joints[10:22], tuple(rpy)))

    def correction(self, stamp, clock, xy):
        x, y = xy
        distance = hypot(x, y)
        if not distance < NEAR_MM + FADE_MM or not 20 < clock - stamp <= MAX_AGE_MS:
            return 0., 0
        with self.lock:
            frames = [f for f in self.history if f[0] <= clock]
        if not frames or frames[0][0] > stamp or clock - frames[-1][0] > 50:
            return 0., 0
        start = max(i for i, frame in enumerate(frames) if frame[0] <= stamp)
        frames = frames[start:]
        age = frames[-1][0] - stamp
        if len(frames) < 2 or age <= 20:
            return 0., 0

        target_yaw = frames[-1][2][2]
        if not isfinite(target_yaw):
            return 0., 0
        angle = frames[0][2][2] - target_yaw
        translation = 0.
        for i, (ms, joints, rpy) in enumerate(frames):
            if not all(map(isfinite, rpy)) or not all(map(isfinite, joints)):
                return 0., 0
            span, height = _feet(joints, rpy, target_yaw)
            if i:
                delta = ms - prev_ms
                turn = remainder(rpy[2] - prev_yaw, tau)
                # Reject discontinuities and long gaps instead of extrapolating.
                if delta > 55 or abs(turn) > .01*delta or abs(span - prev_span) > 6*delta:
                    return 0., 0
                ratio = min(1., (ms - stamp) / delta)
                if i == 1:
                    angle += turn*(1. - ratio)
                # Studio's origin is the midpoint of both soles. Assuming a
                # stationary support foot, half the swing-foot travel moves it.
                contact = (height + prev_height) * .5
                if abs(contact) > 1:
                    translation += .5*(span - prev_span)*ratio*(1 if contact > 0 else -1)
            prev_ms, prev_yaw, prev_span, prev_height = ms, rpy[2], span, height

        dy = sin(angle)*x + (cos(angle) - 1.)*y - translation
        weight = min(1., (NEAR_MM + FADE_MM - distance)/FADE_MM, (age - 20)/40)
        return weight * max(-100., min(100., dy)), age


class BlueKickAdapter:
    # The native bridge offsets simulation timestamps so zero still means "never".
    NATIVE_EPOCH = 100000

    def __init__(self, compensate=True):
        self.motion = BlueBallMotion() if compensate else None
        self.frames = deque(maxlen=64)
        self.lock = Lock()
        self.last_near = None
        self.last_sample = None
        self.last_kick = 0
        self.kicking = False
        self.ball_motion_stamp = None

    def record(self, stamp, clock, ball_xy):
        # The final K1 kick policy consumes ball XY directly. Other walking
        # paths already transform the ball into their current odometry frame.
        with self.lock:
            previous = self.ball_motion_stamp
        dy, age = 0., 0
        if self.motion and ball_xy and previous is not None and 0 < stamp - previous <= MAX_AGE_MS:
            dy, age = self.motion.correction(stamp, clock, ball_xy)
        with self.lock:
            self.frames.append((stamp, ball_xy, clock - stamp, dy, age))
        return (ball_xy[0], ball_xy[1] + dy) if ball_xy else None

    def sample(self, state, clock_ms):
        stamp = state["time"] - self.NATIVE_EPOCH
        tracking = state["motion"] in ("walkToBallAndKick", "dribble")
        with self.lock:
            self.ball_motion_stamp = stamp if tracking else None
            frame = next((frame for frame in reversed(self.frames) if frame[0] == stamp), None)
        xy = frame[1] if frame else None
        if xy is not None and hypot(*xy) < NEAR_MM + FADE_MM:
            self.last_near = stamp
        near = self.last_near is not None and 0 <= stamp - self.last_near <= 500
        event = state["lastKick"] != self.last_kick or state["inWalkKick"] != self.kicking
        self.last_kick = state["lastKick"]
        self.kicking = state["inWalkKick"]
        if not event:
            if not self.kicking and not (near and tracking):
                return None
            if self.last_sample is not None and 0 <= stamp - self.last_sample < 100:
                return None
        self.last_sample = stamp
        return dict(simMs=stamp, frameMatched=frame is not None,
                    rawBallMm=[round(v, 1) for v in xy] if xy is not None else None,
                    receiveAgeMs=frame[2] if frame else None,
                    correctionYMm=round(frame[3], 1) if xy is not None else None,
                    appliedAgeMs=frame[4] if xy is not None else None,
                    frameAgeMs=clock_ms - stamp if clock_ms is not None else None,
                    seenAgeMs=state["time"] - state["ballLastSeen"] if state["ballLastSeen"] else None,
                    state=state["state"], motion=state["motion"], phase=state["phase"], inWalkKick=self.kicking,
                    lastKickMs=self.last_kick - self.NATIVE_EPOCH if self.last_kick else None)
