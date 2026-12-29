"""Track the ball and scan with the head."""

from __future__ import annotations

import math
from collections.abc import Callable

from ..context import Context
from ...utils.geometry import clamp, heading_to, normalize_rad
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ball_search import BallSearchController


def reacquisition_hint(ctx):
    """Return a shared head/body bearing and distance during a K1 tracking gap."""
    ball = ctx.ball
    if (not ball or not ball.is_known or ball.is_currently_detected
            or getattr(ball, "reference_odometry", None) is None or not ball.is_position_consistent
            or not ctx.game or ctx.game.is_set_play_active() or ctx.game.has_kicking_team()
            or ctx.game.is_penalty_shootout() or ctx.game.is_stopped()):
        return None
    # While local tracking still exists, only a newer independent report
    # may change the search sector. Never replace the local kick estimate.
    team, pose = ctx.team_ball, ctx.self_pose
    if (pose and ctx.match.localization_valid and team and team.is_known
            and not team.disagreement and team.confidence >= .25
            and 0. <= team.age <= .75 and team.age + .08 < ball.age):
        bearing = normalize_rad(heading_to(pose.x, pose.y, team.field_x, team.field_y) - pose.theta)
        return bearing, math.hypot(team.field_x - pose.x, team.field_y - pose.y)
    distance = math.hypot(ball.rel_x, ball.rel_y)
    if 0. <= ball.age < (1.8 if distance <= .7 else 1.2):
        # Bearings become singular when the prediction passes through the feet.
        return (math.atan2(ball.rel_y, ball.rel_x) if distance >= .10 else 0.), distance
    return None


class HeadController:
    """Track fresh boxes; otherwise reacquire the last direction or follow the shared search phase."""

    def __init__(self, rotate_head: Callable[[float, float], None], studio_k1: bool = False,
                 native_k1: bool = False) -> None:
        self._rotate_head = rotate_head
        self._studio_k1 = studio_k1
        self._native_k1 = native_k1
        self.pitch = 0.0
        self.yaw = 0.0
        self._scan_points = [(0.3, -0.8), (0.3, 0.8), (1.4, 0.8), (1.4, -0.8)]
        self._scan_segment = 0
        self._scan_elapsed = 0.0
        self._scan_segment_duration = 1.0
        self._field_segment = 0
        self._field_elapsed = 0.0
        self._reacquire_elapsed = 0.0
        self._pan_index = None
        self._pan_elapsed = 0.

    def _send_angles(self) -> None:
        if self._native_k1:
            # Keep the slewer's own state inside K1's joint limits, too.
            # Otherwise lifting the gaze from the feet spends ~0.23 s
            # unwinding pitch commands that the motion service clipped.
            self.pitch = clamp(self.pitch, -0.29, 0.89)
            self.yaw = clamp(self.yaw, -math.pi / 3, math.pi / 3)
        elif self._studio_k1:
            self.pitch = clamp(self.pitch, -0.349, 0.855)
            self.yaw = clamp(self.yaw, -1.0, 1.0)
        self._rotate_head(self.pitch, self.yaw)

    def track_ball(self, ctx: Context, search: BallSearchController | None = None) -> None:
        ball = ctx.ball
        if self._native_k1:
            self._track_k1(ctx, search)
            return
        if ball is None or not ball.is_known or not ball.is_currently_detected:
            self._reacquire_elapsed += max(0.0, ctx.dt)
            if search is not None:
                if search.active:
                    if search.phase == "sweep" or ctx.self_pose is None:
                        pitch = 0.85 - 0.55 * math.cos(math.pi * search.elapsed)
                        self._move_towards(pitch, 0.0, ctx.dt)
                        return
                    if search.focus is not None:
                        self._look_at(ctx, search.focus.x, search.focus.y, search.elapsed)
                        return
                remembered = ctx.ball_memory
                if remembered is not None and ctx.self_pose is not None:
                    self._look_at(ctx, remembered.field_x, remembered.field_y, self._reacquire_elapsed)
                    return
            self._scan(ctx.dt)
            return
        self._reacquire_elapsed = 0.0
        if self._studio_k1 and math.hypot(ball.rel_x, ball.rel_y) <= 0.7:
            self._look_relative(ctx, ball.rel_x, ball.rel_y)
            return
        detection = ball.detection2d
        camera = ctx.camera
        if camera is not None and detection is not None:
            position = detection.bbox.center.position
            center_x, center_y = float(position.x), float(position.y)
            if 0.0 <= center_x <= camera.width and 0.0 <= center_y <= camera.height:
                error_x = center_x - camera.width / 2.0
                error_y = center_y - camera.height / 2.0
                if abs(error_x) < camera.width * 0.1 and abs(error_y) < camera.height * 0.1:
                    return
                self.yaw = max(-1.4, min(1.4, self.yaw - 0.05 * error_x * camera.rad_per_pixel_x))
                self.pitch = max(-0.1, min(1.4, self.pitch + 0.05 * error_y * camera.rad_per_pixel_y))
                self._send_angles()
                return
        # Simulated detections may lack camera_info. Avoid scanning a known ball out of view.
        if all(math.isfinite(value) for value in (ball.rel_x, ball.rel_y)):
            self._look_relative(ctx, ball.rel_x, ball.rel_y)

    def track_studio(self, ctx):
        """Keep close touches in view and scan around a fresh clue after a miss."""
        ball = ctx.ball
        if ball and ball.is_known and ball.is_currently_detected:
            distance = math.hypot(ball.rel_x, ball.rel_y)
            speed = math.hypot(ball.vel_x, ball.vel_y)
            # Leading by 200 ms can look behind the robot on an incoming pass.
            lead = min(.14, .20 * max(0., distance - .55) / max(.1, speed))
            self.look_at_field_point(ctx, ball.field_x + lead * ball.vel_x, ball.field_y + lead * ball.vel_y)
            return
        self._reacquire_elapsed += max(0., ctx.dt)
        hint = reacquisition_hint(ctx)
        if hint is not None:
            self._inspect_bearing(ctx, *hint, self._reacquire_elapsed)
            return
        memory = ctx.ball_memory
        if ctx.self_pose and memory and memory.is_known and 0. <= memory.age < 1.2:
            self._inspect(ctx, memory.field_x, memory.field_y, self._reacquire_elapsed)
        else:
            self._scan_k1(ctx)

    def _track_k1(self, ctx, search):
        ball = ctx.ball
        age = ball.age if ball and ball.is_known else math.inf
        if 0. <= age <= .35 and math.isfinite(math.hypot(ball.rel_x, ball.rel_y)):
            # The local filter already predicts to the decision time. Preserve
            # the current bearing at the feet and during a brief occlusion.
            x, y = ball.rel_x, ball.rel_y
            if ball.is_currently_detected and ctx.self_pose is not None:
                speed = math.hypot(ball.vel_x, ball.vel_y)
                distance = math.hypot(x, y)
                if math.isfinite(speed) and speed > .1 and distance > .5:
                    # A fast incoming ball must not lead the gaze through the
                    # robot. Limit the additional lead to ~11.5 degrees.
                    dt = min(.14, .20 * (distance - .5) / speed)
                    c, s = math.cos(ctx.self_pose.theta), math.sin(ctx.self_pose.theta)
                    x += dt * (c * ball.vel_x + s * ball.vel_y)
                    y += dt * (c * ball.vel_y - s * ball.vel_x)
            self._pan_index = None
            self._reacquire_elapsed = 0.
            self._look_relative(ctx, x, y)
            return

        self._reacquire_elapsed += max(0., ctx.dt)
        if search and search.active and (search.phase == "sweep" or ctx.self_pose is None):
            # Body sweeps azimuth; cover near and far without dwelling at
            # the lower neck stop for half the cycle.
            self._pan_index = None
            self._move_towards(.51 - .32 * math.cos(math.pi * search.elapsed), 0., ctx.dt)
            return

        # A waypoint is a direction to inspect, not a new local sighting.
        hint = ctx.ball_memory
        tracked = reacquisition_hint(ctx)
        if tracked is not None and not (search and search.active):
            self._inspect_bearing(ctx, *tracked, self._reacquire_elapsed)
        elif (ctx.self_pose is not None and hint and 0. <= hint.age <= .35
                and hint.source in ("self", "self_memory")):
            self.look_at_field_point(ctx, hint.field_x, hint.field_y)
        elif search and search.active and search.focus is not None:
            self._inspect(ctx, search.focus.x, search.focus.y, search.elapsed, search.focus_bearing)
        elif ctx.self_pose is not None and hint and 0. <= hint.age < min(age, 1.2):
            self._inspect(ctx, hint.field_x, hint.field_y, self._reacquire_elapsed)
        elif ctx.self_pose is not None and .35 < age < 1.2:
            self._inspect(ctx, ball.field_x, ball.field_y, self._reacquire_elapsed)
        else:
            self._scan_k1(ctx)

    def _inspect(self, ctx, x, y, elapsed, bearing=None):
        pose = ctx.self_pose
        if bearing is None:
            bearing = normalize_rad(heading_to(pose.x, pose.y, x, y) - pose.theta)
        distance = math.hypot(x - pose.x, y - pose.y)
        self._inspect_bearing(ctx, bearing, distance, elapsed)

    def _inspect_bearing(self, ctx, bearing, distance, elapsed):
        self._pan_index = None
        # Center the sweep *inside* the reachable interval. A clue behind
        # the shoulder used to leave the head fixed against the yaw stop.
        phase = math.tau * elapsed / 1.4
        if distance <= .7:
            # HandleStrikerLostBall: inspect both sides at the feet first.
            self._move_towards(.86, clamp(bearing, -.58, .58) + .43 * math.sin(phase), ctx.dt)
        else:
            pitch = clamp(self._pitch_for_distance(distance), .20, .78)
            yaw = clamp(bearing, -.73, .73)
            self._move_towards(pitch + .10 * math.sin(phase),
                               yaw + .26 * math.sin(phase), ctx.dt)

    def _scan_k1(self, ctx):
        # Alternate wide and narrow pans at two depths, with a short dwell
        # for sharp exposures. Start on the side where tracking was lost.
        points = ((.23, .90), (.71, -.22), (.23, -.90), (.71, .22))
        if self._pan_index is None:
            self._pan_index = 0 if self.yaw >= 0 else 2
            self._pan_elapsed = 0.
        pitch, yaw = points[self._pan_index]
        self._move_towards(pitch, yaw, ctx.dt)
        if abs(yaw - self.yaw) < .04 and abs(pitch - self.pitch) < .04:
            self._pan_elapsed += clamp(ctx.dt, 0., .10)
            odometry = ctx.get("reference.odometry")
            angles = odometry[-1].get("head_angles") if odometry else None
            # Give a lagging joint time to arrive, but never block the next
            # pan waiting for a stale sensor or an unreachable target.
            reached = angles and abs(angles[0] - yaw) < .09
            if self._pan_elapsed >= (.16 if reached or not angles else .30):
                self._pan_index = (self._pan_index + 1) % len(points)
                self._pan_elapsed = 0.

    def look_at_field_point(self, ctx: Context, x: float, y: float) -> None:
        if ctx.self_pose is not None:
            self._pan_index = None
            self._reacquire_elapsed = 0.
            self._look_at(ctx, x, y, 0.)

    def track_pass_ball(self, ctx: Context, x: float, y: float) -> None:
        pose = ctx.self_pose
        if pose is None:
            return
        dx, dy = x - pose.x, y - pose.y
        if self._native_k1:
            self.look_at_field_point(ctx, x, y)
            return
        self.yaw = clamp(normalize_rad(math.atan2(dy, dx) - pose.theta), -1.2, 1.2)
        self.pitch = math.atan2(0.90, max(0.18, math.hypot(dx, dy)))
        self._send_angles()

    def _look_relative(self, ctx: Context, x: float, y: float) -> None:
        self._move_towards(
            self._pitch_for_distance(math.hypot(x, y)),
            clamp(math.atan2(y, x), -1.2, 1.2), ctx.dt,
        )

    @staticmethod
    def _pitch_for_distance(distance: float) -> float:
        # Fallback height estimates without intrinsics: camera 0.85 m, ball center 0.10 m.
        return clamp(math.atan2(0.75, max(0.1, distance - 0.1)), 0.1, 1.35)

    def _look_at(self, ctx: Context, x: float, y: float, elapsed: float) -> None:
        bearing = normalize_rad(heading_to(
            ctx.self_pose.x, ctx.self_pose.y, x, y,
        ) - ctx.self_pose.theta)
        # Subtract body yaw from field bearing to keep looking at the same area while turning.
        yaw = clamp(bearing + 0.18 * math.sin(2.0 * math.pi * elapsed / 1.2), -1.2, 1.2)
        distance = math.hypot(x - ctx.self_pose.x, y - ctx.self_pose.y)
        pitch = self._pitch_for_distance(distance)
        pitch += 0.10 * math.sin(2.0 * math.pi * elapsed / 1.2)
        self._move_towards(pitch, yaw, ctx.dt)

    def _move_towards(self, pitch: float, yaw: float, dt: float) -> None:
        # Start at the commanded angle to avoid a jump from tracking to scanning.
        if self._native_k1:
            dt = min(dt, .10)
        step = 2.0 * max(0.0, dt)
        self.pitch += clamp(pitch - self.pitch, -step, step)
        self.yaw += clamp(yaw - self.yaw, -step, step)
        self._send_angles()

    def scan_field(self, ctx: Context) -> None:
        """Scan field landmarks in 1.2 s segments even when the ball is visible."""
        points = [(0.2, -0.8), (0.2, 0.8), (0.6, 0.8), (0.6, -0.8)]
        self._field_elapsed += max(0.0, ctx.dt)
        while self._field_elapsed >= 1.2:
            self._field_elapsed -= 1.2
            self._field_segment = (self._field_segment + 1) % len(points)
        self._rotate_between(points, self._field_segment, self._field_elapsed / 1.2, ctx.dt)

    def _scan(self, dt: float) -> None:
        duration = self._scan_segment_duration
        self._scan_elapsed += max(0.0, dt)
        while self._scan_elapsed >= duration:
            self._scan_elapsed -= duration
            self._scan_segment = (self._scan_segment + 1) % len(self._scan_points)
        ratio = (1.0 - math.cos(math.pi * self._scan_elapsed / duration)) / 2.0
        self._rotate_between(self._scan_points, self._scan_segment, ratio, dt)

    def _rotate_between(self, points, segment, ratio, dt) -> None:
        start = points[segment]
        end = points[(segment + 1) % len(points)]
        pitch = start[0] + (end[0] - start[0]) * ratio
        yaw = start[1] + (end[1] - start[1]) * ratio
        if self._native_k1:
            self._move_towards(pitch, yaw, dt)
            return
        self.pitch, self.yaw = pitch, yaw
        self._send_angles()
