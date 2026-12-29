"""Final K1 walk arbitration in metres. No transport, localization or policy state."""

import math
from dataclasses import dataclass

from ..framework.navigation.planner import segment_clear
from ..framework.navigation.types import Obstacle
from ..framework.perception.brain.strategy.utils.visual_avoidance import clearance, collision_time


@dataclass(frozen=True, slots=True)
class WalkRequest:
    vx: float
    vy: float
    yaw: float
    arms: int = 0
    keeper: int = 0
    intercept: float = 0.0
    intercept_yaw: float = 0.0
    disable_standing: bool = False

    def send(self, backend):
        if self.intercept and not (self.arms or self.keeper):
            backend.set_velocity(
                self.vx, self.vy, self.yaw, intercept_seconds=self.intercept, intercept_yaw=self.intercept_yaw
            )
        elif self.disable_standing:
            backend.set_velocity(
                self.vx, self.vy, self.yaw, arm_clearance_mask=self.arms, disable_standing=True
            )
        elif self.arms or self.keeper:
            backend.set_velocity(
                self.vx, self.vy, self.yaw, arm_clearance_mask=self.arms, keeper_mask=self.keeper
            )
        else:
            backend.set_velocity(vx=self.vx, vy=self.vy, vyaw=self.yaw)


def legal_scale(ctx, decision, vx, vy):
    """Limit the actual steered segment too. Within a forbidden area allow escape."""
    f = getattr(ctx, "field", None)
    if not f or not getattr(ctx.match, "localization_valid", False):
        return 1.0
    pose = ctx.self_pose
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    dx, dy = 0.38 * (c * vx - s * vy), 0.38 * (s * vx + c * vy)
    radius = getattr(decision, "exclusion_radius", 0.0)
    ball = getattr(decision, "ball_obstacle", None)
    scale = 1.0
    # The ball can still be anywhere along either touchline. Apply the
    # restriction to the *steered* velocity too, after obstacle avoidance.
    side_limit = getattr(decision, "side_limit", None)
    if side_limit is not None:
        if abs(pose.y) > side_limit:
            if pose.y * dy >= 0.0 or abs(dx) > abs(dy):
                return 0.0
        elif dy:
            scale = min(scale, (side_limit - math.copysign(1.0, dy) * pose.y) / abs(dy))
    if ball is not None and radius:
        x, y = pose.x - ball.x, pose.y - ball.y
        approach = -x * dx - y * dy
        norm = dx * dx + dy * dy
        # Exact tangents can have a tiny inward component after rotation.
        if norm and approach > 1e-10:
            disc = approach**2 - norm * (x * x + y * y - radius**2)
            if disc > 0.0:
                scale = min(scale, max(0.0, (approach - math.sqrt(disc)) / norm))
    if getattr(decision, "own_half", False) and dx > 1e-10:
        scale = min(scale, max(0.0, -pose.x / dx))
    if getattr(decision, "exclude_box", False):
        front, side = f.length * 0.5 - f.penaltyAreaLength - 0.10, f.penaltyAreaWidth * 0.5 + 0.10
        # Slab intersection; no tunnelling through the corner of the box.
        enter, leave = 0.0, 1.0
        for gap, rate in ((pose.x - front, dx), (side - pose.y, -dy), (side + pose.y, dy)):
            if rate > 0:
                enter = max(enter, -gap / rate)
            elif rate < 0:
                leave = min(leave, -gap / rate)
            elif gap <= 0:
                leave = -1.0
        if enter < leave:
            if pose.x <= front or abs(pose.y) >= side:
                scale = min(scale, enter)
            elif dx >= 0 and pose.y * dy <= 0:
                scale = 0.0
    # The elected taker stages 0.60 m behind a touchline ball. Use the
    # same carpet envelope as waitingPose; never grant it to a defender.
    staging = getattr(decision, "staging", False)
    if staging or decision.skill in (b"ready", b"support", b"restart_position", b"guard"):
        margin = 0.70 if staging else 0.0
        for pos, delta, bound in (
            (pose.x, dx, f.length * 0.5 + margin),
            (pose.y, dy, f.width * 0.5 + margin),
        ):
            if pos * delta > 0.0:
                scale = min(scale, max(0.0, (bound - abs(pos)) / abs(delta)))
    return scale


class WalkPlanner:
    """Far-field visibility graph with a bounded set of detours; local braking always follows."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.target = self.waypoint = self.anchor = None
        self.side = 0
        self.circle_side = 0
        self.far = False
        self.progress_at = self.next_plan = self.escape_until = -math.inf

    def ready_arc(self, ctx, decision, obstacles):
        """Round the opponent's kickoff circle before final velocity clipping."""
        pose, target = ctx.self_pose, decision.target
        # A single waypoint with clear segments on both sides does not exist
        # when starting right on the circle. Follow the tangent as we move.
        radius = decision.exclusion_radius + 0.14
        origin = pose.x, pose.y
        end = target.x, target.y
        if pose.x * (target.x - pose.x) + pose.y * (target.y - pose.y) >= 0.0 or segment_clear(
            origin, end, [Obstacle(0.0, 0.0, radius)]
        ):
            self.circle_side = 0
            return None
        distance = math.hypot(*origin)
        radial = math.atan2(pose.y, pose.x)
        offset = math.pi / 2
        if distance > radius:
            offset += math.acos(radius / distance)
        else:
            # Leave the forbidden region, keeping some outward velocity
            # until the margin is restored. Never walk deeper into their half.
            offset -= 0.20
        preferred = self.circle_side or (1 if pose.x * target.y >= pose.y * target.x else -1)
        best, result = -math.inf, None
        for side in (preferred, -preferred):
            angle = radial + side * offset
            if pose.x >= 0.0 and math.cos(angle) > 0.0:
                angle = math.copysign(math.pi / 2, math.sin(angle))
            h = angle - pose.theta
            if legal_scale(ctx, decision, 0.6 * math.cos(h), 0.6 * math.sin(h)) < 0.99:
                continue
            score = min(1.2, clearance(obstacles, h)) + (0.45 if side == preferred else 0.0)
            if score > best:
                self.circle_side, best, result = side, score, h
        return result

    def heading(self, ctx, decision, obstacles, heading, speed):
        pose, target, now = ctx.self_pose, getattr(decision, "target", None), ctx.now
        if (
            target is None
            or decision.skill not in (b"ready", b"support", b"restart_position")
            or speed < 0.18
        ):
            self.reset()
            return heading, speed
        origin, end = (pose.x, pose.y), (target.x, target.y)
        if self.target is None or math.dist(end, self.target) > 0.45 or now < self.progress_at:
            self.reset()
            self.anchor, self.progress_at, self.target = origin, now, end
        if (
            decision.skill == b"ready"
            and getattr(decision, "own_half", False)
            and decision.exclusion_radius
            and ctx.match.localization_valid
        ):
            arc = self.ready_arc(ctx, decision, obstacles)
            if arc is not None:
                self.waypoint = None
                self.anchor, self.progress_at = origin, now
                return arc, min(speed, 0.85)
        distance = math.dist(origin, end)
        self.far = distance > (0.9 if self.far else 1.0)
        if not self.far or not obstacles:
            self.waypoint = None
            self.anchor, self.progress_at = origin, now
            return heading, speed
        if math.dist(self.anchor, origin) > 0.16:
            self.anchor, self.progress_at = origin, now
        elif now - self.progress_at > 1.4:
            self.waypoint = None
            self.side = 0
            self.progress_at = now
            self.escape_until = now + 0.25
        if now < self.escape_until:
            return self.escape(obstacles, heading)
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        disks = []
        for body in obstacles:
            x, y = body.center.x, body.center.y
            radius = body.bodyRadius + body.padding
            if x * x + y * y <= radius * radius or math.hypot(x, y) > distance + radius:
                continue
            disks.append(Obstacle(pose.x + c * x - s * y, pose.y + s * x + c * y, radius))
        if not disks or segment_clear(origin, end, disks):
            self.waypoint = None
            return heading, speed
        if self.waypoint and (
            math.dist(self.waypoint, origin) < 0.2
            or not segment_clear(origin, self.waypoint, disks)
            or not segment_clear(self.waypoint, end, disks)
        ):
            self.waypoint = None
        if self.waypoint is None and now >= self.next_plan:
            self.next_plan = now + 0.15
            tx, ty = (end[0] - pose.x) / distance, (end[1] - pose.y) / distance
            best = math.inf
            field = ctx.field
            # Keep far-field detours available on the same carpet as the
            # taker's staging planner. The normal field inset still applies to support.
            margin = 0.70 if getattr(decision, "staging", False) else -0.12
            for o in sorted(disks, key=lambda o: math.hypot(o.x - pose.x, o.y - pose.y))[:8]:
                for side in (-1, 1):
                    for extra in (0.18, 0.6):
                        d = side * (o.clearance + extra)
                        point = (o.x - ty * d, o.y + tx * d)
                        if field and (
                            abs(point[0]) > field.length / 2 + margin
                            or abs(point[1]) > field.width / 2 + margin
                        ):
                            continue
                        cost = (
                            math.dist(origin, point)
                            + math.dist(point, end)
                            + (0.40 if self.side == -side else 0.0)
                        )
                        if (
                            cost < best
                            and segment_clear(origin, point, disks)
                            and segment_clear(point, end, disks)
                        ):
                            best, self.waypoint, chosen = cost, point, side
            if self.waypoint:
                self.side = chosen
        if self.waypoint:
            x, y = self.waypoint
            return math.atan2(y - pose.y, x - pose.x) - pose.theta, min(speed, 1.1)
        return heading, speed

    @staticmethod
    def escape(obstacles, heading, contact=0):
        # No blind backing: prefer a clear sidestep away from the contact.
        if contact == 3:
            return heading, 0.0
        turns = (
            (-math.pi / 2,)
            if contact == 1
            else (math.pi / 2,)
            if contact == 2
            else (-math.pi / 2, math.pi / 2)
        )
        direction = max(turns, key=lambda h: clearance(obstacles, h))
        if clearance(obstacles, direction) < 0.50 or any(
            math.isfinite(collision_time(o, 0.0, math.copysign(0.22, direction))) for o in obstacles
        ):
            return heading, 0.0
        return direction, 0.22
