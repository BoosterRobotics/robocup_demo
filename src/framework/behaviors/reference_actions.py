"""Reference RobotFindBall, MoveToPoseOnField2 and Chase execution."""

import math
import time

from ...match.movement import WalkPlanner, WalkRequest, legal_scale
from ...utils.geometry import normalize_rad
from .head_control import reacquisition_hint
from ..perception.brain.reference_perception.timeline import relative
from ..perception.brain.reference_perception.physics import BALL_RADIUS
from ..perception.brain.strategy.utils import restart_touch, visual_avoidance, team_play


def clamp(value, limit):
    return max(-limit, min(limit, value))


def kick_geometry(ctx, decision):
    """Body-relative kick heading and goal point, used by both K1 transports."""
    ball, pose = ctx.ball, ctx.self_pose
    heading = decision.kick_heading
    if heading is None:
        heading = math.atan2(decision.target.y - ball.field_y, decision.target.x - ball.field_x)
    gx, gy, _ = relative((pose.x, pose.y, pose.theta), (decision.target.x, decision.target.y, 0.))
    return normalize_rad(heading - pose.theta), (gx, gy)


class ReferenceLocomotion:
    def __init__(self):
        self.planner = WalkPlanner()
        self.last_contact = -math.inf
        self.contact_until = -math.inf
        self.contact_side = 0
        self.action = None
        self.long_range = True
        self.turn_to_path = False
        self.turn = 1.0
        self.last_search = -math.inf
        self.last_ball_yaw = 0.0
        self.chase_direct = True
        self.circle_direction = 1.0
        self.avoid_side = 0
        self.ready_side_until = 0.
        self.intercept_clear = True
        self.arm_mask = self.keeper_mask = 0

    def obstacles(self, ctx, avoid_ball=False, ball_obstacle=None, *, ready=False, teammates=()):
        pose = (ctx.self_pose.x, ctx.self_pose.y, ctx.self_pose.theta)
        obstacles = []

        c, sn = math.cos(pose[2]), math.sin(pose[2])

        def add(x, y, radius, padding, fallen=False, fixed=False, vx=0., vy=0.):
            x, y, _ = relative(pose, (x, y, 0.0))
            obstacles.append(
                visual_avoidance.Obstacle(
                    team_play.Point(x, y), radius, padding, fallen, fixed,
                    c * vx + sn * vy, c * vy - sn * vx,
                )
            )

        for track in ctx.get("reference.tracks", ()):
            obstacles.extend(visual_avoidance.local_bodies(track, ctx.self_pose, ready=ready))
        if not ready and ctx.match.localization_valid:
            for mate in teammates:
                if (not mate.trusted or not 0. <= ctx.now - mate.stamp <= .55
                        or math.hypot(mate.x - pose[0], mate.y - pose[1]) > 3.):
                    continue
                x, y, _ = relative(pose, (mate.x, mate.y, 0.))
                if any(math.hypot(o.center.x - x, o.center.y - y) < .42 for o in obstacles):
                    continue
                add(mate.x, mate.y, .27, .23, vx=mate.vx, vy=mate.vy)
        if ready and ctx.match.localization_valid:
            # A trunk may leave the camera while the head turns. Supplement
            # visual tracks, never require a peer packet to avoid a body.
            now = round(ctx.now * 1e9) if ctx.get("studio.simulation") else time.monotonic_ns()
            for mate in ctx.teammates.values():
                if (mate.available and mate.received_monotonic_ns
                        and 0 <= now - mate.received_monotonic_ns <= 650_000_000
                        and math.hypot(mate.pose_x - pose[0], mate.pose_y - pose[1]) < 3.):
                    x, y, _ = relative(pose, (mate.pose_x, mate.pose_y, 0.))
                    if not any(math.hypot(o.center.x - x, o.center.y - y) < .42 for o in obstacles):
                        add(mate.pose_x, mate.pose_y, .34, .36)
        if ctx.field is not None and ctx.match.localization_valid:
            obstacles.extend(visual_avoidance.goal_frame(ctx.self_pose, ctx.field))
        if avoid_ball and ball_obstacle is not None:
            if math.hypot(ball_obstacle.x - pose[0], ball_obstacle.y - pose[1]) < 2.5:
                add(ball_obstacle.x, ball_obstacle.y, BALL_RADIUS, 0.30)
                obstacles[-1].virtual = True
        elif (
            avoid_ball
            and ctx.ball is not None
            and ctx.ball.is_known
            and math.hypot(ctx.ball.rel_x, ctx.ball.rel_y) < 2.5
        ):
            add(ctx.ball.field_x, ctx.ball.field_y, BALL_RADIUS, 0.30)
            obstacles[-1].virtual = True
        return obstacles

    def steer(self, ctx, decision, vx, vy, yaw):
        speed = math.hypot(vx, vy)
        if getattr(decision, "limited", False):
            speed, yaw = min(.35, speed), clamp(yaw, .6)
            if speed <= .05:
                return 0., 0., yaw
        self.intercept_clear = True
        receiving_step = decision.skill == b"receive" and decision.intercept_seconds > 0.
        ready = decision.skill == b"ready"
        obstacles = (self.obstacles(ctx, decision.avoid_ball, decision.ball_obstacle, ready=ready,
                                    teammates=getattr(decision, "teammates", ()))
                     if speed > 0.05 or receiving_step or abs(yaw) > .10 or getattr(decision,"keeper_mask",0) else [])
        self.arm_mask = visual_avoidance.nearbyArms(obstacles, yaw)
        if self.arm_mask:
            self.intercept_clear = False
        if receiving_step and ctx.ball is not None:
            ball = team_play.Point(ctx.ball.rel_x, ctx.ball.rel_y)
            self.intercept_clear = not (self.arm_mask
                                        or visual_avoidance.ballApproachSide(obstacles, ball))
        if speed > 0.05:
            heading = math.atan2(vy, vx)
            if not getattr(decision, "limited", False):
                heading,speed = self.planner.heading(ctx,decision,obstacles,heading,speed)
            if decision.skill==b"support" and speed>.55 and not getattr(decision,"limited",False):
                bearing=math.remainder(heading,math.tau)
                self.turn_to_path = bool(
                    abs(bearing) > (.45 if self.turn_to_path else .85)
                    and math.hypot(decision.target.x-ctx.self_pose.x, decision.target.y-ctx.self_pose.y)>1.3)
                if self.turn_to_path:
                    yaw=clamp(bearing,1.35)
                    speed=min(speed,.32 if abs(bearing)>1.3 else .60)
            status = ctx.get("reference.status") or {}
            if (isinstance(status,dict) and status.get("arm_contact_response") and
                    0. <= ctx.now - status.get("stamp_ns",0)*1e-9 <= .12 and
                    decision.skill in (b"support",b"ready",b"restart_position")
                    and not getattr(decision,"limited",False)):
                contact = status.get("arm_contact",0)
                if contact and ctx.now-self.last_contact>2.:
                    self.contact_side, self.last_contact = contact, ctx.now
                    self.contact_until = ctx.now + .28
                if 0 <= self.contact_until-ctx.now <= .28:
                    heading,speed = self.planner.escape(obstacles,heading,self.contact_side)
                    yaw = 0.
                    self.intercept_clear=False
                    self.arm_mask |= self.contact_side

            fallen_near = any(o.fallen and math.hypot(o.center.x, o.center.y) < 2.4 for o in obstacles)
            if ready or fallen_near:
                # Keep looking ahead while braking. At 2 m/s the native
                # acceleration ramp cannot follow a last-metre sidestep.
                gap = visual_avoidance.clearance(obstacles, heading)
                speed = min(speed, 1.2, .36 + .60 * max(0., gap - .15))
            if self.avoid_side and ctx.now > self.ready_side_until:
                self.avoid_side = 0
            # A local detour must not undo the circle tangent and then be
            # clipped to zero by the final own-half / exclusion check.
            def legal_heading(h):
                return legal_scale(ctx, decision, .25 * math.cos(h), .25 * math.sin(h)) > .99

            route = visual_avoidance.steer(
                obstacles,
                heading,
                max(1.6, speed) if ready else speed,
                self.avoid_side,
                keep_side=ready or fallen_near,
                allowed=legal_heading if ready else None,
            )
            if route.side:
                self.ready_side_until = ctx.now + .45
                self.avoid_side = route.side
            self.intercept_clear = self.intercept_clear and route.side == 0 and route.scale >= 0.95
            vx, vy = speed * route.scale * math.cos(
                route.heading
            ), speed * route.scale * math.sin(route.heading)
            if ready or fallen_near or any(o.fixed for o in obstacles):
                for obstacle in obstacles:
                    if not ready and not obstacle.fallen and not obstacle.fixed:
                        continue
                    p = obstacle.center
                    distance = math.hypot(p.x, p.y)
                    if distance < .01:
                        return 0., 0., 0.
                    closing = (vx * p.x + vy * p.y) / distance
                    reserve = distance - obstacle.bodyRadius - obstacle.padding
                    limit = min(max(0., reserve * .85), visual_avoidance.braking_speed(reserve))
                    if closing > limit:
                        # Brake both axes together, preserving the checked ray.
                        scale = limit / closing
                        vx, vy = vx * scale, vy * scale
        else:
            self.avoid_side = 0
        # Recheck the actual command after READY braking and axis limits.
        scale = max(1., abs(vx) / 2., abs(vy) / 1.5)
        vx, vy = vx / scale, vy / scale
        if decision.skill == b"support" and abs(vy) > .45 and abs(yaw) > .30:
            # At large lateral velocity the swing leg also has to turn the
            # trunk. Limit the combined demand without changing the safe ray.
            limit = max(.50, 1.05 - .38 * abs(yaw))
            lateral_scale = min(1., limit / abs(vy))
            vx, vy = lateral_scale*vx, lateral_scale*vy
        moving = [o for o in obstacles if o.vx or o.vy]
        factor = visual_avoidance.safe_scale(moving, vx, vy)
        if factor < 1. or scale > 1. or (receiving_step and any(
                math.hypot(o.center.x, o.center.y) < 1.2 for o in moving)):
            self.intercept_clear = False
        vx, vy = factor * vx, factor * vy
        if decision.skill == b"support" and decision.restart_ball_path is not None:
            if not restart_touch.safeSupport(team_play.Point(vx, vy), *decision.restart_ball_path):
                return 0.0, 0.0, 0.0
        scale = legal_scale(ctx,decision,vx,vy)
        if scale < 1.:
            self.intercept_clear = False
        if self.arm_mask and abs(yaw)>.6 and any(
                not o.virtual and math.hypot(o.center.x,o.center.y)-o.bodyRadius < .20 for o in obstacles):
            yaw=clamp(yaw,.6)
        return clamp(scale*vx, 2.0), clamp(scale*vy, 1.5), clamp(yaw, 1.8)

    def request(self,ctx,decision):
        vx,vy,yaw=self.tick(ctx,decision)
        intercept = decision.intercept_seconds if self.intercept_clear and not decision.limited else 0.
        keeper = decision.keeper_mask if decision.skill==b"guard" and not intercept and not self.arm_mask else 0
        # Zweikampf::disableStanding: keep gait phase alive at the
        # goal-side pose, without manufacturing a velocity through a guard.
        ready_step = (decision.skill == b"duel_block" and not decision.limited
                      and ctx.match.localization_valid and ctx.ball and ctx.ball.is_known
                      and getattr(ctx.ball, "reference_usable", False) and 0. <= ctx.ball.age < .23
                      and math.hypot(ctx.ball.rel_x, ctx.ball.rel_y) <= 1.5
                      and visual_avoidance.can_step_in_place(
                          self.obstacles(ctx, teammates=decision.teammates)))
        return WalkRequest(vx,vy,yaw,self.arm_mask,keeper,intercept,
                           normalize_rad(decision.target.theta-ctx.self_pose.theta), bool(ready_step))

    def tick(self, ctx, decision):
        self.intercept_clear = True
        self.arm_mask = self.keeper_mask = 0
        skill = decision.skill.decode("ascii")
        if skill != "support":
            self.turn_to_path = False
        ball = ctx.ball
        if ball and ball.is_known:
            self.last_ball_yaw = math.atan2(ball.rel_y, ball.rel_x)
        if skill == "search":
            # KICK, HOLD and phased search bypass tick(). An unchanged
            # self.action therefore does not imply continuous observation.
            k1 = ball and getattr(ball, "reference_odometry", None) is not None
            entering = self.action != "search" or (k1 and not 0. <= ctx.now - self.last_search <= .3)
            if entering:
                self.turn = 1.0 if self.last_ball_yaw > 0.0 else -1.0
            self.action = "search"
            if k1:
                self.last_search = ctx.now
            if ball and ball.is_currently_detected:
                return 0.0, 0.0, 0.0
            limited = getattr(decision, "limited", False)
            yaw = (.5 if limited else .8) * self.turn
            hint = reacquisition_hint(ctx) if k1 and not limited else None
            if hint is not None:
                bearing, _ = hint
                if abs(bearing) < .22:
                    yaw = 0.  # let the head inspect both sides of the last sighting
                else:
                    if entering or abs(bearing) < math.pi - .2:
                        self.turn = math.copysign(1., bearing)
                    yaw = self.turn * min(.8, abs(bearing))
            bodies = self.obstacles(ctx)
            if k1 and any(not o.virtual and math.hypot(o.center.x, o.center.y) - o.bodyRadius < .20
                          for o in bodies):
                yaw = 0.
            self.arm_mask = visual_avoidance.nearbyArms(bodies, yaw)
            return 0.0, 0.0, yaw
        self.action = skill
        if skill == "return_infield":
            f, p = ctx.field, ctx.self_pose
            # GoBackInField's valve defaults to zero.
            direction = (
                -math.pi
                if p.x > f.length * 0.5
                else (
                    0.0
                    if p.x < -f.length * 0.5
                    else (
                        -math.pi * 0.5
                        if p.y > f.width * 0.5
                        else math.pi * 0.5 if p.y < -f.width * 0.5 else None
                    )
                )
            )
            if direction is None:
                return 0.0, 0.0, 0.0
            return self.steer(
                ctx,
                decision,
                0.4 * math.cos(direction - p.theta),
                0.4 * math.sin(direction - p.theta),
                0.0,
            )
        if skill == "chase":
            if (
                not ball
                or not ball.is_known
                or abs(ball.field_x) > ctx.field.length * 0.5 + 3.0
                or abs(ball.field_y) > ctx.field.width * 0.5 + 1.5
            ):
                return 0.0, 0.0, 0.0
            p = ctx.self_pose
            distance = math.hypot(ball.rel_x, ball.rel_y)
            penalty = bool(
                ctx.game
                and (ctx.game.is_penalty_kick() or ctx.game.is_penalty_shootout())
            )
            approach, safe, speed_limit, yaw_limit = (
                (0.45, 0.4, 0.35, 0.6) if penalty else (0.1, 0.5, 2.0, 1.8)
            )
            kick = math.atan2(
                decision.target.y - ball.field_y, decision.target.x - ball.field_x
            )
            bearing = p.theta + math.atan2(ball.rel_y, ball.rel_x)
            error = math.remainder(kick - bearing, 2.0 * math.pi)
            self.chase_direct = abs(error) < math.pi * 0.5 * (
                1.2 if self.chase_direct else 1.0
            )
            if self.chase_direct:
                tx, ty = ball.field_x - approach * math.cos(
                    kick
                ), ball.field_y - approach * math.sin(kick)
            else:
                back = math.atan2(p.y - ball.field_y, p.x - ball.field_x)
                self.circle_direction = (
                    1.0
                    if math.remainder(back - kick, 2.0 * math.pi)
                    > -0.2 * self.circle_direction
                    else -1.0
                )
                tangent = back + self.circle_direction * math.acos(
                    min(1.0, safe / max(distance, 1e-5))
                )
                tx, ty = ball.field_x + safe * math.cos(
                    tangent
                ), ball.field_y + safe * math.sin(tangent)
            x, y, _ = relative((p.x, p.y, p.theta), (tx, ty, 0.0))
            yaw = math.atan2(y, x)
            if abs(yaw) < 0.1 and distance > 2.0:
                turn = 0.0
            else:
                turn = yaw
            vx = min(
                min(0.6, speed_limit) if distance < 2.0 else speed_limit, distance
            ) / (1.0 + math.exp(3.0 * abs(turn) - 3.0))
            return self.steer(ctx, decision, vx, 0.0, clamp(turn, yaw_limit))
        if decision.paced:
            vx, vy, yaw = (
                decision.velocity.x,
                decision.velocity.y,
                decision.velocity.theta,
            )
            # A READY slot can be within the arrival tolerance while our
            # footprint is still in the opponent's kickoff circle.
            if (skill == "ready" and decision.own_half and decision.exclusion_radius
                    and not decision.limited and ctx.match.localization_valid
                    and vx == vy == yaw == 0.):
                p, target = ctx.self_pose, decision.target
                if math.hypot(p.x, p.y) < decision.exclusion_radius < math.hypot(target.x, target.y):
                    dx, dy, _ = relative((p.x, p.y, p.theta), (target.x, target.y, target.theta))
                    scale = min(1., .35 / math.hypot(dx, dy))
                    vx, vy = dx * scale, dy * scale
        else:
            p, target = ctx.self_pose, decision.target
            x, y, turn = relative(
                (p.x, p.y, p.theta), (target.x, target.y, target.theta)
            )
            turn = math.remainder(turn, 2.0 * math.pi)
            distance = math.hypot(x, y)
            self.long_range = distance > 1.5 * (0.9 if self.long_range else 1.0)
            direction = math.atan2(y, x)
            if self.long_range:
                vx, vy, yaw = (
                    (0.0 if abs(direction) > 0.4 else min(2.0, distance)),
                    0.0,
                    direction,
                )
            else:
                vx, vy, yaw = x, y, turn
                if abs(x) < 0.2 and abs(y) < 0.2 and abs(turn) < 0.1:
                    vx = vy = yaw = 0.0
            vx, vy, yaw = clamp(vx, 2.0), clamp(vy, 1.5), clamp(yaw, 1.8)
        return self.steer(ctx, decision, vx, vy, yaw)
