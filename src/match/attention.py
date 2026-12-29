"""Select brief task-specific glances after the body decision, with independent keeper arms."""

import math

from ..framework.perception.brain.strategy.utils.team_play import Point, angle
from .decision import Action


class Attention:
    def __init__(self):
        self.origin = None
        self.glance = None
        self.until = self.next = self.threat_until = -math.inf
        self.near = False
        self.last = -math.inf

    def update(self, session, f, decision):
        world = session.world.current
        now = f.now
        origin = (session.origin_epoch, f.refereeEpoch, f.state, f.restart, f.self_id)
        if (
            not world
            or f.stopped
            or f.state != 3
            or not f.upright
            or not f.motionReady
            or f.limited
            or f.shootout
            or f.penalty
        ):
            self.origin = None
            return
        if self.origin != origin or not 0.0 <= now - self.last < 0.30:
            self.origin = origin
            self.glance = None
            self.next = now + 0.50
            self.threat_until = -math.inf
            self.near = False
        self.last = now
        if decision.skill == b"guard" and f.self_id == f.keeper:
            self.keeper(session, world, f, decision)
        if (
            session.ball_conflict
            and not f.restart
            and f.kickingTeam == 255
            and not session.data.receiveActive
            and not decision.intercept_seconds
            and decision.skill not in (b"receive", b"guard")
        ):
            # The raw camera track remains available for diagnostics. Give
            # the next exposures a chance to corroborate it, then follow a
            # fresh independent witness instead of staring at a cached body.
            self.glance = None
            candidate = session.local_confirmation
            if candidate and now - candidate.first < 0.12:
                decision.focus = False
            elif world.team_ball and 0.0 <= now - world.team_ball.seen <= 0.75:
                decision.focus = True
                decision.attention = "team_ball"
                decision.look = Point(world.team_ball.x, world.team_ball.y)
            return
        if (
            f.usesBHuman
            and (not f.simulation or session.config.studioTactics)
            and decision.skill in (b"hold", b"support", b"return_infield")
            and not f.restart
            and f.kickingTeam == 255
            and not session.data.receiveActive
            and not session.data.keeperGoalThreat
            and not decision.intercept_seconds
            and (not f.known or not f.detected or f.age > 0.15 or math.hypot(f.vx, f.vy) > 0.20
                 or session.config.studioTactics and decision.skill == b"support")
        ):
            # supportLook can remain set even when supportWalk is false.
            # Let the head track local motion or inspect the current search
            # hint instead of staring at a lost field point indefinitely.
            self.glance = None
            decision.focus = False
            return
        if (
            decision.skill == b"support"
            and decision.paced
            and f.known
            and f.age < 0.5
            and not f.restart
            and f.kickingTeam == 255
            and not decision.intercept_seconds
            and not session.data.receiveActive
            and not session.data.keeperGoalThreat
            and math.hypot(f.rx, f.ry) > 1.5
            and math.hypot(decision.velocity.x, decision.velocity.y) > 0.55
            and math.dist((decision.target.x, decision.target.y), (f.pose.x, f.pose.y)) > 1.3
        ):
            # A support run can be almost backwards relative to the ball.
            # Inspect the floor ahead before committing to a blind stride.
            direction = math.atan2(decision.velocity.y, decision.velocity.x)
            if abs(direction) > 0.85 and now >= self.next:
                self.glance = ("route", direction + f.pose.theta)
                self.until, self.next = now + 0.50, now + 1.2
        if self.glance and self.glance[0] == "route":
            if (
                now < self.until
                and decision.skill == b"support"
                and not f.restart
                and not session.data.receiveActive
                and not session.data.keeperGoalThreat
                and not decision.intercept_seconds
                and f.kickingTeam == 255
                and f.known
                and f.age < 0.5
                and math.hypot(f.rx, f.ry) > 1.5
            ):
                yaw = self.glance[1]
                decision.focus = True
                decision.attention = "route"
                decision.look = Point(f.pose.x + 1.6 * math.cos(yaw), f.pose.y + 1.6 * math.sin(yaw))
                return
            self.glance = None
        if decision.focus or decision.skill == b"receive" or f.restart or f.kickingTeam != 255:
            self.glance = None
            return
        if decision.action != Action.KICK and decision.skill not in (b"support", b"guard"):
            self.glance = None
            return
        distance = math.hypot(f.rx, f.ry)
        self.near = distance < (1.10 if self.near else 0.90)
        # A pressure change, movement or missing exposure always preempts a glance.
        if (
            self.near
            or not f.known
            or not f.detected
            or f.age > 0.15
            or f.visualExecuting
            or session.data.keeperGoalThreat
            or session.data.receiveActive
            or decision.intercept_seconds
            or math.hypot(f.vx, f.vy) > 0.20
            or decision.approach
            or decision.avoidance_side
            or any(
                age < 0.35
                and (
                    math.hypot(p.x - f.bx, p.y - f.by) < 0.65
                    or math.hypot(p.x - f.pose.x, p.y - f.pose.y) < 0.90
                )
                for _, p, age, _ in session.world.observations
            )
        ):
            self.glance = None
            return
        bearing = math.atan2(f.ry, f.rx)
        if now >= self.next and f.age <= 0.10:
            if decision.action == Action.KICK:
                target = decision.target
                name = "lane"
            elif f.poseVariance > 0.09 or f.yawVariance > 0.025:
                target = Point(0.0, math.copysign(f.pitch.width / 2, f.pose.y))
                name = "landmark"
            else:
                rivals = [r for r in world.opponents if now - r.stamp < 0.45]
                if not rivals:
                    return
                target = min(rivals, key=lambda r: math.hypot(r.x - f.pose.x, r.y - f.pose.y))
                name = "rival"
            direction = math.atan2(target.y - f.pose.y, target.x - f.pose.x) - f.pose.theta
            # Keep the ball inside the calibrated horizontal FOV.
            limit = min(0.42, (session.config.cameraHalfView or 0.8) * 0.55)
            delta = angle(direction - bearing)
            self.next = now + 1.2
            if abs(angle(direction)) < math.pi / 3 and abs(delta) > 0.10:
                self.glance = (name, bearing + max(-limit, min(limit, delta)) + f.pose.theta)
                self.until = now + 0.18
        if self.glance and now < self.until:
            name, yaw = self.glance
            if abs(angle(yaw - f.pose.theta - bearing)) < 0.5:
                decision.attention = name
                decision.focus = True
                decision.look = Point(
                    f.pose.x + distance * math.cos(yaw), f.pose.y + distance * math.sin(yaw)
                )

    def keeper(self, session, world, f, decision):
        field = f.pitch
        line = -field.length / 2
        if (
            f.restart
            or f.kickingTeam != 255
            or not f.known
            or f.age > 0.35
            or decision.intercept_seconds
            or not line + 0.12 < f.pose.x < line + field.penaltyAreaLength - 0.15
            or abs(f.pose.y) > field.penaltyAreaWidth / 2 - 0.25
        ):
            self.threat_until = -math.inf
            return
        if f.bx < 0 and (
            session.data.keeperGoalThreat
            or any(
                f.now - r.stamp < 0.25 and math.hypot(r.x - f.bx, r.y - f.by) < 0.40 for r in world.opponents
            )
        ):
            self.threat_until = f.now + 0.65
        if f.now < self.threat_until:
            # Test each arm in the body frame; do not assume keeper faces +x.
            for bit, side in ((1, 1), (2, -1)):
                x = f.pose.x - side * 0.40 * math.sin(f.pose.theta)
                y = f.pose.y + side * 0.40 * math.cos(f.pose.theta)
                if (
                    x > line + 0.1
                    and math.hypot(x - line, abs(y) - field.goalWidth * 0.5) > 0.45
                    and not any(
                        age <= 0.45 and math.hypot(p.x - x, p.y - y) < 0.55
                        for _, p, age, _ in session.world.observations
                    )
                ):
                    decision.keeper_mask |= bit
