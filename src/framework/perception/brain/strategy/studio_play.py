"""Short-lived Studio open-play cues. Times are simulation seconds."""

import math
from dataclasses import dataclass, replace

from . import studio_support
from .utils import formation, team_play

REPLAN_AFTER = .60
HANDOFF_AFTER = 1.00
PRESSURED_HANDOFF_AFTER = .65


def at_goal(x, y, pitch):
    return 0. <= x + pitch.length * .5 <= .80 and abs(y) <= pitch.goalWidth * .5 + .35


def keeper_support(x, y, pitch):
    """A second-ball position is useful before the ball reaches the goal line."""
    return (0. <= x + pitch.length * .5 <= min(1.8, pitch.penaltyAreaLength)
            and abs(y) <= pitch.goalWidth * .5 + .8)


@dataclass
class StudioPlay:
    active: bool = False
    opening_until: float = -1.
    taker: int = 0
    controlled_at: float = -math.inf
    screen_until: float = -1.
    rebound_until: float = -1.
    anchor: tuple | None = None
    since: float = 0.
    last_seen: float = -math.inf
    best_range: float = math.inf
    failed_heading: float | None = None
    challenge: tuple | None = None
    settling_pass: tuple | None = None
    runners: tuple = ()
    called: studio_support.Run | None = None
    following: studio_support.Run | None = None

    def release_collection(self, r, collecting):
        """Hand a settled pass to PlayBall without reporting a capture or cancelling a block."""
        if not self.active:
            self.settling_pass = None
            return False
        p = r.incoming
        key = (p.sender, p.session, p.token, p.flyingAt)
        if not self.settling_pass or self.settling_pass[0] != key:
            self.settling_pass = key, team_play.PassControl()
        # A deflection can briefly read zero speed. Require multiple real
        # exposures just as for capture, but allow a ball beside the foot.
        settled = (
            collecting and p.confirmedFlight and not p.opening and r.owner == r.self_id
            and not r.restart and not r.data.isKickingOff and not r.data.isOpponentKickingOff
            and r.motion_fresh and r.data.ballDetected and r.session.bhumanBallUsable()
            and 0. <= r.now - r.sample <= .15 and not r.local_arriving
            and not r.data.interceptRollingBall and not r.complete_block and not r.coasting_block
            and r.ball_range <= .68 and r.data.ball.posToRobot.x > .04 and r.ball_speed <= .25
        )
        return self.settling_pass[1].observe(r.current, r.sample, settled)

    def tactical_rivals(self, frame, obstacles):
        """Bridge a dropped tactical packet during a close kick, never renew its observation."""
        from .utils.play_ball.studio_duel import eligible

        rivals = frame.tacticalOpponents
        previous, self.challenge = self.challenge, None
        if (not eligible(frame) or math.hypot(frame.rx, frame.ry) > .85
                or any(not o.post for o in obstacles)):
            return rivals
        ball = (frame.bx, frame.by)
        if rivals:
            nearby = tuple(o for o in rivals if o.track_id and o.sightings >= 3 and o.confidence >= 60.
                           and not (o.expected_misses or o.partial or o.fallen or o.teammate)
                           and 0. <= o.age <= .20 and math.dist(ball, (o.x, o.y)) < 1.2)
            if nearby:
                self.challenge = frame.now, ball, nearby
        elif previous and frame.kicking and frame.visualAcknowledged and frame.visualExecuting:
            stamp, origin, tracks = previous
            gap = frame.now - stamp
            if 0. <= gap <= .12 and math.dist(ball, origin) < .15:
                rivals = tuple(replace(o, age=o.age + gap) for o in tracks if o.age + gap <= .25)
                if rivals:
                    self.challenge = previous
        return rivals

    @property
    def stalled_for(self):
        return self.last_seen - self.since if self.anchor else 0.

    def update(self, s, f):
        now = f.now
        self.runners = ()
        d = s.data
        self.active = bool(s.config.studioTactics and f.state == 3 and f.kickingTeam == 255
                           and not (f.penalty or f.restart or f.shootout or f.stopped or f.ballOut
                                    or f.poseJump or d.isKickingOff or d.isOpponentKickingOff)
                           and f.localized and f.upright and f.motionReady and s.world.current)
        if not self.active:
            self.called = self.following = None
            self.anchor = self.failed_heading = None
            self.controlled_at = -math.inf
            self.screen_until = -1.
            self.rebound_until = -1.
            return
        if not (f.known and f.ballUsable and f.detected and 0. <= f.age <= .23):
            if now - self.last_seen > .30:
                self.anchor = self.failed_heading = None
            return

        ball = (f.bx, f.by)
        seen = now - f.age
        distance = math.hypot(f.rx, f.ry)
        speed = math.hypot(f.vx, f.vy)
        world = s.world.current
        rival = min((math.dist(ball, (r.x, r.y)) for r in world.opponents
                     if r.trusted and 0. <= now - r.stamp <= .25), default=math.inf)
        ours = min([distance] + [math.dist(ball, (p.x, p.y)) for p in world.teammates
                                 if p.trusted and 0. <= now - p.stamp <= .65])
        depth = f.bx + f.pitch.length * .5
        if keeper_support(*ball, f.pitch):
            self.rebound_until = seen + 1.2
        elif depth > f.pitch.penaltyAreaLength or abs(f.by) > f.pitch.penaltyAreaWidth * .5:
            self.rebound_until = -1.
        # A shot through midfield can beat the camera's view of its kicker.
        # Cover its projected crossing even without a recent possession change.
        incoming = (f.vx < -1.2 and 0. < depth < -2.5 * f.vx
                    and abs(f.by - depth * f.vy / f.vx) < f.pitch.goalWidth * .5 + .6)
        if ours < .55 and ours + .10 < rival and speed < .80:
            self.controlled_at = seen
            self.screen_until = -1.
        elif (f.bx < 0. and (incoming or (rival < .70 and rival < ours)
                            or (seen - self.controlled_at < 1.5 and f.vx < -.55))):
            self.screen_until = seen + 1.5
            self.opening_until = -1.
        if f.bx > .5 or f.bx < -2.5:
            self.opening_until = -1.

        # Compare with a fixed ball anchor. Reusing an image cannot advance this clock.
        if not keeper_support(*ball, f.pitch) or speed >= .45:
            self.anchor = self.failed_heading = None
            return
        if (not self.anchor or not 0. <= seen - self.last_seen <= .30
                or math.dist(ball, self.anchor) > .12
                or (f.self_id == f.keeper and distance < self.best_range - .06)):
            self.anchor, self.since, self.best_range = ball, seen, distance
            self.failed_heading = None
        self.last_seen = seen
        if (at_goal(*ball, f.pitch) and self.stalled_for >= REPLAN_AFTER and self.failed_heading is None
                and d.shotTargetValid and d.plannedKickAction in ("goal_mouth_clear", "defensive_clear")):
            self.failed_heading = d.publishedKickDirection

    def screening(self, now, ball, pitch):
        return (keeper_support(ball.x, ball.y, pitch)
                or (now < self.rebound_until and 0. <= ball.x + pitch.length * .5 <= pitch.penaltyAreaLength
                    and abs(ball.y) <= pitch.penaltyAreaWidth * .5)
                or (now < self.screen_until and ball.x < 0.))

    def support(self, plan, focus):
        """Override ordinary support only. Never take a live pass, restart or interception."""
        s, d, now = plan.session, plan.data, plan.now
        if (not self.active or not plan.owner or not plan.tracking_ball or not plan.upright
                or plan.passing or d.observeTeamBall or d.interceptRollingBall or s.restartTouch_.waiting):
            return None
        if s.match.ball_location_known and s.strategyBallAge() < 1.:
            if not 0. <= s.strategyBallAge() <= .45:
                return None
        elif not (plan.shared_known and not d.teamBallAmbiguous and 0. <= d.teamBallAge <= .60):
            return None
        pitch = s.config.fieldDimensions
        goal = pitch.length * .5
        x, y = focus.x, focus.y
        keeper = d.activeGoaliePlayerId
        me = plan.self_id
        # Use radio positions, not the default homes reserved for missing players.
        available = {p.id_: p.pose for p in plan.players if p.id_ != plan.owner
                     and (p.id_ == me or (plan.usable(p.id_ - 1) and d.tmStatus[p.id_ - 1].isAlive
                                          and s.teamReportAge(d.tmStatus[p.id_ - 1]) < 1.))}
        if me not in available:
            return None
        available[me] = d.robotPoseToField
        point = team_play.Point
        side = math.copysign(1., y)
        if self.screening(now, focus, pitch):
            order = sorted(available, key=lambda n: (round(team_play.distance(available[n], focus), 1), n))
            if me == order[0]:
                if plan.owner == keeper and keeper_support(x, y, pitch):
                    # Approach the inside shoulder, leaving the outward kick lane clear.
                    return point(x + .52, y - side * .60)
                if x + goal > 1.25:
                    depth = max(.75, (x + goal) * .62)
                    return point(-goal + depth, y * depth / (x + goal))
                return point(-goal + .65, -.35 * side)
            if len(order) > 1 and me == order[1]:
                if plan.owner == keeper and keeper_support(x, y, pitch):
                    # Hold the far side, separate from the near shoulder and keeper.
                    return point(-goal + .7 * pitch.goalAreaLength, -side * pitch.goalWidth * .45)
                return point(-goal + min(1.45, pitch.goalAreaLength + .25), -.25 * side)
            # The two screens stay put. The spare field player can still
            # receive a clearance called by the keeper or defender.
        elif self.taker and now < self.opening_until and abs(y) > pitch.width * .18 and -2.5 < x < .5:
            if me == self.taker:
                return point(x - .75, side * .55)
            runners = [n for n in available if n != self.taker]
            if runners and me == max(runners, key=lambda n: (available[n].x, n)):
                return point(min(goal * .45, x + 2.8), -.55 * side)
            return None
        # Bound the ordinary support target, not the current pose. This avoids
        # turning back upfield on the first frame after reaching the limit.
        back = studio_support.last_back(plan, available)
        if me == back and x > -goal * .5:
            plan.defender_limit = min(-goal * .14, .55 * x - .36 * goal)
            return None
        if (x > goal * .50 or (x > goal * .35 and d.ballEstVelX > 1.2)) and plan.owner != keeper:
            # One non-defender runs to the far shoulder, clear of the shot ray.
            runners = [p.id_ for p, i in zip(plan.players, plan.assignment.indices)
                       if p.id_ in available and p.id_ != back and plan.slots[i].role != formation.Role_defender]
            runners.sort(key=lambda n: (-available[n].x, n))
            if runners and me == runners[0]:
                target = point(goal - pitch.goalAreaLength - .35, -side * (pitch.goalWidth * .5 + .25))
                if team_play.distance(focus, target) > 1.:
                    return target
            if len(runners) > 1 and me == runners[1]:
                # Collect a short rebound outside the box, off the shot line.
                return point(min(x - 1., goal - pitch.penaltyAreaLength - .25),
                             side * pitch.goalWidth * .6)
            return None
        if any(p.id_ == me and plan.slots[i].role != formation.Role_defender
               for p, i in zip(plan.players, plan.assignment.indices)):
            return studio_support.follow(plan, focus)
        return None
