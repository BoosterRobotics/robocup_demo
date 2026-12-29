"""K1 penalty shootout. Adapted from B-Human HandlePenaltyShootout,
PenaltyTaker, PenaltyStrikerGoToBallAndKick and PenaltyKeeper (LICENSE.bhuman).
The GC controls the round and the active players, never the score difference.
"""
from dataclasses import dataclass, field
import math

from .strategy import Pose2D
from .utils import keeper_position
from .utils.play_ball import team_colors
from .utils.team_play import Point
from .robocup_common.ball_speed import maximum


def participants(roster, keeper):
    """The sole eligible shirt can shoot even if it usually keeps goal."""
    active = [pid for pid in range(1, 6) if roster & (1 << pid)]
    if not active:
        return 0, 0
    if len(active) == 1:
        return active[0], active[0]
    return next(pid for pid in active if pid != keeper), keeper if keeper in active else 0


@dataclass
class Shootout:
    key: tuple = ()
    playing: bool = False
    started: float = -1.
    deadline: float = math.inf
    staged: float = -1.
    cells: list = field(default_factory=lambda: [-math.inf]*3)
    last_seen: float = -math.inf
    aim: float | None = None
    origin: tuple | None = None
    requested: float = -1.
    executing: bool = False
    spent: bool = False
    phase: str = "idle"
    incoming: tuple | None = None
    blocking: bool = False

    def update(self, f):
        key = (f.team, f.kickingTeam, f.shotRound) if f.shootout else ()
        reset = (key != self.key or f.now < self.started or (self.playing and f.state != 3)
                 or (self.spent and f.state in (0, 1, 4)))
        if reset:
            # A delayed official SET can outlast the provisional whistle.
            # Do not grant a second attempt when PLAYING finally arrives.
            retain = (key == self.key and f.state == 2 and (self.spent or self.executing))
            self.__init__(key=key)
            self.spent = retain
        if not key:
            return reset
        if f.state == 3 and not self.playing and not f.stopped:
            self.started = f.now
            self.playing = True
        if self.playing and f.remaining > 0:
            self.deadline = min(self.deadline, f.now + f.remaining)
        if self.playing and (f.now >= self.deadline or f.remaining < 0 or
                             (f.remaining == 0 and math.isfinite(self.deadline))):
            self.spent = True
            self.phase = "done"
        if f.state != 3 or f.stopped or not f.motionReady or not f.upright:
            self.phase = "wait"
            self.incoming = None
            self.blocking = False
            if self.executing:
                self.spent = True
        return reset

    def observe_goal(self, f, robots):
        goal = f.pitch.length * .5
        for o in robots:
            p = o.posToField
            age = f.now - o.timePoint.seconds()
            if (o.post or o.fallen or o.label in ("Goalpost", "FallenRobot") or
                    not 0. <= age < 1. or p.z > .30 or
                    not goal - f.pitch.goalAreaLength - .30 <= p.x <= goal + .10 or
                    not abs(p.y) <= f.pitch.goalWidth * .5 - .25 or
                    team_colors.shirt(o.color, f.teamColors, f.opponentColors) == team_colors.Shirt_own):
                continue
            cell = 1 if abs(p.y) <= .18 else 0 if p.y > 0 else 2
            self.cells[cell] = max(self.cells[cell], f.now - age)

    def target(self, f, session_id):
        left, center, right = self.cells
        # Suppress a stale side view after the keeper has moved centrally.
        if f.now - center < .5:
            left = right = -math.inf
        if f.now - max(left, right) < 1. and left != right:
            sign = -1 if left > right else 1
        else:
            # Stable during one attempt, varies between rounds.
            sign = 1 if (session_id + f.self_id + f.shotRound) % 2 else -1
        half = .5 * f.pitch.goalWidth
        dx = max(.1, .5*f.pitch.length - f.bx)
        post = math.atan2(sign*half - f.by, dx)
        y = f.by + dx * math.tan(post - sign * math.radians(15.))
        return sign * min(max(0., half - .24), max(.25*half, sign*y))

    def aim_head(self, out, f, seconds, angle, speed):
        # Sweep across the goal using the existing field-point head controller.
        a = math.radians(angle)
        yaw = a * (1. - abs((seconds * speed / angle + 1.) % 4. - 2.))
        goal = f.pitch.length * .5
        out.look = Point(goal, (goal-f.pose.x)*math.tan(yaw))
        out.focus = True
        return out

    def taker(self, s, f, out, move, strike):
        goal = f.pitch.length*.5
        mark = goal - f.pitch.penaltyDist
        elapsed = f.now - self.started
        urgent = self.deadline - f.now <= 10.
        fresh = (f.known and f.detected and f.ballUsable is not False and
                 0. <= f.age <= .22 and not f.ballOut)
        if self.requested >= 0.:
            self.executing |= bool(f.visualExecuting or (f.startNs and f.requestNs >= self.requested*1e9))
            # Never chase the rebound. A displaced ball or completion of the
            # actual kick policy consumes the attempt, not a mere approach ACK.
            moved = (fresh and math.dist((f.bx, f.by), self.origin) > .32 and
                     (self.executing or math.hypot(f.vx, f.vy) > .45))
            if moved or (self.executing and not f.visualExecuting and not f.startNs):
                self.spent = True
        if self.spent:
            self.phase = "done"
            return out
        self.observe_goal(f, s.data.robots)
        if fresh:
            self.last_seen = f.now
        if not urgent and elapsed < 5. and (f.remaining > 0 or not fresh) and self.requested < 0.:
            self.phase = "survey"
            return self.aim_head(out, f, elapsed, 20., 30.)
        if self.staged >= 0. and not urgent and f.now - self.staged < 4. and self.requested < 0.:
            self.phase = "prepare"
            return self.aim_head(out, f, f.now - self.staged, 30., 20.)
        if not fresh:
            self.phase = "reacquire"
            out.look, out.focus = Point(mark, 0.), True
            if self.requested < 0. and f.now - max(self.started, self.last_seen) >= 5. and f.pose.x < mark - .48:
                return move(Pose2D(mark - .38, 0., 0.), "penalty_approach")
            return out
        if self.requested < 0. and (math.hypot(f.bx - mark, f.by) > .65 or
                                   math.hypot(f.vx, f.vy) > .45):
            self.phase = "placement"
            return out
        y = self.aim if self.aim is not None else self.target(f, s.session)
        angle = math.atan2(y - f.by, goal - f.bx)
        target = Pose2D(f.bx - .48*math.cos(angle), f.by - .48*math.sin(angle), angle)
        if self.requested < 0.:
            if (not urgent and f.remaining > 0 and self.staged < 0. and
                    math.hypot(f.pose.x-target.x, f.pose.y-target.y) > .2) or s.data.ball.range_ > 1.:
                self.phase = "approach"
                return move(target, "penalty_approach", False)
            if self.staged < 0. and not urgent and f.remaining > 0:
                self.staged = f.now
                self.phase = "prepare"
                return self.aim_head(out, f, 0., 30., 20.)
            self.aim, self.origin, self.requested = y, (f.bx, f.by), f.now
        self.phase = "shoot"
        return strike(Pose2D(goal, self.aim), maximum, "shoot", True)

    def keeper(self, s, f, out, move):
        line, half = -f.pitch.length*.5, f.pitch.goalWidth*.5
        # Stand on the line until an actual incoming shot. A zero paced
        # command avoids walking to a pose on the strength of localization drift.
        move(Pose2D(line+.05, 0., 0.), "guard", False)
        out.paced = True
        self.phase = "line"
        if not (f.known and f.detected and f.ballUsable is not False and
                0. <= f.age <= .22 and not f.ballOut and f.vx < -.35 and
                f.bx > max(line, f.pose.x) and f.rx > 0.):
            self.incoming = None
            self.blocking = False
            return out
        ball, velocity = Point(f.bx, f.by), Point(f.vx, f.vy)
        shot = keeper_position.ownGoalShot(ball, velocity, line, half, s.decelerationMps2)
        if not shot.valid or not .01 < shot.seconds <= 3.:
            self.incoming = None
            self.blocking = False
            return out
        stamp = f.flightSample.stamp if f.flightSample else f.now-f.age
        if not 0. <= f.now - stamp <= .22 or stamp <= self.started:
            return out
        if not self.incoming or stamp - self.incoming[0] > .20:
            self.incoming = (stamp, f.bx)
            self.blocking = False
        elif stamp > self.incoming[0] and self.incoming[1] - f.bx > .025:
            self.incoming = (stamp, f.bx)
            self.blocking = True
        if not self.blocking:
            return out
        block = keeper_position.goalBlock(shot, ball, velocity, Point(f.pose.x, f.pose.y),
                                          f.pose.theta, half, f.pitch.goalAreaLength, s.decelerationMps2)
        p = block.pose.point
        out.target = Pose2D(p.x, max(-half+.20, min(half-.20, p.y)), block.pose.yaw)
        out.interceptSeconds = block.seconds
        self.phase = "intercept"
        return out
