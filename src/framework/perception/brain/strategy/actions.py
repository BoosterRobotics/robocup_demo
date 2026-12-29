"""Select and pace one robot's action. See LICENSE and LICENSE.bhuman."""

import math

from . import ownership, strategy
from ._runtime import clamp, copy_value, divide
from .match_frame import Action_kick, Action_search, Action_walk, Decision
from .robocup_common import ball_speed
from .utils import active_player, keeper_position, pass_plan, restart_touch, set_play, team_play
from .utils.play_ball.team_colors import Shirt_unknown


def robotOffset(pose, point):
    dx, dy = point.x - pose.x, point.y - pose.y
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    return team_play.Point(c * dx + s * dy, -s * dx + c * dy)


def paceWalk(out, f, d, reliableTeamBall=False, *, studio=False):
    skill = out.skill
    if f.shootout and skill in ("guard", "penalty_approach"):
        out.paced = True
        p = robotOffset(f.pose, out.target)
        turn = team_play.angle(out.target.theta - f.pose.theta)
        if skill == "guard":
            if out.interceptSeconds > 0.0:
                out.velocity = keeper_position.blockWalk(
                    p.x, p.y, turn, out.interceptSeconds, pass_plan.kK1WalkLimits
                )
        else:
            out.velocity = pass_plan.FocusWalk(
                clamp(p.x, -0.25, 0.50), clamp(p.y, -0.35, 0.35), clamp(turn, -0.7, 0.7)
            )
        return
    receiving = bool(skill == "receive")
    guarding = bool(skill == "guard" and (not f.penalty))
    restarting = bool(d.restartPlan)
    if (
        not receiving
        and (not guarding)
        and (not restarting)
        and (skill != "support")
        and (skill != "duel_block")
        and (skill != "intercept")
    ):
        return
    offset = robotOffset(f.pose, out.target)
    x, y = offset.x, offset.y
    turn = team_play.angle(out.target.theta - f.pose.theta)
    range_ = d.ball.range_ if f.known else float("inf")
    if (receiving or skill == "support") and not f.known and reliableTeamBall:
        range_ = math.hypot(d.tmBall.posToField.x - f.pose.x, d.tmBall.posToField.y - f.pose.y)
    limits = copy_value(pass_plan.kK1WalkLimits)
    time = (
        d.receiveInterceptTime
        if receiving
        else (d.rollingInterceptTime if skill == "intercept" or (guarding and d.keeperGoalThreat) else 0.0)
    )
    out.paced = 1
    if time > 0.0:
        if not receiving or (
            pass_plan.useInterceptStep(x, y, time)
            and f.ballUsable
            and 0.0 <= f.age <= 0.22
            and math.hypot(f.vx, f.vy) >= 0.30
        ):
            out.interceptSeconds = time
        if receiving and range_ < 0.85:
            limits.lateral = min(0.95, limits.lateral)
        out.velocity = copy_value(
            keeper_position.blockWalk(x, y, turn, time, limits)
            if guarding
            else pass_plan.interceptWalk(x, y, turn, time, limits)
        )
    elif (
        guarding
        and (f.known or d.teamBallAge < 3.0)
        and keeper_position.needsRecovery(
            (
                team_play.Point(f.bx, f.by)
                if f.known
                else team_play.Point(d.tmBall.posToField.x, d.tmBall.posToField.y)
            ),
            team_play.Point(f.pose.x, f.pose.y),
            team_play.Point(out.target.x, out.target.y),
            -f.pitch.length * 0.5,
            f.pitch.penaltyAreaLength,
        )
    ):
        out.velocity = keeper_position.recoverWalk(x, y, turn, limits)
    else:
        intent = (
            pass_plan.WalkIntent_restart
            if restarting and not receiving
            else (
                pass_plan.WalkIntent_receive
                if receiving
                else (
                    pass_plan.WalkIntent_keeperGuard
                    if guarding
                    else (
                        pass_plan.WalkIntent_guard
                        if skill == "duel_block" or (skill == "support" and d.yieldingPassLane)
                        else pass_plan.WalkIntent_position
                    )
                )
            )
        )
        restartTeam = f.restartTeam if f.restartTeam is not None else f.kickingTeam
        # The central corner screen can start in the attacking half. Only
        # hurry its return when the entire segment is well upfield of the
        # corner exclusion circle. The wall is a separate, unassigned slot.
        longCover = (
            restarting
            and skill == "restart_position"
            and out.slot == 0
            and f.restart == set_play.Kind_corner
            and restartTeam not in (255, f.team)
            and f.self_id != f.keeper
            and min(f.pose.x, out.target.x) > -f.pitch.length * 0.5 + f.pitch.circleRadius + 0.60
        )
        out.velocity = pass_plan.focusWalk(
            x,
            y,
            turn,
            intent,
            limits,
            range_,
            d.restartStagingWaypoint and not receiving,
            longCover=longCover,
            duel=skill == "duel_block" and (studio or not f.simulation),
        )
    if out.restartBallPath is not None:
        walk = out.velocity
        command = team_play.Point(walk.vx, walk.vy)
        scale = 0.35 / max(0.35, math.hypot(walk.vx, walk.vy))
        command.x *= scale
        command.y *= scale
        if restart_touch.safeSupport(offset, *out.restartBallPath) and restart_touch.safeSupport(
            command, *out.restartBallPath
        ):
            out.velocity = pass_plan.FocusWalk(command.x, command.y, clamp(walk.yaw, -0.6, 0.6))
        else:
            out.velocity = pass_plan.FocusWalk()


def keeper_covers_loose_ball(s, f):
    """Keep the goal covered when another body reaches a loose ball first."""
    if f.self_id != f.keeper:
        return False
    if (s.config.studioTactics and s.data.tmImLead and s.data.shotTargetValid
            and s.data.plannedKickAction == "defensive_clear"
            and s.finalKickStep_.active() and s.finalKickStep_.studioClearStart is not None
            and f.detected and f.ballUsable and 0. <= f.age <= .22 and f.rx > 0.
            and f.pose.x < f.bx - .06 and math.hypot(f.rx, f.ry) < .40
            and math.hypot(f.vx, f.vy) < .55
            and not s.data.keeperGoalThreat and not s.data.interceptRollingBall):
        # Already behind the ball with a checked support step. The long-range
        # arrival estimate must not withdraw that touch in favour of guarding.
        return False
    field = active_player.Field.from_pitch(f.pitch)
    nearest = ownership.keeper_opponent_range(
        getattr(s, "keeperRobots_", ()), f.bx, f.by, f.teamColors, f.opponentColors
    )
    # A missing shirt cannot establish possession. A confirmed upright body
    # already closer to a slow ball can still make a keeper sortie unsafe.
    # Use associated tracks, never a raw 'Opponent' detector label.
    if (s.config.observationTactics and f.detected and 0. <= f.age <= .23
            and not s.data.interceptRollingBall and math.hypot(f.vx, f.vy) < .55
            and -field.halfLength + .55 < f.bx < -field.halfLength + field.penaltyLength):
        distance = math.hypot(f.bx - f.pose.x, f.by - f.pose.y)
        # A few centimetres of jitter at the edge of a tie must not alternate
        # guard and clear. Keep the immediate touch available in either state.
        race = min(.55, distance - .03) if f.kicking else min(.65, distance + .03)
        for track, p, age, side in s.world.observations:
            if (side == Shirt_unknown and not track.teammate and not track.fallen
                    and 0. <= age <= .18 and track.sightings >= 3 and not track.expected_misses
                    and track.confidence >= 70.):
                gap = math.hypot(p.x - f.bx, p.y - f.by)
                if gap < race and distance > .40:
                    nearest = min(nearest, gap)
    return bool(
        f.known
        and s.bhumanBallUsable()
        and not s.data.isKickingOff
        and not s.data.isOpponentKickingOff
        and keeper_position.coverInsteadOfChase(
            team_play.Point(f.bx, f.by),
            team_play.Point(f.pose.x, f.pose.y),
            nearest,
            -field.halfLength,
            f.pitch.goalAreaLength,
            bool(f.kicking),
        )
    )


def observeTeamBall(out, f, d, reliableTeamBall):
    local_age = f.age if f.known else math.inf
    use_shared = reliableTeamBall and (local_age < 0.0 or d.teamBallAge < local_age)
    ball = d.tmBall.posToField if use_shared else team_play.Point(f.bx, f.by)
    age = d.teamBallAge if use_shared else local_age
    dx, dy = ball.x - f.pose.x, ball.y - f.pose.y
    distance = math.hypot(dx, dy)
    heading = math.atan2(dy, dx) if distance else f.pose.theta
    bearing = team_play.angle(heading - f.pose.theta)
    remaining = max(0.0, distance - 1.25)
    approach = min(0.6 * remaining, 0.52)
    c, sn = math.cos(bearing), math.sin(bearing)
    walk = pass_plan.FocusWalk(
        approach * max(0.0, c), approach * 0.55 * sn, clamp(1.3 * bearing, -0.85, 0.85)
    )
    age_limit = 0.75 if use_shared else 0.60
    distance_blend = clamp((distance - 1.55) / 0.80, 0.0, 1.0)
    age_blend = clamp((age_limit - age) / 0.35, 0.0, 1.0) if age >= 0.0 else 0.0
    blend = distance_blend * age_blend
    if blend > 0.0:
        fast = pass_plan.focusWalk(
            remaining * c,
            remaining * sn,
            bearing,
            pass_plan.WalkIntent_position,
            pass_plan.kK1WalkLimits,
            distance,
        )
        walk.vx += blend * (fast.vx - walk.vx)
        walk.vy += blend * (fast.vy - walk.vy)
        walk.yaw += blend * (fast.yaw - walk.yaw)
    out.action, out.skill = Action_walk, "observe_team_ball"
    out.look, out.focus = team_play.Point(ball.x, ball.y), True
    out.target = strategy.Pose2D(
        f.pose.x + remaining * math.cos(heading), f.pose.y + remaining * math.sin(heading), heading
    )
    out.velocity, out.paced, out.avoidBall = walk, True, False
    return out


def choose(s, f, owner):
    decision = SkillSelection(s, f, owner).run()
    _scan_uncovered_sector(s, f, decision)
    return decision


def _scan_uncovered_sector(s, f, decision):
    """Search without leaving an assigned support position or chasing an out ball."""
    d = s.data
    if not (
        s.config.observationTactics and f.state == 3 and not f.stopped and not f.limited
        and not f.shootout and not f.penalty and not f.restart and f.kickingTeam == 255
        and f.upright and f.motionReady and d.tmImAlive and not f.poseJump and f.self_id != f.keeper
        and not f.visualCancelPending and not f.visualExecuting and not f.kicking
        and not d.yieldingPassLane and not d.receiveActive
    ):
        s.sector_scan = s.release_scan_origin = None
        return
    inside = (abs(f.pose.x) < f.pitch.length * .5 - .25
              and abs(f.pose.y) < f.pitch.width * .5 - .25)
    back_inside = decision.skill == "return_infield" and f.ballOut and inside
    blind_hold = decision.skill == "hold" and not f.known and not s.match.tm_ball_pos_reliable
    # BALL_FREE may follow a very soft touch. Only a real, distant sighting
    # after release allows the last kicker to turn from this spot. Neither
    # waiting longer nor a teammate estimate can establish that clearance.
    origin = s.release_scan_origin
    if (not s.restartTouch_.waiting or not d.passDeparted or not team_play.restartYield(d.teamIntent)
            or not inside or f.ballOut or not f.localized or s.restartRelease.reason
            or d.isKickingOff or d.isOpponentKickingOff or d.isFreekickKickingOff
            or (f.known and math.hypot(f.rx, f.ry) < 1.2)
            or (s.match.tm_ball_pos_reliable and team_play.distance(d.tmBall.posToField, f.pose) < 1.2)):
        s.release_scan_origin = None
    elif (f.detected and f.known and f.ballUsable and 0. <= f.age < .23
          and 1.2 <= math.hypot(f.rx, f.ry) < math.inf):
        s.release_scan_origin = f.pose.x, f.pose.y, s.origin_epoch
    elif origin and (origin[2] != s.origin_epoch or math.hypot(f.pose.x-origin[0], f.pose.y-origin[1]) > .35):
        s.release_scan_origin = None
    watch_release = blind_hold and not f.detected and s.release_scan_origin is not None
    free_scan = (not d.passDeparted and not s.restartTouch_.waiting and (
        (back_inside and (not f.known or (not f.detected and f.age > .35)))
        or (blind_hold and d.supportTargetValid and not d.supportWalk
            and d.searchPlayer and d.searchPlayer != f.self_id)))
    if not (free_scan or watch_release):
        s.sector_scan = None
        return
    # A fixed supportLook at (0,0) is not an observation. First give the
    # head a chance, then show it the sectors beyond the mechanical yaw stops.
    decision.focus = False
    if s.sector_scan is None or not 0. <= f.now - s.sector_scan[1] <= .30:
        heading = f.pose.theta
        for old in reversed(s.world.history):
            ball = old.local_ball or old.team_ball
            if ball and 0. <= f.now - ball.seen < 1.2:
                heading = math.atan2(ball.y - f.pose.y, ball.x - f.pose.x)
                break
        s.sector_scan = (f.now, f.now, heading)
    start, _, heading = s.sector_scan
    # Like ClosestToTeamBall/ObservePoint, treat the report as a gaze target.
    # Only WorldModel.apply_boundary can re-enable play on local sightings.
    ball = d.tmBall.posToField
    guided = (back_inside and s.match.tm_ball_pos_reliable and not d.teamBallAmbiguous
              and 0. <= d.teamBallAge <= .75 and d.teamBallConfidence >= .25
              and abs(ball.x) < f.pitch.length * .5 - .15
              and abs(ball.y) < f.pitch.width * .5 - .15)
    if guided:
        bearing = math.atan2(ball.y - f.pose.y, ball.x - f.pose.x)
        # Keep the turn direction when noisy reports straddle +/- pi.
        if (abs(team_play.angle(bearing - f.pose.theta)) < math.pi - .20
                or abs(team_play.angle(bearing - heading)) > .30):
            heading = bearing
    s.sector_scan = start, f.now, heading
    elapsed = f.now - start - .45
    if elapsed <= 0. or any(age < .35 and math.hypot(p.x-f.pose.x, p.y-f.pose.y) < .80
                            for _, p, age, _ in s.world.observations):
        return
    if guided:
        decision.focus, decision.look = True, team_play.Point(ball.x, ball.y)
        yaw = heading
    else:
        side = 1 if f.self_id % 2 else -1
        sweep = .95 * math.sin(.5 * elapsed) if watch_release else 1.35 * math.sin(.70 * elapsed)
        yaw = team_play.angle(heading + side * sweep)
    error = team_play.angle(yaw - f.pose.theta)
    limit = .4 if watch_release else .75
    turn = 0. if guided and abs(error) < .25 else clamp(1.5 * error, -limit, limit)
    decision.target = strategy.Pose2D(f.pose.x, f.pose.y, yaw)
    decision.action, decision.skill = Action_walk, "scan_sector"
    decision.paced, decision.velocity = True, pass_plan.FocusWalk(0., 0., turn)


class SkillSelection:
    """One decision tick. Only the session owns persistent behavior state."""

    def __init__(self, s, f, owner):
        self.session = s
        self.data = s.data
        self.frame = f
        self.owner = owner

    def run(self):
        decision = self.referee()
        if decision is not None:
            return decision
        decision = self.penalty()
        if decision is not None:
            return decision
        decision = self.restart()
        if decision is not None:
            return decision
        decision = self.return_to_field()
        if decision is not None:
            return decision
        decision = self.receive_or_open()
        if decision is not None:
            return decision
        decision = self.keeper()
        if decision is not None:
            return decision
        decision = self.play_ball()
        if decision is not None:
            return decision
        return self.cover()

    def referee(self):
        self.out = Decision()
        self.out.owner = self.owner
        self.out.taker = (
            self.data.penaltyTaker
            if self.frame.penalty
            else (self.session.restart_.owner if self.data.restartPlan else self.data.kickoffTaker)
        )
        self.out.slot = team_play.slot(self.data.teamIntent)
        self.out.tactic = self.data.teamCoordination.assignedTactic
        self.out.receive = self.session.incomingPass_.sender

        if self.frame.stopped or not self.data.tmImAlive:
            return self.out
        if self.frame.shootout:
            if (
                self.frame.state != 3
                or self.session.shootout.spent
                or not self.frame.motionReady
                or not self.frame.upright
                or not self.frame.perceptionReady
                or not 0 < self.frame.kickingTeam < 255
                or self.frame.subState in ("STOP", "SET", "GET_READY")
                or self.frame.pitch.length <= 0.0
                or self.frame.pitch.goalWidth <= 0.48
                or not self.frame.pitch.penaltyDist > 0.0
            ):
                return self.out
            if self.frame.team == self.frame.kickingTeam:
                if self.frame.self_id == self.data.penaltyTaker and self.frame.kickSpeedSupported:
                    return self.session.shootout.taker(
                        self.session, self.frame, self.out, self.move, self.strike
                    )
            elif self.frame.self_id == self.frame.keeper:
                return self.session.shootout.keeper(self.session, self.frame, self.out, self.move)
            return self.out
        if (
            self.frame.state == 1
            and self.data.kickoffTargetValid
            and (not self.frame.penalty)
            and (not self.frame.restart)
        ):
            self.move(self.data.kickoffTarget, "ready")
            self.out.velocity = self.session.kickoffMemory.ready_velocity(
                self.frame, self.out.target, self.data.openingPassTakerPose
            )
            self.out.paced = True
            return self.out
        if self.frame.state != 3:
            return self.out

    def penalty(self):
        if self.frame.penalty:
            penalty_team = (
                self.frame.restartTeam if self.frame.restartTeam is not None else self.frame.kickingTeam
            )
            if penalty_team == 255:
                return self.out
            if self.frame.team != penalty_team:
                return self.guard(True) if self.frame.self_id == self.frame.keeper else self.out
            if self.frame.self_id != self.data.penaltyTaker:
                return self.out
            if not self.frame.detected:
                x = self.frame.pitch.length * 0.5 - self.frame.pitch.penaltyDist - 0.75
                if math.hypot(self.frame.pose.x - x, self.frame.pose.y) > 0.16:
                    return self.move(strategy.Pose2D(x, 0.0, 0.0), "penalty_approach")
                return self.out
            if not self.frame.kicking or self.session.penaltyY == 0.0:
                keeperY = 0.0
                for o in self.data.robots:
                    if (
                        o.posToField.x > self.frame.pitch.length * 0.5 - 0.85
                        and abs(o.posToField.y) < self.frame.pitch.goalWidth * 0.5
                    ):
                        keeperY = o.posToField.y
                self.session.penaltyY = (-1.0 if keeperY >= 0.0 else 1.0) * self.frame.pitch.goalWidth * 0.24
            if self.data.ball.range_ > 1.0:
                a = math.atan2(
                    self.session.penaltyY - self.frame.by, self.frame.pitch.length * 0.5 - self.frame.bx
                )
                return self.move(
                    strategy.Pose2D(
                        self.frame.bx - 0.45 * math.cos(a), self.frame.by - 0.45 * math.sin(a), a
                    ),
                    "penalty_approach",
                    False,
                )
            return self.strike(
                strategy.Pose2D(self.frame.pitch.length * 0.5, self.session.penaltyY),
                ball_speed.maximum,
                "shoot",
                True,
            )

    def restart(self):
        if self.data.restartPlan:
            if (
                self.frame.restartTeam if self.frame.restartTeam is not None else self.frame.kickingTeam
            ) == 255:
                return self.out
            if self.data.restartKick:
                p = copy_value(self.session.restart_.target)
                return self.strike(
                    strategy.Pose2D(p.x, p.y),
                    self.session.restart_.passLength,
                    "shoot" if self.data.restartDirect else "pass",
                    self.session.restart_.strong,
                )
            if self.data.restartLookValid:
                self.out.look = team_play.Point(self.data.restartLook.x, self.data.restartLook.y)
                self.out.focus = 1
            if self.data.restartMove:
                if self.session.restart_.own and not self.session.restart_.anchorKnown:
                    return self.move(self.data.restartTarget, "restart_search")
                if self.session.match.team_restart_receive:
                    self.out.look = team_play.Point(self.data.receiveLook.x, self.data.receiveLook.y)
                    return self.move(self.data.restartTarget, "receive", False)
                staging = bool(
                    self.session.restart_.own and self.session.restart_.owner == self.frame.self_id
                )
                if staging and self.data.restartKind == set_play.Kind_corner:
                    return self.move(self.data.restartTarget, "corner_staging", False)
                return self.move(
                    self.data.restartTarget,
                    "restart_position",
                    not self.data.receiveFlight and (not staging),
                )
            return self.out

    def return_to_field(self):
        if self.data.isOpponentKickingOff:
            return self.out
        # A nearly perpendicular throw-in has no inward tangent. Keep the
        # double-touch guard but allow a short, bounded return once the ball
        # has visibly rolled clear. Never infer this from team coordinates.
        if (
            not self.frame.restart
            and not self.frame.ballOut
            and self.session.restartTouch_.waiting
            and self.data.passDeparted
            and self.frame.known
            and self.frame.detected
            and self.frame.ballUsable
            and 0.0 <= self.frame.age < 0.23
            and not self.data.yieldingPassLane
            and abs(self.frame.pose.y) > self.frame.pitch.width * 0.5
            and abs(self.frame.pose.x) < self.frame.pitch.length * 0.5 - 0.28
        ):
            ball = team_play.Point(self.frame.bx, self.frame.by)
            future = team_play.Point(
                self.frame.bx + (0.5 + self.frame.age) * self.frame.vx,
                self.frame.by + (0.5 + self.frame.age) * self.frame.vy,
            )
            path = robotOffset(self.frame.pose, ball), robotOffset(self.frame.pose, future)
            inward = restart_touch.inwardStep(self.frame.pose, self.frame.pitch.width * 0.5)
            step = team_play.Point(0.70 * inward.x, 0.70 * inward.y)
            if restart_touch.safeSupport(step, *path, inward):
                self.out.restartBallPath = (*path, inward)
                self.out.ballObstacle, self.out.look, self.out.focus = ball, ball, True
                target = strategy.Pose2D(
                    self.frame.pose.x,
                    self.frame.pose.y - math.copysign(0.70, self.frame.pose.y),
                    self.frame.pose.theta,
                )
                return self.move(target, "support")
        if self.frame.ballOut:
            return self.move(
                strategy.Pose2D(
                    clamp(
                        self.frame.pose.x,
                        -self.frame.pitch.length * 0.5 + 0.35,
                        self.frame.pitch.length * 0.5 - 0.35,
                    ),
                    clamp(
                        self.frame.pose.y,
                        -self.frame.pitch.width * 0.5 + 0.35,
                        self.frame.pitch.width * 0.5 - 0.35,
                    ),
                    self.frame.pose.theta,
                ),
                "return_infield",
            )

    def receive_or_open(self):
        if self.data.receiveActive:
            self.out.look = team_play.Point(self.data.receiveLook.x, self.data.receiveLook.y)
            self.out.focus = 1
            return self.move(self.data.receiveTarget, "receive", False)
        if self.data.openingPassReady:
            return self.strike(
                strategy.Pose2D(self.session.openingPass_.target.x, self.session.openingPass_.target.y),
                self.session.openingPass_.length,
                "pass",
            )
        if self.data.openingPassHolding:
            if (
                self.frame.self_id == self.data.kickoffTaker
                and not self.frame.known
                and self.data.isKickingOff
                and not self.session.openingPass_.armed
            ):
                # During an authorized kickoff the designated taker may look
                # for the placed ball. Keep the body still and never infer contact.
                elapsed = max(0.0, self.frame.now - self.session.openingPass_.at)
                if elapsed < 2.0:
                    self.out.look = team_play.Point(0.0, 0.40 * math.sin(3.0 * elapsed))
                    self.out.focus = True
            return self.out if self.frame.self_id == self.data.kickoffTaker else self.kickoff_hold()
        if self.data.isKickingOff:
            if (
                self.frame.self_id == self.owner
                and self.data.kickoffBallTargetValid
                and not openingPassAssigned(self.session)
            ):
                return self.strike(
                    self.data.kickoffBallTarget,
                    math.hypot(
                        self.data.kickoffBallTarget.x - self.frame.bx,
                        self.data.kickoffBallTarget.y - self.frame.by,
                    ),
                    "pass",
                )
            return self.kickoff_hold()

    def keeper(self):
        if self.frame.self_id == self.frame.keeper:
            field = active_player.Field.from_pitch(self.frame.pitch)
            covers_loose_ball = keeper_covers_loose_ball(self.session, self.frame)
            if self.data.keeperGoalThreat or self.data.passDeparted or covers_loose_ball:
                return self.guard(False)
            if self.data.interceptRollingBall:
                return self.move(self.data.rollingInterceptTarget, "intercept", False)
            if (
                self.owner != self.frame.self_id
                or not self.frame.detected
                or (not active_player.keeperArea(team_play.Point(self.frame.bx, self.frame.by), field, True))
            ):
                return self.guard(False)

    def play_ball(self):
        command = self.session.finalKickStep_.command
        if self.session.duel_execution.controlling and command is not None and self.owner == self.frame.self_id:
            self.out.action, self.out.skill = Action_kick, command.skill
            self.out.target = strategy.Pose2D(*command.target, 0.)
            self.out.length, self.out.speed = command.length, command.speed
            self.out.strong, self.out.justHit = command.strong, command.just_hit
            return self.out
        if (
            self.owner == self.frame.self_id
            and (not self.data.yieldingPassLane)
            and (not self.data.passDeparted)
            and self.data.passReady
        ):
            return self.strike(self.data.passTarget, self.data.plannedPassLength, "pass")
        if (
            self.owner == self.frame.self_id
            and (not self.data.passDeparted)
            and self.data.shotTargetValid
            and (self.data.plannedKickAction == "duel_block")
        ):
            return self.move(self.data.shotTarget, "duel_block", False)
        if (
            self.owner == self.frame.self_id
            and (not self.data.passDeparted)
            and self.data.shotTargetValid
            and (not self.data.yieldingPassLane)
        ):
            length = self.data.plannedKickLength
            if self.data.plannedKickAction == "advance" or self.data.plannedKickAction == "duel_dribble":
                self.session.dribbleClose_, length = ball_speed.dribbleRequest(
                    self.frame.bx, math.hypot(self.frame.rx, self.frame.ry), self.frame.pitch,
                    self.session.dribbleClose_,
                )
            else:
                self.session.dribbleClose_ = False
            if not self.session.dribbleClose_ and (
                self.data.plannedKickAction == "advance" or self.data.plannedKickAction == "duel_dribble"
            ):
                return self.strike(
                    strategy.Pose2D(self.frame.bx + 1.0, self.frame.by), length, self.data.plannedKickAction
                )
            if self.data.plannedKickAction == "shoot":
                length = ball_speed.maximum
            return self.strike(
                self.data.shotTarget,
                length,
                self.data.plannedKickAction,
                self.data.plannedKickStrong,
            )

    def cover(self):
        if self.frame.self_id == self.frame.keeper:
            return self.guard(False)
        if (
            self.owner == self.frame.self_id
            and self.data.interceptRollingBall
            and (not self.data.passDeparted)
            and (not self.data.yieldingPassLane)
        ):
            return self.move(self.data.rollingInterceptTarget, "intercept", False)
        if self.data.observeTeamBall and (self.frame.known or self.session.match.tm_ball_pos_reliable):
            return observeTeamBall(self.out, self.frame, self.data, self.session.match.tm_ball_pos_reliable)
        if (
            not self.data.yieldingPassLane
            and (not self.data.passDeparted)
            and (not self.data.supportTargetValid)
            and (self.data.searchPlayer == self.frame.self_id or self.owner == self.frame.self_id)
        ):
            self.out.action = Action_search
            self.out.skill = "search"
            return self.out
        if self.data.supportTargetValid:
            self.out.look = team_play.Point(self.data.supportLook.x, self.data.supportLook.y)
            self.out.focus = 1
            if self.data.supportWalk:
                if not self.frame.restart:
                    local = self.frame.known and 0.0 <= self.frame.age < 0.55
                    if local:
                        self.out.ballObstacle = team_play.Point(self.frame.bx, self.frame.by)
                    elif self.session.match.tm_ball_pos_reliable and 0.0 <= self.data.teamBallAge < 0.65:
                        ball = self.data.tmBall.posToField
                        self.out.ballObstacle = team_play.Point(ball.x, ball.y)
                    if team_play.restartYield(self.data.teamIntent):
                        ball = self.out.ballObstacle
                        age = self.frame.age if local else self.data.teamBallAge
                        if (
                            ball is None
                            or (local and not self.frame.detected)
                            or age >= (0.23 if local else 0.30)
                        ):
                            return self.out
                        vx, vy = (
                            (self.frame.vx, self.frame.vy)
                            if local
                            else (self.data.tmBallVelocity.x, self.data.tmBallVelocity.y)
                        )
                        future = team_play.Point(ball.x + (0.5 + age) * vx, ball.y + (0.5 + age) * vy)
                        self.out.restartBallPath = (
                            robotOffset(self.frame.pose, ball),
                            robotOffset(self.frame.pose, future),
                        )
                        if not restart_touch.safeSupport(
                            robotOffset(self.frame.pose, self.data.supportTarget), *self.out.restartBallPath
                        ):
                            step = (
                                restart_touch.touchlineReturn(
                                    self.frame.pose, ball, future, 0.5 * self.frame.pitch.length
                                )
                                if abs(self.frame.pose.y) > 0.5 * self.frame.pitch.width
                                else restart_touch.supportDetour(
                                    self.frame.pose, self.data.supportTarget, ball, future, self.frame.pitch
                                )
                            )
                            if step:
                                return self.move(
                                    strategy.Pose2D(step.x, step.y, self.data.supportTarget.theta),
                                    "support",
                                    True,
                                )
                return self.move(self.data.supportTarget, "support", self.out.ballObstacle is not None)
        return self.out

    def move(self, pose, skill, avoid=True):
        self.out.action = Action_walk
        self.out.target = copy_value(pose)
        self.out.skill = skill
        self.out.avoidBall = avoid
        return self.out

    def kickoff_hold(self):
        if self.data.kickoffTargetValid:
            self.move(self.data.kickoffTarget, "kickoff_hold")
            self.out.velocity = self.session.kickoffMemory.hold_velocity(self.frame.pose, self.out.target)
            self.out.paced = True
        return self.out

    def strike(self, p, length, skill, strong=False):
        self.out.strong = strong
        self.out.justHit = (
            not self.data.restartPlan
            and (not self.frame.penalty)
            and (not self.data.isKickingOff)
            and (self.data.plannedPassJustHit if self.data.passReady else self.data.plannedKickJustHit)
        )
        self.out.token = (
            self.data.teamIntent.token if not self.frame.penalty and self.data.teamIntent.offerTo else 0
        )
        self.out.speed = ball_speed.nativeSpeedForLength(length, strong)
        if self.frame.known:
            self.out.action = Action_kick
            self.out.target = copy_value(p)
            self.out.length = length
            self.out.skill = skill
        else:
            self.out.action = Action_search
            self.out.skill = "search"
        return self.out

    def guard(self, penalty):
        line = -self.frame.pitch.length * 0.5
        x = line + (0.05 if penalty else 1.0)
        y = 0.0
        if penalty:
            if not self.frame.known:
                return self.out
            dx = self.frame.bx - line
            y = (
                math.copysign(self.frame.pitch.goalWidth * 0.5, self.frame.by)
                if abs(dx) < 0.0001
                else divide(self.frame.by * 0.05, dx)
            )
        else:
            if self.data.keeperGoalThreat:
                return self.move(self.data.keeperGoalBlock, "guard", False)
            # After a post rebound an unseen ball may extrapolate well
            # through the goal. Don't back-pedal over it to track that ghost.
            halfGoal = self.frame.pitch.goalWidth * 0.5
            blind = (
                self.frame.known
                and self.frame.age >= 0.23
                and self.frame.bx < line - 0.10
                and self.frame.pose.x <= line + self.frame.pitch.goalAreaLength
                and abs(self.frame.pose.y) <= halfGoal + 0.40
            )
            shared = self.session.match.tm_ball_pos_reliable
            if blind:
                shared = (
                    shared
                    and 0.0 <= self.data.teamBallAge < 0.45
                    and self.data.tmBall.posToField.x >= line - 0.09
                )
                if not shared and self.frame.age < 0.60:
                    # A lateral sprint back to the centre can also sweep the
                    # rebound into goal. Briefly keep the current footprint.
                    return self.move(self.frame.pose, "guard", False)
            if self.frame.known and not blind:
                ball = team_play.Point(self.frame.bx, self.frame.by)
                speed, age = math.hypot(self.frame.vx, self.frame.vy), self.frame.age
            elif shared:
                point = self.data.tmBall.posToField
                ball = team_play.Point(point.x, point.y)
                v = self.data.tmBallVelocity
                speed, age = math.hypot(v.x, v.y), self.data.teamBallAge
            else:
                ball = team_play.Point()
                speed, age = 0.0, float("inf")
            target = keeper_position.guard(
                ball,
                line,
                halfGoal,
                self.frame.pitch.goalAreaLength,
                self.frame.pitch.width * 0.5,
            )
            if blind:
                target.point.x = max(target.point.x, self.frame.pose.x)
            if (
                self.owner
                and self.owner != self.frame.self_id
                and 0.0 <= age <= 0.45
                and speed <= 0.25
                and line - 0.09 <= ball.x <= line + 0.70
                and abs(ball.y) <= halfGoal
            ):
                mate = self.data.tmStatus[self.owner - 1]
                if (
                    mate.isAlive
                    and mate.coordination.poseValid
                    and 0.0 <= self.session.teamReportAge(mate) <= 0.60
                    and team_play.upright(mate.intent)
                    and team_play.distance(mate.robotPoseToField, ball) < 1.2
                ):
                    target.point = keeper_position.leaveClearanceSpace(
                        target.point, self.frame.pose, ball, halfGoal
                    )
                    self.out.ballObstacle = ball
            return self.move(
                strategy.Pose2D(target.point.x, target.point.y, target.yaw),
                "guard",
                self.out.ballObstacle is not None,
            )
        y = clamp(y, -self.frame.pitch.goalWidth * 0.5, self.frame.pitch.goalWidth * 0.5)
        return self.move(
            strategy.Pose2D(
                x,
                y,
                math.atan2(self.frame.by - self.frame.pose.y, self.frame.bx - self.frame.pose.x)
                if self.frame.known
                else 0.0,
            ),
            "guard",
            False,
        )


def openingPassAssigned(session):
    receiver = session.openingPass_.receiver
    return (
        session.openingKickoff_.playing()
        and 1 <= receiver <= 5
        and session.data.penalty[receiver - 1] == strategy.PENALTY_NONE
    )


def kickHeading(session, frame, decision):
    """Keep the reference's committed aim while the observed ball moves."""
    d = session.data
    restart = (
        d.restartPlan
        and session.restart_.own
        and session.restart_.owner == frame.self_id
        and session.restart_.readySince > 0.0
    )
    kickoff = d.isKickingOff and not restart and not frame.penalty
    side_pass = kickoff and openingPassAssigned(session)
    if restart:
        return session.restart_.kickHeading
    if side_pass:
        origin = session.openingPass_.origin
    elif d.passReady and session.openPass_.armed:
        origin = session.openPass_.origin
    elif (
        not restart
        and not frame.penalty
        and not kickoff
        and not d.passReady
        and d.shotTargetValid
        and session.finalKickStep_.active()
    ):
        return session.finalKickStep_.direction
    else:
        origin = team_play.Point(frame.bx, frame.by)
    return math.atan2(decision.target.y - origin.y, decision.target.x - origin.x)
