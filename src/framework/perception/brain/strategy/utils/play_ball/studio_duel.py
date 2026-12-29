"""Studio open-play duels. All deadlines use the simulation frame clock."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .. import team_play
from . import duel, geometry, types
from .studio_clearance import PressureClear, StudioApproach

OUTLETS = ("duel_steal", "duel_clear")
TRACKED_EXITS = (*OUTLETS, "defensive_clear")
CONTEST = (*OUTLETS, "duel_shot")
SHOTS = ("shoot", "duel_shot")
URGENT_KICKS = (*CONTEST, "shoot", "clear", "defensive_clear", "goal_mouth_clear", "duel_dribble")
RELEASE_SIDE = .50
RESELECT_EXIT = .80
BLOCK_AFTER = 1.20
PRESSURE_RESELECT = .45
PRESSURE_BLOCK = .85


def _close_rebound(world, frame, goal, post):
    """A recent shot towards the goal mouth stopped or came back within reach."""
    if (not 0. <= goal - frame.bx <= frame.pitch.goalAreaLength or abs(frame.by) > post
            or math.hypot(frame.rx, frame.ry) > .75 or frame.vx > .30):
        return False
    for row in reversed(world.history):
        if frame.now - row.stamp > .60 or row.state != 3 or row.restart:
            break
        ball = row.local_ball
        if (not ball or not 0. < frame.now - frame.age - ball.seen <= .60
                or ball.vx < 1. or ball.vx - frame.vx < 1.):
            continue
        # A shot aimed across the line must have slowed much faster than
        # normal rolling friction. A stationary ball alone is insufficient.
        if (0. <= goal - ball.x <= frame.pitch.penaltyAreaLength
                and abs(ball.y + (goal - ball.x) * ball.vy / ball.vx) <= post):
            return True
    return False


def just_hit(session, frame, skill, target=None):
    """Select the contact mode for a challenge, an angled strike or an urgent exit."""
    data = session.data
    world = session.world.current
    distance = math.hypot(frame.rx, frame.ry)
    if (not session.config.studioTactics or skill not in URGENT_KICKS or not frame.simulation or frame.state != 3
            or frame.kickingTeam != 255 or frame.restart or frame.penalty or frame.shootout
            or data.restartPlan or data.isKickingOff or data.isOpponentKickingOff or data.passReady
            or not frame.known or not frame.ballUsable or not frame.detected
            or frame.poseJump or frame.ballOut or frame.ballMisses or not 0. <= frame.age <= .23
            or distance > 1.20):
        return False

    # Use the walking kick's justHitTheBall input for off-axis first
    # touches. Keep placement inside the attacking quarter and on passes.
    target = target or data.shotTarget
    heading = math.atan2(target.y - frame.by, target.x - frame.bx)
    turn = abs(team_play.angle(heading - frame.pose.theta))
    speed = math.hypot(frame.vx, frame.vy)
    central = abs(frame.by) < frame.pitch.width * .25
    first = (eligible(frame) and session.studioPlay.active and not session.restartTouch_.waiting
             and not data.receiveActive and not data.interceptRollingBall
             and distance < .78 and speed < .45)
    if first and skill == "shoot" and frame.bx < frame.pitch.length * .25 and turn >= math.radians(35.):
        return True
    # On the wing a rushed cross-body clearance can go straight out.
    if (first and skill in ("defensive_clear", "duel_steal") and abs(frame.pose.theta) > math.pi / 2
            and turn >= math.radians(45.) and central):
        return True

    # Like B-Human's Zweikampf, prefer contact once a real challenge has
    # an executable kick. A duel label by itself also occurs on empty wings.
    contest = (session.duelActive_ and skill in (*CONTEST, "duel_dribble", "defensive_clear")
               and not data.receiveActive and not data.interceptRollingBall and not frame.visualCancelPending)
    wing = (frame.bx < -frame.pitch.circleRadius and abs(frame.by) > .325 * frame.pitch.width
            and skill in (*OUTLETS, "defensive_clear") and distance <= .70)
    # A straight shot with space already reaches the ball quickly. Rushing
    # that swing can make the shin hit first. Keep a committed turn direct
    # while the same challenger is still present, even as the torso aligns.
    previous = getattr(session, "referenceKick_", None)
    sight = getattr(session, "referenceKickSight_", None)
    committed = (frame.kicking and frame.visualExecuting and previous and previous.justHit
                 and previous.skill == skill and not previous.token and sight
                 and 0. <= frame.now - sight[0] <= .25
                 and math.hypot(frame.bx - sight[1], frame.by - sight[2]) < .18)
    urgent = contest and (skill in OUTLETS or turn >= math.radians(42.) or committed)
    radius = 1.35 if urgent else 1.20 if wing else .85
    if world:
        challengers = [r for r in world.opponents if r.trusted and 0. <= frame.now - r.stamp <= .25
                       and (math.hypot(r.x - frame.bx, r.y - frame.by) < radius or r.visual_id in world.closing)]
        if challengers:
            # A frontal steal has a narrow pocket. With room for the
            # swing, precise contact takes fewer setup steps in Studio.
            if (first and central and distance < .50 and speed < .35
                    and skill == "duel_steal" and len(challengers) == 1
                    and session.playBall_.duelPose.kick.forwardSteal
                    and abs(frame.pose.theta) < math.radians(50.)
                    and (not frame.kicking or getattr(session, "referenceKickRange_", 0.) < .50)):
                rival = challengers[0]
                if (rival.visual_id not in world.closing and .40 < rival.x - frame.bx < .75
                        and abs(rival.y - frame.by) < .15):
                    return False
            return True

    goal, post = frame.pitch.length * .5, frame.pitch.goalWidth * .5
    if skill in ("shoot", "duel_shot"):
        return _close_rebound(session.world, frame, goal, post)
    # Recheck even a retained post clearance against the current ball.
    if skill == "goal_mouth_clear":
        return (math.hypot(frame.bx + goal, abs(frame.by) - post) < .60
                or (0. <= frame.bx + goal <= .50 and abs(frame.by) <= post))
    return 0. <= frame.bx + goal <= .50 and abs(frame.by) <= post


def close_pressure(play):
    """A slow ball at our feet with a recently observed rival in tackling range."""
    return (play.session.config.studioTactics and play.session.studioPlay.active
            and play.now >= play.session.studioPlay.opening_until
            and play.data.ball.range_ <= .40 and play.data.ballEstSpeed < .35
            and any(r.trusted and 0. <= play.now - r.stamp <= .20
                    and team_play.distance(play.base, r) < .85
                    for r in play.session.world.current.opponents))


def quick_exit(play, kick):
    """Rate a playable shoulder before committing to a cross-body clearance."""
    pressured_shot = (kick.action == "duel_shot" and play.base.x < 0.
                      and not play.data.tmImInVisualKick and close_pressure(play))
    if ((kick.action != "duel_clear" and not pressured_shot) or kick.receiver or play.defensive or play.keeper
            or not play.uncommitted or play.just_received or not play.fresh
            or play.data.interceptRollingBall or play.session.finalKickStep_.active()
            or (play.data.tmImInVisualKick and play.old_action in TRACKED_EXITS)
            or play.data.ball.range_ > .85 or play.rival_distance >= 1.35
            or not play.session.studioApproach or not eligible(play.session.studioApproach[0])):
        return kick
    turn = abs(team_play.angle(geometry.bearing(play.base, kick.target) - play.yaw))
    if turn < math.radians(55. if pressured_shot else 70.):
        return kick
    approach = StudioApproach(play, *play.session.studioApproach)
    # Keep a side swing: aiming straight between the feet can require an
    # extra setup step. Only switch if it saves at least 30 degrees of yaw.
    def reachable(heading):
        rotation = abs(team_play.angle(heading - play.yaw))
        return (math.radians(15.) <= rotation < min(math.radians(50.), turn - math.radians(30.))
                and approach.reachable(play, heading))

    alternative = duel.reachableExit(
        play.base, play.robot, play.yaw, play.pitch, play.kick_obstacles,
        play.visible_blockers, play.session.passRolloutDeceleration_, reachable,
    )
    return alternative if alternative.rating >= 0. else kick


def eligible(frame, *, blocking=False):
    return (
        frame.simulation and frame.state == 3 and frame.kickingTeam == 255
        and frame.self_id != frame.keeper and not frame.restart and not frame.penalty
        and not frame.stopped and not frame.ballOut and not frame.shootout
        and frame.localized and frame.upright and frame.motionReady and not frame.poseJump
        and frame.ballUsable and frame.known and frame.detected and not frame.ballMisses
        and 0. <= frame.age <= .15 and frame.rx > .0 and math.hypot(frame.vx, frame.vy) < .60
        and (blocking or not frame.visualCancelPending) and not frame.adoptedToken
    )


@dataclass
class CloseDuel:
    """One nearby ball and one continuous approach, independent of tactical rescoring."""

    stamp: float
    key: tuple | None
    origin: tuple[float, float]
    heading: float
    aim: duel.DuelPose | None = None
    conflict: float = -1.
    proposed: float = 0.
    proposed_at: float = -1.
    exposure: float = -1.
    progress_at: float = -1.
    best_range: float = math.inf
    best_setup: float = math.inf
    best_turn: float = math.inf
    blocking: bool = False
    redirected: bool = False

    @property
    def stalled(self):
        return self.progress_at >= 0. and self.stamp - self.progress_at >= RELEASE_SIDE

    def advance(self, frame):
        if (not eligible(frame, blocking=self.blocking)
                or not self.blocking and not (frame.kicking and frame.visualAcknowledged)
                or self.key != frame.odomKey or not 0. <= frame.now - self.stamp <= .30
                or math.dist(self.origin, (frame.bx, frame.by)) >= .18):
            return False
        if frame.visualCancelPending:
            # Preserve a passive block for at most .30 s across the cancel
            # handshake. Never count a pending cancel as a fresh request.
            return True
        self.stamp = frame.now
        distance = math.hypot(frame.rx, frame.ry)
        if self.aim is not None:
            if self.aim.kick.action == "defensive_clear" and distance < self.best_range - .04:
                self.best_range = distance
                self.progress_at = frame.now - frame.age
            return frame.visualExecuting and frame.requestNs > 0 and distance < .65
        if distance > 1.20:
            return False
        self.measure(frame)
        if self.progress_at == frame.now:
            self.redirected = False
        return True

    def measure(self, frame):
        # Compare against the same field heading throughout a detour. A new
        # tactical angle must not manufacture progress or restart the timer.
        distance = math.hypot(frame.rx, frame.ry)
        angle = team_play.angle(self.heading - frame.pose.theta)
        setup = math.hypot(frame.rx - .4 * math.cos(angle), frame.ry - .4 * math.sin(angle))
        if distance < self.best_range - .04:
            self.best_range = distance
            self.progress_at = frame.now
        if setup < self.best_setup - .05:
            self.best_setup = setup
            self.progress_at = frame.now
        if abs(angle) < self.best_turn - math.radians(12.):
            self.best_turn = abs(angle)
            self.progress_at = frame.now

    def select(self, play, kick):
        """Only replace an ordinary outlet. Never delay an intercept, pass or goal-line save."""
        data = play.data
        if (play.keeper or play.clearing_mouth or play.goal_line_clearance
                or play.session.openPass_.receiver or data.passReady or data.receiveActive
                or data.interceptRollingBall or data.restartKind or data.isKickingOff
                or data.isOpponentKickingOff or not play.fresh or data.ballEstSpeed >= .60
                or kick.receiver or kick.forwardSteal or not play.session.studioApproach
                or play.session.studioApproach[0].visualCancelPending):
            return kick
        defensive_exit = self.aim is not None and self.aim.kick.action == "defensive_clear"
        if play.defensive != defensive_exit or defensive_exit != (kick.action == "defensive_clear"):
            return kick
        if self.aim is not None:
            return self.keep_exit(play, kick)
        stuck_shot = (kick.action in SHOTS and play.base.x < 0. and play.rival_distance < .90
                      and play.old_action in SHOTS)
        pressured = close_pressure(play) and not play.session.finalKickStep_.active()
        if (self.stamp - self.progress_at < (PRESSURE_RESELECT if pressured else RESELECT_EXIT)
                or not play.session.duelActive_
                or data.ball.range_ > .85 or not (stuck_shot or kick.action in CONTEST) or not play.uncommitted):
            return kick

        approach = StudioApproach(play, *play.session.studioApproach)

        def direct(heading):
            return approach.reachable(play, heading, allow_contact=False)

        if not stuck_shot and direct(geometry.bearing(play.base, kick.target)):
            return kick
        # A physical step blocked by a post or fallen player needs the
        # guarded retreat in constrain_approach, even after a timeout.
        if any((o.fallen or o.fixed) and team_play.distance(o.center, approach.ball)
               < o.bodyRadius + o.padding + .40 for o in approach.local):
            return kick
        alternative = duel.reachableExit(
            play.base, play.robot, play.yaw, play.pitch, play.kick_obstacles,
            play.visible_blockers, play.session.passRolloutDeceleration_, direct,
        )
        if alternative.rating >= 0.:
            self.redirected = True
            return alternative
        if self.stamp - self.progress_at >= (PRESSURE_BLOCK if pressured else BLOCK_AFTER) and play.rival_distance < .90:
            # No reachable exit. Use Zweikampf's normal goal-side blocking pose.
            self.blocking = True
            return duel.duelBlock(play.base, play.pitch)
        return kick

    def keep_exit(self, play, kick):
        # Studio reports the executing policy, but can lack a per-plan ACK.
        # Anchor the last published outlet, never a merely proposed direction.
        if (kick.action not in TRACKED_EXITS or play.old_action != self.aim.kick.action
                or not play.data.shotTargetValid or not play.data.tmImInVisualKick
                or play.execution.request_ns <= 0 or self.aim.kick.forwardSteal):
            return kick
        proposed = geometry.bearing(play.base, kick.target)
        delta = team_play.angle(proposed - self.heading)
        if (not play.defensive and close_pressure(play) and not play.session.finalKickStep_.active()
                and abs(team_play.angle(proposed - play.yaw)) + math.radians(35.)
                < abs(team_play.angle(self.heading - play.yaw))
                and StudioApproach(play, *play.session.studioApproach).reachable(play, proposed)):
            # A much shorter, already checked turn can beat the challenger.
            return kick
        if abs(delta) < math.radians(45.):
            self.proposed_at = -1.
            return kick
        if self.conflict < 0.:
            self.conflict = self.stamp
        if self.stamp - self.conflict >= .35:
            return kick
        sight = play.data.ball.timePoint.value
        if self.proposed_at < 0. or abs(team_play.angle(proposed - self.proposed)) > math.radians(15.):
            self.proposed_at, self.proposed, self.exposure = self.stamp, proposed, sight
        # Finish the aligned steal instead of starting a large turn as the
        # foot swings. The lane, setup and approach are rechecked below.
        finishing = (self.aim.kick.action == "duel_steal" and kick.action == "duel_clear"
                     and self.aim.kick.justHit and self.stamp - self.aim.updatedAt < .65
                     and play.data.ball.range_ < .45 and play.data.ballEstSpeed < .35
                     and abs(team_play.angle(self.heading - play.yaw)) < math.radians(45.)
                     and abs(team_play.angle(proposed - play.yaw)) > math.radians(70.))
        if not finishing and self.stamp - self.proposed_at >= .15 and sight > self.exposure:
            return kick

        if play.defensive:
            # Facing our goal, a small yaw change across +/-pi can flip
            # the exit by 160 degrees. Only keep a safe, executable ray.
            # Never defer a new short turn or hold through a fresh blocker.
            if (abs(team_play.angle(proposed - play.yaw)) < math.radians(65.)
                    or not play.uncommitted or play.data.ballEstSpeed > .35):
                return kick
            approach = PressureClear(play, *play.session.studioApproach)
            held = self.aim.checkedExit(
                play.base, play.yaw, play.pitch, play.visible_blockers, play.kick_obstacles,
                play.session.passRolloutDeceleration_, play.robot, True,
                heading=self.heading, max_turn=math.radians(125.),
            )
            if held and approach.playable(play, self.heading, held.length):
                return held
            return kick

        approach = StudioApproach(play, *play.session.studioApproach)
        step = math.copysign(math.radians(10.) / 3., delta)
        for offset in (0., step, -step, 2 * step, -2 * step, 3 * step, -3 * step):
            heading = team_play.angle(self.heading + offset)
            held = self.aim.checkedExit(
                play.base, play.yaw, play.pitch, play.visible_blockers, play.kick_obstacles,
                play.session.passRolloutDeceleration_, play.robot, False, heading=heading,
            )
            if held is not None and approach.reachable(play, heading, allow_contact=False):
                return held
        return kick


def remember(session, frame, decision):
    """Record the final output after ownership, cancellation and walking guards."""
    previous = session.studioDuel
    blocking = bool(previous and previous.blocking)
    if (not eligible(frame, blocking=blocking) or decision.token or decision.interceptSeconds
            or session.data.interceptRollingBall or session.data.receiveActive
            or session.data.passReady or session.openPass_.receiver
            or session.data.isKickingOff or session.data.isOpponentKickingOff
            or session.data.restartPlan):
        return None
    if blocking and (decision.skill == "duel_block" or frame.visualCancelPending and decision.skill == "hold"):
        return previous
    pressed_shot = (decision.skill in SHOTS and frame.bx < 0. and decision.justHit
                    and session.duelActive_)
    defensive = decision.skill == "defensive_clear"
    if not pressed_shot and not defensive and decision.skill not in CONTEST:
        return None
    distance = math.hypot(frame.rx, frame.ry)
    if pressed_shot or decision.avoidanceSide or decision.approach:
        if defensive or not session.duelActive_ or distance > 1.20:
            return None
        if previous and previous.aim is None:
            previous.blocking = False
            return previous
        memory = CloseDuel(frame.now, frame.odomKey, (frame.bx, frame.by), decision.kickHeading)
        memory.measure(frame)
        return memory

    if decision.skill not in TRACKED_EXITS or session.playBall_.duelPose.kick.forwardSteal:
        return None
    # A new command alone is not progress. Recheck both approaches until
    # the player moves or the original shot actually becomes reachable.
    if not defensive and previous and previous.redirected:
        previous.blocking = False
        return previous
    continuing = (previous and previous.aim is not None and previous.aim.kick.action == decision.skill
                  and abs(team_play.angle(decision.kickHeading - previous.heading)) <= math.radians(15.) + 1e-6)
    if not continuing and distance >= .50:
        return None
    ball = team_play.Point(frame.bx, frame.by)
    target = geometry.polar(ball, team_play.distance(ball, decision.target), decision.kickHeading)
    kick = types.Kick(target, decision.length, 0., decision.strong, decision.skill, decision.justHit)
    if continuing:
        # Keep small corrections and their power, without moving the
        # original ball or the replacement confirmation deadline.
        previous.heading = decision.kickHeading
        previous.aim.ball, previous.aim.kick = ball, kick
        return previous
    return CloseDuel(frame.now, frame.odomKey, (frame.bx, frame.by), decision.kickHeading,
                     aim=duel.DuelPose(kick=kick, ball=ball, updatedAt=frame.now))
