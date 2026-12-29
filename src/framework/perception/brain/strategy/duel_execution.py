"""Match a physical K1 policy step to the field-space exit which supplied it."""

import math
from collections import deque
from dataclasses import dataclass, field, replace

from .robocup_common import ball_speed
from .utils import keeper_position, team_play, visual_avoidance
from .utils.play_ball import contact_step, duel, geometry, types


@dataclass(frozen=True)
class SupportStep:
    """Prediction from the inference that adopted the plan, not a contact sensor."""

    remaining: float
    duration: float
    swing: tuple
    support: tuple

    @classmethod
    def read(cls, frame):
        packet = frame.kickStep
        if not isinstance(packet, dict) or not frame.executedPlanNs:
            return None
        try:
            stamp = packet["stamp_ns"]
            phase, hz, side = packet["phase"], packet["hz"], packet["support"]
            lx, ly, rx, ry = packet["feet"]
            age = frame.now - stamp * 1e-9
            if (stamp < frame.executedPlanNs or not -.005 <= age <= .08
                    or not 0. <= phase < 1. or not 1. <= hz <= 2. or side not in (-1, 0, 1)
                    or not (math.hypot(lx, ly) < .5 and math.hypot(rx, ry) < .5)):
                return None
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        # Same swing boundaries as the K1 intercept planner. Project the
        # phase through transport, never a measured support across a transfer.
        age = max(0., age)
        predicted = (phase + hz*age) % 1.
        remaining = (.44 - predicted) % .5 / hz
        same_step = age < (.44 - phase) % .5 / hz
        left = side == -1 if side and same_step else predicted < .44 or predicted >= .94
        feet = ((lx, ly), (rx, ry))
        return cls(remaining or .5 / hz, .5 / hz, *(feet if left else feet[::-1]))

    def arrival(self, play, heading):
        """Earliest plausible contact for either foot, in seconds."""
        p = play.data.ball.posToRobot
        c, s = math.cos(play.yaw), math.sin(play.yaw)
        vx, vy = play.velocity.x*c + play.velocity.y*s, play.velocity.y*c - play.velocity.x*s
        config = play.session.config
        angle = team_play.angle(heading - play.yaw)
        # Put the foot behind the ball, along the *proposed* exit.
        x, y = p.x - .15*math.cos(angle), p.y - .15*math.sin(angle)

        def reach(foot, wait):
            dx, dy = x - foot[0], y - foot[1]
            eta = max(wait, abs(dx)/config.vxLimit, abs(dy)/config.vyLimit)
            dt = min(eta, self.duration)
            return max(wait, abs(dx + vx*dt)/config.vxLimit, abs(dy + vy*dt)/config.vyLimit)

        return min(reach(self.swing, 0.), reach(self.support, self.remaining))

    def horizon(self, eta):
        # If this foot cannot finish before transfer, include the next
        # swing. Keep two policy ticks of margin on either side.
        duration = self.remaining
        if duration < eta + .04:
            duration += self.duration
        return min(contact_step.ContactStep_maximumTime, max(contact_step.ContactStep_stepTime, duration + .04))


@dataclass
class Issued:
    command: contact_step.ContactCommand
    pose: duel.DuelPose
    odom_ball: tuple | None

    @property
    def stamp(self):
        return self.command.stamp

    @property
    def heading(self):
        return self.command.heading


@dataclass
class DuelExecution:
    # Publications at 50 Hz can repeat the same cognition sample. Never
    # substitute the most recently proposed exit for an earlier adoption.
    sent: deque = field(default_factory=lambda: deque(maxlen=24))
    current: Issued | None = None
    redirect_since: float = -1.
    anchor: tuple | None = None
    key: tuple | None = None
    held: bool = False
    finishing_shot: bool = False
    controlling: bool = False
    exit_reason: str = ""
    waiting_motion: bool = False
    guards: list | None = None
    rolling_contact: bool = False
    step: SupportStep | None = None
    redirect_until: float = -1.
    contact_redirect: bool = False
    follow_until: float = -1.
    touch_eta: float | None = None
    rival_eta: float | None = None

    def observe(self, frame, previous_step):
        self.waiting_motion = (frame.kicking and frame.visualAcknowledged and not frame.visualExecuting
                               and not frame.visualCancelPending and not frame.adoptedToken)
        self.controlling = False
        self.exit_reason = ""
        if previous_step.command is not None:
            if frame.visualCancelPending:
                self.release(previous_step, "cancel_pending")
            elif frame.poseJump or frame.odomKey != self.key:
                self.release(previous_step, "pose_reset")
            elif not frame.upright or not frame.localized or not frame.motionReady:
                self.release(previous_step, "not_ready")
        self.held = False
        self.finishing_shot = False
        self.rolling_contact = False
        self.step = None
        self.touch_eta = self.rival_eta = None
        previous, self.current = self.current, None
        if not previous:
            self.redirect_since = -1.
            self.follow_until = -1.
        if (not frame.kicking or not frame.visualAcknowledged or frame.visualCancelPending
                or frame.poseJump or frame.odomKey != self.key or not frame.known
                or not frame.ballUsable or frame.stopped or frame.restart or frame.kickingTeam != 255
                or frame.penalty or frame.shootout or not frame.upright or not frame.localized):
            self.sent.clear()
            self.key = frame.odomKey
            return
        if not frame.visualExecuting or frame.adoptedToken or frame.requestNs <= 0:
            return
        stamp = frame.executedPlanNs
        for entry in reversed(self.sent):
            if stamp is None:
                # Legacy status only identifies the publication. It must
                # belong to the latest plan; do not guess across changes.
                if entry.stamp > frame.requestNs:
                    return
            elif stamp != entry.stamp:
                continue
            if not 0. <= frame.now - entry.stamp * 1e-9 <= .20:
                return
            self.current = entry
            self.step = SupportStep.read(frame)
            if (not previous or previous.pose.kick.action != entry.pose.kick.action
                    or abs(team_play.angle(previous.heading - entry.heading)) > math.radians(15.)
                    or previous.pose.kick.strong != entry.pose.kick.strong):
                self.redirect_since = -1.
                self.follow_until = -1.
            return

    def publish(self, frame, decision, pose, step=None):
        """Commit exactly what passed the action gates, without freezing the path."""
        command = contact_step.ContactCommand.capture(round(frame.now * 1e9), decision)
        if step is not None:
            if decision.interceptSeconds and not self.rolling_contact:
                self.release(step, "intercept")
            else:
                if step.command is None:
                    step.command = command
                # A clear path can still be awaiting a second exposure.
                # This never moves the original step deadline.
                step.detour = bool(decision.avoidanceSide or decision.approach
                                   or step.detour and self.waiting_motion)
        # An intercept is an advisory on the same request. If motion
        # actually takes it there will be no matching kick ACK.
        # Motion can finish a soft setup detour on the kick network.
        # Record that publication for an exact ACK, never infer adoption
        # from the detour itself or from a legacy transport timestamp.
        soft = (step is not None and decision.duelPath == "setup" and abs(decision.avoidanceSide) == 1
                and frame.executedPlanNs is not None)
        if (decision.token or (decision.avoidanceSide and not soft) or decision.approach
                or decision.skill not in ("shoot", "clear", "duel_shot", "duel_clear", "duel_steal", "defensive_clear")):
            return
        ball = team_play.Point(frame.bx, frame.by)
        target = geometry.polar(ball, team_play.distance(ball, decision.target), decision.kickHeading)
        kick = types.Kick(target, decision.length, 0., decision.strong, decision.skill, decision.justHit,
                          forwardSteal=decision.skill == "duel_steal" and pose.kick.forwardSteal)
        saved = duel.DuelPose(kick=kick, ball=ball, updatedAt=frame.now, forwardSince=pose.forwardSince)
        self.sent.append(Issued(command, saved, frame.odomBall))

    def contest_rolling(self, play):
        """Offer both plans to motion; never erase a real intercept hint."""
        if not (play.data.interceptRollingBall and self.current and play.can_replan and play.fresh
                and play.session.duelActive_ and not play.data.passReady and play.seen_age <= .15
                and play.data.ball.range_ <= .52 and .30 <= play.data.ballEstSpeed <= .90):
            return False
        ball = play.data.ball.posToRobot
        c, s = math.cos(play.yaw), math.sin(play.yaw)
        vx = play.velocity.x*c + play.velocity.y*s
        vy = play.velocity.y*c - play.velocity.x*s
        if ball.x < .09 or vx >= -.15:
            return False
        eta = max(0., ball.x - .215) / -vx
        if eta > .42 or abs(ball.y + eta*vy) > .27:
            return False
        self.rolling_contact = not keeper_position.ownGoalShot(
            play.base, play.velocity, -play.pitch.x, play.pitch.goalWidth*.5, play.session.decelerationMps2
        ).valid
        return self.rolling_contact

    def assess(self, play):
        if not (self.current and self.step and play.can_replan and play.session.duelActive_
                and not play.motion_intercept and play.data.shotTargetValid and not play.departing
                and play.data.ball.range_ <= .50 and .04 < play.data.ball.posToRobot.x <= .42
                and abs(play.data.ball.posToRobot.y) < .27
                and play.radial_speed < .60 and play.seen_age <= .20):
            return
        self.touch_eta = self.step.arrival(play, self.current.heading)
        # Estimate the opponent's earliest possible contact, including
        # blind-side and unclassified players but excluding prone bodies.
        for o in play.visible_blockers:
            if o.static or o.teammate or o.own_shirt or not 0. <= o.age <= .25:
                continue
            dx, dy = o.position.x - play.base.x, o.position.y - play.base.y
            gap = math.hypot(dx, dy)
            closing = (dx*play.velocity.x + dy*play.velocity.y) / max(.01, gap)
            speed = play.session.config.vxLimit
            eta = max(0., (gap - .118 - duel.BALL_RADIUS - speed*o.age) / max(.1, speed + closing))
            if self.rival_eta is None or eta < self.rival_eta:
                self.rival_eta = eta

    def release(self, step, reason):
        """End the commitment, not the visual session. A legal replacement can run now."""
        if step.command is not None:
            self.exit_reason = reason
        self.finishing_shot = False
        self.controlling = False
        step.close()

    def control(self, play):
        """Resolve the entire last step before any tactical candidate is built."""
        self.assess(play)
        session = play.session
        step = session.finalKickStep_
        shift = step.displacement(
            play.base, session.odomBall_, session.odomKey_,
            slow=(play.data.tmImInVisualKick and play.data.ballEstSpeed < .25 and play.seen_age <= .20),
        )
        if (step.used or step.firstShotRequest) and (
                play.data.ball.range_ > .9 or shift >= contact_step.ContactStep_resetDistance):
            self.release(step, "ball_moved")
            session.finalKickStep_ = contact_step.ContactStep()
            return False

        self.finish_shot(play, step)
        self._adopt_outlet(play, step)
        if not step.active():
            return False
        reason = self._exit_reason(play, step)
        if reason:
            self.release(step, reason)
            return False

        # A visual-mode ACK alone never extends the adoption window.
        request = play.execution.request_ns
        if step.command is not None:
            request = self.current.stamp if step.command.matches(self.current) else 0
            self.controlling = True
        if not play.execution.token and step.acknowledge(play.now, request):
            if (self.touch_eta is not None and self.current.pose.kick.action == play.old_action
                    and abs(team_play.angle(self.current.heading - step.direction)) < math.radians(5.)):
                step.until = min(play.now + self.step.horizon(self.touch_eta),
                                 step.began + contact_step.ContactStep_maximumTime)
            elif step.command and self.rolling_contact:
                step.until = step.began + contact_step.ContactStep_maximumTime
            if step.command and self.rolling_contact:
                # The exit scorer must use this same transfer, rather
                # than starting another one when the ball rolls away.
                self.contact_redirect = True
                self.redirect_since, self.redirect_until = step.began, step.until
                self.anchor = play.session.odomBall_ or (play.base.x, play.base.y)
                self.follow_until = -1.
        return True

    def _adopt_outlet(self, play, step):
        """A kick started on approach can enter toe range between decisions."""
        issued = self.current
        if (step.used or not issued or not play.first_touch or not play.fresh
                or not play.data.shotTargetValid or not play.contact_ball(True)
                or play.data.ball.range_ > .35 or not play.session.duelActive_
                or play.old_action not in ("duel_steal", "duel_clear", "defensive_clear", "clear")):
            return
        kick = issued.pose.kick
        if (kick.action != play.old_action or kick.length != play.data.plannedKickLength
                or kick.strong != play.data.plannedKickStrong
                or abs(team_play.angle(issued.heading - play.data.publishedKickDirection)) > 1e-5
                or abs(team_play.angle(issued.heading - play.yaw)) > math.radians(105.)
                or team_play.distance(issued.pose.ball, play.base) >= .18
                or not play.contact_lane(issued.heading)
                or not self.reachable(play, issued.heading, kick)):
            return
        step.start(play.now, issued.stamp, play.base, issued.heading,
                   odom=play.session.odomBall_, key=play.session.odomKey_)
        step.command = issued.command

    def _exit_reason(self, play, step):
        if not step.finishing(play.now):
            return "step_complete" if step.adopted else "ack_timeout"
        if (play.clearing_mouth or play.session.openPass_.receiver or not play.data.shotTargetValid
                or not play.contact_action(play.old_action)):
            return "handoff"
        if step.studioClearStart and (play.data.interceptRollingBall or play.execution.token):
            return "intercept" if play.data.interceptRollingBall else "handoff"
        command = step.command
        if command is not None:
            if not play.uncommitted or play.motion_intercept:
                return "intercept" if play.motion_intercept else "handoff"
            if step.adopted and not command.matches(self.current) and not (step.detour and self.waiting_motion):
                return "motion_changed"
        elif ((step.lateRedirect or play.session.config.k1Tactics and step.requestedShot and step.adopted)
              and (play.execution.token or play.execution.request_ns < step.requestedAfter)):
            return "motion_changed"
        if play.defensive and play.old_action != "duel_steal":
            if play.old_action not in ("clear", "duel_clear", "defensive_clear") or not duel.safeDefensiveRay(
                    play.base, step.direction, play.pitch, allowInfield=play.old_action == "defensive_clear"):
                return "own_goal"
        if step.stabilizingShot and play.data.ball.range_ > .35:
            return "out_of_reach"
        if not self.finishing_shot:
            if not play.contact_ball(False):
                return "ball_unplayable"
            lane = play.clear_shot_ray if step.requestedShot or step.lateRedirect else play.contact_lane
            if not lane(step.direction):
                return "lane_blocked"
        return ""

    def finish_shot(self, play, step):
        """The accepted strike owns one late swing, not a new shot search."""
        issued = self.current
        if not (play.first_touch and issued and issued.pose.kick.action == play.old_action
                and play.old_action in ("shoot", "duel_shot") and play.session.duelActive_
                and play.data.shotTargetValid and not play.defensive and play.fresh
                and play.data.ball.range_ <= .35 and play.data.ballEstSpeed < 1.15
                and play.radial_speed < .90 and step.matchesShot(issued.stamp, issued.heading, issued.pose.kick)
                and abs(team_play.angle(issued.heading - play.yaw)) <= math.radians(120.)
                and team_play.distance(issued.pose.ball, play.base) < .18):
            return False
        # An upright rival beyond the departure lane can change the
        # tactical rating, not the swing. Keep checking the goal mouth,
        # teammates, fixed bodies and the first metre on the measured ray.
        heading = issued.heading
        guards = [o for o in play.visible_blockers if o.static or o.teammate or o.own_shirt
                  or getattr(o.position, "vx", 0.) or getattr(o.position, "vy", 0.)]
        if (not duel.clearGoalRay(play.base, heading, play.pitch, guards)
                or duel.distanceBeforeBlocker(play.base, heading, 1., play.visible_blockers) < 1.
                or not self.reachable(play, heading, issued.pose.kick)):
            return False
        if not step.active():
            if not step.finishAdoptedShot(play.now, issued.stamp, play.base, heading):
                return False
            step.stabilizingShot = True
            step.command = issued.command
        self.finishing_shot = True
        return True

    def finish_before_change(self, play, heading, kick=None):
        """One late shot allowance shared by passes, redirects and downgrades."""
        step = play.session.finalKickStep_
        request = play.execution.request_ns
        if (step.active() or step.usedLateRedirect or self.exit_reason or play.execution.token
                or request <= 0 or play.session.openPass_.receiver or not play.data.shotTargetValid
                or play.old_action not in ("shoot", "duel_shot") or not play.contact_ball(True)):
            return False
        old = play.data.publishedKickDirection
        if kick is None:
            keep = step.keepShotBeforePass(play.data.ball.range_, heading - old, True, play.clear_shot_ray(old))
        elif play.defensive or play.clearing_mouth:
            return False
        elif kick.action in ("shoot", "duel_shot"):
            return (play.session.config.k1Tactics and not play.data.lose_ball and step.firstShotRequest > 0
                    and play.clear_shot_ray(step.publishedHeading)
                    and step.holdShotChange(play.now, request, play.base, play.data.ball.range_, kick, heading))
        else:
            speed = ball_speed.nativeSpeedForLength
            keep = step.adopted and step.keepShotBeforeFallback(
                play.now, kick.action, play.base.x, play.data.ball.range_, heading - old,
                speed(play.data.plannedKickLength, play.data.plannedKickStrong) - speed(kick.length, kick.strong),
                request, play.clear_shot_ray(old))
        return keep and step.finishAdoptedShot(play.now, request, play.base, old)

    def choose(self, play, candidate):
        """Requalify a motion-adopted exit before changing feet or power.

        The search has already checked the challenger, goal, clearance and
        steal candidates. Compare its winner to the issued kick *at this
        ball*, never to a proposal that was still waiting for motion.
        """
        issued = self.current
        if (not issued or issued.pose.kick.action in ("shoot", "clear") or play.motion_intercept
                or candidate.receiver or candidate.action not in
                ("duel_shot", "duel_clear", "duel_steal", "defensive_clear")
                or play.data.ball.range_ >= .90 or not play.data.shotTargetValid):
            return candidate
        pose = issued.pose
        old = pose.kick
        # A short outlet remains checkable during one foot occlusion.
        # Do not infer a new tackle or a newly open goal from a prediction.
        sight = getattr(play.session, "referenceKickSight_", None)
        covered = (not play.fresh and play.uncommitted and not play.data.lose_ball
                   and old.action == "duel_steal" and not old.forwardSteal
                   and play.session.bhumanBallUsable() and play.data.ballEstSpeed < .20
                   and play.data.ball.range_ <= .75 and sight is not None
                   and 0. <= play.now - sight[0] <= contact_step.ContactStep_stepTime
                   and 0. <= play.seen_age <= contact_step.ContactStep_stepTime
                   and math.hypot(play.base.x - sight[1], play.base.y - sight[2]) < .10)
        if not (play.can_replan or covered):
            return candidate
        # A lateral velocity innovation as the ball crosses the toes
        # must not by itself turn a reachable pass into a full shot.
        in_step = self.touch_eta is not None and self.touch_eta <= self.step.duration
        across = (in_step and play.fresh and self.touch_eta < .16 and abs(play.radial_speed) < .30
                  and play.data.ballEstSpeed < 1.35 and self.redirect_since >= 0.)
        # A newly visible goal as the ball leaves the feet is not an
        # opportunity to wind up mid-stride. Finish only the checked
        # outlet and only through this transfer; never reset on retries.
        outgoing = (self.contact_redirect and self.redirect_since >= 0.
                    and old.action in ("duel_clear", "duel_steal") and not old.forwardSteal
                    and candidate.action == "duel_shot" and play.fresh and not play.defensive
                    and play.data.ball.range_ < .50 and play.data.ball.posToRobot.x > .05
                    and .25 < play.radial_speed < .90 and play.data.ballEstSpeed < 1.15)
        if (play.data.ballEstSpeed > 1.15 and not across) or play.radial_speed > .60 and not outgoing:
            return candidate
        if play.defensive != (old.action == "defensive_clear") and old.action != "duel_steal":
            return candidate
        # A front pocket normally takes precedence. A straight,
        # unobstructed clearance that beats the challenger on this swing
        # must not yield merely because a V-steal also became possible.
        winning_clear = (in_step and old.action == "defensive_clear" and play.fresh
                         and self.rival_eta is not None and self.touch_eta + .02 < self.rival_eta
                         and self.touch_eta < self.step.remaining
                         and abs(team_play.angle(issued.heading - play.yaw)) < math.radians(30.))
        # In Demo a safe clearance and a steal are peers. Do not demote
        # an aligned clearance solely because the V-pocket just appeared.
        direct_clear = (candidate.forwardSteal and play.first_touch and play.defensive and play.fresh
                        and play.old_action == old.action == "defensive_clear"
                        and play.data.ball.range_ <= .35 and play.data.ballEstSpeed < .55
                        and abs(team_play.angle(issued.heading - play.yaw)) < math.radians(30.)
                        and play.contact_lane(issued.heading))
        if candidate.forwardSteal and not old.forwardSteal and not (winning_clear or direct_clear):
            return candidate
        # A localization correction can move the field point without
        # moving the ball. Require agreement in local odometry instead.
        shift = team_play.distance(pose.ball, play.base)
        odom = play.session.odomBall_
        if odom is not None and issued.odom_ball is not None:
            measured = math.dist(odom, issued.odom_ball)
            if not play.fresh or play.data.ballEstSpeed >= .25 or shift >= .45:
                shift = max(measured, shift)
            else:
                shift = measured
        if shift > contact_step.ContactStep_resetDistance or (not play.fresh and shift > .10):
            return candidate

        proposed = geometry.bearing(play.base, candidate.target)
        delta = team_play.angle(proposed - issued.heading)
        speed = ball_speed.nativeSpeedForLength
        power = abs(speed(old.length, old.strong) - speed(candidate.length, candidate.strong))
        # DefensiveClear already refits the outlet against the penalty
        # area on every observation. Never push a small safety correction
        # into a larger single change at the end of the step.
        precise = in_step and not play.defensive and play.rival_distance < 1.35
        close = abs(delta) < math.radians(5. if precise else 25.) and power < (.08 if precise else .35)
        if old.action == candidate.action and close and old.strong == candidate.strong:
            return candidate
        # A long approach may already span several support transfers.
        # Start one bounded redirect window on the first conflicting
        # proposal, never on the start of the walk or on every retry.
        origin = odom if odom is not None else (play.base.x, play.base.y)
        contact = in_step or self.rolling_contact
        if self.redirect_since < 0. or contact and not self.contact_redirect:
            self.contact_redirect = contact
            self.follow_until = -1.
            self.redirect_since = play.now
            self.anchor = origin
            duration = contact_step.ContactStep_stepTime
            if in_step:
                duration = self.step.horizon(self.touch_eta)
            elif self.rolling_contact:
                # A fresh ACK can arrive without usable support geometry.
                # Bound the toe crossing by the same final-step ceiling.
                duration = contact_step.ContactStep_maximumTime
            self.redirect_until = play.now + duration
        if outgoing and self.follow_until < 0. and play.now < self.redirect_until:
            follow = (min(.20, max(self.step.remaining, self.touch_eta or 0.) + .04)
                      if self.step else contact_step.ContactStep_acknowledgementTime)
            self.follow_until = play.now + follow
        if not (outgoing and play.now < self.follow_until) and (
                not self.redirect_since <= play.now < self.redirect_until
                or math.dist(self.anchor, origin) >= contact_step.ContactStep_resetDistance):
            return candidate

        # Reuse the exact shoot/steal/clearance legality checks. Small
        # corrections are new rays too; a blocked ray is never scored.
        if (old.forwardSteal and candidate.action == "duel_shot" and play.fresh
                and play.data.ball.range_ < (.50 if self.step else .40) and play.data.ballEstSpeed < .55
                and play.rival_distance < .75 and abs(delta) < math.radians(20.)):
            # A player moving behind the ball can retire the V-shaped
            # pocket mid-stride. Re-evaluate the actual converted K1
            # outlet as an ordinary kick with NO tackle exemptions.
            pose = replace(pose, kick=replace(old, forwardSteal=False))
        for offset in (0., 5., -5., 10., -10.):
            if offset and (old.forwardSteal or direct_clear):
                break
            if offset and precise and abs(delta) < math.radians(15.):
                # A small correction has to make progress along the new
                # open sector, not briefly turn away from it.
                if offset*delta < 0. or math.radians(2*abs(offset)) > abs(delta) + 1e-6:
                    continue
            heading = team_play.angle(issued.heading + math.radians(offset))
            if old.action == "duel_shot":
                if (not play.fresh or not play.clear_shot_ray(heading)
                        or not duel.clearGoalRay(play.base, heading, play.pitch, play.visible_blockers)
                        or abs(team_play.angle(heading - play.yaw)) > math.radians(120.)):
                    continue
                travel = (old.target.x - play.base.x) / math.cos(heading)
                if not 0. < travel <= ball_speed.shot_range(play.session.passRolloutDeceleration_):
                    continue
                held = types.Kick(geometry.polar(play.base, travel, heading), old.length,
                                  old.rating, old.strong, old.action, True)
            else:
                # The tactical 40 cm pose is behind the support foot
                # at contact. Use the full walking scene below instead
                # of rejecting that virtual point a second time.
                held = pose.checkedExit(play.base, play.yaw, play.pitch, play.visible_blockers,
                                        play.kick_obstacles, play.session.passRolloutDeceleration_,
                                        play.robot, play.defensive, heading=heading,
                                        check_setup=not (play.fresh and play.data.ball.range_ <= .32
                                                         and play.data.ball.posToRobot.x > .0))
                if held is None:
                    continue
                heading = geometry.bearing(play.base, held.target)
                if abs(team_play.angle(heading - issued.heading)) > math.radians(10.) + 1e-6:
                    continue
            if not self.reachable(play, heading, held):
                continue
            if direct_clear and play.now - self.redirect_since < .18:
                prefer = True  # Demo's same-class settling time.
            elif direct_clear and self.touch_eta is None:
                prefer = False
            else:
                # Once settled, only continue if the actual support step
                # still favours this exit. The redirect deadline still applies.
                prefer = self.cost(play, held, heading) < self.cost(play, candidate, proposed)
            if prefer:
                self.held = True
                return held
            break
        # No viable incumbent: adopt the best new exit without an
        # intermediate direction between the two kicks.
        return candidate

    def reachable(self, play, heading, kick):
        ball = play.data.ball.posToRobot
        finishing = self.touch_eta is not None and play.contact_ball(False)
        steal = (finishing and kick.action == "duel_steal" and kick.justHit and play.fresh
                 and play.seen_age <= .15 and play.data.ballEstSpeed < .55)
        direction = team_play.angle(heading - play.yaw)
        memory = visual_avoidance.KickApproach()
        side = visual_avoidance.walkingKickApproachSide(
            self.guards, ball, direction, False, memory=memory, finishingContact=finishing, contactSteal=steal,
            directContact=play.first_touch and play.fresh and play.seen_age <= .15)
        side, constraint = visual_avoidance.constrain_approach(self.guards, ball, side)
        if constraint:
            return False
        return not side or (steal and visual_avoidance.duel_path(self.guards, ball, side, memory) == "setup"
                            and visual_avoidance.rear_setup(self.guards, ball, direction, memory))

    def cost(self, play, kick, heading):
        """Prefer a shot; account for the time to switch foot, direction and power."""
        old = self.current.pose.kick
        speed = ball_speed.nativeSpeedForLength
        turn = abs(team_play.angle(heading - self.current.heading))
        power = abs(speed(kick.length, kick.strong) - speed(old.length, old.strong))
        if self.touch_eta is not None:
            return self.race_cost(play, kick, heading, turn, power)
        change = min(1., turn / math.radians(60.)) + min(1., power / 1.5)
        priority = {"duel_shot": 0., "duel_steal": .35, "duel_clear": .55, "defensive_clear": .35}
        return (priority[kick.action] + .35 * (kick.action != old.action) + change
                + .5 * abs(team_play.angle(heading - play.yaw)) / math.pi)

    def race_cost(self, play, kick, heading, turn, power):
        # Everything is in seconds. A shot may justify a small delay
        # only while there is time before the opponent's first touch.
        old = self.current.pose.kick
        eta = self.step.arrival(play, heading)
        rotation = abs(team_play.angle(heading - play.yaw))
        # The dynamic kick can play a side ball on the current swing.
        # Count extra torso rotation only beyond its normal 105° fan.
        eta += max(0., rotation - math.radians(105.)) / play.session.config.vthetaLimit
        eta += min(self.step.duration, turn / math.pi * self.step.duration)
        eta += .04 * (kick.action != old.action) + .06 * (kick.strong != old.strong) + .04 * min(1., power)
        late = max(0., eta - self.rival_eta) if self.rival_eta is not None else 0.
        bonus = .06 if kick.action == "duel_shot" else .02 if kick.action == "defensive_clear" else 0.
        return eta + late - bonus
