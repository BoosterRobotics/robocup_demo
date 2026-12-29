"""Choose and maintain an open-play kick using the current world snapshot. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from . import state as state_types
from ._runtime import (
    Pair,
    copy_value,
    divide,
    identity,
    math,
)
from .pass_protocol import has_possession, next_token
from .robocup_common import ball_speed
from .search_cache import coordinates
from .shared_ball import point
from .studio_play import at_goal
from .utils import bhuman_play_ball, pass_plan, team_play
from .utils.play_ball import clearance as play_clearance
from .utils.play_ball import contact_step as play_contact_step
from .utils.play_ball import dribble as play_dribble
from .utils.play_ball import duel as play_duel
from .utils.play_ball import geometry as play_geometry
from .utils.play_ball import passing as play_passing
from .utils.play_ball import shot as play_shot
from .utils.play_ball import studio_clearance, studio_duel
from .utils.play_ball import types as play_types


def play_ball(self, owner, ball, sharedBall, trackingBall, published, mates, shotBlockers):
    return BallPlay(self, owner, ball, sharedBall, trackingBall, published, mates, shotBlockers).run()


class BallPlay:
    """One decision tick. Only the session owns persistent behavior state."""

    def __init__(self, session, owner, ball, sharedBall, trackingBall, published, mates, shotBlockers):
        self.session = session
        self.data = session.data
        self.owner = owner
        self.ball = ball
        self.shared_ball = sharedBall
        self.tracking_ball = trackingBall
        self.published = published
        self.mates = mates
        self.shot_blockers = shotBlockers

    def run(self):
        self.observe_control()
        self.track_launch()
        if self.continue_flight():
            return
        if self.check_ownership():
            return
        self.assess_pressure()
        self.studio_duel = self.session.config.studioTactics and not self.studio_side_pressure()
        self.urgent = studio_clearance.for_play(self) if self.studio_duel else None
        if self.session.duel_execution.control(self) or self.finish_occluded_shot():
            return
        if self.urgent is not None:
            kick = self.urgent.choose(self)
            if kick is not None:
                # Keep the regular contact step and the duel incumbent in sync.
                # An empty search falls through to the tackle, block and post routines.
                self.session.playBall_.duelPose.update(kick, 0, self.base, self.now, False, allowClearGrace=False)
                self.apply_kick(kick)
                return
        if self.emergency:
            self.protect_goal()
            return
        self.evaluate_shot()
        if self.continue_delivery():
            return
        if self.shoot_opening_rebound():
            return
        self.choose_request()
        if self.protect_goal():
            return
        if self.resolve_duel():
            return
        if self.deliver_or_clear():
            return
        self.offer()

    def observe_control(self):
        self.self_id, self.now = self.session.config.playerId, self.session.nowSeconds
        self.execution = self.session.adoptedKick
        self.shared_known = self.session.match.tm_ball_pos_reliable
        self.half_field = team_play.Point(
            self.session.config.fieldDimensions.length * 0.5, self.session.config.fieldDimensions.width * 0.5
        )
        self.opponents, _, self.visible_blockers, self.tactical_blockers, self.visible_centers = (
            self.session.world.groups
        )
        self.base = point(self.ball)
        self.execution_clock = self.now

        observationAge = self.session.strategyBallAge() * 1000.0
        self.fresh = bool(
            self.data.ballDetected
            and (not self.data.lose_ball)
            and (observationAge >= 0.0)
            and (observationAge < 240.0)
        )
        self.velocity = team_play.Point(self.data.ballEstVelX, self.data.ballEstVelY)

    def track_launch(self):
        # Observe only the pass that the model confirmed it was executing. A
        # preceding shot/clear or a superseded proposal cannot arm this one.
        self.observation = self.session.flightObservation()
        self.observation_stamp = self.observation.stamp
        if (
            self.session.openPass_.receiver
            and (not self.session.openPass_.releasedAt)
            and (self.session.openPass_.launchCandidateAt < 0.0)
            and (self.execution.token == self.session.openPass_.token)
            and (self.execution.request_ns >= self.session.openPass_.requestedAfter)
        ):
            adopted = self.execution.start_ns * 1e-09
            if adopted > self.session.openPass_.adoption.at and adopted > 0.0:
                self.session.openPass_.adoption.at = adopted
                self.session.openPass_.armed = True
        if (
            self.session.openPass_.launchCandidateAt >= 0.0
            and self.now - self.session.openPass_.launchCandidateAt > 0.35
            and (not self.session.openPass_.releasedAt)
        ):
            self.session.openPass_.launchCandidateAt = -1.0
            self.session.openPass_.evidence = pass_plan.LaunchEvidence()

    def continue_flight(self):
        if self.observe_departure(self.session.openPass_, False) == pass_plan.Departure_offRoute:
            self.end_offer("off_route", None, False)
        if self.session.canceledPass_.receiver:
            if (
                self.session.openPass_.releasedAt
                or self.execution_clock >= self.session.canceledPassUntil_
                or self.data.receiveActive
                or self.data.keeperGoalThreat
                or self.session.match.ball_out
                or (self.data.penalty[self.session.canceledPass_.receiver - 1] != state_types.PENALTY_NONE)
            ):
                self.session.canceledPass_ = state_types.OpenPassTelemetry()
            else:
                departed = self.observe_departure(self.session.canceledPass_, True)
                if departed == pass_plan.Departure_onRoute:
                    self.end_offer("previous_pass_released", None, False)
                    self.session.openPass_ = identity(self.session.canceledPass_)
                if departed != pass_plan.Departure_still:
                    self.session.canceledPass_ = state_types.OpenPassTelemetry()
        if self.session.openPass_.releasedAt > 0.0:
            # Carry the executed pass through the ordinary role handoff, so the
            # receiver sees the executed ray before the next action takes over.
            taken = has_possession(
                self.session,
                self.session.openPass_.receiver,
                self.session.openPass_.token,
                min(1.25, self.session.policy.receiver_age),
            )
            onRoute = bool(
                pass_plan.rollingOnRoute(
                    self.session.openPass_.origin, self.session.openPass_.target, self.base, self.velocity
                )
            )
            since = self.now - self.session.openPass_.releasedAt
            if (
                not taken
                and (since < 0.65 or (since < 1.25 and onRoute))
                and (not self.session.match.ball_out)
            ):
                self.relay_pass()
                self.data.teamIntent.tactic |= team_play.flightBit
                self.data.passDeparted = True
                self.data.shotTargetValid = False
                self.session.finalKickStep_ = play_contact_step.ContactStep()
                return True
            self.end_offer("flight_announced")
        return False

    def check_ownership(self):
        if (
            self.owner != self.self_id
            or self.data.receiveActive
            or self.data.yieldingPassLane
            or (not self.tracking_ball)
            or self.data.passDeparted
            or self.data.keeperGoalThreat
            or (not self.session.config.kickSpeedSupported)
            or (not self.session.config.motionReady)
        ):
            self.session.finalKickStep_ = play_contact_step.ContactStep()
            # Active-role voting can change before the next camera frame
            # confirms an acceleration already observed along the pass ray.
            # Retain the same announcement only; the old player stops kicking.
            pendingLaunch = bool(self.session.openPass_.launchCandidateAt >= 0.0)
            if (
                self.session.openPass_.armed
                and (not self.data.receiveActive)
                and (not self.data.passDeparted)
                and (not self.data.keeperGoalThreat)
                and self.session.config.motionReady
                and (self.owner == self.session.openPass_.receiver or pendingLaunch)
            ):
                if self.session.openPass_.interruptedAt < 0.0:
                    self.session.openPass_.interruptedAt = self.now
                if self.now - self.session.openPass_.interruptedAt < 0.32:
                    self.relay_pass()
                    self.data.shotTargetValid = False
                    return True
            self.end_offer(
                "role_changed"
                if self.owner != self.self_id
                else (
                    "receiving"
                    if self.data.receiveActive
                    else "yield_pass_lane"
                    if self.data.yieldingPassLane
                    else "not_playable"
                )
            )
            self.session.playBall_ = bhuman_play_ball.PlayBall()
            self.session.duelActive_ = False
            self.data.shotTargetValid = False
            return True
        self.session.openPass_.interruptedAt = -1.0
        return False

    def assess_pressure(self):
        self.pitch = play_types.Field.from_pitch(self.session.config.fieldDimensions)
        self.keeper = bool(self.self_id == self.data.activeGoaliePlayerId)
        self.old_action = self.data.plannedKickAction
        self.announced = bool(
            self.published
            and self.session.openPass_.receiver
            and (self.data.sentTeamIntent.offerTo == self.session.openPass_.receiver)
            and (self.data.sentTeamIntent.token == self.session.openPass_.token)
            and (not team_play.inFlight(self.data.sentTeamIntent))
        )
        self.robot = point(self.data.robotPoseToField)
        self.yaw = self.data.robotPoseToField.theta
        self.seen_age = self.session.strategyBallAge()
        self.radial_speed = (
            divide(
                team_play.dot(
                    team_play.Point(self.base.x - self.robot.x, self.base.y - self.robot.y), self.velocity
                ),
                self.data.ball.range_,
            )
            if self.data.ball.range_ > 0.01
            else 0.0
        )

        # Physical blockers still constrain every lane and step. A prone
        # body or our own shirt cannot win a race to the ball.
        self.duel_centers = self.visible_centers
        self.rival_distance = min(
            (team_play.distance(p, self.base) for p in self.duel_centers), default=math.inf
        )
        active = self.session.duelActive_
        duel = play_duel.duel(
            self.base, self.robot, self.yaw, self.duel_centers, self.seen_age, active
        )
        play = self.session.playBall_
        self.recent_pressure = False
        # Velocity can change abruptly as the feet cross a detection.
        # Zweikampf keeps the previous field angle through that observation.
        # Recheck the current action only on the same nearby ball.
        pose = play.duelPose
        # A stationary ball covered during an acknowledged tackle can
        # finish one support transfer. Use the last real sighting for
        # both the time limit and the displacement, never a prediction.
        sight = getattr(self.session, "referenceKickSight_", None)
        missed_steal = (not self.fresh and pose.kick.forwardSteal and self.data.ball.range_ <= .75
                        and self.data.ballEstSpeed < .55)
        finishing_steal = (missed_steal and self.data.tmImInVisualKick and self.execution.request_ns > 0
                           and self.data.ballEstSpeed < .20 and sight is not None
                           and 0. <= self.now - sight[0] <= play_contact_step.ContactStep_stepTime
                           and math.hypot(self.base.x - sight[1], self.base.y - sight[2]) < .10)
        age_limit = play_contact_step.ContactStep_stepTime if finishing_steal else .27 if missed_steal else .23
        same_pose = (
            self.session.config.k1Tactics and active and not self.keeper
            and self.data.shotTargetValid and self.old_action == pose.kick.action
            and self.old_action in ("duel_steal", "duel_clear", "defensive_clear", "duel_shot")
            and not self.execution.token and not self.session.openPass_.receiver
            and not self.data.restartKind and not self.data.isKickingOff and not self.data.isOpponentKickingOff
            and self.data.ball.range_ < 2.5 and not self.data.lose_ball
            and self.session.bhumanBallUsable() and 0. <= self.seen_age <= age_limit
            and team_play.distance(pose.ball, self.base)
            <= (.35 if missed_steal else play_contact_step.ContactStep_resetDistance)
            and self.data.ballEstSpeed < 1.15
        )
        # Match the visual tracker's short miss window. The last seen
        # challenger sets the deadline, not each new control tick.
        # A verified contact step can last 440 ms. During that step the
        # original duel pose is deliberately not reselected. Use the
        # latest real sighting for continuity, never renew the pose clock
        # (which also governs no-kick and priority downgrades).
        contact = (same_pose and pose.kick.forwardSteal and self.data.ball.range_ < .50
                   and 0. <= self.now - pose.updatedAt <= play_contact_step.ContactStep_maximumTime + .20
                   and sight is not None and (finishing_steal or 0. <= self.now - sight[0] <= .23)
                   and math.hypot(self.base.x - sight[1], self.base.y - sight[2]) < .18)
        continuing = same_pose and (contact or 0. <= self.now - pose.updatedAt <= .32)
        self.continuing_duel = continuing and self.old_action != "duel_shot"
        # At the support foot the ball may leave the 80-degree approach
        # cone. Keep checking a body that reaches it during an active kick,
        # even when the same exposure also hides the ball.
        if (self.session.config.k1Tactics and not self.keeper and self.rival_distance < .50
                and self.data.tmImInVisualKick and self.data.shotTargetValid
                and not self.execution.token and not self.session.openPass_.receiver
                and self.data.ball.posToRobot.x >= 0. and self.data.ball.range_ < .50
                and self.contact_ball(False)):
            duel = True
        # Briefly bridge a lost shirt association.
        if (self.session.config.k1Tactics and self.data.ball.range_ < 1.5 and not self.keeper
                and ((self.fresh and self.data.ballEstSpeed < .55) or continuing)):
            if self.rival_distance < .9 and self.data.ball.posToRobot.x > 0.:
                duel = True
            # Do not release a defensive clearance to a full-power shot
            # mid-step just because the opponent disappeared at the edge
            # of the image. Still rescore the exit and all current bodies.
            pressure_window = .32 if continuing else .20
            if (self.continuing_duel and self.old_action == "defensive_clear"
                    and self.data.tmImInVisualKick and self.contact_ball(False)):
                pressure_window = play_contact_step.ContactStep_maximumTime
            if (active and not (duel and self.rival_distance < 1.65)
                    and 0. <= self.now - play.lastPressure < pressure_window):
                self.recent_pressure = True
                duel = True
        if (self.session.config.k1Tactics and duel and self.rival_distance < 1.65
                and self.data.ball.range_ < 1.5 and not self.data.lose_ball):
            play.lastPressure = max((
                self.now - o.age for o in self.visible_blockers
                if not o.static and not o.own_shirt and not o.teammate
                and team_play.distance(o.position, self.base) < 1.65
            ), default=-1.)
        # A missing observation is not a newly open goal sector. Existing
        # contact/occluded-shot checks may finish a verified shot first.
        self.allow_new_shot = not (
            self.session.config.k1Tactics and not self.fresh and (active or duel)
            and self.data.ball.range_ < 1.5
        )
        self.session.duelActive_ = bool(duel)
        self.kick_obstacles = (
            play_duel.duelObstacles(self.base, self.yaw, self.seen_age, self.visible_blockers,
                                    physical=self.session.config.k1Tactics)
            if duel else self.visible_blockers
        )
        self.just_received = bool(
            self.session.incomingPass_.flyingAt > 0.0
            and (
                self.session.incomingPass_.capturedAt > 0.0
                and self.execution_clock - self.session.incomingPass_.capturedAt < 0.85
                or (
                    self.session.incomingPass_.nearContactAt > 0.0
                    and self.execution_clock - self.session.incomingPass_.nearContactAt < 0.65
                )
            )
        )

        # A receiver normally faces the passer, so an opponent behind the
        # receiver may be outside Zweikampf's front sector but still at the ball.
        if self.session.passTrace_ is not None:
            self.session.passTrace_["rival_m"] = (
                round(self.rival_distance, 2) if math.isfinite(self.rival_distance) else -1
            )
        world = self.session.world.current
        rivalAtBall = self.rival_distance < 0.85 or bool(world and world.closing)
        # Apply PlayBall::stopDuel's release factor to an existing
        # defensive touch only. A distant or lost rival cannot start one.
        clearing = (self.session.config.k1Tactics and self.data.shotTargetValid
                    and self.old_action == "defensive_clear")
        if self.session.config.k1Tactics and not self.keeper:
            if not clearing or self.rival_distance >= 1.65 or self.now < play.lastChallenge:
                play.lastChallenge = -1.
            for o in self.visible_blockers:
                if (not (o.static or o.teammate or o.own_shirt)
                        and team_play.distance(o.position, self.base) < 1.2 * .85):
                    play.lastChallenge = max(play.lastChallenge, self.now - o.age)
            rivalAtBall |= clearing and 0. <= self.now - play.lastChallenge <= .30
        # A receiver can lose the "just received" flag halfway through a
        # support step. Keep scoring defensive exits for that step, not a
        # fixed ray: a new blocker or a moving ball must still change the kick.
        finishingClear = (
            self.old_action == "defensive_clear"
            and self.data.shotTargetValid
            and self.data.tmImInVisualKick
            and not self.execution.token
            and self.execution.request_ns > 0
            and self.execution.start_ns > 0
            and 0.0
            <= self.execution_clock - self.execution.start_ns * 1e-9
            < play_contact_step.ContactStep_maximumTime
            and self.data.ball.range_ < 0.55
            and self.data.ballEstSpeed < 0.35
            and self.contact_ball(True)
        )
        self.under_pressure = self.session.duelActive_ or self.just_received or rivalAtBall or finishingClear
        # A static obstacle beside our own goal calls for a checked
        # upfield exit, not a duel or a long shot through a body.
        screened = any(
            (o.static or o.teammate or o.own_shirt) and team_play.distance(self.base, o.position) < 1.65
            for o in self.visible_blockers
        )
        # A loose ball between our posts can be one step from crossing the
        # line even when there is no rival in view. The post-specific routine
        # below only covers the neighbourhood of each post, not this gap.
        self.goal_line_clearance = (
            not self.keeper
            and -self.pitch.x <= self.base.x <= -self.pitch.x + 0.50
            and abs(self.base.y) <= self.pitch.goalWidth * 0.5
            and self.data.ballEstSpeed < 0.55
        )
        # A short velocity spike at the feet must not reset the protection
        # zone while the same contested ball stays on its boundary. Keep
        # the zone, not the old target: every clearance is checked again.
        self.same_contact = (self.fresh and self.session.duelActive_ and self.data.ball.range_ < .50
                        and self.data.ballEstSpeed < 1.15
                        and 0. <= self.now - play.duelPose.updatedAt <= .20
                        and team_play.distance(play.duelPose.ball, self.base) < .20)
        # Don't alternate between a low-probability shot from our end
        # and a clearance when a defender enters and leaves the camera.
        # Estimate the range of a strong kick arriving at 1 m/s using
        # Studio's rolling fit. Issuing or acknowledging a pass must not
        # itself make the goal reachable on the following tick.
        deep_ball = False
        if (self.session.config.studioTactics and not self.keeper
                and not self.data.restartKind and not self.data.isKickingOff
                and not self.data.isOpponentKickingOff and not self.just_received
                and not self.data.interceptRollingBall and self.data.ball.range_ < (1.8 if clearing else 1.5)):
            reach = (ball_speed.maxSpeed ** 2 - 1.) / (2. * self.session.decelerationMps2)
            deep_ball = self.pitch.x - self.base.x > reach - (.25 if clearing else 0.)
            if deep_ball and self.rival_distance < 1.8:
                self.under_pressure = True
        pressed_wing = (self.session.config.studioTactics and self.session.studioPlay.active
                        and self.base.x < -self.pitch.circleRadius and abs(self.base.y) > .65 * self.pitch.y
                        and self.fresh and self.rival_distance < 1.2 and self.data.ball.range_ < 1.2
                        and not self.data.interceptRollingBall and not self.execution.token)
        self.defensive = bool(
            self.goal_line_clearance or deep_ball or pressed_wing
            or play_duel.protectOwnEnd(
                self.base, self.pitch, self.keeper, self.under_pressure or screened,
                clearing=clearing and (self.data.ballEstSpeed < .55 or self.same_contact or rivalAtBall),
            )
        )
        # An attacking incumbent must not carry its priority into a defensive
        # touch (e.g. a rebound coming back toward our goal).
        if (self.defensive and play_duel.duelPriority(self.session.playBall_.duelPose.kick)
                <= play_duel.TargetType.DRIBBLE_SHOT):
            self.session.playBall_.duelPose = play_duel.DuelPose()
        self.emergency = (self.session.config.studioTactics and self.session.studioPlay.active
                          and at_goal(self.base.x, self.base.y, self.session.config.fieldDimensions)
                          and not self.data.interceptRollingBall)
        self.clearing_mouth = bool(
            self.emergency or play_clearance.ownGoalMouth(
                self.base, self.pitch, self.data.shotTargetValid and self.old_action == "goal_mouth_clear"
            )
        )
        self.uncommitted = (
            self.session.config.k1Tactics and not self.keeper and not self.just_received
            and not self.goal_line_clearance and not self.clearing_mouth and not self.execution.token
            and not self.session.openPass_.receiver and not self.data.restartKind
            and not self.data.isKickingOff and not self.data.isOpponentKickingOff
        )
        # Use the same clearance search on both sides of duel entry.
        # Leave a margin for range noise on a clearance already in progress.
        self.quick_clear = (
            self.session.config.studioTactics and self.fresh and not self.keeper
            and self.data.ball.range_ < (1.2 if clearing else .90) and self.data.ballEstSpeed < 1.15
            and not self.data.interceptRollingBall and not self.data.restartKind
            and not self.data.isKickingOff and not self.data.isOpponentKickingOff
        )
        # A brief camera miss while approaching is not a reason to withdraw
        # the current request. The motion layer still owns rolling intercepts.
        self.can_replan = (
            self.uncommitted and self.session.bhumanBallUsable() and not self.data.lose_ball
            and 0. <= self.seen_age <= .23
            and (self.fresh or getattr(self.session, "referenceKick_", None) is not None)
        )
        self.motion_intercept = self.data.interceptRollingBall and not self.session.duel_execution.contest_rolling(self)
        self.first_touch = (self.session.config.physicalK1 and self.session.policy.first_touch_priority
                            and self.can_replan
                            and not self.motion_intercept and not self.data.passReady
                            and self.data.ball.range_ < .50 and self.data.ball.posToRobot.x > .04)
        # The ball has left the contact step. A gap opening *behind* an
        # outgoing ball is not a new opportunity to strike at full power.
        # Still score the roll-out and the approach to it on every frame.
        outgoing = (self.uncommitted and not self.defensive and self.session.duelActive_
                    and not self.data.interceptRollingBall and self.data.shotTargetValid
                    and self.old_action in ("clear", "duel_clear", "duel_steal"))
        departing = outgoing and self.radial_speed > 1.15 and self.velocity.x > 0.
        if departing and self.fresh:
            play.outgoingAt = self.now - self.seen_age
        elif not outgoing or self.radial_speed < -.25 or self.data.ball.range_ < .75:
            play.outgoingAt = -1.
        self.departing = departing or (play.outgoingAt >= 0. and 0. <= self.now - play.outgoingAt < .25)
        # The next touch can still be a tackle if the ball is rolling
        # straight into an opponent. A player left behind cannot contest it.
        self.chasing = self.departing and self.data.ball.range_ > .50
        if self.chasing:
            # Evaluate a closing rival over the whole upcoming support
            # step. A ball crossing that rival needs a tackle immediately.
            dt = play_contact_step.ContactStep_stepTime
            ahead = team_play.Point(self.base.x + dt * self.velocity.x, self.base.y + dt * self.velocity.y)
            self.chasing = not any(play_geometry.edgeDistance(self.base, ahead, p) < .40
                                   for p in self.duel_centers)


    def studio_shot_at_feet(self, previous, sight):
        # A hidden ball below the camera is different from a missed detection
        # in the expected field of view. Never renew the last real sighting.
        if not self.session.config.studioTactics or not self.session.studioApproach:
            return False
        frame, _ = self.session.studioApproach
        return bool(
            self.uncommitted and not self.data.interceptRollingBall
            and previous and previous.skill == self.old_action and not previous.token
            and self.execution.request_ns > 0 and frame.visualAcknowledged
            and not (frame.poseJump or frame.visualCancelPending or frame.ballMisses or frame.detected)
            and sight and abs(sight[0] - self.data.ball.timePoint.value) <= 1e-6
            and math.hypot(self.base.x - sight[1], self.base.y - sight[2]) < .10
        )

    def finish_occluded_shot(self):
        # When the foot hides a slow ball, an extrapolation is not evidence
        # of a different shooting opportunity. Only continue the *executing*
        # request, never start one or carry it through a new blocker.
        limit = play_contact_step.STUDIO_OCCLUDED_SHOT_LIMIT if self.session.config.studioTactics else .50
        if (not self.session.config.k1Tactics or self.fresh or self.defensive
                or self.clearing_mouth or self.session.openPass_.receiver or self.execution.token
                or not self.data.shotTargetValid or self.data.lose_ball
                or not self.data.tmImInVisualKick or not self.session.bhumanBallUsable()
                or not 0. <= self.seen_age <= limit):
            return False
        heading = self.data.publishedKickDirection
        previous = getattr(self.session, "referenceKick_", None)
        sight = getattr(self.session, "referenceKickSight_", None)
        if self.old_action in ("shoot", "duel_shot"):
            # Duel entry resets the duel pose. A brief camera gap then
            # cannot reacquire a goal, but the adopted shot still exists.
            approaching = (self.uncommitted and (self.session.duelActive_ or self.old_action == "duel_shot")
                           and previous and previous.skill == self.old_action and not previous.token
                           and self.execution.request_ns > 0 and self.seen_age < .22
                           and not self.data.interceptRollingBall and self.data.ballEstSpeed < 1.15
                           and self.data.ball.range_ < 1.2 and sight and 0. <= self.now - sight[0] <= .32
                           and math.hypot(self.base.x - sight[1], self.base.y - sight[2])
                           < min(.32, .20 + self.data.ballEstSpeed * self.seen_age))
            dx = self.data.shotTarget.x - self.base.x
            if not approaching and (self.data.ball.range_ > .75 or self.data.ballEstSpeed >= .35):
                return False
            if dx <= 0. or not self.clear_shot_ray(heading):
                return False
            if self.seen_age > .50:
                if not self.studio_shot_at_feet(previous, sight):
                    return False
                self.session.studioShotRetained = True
            self.data.shotTarget.y = self.base.y + dx * math.tan(heading)
            return True

        # The same lost exposure can also hide the defender. Do not
        # upgrade a safe outlet to a strong shot on that evidence alone.
        if (self.old_action not in ("clear", "duel_clear", "duel_steal")
                or self.keeper or self.data.restartKind or self.data.isKickingOff
                or self.data.ballDetected or self.seen_age > .32 or self.data.ballEstSpeed >= .35
                or self.data.ball.range_ > 1.25
                or not previous or previous.token or previous.skill != self.old_action
                or not sight or not self.session.referenceKickContinuous_
                or abs(sight[0] - self.data.ball.timePoint.value) > 1e-6
                or math.hypot(self.base.x - sight[1], self.base.y - sight[2]) > .10):
            return False
        travel = previous.length
        if self.old_action == "duel_steal":
            travel *= ball_speed.nativeBallDeceleration / self.session.passRolloutDeceleration_
        end = play_geometry.polar(self.base, travel, heading)
        corrected = self.kick_obstacles
        if (end.x <= self.base.x or not play_duel.duelEndpoint(self.base, end, self.pitch)
                or abs(team_play.angle(heading - self.yaw)) > math.radians(105)
                or play_duel.toBoundary(self.base, heading, self.pitch) < travel + .65
                or not self.contact_lane(heading)
                or any(play_duel.duelLane(self.base, heading, self.pitch, scene) < travel
                       for scene in (self.visible_blockers, corrected))
                or play_duel.clearanceExitRisk(self.base, heading, previous.length,
                        self.session.passRolloutDeceleration_, self.visible_blockers) >= .75):
            return False
        self.data.shotTarget.x, self.data.shotTarget.y = end.x, end.y
        return True

    def evaluate_shot(self):
        self.geometry = (self.base.x, self.base.y, tuple(vars(self.pitch).values()))
        self.dribble = self.session.searches.evaluate(
            self.session,
            "dribble",
            (self.geometry, coordinates(self.shot_blockers)),
            play_dribble.dribbleTarget,
            self.base,
            self.pitch,
            self.shot_blockers,
        )
        self.old_target = point(self.data.shotTarget)
        wasShot = bool(self.data.shotTargetValid and self.old_action == "shoot")
        play = self.session.playBall_
        physical = self.session.config.k1Tactics
        if not 0. <= self.now - play.lastGoalAt <= .30:
            play.lastGoal = None
            play.shotOpening.since = play.clearOpening.since = -1.
        previous = play.lastGoal
        self.goal = play_shot.shot(
            self.base,
            self.pitch,
            self.tactical_blockers,
            previous.strong if previous else not wasShot or self.data.plannedKickStrong,
            previous.target if previous else self.old_target if wasShot else None,
            physical=physical,
            studio=self.session.config.studioTactics,
            max_range=self.session.shot_range,
        )
        if physical:
            play.lastGoalAt = self.now
            play.lastGoal = self.goal if self.goal.rating >= 0. else None
            # KickAtGoal and its dribble fallback share one approach. Do
            # not alternate them when the challenge flickers in and out.
            reopening = (self.uncommitted and not self.session.duelActive_
                         and getattr(self.session, "referenceKick_", None) is not None
                         and self.data.ball.range_ > 1.5 and self.data.shotTargetValid
                         and self.old_action in ("advance", "clear", "defensive_clear")
                         and (self.rival_distance < 2. or self.under_pressure
                              or not self.fresh and self.old_action != "advance"))
            heading = (play_geometry.bearing(self.base, self.goal.target)
                       if reopening and play.lastGoal and self.fresh else None)
            ready = play.shotOpening.ready(self.now, self.data.ball.timePoint.value, heading, delay=.30, tolerance=10)
            if reopening and not ready:
                self.allow_new_shot = False
        self.goal_valid = bool(self.allow_new_shot and not self.defensive and self.goal.rating >= 0.0)
        self.pass_base = copy_value(
            self.shared_ball
            if self.shared_known and (not self.data.ballDetected or self.data.lose_ball)
            else self.base
        )
        self.decay = self.session.passRolloutDeceleration_
        # After trapping a fast incoming ball the feet can hide it. A predicted
        # close ball still supports a clearance, but is not a reliable origin for
        # a new defensive pass. An adopted pass keeps its usual safety checks.
        self.occluded_at_feet = (
            self.defensive and not self.fresh and self.data.ball.range_ < pass_plan.finalStepRange
        )
        # A fast incoming ball can move across several passing lanes before
        # we can cushion it. Keep intercepting it, but don't summon a receiver
        # to a new point each frame. A confirmed launch is handled above.
        self.fast_return = (
            self.data.ballEstSpeed >= 1.5 and self.base.x < 0.0 and (self.velocity.x < 0.0 or self.defensive)
        )

    def shoot_opening_rebound(self):
        # Immediately use a clear window after a lateral opening. Waiting
        # for another pass negotiation tends to lose it to the first defender.
        p = self.session.incomingPass_
        released = max(p.capturedAt, p.openingPlayAt)
        if (not self.session.config.k1Tactics or not p.opening or not self.goal_valid
                or self.clearing_mouth or self.keeper or self.session.openPass_.receiver
                or self.data.isKickingOff or self.data.restartKind or self.execution.token
                or not self.fresh or not self.session.bhumanBallUsable()
                or self.data.ball.range_ > .9 or self.data.ballEstSpeed > .8
                or released <= 0. or not 0. <= self.now - released < 1.25
                or self.goal.rating < math.radians(7.) or self.rival_distance < .90):
            return False
        direction = play_geometry.bearing(self.base, self.goal.target)
        if abs(team_play.angle(direction - self.yaw)) > math.radians(85.) or not self.clear_shot_ray(direction):
            return False
        self.session.playBall_.lastReceiver = -1
        self.apply_kick(self.goal)
        return True

    def continue_delivery(self):
        self.pass_receiver = next((m for m in self.mates if self.is_current_receiver(m)), None)

        if not self.clearing_mouth:
            # Once the ball accelerates, keep the acknowledged direction and
            # power while waiting for a second measured point to confirm it.
            if self.session.openPass_.launchCandidateAt >= 0.0 and self.pass_receiver is not None:
                self.send_pass()
                return True
            # Near contact, evaluate the committed kick direction from the
            # current ball position. Aiming at the old endpoint would turn the kick.
            nearContact = bool(
                self.session.openPass_.armed
                and self.pass_receiver is not None
                and (self.execution.token == self.session.openPass_.token)
                and (self.data.ball.range_ < pass_plan.finalStepRange)
                and self.contact_ball(True)
            )
            if nearContact and (not self.session.openPass_.usedFinalStepWindow):
                self.session.openPass_.executionUntil = self.execution_clock + pass_plan.finalStepWindow
                self.session.openPass_.usedFinalStepWindow = True
            if self.session.openPass_.executionUntil > self.execution_clock:
                onBall = bool(
                    self.contact_ball(False)
                    and team_play.distance(self.base, self.session.openPass_.origin) < 0.25
                )
                checked = copy_value(
                    self.current_delivery(self.pass_receiver, True)
                    if self.pass_receiver is not None and onBall
                    else play_passing.PassDelivery()
                )
                if (
                    (not self.execution.token or self.execution.token == self.session.openPass_.token)
                    and onBall
                    and checked.valid()
                ):
                    self.session.playBall_.lastReceiver = self.session.openPass_.receiver
                    self.send_pass()
                    return True
                self.end_offer(
                    (
                        "final_step_motion_interrupted"
                        if self.execution.token and self.execution.token != self.session.openPass_.token
                        else (
                            "final_step_ball_moved"
                            if not onBall
                            else (
                                "final_step_receiver_lost"
                                if self.pass_receiver is None
                                else "final_step_delivery_rejected"
                            )
                        )
                    ),
                    checked if self.pass_receiver is not None and onBall else None,
                )
        return False

    def opening_wing(self):
        return (self.session.config.studioTactics and self.session.studioPlay.active
                and self.now < self.session.studioPlay.opening_until
                and self.self_id != self.session.studioPlay.taker
                and -2.5 < self.base.x < .5 and abs(self.base.y) > .36 * self.pitch.y)

    def choose_request(self):
        self.options = [None for _ in range(6)]

        self.clearance = play_types.Kick()
        # Compare a forward outlet before setting up a long, off-axis shot.
        # Do not invite a pass during an active kick, interception or restart.
        build_up = (self.session.config.studioTactics and self.session.studioPlay.active
                    and self.session.studioPlay.opening_until < self.now
                    and not self.defensive and not self.session.duelActive_ and not self.keeper
                    and not self.motion_intercept and not self.just_received and self.fresh
                    and not self.data.tmImInVisualKick and not self.execution.token
                    and not self.session.finalKickStep_.active() and self.data.ballEstSpeed < .65
                    and -self.pitch.x + self.pitch.penaltyLength < self.base.x < 0.
                    and self.rival_distance > 1.2 and self.data.ball.range_ < 1.2
                    and (not self.goal_valid or abs(team_play.angle(
                        play_geometry.bearing(self.base, self.goal.target) - self.yaw)) > math.radians(35.)))

        self.choice = self.session.playBall_.choose(
            self.base,
            self.pass_base,
            self.data.ball.range_,
            self.pitch,
            self.mates,
            self.opponents,
            self.goal_valid,
            self.dribble,
            self.keeper,
            self.find_clearance,
            not self.defensive,
            None if self.session.duelActive_ else self.outlet,
            narrow_window=(self.session.config.studioTactics and self.session.studioPlay.active
                           and self.base.x > 0. and not self.session.duelActive_ and self.fresh
                           and self.goal.rating < math.radians(8.) and bool(self.opponents)),
            opening_wing=self.opening_wing(),
            build_up=build_up,
        )

        # Shirt 0 is a visible teammate with no radio identity. It is an
        # obstacle, never a pass target; PlayBall also returns 0 for no pass.

        self.receiver = next((m for m in self.mates if self.is_selected_receiver(m)), None)
        # On the way to a distant contested ball, a new clearance can
        # briefly outrank DribbleToGoal. Wait for another exposure while
        # still approaching. Never defer a defensive or addressed kick.
        opening = (self.uncommitted and not self.defensive and not self.session.duelActive_
                   and self.old_action == "advance" and self.data.shotTargetValid
                   and self.choice.action == bhuman_play_ball.Choice_Action_clear
                   and self.data.ball.range_ > 2. and self.rival_distance < 2.
                   and not self.data.interceptRollingBall and self.base.x > -self.pitch.x * .5)
        heading = play_geometry.bearing(self.base, self.clearance.target) if opening and self.fresh else None
        ready = self.session.playBall_.clearOpening.ready(
            self.now, self.data.ball.timePoint.value, heading, delay=.10, tolerance=20,
        )
        if opening and not ready:
            self.choice.action = bhuman_play_ball.Choice_Action_dribbleTo

    def protect_goal(self):
        if self.clearing_mouth:
            self.end_offer("own_goal_clearance")
            self.session.playBall_ = bhuman_play_ball.PlayBall()
            self.session.duelActive_ = False
            # At a contested post, use the same checked upfield clearance
            # as in the box. A flickering post sector otherwise alternates
            # full power and a short side kick on a stationary ball.
            retry = self.session.studioPlay.failed_heading if self.emergency else None
            if (retry is None and self.session.config.studioTactics and self.keeper and self.fresh
                    and not self.data.restartKind and not self.data.isKickingOff
                    and not self.data.isOpponentKickingOff and not self.data.interceptRollingBall
                    and self.base.x >= -self.pitch.x and self.data.ball.range_ <= 1.2 and self.rival_distance < 1.65):
                previous = (self.data.publishedKickDirection
                            if self.data.shotTargetValid and self.old_action == "defensive_clear"
                            else math.nan)
                exit_kick = play_duel.defensiveClear(
                    self.base, self.yaw, self.pitch, self.visible_blockers, previous, True,
                    self.session.passRolloutDeceleration_, self.rival_distance, continuingRobot=self.robot,
                )
                post = play_clearance.nearOwnPost(self.base, self.pitch)
                if (exit_kick.action == "defensive_clear"
                        and play_geometry.edgeDistance(self.base, exit_kick.target, post)
                        > self.pitch.postRadius + play_shot.BALL_RADIUS
                        and (not self.emergency or self.base.y * (exit_kick.target.y - self.base.y) >= 0.)):
                    self.apply_kick(exit_kick, False)
                    return True
            clearMouth = play_clearance.ownGoalClear(
                self.base, self.robot, self.yaw, self.pitch, [o.position for o in self.visible_blockers],
                emergency=self.emergency, failed_heading=retry,
            )
            if clearMouth.rating < 0. and self.emergency:
                # No free sector. Keep the emergency touch upfield even under contact.
                clearMouth = play_types.Kick(play_geometry.polar(self.base, 2., 0.),
                                            ball_speed.maximum, 0., False, "goal_mouth_clear", True)
            if clearMouth.rating < 0.0:
                clearMouth = play_duel.duelKick(
                    self.base,
                    self.robot,
                    self.yaw,
                    self.pitch,
                    play_duel.duelObstacles(self.base, self.yaw, self.seen_age, self.visible_blockers),
                    self.dribble,
                    None,
                    None,
                    [],
                    None,
                    True,
                    self.session.passRolloutDeceleration_,
                    self.rival_distance,
                )
            self.apply_kick(clearMouth)
            return True
        return False

    def duel_outlets(self, mates):
        # A clear shot wins before pass evaluation. Delay the expensive
        # arrival/race searches until Zweikampf actually needs an outlet.
        reach = play_passing.passDeliveryMaxTravel(self.decay, True) + 1.65
        for mate in mates:
            if team_play.distance(self.base, mate.position) <= reach:
                delivery = self.outlet(mate)
                if delivery.valid():
                    yield Pair(mate.id_, delivery)

    def retain_duel_delivery(self, candidate, pose, obstacles):
        # At the sideline the same receiver used to get a new token each
        # time a marginal long shot appeared for a frame. Recheck the
        # announced pass at its requested speed before finishing the choice.
        offer = self.session.openPass_
        marginal = (candidate.action == "duel_clear" or
                    candidate.action == "duel_shot" and candidate.rating < math.radians(12.))
        if (not marginal or self.defensive
                or self.pass_receiver is None or not offer.quick or not offer.token
                or pose.receiver != offer.receiver or self.execution.token not in (0, offer.token)
                or not 0. <= self.now - pose.updatedAt < .12
                or team_play.distance(offer.origin, self.base) > .12
                or offer.receiver == self.session.playBall_.duelPass.ignored):
            return False
        checked = self.current_delivery(self.pass_receiver, offer.armed)
        if not checked.valid() or checked.exitMargin < .12:
            return False
        heading = play_geometry.bearing(self.base, checked.target)
        if (abs(team_play.angle(heading - self.yaw)) > math.radians(95.)
                or any(play_duel.duelLane(self.base, heading, self.pitch, bodies, offer.receiver)
                       + .15 < checked.range_ for bodies in (obstacles, self.visible_blockers))):
            return False
        self.session.playBall_.lastReceiver = offer.receiver
        self.send_pass()
        return True

    def finish_empty_duel(self, pose):
        """Bridge a lost kick candidate, never a lost ball or a cancelled request."""
        previous = getattr(self.session, "referenceKick_", None)
        # In B-Human the kick request already exists during the walk to
        # the ball. Waiting for the kick network to take over leaves a gap
        # in the no-kick hysteresis on precisely that approach.
        approach = self.session.kickApproach
        approaching = (
            self.can_replan and self.fresh and self.data.ball.range_ <= 2.5
            and self.data.ballEstSpeed < 1.15 and self.radial_speed < .45
            and getattr(self.session, "referenceKickAcknowledged_", False)
            and approach is not None and approach.side != 2
            and 0. <= self.now - approach.stamp <= .20
        )
        if (not previous or previous.token or previous.skill != self.old_action
                or not self.contact_action(self.old_action) or not self.data.shotTargetValid
                or not self.session.referenceKickContinuous_ or self.data.lose_ball
                or not (approaching or self.data.tmImInVisualKick and self.contact_ball(False))
                or self.data.interceptRollingBall or self.data.ball.posToRobot.x <= 0.
                or self.rival_distance >= 1.35):
            return False
        if pose.emptySince < 0.:
            sight = getattr(self.session, "referenceKickSight_", None)
            if (not sight or not 0. <= self.now - sight[0] <= .32
                    or math.hypot(self.base.x - sight[1], self.base.y - sight[2]) >= .18):
                return False
            pose.emptySince = self.now
            pose.emptyBall = copy_value(self.base)
        # noKickMinTime / noKickStealMinTime. Do not refresh this clock
        # by reselecting the held kick on every control tick.
        limit = .25 if pose.kick.forwardSteal else .20
        if (not 0. <= self.now - pose.emptySince < limit
                or team_play.distance(pose.emptyBall, self.base) >= .18):
            return False
        heading = self.data.publishedKickDirection
        travel = team_play.distance(self.base, self.old_target)
        target = play_geometry.polar(self.base, travel, heading)
        if (travel <= 0. or target.x < self.base.x or not play_duel.duelEndpoint(self.base, target, self.pitch)
                or (self.defensive and not play_duel.safeDefensiveRay(
                    self.base, heading, self.pitch, allowInfield=self.old_action == "defensive_clear"))):
            return False
        # Only an upright rival can be contested. Never carry a kick into
        # a teammate, a fallen body, the touchline, or our own penalty area.
        fixed = [o for o in self.visible_blockers if o.static or o.teammate or o.own_shirt]
        if self.old_action in ("shoot", "duel_shot"):
            if self.defensive or not play_duel.clearGoalRay(self.base, heading, self.pitch, fixed):
                return False
        elif play_duel.duelLane(self.base, heading, self.pitch, fixed) < travel:
            return False
        self.data.shotTarget.x, self.data.shotTarget.y = target.x, target.y
        return True

    def studio_side_pressure(self):
        """Use K1's duel ranking for a side marker or an opponent closing on the ball."""
        world = self.session.world.current
        if (not world or not self.session.duelActive_ or not self.uncommitted or not self.fresh
                or self.data.interceptRollingBall or not self.contact_ball(False)):
            return False
        # Keep Studio's quick clearance when already facing upfield in defence.
        if self.defensive and abs(self.yaw) <= math.radians(45.):
            return False
        for rival in world.opponents:
            if not rival.trusted or not 0. <= self.now - rival.stamp <= .20:
                continue
            dx, dy = rival.x - self.base.x, rival.y - self.base.y
            distance = math.hypot(dx, dy)
            if distance >= 1.35:
                continue
            if rival.visual_id in world.closing:
                return True
            if rival.vx or rival.vy:
                # Project relative motion through one support step.
                step = play_contact_step.ContactStep_stepTime
                future = math.hypot(dx + step * (rival.vx - self.velocity.x),
                                    dy + step * (rival.vy - self.velocity.y))
                if future < .90 and future < distance - .06:
                    return True
            # Keep the existing late redirect for an already adopted open shot.
            if (not self.defensive and distance < .90 and 0. <= dx < abs(dy) and abs(dy) > .40
                    and not (self.data.tmImInVisualKick and self.old_action == "shoot")):
                return True
        return False

    def retain_goal(self, pose, candidate):
        """Keep a verified strike when only the preferred kick type changed."""
        if not (self.can_replan and self.fresh and not self.defensive and self.data.shotTargetValid
                and not self.data.interceptRollingBall and self.data.ballEstSpeed < 1.15
                and self.data.ball.range_ < 1.5 and self.old_action == pose.kick.action == "duel_shot"
                and candidate.action in ("duel_clear", "duel_steal")
                and 0. <= self.now - pose.updatedAt < .25
                and team_play.distance(self.base, pose.ball) < play_contact_step.ContactStep_resetDistance):
            return False
        heading = self.data.publishedKickDirection
        turn = team_play.angle(play_geometry.bearing(self.base, candidate.target) - heading)
        if (abs(turn) >= math.radians(20.)
                or not play_duel.clearGoalRay(self.base, heading, self.pitch, self.visible_blockers)):
            return False
        approach = self.session.kickApproach
        # shiftObstacleBackward can project the player between us and
        # the ball onto the far side of it. While walking around that
        # player, test the measured goal ray too. Never use this exception
        # for a foot-to-foot challenge, or for a body ahead of the ball.
        detour = (approach and approach.side in (-1, 1) and .90 < self.data.ball.range_
                  and not self.data.tmImInVisualKick and 0. <= self.now - approach.stamp < .15)
        if not self.clear_shot_ray(heading):
            if not detour:
                return False
            shifted = [o.position for o, p in zip(self.visible_blockers, self.kick_obstacles) if p.shifted]
            # Require the measured centre to be behind the near surface
            # of the ball and still in our approach corridor.
            if not shifted or any(
                (p.x - self.base.x) * math.cos(heading) + (p.y - self.base.y) * math.sin(heading)
                >= -play_duel.BALL_RADIUS - .05 or play_geometry.edgeDistance(self.robot, self.base, p) > .15
                for p in shifted
            ):
                return False
        elif candidate.action == "duel_steal":
            if (candidate.forwardSteal or not self.data.tmImInVisualKick or self.execution.request_ns <= 0
                    or self.data.ball.range_ > .50 or self.rival_distance < .30):
                return False
        self.data.shotTarget.y = self.base.y + (self.data.shotTarget.x - self.base.x) * math.tan(heading)
        return True

    def resolve_duel(self):
        pressure = play_types.Kick()
        if self.session.duelActive_:
            # Zweikampf evaluates the skill request issued by PlayBall. If
            # it rejects a close back pass, don't create another addressed
            # plan from the second-best strategic candidate.
            physical = self.session.config.k1Tactics
            if self.receiver is None or not self.session.playBall_.duelPass.accept(
                self.receiver.id_,
                self.now,
                play_geometry.bearing(self.base, self.receiver.position),
                self.yaw,
                self.rival_distance,
            ):
                self.receiver = None
            obstacles = self.kick_obstacles
            if not physical and not self.defensive and self.session.playBall_.duelPose.forcedDribble(self.now):
                self.end_offer("duel_inactive")
                self.apply_kick(
                    play_types.Kick(copy_value(self.dribble), 0.75, 0.0, False, "duel_dribble", True)
                )
                return True
            if (
                self.session.playBall_.duelPose.emptySince >= 0.0
                and self.now - self.session.playBall_.duelPose.emptySince >= 5.0
            ):
                self.session.playBall_.duelPose = play_duel.DuelPose()
            ignored = self.session.playBall_.duelPass.ignored
            duelMates = [m for m in self.mates if self.eligible(m) and m.id_ != ignored]
            pressure_zone = (self.data.ball.range_ < 1.5 if physical else
                             self.base.x < -self.pitch.circleRadius and self.data.ball.range_ < .65)
            close_ball = pressure_zone and self.fresh and self.data.ballEstSpeed < 1.15
            pressed = close_ball and self.rival_distance < 1.35
            uncommitted = self.uncommitted
            # Use the same physical race for an approaching ball and a
            # stationary one. The interception planner owns real crossings.
            free_touch = uncommitted and pressed and (self.continuing_duel or not self.motion_intercept)
            incumbent = self.session.playBall_.duelPose
            if (uncommitted and not self.defensive and incumbent.forcedDribble(self.now)
                    and free_touch and self.session.bhumanBallUsable()
                    and self.dribble.x > self.base.x and play_geometry.inside(self.dribble, self.pitch)):
                direction = play_geometry.bearing(self.base, self.dribble)
                if play_duel.duelLane(self.base, direction, self.pitch, obstacles) >= .5:
                    self.apply_kick(play_types.Kick(copy_value(self.dribble), .75, 0., False, "duel_dribble", True))
                    return True
            if (uncommitted and self.continuing_duel and not self.data.interceptRollingBall
                    and (not self.fresh or self.recent_pressure and self.data.ball.range_ < 1.2)):
                # Losing a challenger for a frame must not replace an
                # executable touch with a turn back to a full-power shot.
                retained = incumbent.checkedExit(
                    self.base, self.yaw, self.pitch, self.visible_blockers, obstacles,
                    self.session.passRolloutDeceleration_, self.robot, self.defensive,
                )
                if retained is not None:
                    # Zweikampf checks both steal pockets before converting
                    # them to +/-10 degrees. If only the other pocket is
                    # still free, this is the same tackle, not a new shot.
                    turn = abs(team_play.angle(
                        play_geometry.bearing(self.base, retained.target) - self.data.publishedKickDirection
                    ))
                    switch_foot = (retained.forwardSteal and self.seen_age <= .15 and self.contact_ball(False)
                                   and self.rival_distance < .75 and turn <= math.radians(20.) + 1e-6)
                    if self.fresh or turn < math.radians(10.) or switch_foot:
                        self.apply_kick(retained, False)
                        return True
            execution = self.session.duel_execution
            racing = (execution.touch_eta is not None and execution.rival_eta is not None
                      and execution.rival_eta <= execution.touch_eta + execution.step.duration
                      and free_touch and not self.receiver)
            evaluated = play_duel.duelKick(
                self.base,
                self.robot,
                self.yaw,
                self.pitch,
                obstacles,
                self.dribble,
                self.receiver if self.receiver is not None else None,
                self.session.playBall_.duelPose,
                duelMates,
                self.duel_outlets(duelMates),
                self.defensive,
                self.session.passRolloutDeceleration_,
                self.rival_distance,
                pressed=pressed and not self.defensive,
                rawObstacles=self.visible_blockers,
                physical=physical,
                studio=self.studio_duel,
                prefer_goal=(self.first_touch and self.fresh and not self.defensive
                             and self.data.ballEstSpeed < 1.15 and self.radial_speed < .60
                             and self.old_action not in ("duel_steal", "duel_clear", "defensive_clear")
                             and (not execution.current or execution.current.pose.kick.action in ("shoot", "duel_shot"))),
                touch_cost=(lambda kick, heading: execution.cost(self, kick, heading)) if racing else None,
                initial_release=(uncommitted and not self.defensive and not self.contact_action(self.old_action)
                                 and self.session.bhumanBallUsable() and not self.data.lose_ball
                                 and self.data.ball.range_ < .40 and self.data.ball.posToRobot.x > .05
                                 and self.rival_distance < 1. and 0. <= self.seen_age <= .15
                                 and self.data.ballEstSpeed < .35 and not self.data.interceptRollingBall),
                first_touch=free_touch and (not self.data.tmImInVisualKick or self.old_action == "duel_steal"),
                close_duel=free_touch and self.data.ball.range_ < .90,
                quick_clear=self.quick_clear,
                free_touch=free_touch,
                contest_touch=uncommitted and self.fresh and not self.motion_intercept and not self.chasing,
                executing_goal=(self.can_replan and self.fresh and self.data.tmImInVisualKick
                                and self.execution.request_ns > 0 and self.data.shotTargetValid
                                and self.old_action == incumbent.kick.action == "duel_shot"
                                and team_play.distance(self.base, incumbent.ball) < play_contact_step.ContactStep_resetDistance
                                and self.contact_ball(False) and not self.data.interceptRollingBall),
                # The full defensive duel includes challengers outside
                # the short-steal zone, regardless of the steal speed gate.
                defensive_turn=self.can_replan and self.defensive,
                allow_shot=self.allow_new_shot,
                max_shot_range=self.session.shot_range,
                departing=self.departing,
                settled=(self.fresh and self.data.ballEstSpeed < .35 and self.old_action == "duel_shot"
                         and self.data.shotTargetValid and 0. <= self.now - incumbent.updatedAt < .25),
                # PlayBall can enter Zweikampf in the middle of an
                # acknowledged KickAtGoal. Preserve the actual target
                # as the incumbent, never as permission to bypass a body.
                adopted_goal=(self.old_target if uncommitted and self.old_action == "shoot"
                              and self.data.shotTargetValid and self.data.tmImInVisualKick
                              and 0 < self.session.finalKickStep_.firstShotRequest <= self.execution.request_ns
                              else None),
                # Entering Zweikampf resets its pose, not the current
                # field direction. Re-rate that ray during interception.
                clear_heading=(self.data.publishedKickDirection
                               if self.can_replan and self.defensive and self.data.shotTargetValid
                               and self.old_action == "defensive_clear"
                               and (self.same_contact or self.data.interceptRollingBall) else None),
            )
            if self.studio_duel:
                evaluated = studio_duel.quick_exit(self, evaluated)
            if (physical and not self.fresh
                    and (incumbent.kick.action == "duel_block"
                         or (uncommitted and self.rival_distance < .50 and not self.data.tmImInVisualKick
                             and not self.data.shotTargetValid and evaluated.action == "duel_clear"
                             and abs(team_play.angle(play_geometry.bearing(self.base, evaluated.target) - self.yaw))
                             > math.radians(105.)))
                    and not self.goal_line_clearance and not self.execution.token
                    and not self.session.openPass_.receiver and not self.just_received):
                # Do not start a turn across a challenger or release a
                # physical block on the strength of a predicted ball.
                evaluated = play_duel.duelBlock(self.base, self.pitch)
            # An overlapping opponent can be shifted across an open
            # defensive exit in the tactical wheel. Before blocking, use
            # the current PlayBall clearance if it leads away from the
            # actual challenger. Walking still checks the full scene.
            if (uncommitted and self.defensive and evaluated.action == "duel_block"
                    and self.fresh and not self.data.interceptRollingBall
                    and self.clearance.action == "defensive_clear" and self.rival_distance < .30):
                heading = play_geometry.bearing(self.base, self.clearance.target)
                if (any(o.shifted for o in obstacles)
                        and abs(team_play.angle(heading - self.yaw)) < math.radians(90.)
                        and play_duel.clearanceExitRisk(
                            self.base, heading, self.clearance.length, self.session.passRolloutDeceleration_,
                            self.visible_blockers) < .75):
                    evaluated = self.clearance
            if uncommitted and evaluated.action == "duel_block" and self.finish_empty_duel(incumbent):
                return True
            if (physical and pressed and self.data.ballEstSpeed < .55 and not self.just_received
                    and self.retain_duel_delivery(evaluated, incumbent, obstacles)):
                return True
            # Like Zweikampf, keep a higher-priority incumbent briefly on a
            # downgrade. Recheck the physical outlet with the already requested
            # power rather than treating the network's kick length as rollout.
            stillAddressable = bool(
                self.session.openPass_.armed
                and self.pass_receiver is not None
                and (self.session.openPass_.receiver == self.session.playBall_.duelPose.receiver)
                and (self.execution.token == self.session.openPass_.token)
                and self.current_delivery(self.pass_receiver, True).valid()
            )
            # An ongoing higher-priority kick may finish a downgrade
            # window without starting a new kick from a prediction.
            same_request = (uncommitted and self.data.shotTargetValid and self.old_action == incumbent.kick.action
                            and self.session.bhumanBallUsable() and not self.data.lose_ball
                            and not self.data.interceptRollingBall and 0. <= self.seen_age < .22
                            and 0. <= self.now - incumbent.updatedAt < .10)
            in_stride = (same_request and self.data.tmImInVisualKick and self.execution.request_ns > 0
                         and self.data.ball.range_ < 1.20
                         and team_play.distance(self.base, incumbent.ball) < play_contact_step.ContactStep_resetDistance)
            # On approach, a single missed exposure can keep the same
            # goal ray within the 100 ms downgrade window, not a new aim.
            same_shot = (same_request and not self.fresh
                         and team_play.distance(self.base, incumbent.ball) < .20)
            shotLaneClear = (
                (self.allow_new_shot or in_stride or same_shot) and incumbent.kick.action == "duel_shot"
                and self.clear_shot_ray(play_geometry.bearing(self.base, incumbent.kick.target))
            )
            if self.retain_goal(incumbent, evaluated):
                return True
            motionStart = (
                self.execution.start_ns * 1e-9
                if not self.defensive
                and not self.just_received
                and not self.session.openPass_.receiver
                and not self.execution.token
                and self.execution.request_ns > 0
                else -1.0
            )
            candidateShot = evaluated.action == "duel_shot"
            evaluated = incumbent.checkReopening(
                evaluated,
                self.base,
                self.velocity,
                self.data.ball.range_,
                self.execution_clock,
                self.observation_stamp,
                motionStart,
                shotLaneClear,
                self.pitch,
                obstacles,
                self.visible_blockers,
            )
            confirmingShot = candidateShot and evaluated.action == "duel_clear"
            evaluated = incumbent.confirmClearTurn(
                evaluated,
                self.base,
                self.velocity,
                self.data.ball.range_,
                self.execution_clock,
                motionStart,
                self.pitch,
                obstacles,
                self.visible_blockers,
                self.session.passRolloutDeceleration_,
                robot=self.robot if physical else None,
                yaw=self.yaw if physical else None,
                contested=physical and (pressed or self.recent_pressure) and self.data.ballEstSpeed < .55,
            )
            if physical:
                # A flickering gap in a stationary scrum must not restart
                # the keeper's kick repeatedly. Exempt the first available
                # clearance, moving balls and immediate goal-line danger.
                keeper_reopening = (self.keeper and self.defensive and not self.clearing_mouth
                                    and self.base.x > -self.pitch.x + .55 and self.fresh
                                    and self.data.ballEstSpeed < .35
                                    and incumbent.kick.action == "duel_block"
                                    and evaluated.action == "defensive_clear")
                # An opponent's feet can move across the overlap correction
                # while the ball is rolling. A single open image in that
                # scrum must not restart the kick before we can reach it.
                covered = (not self.keeper and not self.defensive and self.fresh
                           and incumbent.kick.action == "duel_block"
                           and self.rival_distance < .45 < self.data.ball.range_ < 1.5)
                # Compare an adopted clearance to a new steal only while
                # we win the first touch. In our box, tackle immediately.
                winning_clear = (self.continuing_duel and self.can_replan and not self.defensive
                                 and self.data.tmImInVisualKick and self.execution.request_ns > 0
                                 and not self.data.interceptRollingBall and self.old_action == "duel_clear"
                                 and evaluated.forwardSteal and self.contact_ball(False)
                                 and self.rival_distance > max(.50, self.data.ball.range_))
                evaluated = incumbent.confirmExit(
                    evaluated, self.base, self.yaw, self.now, self.data.ball.timePoint.value, self.pitch,
                    self.visible_blockers, self.session.passRolloutDeceleration_,
                    contested=(covered or self.continuing_duel
                               or (pressed or self.recent_pressure) and self.data.ballEstSpeed < .55)
                    and (not self.keeper or keeper_reopening)
                    and not self.goal_line_clearance and not self.session.openPass_.receiver
                    and not self.execution.token and not self.just_received,
                    corrected=obstacles, covered=covered, robot=self.robot, protect=self.defensive,
                    continuing=self.continuing_duel, winning_clear=winning_clear,
                )
                if incumbent.exitSince < 0. and not confirmingShot and incumbent.clearTurnSince < 0.:
                    evaluated = execution.choose(self, evaluated)
            # Recheck the issued ray during the whole support transfer,
            # including the wait for the motion acknowledgement.
            fallback = None
            empty = evaluated.action == "duel_block"
            near = uncommitted and self.contact_ball(False)
            downgrading = ((in_stride or same_request and self.continuing_duel)
                           and self.old_action == "duel_steal" and evaluated.action == "duel_clear")
            if downgrading or (not evaluated.forwardSteal and (near or (empty and free_touch))
                    and (not empty or self.data.tmImInVisualKick)
                    and self.old_action == incumbent.kick.action and self.data.shotTargetValid
                    and 0. <= self.seen_age < .22 and self.data.ballEstSpeed < 1.15
                    and self.session.bhumanBallUsable() and 0. <= self.now - incumbent.updatedAt < .25
                    and team_play.distance(incumbent.ball, self.base) < .18):
                fallback = incumbent.checkedExit(
                    self.base, self.yaw, self.pitch, self.visible_blockers, obstacles,
                    self.session.passRolloutDeceleration_, self.robot, self.defensive, max_turn=math.radians(110.),
                )
            evaluatedReceiver = evaluated.receiver if play_duel.duelPriority(evaluated) == play_duel.TargetType.PASS else 0
            prior_stamp = incumbent.updatedAt
            pressure = incumbent.update(
                evaluated, evaluatedReceiver, self.base, self.now, stillAddressable, shotLaneClear,
                allowClearGrace=not physical, checkedFallback=fallback, nearBall=near,
            )
            if physical and execution.held:
                # Never re-arm downgrade hysteresis by replaying an ACK.
                incumbent.updatedAt = prior_stamp
            if (
                stillAddressable
                and play_duel.duelPriority(pressure) == play_duel.TargetType.PASS
                and (self.session.playBall_.duelPose.receiver == self.session.openPass_.receiver)
                and (play_duel.duelPriority(evaluated) > play_duel.duelPriority(pressure))
            ):
                self.send_pass()
                return True
            if play_duel.duelPriority(pressure) != play_duel.TargetType.PASS:
                checked = copy_value(
                    self.current_delivery(self.pass_receiver)
                    if self.pass_receiver is not None
                    else play_passing.PassDelivery()
                )
                self.end_offer(
                    (
                        "pass_delivery_unavailable"
                        if self.pass_receiver is not None and (not checked.valid())
                        else "duel_override"
                    ),
                    (checked if self.pass_receiver is not None and (not checked.valid()) else None),
                )
                held_shot = pressure.action == "duel_shot" and evaluated.action != "duel_shot"
                self.apply_kick(pressure, pressure is not fallback and not held_shot
                                and not (physical and execution.held)
                                and not confirmingShot and incumbent.clearTurnSince < 0.0
                                and incumbent.exitSince < 0. and incumbent.emptySince < 0.)
                return True

            def is_duel_receiver(m):
                return m.id_ == self.session.playBall_.duelPose.receiver and m.available

            self.receiver = next((m for m in self.mates if is_duel_receiver(m)), None)
        else:
            self.session.playBall_.duelPass = play_duel.DuelPassRequest()
            self.session.playBall_.duelPose = play_duel.DuelPose()
        return False

    def recover_clearance(self):
        """PlayBall / KickAtGoal: a failed clear outside Zweikampf is not a block."""
        if not self.can_replan or self.session.duelActive_:
            return None
        fallback = None
        if self.fresh and self.goal.rating >= 0.:
            heading = play_geometry.bearing(self.base, self.goal.target)
            if (play_duel.safeDefensiveRay(self.base, heading, self.pitch, allowInfield=True)
                    and self.clear_shot_ray(heading)):
                if self.allow_new_shot:
                    return self.goal
                # Confirmation must not cost the last playable route.
                fallback = self.goal

        # DribbleToGoal uses a field-forward approach from far away and
        # switches to the local dribble target at 1.5 m (2 m on release).
        close, length = ball_speed.dribbleRequest(
            self.base.x, self.data.ball.range_, self.session.config.fieldDimensions, self.session.dribbleClose_
        )
        target = self.dribble if close else team_play.Point(self.base.x + 1., self.base.y)
        heading = play_geometry.bearing(self.base, target)
        if not play_duel.safeDefensiveRay(self.base, heading, self.pitch, allowInfield=True):
            return fallback
        # Re-evaluate the actual lane before reaching the ball. A player
        # beside a distant ball need not stop our approach; a fallen body
        # or teammate is never an available dribble lane.
        guards = self.visible_blockers if close else [
            o for o in self.visible_blockers if o.static or o.own_shirt or o.teammate
        ]
        travel = length * ball_speed.nativeBallDeceleration / self.session.passRolloutDeceleration_
        if play_duel.duelLane(self.base, heading, self.pitch, guards) < travel:
            return fallback
        return play_types.Kick(copy_value(target), length, 0., False, "advance")

    def deliver_or_clear(self):
        self.delivery = copy_value(
            play_passing.PassDelivery() if self.receiver is None else self.outlet(self.receiver)
        )
        if not self.delivery.valid() or (
            self.defensive
            and (
                not play_duel.safeDefensiveRay(
                    self.base, play_geometry.bearing(self.base, self.delivery.target), self.pitch
                )
                or abs(team_play.angle(play_geometry.bearing(self.base, self.delivery.target) - self.yaw))
                > 95.0 * play_types.degree
            )
        ):
            self.receiver = None
        if self.receiver is None:
            checked = copy_value(
                self.current_delivery(self.pass_receiver)
                if self.pass_receiver is not None
                else play_passing.PassDelivery()
            )
            self.end_offer(
                (
                    "pass_delivery_unavailable"
                    if self.pass_receiver is not None and (not checked.valid())
                    else "play_ball_choice"
                ),
                (checked if self.pass_receiver is not None and (not checked.valid()) else None),
            )
            if self.defensive:
                if self.clearance.action == "advance":
                    self.clearance = self.safer_clear(self.visible_blockers)
                if self.clearance.rating < 0.:
                    self.clearance = self.recover_clearance() or self.clearance
                self.apply_kick(self.clearance)
            elif self.choice.action == bhuman_play_ball.Choice_Action_clear:
                self.apply_kick(self.clearance)
            elif self.choice.action == bhuman_play_ball.Choice_Action_shoot and self.goal_valid:
                goal = self.goal
                if (self.session.config.studioTactics and self.uncommitted and self.base.x < 0.
                        and self.fresh and self.data.ball.posToRobot.x > 0. and not self.data.interceptRollingBall):
                    sight = getattr(self.session, "referenceKickSight_", None)
                    continuing = (self.old_action == "duel_steal" and self.data.shotTargetValid
                                  and sight and 0. <= self.now - sight[0] <= .32
                                  and math.hypot(self.base.x - sight[1], self.base.y - sight[2]) < .20)
                    if self.contact_ball(not continuing):
                        goal = play_duel.firstTouch(
                            self.base, self.robot, self.yaw, self.pitch, self.visible_blockers, self.decay, goal,
                            self.data.publishedKickDirection if continuing else math.nan,
                        )
                self.apply_kick(goal)
            else:
                self.apply_kick(play_types.Kick(copy_value(self.dribble), 0.75, 0.0, False, "advance"))
            return True
        return False

    def offer(self):
        heading = play_geometry.bearing(self.base, self.delivery.target)
        if self.session.duel_execution.finish_before_change(self, heading):
            return True
        aim = copy_value(self.delivery.target)
        length = self.delivery.length
        routeChanged = bool(
            self.session.openPass_.armed
            and (
                abs(
                    team_play.angle(
                        play_geometry.bearing(self.session.openPass_.origin, self.session.openPass_.target)
                        - play_geometry.bearing(self.base, aim)
                    )
                )
                > 17.0 * play_types.degree
                or abs(self.session.openPass_.length - length) > 4.0
                or self.session.openPass_.quick != self.session.duelActive_
            )
        )
        if self.session.openPass_.receiver != self.receiver.id_ or routeChanged:
            self.end_offer(
                "receiver_changed"
                if self.session.openPass_.receiver != self.receiver.id_
                else "route_changed"
            )
            self.session.openPass_.receiver = self.receiver.id_
            self.session.openPass_.token = next_token(self.session)
            self.session.openPass_.started = self.now
            self.session.openPass_.requestedAfter = state_types.Stamp(self.session.nowSeconds).nanoseconds()
            self.session.openPass_.initialVelocity = copy_value(self.velocity)
            if self.fresh:
                self.session.openPass_.adoption.remember(self.observation_stamp, self.observation.velocity)
                self.session.openPass_.lastSampleAt = self.observation_stamp
                self.session.openPass_.lastSampleVelocity = copy_value(self.observation.velocity)
                self.session.openPass_.lastSampleRange = self.data.ball.range_
            self.session.openPass_.origin = copy_value(self.base)
            self.session.openPass_.target = copy_value(aim)
        # Track small corrections under the same announced receiver. A material
        # change after model adoption uses a new token and must arm again.
        self.session.openPass_.length = length
        self.session.openPass_.quick = bool(self.session.duelActive_)
        self.session.openPass_.origin = copy_value(self.base)
        self.session.openPass_.target = copy_value(aim)
        self.send_pass()
        return False

    def end_offer(self, reason, rejected=None, observeContact=True):
        if not self.session.openPass_.receiver:
            return
        self.session.pass_end_reason = reason
        if self.session.passTrace_ is not None:
            self.session.passTrace_.update(
                ended_token=self.session.openPass_.token,
                ended_receiver=self.session.openPass_.receiver,
                offer_end=reason,
                armed_at_end=int(self.session.openPass_.armed),
            )
            if rejected is not None:
                self.session.passTrace_["offer_reject"] = play_passing.passRejectName(rejected.reject)
        if (
            observeContact
            and (not self.session.openPass_.releasedAt)
            and self.session.openPass_.armed
            and (self.execution.token == self.session.openPass_.token)
            and (self.session.openPass_.lastSampleRange < pass_plan.finalStepRange)
            and (self.session.openPass_.lastSampleAt >= self.session.openPass_.adoption.at)
            and (self.execution_clock - self.session.openPass_.lastSampleAt < 0.24)
        ):
            self.session.canceledPass_ = copy_value(self.session.openPass_)
            self.session.canceledPassUntil_ = self.execution_clock + 0.2
        self.session.openPass_ = state_types.OpenPassTelemetry()
        self.data.teamCoordination.passFinalStep = False

    def relay_pass(self):
        self.data.teamIntent.offerTo = self.session.openPass_.receiver
        self.data.teamIntent.token = self.session.openPass_.token
        self.data.teamIntent.targetX = team_play.coordinate(self.session.openPass_.target.x)
        self.data.teamIntent.targetY = team_play.coordinate(self.session.openPass_.target.y)
        self.data.teamCoordination.passArmed = bool(self.session.openPass_.armed)
        self.data.teamCoordination.passFinalStep = bool(
            self.session.openPass_.executionUntil > self.execution_clock
            and (not self.session.openPass_.releasedAt)
            and (self.owner == self.self_id)
            and (self.execution.token == self.session.openPass_.token)
        )
        self.data.teamCoordination.passOrigin = copy_value(self.session.openPass_.origin)
        self.data.teamCoordination.passOriginValid = True

    def observe_departure(self, pass_, afterReplan):
        if not pass_.receiver or not self.fresh or self.observation_stamp <= pass_.lastSampleAt:
            return pass_plan.Departure_still
        pass_.adoption.remember(self.observation_stamp, self.observation.velocity)
        departure = pass_plan.Departure_still
        if pass_.armed and (not pass_.releasedAt) and (self.observation_stamp > pass_.adoption.at):
            # Only the first impulse must have occurred around the cancel
            # boundary; later frames can confirm a flight already detected.
            mayBeFromKick = bool(
                self.observation_stamp <= self.session.canceledPassUntil_ - 0.14
                if afterReplan
                else self.execution.token == pass_.token
            )
            if (
                pass_.launchCandidateAt < 0.0
                and mayBeFromKick
                and pass_plan.bracketsKick(pass_.lastSampleAt, self.observation_stamp, pass_.adoption.at)
                and (pass_.lastSampleRange < 0.55)
                and pass_plan.launchImpulse(
                    pass_.origin,
                    pass_.target,
                    pass_.lastSampleVelocity,
                    self.observation.velocity,
                )
                and pass_.adoption.newLaunch(
                    self.observation_stamp,
                    pass_.origin,
                    pass_.target,
                    self.observation.velocity,
                    pass_.initialVelocity,
                )
            ):
                pass_.launchCandidateAt = self.now
            if pass_.launchCandidateAt >= 0.0:
                departure = pass_plan.observeLaunch(
                    pass_.evidence,
                    pass_.origin,
                    pass_.target,
                    self.observation.position,
                    self.observation.velocity,
                    self.observation_stamp,
                )
                if departure == pass_plan.Departure_onRoute:
                    pass_.releasedAt = self.now
        pass_.lastSampleAt = self.observation_stamp
        pass_.lastSampleVelocity = copy_value(self.observation.velocity)
        pass_.lastSampleRange = self.data.ball.range_
        return departure

    def contact_ball(self, entering):
        return self.session.bhumanBallUsable() and play_contact_step.ContactStep_playable(
            self.seen_age,
            self.data.ball.range_,
            self.data.ballEstSpeed,
            self.radial_speed,
            entering,
        )

    def contact_action(self, action):
        return (
            action == "shoot"
            or action == "clear"
            or action == "duel_shot"
            or (action == "duel_clear")
            or (action == "duel_steal")
            or (action == "defensive_clear")
        )

    def contact_lane(self, direction):
        if (self.session.config.studioTactics and self.data.plannedKickAction == "defensive_clear"
                and self.data.plannedKickStrong and not studio_clearance.strong_lane(self, direction)):
            return False
        if self.urgent is not None and self.data.plannedKickAction == "defensive_clear":
            return self.urgent.playable(self, direction, self.data.plannedKickLength)
        # A closing opponent may still be outside the 30 cm foot corridor.
        # Replan a defensive exit when the *current* observation makes the
        # first metre unsafe, even after motion acknowledged the old step.
        if (
            self.data.plannedKickAction == "defensive_clear"
            and self.rival_distance < 1.35
            and play_duel.clearanceExitRisk(
                self.base,
                direction,
                self.data.plannedKickLength,
                self.session.passRolloutDeceleration_,
                self.visible_blockers,
            )
            >= 0.75
        ):
            return False
        obstacles = self.kick_obstacles
        if self.data.plannedKickAction == "duel_steal":
            pose = self.session.playBall_.duelPose
            if pose.kick.forwardSteal:
                # Recheck the original steal pocket, not a long pass through
                # the challenger. A side change requires a new kick plan.
                steal = play_duel.forwardSteal(
                    self.base, self.robot, self.yaw, self.pitch, obstacles, pose, self.defensive
                )
                return (steal is not None
                        and abs(team_play.angle(play_geometry.bearing(self.base, steal.target) - direction))
                        < math.radians(5.) and steal.length >= self.data.plannedKickLength - .1)
            travel = (self.data.plannedKickLength * ball_speed.nativeBallDeceleration
                      / self.session.passRolloutDeceleration_)
            end = play_geometry.polar(self.base, travel, direction)
            return ((not self.defensive or play_duel.safeShortClear(self.base, end, self.pitch))
                    and play_duel.duelEndpoint(self.base, end, self.pitch)
                    and end.x >= -self.pitch.x + self.pitch.penaltyLength + .25
                    and play_duel.toBoundary(self.base, direction, self.pitch) + 1e-9 >= travel + .65
                    and all(play_duel.duelLane(self.base, direction, self.pitch, bodies) >= travel
                            for bodies in (self.visible_blockers, obstacles))
                    and play_duel.clearanceExitRisk(self.base, direction, self.data.plannedKickLength,
                            self.session.passRolloutDeceleration_, self.visible_blockers) < .75)
        if self.data.plannedKickAction == "defensive_clear":
            # During the short adopted step a teammate just grazing the
            # inflated outer lane need not turn us. Still check every foot,
            # and the full first metre for prone bodies and possible rivals.
            outer = [o for o in self.visible_blockers if o.static or not (o.teammate or o.own_shirt)]
            if (not play_duel.safeDefensiveRay(self.base, direction, self.pitch, allowInfield=True)
                    or play_duel.duelLane(self.base, direction, self.pitch, outer) < 1.05):
                return False
        border = play_duel.toBoundary(self.base, direction, self.pitch)
        return play_duel.duelLane(self.base, direction, self.pitch, obstacles) + 0.01 >= min(0.3, border)

    def clear_shot_ray(self, heading):
        scene = self.kick_obstacles if self.session.config.k1Tactics else self.visible_blockers
        return play_duel.clearGoalRay(self.base, heading, self.pitch, scene)

    def eligible(self, m, *, checkingAdopted=False):
        return (
            m.id_ > 0
            and m.available
            and (not m.keeper)
            # Finish a verified pass, but do not start a new negotiation
            # in the middle of a goal-line clearance.
            and (
                not self.goal_line_clearance
                or (self.session.openPass_.armed and self.session.openPass_.receiver == m.id_)
            )
            and (checkingAdopted or not (self.occluded_at_feet or self.fast_return))
            and self.session.world.receiver(m.id_) is not None
        )

    def current_delivery(self, m, fixedRay=False):
        if not self.eligible(m, checkingAdopted=fixedRay and self.session.openPass_.armed):
            result = play_passing.PassDelivery()
            result.reject = play_passing.PassReject_receiver
            return result
        target = copy_value(
            pass_plan.translatedPassTarget(
                self.session.openPass_.origin, self.session.openPass_.target, self.base
            )
            if fixedRay
            else self.session.openPass_.target
        )
        if self.defensive and (
            not play_duel.safeDefensiveRay(self.base, play_geometry.bearing(self.base, target), self.pitch)
            or (
                not fixedRay
                and abs(team_play.angle(play_geometry.bearing(self.base, target) - self.yaw))
                > 95.0 * play_types.degree
            )
        ):
            result = play_passing.PassDelivery()
            result.reject = play_passing.PassReject_ownGoal
            return result
        return play_passing.passDelivery(
            self.base,
            target,
            m.position,
            self.pitch,
            self.opponents,
            self.decay,
            self.session.openPass_.quick,
            False,
            True,
            self.tactical_blockers,
            m.id_,
            ball_speed.nativeSpeedForLength(self.session.openPass_.length),
        )

    def is_current_receiver(self, m):
        return (
            self.session.openPass_.receiver > 0 and m.id_ == self.session.openPass_.receiver and m.available
        )

    def send_pass(self):
        self.relay_pass()
        self.data.passReady = True
        self.data.passTarget = state_types.Pose2D(
            self.session.openPass_.target.x, self.session.openPass_.target.y, 0.0
        )
        self.data.plannedPassLength = self.session.openPass_.length
        # Keep the contested delivery checks even when motion must aim precisely.
        self.data.plannedPassJustHit = bool(
            self.session.openPass_.quick and not self.session.config.studioTactics
        )
        self.data.shotTargetValid = False

    def safer_clear(self, obstacles):
        previous = (
            self.data.publishedKickDirection
            if self.old_action == "defensive_clear" and self.data.shotTargetValid
            else float("nan")
        )
        return play_duel.defensiveClear(
            self.base,
            self.yaw,
            self.pitch,
            obstacles,
            previous,
            self.under_pressure,
            self.session.passRolloutDeceleration_,
            self.rival_distance,
            quick=self.quick_clear,
            # A turn past 105 degrees may finish a checked clearance, but
            # should not start a new one in place of DribbleToGoal.away.
            duelRobot=(self.robot if self.uncommitted and not self.session.duelActive_
                       and self.session.bhumanBallUsable() and not self.data.lose_ball
                       and math.isfinite(previous) else None),
        )

    def outlet(self, m):
        if not self.eligible(m):
            result = play_passing.PassDelivery()
            result.reject = play_passing.PassReject_receiver
            return result
        if self.options[m.id_]:
            return self.options[m.id_]
        continuing = bool(
            self.session.openPass_.receiver == m.id_ and (self.announced or self.session.openPass_.armed)
        )
        old = self.session.openPass_.target if continuing else None
        oldSpeed = (
            ball_speed.nativeSpeedForLength(self.session.openPass_.length)
            if continuing and self.session.openPass_.quick == self.session.duelActive_
            else 0.0
        )
        self.options[m.id_] = play_passing.searchDelivery(
            self.base,
            m,
            self.pitch,
            self.mates,
            self.opponents,
            self.visible_blockers,
            self.decay,
            self.session.duelActive_,
            False,
            old,
            oldSpeed,
            cushion=self.session.config.cushionPasses,
            studioScale=self.session.config.studioCushionScale,
        )
        return self.options[m.id_]

    def find_clearance(self):

        if self.defensive:
            self.clearance = self.safer_clear(self.visible_blockers)
            return self.clearance
        oldClear = (
            play_geometry.bearing(self.base, self.old_target)
            if self.old_action == "clear" and self.data.shotTargetValid
            else float("nan")
        )
        key = (
            self.geometry,
            coordinates(m.position for m in self.mates),
            coordinates(self.opponents),
            oldClear if math.isfinite(oldClear) else None,
            self.decay,
        )
        self.clearance = self.session.searches.evaluate(
            self.session,
            "clearance",
            key,
            play_clearance.clear,
            self.base,
            self.pitch,
            self.mates,
            self.opponents,
            oldClear,
            self.decay,
        )
        return self.clearance

    def is_selected_receiver(self, m):
        return self.choice.receiver > 0 and m.id_ == self.choice.receiver

    def apply_kick(self, kick, prepareContact=True):
        if (kick.action in studio_duel.OUTLETS and not kick.forwardSteal and self.opening_wing()
                and self.fresh and not self.defensive and not self.execution.token
                and not self.data.interceptRollingBall and not self.session.finalKickStep_.active()
                and not self.session.openPass_.receiver and self.data.ball.range_ < .9
                and abs(kick.target.y) > abs(self.base.y) + .35):
            kick = play_duel.openingExit(self.base, self.robot, self.yaw, self.pitch, self.kick_obstacles,
                                        self.visible_blockers, self.session.passRolloutDeceleration_, kick)
        if self.session.config.studioTactics and self.session.studioDuel is not None:
            memory = self.session.studioDuel
            selected = memory.select(self, kick)
            if selected is not kick:
                # Only a new exit can start another support step. Replaying
                # a checked field angle must not extend the original deadline.
                kick = selected
                if memory.aim is not None:
                    prepareContact = False
                self.session.playBall_.duelPose = play_duel.DuelPose(
                    kick=kick, ball=self.base, updatedAt=memory.aim.updatedAt if memory.aim else self.now,
                    emptySince=self.now if kick.action == "duel_block" else -1.,
                )
        if self.session.config.studioTactics and self.session.studioApproach:
            kick = studio_clearance.forward_clear(self, kick)
            # Compare the candidate with the precision mode sent to motion.
            kick.justHit = studio_duel.just_hit(self.session, self.session.studioApproach[0], kick.action, kick.target)
        heading = play_geometry.bearing(self.base, kick.target)
        if self.session.duel_execution.finish_before_change(self, heading, kick):
            return
        direction = (
            play_geometry.bearing(team_play.Point(-self.pitch.x, 0.0), self.base)
            if kick.action == "duel_block"
            else 0.0
        )
        self.data.shotTarget = state_types.Pose2D(kick.target.x, kick.target.y, direction)
        self.data.shotTargetValid = True
        self.data.plannedKickLength = kick.length
        self.data.plannedKickStrong = bool(kick.strong)
        self.data.plannedKickJustHit = bool(kick.justHit)
        self.data.plannedKickAction = kick.action
        # Commit the field angle and request before it travels to motion.
        # Otherwise a stream of tactical changes can keep invalidating the
        # acknowledgement before a single contact step has started.
        motionHasStarted = bool(
            not self.execution.token
            and self.session.finalKickStep_.requestedAfter > 0
            and (self.execution.request_ns >= self.session.finalKickStep_.requestedAfter)
        )
        # Reserve one ordinary support step on the approach to a contest.
        # Keep the same ACK deadline and per-frame lane checks as at the foot.
        early_contact = (
            self.session.config.studioTactics and self.uncommitted and self.fresh
            and not self.data.interceptRollingBall
            and play_contact_step.studioEarlyContact(
                self.data.ball.range_, self.data.ball.posToRobot.x, self.rival_distance, heading - self.yaw
            )
        )
        if self.first_touch and motionHasStarted:
            issued = self.session.duel_execution.current
            motionHasStarted = bool(issued and issued.pose.kick.action == kick.action
                                    and issued.stamp >= self.session.finalKickStep_.requestedAfter)
        if (
            prepareContact
            and not self.clearing_mouth
            and self.contact_action(kick.action)
            and (not self.session.finalKickStep_.used or motionHasStarted)
            and self.contact_ball(True)
            and (play_contact_step.ContactStep_canPrepare(self.data.ball.range_) or early_contact)
            and (
                self.clear_shot_ray(heading)
                if kick.action in ("shoot", "duel_shot")
                else self.contact_lane(heading)
            )
        ):
            started = self.session.finalKickStep_.start(
                self.execution_clock,
                state_types.Stamp(self.session.nowSeconds).nanoseconds(),
                self.base,
                heading,
                motionHasStarted,
                kick.action == "shoot" or kick.action == "duel_shot",
                odom=self.session.odomBall_ if self.session.config.physicalK1 else None,
                key=self.session.odomKey_,
            )
            if started and self.urgent is not None and kick.action == "defensive_clear":
                self.session.finalKickStep_.studioClearStart = self.data.ball.range_, abs(team_play.angle(heading - self.yaw))
