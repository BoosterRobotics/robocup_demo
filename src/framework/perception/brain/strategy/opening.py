"""Coordinate the opening side pass through confirmed departure. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from . import state as state_types
from ._runtime import copy_value, math
from .pass_protocol import ack_reason, has_possession, observes_possession
from .shared_ball import point
from .utils import opening_pass, pass_plan, team_play
from .utils.play_ball import geometry


def kickoff_margin(session, ball, target):
    """Apply the same obstacle margin at selection and throughout execution."""
    bodies = [(o.position, .5 * o.width) for o in session.world.groups.visible]
    bodies.extend((mate, .25) for mate in session.world.current.teammates
                  if mate.trusted and session.nowSeconds - mate.stamp <= session.policy.receiver_age)
    return min((geometry.edgeDistance(ball, target, p) - radius for p, radius in bodies), default=2.)


def _free_kickoff_target(session, ball):
    """DirectKickOff fallback: a short forward sector, never a blind slot pass."""
    pitch = session.config.fieldDimensions
    length = min(3., .45 * pitch.length, .45 * pitch.width)
    best, score = None, -math.inf
    # Keep the goal sector clear, and allow for both the ball and execution
    # error. Unknown shirts and the unconfirmed receiver are blockers too.
    for degrees in (35, -35, 45, -45, 25, -25, 55, -55):
        target = geometry.polar(ball, length, math.radians(degrees))
        margin = kickoff_margin(session, ball, target)
        if margin < .25:
            continue
        value = min(1.5, margin) - .01 * abs(abs(degrees) - 35)
        if value > score:
            best, score = target, value
    return best


def updateOpeningPass(self, owner, peers, playing, upright):
    return OpeningPlay(self, owner, peers, playing, upright).run()


class OpeningPlay:
    """One decision tick. Only the session owns persistent behavior state."""

    def __init__(self, session, owner, peers, playing, upright):
        self.session = session
        self.data = session.data
        self.owner = owner
        self.peers = peers
        self.playing = playing
        self.upright = upright

    def run(self):
        if (self.session.openingPass_.direct and self.session.openingKickoff_.playing()
                and self.playing and self.data.isKickingOff):
            return self.direct_kickoff()
        decision = self.validate()
        if decision is not None:
            return decision
        decision = self.observe_possession()
        if decision is not None:
            return decision
        decision = self.select_target()
        if decision is not None:
            return decision
        decision = self.check_departure()
        if decision is not None:
            return decision
        return self.negotiate()

    def validate(self):
        if (
            not self.session.openingKickoff_.playing()
            or not self.playing
            or (not self.session.openingPass_.receiver)
            or self.session.openingPass_.completed
            or (not self.session.config.enableCom)
            or (not self.session.config.usesBHuman)
            or (not self.session.config.kickSpeedSupported)
            or (self.data.kickoffTaker <= 0)
        ):
            return False
        self.token = self.session.openingKickoff_.token()
        self.self_id = self.session.config.playerId
        self.now = self.session.nowSeconds
        if self.session.openingPass_.at < 0.0:
            self.session.openingPass_.at = self.now
        self.elapsed = self.now - self.session.openingPass_.at
        if (
            self.session.openingPass_.blockedAt >= 0.0
            and self.now - self.session.openingPass_.blockedAt < 0.35
        ):
            self.data.openingPassHolding = True
            self.data.teamIntent.offerTo = self.data.teamIntent.token = 0
            return True
        # The six-second reception timeout must not shorten the referee's own
        # kickoff window, or redirect its first kick while the ball is at centre.
        if (
            self.elapsed > self.session.policy.opening_deadline
            and (not self.data.isKickingOff)
            and not (
                self.self_id == self.data.kickoffTaker
                and self.session.openingPass_.flightAt >= 0.0
                and self.now - self.session.openingPass_.flightAt < 3.0
            )
            or self.data.penalty[self.session.openingPass_.receiver - 1] != state_types.PENALTY_NONE
            or self.session.match.ball_out
        ):
            return False
        self.ball = point(self.data.ball.posToField)
        self.fresh = bool(self.session.match.ball_location_known and self.session.strategyBallAge() < 0.22)
        # Match KickoffMemory's native 55 cm release boundary. The old 45–55 cm
        # band left a stationary, visible centre ball unplayable for ten seconds.
        centre_limit = 0.55 if self.session.config.openingTolerance else 0.45
        self.at_centre = (
            self.fresh
            and self.data.ballEstSpeed <= 0.35
            and math.hypot(self.ball.x, self.ball.y) <= centre_limit
        )

        self.report_flight = any(self.reports_flight(i) for i in self.peers)
        if (
            self.session.kickoffMemory.ball_free
            and not self.data.isKickingOff
            and not self.report_flight
            and not self.session.openingPass_.requestedAfter
            and not (self.session.incomingPass_.opening and self.data.receiveRequested)
        ):
            # Do not wait in the opening formation for a pass that never started.
            return False
        if (
            self.session.kickoffMemory.ball_free
            and not self.data.isKickingOff
            and self.self_id == self.data.kickoffTaker
            and not self.session.openingPass_.armed
            and not self.report_flight
        ):
            self.session.openingPass_.completed = True
            self.data.teamIntent.offerTo = self.data.teamIntent.token = 0
            return False

    def observe_possession(self):
        taken = bool(
            self.self_id == self.session.openingPass_.receiver
            and self.data.receiveClaim
            and self.session.incomingPass_.opening
            or (self.self_id != self.data.kickoffTaker and observes_possession(
                self.session, self.session.openingPass_.receiver, self.token,
                self.session.policy.opening_ack_age, self.session.openingPass_.at))
            or has_possession(
                self.session,
                self.session.openingPass_.receiver,
                self.token,
                self.session.policy.opening_ack_age,
            )
        )
        if taken or (
            self.self_id == self.session.openingPass_.receiver
            and self.session.incomingPass_.opening
            and self.session.incomingPass_.finished
        ):
            if self.self_id == self.data.kickoffTaker:
                self.session.openingPass_.completed = True
            else:
                self.session.openingPass_.at = self.now - 7.0
            return False
        # Teammates continue to give a lateral (or slightly backward) pass room
        # after the referee frees the ball; the usual forward-pass lane gate
        # is intentionally left alone.
        if self.self_id != self.data.kickoffTaker:
            if self.direct_departure():
                return False
            receiverHold = bool(
                self.self_id == self.session.openingPass_.receiver
                and opening_pass.keepReceiverInSlot(
                    self.session.openingPass_.nominal,
                    copy_value(self.ball) if self.fresh else None,
                    self.elapsed,
                )
            )
            if (
                self.self_id == self.session.openingPass_.receiver
                and self.session.incomingPass_.opening
                and self.data.receiveRequested
            ):
                self.data.receiveActive = True
                self.session.match.team_receive_active = True
            elif (
                receiverHold
                or self.elapsed < 1.6
                or self.data.isKickingOff
                or (self.report_flight and self.elapsed < 4.0)
            ):
                self.data.openingPassHolding = True
            else:
                return False
            self.data.shotTargetValid = False
            self.data.teamIntent.offerTo = 0
            return True

    def direct_departure(self):
        """A late starter can miss both the timeout and its cancellation."""
        plan = self.session.openingPass_
        pending = self.session.incomingPass_
        if (not self.session.config.k1Tactics or self.data.isKickingOff or self.report_flight
                or pending.flyingAt or pending.armed or not self.fresh
                or not self.data.ballDetected or not self.session.bhumanBallUsable()):
            return False
        # Require independent camera samples off the lateral route. Do not
        # infer a departure merely because an offer or a radio packet is old.
        sample = self.session.flightObservation()
        if not 0. <= self.now - sample.stamp < .22:
            return False
        origin, target = ((pending.origin, pending.target) if pending.opening
                          else (team_play.Point(), plan.nominal))
        departure = pass_plan.observeLaunch(
            plan.departure, origin, target, sample.position, sample.velocity, sample.stamp
        )
        if departure != pass_plan.Departure_offRoute or sample.position.x < .35:
            return False
        plan.completed = True
        if pending.opening:
            self.session.incomingPass_ = state_types.IncomingPass()
            self.data.receiveRequested = self.data.receiveActive = False
            self.data.teamIntent.readyToken = 0
        return True

    def direct_kickoff(self):
        """Withdraw an unanswered offer. Return False for ordinary kickoff dispatch."""
        plan = self.session.openingPass_
        if not plan.direct:
            self.session.pass_end_reason = "opening_timeout"
            plan.completed, plan.receiver = True, 0
            self.data.teamIntent.offerTo = self.data.teamIntent.token = 0
            self.data.teamCoordination.passOriginValid = False
            if not self.session.config.k1Tactics:
                return False
            plan.direct = True
            self.session.kickoffAimValid_ = False
        # The delivery guard checks the committed lane each tick. Never
        # replace it mid-kick, or resurrect a withdrawn receiver on retry.
        if self.session.kickoffAimValid_:
            return False
        ball = point(self.data.ball.posToField)
        if (self.upright and self.data.isKickingOff and self.owner == self.session.config.playerId
                and not self.data.tmImInVisualKick and not plan.armed
                and (plan.blockedAt < 0. or self.session.nowSeconds - plan.blockedAt >= .35)
                and self.data.ballDetected and self.session.bhumanBallUsable()
                and 0. <= self.session.strategyBallAge() < .22
                and self.data.ballEstSpeed <= .35 and math.hypot(ball.x, ball.y) <= .55):
            target = _free_kickoff_target(self.session, ball)
            if target is not None:
                self.session.kickoffAim_ = target
                self.session.kickoffAimValid_ = True
                return False
        self.data.openingPassHolding = True
        return True

    def select_target(self):
        if not self.upright or (
            (self.owner != self.self_id or not self.data.isKickingOff)
            and (not self.session.openingPass_.requestedAfter)
        ):
            return False
        self.receiver = self.data.tmStatus[self.session.openingPass_.receiver - 1]
        # During a live kickoff countdown, or if the receiver is explicitly
        # still in SET, reserve two seconds to negotiate. With no countdown
        # and only a silent radio keep the configured late-reply window.
        self.timed_out = self.elapsed >= self.session.policy.opening_deadline
        still_waiting = (self.receiver.waitingForKickoff and self.receiver.trustedSourceTime
                         and self.receiver.timeLastCom.value > self.session.openingPass_.at
                         and self.session.teamReportAge(self.receiver) <= self.session.policy.receiver_age)
        if self.session.config.k1Tactics and (self.session.match.gc_secondary_time > 0 or still_waiting):
            self.timed_out = self.elapsed >= 2.
        # A GC roster slot does not imply radio contact. While waiting for the
        # first report, do not let passTarget invite the nominal slot at 0.8 s.
        if (
            self.session.config.openingTolerance
            and not self.session.openingPass_.requestedAfter
            and not self.receiver.timeLastCom.nanoseconds()
            and not self.report_flight
            and not self.session.openingPass_.armed
        ):
            self.data.teamIntent.offerTo = self.data.teamIntent.token = 0
            if self.elapsed >= 2.0 and self.at_centre:
                return self.direct_kickoff()
            self.data.openingPassHolding = True
            return True
        self.reported = bool(
            self.receiver.isAlive
            and self.receiver.coordination.poseValid
            and self.receiver.trustedSourceTime
            and team_play.upright(self.receiver.intent)
            and self.session.teamReportAge(self.receiver) < 2.5
        )
        self.estimate = self.session.world.receiver(self.session.openingPass_.receiver)
        self.reported = self.reported and self.estimate is not None
        self.received_pose = point(self.estimate) if self.reported else self.session.openingPass_.nominal
        if not self.session.openingPass_.requestedAfter:
            if self.session.config.k1Tactics and self.timed_out and self.at_centre:
                return self.direct_kickoff()
            self.target = opening_pass.passTarget(
                self.ball,
                self.session.openingPass_.nominal,
                (self.session.world.lead(self.session.openingPass_.receiver) or self.received_pose)
                if self.reported
                else None,
                self.elapsed,
            )
            if not self.at_centre or not self.target:
                self.data.openingPassHolding = bool(self.data.isKickingOff)
                return bool(self.data.openingPassHolding)
            self.session.openingPass_.origin = copy_value(self.ball)
            self.session.openingPass_.target = copy_value(self.target.point)
            blockers = []
            for obstacle in self.data.robots:
                obstaclePoint = point(obstacle.posToField)
                if (
                    team_play.distance(obstaclePoint, self.session.openingPass_.target) > 0.48
                    and team_play.distance(obstaclePoint, self.ball) > 0.48
                ):
                    blockers.append(copy_value(obstaclePoint))
            self.session.openingPass_.length = opening_pass.rollLength(
                self.session.openingPass_.origin,
                self.session.openingPass_.target,
                team_play.laneClearance(
                    self.session.openingPass_.origin, self.session.openingPass_.target, blockers
                ),
                self.session.openingRolloutDeceleration_,
                cushion=self.session.config.cushionPasses,
                studioScale=self.session.config.studioCushionScale,
            )
            self.session.openingPass_.requestedAfter = state_types.Stamp(
                self.session.nowSeconds
            ).nanoseconds()
        self.executed = copy_value(self.session.adoptedKick)

    def check_departure(self):
        if (
            not self.session.openingPass_.armed
            and self.executed.token == self.token
            and (self.executed.request_ns >= self.session.openingPass_.requestedAfter)
        ):
            self.session.openingPass_.armed = True
        if self.fresh and self.session.openingPass_.armed and (self.session.openingPass_.flightAt < 0.0):
            velocity = team_play.Point(self.data.ballEstVelX, self.data.ballEstVelY)
            v = pass_plan.classify(
                self.session.openingPass_.origin, self.session.openingPass_.target, self.ball, velocity
            )
            origin, self.target = self.session.openingPass_.origin, self.session.openingPass_.target
            moved = team_play.distance(self.ball, origin)
            early = self.data.ballEstSpeed > 0.4 and moved > 0.11
            if early and self.session.config.openingTolerance and moved < 0.22 and self.data.ballEstSpeed < 0.75:
                # A small backward correction during the approach is not a
                # launch. Larger displacement, fast or off-route motion still
                # stops the kicker; confirmation still needs distinct samples.
                dx, dy = self.target.x - origin.x, self.target.y - origin.y
                early = (self.ball.x - origin.x) * dx + (
                    self.ball.y - origin.y
                ) * dy > 0.0 and velocity.x * dx + velocity.y * dy > 0.24 * math.hypot(dx, dy)
            if v != pass_plan.Departure_still or early:
                self.session.openingPass_.stopAt = self.now
            stamp = self.data.ball.timePoint.seconds()
            departed = pass_plan.observeLaunch(
                self.session.openingPass_.departure,
                self.session.openingPass_.origin,
                self.session.openingPass_.target,
                self.ball,
                velocity,
                stamp,
            )
            if departed == pass_plan.Departure_onRoute:
                self.session.openingPass_.flightAt = self.now
            elif departed == pass_plan.Departure_offRoute:
                self.session.openingPass_.completed = True
                return False
        if (
            self.session.openingPass_.stopAt >= 0.0
            and self.session.openingPass_.flightAt < 0.0
            and (self.now - self.session.openingPass_.stopAt > 0.65)
        ):
            return False

    def negotiate(self):
        self.data.teamIntent.offerTo = self.session.openingPass_.receiver
        self.data.teamIntent.token = self.token
        self.data.teamIntent.targetX = team_play.coordinate(self.session.openingPass_.target.x)
        self.data.teamIntent.targetY = team_play.coordinate(self.session.openingPass_.target.y)
        self.data.teamCoordination.passOriginValid = True
        self.data.teamCoordination.passOrigin = copy_value(self.session.openingPass_.origin)
        self.data.teamCoordination.passArmed = bool(self.session.openingPass_.armed)
        self.data.shotTargetValid = False
        plan = self.session.openingPass_
        deadline = self.session.policy.opening_ack_age if self.session.config.openingTolerance else 0.75
        ready = bool(
            self.reported
            and not self.receiver.waitingForKickoff
            and not ack_reason(
                self.session,
                plan.receiver,
                self.token,
                deadline,
                since=plan.at if self.session.config.openingTolerance else None,
            )
            and (plan.blockedAt < 0.0 or self.estimate.stamp > plan.blockedAt)
            and team_play.distance(self.received_pose, plan.target) <= 0.65
        )
        if (
            self.session.openingPass_.offeredAt < 0.0
            and self.data.sendTime.nanoseconds() >= self.session.openingPass_.requestedAfter
            and self.data.sentTeamIntent.offerTo == self.session.openingPass_.receiver
            and self.data.sentTeamIntent.token == self.token
        ):
            self.session.openingPass_.offeredAt = self.now
        offerAge = (
            self.now - self.session.openingPass_.offeredAt
            if self.session.openingPass_.offeredAt >= 0.0
            else -1.0
        )
        # A live report well outside the agreed slot is not a lost radio.
        # Give the receiver time to settle, then abandon the stale offer.
        fallback = self.elapsed >= 3.8 and offerAge >= 2.5
        if self.session.config.k1Tactics:
            # A pose near the target does not indicate permission to move.
            # In particular, a robot in SET looks perfectly stationary.
            fallback = False
            if not ready and not plan.armed and self.timed_out:
                return self.direct_kickoff()
        elif self.session.config.openingTolerance and not ready and not self.session.openingPass_.armed:
            # A radio gap and a receiver still walking into the slot are different
            # from a confirmed withdrawal. Allow a late GC sync / retry, but
            # never turn an expired, moving or out-of-slot pose into permission.
            settled = (
                self.reported
                and self.estimate.stamp >= self.session.openingPass_.at
                and self.session.teamReportAge(self.receiver) <= self.session.policy.opening_ack_age
                and math.hypot(self.estimate.vx, self.estimate.vy) <= 0.35
                and team_play.distance(self.received_pose, self.session.openingPass_.target) <= 0.65
            )
            fallback = fallback and settled and self.session.openingPass_.blockedAt < 0.0
            if not fallback and self.timed_out and self.at_centre:
                return self.direct_kickoff()
        if (
            fallback
            and not ready
            and not self.session.openingPass_.armed
            and self.reported
            and self.session.teamReportAge(self.data.tmStatus[self.session.openingPass_.receiver - 1]) < 0.65
            and team_play.distance(self.received_pose, self.session.openingPass_.target) > 0.65
        ):
            if self.elapsed >= 5.0:
                self.session.openingPass_.completed = True
                self.session.openingPass_.receiver = 0  # allow the ordinary kickoff skill
                self.data.teamIntent.offerTo = self.data.teamIntent.token = 0
                self.data.teamCoordination.passOriginValid = False
                return False
            fallback = False
        if self.session.openingPass_.flightAt >= 0.0:
            self.data.teamIntent.tactic |= team_play.flightBit
        self.data.passDeparted = bool(
            self.session.openingPass_.stopAt >= 0.0 or self.session.openingPass_.flightAt >= 0.0
        )
        self.data.openingPassReady = bool(
            not self.data.passDeparted
            and self.owner == self.self_id
            and self.data.isKickingOff
            and (self.session.openingPass_.armed or (offerAge >= 0.0 and (ready or fallback)))
        )
        self.data.openingPassHolding = bool(not self.data.openingPassReady)
        return True

    def reports_flight(self, i):
        return (
            self.data.tmStatus[i].intent.token == self.token
            and self.data.tmStatus[i].intent.offerTo == self.session.openingPass_.receiver
            and team_play.inFlight(self.data.tmStatus[i].intent)
            and (self.session.teamReportAge(self.data.tmStatus[i]) < 1.25)
        )
