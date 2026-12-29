"""Python implementation of receive_pass. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from . import state as state_types
from ._runtime import clamp, copy_value, divide, math
from .utils import opening_pass, pass_plan, set_play, team_play
from .utils.play_ball import team_colors


def xy(p):
    return team_play.Point(p.x, p.y)


def updatePassReception(self, peers, owner):
    return Reception(self, peers, owner).run()


class Reception:
    """One decision tick. Only the session owns persistent behavior state."""

    def __init__(self, session, peers, owner):
        self.session = session
        self.data = session.data
        self.peers = peers
        self.owner = owner

    def run(self):
        if self.begin():
            return
        self.check_withdrawal()
        self.select_sender()
        if self.update_offer():
            return
        if self.observe_ball():
            return
        self.confirm_route()
        self.check_retrieval()
        if self.track_possession():
            return
        if self.incoming.openingPlayAt >= 0. or self.release_opening_rebound():
            return
        self.plan_contact()
        if self.hold_or_release():
            return
        self.position_and_reply()

    def begin(self):
        self.self_id = self.session.config.playerId
        # Use the same clock as the observation and motion model. A headless
        # replay can run slower or faster than the ROS wall clock.
        self.now = self.session.nowSeconds
        self.observation = self.session.flightObservation()
        self.sample = self.observation.stamp
        if (
            self.now < self.session.incomingPass_.lastAnnouncement
            or self.now < self.session.incomingPass_.flyingAt
            or (
                self.session.incomingPass_.opening
                and (
                    not self.session.openingKickoff_.playing()
                    or self.session.incomingPass_.token != self.session.openingKickoff_.token()
                )
            )
        ):
            self.session.incomingPass_ = state_types.IncomingPass()
        self.data.receiveRequested = False
        self.data.receiveClaim = self.data.receiveRequested
        self.data.receiveFlight = self.data.receiveClaim
        self.data.receiveInterceptTime = 0.0
        self.data.teamIntent.readyToken = team_play.observingBallToken if self.data.observeTeamBall else 0
        self.restart = bool(self.data.restartKind != set_play.Kind_none)
        own = bool(self.session.match.gc_is_sub_state_kickoff_side)
        if (
            self.session.restartTouch_.waiting
            or not self.session.config.usesBHuman
            or not self.session.config.kickSpeedSupported
            or not self.data.tmImAlive
            or (
                self.restart
                and (
                    not own
                    or (self.session.incomingPass_.sender and (not self.session.incomingPass_.setPlay))
                )
            )
            or self.session.match.ball_out
            or self.session.match.wait_for_opponent_kickoff
            or self.session.match.gc_play_stopped
            or (self.session.match.gc_game_sub_state == "STOP")
            or self.session.match.penalty_kick_active
            or (self.session.match.gc_game_state != "PLAY")
            or (not self.data.upright)
        ):
            self.session.incomingPass_ = state_types.IncomingPass()
            return True
        self.robot = xy(self.data.robotPoseToField)
        self.current = xy(self.data.ball.posToField)
        self.velocity = team_play.Point(self.data.ballEstVelX, self.data.ballEstVelY)
        self.yaw = self.data.robotPoseToField.theta
        self.age = self.session.strategyBallAge()
        self.local = bool(
            self.session.match.ball_location_known
            and self.age >= 0.0
            and (self.age < 1.0)
            and (not self.session.ballVisibility_.disappeared())
        )
        self.fresh = bool(self.local and self.sample >= 0.0 and (self.age < 0.24))
        self.motion_fresh = bool(self.fresh and self.age <= 0.15)
        self.team = bool(self.session.match.tm_ball_pos_reliable and self.data.teamBallAge < 0.65)
        self.half = team_play.Point(
            self.session.config.fieldDimensions.length * 0.5,
            self.session.config.fieldDimensions.width * 0.5,
        )
        self.have_ball = bool(self.local or self.team)
        self.speed = copy_value(
            self.velocity if self.local else self.data.tmBallVelocity if self.team else team_play.Point()
        )
        return False

    def check_withdrawal(self):
        pending = self.session.incomingPass_
        if pending.sender:
            senderStatus = self.data.tmStatus[pending.sender - 1]
            lag = self.session.teamReportAge(senderStatus)
            trusted = bool(
                senderStatus.trustedSourceTime and lag >= 0.0 and (lag <= self.session.policy.offer_age)
            )
            sentAt = self.now - lag
            sameSession = bool(senderStatus.radioSequence.session == pending.session)
            same = bool(
                sameSession
                and senderStatus.intent.offerTo == self.self_id
                and (senderStatus.intent.token == pending.token)
            )
            delta = (senderStatus.radioSequence.last - pending.sequence) & 0xFFFFFFFF
            newer = trusted and (not sameSession or 0 < delta < 0x80000000)
            # A newly unavailable player cannot still be waiting to kick.
            # Once the ball is in flight, its receiver must keep tracking it.
            if (
                not pending.flyingAt
                and senderStatus.modernRadio
                and (
                    not sameSession
                    or (pending.opening and senderStatus.waitingForKickoff)
                    or not senderStatus.isAlive
                    or not senderStatus.coordination.poseValid
                    or not team_play.upright(senderStatus.intent)
                    or (
                        pending.origin_epoch is not None and pending.origin_epoch != senderStatus.origin_epoch
                    )
                )
            ):
                self.session.incomingPass_ = state_types.IncomingPass()
                return
            validOffer = bool(
                senderStatus.isAlive
                and senderStatus.intent.offerTo
                and senderStatus.intent.token
                and team_play.supported(senderStatus.intent)
                and team_play.upright(senderStatus.intent)
            )
            flight = (
                pass_plan.ReceiveFlight_reported
                if pending.confirmedFlight
                else (
                    pass_plan.ReceiveFlight_inferred if pending.flyingAt else pass_plan.ReceiveFlight_pending
                )
            )
            assigned = pending.opening or (self.restart and pending.setPlay)
            changedAssignment = assigned and (
                self.data.penalty[pending.sender - 1] != state_types.PENALTY_NONE
                or not sameSession
                or (newer and not same and validOffer)
                or (
                    self.restart
                    and (
                        self.session.restart_.kind != self.data.restartKind
                        or pending.lastAnnouncement < self.session.restart_.placementEpoch
                    )
                )
            )
            # On short restarts the taker's double-touch guard may be reported
            # before our rolling filter has two conclusive exposures. A yield
            # is neither a cancellation nor proof of flight. Preserve the old
            # assignment briefly, never refresh its deadline from repeat packets.
            if (
                newer
                and sameSession
                and not changedAssignment
                and pending.setPlay
                and pending.armed
                and pending.yieldAt < 0.0
                and not pending.flyingAt
                and not senderStatus.intent.offerTo
                and team_play.restartYield(senderStatus.intent)
                and senderStatus.isAlive
                and senderStatus.coordination.poseValid
                and not senderStatus.coordination.restart
                and self.session.restart_.own
                and self.session.restart_.owner == pending.sender
                and self.session.restart_.anchorKnown
                and sentAt >= pending.armedAt
                and lag <= 0.30
                and team_play.distance(pending.origin, self.session.restart_.anchor) < 1.25
            ):
                pending.yieldAt = sentAt
            waitingForTrail = (
                pending.yieldAt >= 0.0
                and 0.0 <= self.now - pending.yieldAt <= 0.30
                and sameSession
                and senderStatus.isAlive
                and not senderStatus.intent.offerTo
                and team_play.restartYield(senderStatus.intent)
            )
            if changedAssignment or pass_plan.replacesReceive(
                flight,
                same,
                newer and not waitingForTrail,
                validOffer,
                team_play.inFlight(senderStatus.intent),
                senderStatus.coordination.passArmed,
                sentAt,
                pending.launch.impulse,
            ):
                self.session.incomingPass_ = state_types.IncomingPass()

    def select_sender(self):
        self.sender_report = None
        self.sender = 0
        self.report_age = 0.0
        for i in self.peers:
            mate = self.data.tmStatus[i]
            if mate.intent.offerTo != self.self_id or not mate.intent.token:
                continue
            quality = self.session.peer_quality(i)
            lag = quality.age
            if not quality.offer or not team_play.supported(mate.intent):
                continue
            if opening_pass.reservedToken(mate.intent.token) and (
                not self.session.openingKickoff_.playing()
                or self.session.openingPass_.completed
                or mate.waitingForKickoff
                or self.restart
                or mate.intent.token != self.session.openingKickoff_.token()
                or (not mate.coordination.passOriginValid)
                or (
                    team_play.distance(
                        mate.coordination.passOrigin,
                        team_play.Point(),
                    )
                    > 0.55
                )
            ):
                continue
            if self.restart:
                status = mate.coordination
                kind = self.data.restartKind
                # Accept both the bare restart kind and the own-team encoding.
                if (
                    status.restart not in (kind, 8 + kind)
                    or status.taker != i + 1
                    or self.now - lag < self.session.restart_.placementEpoch
                ):
                    continue
            if not self.restart and mate.coordination.restart and (not team_play.inFlight(mate.intent)):
                continue
            same = bool(
                i + 1 == self.session.incomingPass_.sender
                and mate.intent.token == self.session.incomingPass_.token
                and (mate.radioSequence.session == self.session.incomingPass_.session)
            )
            if (
                not same
                and self.session.incomingPass_.flyingAt
                and (not self.session.incomingPass_.finished)
                and (self.now - self.session.incomingPass_.lastOnRoute < 0.6)
            ):
                continue
            if not self.sender_report or (
                not same,
                not team_play.inFlight(mate.intent),
                lag,
                i + 1,
            ) < (
                self.sender != self.session.incomingPass_.sender
                or self.sender_report.intent.token != self.session.incomingPass_.token
                or self.sender_report.radioSequence.session != self.session.incomingPass_.session,
                not team_play.inFlight(self.sender_report.intent),
                self.report_age,
                self.sender,
            ):
                self.sender_report = mate
                self.sender = i + 1
                self.report_age = lag

    def update_offer(self):
        if self.sender_report:
            different = bool(
                self.session.incomingPass_.session != self.sender_report.radioSequence.session
                or self.session.incomingPass_.sender != self.sender
                or self.session.incomingPass_.token != self.sender_report.intent.token
            )
            if different:
                self.session.incomingPass_ = state_types.IncomingPass()
                self.session.incomingPass_.sender = self.sender
                self.session.incomingPass_.token = self.sender_report.intent.token
                self.session.incomingPass_.session = self.sender_report.radioSequence.session
                self.session.incomingPass_.origin_epoch = self.sender_report.origin_epoch
                self.session.incomingPass_.setPlay = bool(
                    self.restart or self.sender_report.coordination.restart != 0
                )
                self.session.incomingPass_.opening = bool(
                    opening_pass.reservedToken(self.session.incomingPass_.token)
                )
            sentAt = self.now - self.report_age
            self.session.incomingPass_.sequence = self.sender_report.radioSequence.last
            self.session.incomingPass_.lastAnnouncement = max(
                self.session.incomingPass_.lastAnnouncement, sentAt
            )
            if not self.session.incomingPass_.flyingAt:
                self.target = team_play.target(self.sender_report.intent)
                origin = copy_value(
                    self.sender_report.coordination.passOrigin
                    if self.sender_report.coordination.passOriginValid
                    else xy(self.sender_report.ballPosToField)
                )
                if (
                    team_play.distance(origin, self.session.incomingPass_.origin) > 0.28
                    or team_play.distance(self.target, self.session.incomingPass_.target) > 0.4
                ):
                    self.session.incomingPass_.arrival = pass_plan.PassArrival()
                    self.session.incomingPass_.laneSeenAt = -1.0
                    if self.session.incomingPass_.armed:
                        self.session.incomingPass_.launch = pass_plan.ReceiveLaunch()
                        self.session.incomingPass_.armedAt = sentAt
                self.session.incomingPass_.target = copy_value(self.target)
                self.session.incomingPass_.origin = copy_value(origin)
                if not self.session.incomingPass_.armed and self.sender_report.coordination.passArmed:
                    self.session.incomingPass_.armedAt = sentAt
                self.session.incomingPass_.armed |= bool(self.sender_report.coordination.passArmed)
            if team_play.inFlight(self.sender_report.intent):
                self.session.incomingPass_.confirmedFlight = True
                if not self.session.incomingPass_.flyingAt:
                    self.session.incomingPass_.flyingAt = self.now
        if not self.session.incomingPass_.sender:
            return True
        return False

    def observe_ball(self):
        if self.session.incomingPass_.finished:
            if (
                self.session.incomingPass_.capturedAt > 0.0
                and self.now - self.session.incomingPass_.capturedAt
                < (2.8 if self.session.incomingPass_.setPlay else 0.9)
                and self.local
                and (self.data.ball.range_ < 1.25)
            ):
                self.data.teamIntent.readyToken = (128 | self.session.incomingPass_.token) & 255
            if (
                not self.sender_report
                and self.now - self.session.incomingPass_.lastAnnouncement > 0.5
                and (self.now - self.session.incomingPass_.capturedAt > 2.8)
            ):
                self.session.incomingPass_ = state_types.IncomingPass()
            return True
        # Once velocity is observed, predict the moving ball independently of kick power.
        self.decay = self.session.policy.roll_deceleration or (
            self.session.openingRolloutDeceleration_
            if self.session.incomingPass_.opening
            else self.session.passRolloutDeceleration_
        )
        self.look = copy_value(
            self.current
            if self.local
            else xy(self.data.tmBall.posToField)
            if self.team
            else self.session.incomingPass_.origin
        )
        self.on_course = bool(
            self.have_ball
            and pass_plan.onReceiveCourse(
                self.session.incomingPass_.origin, self.session.incomingPass_.target, self.look
            )
        )
        self.rolling = bool(
            self.have_ball
            and pass_plan.rollingOnRoute(
                self.session.incomingPass_.origin, self.session.incomingPass_.target, self.look, self.speed
            )
        )

        # Remember the receiver's motion and the identity of a pass independently.
        # An announced pass can't claim any rolling ball that happens to travel
        # along the old route before the sender has touched it.
        return False

    def confirm_route(self):
        self.incoming = self.session.incomingPass_
        # Opening and set-play readiness must agree across platforms, even
        # when the surface calls for a different delivery speed.
        self.check_reception = self.session.config.cushionPasses or (
            self.session.config.k1Tactics and (self.incoming.opening or self.incoming.setPlay)
        )
        self.since_report = self.now - self.incoming.lastAnnouncement
        addressedOpening = (
            self.incoming.opening
            and not self.restart
            and self.session.openingPass_.at >= 0.0
            and self.session.openingPass_.receiver == self.self_id
            and self.data.kickoffTaker == self.incoming.sender
        )
        # The last elected taker and placement identify the pass even if its
        # launch packet is lost or BALL_FREE arrives between camera exposures.
        self.yield_grace = self.incoming.yieldAt >= 0.0 and 0.0 <= self.now - self.incoming.yieldAt <= 0.30
        self.assigned_restart = self.yield_grace or (
            self.incoming.setPlay
            and self.session.restart_.own
            and self.session.restart_.owner == self.incoming.sender
            and self.session.restart_.anchorKnown
            and team_play.distance(self.incoming.origin, self.session.restart_.anchor) < 1.25
            and 0.0 <= self.since_report <= self.session.policy.offer_age
        )
        self.contested = (
            (addressedOpening or self.assigned_restart)
            and not self.incoming.flyingAt
            and (
                self.opponent_near(self.incoming.origin)
                or (self.fresh and self.opponent_near(self.observation.position))
            )
        )
        self.local_lane = (
            addressedOpening
            and self.fresh
            and 0.0 <= self.now - self.sample <= 0.24
            and pass_plan.inOpeningLane(
                self.incoming.origin,
                self.incoming.target,
                self.robot,
                self.observation.position,
                self.observation.velocity,
            )
        )
        sinceOpening = self.now - self.session.openingPass_.at
        if addressedOpening and not self.incoming.flyingAt:
            if self.contested:
                self.incoming.laneSeenAt = -1.0
            elif (
                self.local_lane
                and self.sample > self.incoming.laneSeenAt
                and (0.0 <= self.since_report <= 3.8 or 0.0 <= self.now - self.incoming.laneSeenAt <= 0.65)
            ):
                self.incoming.laneSeenAt = self.sample
        laneRecent = self.incoming.laneSeenAt >= 0.0 and 0.0 <= self.now - self.incoming.laneSeenAt <= 0.65
        self.assigned_opening = (
            addressedOpening
            and 0.0 <= sinceOpening <= 10.0
            and self.since_report >= 0.0
            and (
                self.sender_report
                or laneRecent
                or (sinceOpening <= self.session.policy.opening_deadline and self.since_report <= 3.8)
            )
        )

        if (
            not self.session.incomingPass_.flyingAt
            and self.session.incomingPass_.armed
            and self.fresh
            and (not self.opponent_near(self.session.incomingPass_.origin))
            and self.session.incomingPass_.launch.observe(
                self.session.incomingPass_.origin,
                self.session.incomingPass_.target,
                self.observation.position,
                self.observation.velocity,
                self.sample,
                self.session.incomingPass_.armedAt,
            )
        ):
            self.session.incomingPass_.flyingAt = self.now
        if not self.incoming.flyingAt and (self.assigned_opening or self.assigned_restart):
            if self.contested:
                self.incoming.arrival = pass_plan.PassArrival()
            elif (
                self.motion_fresh
                and (not self.assigned_restart or self.session.bhumanBallUsable())
                and self.incoming.arrival.observe(
                    self.incoming.origin,
                    self.incoming.target,
                    self.robot,
                    self.observation.position,
                    self.observation.velocity,
                    self.sample,
                    self.now,
                    self.decay,
                    self.contact_for(self.observation.position, self.observation.velocity),
                )
            ):
                self.incoming.flyingAt = self.now
        self.underway = bool(self.session.incomingPass_.flyingAt > 0.0)

    def check_retrieval(self):
        shortOpening = bool(
            self.session.incomingPass_.opening
            and self.on_course
            and not self.session.ballVisibility_.disappeared()
            and (team_play.distance(self.robot, self.look) < 2.2)
            and (math.hypot(self.speed.x, self.speed.y) < 0.62)
        )
        self.collect = bool(
            self.session.incomingPass_.flyingAt
            and self.have_ball
            and (
                shortOpening
                or pass_plan.collectableStop(
                    self.session.incomingPass_.origin,
                    self.session.incomingPass_.target,
                    self.look,
                    self.speed,
                    self.robot,
                )
            )
        )
        self.ball_range = team_play.distance(self.robot, self.look)
        self.ball_speed = math.hypot(self.speed.x, self.speed.y)
        # A 2 m/s ball crosses the last 8 cm in 40 ms. Remember a close
        # approach between samples only during a recent, uncontested block.
        closeBlock = (
            self.check_reception
            and self.motion_fresh
            and 0.44 <= self.ball_range < 0.52
            and self.incoming.lastInterceptAt > 0.0
            and 0.0 <= self.now - self.incoming.lastInterceptAt < 0.24
            and self.data.ball.posToRobot.x > 0.0
            and abs(self.data.ball.posToRobot.y) < 0.25
            and (self.robot.x - self.look.x) * self.speed.x + (self.robot.y - self.look.y) * self.speed.y
            > 0.20
            and not self.opponent_near(self.current)
        )
        if (
            self.session.incomingPass_.flyingAt
            and self.fresh
            and (self.on_course or self.now - self.session.incomingPass_.lastOnRoute < 0.38)
            and (self.ball_range < 0.44 or closeBlock)
            and (self.data.ball.posToRobot.x > -0.16)
            and (self.ball_speed < 2.6)
        ):
            self.session.incomingPass_.nearContactAt = self.now
        self.passed_robot = bool(
            team_play.dot(self.speed, team_play.Point(self.robot.x - self.look.x, self.robot.y - self.look.y))
            < 0.0
        )
        self.retrieve = bool(
            self.session.incomingPass_.nearContactAt > 0.0
            and self.have_ball
            and (not self.rolling or self.passed_robot)
            and not (self.fresh and self.opponent_near(self.current))
            and pass_plan.retrieveAfterContact(
                self.now - self.session.incomingPass_.nearContactAt,
                self.ball_range,
                self.ball_speed,
                self.owner == self.self_id,
            )
        )
        self.dropped = bool(
            self.have_ball
            and (not self.on_course)
            and (team_play.distance(self.look, self.session.incomingPass_.origin) > 0.75)
        )
        if self.underway and (self.rolling or self.collect or self.retrieve):
            self.session.incomingPass_.lastOnRoute = self.now
        self.recent = bool(
            self.session.incomingPass_.lastOnRoute > 0.0
            and self.now - self.session.incomingPass_.lastOnRoute < 0.48
            and (not self.dropped)
        )
        self.retain = bool(
            pass_plan.receiveKeepsMotion(
                self.underway, self.rolling, self.collect or self.retrieve, self.recent
            )
            and (
                not self.session.incomingPass_.flyingAt
                or self.now - self.session.incomingPass_.flyingAt < 6.0
                or (self.retrieve and self.now - self.session.incomingPass_.flyingAt < 8.0)
            )
        )

    def track_possession(self):
        # Without the simulator contact feed, infer an intervening kick
        # from a velocity discontinuity next to an observed opponent.
        # A deflection at our own feet stays eligible for retrieval.
        if self.session.incomingPass_.flyingAt and self.fresh:
            if self.sample > self.session.incomingPass_.trajectoryAt:
                dt = self.sample - self.session.incomingPass_.trajectoryAt
                delta = team_play.distance(self.velocity, self.session.incomingPass_.previousVelocity)
                if (
                    self.session.incomingPass_.trajectoryAt > 0.0
                    and self.motion_fresh
                    and self.session.incomingPass_.lastInterceptAt > 0.0
                    and self.now - self.session.incomingPass_.lastInterceptAt < 0.45
                    and self.ball_range < 0.50
                    and self.data.ball.posToRobot.x > -0.12
                    and not self.opponent_near(self.current)
                    and pass_plan.observedTrap(
                        self.session.incomingPass_.previousVelocity, self.velocity, dt, self.decay
                    )
                ):
                    self.session.incomingPass_.trapSeenAt = self.sample
                if (
                    self.session.incomingPass_.trajectoryAt > 0.0
                    and dt < 0.33
                    and (delta > 0.72)
                    and (self.ball_speed > 0.65)
                    and (self.ball_range > 0.56)
                    and self.opponent_near(self.current)
                ):
                    self.finish("opponent_touch")
                    return True
                self.session.incomingPass_.trajectoryAt = self.sample
                self.session.incomingPass_.previousVelocity = copy_value(self.velocity)
        elsewhere = (
            self.assigned_opening
            and not self.sender_report
            and not self.underway
            and self.fresh
            and team_play.distance(self.observation.position, self.incoming.origin) > 0.75
            and math.hypot(self.observation.velocity.x, self.observation.velocity.y) > 0.55
            and not pass_plan.rollingOnRoute(
                self.incoming.origin,
                self.incoming.target,
                self.observation.position,
                self.observation.velocity,
            )
        )
        waitingForOpening = (
            not self.underway
            and self.assigned_opening
            and not self.contested
            and not elsewhere
            and (not self.dropped or self.local_lane)
        )
        if (
            self.session.incomingPass_.flyingAt
            and (not self.retain)
            and (self.dropped or self.now - self.session.incomingPass_.flyingAt > 1.1)
            or (
                not self.sender_report
                and self.since_report > 0.5
                and not waitingForOpening
                and not ((self.restart or self.yield_grace) and self.assigned_restart and not self.underway)
                and (not self.retain)
            )
        ):
            self.finish(
                ("off_course" if self.dropped else "flight_ended")
                if self.session.incomingPass_.flyingAt
                else "announcement_expired"
            )
            return True
        if (
            self.session.incomingPass_.flyingAt
            and self.fresh
            and (self.on_course or self.recent or self.retrieve)
        ):
            controlled = bool(
                self.data.ball.posToRobot.x > -0.06
                and abs(self.data.ball.posToRobot.y) < 0.25
                and (self.data.ball.range_ < 0.48)
                and (self.data.ballEstSpeed < 0.55)
            )
            if self.session.incomingPass_.control.observe(self.current, self.sample, controlled):
                self.session.incomingPass_.finished = True
                self.session.incomingPass_.capturedAt = self.now
                self.data.receiveClaim = True
                self.data.teamIntent.readyToken = (128 | self.session.incomingPass_.token) & 255
                return True
        return False

    def release_opening_rebound(self):
        # The first touch of a lateral opening often rolls 60–80 cm away.
        # The kick policy can line up this slow ball before the receiver can
        # claim possession. Keep observing the claim separately (no fake ACK).
        p = self.incoming
        if (not self.session.config.k1Tactics or not p.opening or not self.underway
                or self.restart or self.data.isKickingOff or self.owner != self.self_id
                or self.session.openingPass_.receiver != self.self_id
                or self.data.kickoffTaker != p.sender or not self.motion_fresh
                or not self.session.bhumanBallUsable() or not self.data.ballDetected
                or not 0. <= self.now - self.sample <= .15
                or not (self.retrieve or self.collect) or (self.rolling and not self.passed_robot)
                or not 0. < p.nearContactAt <= self.now or self.now - p.nearContactAt > 1.
                or not (p.confirmedFlight or p.lastInterceptAt > 0.)
                or self.ball_speed > .8 or self.ball_range > .85):
            return False
        rel = self.data.ball.posToRobot
        along = ((self.current.x - self.robot.x) * self.velocity.x
                 + (self.current.y - self.robot.y) * self.velocity.y)
        if (rel.x < .04 or abs(rel.y) > .30 or along < -.02
                or self.ball_range + .2 * self.ball_speed > 1.
                or self.opponent_near(self.current)):
            return False
        # Do not act on the first transient zero at impact. A measured
        # reversal or a subsequent exposure after the block is required.
        if not (p.trapSeenAt >= 0. and 0. <= self.sample - p.trapSeenAt <= .85 or
                p.lastInterceptAt > 0. and .05 <= self.sample - p.lastInterceptAt <= 1.):
            return False
        p.openingPlayAt = self.now
        self.session.openingPass_.completed = True
        return True

    def plan_contact(self):
        # The sender has already checked the exact radio endpoint and range
        # against the measured rollout. Do not move a short-restart receiver
        # farther down the ray (and away from the point used to plan the kick).
        self.target = copy_value(
            self.session.incomingPass_.target
            if self.session.incomingPass_.opening
            else pass_plan.receivePosition(self.look, self.session.incomingPass_.target, self.half, False)
        )
        if self.session.incomingPass_.opening:
            dist = team_play.distance(self.session.incomingPass_.origin, self.session.incomingPass_.target)
            if dist > 0.1:
                self.target.x += divide(
                    0.16 * (self.session.incomingPass_.target.x - self.session.incomingPass_.origin.x), dist
                )
                self.target.y += divide(
                    0.16 * (self.session.incomingPass_.target.y - self.session.incomingPass_.origin.y), dist
                )
        self.heading = pass_plan.faceBall(self.robot, self.look, self.yaw)
        self.phase = "prepare"
        self.local_arriving = bool(
            self.motion_fresh and self.rolling and (not self.passed_robot) and (not self.retrieve)
        )
        # Full speed is available for getting into position, but use a
        # conservative toe reach when choosing the actual contact point.
        self.contact = (
            self.contact_for(self.look, self.speed) if self.local_arriving else pass_plan.ReceiveContact()
        )
        self.field_time = 0.0
        if self.local_arriving and not self.contact.valid and self.data.interceptRollingBall:
            self.field_time = pass_plan.receiveFallbackTime(
                self.data.rollingInterceptTime,
                self.ball_speed,
                max(0.05, self.session.decelerationMps2),
                self.decay,
            )
        self.field_intercept = self.field_time > 0.0
        self.since_last_block = self.now - self.session.incomingPass_.lastInterceptAt
        self.remaining_block = self.session.incomingPass_.lastInterceptEta - self.since_last_block
        radialSpeed = divide(
            team_play.dot(
                self.speed, team_play.Point(self.look.x - self.robot.x, self.look.y - self.robot.y)
            ),
            max(0.05, self.ball_range),
        )
        self.finish_step = bool(
            self.underway
            and self.fresh
            and self.retain
            and (self.session.incomingPass_.lastInterceptAt > 0.0)
            and pass_plan.finishCloseReceiveStep(
                self.since_last_block,
                self.remaining_block,
                self.ball_range,
                self.ball_speed,
                self.opponent_near(self.current),
                radialSpeed,
            )
        )

    def hold_or_release(self):
        self.complete_block = bool(
            self.motion_fresh
            and self.ball_speed > 0.32
            and (not self.passed_robot)
            and (not self.retrieve)
            and (self.remaining_block >= -0.06)
            and (self.session.incomingPass_.lastInterceptAt > 0.0)
            and (self.now - self.session.incomingPass_.lastInterceptAt < 0.24)
            and (self.ball_range < 0.68)
            and (self.data.ball.posToRobot.x > -0.08)
            or self.finish_step
        )
        self.coasting_block = bool(
            self.underway
            and self.fresh
            and (self.session.incomingPass_.lastInterceptAt > 0.0)
            and pass_plan.continueReceiveBlock(
                self.age,
                self.now - self.session.incomingPass_.lastInterceptAt,
                self.remaining_block,
                self.ball_range,
                self.rolling and (not self.passed_robot) and (not self.retrieve),
                not self.motion_fresh and self.opponent_near(self.current),
            )
        )
        finishCollect = bool(
            self.underway
            and self.retain
            and self.fresh
            and (self.collect or self.retrieve)
            and (self.ball_range < 1.05)
            and (not self.opponent_near(self.current))
        )
        if self.session.config.studioTactics and self.session.studioPlay.release_collection(self, finishCollect):
            finishCollect = False
        if (
            finishCollect
            and self.owner == self.self_id
            and not self.restart
            and not self.session.incomingPass_.opening
            and self.retrieve
            and self.motion_fresh
            and self.session.incomingPass_.trapSeenAt >= 0.0
            and self.remaining_block <= 0.0
            and not self.local_arriving
        ):
            relativeVelocity = team_play.Point(
                math.cos(self.yaw) * self.speed.x + math.sin(self.yaw) * self.speed.y,
                -math.sin(self.yaw) * self.speed.x + math.cos(self.yaw) * self.speed.y,
            )
            finishCollect = not pass_plan.playableAfterTrap(
                self.now - self.session.incomingPass_.trapSeenAt, self.data.ball.posToRobot, relativeVelocity
            )
        thisKick = bool(
            self.owner == self.self_id
            and (not self.restart)
            and (not self.session.incomingPass_.opening)
            and self.fresh
            and (self.ball_range < 0.7)
            and self.data.tmImInVisualKick
        )
        interceptTime = self.field_time if self.field_intercept else self.contact.seconds
        # An arriving pass can override PlayBall. If the current kick is
        # already in the model, a delayed hint can only take over for an actual
        # imminent block or a block already in progress, not to collect/replan.
        motionOverride = bool(
            pass_plan.receiveTakesMotion(
                self.underway,
                self.local_arriving,
                self.field_intercept or self.contact.valid,
                self.complete_block
                and (not thisKick or self.remaining_block <= 0.2)
                or (self.coasting_block and (not thisKick or self.remaining_block <= 0.2)),
                finishCollect,
                thisKick,
                interceptTime,
            )
        )
        # A targeted restart can become open play while the ball is still on
        # its way. One missed exposure must not pulse VisualKick between two
        # receiver strides, especially when the ball is still beyond foot reach.
        # Reuse the last validated stance, never issue an intercept from stale
        # vision or extend its timestamp. A deflection/cancel above ends the pass.
        self.keep_stance = (
            not motionOverride
            and not self.restart
            and self.incoming.setPlay
            and self.incoming.confirmedFlight
            and self.fresh
            and self.underway
            and self.retain
            and not self.data.tmImInVisualKick
            and self.owner == self.self_id
            and self.rolling
            and not self.passed_robot
            and not self.retrieve
            and 0.15 < self.age <= 0.22
            and 0.70 < self.ball_range <= 2.0
            and self.incoming.lastInterceptAt > 0.0
            and 0.0 <= self.since_last_block < 0.10
            and self.remaining_block > 0.0
            and not self.opponent_near(self.robot)
        )
        # Preserve pass tracking and capture telemetry while the regular ball
        # skill resumes. Only local motion interception outranks PlayBall.
        if (
            self.owner == self.self_id
            and (not self.restart)
            and (not motionOverride)
            and not self.keep_stance
            and not (
                self.yield_grace
                and not self.underway
                and self.fresh
                and not self.contested
                and not self.dropped
            )
            and not self.session.incomingPass_.opening
        ):
            if self.session.incomingPass_.heldWhileActive:
                self.session.incomingPass_.heldWhileActive = False
            return True
        return False

    def position_and_reply(self):
        if self.retain:
            self.phase = "collect" if self.collect else "track"
            if self.keep_stance:
                self.target = xy(self.incoming.lastInterceptPose)
                self.heading = self.incoming.lastInterceptPose.theta
                self.phase = "keep_stance"
            elif self.field_intercept:
                self.target = xy(self.data.rollingInterceptTarget)
                self.heading = self.data.rollingInterceptTarget.theta
                self.data.receiveInterceptTime = self.field_time
                self.phase = "intercept"
            elif self.contact.valid:
                self.target = copy_value(self.contact.stance)
                self.heading = self.contact.yaw
                self.data.receiveInterceptTime = self.contact.seconds
                self.phase = "intercept"
            elif self.complete_block or self.coasting_block:
                # FieldInterceptBall stops predicting below 100 ms. Motion
                # still finishes its last sideways block instead of jumping
                # back to the support point while the ball is at our foot.
                self.target = xy(self.session.incomingPass_.lastInterceptPose)
                self.heading = self.session.incomingPass_.lastInterceptPose.theta
                self.data.receiveInterceptTime = (
                    max(0.08, self.remaining_block) if self.coasting_block else 0.12
                )
                self.phase = "block"
            elif (
                self.retrieve
                or self.collect
                or (self.local and self.data.ball.range_ < 0.75 and (self.data.ballEstSpeed < 0.6))
            ):
                next_ = copy_value(
                    team_play.advanceBall(self.look, self.speed, 0.45, self.decay)
                    if self.retrieve
                    else self.look
                )
                self.target = team_play.Point(
                    next_.x - 0.24 * math.cos(self.heading), next_.y - 0.24 * math.sin(self.heading)
                )
                self.phase = "retrieve" if self.retrieve else "collect"
            elif not self.have_ball and self.recent:
                self.target = xy(self.data.receiveTarget)
                self.heading = self.data.receiveTarget.theta
            elif self.session.incomingPass_.opening:
                predicted = team_play.advanceBall(self.look, self.speed, 0.6, self.decay)
                self.target = team_play.Point(
                    predicted.x - 0.24 * math.cos(self.heading),
                    predicted.y - 0.24 * math.sin(self.heading),
                )
            else:
                self.target = pass_plan.receiveFlightPosition(
                    self.session.incomingPass_.origin,
                    self.session.incomingPass_.target,
                    self.look,
                    self.speed,
                    self.decay,
                )
            if self.phase == "intercept":
                self.session.incomingPass_.lastInterceptAt = self.now
                self.session.incomingPass_.lastInterceptEta = self.data.receiveInterceptTime
                self.session.incomingPass_.lastInterceptPose = state_types.Pose2D(
                    self.target.x, self.target.y, self.heading
                )
            if self.owner == self.self_id and (not self.session.incomingPass_.heldWhileActive):
                self.session.incomingPass_.heldWhileActive = True
        error = team_play.angle(self.heading - self.yaw)
        self.data.receiveTarget = state_types.Pose2D(
            clamp(self.target.x, -self.half.x + 0.12, self.half.x - 0.12),
            clamp(self.target.y, -self.half.y + 0.12, self.half.y - 0.12),
            self.heading,
        )
        self.data.receiveLook = state_types.Pose2D(self.look.x, self.look.y, 0.0)
        self.data.receiveFlight = bool(self.underway)
        self.data.receiveRequested = True
        # Readiness concerns the advertised lane, not just distance to a
        # circle around its endpoint. A sideways miss of 0.6 m cannot be
        # corrected in the remaining flight of a short throw-in.
        ready = team_play.distance(self.robot, self.target) < 0.85 and abs(error) < 0.75
        # A stale pre-launch assignment may still guide a short search but
        # cannot renew an ACK. Once in flight, use the measured trajectory.
        if not self.underway and self.check_reception:
            ready = (
                ready
                and 0.0 <= self.since_report <= self.session.policy.receiver_age
                and self.session.peer_quality(self.incoming.sender - 1).pose_stable
                and not self.opponent_near(self.target)
                and pass_plan.settledReceiver(self.incoming.origin, self.target, self.robot, error)
            )
        if not self.session.incomingPass_.opening and (self.underway or ready):
            self.data.teamIntent.readyToken = self.session.incomingPass_.token
        if (
            self.session.incomingPass_.opening
            and ready
            and (not self.underway)
            and (team_play.distance(self.robot, self.target) < 0.25)
            and (abs(error) < 0.32)
        ):
            self.data.teamIntent.readyToken = self.session.incomingPass_.token

    def opponent_near(self, point):
        for o in self.data.robots:
            obstacleAge = self.session.msecsSince(o.timePoint)
            if (
                obstacleAge >= 0.0
                and obstacleAge < 400.0
                and team_colors.shirt(o.color, self.data.teamShirtColors, self.data.opponentShirtColors)
                == team_colors.Shirt_opponent
                and (team_play.distance(xy(o.posToField), point) < 0.67)
            ):
                return True
        return False

    def contact_for(self, position, velocity):
        return pass_plan.receiveContact(
            self.robot,
            self.yaw,
            position,
            velocity,
            self.decay,
            team_play.Point(self.half.x - 0.12, self.half.y - 0.12),
            False,
            pass_plan.WalkLimits(
                self.session.config.vxLimit,
                min(1.0, self.session.config.vyLimit),
                self.session.config.vthetaLimit,
            ),
        )

    def finish(self, reason):
        self.session.pass_end_reason = reason
        self.session.incomingPass_.finished = True
