"""Python implementation of active_player. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from ._runtime import copy_value, math
from . import state as _strategy
from . import ownership
from .studio_play import HANDOFF_AFTER, PRESSURED_HANDOFF_AFTER, at_goal, keeper_support
from .utils import active_player as _utils_active_player
from .utils import keeper_position as _utils_keeper_position
from .utils import pass_plan as _utils_pass_plan
from .utils import set_play as _utils_set_play
from .utils import team_play as _utils_team_play
from .utils.play_ball import team_colors


def xy(p):
    return _utils_team_play.Point(p.x, p.y)


def updateFieldIntercept(self, frame=None):
    if frame is None:
        frame = self.data.ball.timePoint.value
    # ReceivePass uses the same prediction before and after BALL_FREE.
    # The restart planner still determines who may approach or kick.
    ownRestart = (
        self.match.gc_is_sub_state_kickoff_side
        and self.data.restartKind != _utils_set_play.Kind_penalty
        and not self.match.penalty_kick_active
        and self.match.gc_game_sub_state != "STOP"
        and not self.match.ball_out
    )
    if (
        not self.bhumanBallUsable()
        or (self.data.restartKind != _utils_set_play.Kind_none and not ownRestart)
        or self.match.gc_game_state != "PLAY"
        or self.match.gc_play_stopped
    ):
        self.fieldIntercept_ = _utils_active_player.FieldIntercept()
        self.data.keeperGoalThreat = False
        self.data.interceptRollingBall = self.data.keeperGoalThreat
        self.interceptFrame_ = -1.0
        return
    if frame == self.interceptFrame_ and self.match.ball_location_known:
        return
    self.interceptFrame_ = frame
    self.data.keeperGoalThreat = False
    self.data.interceptRollingBall = self.data.keeperGoalThreat
    pitch = _utils_active_player.Field.from_pitch(self.config.fieldDimensions)
    me = _utils_active_player.Agent()
    me.position = xy(self.data.robotPoseToField)
    me.yaw = self.data.robotPoseToField.theta
    me.upright = bool(self.data.upright)
    me.keeper = bool(self.config.playerId == self.data.activeGoaliePlayerId)
    walkLimits = _utils_pass_plan.WalkLimits(
        self.config.vxLimit, self.config.vyLimit, self.config.vthetaLimit
    )
    me.ball = _utils_active_player.Ball(
        xy(self.data.ball.posToField),
        _utils_team_play.Point(self.data.ballEstVelX, self.data.ballEstVelY),
        self.strategyBallAge(),
        True,
        False,
    )
    self.fieldIntercept_ = _utils_active_player.fieldIntercept(
        me, self.decelerationMps2, pitch, self.fieldIntercept_
    )
    if me.keeper and me.upright and (me.ball.age >= 0.0) and (me.ball.age < 0.23):
        decay = self.decelerationMps2
        shot = _utils_keeper_position.ownGoalShot(
            me.ball.position,
            me.ball.velocity,
            -pitch.halfLength,
            pitch.goalHalfWidth,
            decay,
        )
        if shot.valid:
            block = _utils_keeper_position.goalBlock(
                shot,
                me.ball.position,
                me.ball.velocity,
                me.position,
                me.yaw,
                pitch.goalHalfWidth,
                self.config.fieldDimensions.goalAreaLength,
                decay,
                walkLimits,
            )
            self.data.keeperGoalThreat = True
            self.data.keeperGoalBlock = _strategy.Pose2D(
                block.pose.point.x, block.pose.point.y, block.pose.yaw
            )
            self.data.interceptRollingBall = bool(block.reachable)
            self.data.rollingInterceptTarget = copy_value(self.data.keeperGoalBlock)
            self.data.rollingInterceptTime = block.seconds
            return
    if self.fieldIntercept_.motionCrossing.valid:
        contact = _utils_pass_plan.receiveContact(
            me.position,
            me.yaw,
            me.ball.position,
            me.ball.velocity,
            self.decelerationMps2,
            _utils_team_play.Point(pitch.halfLength - 0.15, pitch.halfWidth - 0.15),
            True,
            walkLimits,
        )
        self.data.interceptRollingBall = True
        self.data.rollingInterceptTime = (
            contact.seconds
            if contact.valid
            else self.fieldIntercept_.motionCrossing.seconds
        )
        self.data.rollingInterceptTarget = copy_value(
            _strategy.Pose2D(contact.stance.x, contact.stance.y, contact.yaw)
            if contact.valid
            else _strategy.Pose2D(
                self.fieldIntercept_.motionCrossing.intercept.x
                - 0.2 * math.cos(me.yaw),
                self.fieldIntercept_.motionCrossing.intercept.y
                - 0.2 * math.sin(me.yaw),
                me.yaw,
            )
        )



def _visible_teammate_on_ball(session, ball):
    """An anonymous shirt can veto a collision, never grant a radio role."""
    for track, position, lag, shirt in session.world.observations:
        if (shirt == team_colors.Shirt_own and not track.fallen and lag <= .20
                and track.sightings >= 3 and track.confidence >= 65.
                and _utils_team_play.distance(position, ball) < .55):
            return True
    return False


def _keeper_at_ball(session, me, field):
    """A recent shirt association can veto walking into our own keeper.

    Do not grant a radio role or pass authority based on stale coordinates.
    A moving save and an immediate goal-line clearance have priority.
    """
    ball = me.ball.position
    keeper = session.data.activeGoaliePlayerId
    distance = session.data.ball.range_
    if (not 1 <= keeper <= 5 or session.data.penalty[keeper - 1] != _strategy.PENALTY_NONE
            or session.data.interceptRollingBall or me.finalPassStep or me.lastKicker
            or not session.data.ballDetected or not session.bhumanBallUsable()
            or not 0. <= me.ball.age <= .20 or math.hypot(me.ball.velocity.x, me.ball.velocity.y) >= .70
            or not .30 <= distance <= 1.05 or me.position.x < ball.x + .15
            or ball.x < -field.halfLength + .55 or not _utils_active_player.keeperArea(ball, field, True)):
        return False
    pose = session.world.teammate(keeper)
    if not pose or not pose.trusted or not 0. <= session.nowSeconds - pose.stamp <= 2.:
        return False
    for track, p, age, side in session.world.observations:
        if (track.teammate == keeper and side == team_colors.Shirt_own
                and not track.fallen and not track.expected_misses and track.sightings >= 3
                and track.confidence >= 70. and 0. <= age <= .18
                and p.x <= ball.x and _utils_team_play.distance(p, ball) < min(.38, distance - .08)):
            return True
    return False


def _studio_keeper_handoff(session, choice, agents, me, field):
    data = session.data
    if (not me or not choice.player or not data.ballDetected
            or not session.config.motionReady or not session.bhumanBallUsable()
            or data.keeperGoalThreat or data.interceptRollingBall or data.receiveActive
            or data.passDeparted or data.yieldingPassLane
            or session.incomingPass_.sender or session.openPass_.receiver):
        return 0
    ball = me.ball.position
    keeper = next((a for a in agents if a.id_ == data.activeGoaliePlayerId and a.keeper), None)
    if not keeper or not _utils_active_player.keeperArea(ball, field, True):
        return 0
    pitch = session.config.fieldDimensions
    standing = (o for o in getattr(session, "keeperRobots_", ()) if not o.fallen and not o.post)
    nearest = ownership.keeper_opponent_range(
        standing, ball.x, ball.y, data.teamShirtColors, data.opponentShirtColors
    )
    # Only accelerate a stalled transfer with a confirmed challenger. Never
    # displace an executing keeper or override an active radio claim.
    pressured = (session.studioPlay.active and not session.restartTouch_.waiting
                 and keeper_support(ball.x, ball.y, pitch) and nearest < .70
                 and not keeper.kicking and not session.finalKickStep_.active()
                 and session.studioPlay.stalled_for >= PRESSURED_HANDOFF_AFTER)
    if at_goal(ball.x, ball.y, pitch):
        if not session.studioPlay.active or choice.rollingWeight or session.restartTouch_.waiting:
            return 0
        # A near-tie in arrival times can elect both robots. Respect the
        # keeper's fresh radio claim until its release reaches the defender.
        if (keeper is not me and keeper.reportedActive and keeper.upright and not keeper.disagrees
                and 0. <= keeper.reportLag <= .50 and keeper.ball.known and keeper.ball.age <= .65
                and _utils_team_play.distance(keeper.ball.position, ball) <= .30
                and _utils_team_play.distance(keeper.position, ball) <= 1.10
                and math.hypot(me.ball.velocity.x, me.ball.velocity.y) < .45):
            for bid in choice.bids:
                if bid.first == keeper.id_:
                    choice.player, choice.selectedTime = keeper.id_, bid.second
                    return keeper.id_
        if (choice.player == keeper.id_ and (pressured or session.studioPlay.stalled_for >= HANDOFF_AFTER)
                and not session.finalKickStep_.active()):
            return ownership.keeper_handoff(choice, agents, me, session.previousBallOwner_, keeper,
                                            covering=True, stalled=True)
        return 0
    if choice.player != keeper.id_ or ball.x <= -field.halfLength + .55:
        return 0
    if pressured:
        return ownership.keeper_handoff(choice, agents, me, session.previousBallOwner_, keeper,
                                        covering=True, stalled=True)
    covering = _utils_keeper_position.coverInsteadOfChase(
        ball, keeper.position, nearest, -field.halfLength, session.config.fieldDimensions.goalAreaLength,
        keeper.kicking,
    )
    return ownership.keeper_handoff(
        choice, agents, me, session.previousBallOwner_, keeper, covering,
        allow_first_touch=(session.studioPlay.active and not session.restartTouch_.waiting
                           and (me is not keeper or not session.finalKickStep_.active())),
    )


def electActivePlayer(self, peers, strategyNow=None):
    self_id = self.config.playerId
    self.data.observeTeamBall = False
    if self.match.gc_game_state != "PLAY" or self.match.gc_play_stopped:
        self.activeRoles_.commit(0, 0)
        self.activeRoles_.handoff = _utils_active_player.HandoffConfirmation()
        self.activeRoles_.yielding = None
        return 0
    now = self.nowSeconds
    field = _utils_active_player.Field.from_pitch(self.config.fieldDimensions)
    opponentRestart = bool(
        self.data.restartKind != _utils_set_play.Kind_none
        and (not self.match.gc_is_sub_state_kickoff_side)
    )
    ordinaryPlay = bool(
        self.data.restartKind == _utils_set_play.Kind_none
        and (not self.data.isKickingOff)
        and (not self.data.isOpponentKickingOff)
        and (not self.data.isFreekickKickingOff)
    )
    regular = ordinaryPlay and not self.match.penalty_kick_active and not self.match.penalty_shootout
    outside = regular and self.match.ball_out
    deceleration = self.decelerationMps2
    age = self.strategyBallAge()
    # The motion backend requires usable vision before it can actuate.
    # Election uses the longer behavior ball memory, just as B-Human does.
    local = _utils_active_player.Ball(
        xy(self.data.ball.posToField),
        _utils_team_play.Point(self.data.ballEstVelX, self.data.ballEstVelY),
        age,
        bool(
            self.match.ball_location_known
            and not outside
            and age >= 0.0
            and (age <= _utils_active_player.lostThreshold)
            and _utils_active_player.finite(xy(self.data.ball.posToField))
        ),
        bool(self.ballVisibility_.disappeared()),
    )
    fused = _utils_active_player.Ball(
        xy(self.data.tmBall.posToField),
        xy(self.data.tmBallVelocity),
        self.data.teamBallAge,
        bool(self.match.tm_ball_pos_reliable),
        False,
    )

    def setUpright(agent, stamp):
        if agent.upright or self.lastUprightAt_[agent.id_ - 1] == 0.0:
            self.lastUprightAt_[agent.id_ - 1] = stamp
        agent.downFor = max(0.0, now - self.lastUprightAt_[agent.id_ - 1])

    agents = []
    me = None
    if self.data.tmImAlive:
        me = _utils_active_player.Agent()
        me.id_ = self_id
        me.position = xy(self.data.robotPoseToField)
        me.yaw = self.data.robotPoseToField.theta
        me.ball = local
        me.disappearedFor = age
        if self.data.restartKind == _utils_set_play.Kind_none and self.fieldIntercept_.valid:
            me.interceptReference = self.fieldIntercept_.reference
        me.keeper = bool(self.match.player_role == "goal_keeper")
        me.upright = bool(self.data.upright)
        me.wasActive = bool(
            self.activeRoles_.role(self_id)
            == _utils_active_player.RoleHistory_Role_playBall
        )
        me.wasObserver = bool(
            self.activeRoles_.role(self_id)
            == _utils_active_player.RoleHistory_Role_observe
        )
        me.reportedActive = bool(
            self.data.sentTeamLead and self.msecsSince(self.data.sendTime) < 750.0
        )
        me.kicking = bool(ordinaryPlay and self.data.tmImInVisualKick)
        adopted = self.adoptedKick
        executionClock = now
        me.finalPassStep = bool(
            self.data.sentTeamCoordination.passFinalStep
            and self.msecsSince(self.data.sendTime) < 520.0
            and (self.data.restartKind == _utils_set_play.Kind_none)
            and (self.openPass_.executionUntil > executionClock)
            and (self.openPass_.token == self.data.sentTeamIntent.token)
            and (self.openPass_.receiver == self.data.sentTeamIntent.offerTo)
            and (adopted.token == self.data.sentTeamIntent.token)
            and (not _utils_team_play.inFlight(self.data.sentTeamIntent))
            and (age >= 0.0)
            and (age < 0.22)
            and (self.data.ball.range_ < 0.74)
            and (self.data.ballEstSpeed < 0.65)
        )
        me.releasing = _utils_team_play.inFlight(self.data.sentTeamIntent) and self.msecsSince(self.data.sendTime) < 750.
        me.lastKicker = bool(self.restartTouch_.waiting)
        setUpright(me, now)
        agents.append(me)
    for i in peers:
        mate = self.data.tmStatus[i]
        # A teammate may still be in SET when only we heard the whistle.
        # Its pose and ball observations remain useful, but arrival time
        # cannot give it possession until it reports permission to move.
        if mate.waitingForKickoff:
            continue
        quality = self.peer_quality(i)
        lag = quality.age
        if (
            lag < 0.0
            or lag >= 5.0
            or (not mate.coordination.poseValid)
            or (
                mate.modernRadio
                and not quality.election
            )
        ):
            continue
        a = _utils_active_player.Agent()
        a.id_ = i + 1
        a.position = xy(mate.robotPoseToField)
        a.yaw = mate.robotPoseToField.theta
        # As in StrategyBehaviorControl, compare bids at a common time.
        # The world model caps projection at 0.5 s; don't refresh the report.
        if self.config.coordinateClaims and ordinaryPlay and lag <= self.policy.claim_age:
            estimate = self.world.teammate(a.id_)
            if estimate and estimate.trusted:
                a.position = xy(estimate)
                a.vx, a.vy = estimate.vx, estimate.vy
        a.ball = _utils_active_player.Ball(
            xy(mate.ballPosToField),
            xy(mate.ballVelocity),
            mate.ballAge + lag,
            self.world.accepts_report_ball(mate),
            bool(
                mate.coordination.ballDisappeared
                if mate.modernRadio
                else not mate.ballDetected
                and mate.ballAge > 0.25
            ),
        )
        # Native B-Human checks vision relative to the sender's frame.
        # The separate elapsed age is still used for hard expiration and
        # close-ball protection, so stale data cannot grant a fresh claim.
        a.ageAtReport = mate.ballAge
        a.reportLag = lag
        a.disappearedFor = a.ball.age
        a.keeper = bool(
            a.id_ == self.data.activeGoaliePlayerId
            if self.data.activeGoaliePlayerId > 0
            else mate.role == "goal_keeper"
        )
        a.upright = quality.upright
        self.activeRoles_.accept(
            a.id_,
            mate.timeLastCom.nanoseconds(),
            (
                _utils_active_player.RoleHistory_Role_playBall
                if mate.isLead
                else (
                    _utils_active_player.RoleHistory_Role_observe
                    if _utils_team_play.observingBall(mate.intent)
                    else _utils_active_player.RoleHistory_Role_position
                )
            ),
        )
        a.wasActive = bool(
            self.activeRoles_.role(a.id_)
            == _utils_active_player.RoleHistory_Role_playBall
        )
        a.wasObserver = bool(
            self.activeRoles_.role(a.id_)
            == _utils_active_player.RoleHistory_Role_observe
        )
        a.reportedActive = bool(mate.isLead)
        # On the handoff tick motion can still be executing the previous
        # command. The packet's explicit release supersedes that feedback
        # even if it is the only packet we get for the next second.
        a.kicking = bool(ordinaryPlay and mate.isInVisualKick
                         and (a.reportedActive or not self.config.k1Tactics))
        a.finalPassStep = bool(
            self.data.restartKind == _utils_set_play.Kind_none
            and lag <= 0.52
            and mate.coordination.passFinalStep
            and mate.coordination.passArmed
            and mate.intent.offerTo
            and (not _utils_team_play.inFlight(mate.intent))
            and (a.ball.age < 0.27)
            and (_utils_team_play.distance(a.position, a.ball.position) < 0.74)
            and (math.hypot(a.ball.velocity.x, a.ball.velocity.y) < 0.65)
        )
        a.releasing = _utils_team_play.inFlight(mate.intent) and lag < .75
        a.lastKicker = bool(_utils_team_play.restartYield(mate.intent))
        self.activeBallAgreement_[i].accept(
            mate.timeLastCom.nanoseconds(),
            now,
            local,
            a.ball,
            lag,
            xy(self.data.robotPoseToField),
            a.position,
            deceleration,
        )
        a.disagrees = bool(self.activeBallAgreement_[i].different)
        a.disagreementFor = (
            max(0.0, now - self.activeBallAgreement_[i].since) if a.disagrees else 0.0
        )
        setUpright(a, now - lag)
        agents.append(a)
    choice = _utils_active_player.elect(
        agents, self_id, fused, field, deceleration, opponentRestart, ordinaryPlay,
        physical=self.config.k1Tactics and regular,
    )
    if strategyNow is None:
        strategyNow = now
    raw_owner = choice.player
    handoff = (regular and not outside and self.config.studioTactics and self.config.coordinateClaims
               and _studio_keeper_handoff(self, choice, agents, me, field))
    contact = handoff or (
        ordinaryPlay and self.config.k1Tactics and self.config.coordinateClaims
        and not self.data.interceptRollingBall
        and ownership.contact_owner(choice, agents, me, self.previousBallOwner_,
                                    self.bhumanBallUsable() and self.config.motionReady)
    )
    if outside:
        # Keep a valid peer's bid. Never re-elect ourselves as observer
        # or let previous-role hysteresis restore the last infield claim.
        choice.observer = 0
        self.activeRoles_.handoff = _utils_active_player.HandoffConfirmation()
        self.owner_reason = "out_of_play"
    elif contact:
        self.activeRoles_.handoff = _utils_active_player.HandoffConfirmation()
        self.owner_reason = "keeper_handoff" if handoff else "foot_control"
        if handoff and handoff == self.data.activeGoaliePlayerId:
            self.owner_reason = "keeper_claim"
    else:
        self.activeRoles_.handoff.retain(
            choice, self.previousBallOwner_, agents, ordinaryPlay, strategyNow,
            challenger=me if self.config.k1Tactics else None,
        )
        self.owner_reason = "incumbent" if choice.player != raw_owner else "arrival_time"
    if (not contact and ordinaryPlay and self.config.coordinateClaims and me and not me.keeper
            and local.known and not local.disappeared and age <= .23
            and math.hypot(local.velocity.x, local.velocity.y) < 1.25):
        if any(a is not me and (a.vx or a.vy) for a in agents):
            me.vx, me.vy = self.world.self_velocity()
        before = choice.player
        retain = (regular and self.config.k1Tactics and self.config.motionReady
                  and not self.data.interceptRollingBall and not self.data.receiveActive
                  and not self.incomingPass_.sender and self.bhumanBallUsable())
        _utils_active_player.resolve_claims(
            choice, agents, me, deceleration, self.policy.claim_age,
            previous=self.previousBallOwner_ if retain else 0,
        )
        if choice.player != before:
            self.owner_reason = "close_claim"
        if (choice.player == self_id and not me.kicking and not choice.rollingWeight
                and 0. <= now - self.world.rejoined_at < .45
                and any(a is not me and a.reportedActive and a.upright and not a.lastKicker
                        and not a.keeper and 0. <= a.reportLag <= min(.50, self.policy.claim_age)
                        and self.peer_quality(a.id_ - 1).election
                        and not a.ball.known and not a.ball.disappeared
                        and _utils_team_play.distance(a.position, local.position) < .85
                        for a in agents)):
            # On camera/fall recovery the old team ball is deliberately gone.
            # Give a fresh, identified player at our *new local ball* one
            # heartbeat to report again. Do not import a pre-recovery bid.
            choice.player = 0
            self.owner_reason = "rejoin_yield"
        if (choice.player == self_id and self.data.ball.range_ > 1.05
                and _visible_teammate_on_ball(self, local.position)):
            # With no trustworthy peer ID, leave room without fabricating
            # a taker, a pass acknowledgement, or a new ball observation.
            choice.player = 0
            self.owner_reason = "visible_teammate"
    if (not handoff and ordinaryPlay and self.config.k1Tactics and self.config.coordinateClaims
            and choice.player == self_id and me and not me.keeper and _keeper_at_ball(self, me, field)):
        choice.player = 0
        self.owner_reason = "keeper_at_ball"
    if (regular and self.config.k1Tactics and self.config.coordinateClaims
            and me and not me.keeper and me.upright and not me.lastKicker and not me.releasing
            and not me.finalPassStep and not self.data.receiveActive and not self.incomingPass_.sender
            and not self.data.interceptRollingBall and not choice.rollingWeight
            and self.config.motionReady and self.bhumanBallUsable() and local.known
            and not local.disappeared and 0. <= age <= .23 and local.position.x > -field.halfLength + field.penaltyLength
            and math.hypot(local.velocity.x, local.velocity.y) < 1.25):
        reason = _utils_active_player.approach_priority(
            self, choice, agents, me, deceleration, contact)
        if reason:
            self.owner_reason = reason
    else:
        self.activeRoles_.yielding = None
    if (
        self.data.isKickingOff
        and self.data.kickoffTaker > 0
        and (self.data.penalty[self.data.kickoffTaker - 1] == _strategy.PENALTY_NONE)
    ):
        choice.player = self.data.kickoffTaker
        self.owner_reason = "kickoff"
    if me is not None:
        self.ownership_phase = ownership.phase(me, self.data.ball.range_, choice.player == self_id).value
    self.last_election = (raw_owner, choice.player, choice.contest, choice.bids)
    self.activeRoles_.commit(choice.player, choice.observer)
    self.data.observeTeamBall = bool(
        choice.observer == self_id
        and self.data.restartKind == _utils_set_play.Kind_none
        and (not self.data.isKickingOff)
    )
    self.data.tmMyCost = choice.myTime
    self.data.tmMyCostRank = choice.myRank
    self.data.tmMyStrikerCostRank = choice.myFieldRank
    return choice.player
