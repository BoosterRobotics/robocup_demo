"""Team tactics: referee phases, restrictions, kickoff and open-play dispatch. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from . import state as state_types
from ._runtime import copy_value, math, resize
from .opening import updateOpeningPass as updateOpeningPass
from .positioning import position_team
from .shared_ball import point
from .shared_ball import updateSharedBall as updateSharedBall
from .utils import bhuman_play_ball, opening_pass, pass_plan, restart_touch, set_play, team_play, team_world
from .utils.play_ball import contact_step as play_contact_step


def setupLineup(self):
    ids = []
    lineup = []
    for number in range(1, self.config.numOfPlayers + 1):
        if (
            number == self.data.activeGoaliePlayerId
            or self.data.penalty[number - 1] != state_types.PENALTY_NONE
        ):
            continue
        ids.append(number)
        if number == self.config.playerId:
            pose = (
                self.data.sentTeamPose
                if self.data.sentTeamCoordination.poseValid and self.msecsSince(self.data.sendTime) < 4000.0
                else self.data.robotPoseToField
            )
        else:
            mate = self.data.tmStatus[number - 1]
            if not (mate.isAlive and self.teamReportAge(mate) < 2.5):
                continue
            pose = mate.robotPoseToField
        lineup.append(team_play.Player(number, point(pose), -1, pose.theta))
    return ids, lineup


def updateTeamTactics(self, owner, peers):
    return TeamPlan(self, owner, peers).run()


class TeamPlan:
    """One decision tick. Only the session owns persistent behavior state."""

    def __init__(self, session, owner, peers):
        self.session = session
        self.data = session.data
        self.owner = owner
        self.peers = peers

    def run(self):
        if self.begin():
            return
        self.kickoff_formation()
        if self.apply_game_state():
            return
        self.check_touch()
        self.search_or_support()

    def begin(self):
        self.data.passReady = False
        self.data.receiveActive = False
        self.data.supportTargetValid = False
        self.data.supportWalk = False
        self.data.yieldingPassLane = False
        self.data.passDeparted = False
        self.data.openingPassReady = False
        self.data.openingPassHolding = False
        self.data.searchPlayer = 0
        self.data.penaltyTaker = 0
        self.data.teamOutletSide = 0
        self.session.match.penalty_taker_allowed = True
        if (
            not self.data.tmImLead
            or self.owner != self.session.config.playerId
            or self.session.match.gc_game_state != "PLAY"
            or (self.session.match.gc_game_sub_state_type != "NONE")
            or self.session.match.gc_play_stopped
            or self.session.match.ball_out
            or (not self.session.bhumanBallUsable())
            or self.data.receiveRequested
            or self.data.isKickingOff
            or self.data.isOpponentKickingOff
            or self.data.isFreekickKickingOff
            or (not self.data.upright)
        ):
            self.session.finalKickStep_ = play_contact_step.ContactStep()
        self.session.match.team_receive_active = False
        self.session.match.team_restart_receive = False
        self.session.match.team_restart_look_known = False
        self.self_id = self.session.config.playerId
        self.data.teamIntent.capability = team_play.protocol
        self.upright = bool(self.data.upright)
        self.old_slot = team_play.slot(self.data.teamIntent)
        self.data.teamCoordination.passFinalStep = False
        self.data.teamCoordination.passArmed = self.data.teamCoordination.passFinalStep
        self.data.teamCoordination.passOriginValid = self.data.teamCoordination.passArmed
        self.data.kickoffBallTargetValid = False
        if not self.data.isKickingOff:
            self.session.kickoffAimValid_ = False
        self.data.teamIntent.tactic = team_play.status(
            self.session.teamTactic_.proposal, self.old_slot, self.upright
        )
        self.session.updateSetPlay(self.peers)
        self.session.match.team_restart_active = bool(self.data.restartPlan)
        self.session.match.team_restart_kick = bool(self.data.restartKick)
        self.session.match.team_restart_look_known = bool(self.data.restartLookValid)
        self.session.match.team_restart_receive = bool(self.data.restartReceiving)
        if self.data.restartPlan:
            self.session.canceledPass_ = state_types.OpenPassTelemetry()
            self.session.positionRole_.reset()
            self.session.finalKickStep_ = play_contact_step.ContactStep()
            self.session.openPass_ = state_types.OpenPassTelemetry()
            self.session.playBall_ = bhuman_play_ball.PlayBall()
            self.session.duelActive_ = False
            self.data.shotTargetValid = False
            return True
        self.session.restartPositionRole_.reset()
        return False

    def kickoff_formation(self):
        state = self.session.match.gc_game_state
        self.playing = bool(state == "PLAY" and (not self.session.match.gc_play_stopped))
        self.penalty = bool(self.session.match.penalty_kick_active)
        if not self.playing or self.penalty:
            self.session.restartTouch_ = restart_touch.Guard()
        kickoffSetup = bool(
            (state == "READY" or state == "SET")
            and (not self.penalty)
            and (self.session.match.gc_game_sub_state_type == "NONE")
            and (self.session.match.gc_set_play == 0)
        )
        if kickoffSetup and self.data.tmImAlive and (state == "READY" or not self.data.kickoffTargetValid):
            own = bool(self.session.match.gc_is_kickoff_side)
            area = (
                -self.session.config.fieldDimensions.length * 0.5
                + self.session.config.fieldDimensions.penaltyAreaLength
            )
            slots = copy_value(
                [
                    team_play.Point(-0.5, 0.0),
                    team_play.Point(-0.5, self.session.config.fieldDimensions.penaltyAreaWidth * 0.5),
                    team_play.Point(
                        -2.0 * self.session.config.fieldDimensions.circleRadius,
                        -self.session.config.fieldDimensions.circleRadius,
                    ),
                    team_play.Point(area, 0.35),
                ]
                if own
                else [
                    team_play.Point(-self.session.config.fieldDimensions.circleRadius - 0.4, 0.0),
                    team_play.Point(
                        -self.session.config.fieldDimensions.length * 0.25,
                        self.session.config.fieldDimensions.width * 0.25,
                    ),
                    team_play.Point(
                        -self.session.config.fieldDimensions.length * 0.25,
                        -self.session.config.fieldDimensions.width * 0.25,
                    ),
                    team_play.Point(area, 0.35),
                ]
            )
            ids, lineup = setupLineup(self.session)
            opening = bool(
                self.session.openingKickoff_.preparing(own)
                and len(ids) >= 2
                and self.session.config.enableCom
                and self.session.config.usesBHuman
            )
            if len(ids) <= len(slots):
                resize(slots, len(ids), team_play.Point())
                if opening:
                    assigned = opening_pass.assignSlots(ids)
                elif len(lineup) == len(ids):
                    assigned = team_play.assign(lineup, slots)
                else:
                    assigned = []
                self.data.kickoffTaker = 0
                self.data.openingPassTakerPose = False
                self.session.openingPass_.receiver = 0
                self.data.kickoffTargetValid = False
                i = 0
                while i < len(ids):
                    slot = int(i) if not assigned else assigned[i]
                    if slot == 0:
                        self.data.kickoffTaker = ids[i]
                    if opening and slot == 1:
                        self.session.openingPass_.receiver = ids[i]
                        self.session.openingPass_.nominal = copy_value(slots[slot])
                    if ids[i] == self.self_id:
                        p = copy_value(
                            team_play.Point(-0.27, -0.52) if opening and slot == 0 else slots[slot]
                        )
                        self.data.kickoffTarget = state_types.Pose2D(p.x, p.y, math.atan2(-p.y, -p.x))
                        self.data.kickoffTargetValid = True
                        self.data.openingPassTakerPose = bool(opening and slot == 0)
                    i += 1
                if self.self_id == self.data.activeGoaliePlayerId:
                    self.data.kickoffTarget = state_types.Pose2D(
                        -self.session.config.fieldDimensions.length * 0.5
                        + self.session.config.fieldDimensions.goalAreaLength
                        - 0.15,
                        0.0,
                        0.0,
                    )
                    self.data.kickoffTargetValid = True
        elif (
            not self.data.isKickingOff
            and (not self.data.isOpponentKickingOff)
            and (not (self.session.openingKickoff_.playing() and self.session.openingPass_.receiver))
        ):
            self.data.kickoffTaker = 0
            self.data.kickoffTargetValid = False
            self.data.openingPassTakerPose = False

    def apply_game_state(self):
        if self.penalty:
            if self.session.match.penalty_shootout:
                self.data.penaltyTaker = self.owner if self.session.match.gc_is_kickoff_side else 0
            else:
                self.data.penaltyTaker = next(
                    (
                        number
                        for number in range(1, self.session.config.numOfPlayers + 1)
                        if number != self.data.activeGoaliePlayerId
                        and self.data.penalty[number - 1] == state_types.PENALTY_NONE
                    ),
                    0,
                )
            self.session.match.penalty_taker_allowed = bool(self.data.penaltyTaker == self.self_id)
        if not self.playing or self.penalty or (not self.data.tmImAlive) or (not self.upright):
            self.session.cornerSecondBall_ = set_play.CornerSecondBall()
            self.session.canceledPass_ = state_types.OpenPassTelemetry()
            self.session.positionRole_.reset()
            self.session.finalKickStep_ = play_contact_step.ContactStep()
            self.data.shotTargetValid = False
            self.data.teamIntent.offerTo = 0
            self.session.openPass_ = state_types.OpenPassTelemetry()
            self.session.playBall_ = bhuman_play_ball.PlayBall()
            self.session.duelActive_ = False
            self.session.restartPassUntil_ = 0.0
            return True
        if self.session.updateOpeningPass(self.owner, self.peers, self.playing, self.upright):
            self.session.cornerSecondBall_ = set_play.CornerSecondBall()
            self.session.canceledPass_ = state_types.OpenPassTelemetry()
            self.session.positionRole_.reset()
            self.session.finalKickStep_ = play_contact_step.ContactStep()
            self.session.openPass_ = state_types.OpenPassTelemetry()
            self.session.playBall_ = bhuman_play_ball.PlayBall()
            self.session.duelActive_ = False
            return True
        return False

    def check_touch(self):
        self.ball_known = bool(
            self.session.match.ball_location_known or self.session.match.tm_ball_pos_reliable
        )
        self.ball = copy_value(
            self.data.ball.posToField
            if self.session.match.ball_location_known
            else self.data.tmBall.posToField
        )
        sharedKnown = bool(self.session.match.tm_ball_pos_reliable)
        self.shared_ball = copy_value(point(self.data.tmBall.posToField) if sharedKnown else point(self.ball))
        self.open = bool(
            self.session.match.gc_game_sub_state_type == "NONE"
            and (not self.data.isKickingOff)
            and (not self.data.isOpponentKickingOff)
            and (not self.data.isFreekickKickingOff)
        )
        if self.open and self.session.restartTouch_.waiting:
            seen = self.session.flightObservation()
            age = self.session.strategyBallAge()
            if (
                self.data.ballDetected
                and age >= 0.0
                and (age < 0.25)
                and (not self.session.ballVisibility_.disappeared())
            ):
                other = float("inf")

                def near(p):
                    return min(
                        team_play.distance(p, seen.position),
                        (
                            team_play.distance(p, self.session.restartTouch_.previous.ball)
                            if self.session.restartTouch_.previous.stamp >= 0.0
                            else float("inf")
                        ),
                    )

                for robot in self.data.robots:
                    lag = self.session.msecsSince(robot.timePoint)
                    if lag >= 0.0 and lag < 250.0:
                        other = min(other, near(point(robot.posToField)))
                for i in self.peers:
                    lag = self.session.teamReportAge(self.data.tmStatus[i])
                    if (
                        self.data.tmStatus[i].trustedSourceTime
                        and self.data.tmStatus[i].coordination.poseValid
                        and (lag >= 0.0)
                        and (lag < 0.3)
                    ):
                        other = min(other, near(point(self.data.tmStatus[i].robotPoseToField)))
                self.session.restartTouch_.observe(
                    restart_touch.Guard_Frame(
                        seen.stamp, copy_value(seen.position), copy_value(seen.velocity)
                    ),
                    point(self.data.robotPoseToField),
                    other,
                )
            else:
                self.session.restartTouch_.forgetVision()
            if self.session.restartTouch_.waiting:
                self.data.passDeparted = True
                self.data.interceptRollingBall = False
                # election ran before updateSetPlay armed the guard on BALL_FREE
                self.data.keeperGoalThreat = False
                self.data.teamIntent.readyToken = 128
        # existing restart-yield flag, even for receiver-less kicks
        if self.open and (not self.session.restartTouch_.waiting) and self.data.receiveRequested:
            self.data.receiveActive = True
            self.session.match.team_receive_active = True

    def search_or_support(self):
        trackingBall = bool(self.ball_known and team_world.finite(point(self.ball)))
        if not trackingBall:

            def eligible(id_):
                return (
                    id_ > 0
                    and id_ <= self.session.config.numOfPlayers
                    and (id_ != self.data.activeGoaliePlayerId)
                    and (self.data.penalty[id_ - 1] == state_types.PENALTY_NONE)
                    and (
                        id_ == self.self_id
                        or (
                            id_ - 1 in self.peers
                            and 0.0 <= self.session.teamReportAge(self.data.tmStatus[id_ - 1]) < 3.6
                            and (
                                not self.data.tmStatus[id_ - 1].modernRadio
                                or (
                                    self.data.tmStatus[id_ - 1].trustedSourceTime
                                    and team_play.upright(self.data.tmStatus[id_ - 1].intent)
                                )
                            )
                        )
                    )
                )

            for i in self.peers:
                if (
                    eligible(i + 1)
                    and self.data.tmStatus[i].isLead
                    and (not self.data.searchPlayer or i + 1 < self.data.searchPlayer)
                ):
                    self.data.searchPlayer = i + 1
            if (
                eligible(self.self_id)
                and self.data.sentTeamLead
                and (self.session.msecsSince(self.data.sendTime) < 5000.0)
                and (not self.data.searchPlayer or self.self_id < self.data.searchPlayer)
            ):
                self.data.searchPlayer = self.self_id
            # A GC roster reserves formation slots, but an unheard shirt cannot
            # look for a lost ball. Elect only from actual, recent radio reports.
            if not self.data.searchPlayer:
                candidates = [self.self_id] + [i + 1 for i in self.peers]
                self.data.searchPlayer = min((n for n in candidates if eligible(n)), default=0)
            self.ball = state_types.Point()
        if not self.open:
            self.session.cornerSecondBall_ = set_play.CornerSecondBall()
            self.session.canceledPass_ = state_types.OpenPassTelemetry()
            self.session.positionRole_.reset()
            if self.data.isKickingOff and self.owner == self.self_id:
                if not self.session.kickoffAimValid_:
                    blockers = []
                    for robot in self.data.robots:
                        p = point(robot.posToField)
                        if self.session.msecsSince(robot.timePoint) < 450.0 and p.x > 0.4:
                            blockers.append(copy_value(p))
                    self.session.kickoffAim_ = pass_plan.kickoffTarget(
                        team_play.Point(
                            self.session.config.fieldDimensions.length * 0.5,
                            self.session.config.fieldDimensions.width * 0.5,
                        ),
                        blockers,
                    )
                    self.session.kickoffAimValid_ = True
                self.data.kickoffBallTarget = state_types.Pose2D(
                    self.session.kickoffAim_.x, self.session.kickoffAim_.y, 0.0
                )
                self.data.kickoffBallTargetValid = True
            self.data.shotTargetValid = False
            self.data.teamIntent.offerTo = 0
            self.session.finalKickStep_ = play_contact_step.ContactStep()
            self.session.openPass_ = state_types.OpenPassTelemetry()
            self.session.playBall_ = bhuman_play_ball.PlayBall()
            self.session.duelActive_ = False
            self.session.restartPassUntil_ = 0.0
            # Referee assigns the restart owner/type. Vote only on its outlet
            # side, then hold non-takers apart while the active player takes it.
            ourRestart = bool(
                self.session.match.gc_is_sub_state_kickoff_side
                and (
                    self.data.isFreekickKickingOff or self.session.match.gc_game_sub_state_type == "FREE_KICK"
                )
            )
            if ourRestart:
                proposal = 4 if self.ball.y >= 0.0 else 5
                self.data.teamIntent.tactic = team_play.status(proposal, self.old_slot, self.upright)
                right = proposal == 4
                left = proposal == 5
                for i in self.peers:
                    if (
                        not team_play.supported(self.data.tmStatus[i].intent)
                        or self.session.teamReportAge(self.data.tmStatus[i]) * 1000.0 > 3000.0
                    ):
                        continue
                    right += team_play.tactic(self.data.tmStatus[i].intent) == 4
                    left += team_play.tactic(self.data.tmStatus[i].intent) == 5
                self.data.teamOutletSide = -1 if right >= left else 1
            return True
        position_team(self.session, self.owner, self.peers, self.ball, self.shared_ball, trackingBall)
        return False
