"""Assign field roles, avoid live pass lanes and support the current owner. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from . import state as state_types
from . import studio_support
from ._runtime import copy_value
from .play_ball import play_ball
from .shared_ball import point
from .utils import formation, pass_plan, set_play, team_play, team_radio, team_world
from .utils.play_ball import contact_step as play_contact_step
from .utils.play_ball import passing
from .utils.play_ball import types as play_types


def position_team(self, owner, peers, ball, sharedBall, trackingBall):
    return FormationPlan(self, owner, peers, ball, sharedBall, trackingBall).run()


class FormationPlan:
    """One decision tick. Only the session owns persistent behavior state."""

    def __init__(self, session, owner, peers, ball, sharedBall, trackingBall):
        self.session = session
        self.data = session.data
        self.owner = owner
        self.peers = peers
        self.ball = ball
        self.shared_ball = sharedBall
        self.tracking_ball = trackingBall
        self.defender_limit = None

    def run(self):
        self.propose()
        self.select_template()
        self.place_players()
        self.collect_receivers()
        self.assign_positions()
        self.find_live_pass()
        if self.session.config.studioTactics and self.session.studioPlay.active:
            self.session.studioPlay.runners = studio_support.candidates(self)
        self.support()
        self.play()

    def propose(self):
        self.now, self.self_id = self.session.nowSeconds, self.session.config.playerId
        self.upright = bool(self.data.upright)
        self.shared_known = self.session.match.tm_ball_pos_reliable
        self.published = bool(
            self.data.sendTime.nanoseconds() > 0
            and self.session.msecsSince(self.data.sendTime) < 5000.0
            and self.data.sentTeamCoordination.poseValid
            and team_play.supported(self.data.sentTeamIntent)
        )
        self.my_shared_pose = copy_value(
            self.data.sentTeamPose if self.published else self.data.robotPoseToField
        )

        self.roster = [
            number for number in range(1, self.session.config.numOfPlayers + 1) if self.rostered(number)
        ]
        self.field_players = len(self.roster)
        self.proposal = self.session.teamTactic_.update(
            self.field_players,
            self.tracking_ball,
            self.shared_ball.x,
            self.session.config.fieldDimensions.length * 0.5,
            self.now,
            studio=self.session.config.studioTactics,
        )
        self.tactics = team_world.Vote(4)

        self.add_tactic(
            self.self_id,
            team_play.tactic(self.data.sentTeamIntent) if self.published else self.proposal,
        )
        for i in self.peers:
            if self.usable(i):
                self.add_tactic(i + 1, team_play.tactic(self.data.tmStatus[i].intent))
        self.tactic = self.tactics.winner(1)
        self.data.teamIntent.tactic = team_play.status(self.proposal, -1, self.upright)
        self.players = []

    def select_template(self):
        self.own_area = (
            -self.session.config.fieldDimensions.length * 0.5
            + self.session.config.fieldDimensions.penaltyAreaLength
        )
        forward = self.session.config.fieldDimensions.length * 0.25
        self.slots = []
        if self.tactic == 1:
            self.slots = [
                formation.Slot(
                    team_play.Point(
                        self.own_area + self.session.config.fieldDimensions.circleRadius,
                        -self.session.config.fieldDimensions.goalWidth * 0.5,
                    ),
                    formation.Role_defender,
                    1,
                ),
                formation.Slot(team_play.Point(forward, 0.0), formation.Role_forward, 2),
                formation.Slot(
                    team_play.Point(self.own_area, self.session.config.fieldDimensions.goalWidth * 0.5),
                    formation.Role_defender,
                    3,
                ),
                formation.Slot(
                    team_play.Point(-self.session.config.fieldDimensions.circleRadius, 0.0),
                    formation.Role_midfielder,
                    4,
                ),
            ]
        if self.tactic == 2:
            self.slots = [
                formation.Slot(
                    team_play.Point(self.own_area + self.session.config.fieldDimensions.circleRadius, 0.35),
                    formation.Role_defender,
                    1,
                ),
                formation.Slot(team_play.Point(forward, 0.0), formation.Role_forward, 2),
                formation.Slot(team_play.Point(0.0, 1.0), formation.Role_midfielder, 3),
                formation.Slot(
                    team_play.Point(-self.session.config.fieldDimensions.circleRadius, -1.0),
                    formation.Role_midfielder,
                    3,
                ),
            ]
        if self.tactic == 3:
            self.slots = [
                formation.Slot(
                    team_play.Point(
                        self.own_area + self.session.config.fieldDimensions.circleRadius,
                        -self.session.config.fieldDimensions.goalWidth * 0.5,
                    ),
                    formation.Role_defender,
                    1,
                ),
                formation.Slot(
                    team_play.Point(forward, self.session.config.fieldDimensions.width * 0.24),
                    formation.Role_forward,
                    2,
                ),
                formation.Slot(team_play.Point(0.0, 0.0), formation.Role_midfielder, 3),
                formation.Slot(
                    team_play.Point(forward, -self.session.config.fieldDimensions.width * 0.24),
                    formation.Role_forward,
                    4,
                ),
            ]

    def place_players(self):
        # An unheard shirt number still owns a nominal home. Without this,
        # every disconnected player independently selects the first defender.
        for i, id_ in enumerate(self.roster[: len(self.slots)]):
            if id_ == self.self_id and self.published:
                self.add_player(
                    id_,
                    self.my_shared_pose,
                    self.data.sentTeamIntent,
                    self.data.sentTeamCoordination,
                )
            elif id_ != self.self_id and self.usable(id_ - 1) and self.data.tmStatus[id_ - 1].isAlive:
                self.add_player(
                    id_,
                    self.data.tmStatus[id_ - 1].robotPoseToField,
                    self.data.tmStatus[id_ - 1].intent,
                    self.data.tmStatus[id_ - 1].coordination,
                )
            else:
                self.players.append(team_play.Player(id_, point(self.slots[i].home), i, 0.0))

    def collect_receivers(self):
        # One world model for the pass rating and the kick. Associate tracked
        # visual robots with the radio identities so a teammate is not also
        # inserted as an opponent. A visual correction never renews an ACK.
        self.mates = []
        if self.session.config.enableCom:
            for i in self.peers:
                estimate = self.session.world.teammate(i + 1)
                if estimate is not None:
                    self.mates.append(
                        play_types.Mate(
                            i + 1,
                            point(estimate),
                            i + 1 == self.data.activeGoaliePlayerId,
                            # Keep the body in the scene and formation, but
                            # do not pass to a player still waiting in SET.
                            self.usable(i) and not self.data.tmStatus[i].waitingForKickoff,
                            self.session.world.lead(i + 1),
                        )
                    )
        self.opponents, self.unassigned_teammates = self.session.world.groups[:2]
        self.shot_blockers = list(self.opponents)
        # A prone player still blocks a shot but cannot pursue a pass.
        self.shot_blockers.extend(p for track, p, age, _ in self.session.world.observations
                                  if track.fallen and age <= 2.)
        for mate in self.mates:
            if self.session.teamReportAge(self.data.tmStatus[mate.id_ - 1]) * 1000.0 < 2300.0:
                self.shot_blockers.append(copy_value(mate.position))
        self.half_field = team_play.Point(
            self.session.config.fieldDimensions.length * 0.5,
            self.session.config.fieldDimensions.width * 0.5,
        )

    def assign_positions(self):
        natural = formation.assign(self.players, self.slots)
        # Vote on reflection of the same tactic using published proposals. A
        # previous slot only earns a retention bonus in its original mirror.
        mirrors = team_world.Vote(2)
        if self.published and self.data.sentTeamCoordination.assignedTactic == self.tactic:
            mirrors.add(self.self_id, self.data.sentTeamCoordination.mirror)
        for i in self.peers:
            if (
                self.usable(i)
                and self.data.tmStatus[i].modernRadio
                and (self.data.tmStatus[i].coordination.assignedTactic == self.tactic)
            ):
                mirrors.add(i + 1, self.data.tmStatus[i].coordination.mirror)
        mirror = bool(mirrors.winner(natural.mirrored) != 0)
        reuse = mirror == natural.mirrored
        for p in self.players:
            prior = (
                self.data.sentTeamCoordination
                if p.id_ == self.self_id
                else self.data.tmStatus[p.id_ - 1].coordination
            )
            if prior.assignedMirror != mirror and p.previous != -1:
                p.previous = -1
                reuse = False
        self.assignment = natural if reuse else formation.assign(self.players, self.slots, mirror)
        # Propose a new reflection only when its longest trip is clearly shorter.
        self.data.teamCoordination.mirror = bool(mirror)
        if (
            natural.costs
            and (not not self.assignment.costs)
            and (natural.mirrored != mirror)
            and (natural.costs[0] + 0.9 < self.assignment.costs[0])
        ):
            self.data.teamCoordination.mirror = bool(natural.mirrored)
        self.data.teamCoordination.assignedTactic = self.tactic
        self.data.teamCoordination.assignedMirror = bool(mirror)
        self.teammate_poses = []
        for mate in self.mates:
            if self.session.teamReportAge(self.data.tmStatus[mate.id_ - 1]) * 1000.0 < 3500.0:
                self.teammate_poses.append(copy_value(mate.position))
        for p in self.unassigned_teammates:
            # Keep visible teammates as obstacles even when not heard, without
            # betting a pass on a robot we can't address.
            self.mates.append(play_types.Mate(0, copy_value(p), False, False))
            self.teammate_poses.append(copy_value(p))
            self.shot_blockers.append(copy_value(p))

    def find_live_pass(self):
        # B-Human InterceptBallInformationProvider: honor a forward live pass
        # to a teammate even if the active-role vote changed in the meantime.
        self.passing = None
        localTrajectory = bool(
            self.session.match.ball_location_known and self.session.strategyBallAge() < 0.24
        )
        self.trajectory_ball = copy_value(
            point(self.data.ball.posToField) if localTrajectory else self.shared_ball
        )
        coverTime = self.now
        if (
            self.data.receiveActive
            or self.self_id == self.data.activeGoaliePlayerId
            or self.session.match.ball_out
        ):
            self.session.cornerSecondBall_ = set_play.CornerSecondBall()
        self.keep_corner_mark = bool(
            self.session.cornerSecondBall_.pending(
                coverTime,
                localTrajectory
                or (self.shared_known and self.data.teamBallAge >= 0.0 and (self.data.teamBallAge < 0.4)),
                self.trajectory_ball,
                self.own_area,
                self.half_field.y,
            )
        )
        trajectoryVelocity = copy_value(
            team_play.Point(self.data.ballEstVelX, self.data.ballEstVelY)
            if localTrajectory
            else self.data.tmBallVelocity
        )
        for i in self.peers:
            destination = self.data.tmStatus[i].intent.offerTo
            age = self.session.teamReportAge(self.data.tmStatus[i])
            inFlight = bool(team_play.inFlight(self.data.tmStatus[i].intent))
            if (
                destination <= 0
                or destination == self.self_id
                or destination > 5
                or (self.data.penalty[destination - 1] != state_types.PENALTY_NONE)
                or (not self.data.tmStatus[i].coordination.passOriginValid)
                or (not self.data.tmStatus[i].intent.token)
                or (not self.data.tmStatus[i].trustedSourceTime)
                or (age < 0.0)
                or (age >= team_radio.intentMaxAge)
                or (not self.data.tmStatus[i].coordination.passArmed and (not inFlight))
            ):
                continue
            target = team_play.target(self.data.tmStatus[i].intent)
            if not self.data.tmStatus[destination - 1].isAlive or not team_play.upright(
                self.data.tmStatus[destination - 1].intent
            ):
                continue
            live = bool(
                trajectoryVelocity.x > 0.1
                and (localTrajectory or (self.shared_known and self.data.teamBallAge < 0.45 and inFlight))
                and pass_plan.rollingOnRoute(
                    self.data.tmStatus[i].coordination.passOrigin,
                    target,
                    self.trajectory_ball,
                    trajectoryVelocity,
                )
            )
            # Set-play releases clear 'armed' when the ball leaves. Keep yielding
            # to the confirmed flight, but don't reserve a lane for a dead token.
            if not live and (inFlight or i + 1 != self.owner):
                continue
            if (
                not self.passing
                or (live and (not self.data.yieldingPassLane))
                or (
                    live == self.data.yieldingPassLane
                    and self.session.teamReportAge(self.data.tmStatus[i])
                    < self.session.teamReportAge(self.passing)
                )
            ):
                self.passing = self.data.tmStatus[i]
                self.data.yieldingPassLane = bool(live)

    def cover_goal(self, slot, focus):
        """One assigned defender screens an exposed goal; silence alone is not evidence."""
        keeper = self.data.activeGoaliePlayerId
        if (not self.session.config.coordinateClaims or not 1 <= keeper <= 5
                or self.self_id == keeper or self.owner == self.self_id or not self.upright
                or self.passing or self.data.interceptRollingBall or self.data.observeTeamBall
                or self.data.restartKind or self.data.isKickingOff or self.data.isOpponentKickingOff
                or not self.tracking_ball or focus.x > self.own_area + 1.0):
            return None
        report = self.data.tmStatus[keeper - 1]
        q = self.session.peer_quality(keeper - 1)
        if self.data.penalty[keeper - 1] == state_types.PENALTY_NONE:
            # A fresh withdrawal deliberately carries neither a usable pose
            # nor an upright flag. Do not confuse it with silence or a jump.
            withdrawn = report.modernRadio and report.trustedSourceTime and not report.isAlive
            if not (0. <= q.age <= .65 and (q.election or withdrawn)):
                return None
            if (not withdrawn and q.upright and report.robotPoseToField.x < self.own_area + .25
                    and abs(report.robotPoseToField.y) < self.session.config.fieldDimensions.penaltyAreaWidth*.5):
                return None
        candidates = [i for p,i in zip(self.players,self.assignment.indices)
                      if p.id_ != self.owner and self.slots[i].role == formation.Role_defender]
        # With two outfielders the sole defender may be making the clearance.
        # When the keeper is explicitly absent, use the next assigned slot to
        # screen the goal. Never promote that player to the goalkeeper role.
        if (not candidates and self.data.penalty[keeper - 1] != state_types.PENALTY_NONE
                and self.owner and not self.session.match.ball_out):
            candidates = [i for p, i in zip(self.players, self.assignment.indices)
                          if p.id_ != self.owner]
        if not candidates or slot != min(candidates):
            return None
        field = self.session.config.fieldDimensions
        depth = min(field.goalAreaLength + .20, field.penaltyAreaLength - .20)
        lateral = field.goalWidth * .38
        y = focus.y * depth / max(depth, focus.x + self.half_field.x)
        return team_play.Point(-self.half_field.x + depth, min(lateral,max(-lateral,y)))

    def studio_run(self, slot, local) -> formation.StudioRun | None:
        """Only offer open-play runs on a recent sighting or a reliable team ball."""
        if (not self.session.config.studioTactics or not self.owner or not self.tracking_ball
                or self.data.restartKind or (self.data.teamBallAmbiguous and not local)
                or self.field_players < 3 or self.slots[slot].role == formation.Role_defender
                or self.passing or self.data.observeTeamBall or self.data.interceptRollingBall
                or self.session.match.ball_out or self.session.restartTouch_.waiting):
            return None
        age = self.session.strategyBallAge() if local else self.data.teamBallAge
        if not 0. <= age < .65 or (not local and not self.shared_known):
            return None
        forward_on_ball = self.field_players == 4 and any(
            player.id_ == self.owner and self.slots[index].role == formation.Role_forward
            for player, index in zip(self.players, self.assignment.indices)
        )
        return formation.StudioRun(
            passing.passDeliveryMaxTravel(self.session.passRolloutDeceleration_), forward_on_ball
        )

    def support(self):
        i = 0
        while i < len(self.assignment.indices):
            if self.players[i].id_ != self.self_id:
                i += 1
                continue
            slot = self.assignment.indices[i]
            self.data.teamIntent.tactic = team_play.status(self.proposal, slot, self.upright)
            if (
                self.self_id == self.owner
                and (not self.data.yieldingPassLane)
                or self.self_id == self.data.searchPlayer
                or self.data.receiveActive
            ):
                break
            local = bool(self.session.match.ball_location_known and self.session.strategyBallAge() < 1.0)
            focus = copy_value(point(self.data.ball.posToField) if local else self.shared_ball)
            from_ = point(self.data.robotPoseToField)
            if (
                self.keep_corner_mark
                and (not self.passing)
                and (self.owner != self.self_id)
                and (not self.data.observeTeamBall)
                and (not self.data.interceptRollingBall)
            ):
                p = copy_value(self.session.cornerSecondBall_.mark)
                yaw = pass_plan.faceBall(from_, self.trajectory_ball, self.data.robotPoseToField.theta)
                self.data.supportTarget = state_types.Pose2D(p.x, p.y, yaw)
                self.data.supportLook = state_types.Pose2D(
                    self.trajectory_ball.x, self.trajectory_ball.y, 0.0
                )
                self.data.supportWalk = bool(
                    team_play.distance(from_, p) > 0.18
                    or abs(team_play.angle(yaw - self.data.robotPoseToField.theta)) > 0.23
                )
                self.data.supportTargetValid = True
                self.session.positionRole_.reset()
                break
            cover = self.cover_goal(slot, focus)
            if cover is None and self.session.config.studioTactics:
                cover = self.session.studioPlay.support(self, focus)
            if cover is not None:
                yaw = pass_plan.faceBall(from_, focus, self.data.robotPoseToField.theta)
                self.data.supportTarget = state_types.Pose2D(cover.x, cover.y, yaw)
                self.data.supportLook = state_types.Pose2D(focus.x, focus.y, 0.)
                self.data.supportWalk = (team_play.distance(from_, cover) > .18
                    or abs(team_play.angle(yaw - self.data.robotPoseToField.theta)) > .23)
                self.data.supportTargetValid = True
                self.session.positionRole_.reset()
                break
            supportField = play_types.Field.from_pitch(self.session.config.fieldDimensions)
            # The V4 packet announces a pose but no walking target.
            reference = copy_value(point(self.data.sentTeamPose) if self.published else from_)
            ratingTime = self.now
            position = formation.support(
                self.session.positionRole_,
                self.assignment,
                slot,
                from_,
                self.data.robotPoseToField.theta,
                focus,
                self.tracking_ball,
                supportField,
                self.teammate_poses,
                self.opponents,
                ratingTime,
                int(self.self_id),
                reference,
                studio_run=self.studio_run(slot, local),
            )
            p = copy_value(position.position)
            self.data.supportWalk = bool(position.walk)
            if self.session.config.studioTactics and self.defender_limit is not None and p.x > self.defender_limit:
                p.x = self.defender_limit
                position.yaw = pass_plan.faceBall(from_, focus, self.data.robotPoseToField.theta)
                self.data.supportWalk = (team_play.distance(from_, p) > .18
                    or abs(team_play.angle(position.yaw - self.data.robotPoseToField.theta)) > .23)
            if self.passing:
                pitch = set_play.Pitch.from_pitch(self.session.config.fieldDimensions)
                target = team_play.target(self.passing.intent)
                adjusted = set_play.yieldPassLane(
                    from_, p, self.passing.coordination.passOrigin, target, pitch
                )
                if team_play.distance(adjusted, p) > 0.025:
                    route = formation.restrictPassYield(
                        self.session.positionRole_.region,
                        from_,
                        adjusted,
                        self.passing.coordination.passOrigin,
                        target,
                    )
                    p = copy_value(route.position)
                    self.data.supportWalk = bool(route.walk)
            # As in B-Human's Defender/Goalkeeper split, the goalkeeper or
            # active player handles interception; the other defenders maintain
            # their own rated areas instead of sharing a rebound target.
            self.data.supportTarget = state_types.Pose2D(p.x, p.y, position.yaw)
            self.data.supportLook = state_types.Pose2D(focus.x, focus.y, 0.0)
            self.data.supportTargetValid = True
            i += 1

    def play(self):
        if not self.data.supportTargetValid:
            self.session.positionRole_.reset()
        if not self.tracking_ball:
            self.data.shotTargetValid = False
        if self.data.teamIntent.offerTo and self.now < self.session.restartPassUntil_:
            self.data.teamIntent.tactic |= team_play.flightBit
            self.data.teamCoordination.passOrigin = copy_value(self.session.restartPassOrigin_)
            self.data.teamCoordination.passOriginValid = True
            self.data.passDeparted = True
            self.session.finalKickStep_ = play_contact_step.ContactStep()
            return
        self.session.restartPassUntil_ = 0.0
        self.data.teamIntent.offerTo = 0
        self.data.teamIntent.token = 0
        play_ball(
            self.session,
            self.owner,
            self.ball,
            self.shared_ball,
            self.tracking_ball,
            self.published,
            self.mates,
            self.shot_blockers,
        )

    def usable(self, i):
        age = self.session.teamReportAge(self.data.tmStatus[i]) * 1000.0
        return (
            self.data.tmStatus[i].coordination.poseValid
            and age >= 0.0
            and (age < 5000.0)
            and team_play.upright(self.data.tmStatus[i].intent)
        )

    def rostered(self, id_):
        return (
            id_ != self.data.activeGoaliePlayerId
            and self.data.penalty[id_ - 1] == state_types.PENALTY_NONE
            and (
                id_ == self.self_id
                or not self.data.tmStatus[id_ - 1].modernRadio
                or self.session.teamReportAge(self.data.tmStatus[id_ - 1]) * 1000.0 > 5000.0
                or team_play.upright(self.data.tmStatus[id_ - 1].intent)
            )
        )

    def add_tactic(self, who, value):
        if self.session.config.studioTactics and value == 3:
            return
        if value >= 1 and value <= (3 if self.field_players >= 4 else 2 if self.field_players >= 3 else 1):
            self.tactics.add(who, value)

    def add_player(self, id_, pose, report, status):
        if id_ != self.data.activeGoaliePlayerId:
            self.players.append(
                team_play.Player(
                    id_,
                    point(pose),
                    (team_play.slot(report) if status.assignedTactic == self.tactic else -1),
                    pose.theta,
                )
            )
