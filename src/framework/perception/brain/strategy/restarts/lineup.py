"""Wall, formation and taker voting. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .. import state
from .._runtime import copy_value
from ..utils import formation, pass_plan, team_play, team_world
from ..utils import set_play as rules
from ..utils.play_ball import passing
from .model import RestartFrame, xy


@dataclass(slots=True)
class Lineup:
    frame: RestartFrame
    players: list[team_play.Player]

    def active(self, number):
        return any(p.id_ == number for p in self.players)

    def available(self, number):
        session = self.frame.session
        if session.data.penalty[number - 1] != state.PENALTY_NONE:
            return False
        if number == self.frame.player:
            return self.active(number)
        mate = session.data.tmStatus[number - 1]
        age = session.teamReportAge(mate)
        return not mate.modernRadio or not 0.0 <= age < 3.6 or team_play.upright(mate.intent)


@dataclass(slots=True)
class Layout:
    selected: rules.Layout
    assignment: formation.Assignment
    goal_kick_wall: bool
    max_travel: float
    outlet_slot: int
    slots: dict[int, int]

    def slot_for(self, number):
        return self.slots.get(number, -1)


def collect(frame: RestartFrame) -> Lineup:
    session = frame.session
    players = []
    if session.data.tmImAlive and session.data.upright:
        pose = (
            session.data.sentTeamPose
            if session.data.sentTeamCoordination.poseValid
            and session.msecsSince(session.data.sendTime) < 4000.0
            else session.data.robotPoseToField
        )
        players.append(team_play.Player(frame.player, xy(pose), -1, pose.theta))
    for i in frame.peers:
        if (
            team_play.upright(session.data.tmStatus[i].intent)
            and session.teamReportAge(session.data.tmStatus[i]) * 1000.0 < 3600.0
        ):
            players.append(
                team_play.Player(
                    i + 1,
                    xy(session.data.tmStatus[i].robotPoseToField),
                    -1,
                    session.data.tmStatus[i].robotPoseToField.theta,
                )
            )
    players.sort(key=lambda p: p.id_)
    return Lineup(frame, players)


def assign_wall(frame: RestartFrame, lineup: Lineup) -> None:
    session = frame.session
    candidates = []
    for p in lineup.players:
        if p.id_ == frame.keeper or not team_world.finite(p.pose) or (not math.isfinite(p.yaw)):
            continue
        # The placement has already been shared. Its temporarily leaving
        # a defender's camera while turning cannot change who owns the wall.
        candidates.append(rules.WallCandidate(p.id_, copy_value(p.pose), p.yaw, True))
    incumbent_available = bool(
        session.restart_.wallPlayer > 0
        and session.restart_.wallPlayer != frame.keeper
        and lineup.available(session.restart_.wallPlayer)
    )
    proposal = (
        session.restart_.wallPlayer
        if incumbent_available
        else rules.wallProposal(candidates, 0, session.restart_.anchor, frame.pitch)
    )
    proposals = []
    if lineup.active(frame.player):
        proposals.append(proposal)
    for p in lineup.players:
        if p.id_ == frame.player:
            continue
        if (
            frame.same_restart(session.data.tmStatus[p.id_ - 1])
            and session.data.tmStatus[p.id_ - 1].trustedSourceTime
            and session.data.tmStatus[p.id_ - 1].coordination.passOriginValid
            and (
                frame.now - session.teamReportAge(session.data.tmStatus[p.id_ - 1])
                >= session.restart_.placementEpoch
            )
        ):
            proposals.append(session.data.tmStatus[p.id_ - 1].coordination.taker)
    voters = [number for number in range(1, session.config.numOfPlayers + 1) if lineup.available(number)]
    default_wall = next((number for number in voters if number != frame.keeper), 0)
    previous = session.restart_.wallPlayer
    # Missing packets cannot shrink the vote to a different electorate
    # on each robot. With radio intentionally off, use the same shirt
    # order so several unconnected robots never self-elect.
    # Once agreed, keep assigning that same defender while this ball is
    # stopped. Losing a packet cannot withdraw a previously valid wall;
    # a penalty or a fresh report that the player fell can.
    session.restart_.wallPlayer = (
        (
            session.restart_.wallPlayer
            if incumbent_available
            else rules.agreedWall(candidates, 0, proposals, len(voters))
        )
        if session.config.enableCom
        else frame.player
        if default_wall == frame.player and lineup.active(frame.player)
        else 0
    )
    session.data.teamCoordination.taker = proposal
    if session.restart_.wallPlayer != previous:
        session.restart_.wall = rules.FreeKickWall()


def assign_slots(frame: RestartFrame, lineup: Lineup) -> Layout:
    session = frame.session
    session.data.teamCoordination.passOrigin = copy_value(session.restart_.anchor)
    session.data.teamCoordination.passOriginValid = True
    preferred_outlet = 1 if session.restart_.anchor.y < 0.0 else 2
    session.data.teamCoordination.outlet = preferred_outlet
    outlet_votes = team_world.Vote(3)
    if (
        session.data.sentTeamCoordination.restart == frame.context
        and session.data.sentTeamCoordination.passOriginValid
        and (team_play.distance(session.data.sentTeamCoordination.passOrigin, session.restart_.anchor) < 1.25)
    ):
        outlet_votes.add(frame.player, session.data.sentTeamCoordination.outlet)
    else:
        outlet_votes.add(frame.player, preferred_outlet)
    for i in frame.peers:
        if frame.same_restart(session.data.tmStatus[i]) and session.data.tmStatus[i].coordination.outlet:
            outlet_votes.add(i + 1, session.data.tmStatus[i].coordination.outlet)
    outlet = outlet_votes.winner(preferred_outlet)
    mirror = bool(outlet == 1)
    selected_layout = rules.layout(frame.kind, frame.own, session.restart_.anchor, frame.pitch)
    goal_kick_wall = (
        not frame.own
        and frame.goal_kick
        and session.restart_.wallPlayer > 0
        and selected_layout.slots[2].role == formation.Role_forward
    )
    field_players = [team_play.Player(p.id_, p.pose, p.previous, p.yaw)
                     for p in lineup.players if p.id_ != frame.keeper]
    if not frame.own:
        # Preserve a distinct cell for each available shirt during a brief
        # packet gap. A placeholder can cover its own home once heard; it
        # never participates in the wall vote.
        eligible = (
            number
            for number in range(1, session.config.numOfPlayers + 1)
            if number != frame.keeper and lineup.available(number)
        )
        for slot, number in zip(selected_layout.slots, eligible):
            if number != frame.player and not lineup.active(number):
                home = copy_value(slot.home)
                if mirror:
                    home.y = -home.y
                field_players.append(team_play.Player(number, home, -1, 0.0))
        field_players.sort(key=lambda p: p.id_)
        # At a goal kick the wall covers the forward zone. Keep both
        # defenders and the central midfielder even if the latter won
        # the wall vote. Preserve the cell boundaries of the full layout.
        if goal_kick_wall:
            selected_layout.slots[2].priority = 4
        if (
            frame.corner
            or goal_kick_wall
            or (
                frame.kind == rules.Kind_throwIn
                and selected_layout.slots[0].role == formation.Role_midfielder
            )
        ):
            field_players = [p for p in field_players if p.id_ != session.restart_.wallPlayer]
    for p in field_players:
        prior = (
            session.data.sentTeamCoordination
            if p.id_ == frame.player
            else session.data.tmStatus[p.id_ - 1].coordination
        )
        prior_intent = (
            session.data.sentTeamIntent if p.id_ == frame.player else session.data.tmStatus[p.id_ - 1].intent
        )
        if (
            prior.restart == frame.context
            and prior.assignedTactic == selected_layout.tactic
            and (prior.assignedMirror == mirror)
            and prior.passOriginValid
            and (team_play.distance(prior.passOrigin, session.restart_.anchor) < 1.25)
        ):
            p.previous = team_play.slot(prior_intent)
    if selected_layout.intended >= 0:
        selected_layout.slots[selected_layout.intended].home = team_play.Point(
            session.restart_.anchor.x,
            -session.restart_.anchor.y if mirror else session.restart_.anchor.y,
        )
    # Keep the native role priorities and size outlets with the same
    # conservative rollout used to score the kick.
    max_travel = passing.passDeliveryMaxTravel(session.passRolloutDeceleration_, False, frame.goal_kick)
    outlet_slot = -1
    if frame.own:
        layout_ball = team_play.Point(
            session.restart_.anchor.x,
            -session.restart_.anchor.y if mirror else session.restart_.anchor.y,
        )
    if frame.own and frame.goal_kick:
        rules.goalKickOutlets(selected_layout, layout_ball, max_travel, frame.pitch)
        if session.config.k1Tactics:
            # In a short-handed game a field player may take the goal kick.
            # They cannot simultaneously be their own outlet. Reserve both
            # flanks before sending anyone up to the far forward position.
            if not lineup.active(frame.keeper):
                field_players = [p for p in field_players if p.id_ != session.restart_.owner]
            if len(field_players) < 4:
                selected_layout.slots[3].priority = 0
    elif frame.own:
        rank = float("inf")
        for slot, candidate in enumerate(selected_layout.slots):
            if slot == selected_layout.intended:
                continue
            value = (
                team_play.distance(candidate.home, layout_ball)
                + (1.35 if candidate.role == formation.Role_defender else 0.0)
                + (candidate.priority * 4.0 if frame.corner else 0.0)
            )
            if value < rank:
                rank = value
                outlet_slot = slot
        if outlet_slot >= 0:
            range_ = team_play.distance(selected_layout.slots[outlet_slot].home, layout_ball)
            if frame.corner:
                # Leave the forward's slot at the ball. The first-priority
                # midfielder offers a separate inward lane to the near box.
                selected_layout.slots[outlet_slot].home = rules.passOutlet(
                    layout_ball,
                    team_play.Point(frame.pitch.penX - 0.9, frame.pitch.penY - 0.5),
                    max_travel,
                    frame.pitch,
                    False,
                )
            elif range_ > max_travel - 0.45 or range_ < 1.6:
                selected_layout.slots[outlet_slot].home = rules.passOutlet(
                    layout_ball,
                    selected_layout.slots[outlet_slot].home,
                    max_travel,
                    frame.pitch,
                    False,
                )
    assignment = formation.assign(field_players, selected_layout.slots, mirror)
    position_assigned = bool(len(assignment.indices) == len(field_players))

    slots = {p.id_: i for p, i in zip(field_players, assignment.indices)} if position_assigned else {}
    layout = Layout(selected_layout, assignment, goal_kick_wall, max_travel, outlet_slot, slots)
    session.data.teamCoordination.assignedTactic = selected_layout.tactic
    session.data.teamCoordination.mirror = bool(mirror)
    session.data.teamCoordination.assignedMirror = session.data.teamCoordination.mirror
    session.data.teamIntent.tactic = team_play.status(
        selected_layout.tactic, layout.slot_for(frame.player), session.data.upright
    )
    return layout


def _propose_taker(frame: RestartFrame, lineup: Lineup, layout: Layout) -> int:
    """Rank candidates by arrival time and evidence of the placed ball."""
    session = frame.session
    proposed = 0
    if layout.selected.keeperStart and frame.keeper > 0 and lineup.active(frame.keeper):
        proposed = frame.keeper
    else:
        best = float("inf")
        goal = team_play.Point(frame.pitch.x + 0.2, 0.0)
        for player in lineup.players:
            if player.id_ == frame.keeper and len(lineup.players) > 1:
                continue
            mate = session.data.tmStatus[player.id_ - 1]
            if player.id_ == frame.player:
                observed, reported_ball = frame.local, frame.ball
            else:
                lag = session.teamReportAge(mate)
                observed = (
                    session.world.accepts_report_ball(mate)
                    and mate.ballDetected
                    and 0.0 <= mate.ballAge < 0.5
                    and lag >= 0.0
                    and lag + mate.ballAge < 2.4
                )
                reported_ball = xy(mate.ballPosToField)
            sees = observed and team_play.distance(reported_ball, session.restart_.anchor) < 1.25
            intended = (
                layout.selected.intended >= 0 and layout.slot_for(player.id_) == layout.selected.intended
            )
            penalty = 0.0 if sees else 4.5 if observed else 1.5 if intended else 3.0
            cost = team_play.timeToBall(player.pose, player.yaw, session.restart_.anchor, goal) + penalty
            if player.id_ == session.restart_.owner:
                cost -= 0.5
            if cost < best - 0.02:
                best, proposed = cost, player.id_
    return proposed


def _elect_taker(frame: RestartFrame, lineup: Lineup, proposed: int, receiving_from_taker: bool) -> int:
    """Honor a committed teammate before considering votes or a live offer."""
    session = frame.session
    fixed_keeper = proposed == frame.keeper and frame.goal_kick

    def valid_taker(number):
        return (
            number > 0
            and lineup.active(number)
            and (not fixed_keeper or number == frame.keeper)
            and (number != frame.keeper or proposed == frame.keeper)
        )

    votes = team_world.Vote(6)
    sent = session.data.sentTeamCoordination
    reuse = (
        sent.restart == frame.context
        and sent.passOriginValid
        and valid_taker(sent.taker)
        and team_play.distance(sent.passOrigin, session.restart_.anchor) < 1.25
    )
    votes.add(frame.player, sent.taker if reuse else proposed)
    committed = []
    for i in frame.peers:
        mate = session.data.tmStatus[i]
        if frame.same_restart(mate) and valid_taker(mate.coordination.taker):
            votes.add(i + 1, mate.coordination.taker)
            if mate.coordination.restartCommitted and mate.coordination.taker == i + 1:
                committed.append(i + 1)
    if committed:
        return min(committed)
    # While verifying a revoked kick we must not change roles on a lost
    # vote, but another taker's actual commitment always wins (above).
    if session.restart_.withdrawnAt >= 0. and valid_taker(session.restart_.owner):
        return session.restart_.owner
    owner = votes.winner(proposed)
    # Reports of another player's vote are not themselves possession. A
    # recent first-person claim at the placed ball survives a lost heartbeat.
    # A new commitment still takes precedence. Resolve simultaneous near
    # claims with the regular vote. Do not overrule a team majority.
    if (
        votes.count[owner] < 3
        and frame.own
        and session.config.coordinateClaims
        and (frame.corner or frame.kind == rules.Kind_throwIn)
    ):
        close = []
        for i in frame.peers:
            mate = session.data.tmStatus[i]
            if (
                valid_taker(i + 1)
                and frame.same_restart(mate)
                and mate.coordination.taker == i + 1
                and mate.timeLastCom.seconds() - mate.ballAge >= session.restart_.unpaused
                and session.peer_quality(i).election
                and session.teamReportAge(mate) + mate.ballAge <= session.policy.claim_age
                and session.world.accepts_report_ball(mate)
                and mate.ballDetected and not mate.coordination.ballDisappeared
                and 0. <= mate.ballAge <= .23 and 0. <= mate.ballRange < .90
                and team_play.distance(mate.ballPosToField, session.restart_.anchor) < .58
                and team_play.distance(mate.robotPoseToField, session.restart_.anchor) < 1.15
            ):
                close.append(i + 1)
        if (
            valid_taker(frame.player) and session.restart_.owner == frame.player
            and frame.placed_local and session.data.ball.range_ < .90
            and team_play.distance(frame.ball, session.restart_.anchor) < .58
        ):
            close.append(frame.player)
        if len(close) == 1:
            return close[0]
    # The intended receiver should not challenge an active thrower on
    # the next vote and simultaneously offer a second pass. Keep the
    # incumbent only for a current, matching placement and live offer.
    if (
        receiving_from_taker
        and session.data.receiveRequested
        and valid_taker(session.restart_.owner)
    ):
        sender = session.data.tmStatus[session.restart_.owner - 1]
        if (
            sender.trustedSourceTime
            and frame.same_restart(sender)
            and sender.coordination.taker == session.restart_.owner
            and sender.coordination.passOriginValid
            and sender.intent.offerTo == frame.player
            and sender.intent.token == session.incomingPass_.token
            and session.teamReportAge(sender) <= 1.0
        ):
            owner = session.restart_.owner
    return owner


def _change_taker(session: state.StrategyState, owner: int) -> None:
    """Retire the old owner's approach, invitation and evidence of contact together."""
    restart = session.restart_
    restart.owner = owner
    restart.nearSince, restart.nearSeen, restart.nearOrigin = 0., -1., None
    restart.withdrawnAt = restart.withdrawalSeen = restart.stableSince = restart.displacedAt = -1.
    restart.withdrawalExecuted = restart.shortOutlet = False
    restart.outlet_reconsidered = False
    restart.withdrawalBall = restart.withdrawalOdom = restart.withdrawalKey = None
    restart.restartGate = ""
    restart.approachOdom = restart.approachOdomKey = None
    restart.kickOrigin = None
    restart.departureSample = -1.
    restart.passArmed = False
    restart.passLaunched = False
    restart.requestedAfter = 0
    restart.launch = pass_plan.LaunchEvidence()
    restart.direct = False
    restart.strong = False
    restart.passLength = 0.0
    restart.passRating = 0.0
    session.data.teamIntent.token = 0
    restart.readySince = 0.0
    restart.offerSince = 0.0
    restart.planAt = 0.0
    restart.planChangedAt = 0.0
    restart.stagedAt = 0.0
    restart.approachProgressAt = 0.0
    restart.receiver = 0
    restart.token = 0
    session.data.teamIntent.offerTo = 0
    restart.approachSide = 0


def _yield_to_staged_taker(frame, owner):
    """Do not run into a staged teammate during a short referee/radio outage."""
    session, plan = frame.session, frame.session.restart_
    if (not session.config.coordinateClaims or not frame.own
            or not (frame.corner or frame.kind == rules.Kind_throwIn)):
        return False
    if owner and owner != frame.player:
        mate = session.data.tmStatus[owner - 1]
        if (frame.same_restart(mate) and session.peer_quality(owner - 1).election
                and mate.coordination.taker == owner and mate.coordination.passOriginValid
                and team_play.distance(mate.robotPoseToField, mate.coordination.passOrigin) < 1.10):
            plan.sideline_claim = owner, mate.timeLastCom.value, plan.anchor.x, plan.anchor.y
        return False
    if not plan.sideline_claim or owner != frame.player:
        return False
    player, stamp, x, y = plan.sideline_claim
    mate = session.data.tmStatus[player - 1]
    if (plan.secondsRemaining <= 7 or session.data.penalty[player - 1] != state.PENALTY_NONE
            or not 0. <= frame.now - stamp <= 3.6
            or math.hypot(x - plan.anchor.x, y - plan.anchor.y) > .85
            or (mate.trustedSourceTime and mate.isAlive and mate.coordination.poseValid
                and mate.timeLastCom.value > stamp and mate.coordination.taker != player)):
        plan.sideline_claim = None
        return False
    return True


def assign_taker(frame: RestartFrame, lineup: Lineup, layout: Layout) -> bool:
    """Return False while a receiver already controls the ball."""
    session = frame.session
    receiving_from_taker = (
        frame.own and session.incomingPass_.setPlay and session.incomingPass_.sender == session.restart_.owner
    )
    # Keep the controlled ball at our feet while the referee still reports
    # this restart. The possession acknowledgement has a bounded lifetime.
    if receiving_from_taker and team_play.possession(session.data.teamIntent):
        session.data.teamCoordination.taker = session.restart_.owner
        frame.face(frame.ball)
        return False
    # Do not elect the receiver as a replacement for a temporarily missing
    # passer. A withdrawn or expired offer clears receiveRequested.
    owner_active = lineup.active(session.restart_.owner)
    missing_passer = receiving_from_taker and session.data.receiveRequested and not owner_active
    if (
        frame.own
        and not session.restart_.departed
        and not missing_passer
        and (not session.restart_.readySince or not owner_active)
    ):
        proposed = _propose_taker(frame, lineup, layout)
        owner = _elect_taker(frame, lineup, proposed, receiving_from_taker)
        if _yield_to_staged_taker(frame, owner):
            # Yield locally only. Do not broadcast a vote or authorise a
            # pass on behalf of someone who has withdrawn availability.
            session.data.teamIntent.readyToken = 0
            session.restart_.restartGate = "yield_staged_taker"
            frame.face(frame.ball)
            return False
        if owner != session.restart_.owner:
            _change_taker(session, owner)
    elif not frame.own and session.restart_.readySince == 0.0:
        session.restart_.readySince = frame.now
    if frame.own:
        session.data.teamCoordination.taker = session.restart_.owner
        if session.data.receiveRequested and session.incomingPass_.sender != session.restart_.owner:
            # Do not acknowledge one taker while executing another assignment.
            session.data.teamIntent.readyToken = 0
    session.data.teamCoordination.restartCommitted = bool(
        frame.own and session.restart_.readySince > 0.0 and (session.restart_.owner == frame.player)
    )
    if (
        session.data.teamCoordination.restartCommitted
        and session.restart_.token
        and (not session.restart_.passArmed)
    ):
        execution = copy_value(session.adoptedKick)
        if (
            execution.token == session.restart_.token
            and execution.request_ns >= session.restart_.requestedAfter
            and (execution.start_ns > 0)
        ):
            session.restart_.passArmed = True
    session.data.teamCoordination.passArmed = bool(
        session.data.teamCoordination.restartCommitted
        and session.restart_.passArmed
        and (not session.restart_.departed)
    )
    return True
