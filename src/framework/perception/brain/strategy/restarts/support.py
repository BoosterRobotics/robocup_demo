"""Choose a legal waiting, receiving or defensive pose. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

import math

from .. import state
from .._runtime import clamp, copy_value
from ..utils import formation, keeper_position, pass_plan, team_play
from ..utils import set_play as rules
from .lineup import Layout
from .model import RestartFrame, xy
from .scene import Attention, Scene


def position(frame: RestartFrame, layout: Layout, scene: Scene, attention: Attention) -> None:
    session = frame.session
    receiving = (
        frame.own
        and session.incomingPass_.sender
        and session.data.receiveRequested
        and not frame.stopped
        and (
            session.incomingPass_.sender == session.restart_.owner
            or (
                not session.restart_.owner
                and session.data.tmStatus[session.incomingPass_.sender - 1].coordination.taker
                == session.incomingPass_.sender
            )
        )
    )
    rated_support = False
    defense = rules.DefenseArea(frame.kind, copy_value(session.restart_.anchor), frame.pitch)
    if receiving:
        # A receiver has its own stance. Do not also run the support
        # optimiser only to throw its result away in the same frame.
        p = xy(session.data.receiveTarget)
        if not session.data.receiveFlight:
            p = rules.legalSupport(p, session.restart_.anchor, frame.pitch, 1.05)
        session.data.restartTarget = state.Pose2D(p.x, p.y, session.data.receiveTarget.theta)
        session.data.restartLook = copy_value(session.data.receiveLook)
        session.data.restartMove = session.data.restartReceiving = True
    elif frame.player == frame.keeper:
        # Use the same verified departure as the head. Once a kick-in
        # travels >.85 m, focus falls back to the original placement.
        # The legal distance and route still use the referee anchor.
        goal = keeper_position.guard(
            attention.look,
            -frame.pitch.x,
            frame.pitch.post,
            session.config.fieldDimensions.goalAreaLength,
            frame.pitch.y,
        )
        guard = rules.legalSupport(
            (team_play.Point(-frame.pitch.boxX - 0.15, 0.0) if frame.own and frame.goal_kick else goal.point),
            session.restart_.anchor,
            frame.pitch,
            1.05 if frame.own else defense.radius,
        )
        session.data.restartTarget = state.Pose2D(
            guard.x, guard.y, attention.heading if frame.own and frame.goal_kick else goal.yaw
        )
        session.data.restartMove = not frame.stopped
    elif not frame.own and frame.player == session.restart_.wallPlayer:
        p = session.restart_.wall.update(frame.kind, attention.focus, frame.pitch)
        session.data.restartTarget = state.Pose2D(
            p.x, p.y, pass_plan.faceBall(p, attention.focus, attention.heading)
        )
        session.data.restartMove = not frame.stopped
    else:
        slot = layout.slot_for(frame.player)
        if slot >= 0 and frame.corner and (not frame.own):
            _cover_corner(frame, layout, scene, attention, defense, slot)
        elif slot >= 0:
            _support_slot(frame, layout, scene, attention, defense, slot)
            rated_support = True
    if not rated_support or session.data.restartReceiving:
        session.restartPositionRole_.reset()
    if (session.data.restartMove or (rated_support and not frame.stopped)) and not (
        session.data.restartReceiving and session.data.receiveFlight
    ):
        _route(frame, attention, defense)


def _cover_corner(
    frame: RestartFrame,
    layout: Layout,
    scene: Scene,
    attention: Attention,
    defense: rules.DefenseArea,
    slot: int,
) -> None:
    session = frame.session
    mark = rules.cornerCover(
        layout.assignment,
        slot,
        session.restart_.anchor,
        frame.pitch,
        scene.restart_receivers,
        frame.ball if attention.track_movement else None,
    )
    if attention.track_movement:
        session.cornerSecondBall_.observe(slot, mark, frame.now)
    session.data.restartTarget = state.Pose2D(mark.x, mark.y, attention.heading)
    # A high attack rating or a change in the marking target must
    # not stop the defender metres away. SetPlayPosition brakes
    # near the target; don't walk on noisy centimetre-scale changes.
    session.data.restartMove = bool(
        frame.released
        and (
            team_play.distance(frame.robot, mark) > 0.18
            or abs(team_play.angle(attention.heading - session.data.robotPoseToField.theta)) > 0.23
            or (not defense.legal(frame.robot))
        )
    )


def _support_slot(
    frame: RestartFrame,
    layout: Layout,
    scene: Scene,
    attention: Attention,
    defense: rules.DefenseArea,
    slot: int,
) -> None:
    session = frame.session
    # The selected template is the base of the positional role,
    # not a fixed destination. Search its cell for a pass outlet
    # on attack and for cover/marking on defence.
    reference = copy_value(
        xy(session.data.sentTeamPose)
        if session.data.sentTeamCoordination.poseValid and session.msecsSince(session.data.sendTime) < 4000.0
        else frame.robot
    )
    # Both dedicated opponent kick-in layouts give their first slot
    # to the central midfielder. Keep the wall and the other roles.
    screen_throw = bool(
        not frame.own
        and frame.kind == rules.Kind_throwIn
        and (slot == 0)
        and (layout.assignment.slots[slot].role == formation.Role_midfielder)
    )
    if (
        screen_throw
        and frame.released
        and session.restart_.wallPlayer > 0
        and frame.local
        and attention.recent
        and session.data.ballEstSpeed <= 0.30
        and not attention.track_movement
    ):
        # Only the off-ball midfielder splits its gaze. A moving or
        # missing ball returns to the usual restart tracking above.
        frame.face(
            rules.throwInScreenLook(frame.robot, attention.focus, frame.pitch, session.config.cameraHalfView)
        )
    midfielder = layout.assignment.slots[slot].role == formation.Role_midfielder
    bring_forward = frame.own and frame.goal_kick and midfielder
    # At a deep attacking kick-in the forward slot can be both
    # the intended outlet and the elected taker. Bring up one
    # midfielder from behind, without pulling a runner already
    # in the box back through a marker. A real offer overrides
    # this support position below.
    if (
        frame.own
        and midfielder
        and frame.kind == rules.Kind_throwIn
        and session.restart_.anchor.x > frame.pitch.x - 1.0
        and frame.robot.x < frame.pitch.penX
        and layout.outlet_slot >= 0
        and layout.slot_for(session.restart_.owner) == layout.outlet_slot
    ):
        backup = min(
            (
                i
                for i in layout.assignment.indices
                if layout.assignment.slots[i].role == formation.Role_midfielder
            ),
            key=lambda i: team_play.distance(layout.assignment.slots[i].home, session.restart_.anchor),
        )
        if slot == backup:
            layout.assignment.slots[slot].home = team_play.Point(
                min(
                    frame.pitch.penX - 0.75,
                    session.restart_.anchor.x - min(3.2, 0.75 * layout.max_travel),
                ),
                math.copysign(frame.pitch.y - 1.35, session.restart_.anchor.y),
            )
            bring_forward = True
    plan = formation.support(
        session.restartPositionRole_,
        layout.assignment,
        slot,
        frame.robot,
        session.data.robotPoseToField.theta,
        attention.focus,
        True,
        scene.pass_field,
        scene.teammate_poses,
        scene.obstacles,
        frame.now,
        int(frame.player),
        reference,
        frame.own,
        layout.max_travel if slot == layout.outlet_slot or bring_forward else 0.0,
        scene.restart_receivers if screen_throw else None,
    )
    # An ordinary support search can strand the receiver near
    # midfield or behind the wall. Keep local spacing adjustments.
    if bring_forward and team_play.distance(plan.position, layout.assignment.slots[slot].home) > 0.65:
        plan.position = layout.assignment.slots[slot].home
    if layout.goal_kick_wall and slot == 1 and 3 in layout.assignment.indices:
        # With the far defender screening the middle, keep the
        # near defender wide enough to meet a pass up the line.
        home = layout.assignment.slots[slot].home
        plan.position.x = clamp(plan.position.x, home.x, home.x + 1.0)
        width = 0.5 * (abs(home.y) + abs(session.restart_.anchor.y))
        if math.copysign(1.0, home.y) * plan.position.y < width:
            plan.position.y = math.copysign(width, home.y)
        plan.walk = plan.walk or team_play.distance(frame.robot, plan.position) > 0.35
    if layout.goal_kick_wall and slot == 0:
        # A forward reassigned to midfield may have a high
        # local rating by the box. Recover the diagonal lane.
        plan.position.x = min(plan.position.x, 0.5 * frame.pitch.penX)
        plan.walk = plan.walk or frame.robot.x > 0.5 * frame.pitch.penX + 0.35
    p = copy_value(
        rules.legalSupport(plan.position, session.restart_.anchor, frame.pitch, 1.05)
        if frame.own
        else plan.position
    )
    session.data.restartTarget = state.Pose2D(p.x, p.y, plan.yaw)
    session.data.restartMove = bool(
        not frame.stopped
        and (
            plan.walk
            or (bring_forward and team_play.distance(frame.robot, p) > 0.45)
            or (
                team_play.distance(frame.robot, session.restart_.anchor) < 1.05
                if frame.own
                else not defense.legal(frame.robot)
            )
            or (
                slot == layout.outlet_slot
                and team_play.distance(frame.robot, p) > 0.45
                and (team_play.distance(frame.robot, session.restart_.anchor) > layout.max_travel - 0.45)
            )
        )
    )


def _route(frame: RestartFrame, attention: Attention, defense: rules.DefenseArea) -> None:
    session = frame.session
    destination = xy(session.data.restartTarget)
    if frame.own and (not session.data.restartReceiving) and (session.restart_.owner > 0):
        if (
            frame.same_restart(session.data.tmStatus[session.restart_.owner - 1])
            and session.data.tmStatus[session.restart_.owner - 1].intent.offerTo > 0
            and (session.data.tmStatus[session.restart_.owner - 1].intent.offerTo != frame.player)
            and session.data.tmStatus[session.restart_.owner - 1].intent.token
            and team_play.supported(session.data.tmStatus[session.restart_.owner - 1].intent)
        ):
            detour = rules.yieldPassLane(
                frame.robot,
                destination,
                session.restart_.anchor,
                team_play.target(session.data.tmStatus[session.restart_.owner - 1].intent),
                frame.pitch,
            )
            session.data.restartMove = bool(
                session.data.restartMove or team_play.distance(detour, destination) > 0.1
            )
            destination = copy_value(detour)
    waypoint = copy_value(
        rules.keepClearOnRoute(frame.robot, destination, session.restart_.anchor, frame.pitch, 1.05)
        if frame.own
        else defense.route(frame.robot, destination)
    )
    session.data.restartTarget.x = waypoint.x
    session.data.restartTarget.y = waypoint.y
    if not frame.own and frame.player == session.restart_.wallPlayer:
        session.data.restartTarget.theta = pass_plan.faceBall(
            (frame.robot if rules.isStagingWaypoint(waypoint, destination) else waypoint),
            attention.look,
            attention.heading,
        )
