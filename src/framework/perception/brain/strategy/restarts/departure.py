"""Track restart departure and prevent a second touch. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

import math

from .. import state
from .._runtime import copy_value
from ..utils import keeper_position, pass_plan, team_play
from ..utils import set_play as rules
from .model import RestartFrame


def _goal_kick_departure(frame):
    """Check independent observations against this attempt, not the radio anchor."""
    session, plan = frame.session, frame.session.restart_
    sample = session.flightSample_
    stamp = frame.seen_at
    movement = math.dist(plan.kickOrigin, (frame.ball.x, frame.ball.y))
    if (plan.approachOdom is not None and session.odomKey_ == plan.approachOdomKey
            and session.odomBall_ is not None and sample and 0. <= frame.now - sample.stamp <= .23):
        stamp = sample.stamp
        movement = math.dist(plan.approachOdom, session.odomBall_)
    if not frame.local or stamp <= max(plan.readySince, plan.departureSample):
        return False
    speed = session.data.ballEstSpeed
    if movement <= .27 or (movement <= .39 and speed <= .20):
        plan.departureSample = -1.
        return False
    # Stop on the first suspect exposure. Only latch departure for a
    # clear launch or corroborating motion, never a single pose jump.
    if speed > .55 or (plan.departureSample >= 0. and stamp - plan.departureSample <= .25):
        return True
    plan.departureSample = stamp
    return False


def can_continue(frame: RestartFrame) -> bool:
    """Stop on departure and keep advertising confirmed flight to the receiver."""
    session = frame.session
    # only the elected taker may issue a kick
    session.restartPositionRole_.reset()
    displacement = team_play.distance(frame.ball, session.restart_.anchor)
    # A corner can be committed from >5 m away. Refine the *motion*
    # baseline with a stationary near view before entering foot range.
    # Never shift the advertised origin, aim or the double-touch guard.
    motion = displacement
    if (
        frame.corner
        and session.config.k1Tactics
        and session.restart_.readySince
        and not session.restart_.departed
        and frame.local
        and session.odomBall_ is not None
        and session.odomKey_ is not None
        and session.flightSample_ is not None
        and 0.0 <= frame.now - session.flightSample_.stamp <= 0.23
    ):
        if (
            session.restart_.approachOdom is None
            and frame.placed_local
            and displacement < 0.27
            and 0.75 < session.data.ball.range_ < 1.65
            and session.data.ballEstSpeed < 0.18
        ):
            session.restart_.approachOdom = session.odomBall_
            session.restart_.approachOdomKey = session.odomKey_
        if session.restart_.approachOdom is not None and session.restart_.approachOdomKey == session.odomKey_:
            motion = math.dist(session.odomBall_, session.restart_.approachOdom)
    if (frame.goal_kick and session.restart_.kickOrigin is not None and session.restart_.readySince
            and not frame.stopped and not session.restart_.departed):
        if _goal_kick_departure(frame):
            session.restart_.departed = True
            session.restart_.departedAt = frame.now
        elif session.restart_.departureSample >= 0.:
            session.restart_.restartGate = "verify_departure"
            frame.face(session.restart_.anchor)
            return False
    elif (
        not frame.stopped
        and (not session.restart_.departed)
        and (session.restart_.readySince > 0.0)
        and frame.local
        and (motion > 0.39 or (motion > 0.27 and session.data.ballEstSpeed > 0.2))
    ):
        session.restart_.departed = True
        session.restart_.departedAt = frame.now
    if session.restart_.departed:
        session.data.passDeparted = True
        if frame.own and frame.goal_kick and (frame.player == frame.keeper) and (not frame.stopped):
            # Free the keeper to cover goal on local departure; the next
            # referee packet may still describe the goal kick. Stay clear of
            # the moving ball and leave its second touch to another player.
            look = copy_value(
                frame.ball
                if frame.local or frame.team_ball
                else (session.restart_.target if session.restart_.passArmed else session.restart_.anchor)
            )
            cover = keeper_position.guard(
                look,
                -frame.pitch.x,
                frame.pitch.post,
                session.config.fieldDimensions.goalAreaLength,
                frame.pitch.y,
            )
            target = rules.keepClearOnRoute(frame.robot, cover.point, look, frame.pitch, 0.42)
            session.data.restartTarget = state.Pose2D(target.x, target.y, cover.yaw)
            session.data.restartStagingWaypoint = bool(rules.isStagingWaypoint(target, cover.point))
            session.data.restartMove = True
            frame.face(look)
        # Stop the kick at the first displacement, then allow the
        # tracker to estimate its new velocity from multiple frames.
        if (
            session.restart_.passArmed
            and (not session.restart_.passLaunched)
            and session.data.teamIntent.offerTo
        ):
            result = (
                pass_plan.observeLaunch(
                    session.restart_.launch,
                    session.restart_.anchor,
                    session.restart_.target,
                    frame.ball,
                    team_play.Point(session.data.ballEstVelX, session.data.ballEstVelY),
                    frame.seen_at,
                )
                if frame.local
                else pass_plan.Departure_still
            )
            if result == pass_plan.Departure_onRoute:
                session.restart_.passLaunched = True
            elif frame.now - session.restart_.departedAt > 0.55 or result == pass_plan.Departure_offRoute:
                session.data.teamIntent.offerTo = 0
        elif not session.restart_.passArmed:
            session.data.teamIntent.offerTo = 0
        if session.restart_.passLaunched:
            session.data.teamIntent.tactic |= team_play.flightBit
        return False
    if frame.stopped or not session.data.upright:
        return False
    return True
