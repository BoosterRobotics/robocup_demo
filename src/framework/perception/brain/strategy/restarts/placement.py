"""Local and shared placement evidence, search and fallback defense. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

import math

from .. import state
from .._runtime import clamp, copy_value
from ..utils import pass_plan, team_play
from ..utils import set_play as rules
from ..utils.play_ball import geometry
from .model import RestartFrame, xy


def _search_placement(session, peers, pitch, robot):
    """Look along legal placement areas. A search target is never a ball fix."""
    r, d = session.restart_, session.data
    me, keeper = session.config.playerId, d.activeGoaliePlayerId
    goal = r.kind == rules.Kind_goalKick
    corner = r.kind == rules.Kind_corner
    if not (goal or corner or r.kind == rules.Kind_throwIn):
        return
    if me == keeper and not goal:
        return
    # Split the two sides among live field players. With only one K1, look on
    # both sides instead of requiring a particular shirt number to be present.
    live = [
        i + 1
        for i in peers
        if 0.0 <= session.teamReportAge(d.tmStatus[i]) < 3.6 and team_play.upright(d.tmStatus[i].intent)
    ]
    field = sorted(n for n in [me, *live] if n != keeper)
    if not r.searchSide:
        r.searchSide = -1 if robot.y < 0.0 else 1
        r.searchX = clamp(robot.x, -pitch.x + 1.5, pitch.x - 1.5)
    elapsed = session.nowSeconds - r.unpaused
    side = r.searchSide
    if me != keeper and len(field) > 1:
        side = 1 if field.index(me) % 2 == 0 else -1
    elif int(elapsed / 4.5) % 2:
        side = -side
    rank = field.index(me) if me != keeper else 0
    if goal:
        expected = team_play.Point(-pitch.boxX, side * pitch.boxY)
        x = -pitch.penX + 0.65 + rank // 2
        y = side * pitch.boxY
        if me == keeper:
            destination = team_play.Point(expected.x + 0.86, y)
            target, r.approachSide = rules.approachWaitingPose(
                robot, destination, expected, pitch, r.approachSide
            )
            d.restartStagingWaypoint = rules.isStagingWaypoint(target, destination)
            x, y = target.x, target.y
    elif corner:
        expected = team_play.Point(pitch.x, side * pitch.y)
        x, y = pitch.x - 1.6 - 1.5 * (rank // 2), side * (pitch.y - 1.6)
    else:
        # Sweep the line from an infield position. Cover different sections
        # with multiple players; a lone player starts near the last play.
        x = r.searchX if len(field) <= 2 else (0.45 * pitch.x if rank < 2 else -0.45 * pitch.x)
        y = side * (pitch.y - 1.65)
        expected = team_play.Point(
            clamp(x + 3.0 * math.sin(elapsed * 1.5), -pitch.x, pitch.x), side * pitch.y
        )
    d.restartLook = state.Pose2D(expected.x, expected.y, 0.0)
    d.restartLookValid = True
    d.restartTarget = state.Pose2D(x, y, pass_plan.faceBall(robot, expected, d.robotPoseToField.theta))
    d.restartMove = True


def _defend_unseen_goal_kick(session, pitch, robot):
    """Cover both outlets until a legal placement is observed. Never invent a ball."""
    d = session.data
    me, keeper = session.config.playerId, d.activeGoaliePlayerId
    area = rules.DefenseArea(rules.Kind_goalKick, team_play.Point(), pitch, False)
    # Derive slots from the referee roster, not a different radio subset on
    # each defender. Even a completely isolated player has a unique target.
    field = [
        n for n in range(1, len(d.penalty) + 1) if n != keeper and d.penalty[n - 1] == state.PENALTY_NONE
    ]
    if not d.tmImAlive or not d.upright or (me != keeper and me not in field):
        return
    if area.inBox(robot):
        desired = team_play.Point(area.front - 0.1, robot.y)
    elif me == keeper:
        desired = team_play.Point(-pitch.x + 0.65, 0.0)
    else:
        rank = field.index(me)
        side = 1 if rank % 2 == 0 else -1
        front = min(area.front - 0.65, pitch.boxX - max(1.5, pitch.circle + 0.45))
        x = front if rank < 2 else -pitch.penX * 0.55
        y = side * min(pitch.boxY, pitch.penY * 0.7)
        desired = team_play.Point(x, y)
    target = area.route(robot, desired)
    # Scan the two candidate sides, without advertising a placement or taker.
    side = 1 if (int((session.nowSeconds - session.restart_.unpaused) / 2.0) + me) % 2 else -1
    d.restartLook = state.Pose2D(pitch.boxX, side * pitch.boxY, 0.0)
    d.restartLookValid = True
    d.restartTarget = state.Pose2D(target.x, target.y, math.atan2(-robot.y, pitch.boxX - robot.x))
    d.restartMove = True


def blind_side_limit(half_length, half_width, circle, corner):
    """Stay clear of *either* side until the actual placement is known."""
    inward = rules.corner_reach(half_length, half_width) if corner else .92
    return max(0., half_width - inward - rules.restart_clearance(circle))


def _defend_unseen_sideline(frame: RestartFrame):
    """Cover the central lane without claiming a placement or releasing the ball."""
    s, p, robot = frame.session, frame.pitch, frame.robot
    d, me = s.data, frame.player
    if not (d.tmImAlive and d.upright and s.config.motionReady and p.x > 0. and p.y > 0.):
        return
    # Stable shirt slots, even if two defenders hear different radio subsets.
    field = [n for n, penalty in enumerate(d.penalty, 1)
             if n != frame.keeper and penalty == state.PENALTY_NONE]
    if me != frame.keeper and me not in field:
        return
    limit = blind_side_limit(p.x, p.y, p.circle, frame.corner)
    if not limit:
        return
    width = min(p.post, max(0., limit - .25))
    if me == frame.keeper:
        x, y = -p.x + .65, 0.
    else:
        rank = field.index(me)
        # Cover the central pass and the two routes into our box. Keep
        # another player upfield for the second ball, as in opponentKickIn.
        x, y = (
            (-p.penX + .35 if frame.corner else -.5 * p.x, 0.),
            (-p.penX - .35, width),
            (-p.penX - .35, -width),
            (-p.circle if frame.corner else p.circle, 0.),
            (-p.x + .85, 0.),  # no designated keeper
        )[rank]
    if abs(robot.y) > limit:
        # First exit the possible placement strip straight inward. Advancing
        # along the touchline could close on an unseen kicker.
        x, y = robot.x, math.copysign(max(0., limit - .35), robot.y)
    if frame.local or (frame.team_ball and d.teamBallAge < .8):
        look = frame.ball
    else:
        # Alternate which side is inspected. These are gaze targets only.
        side = 1 if (me + int((frame.now - s.restart_.unpaused) / 2.4)) % 2 else -1
        look = team_play.Point(-p.x if frame.corner else clamp(robot.x, -p.penX, p.penX), side * p.y)
    d.restartTarget = state.Pose2D(clamp(x, -p.x + .28, p.x - .28), y, frame.face(look))
    d.restartMove = True


def locate(frame: RestartFrame) -> bool:
    """Refine the anchor or start a legal search. Return whether to retain the offer."""
    session = frame.session
    if not session.restart_.anchorKnown and frame.released:
        observer = frame.player if frame.placed_local else 0
        position = copy_value(frame.ball)
        stamp = frame.seen_at
        closest = float("inf")
        if not frame.placed_local:
            for i in frame.peers:
                lag = session.teamReportAge(session.data.tmStatus[i])
                observation_time = frame.now - lag - session.data.tmStatus[i].ballAge
                p = xy(session.data.tmStatus[i].ballPosToField)
                if (
                    not session.world.accepts_report_ball(session.data.tmStatus[i])
                    or not session.data.tmStatus[i].ballDetected
                    or (not team_play.supported(session.data.tmStatus[i].intent))
                    or (not session.data.tmStatus[i].coordination.poseValid)
                    or (not team_play.upright(session.data.tmStatus[i].intent))
                    or (not session.data.tmStatus[i].trustedSourceTime)
                    or (lag < 0.0)
                    or (lag + session.data.tmStatus[i].ballAge > 0.95)
                    or (session.data.tmStatus[i].ballAge < 0.0)
                    or (session.data.tmStatus[i].ballAge > 0.32)
                    or (not math.isfinite(session.data.tmStatus[i].ballRange))
                    or (session.data.tmStatus[i].ballRange >= closest)
                    or (
                        math.hypot(
                            session.data.tmStatus[i].ballVelocity.x,
                            session.data.tmStatus[i].ballVelocity.y,
                        )
                        >= 0.52
                    )
                    or (
                        not rules.placedBall(
                            frame.kind,
                            p,
                            frame.pitch,
                            frame.own,
                            observation_time,
                            session.restart_.placementEpoch,
                        )
                    )
                ):
                    continue
                observer = i + 1
                position = copy_value(p)
                stamp = observation_time
                closest = session.data.tmStatus[i].ballRange
        # A teammate may already have confirmed the placement and then
        # lost sight of it. Use that report only for the same restart and
        # only if it was sent after this release.
        if not frame.own and (not observer):
            freshest = float("inf")
            for i in frame.peers:
                lag = session.teamReportAge(session.data.tmStatus[i])
                if (
                    not session.data.tmStatus[i].modernRadio
                    or not session.data.tmStatus[i].trustedSourceTime
                    or (not team_play.upright(session.data.tmStatus[i].intent))
                    or (session.data.tmStatus[i].coordination.restart != frame.context)
                    or (not session.data.tmStatus[i].coordination.passOriginValid)
                    or (lag < 0.0)
                    or (lag > 1.6)
                    or (lag >= freshest)
                    or (
                        not rules.placedBall(
                            frame.kind,
                            session.data.tmStatus[i].coordination.passOrigin,
                            frame.pitch,
                            False,
                            frame.now - lag,
                            session.restart_.placementEpoch,
                        )
                    )
                ):
                    continue
                observer = i + 1
                position = copy_value(session.data.tmStatus[i].coordination.passOrigin)
                stamp = frame.now - lag
                freshest = lag
        if observer:
            session.restart_.anchor = copy_value(position)
            session.restart_.anchorKnown = True
            session.restart_.anchorTime = stamp
    # Once near the ball, prefer the taker's new view to a distant radio
    # report. If the location changed, both the route and offer must follow it.
    near_placement = bool(frame.placed_local and session.data.ball.range_ < 2.6)
    keep_offer = False
    if (
        frame.own
        and session.restart_.anchorKnown
        and (session.restart_.owner == frame.player or not session.restart_.owner)
        and (not session.restart_.readySince)
        and session.restart_.withdrawnAt < 0.
        and near_placement
        and (frame.seen_at > session.restart_.anchorTime)
    ):
        correction = team_play.distance(frame.ball, session.restart_.anchor)
        if correction > 0.24:
            # A closer camera view can refine the origin without changing
            # the advertised endpoint. Recheck the whole lane immediately.
            keep_offer = (
                session.config.k1Tactics
                and session.restart_.receiver
                and session.restart_.token
                and correction <= 0.40
                and abs(
                    team_play.angle(
                        geometry.bearing(frame.ball, session.restart_.target) - session.restart_.kickHeading
                    )
                )
                < 0.14
            )
            session.restart_.anchor = copy_value(frame.ball)
            session.restart_.anchorTime = frame.seen_at
            session.restart_.planAt = 0.0
            session.restart_.stagedAt = 0.0
            session.restart_.approachSide = 0
            session.restart_.approachProgressAt = 0.0
            if not keep_offer:
                session.restart_.offerSince = session.restart_.planChangedAt = 0.0
                session.restart_.receiver = session.restart_.token = 0
                session.data.teamIntent.offerTo = session.data.teamIntent.token = 0
        elif not session.restart_.token and (not session.restart_.stagedAt):
            session.restart_.anchor = team_play.Point(
                0.85 * session.restart_.anchor.x + 0.15 * frame.ball.x,
                0.85 * session.restart_.anchor.y + 0.15 * frame.ball.y,
            )
            session.restart_.anchorTime = frame.seen_at
    if not session.restart_.anchorKnown:
        # Search where this type can legally be placed. No player may kick
        # until the actual placed ball is observed and the referee releases STOP.
        if not frame.own and frame.goal_kick and not frame.stopped:
            _defend_unseen_goal_kick(session, frame.pitch, frame.robot)
            return False
        if (not frame.own and frame.released and session.config.k1Tactics
                and (frame.corner or frame.kind == rules.Kind_throwIn)):
            _defend_unseen_sideline(frame)
            return False
        if frame.own and frame.released and session.data.tmImAlive and session.data.upright:
            _search_placement(session, frame.peers, frame.pitch, frame.robot)
        return False
    return keep_offer
