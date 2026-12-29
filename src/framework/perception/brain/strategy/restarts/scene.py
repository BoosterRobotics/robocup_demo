"""Separate visible bodies, passing lanes and potential receivers. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .._runtime import clamp, copy_value
from ..utils import set_play as rules
from ..utils import team_play
from ..utils.play_ball import geometry, team_colors, types
from .lineup import Layout, Lineup
from .model import RestartFrame, xy


@dataclass(slots=True)
class Scene:
    pass_field: types.Field
    mates: list[types.Mate]
    teammate_poses: list[team_play.Point]
    obstacles: list[team_play.Point]
    static_bodies: list[types.Obstacle]
    racing_rivals: list[team_play.Point]
    restart_receivers: list[team_play.Point]
    exit_challengers: list[types.Obstacle]
    wall: team_play.Point | None


@dataclass(slots=True)
class Attention:
    focus: team_play.Point
    look: team_play.Point
    heading: float
    recent: bool
    track_movement: bool


def focus_ball(frame: RestartFrame, layout: Layout) -> Attention:
    session = frame.session
    # RatingRole faces the latest trusted ball from the robot, not from
    # its destination. Fall back to the placed restart ball.
    recent = bool(
        session.match.ball_location_known
        and session.msecsSince(session.data.ball.timePoint) < 1000.0
        and (team_play.distance(xy(session.data.ball.posToField), session.restart_.anchor) < 0.85)
    )
    focus = copy_value(
        xy(session.data.ball.posToField)
        if recent
        else (
            frame.ball
            if frame.team_ball and team_play.distance(frame.ball, session.restart_.anchor) < 0.85
            else session.restart_.anchor
        )
    )
    track_restart_ball = bool(
        (frame.corner or frame.goal_kick or frame.kind == rules.Kind_throwIn)
        and (not frame.own)
        and frame.released
        and frame.local
        and rules.restartBallLeaving(
            session.restart_.anchor,
            frame.ball,
            team_play.Point(session.data.ballEstVelX, session.data.ballEstVelY),
            session.strategyBallAge(),
            frame.pitch,
        )
    )
    cover_slot = layout.slot_for(frame.player)
    if (
        not frame.corner
        or frame.own
        or (not frame.released)
        or (frame.player == frame.keeper)
        or (frame.player == session.restart_.wallPlayer)
        or (cover_slot != session.cornerSecondBall_.slot)
    ):
        session.cornerSecondBall_ = rules.CornerSecondBall()
    look = copy_value(frame.ball if track_restart_ball else focus)
    face_heading = frame.face(look)
    return Attention(focus, look, face_heading, recent, track_restart_ball)


def inspect_lane(frame: RestartFrame, ball, pose_error, wait, scene: Scene):
    """Check the receiver and the inside lane, returning to the ball between glances."""
    session, plan = frame.session, frame.session.restart_
    if (not (frame.goal_kick or frame.corner or frame.kind == rules.Kind_throwIn)
            or not frame.placed_local or pose_error >= .40 or session.data.ballEstSpeed >= .30):
        return
    robot = frame.robot
    bearing = geometry.bearing(robot, ball)
    half_view = session.config.cameraHalfView
    limit = (math.radians(25.) if half_view is None
             else clamp(half_view - math.radians(10.), 0., math.radians(35.)))
    target = plan.target
    distance = session.data.ball.range_
    if session.config.k1Tactics and plan.stagedAt:
        # Looking only at the 0.55 m ball cropped shirts at the top of the
        # image. Keep the bearing within the camera margin and raise the view
        # for half a second, including when a pass has not yet been offered.
        if (wait % 1. >= .50 or frame.now - frame.seen_at > .20 or plan.withdrawnAt >= 0.
                or not session.config.motionReady or plan.secondsRemaining <= 7):
            return
        if int(wait) % 2 == 0:
            mates = [m for m in scene.mates if m.available and not m.keeper]
            if mates:
                target = min(mates, key=lambda m: (
                    m.id_ != plan.receiver, team_play.distance(m.position, ball))).position
        distance = max(1.35, distance)
    elif not plan.receiver:
        return
    lane = geometry.bearing(robot, target)
    glance = clamp(team_play.angle(lane - bearing) * .5, -limit, limit)
    frame.face(geometry.polar(robot, distance, bearing + glance))


def observe_players(frame: RestartFrame, lineup: Lineup) -> Scene:
    session = frame.session
    pass_field = types.Field.from_pitch(session.config.fieldDimensions)
    mates = []
    teammate_poses = []
    obstacles = []
    static_bodies = []
    racing_rivals = []
    restart_receivers = []
    exit_challengers = []
    for p in lineup.players:
        if p.id_ == frame.player:
            continue
        if (
            not session.data.tmStatus[p.id_ - 1].coordination.poseValid
            or session.teamReportAge(session.data.tmStatus[p.id_ - 1]) < 0.0
            or session.teamReportAge(session.data.tmStatus[p.id_ - 1]) > 3.6
        ):
            continue
        estimate = session.world.teammate(p.id_)
        if estimate is None:
            continue
        position = xy(estimate)
        teammate_poses.append(position)
        mates.append(
            types.Mate(
                p.id_,
                copy_value(position),
                bool(p.id_ == frame.keeper),
                bool(
                    estimate.stamp >= frame.now - session.policy.receiver_age
                    and session.data.tmStatus[p.id_ - 1].trustedSourceTime
                    # Reserve an agreed slot through a short pose reset.
                    # Delivery still requires a confirmed current pose.
                    and (estimate.trusted or p.id_ == session.restart_.receiver)
                    and team_play.supported(session.data.tmStatus[p.id_ - 1].intent)
                ),
                session.world.lead(p.id_),
            )
        )
    # Posts block the physical lane but never run an interception race.
    for obj in session.data.robots:
        if obj.post and 0.0 <= session.msecsSince(obj.timePoint) <= 550.0:
            pos = xy(obj.posToField)
            obstacles.append(pos)
            static_bodies.append(types.Obstacle(pos, 0.18))
    for o, p, age_s, shirt in session.world.observations:
        if o.fallen or o.label == "FallenRobot":
            if age_s <= 2.:
                obstacles.append(p)
                static_bodies.append(types.Obstacle(p, 2*max(.42,o.posToField.z), age_s))
            continue
        opponent = shirt == team_colors.Shirt_opponent
        # A brief look back at the ball must not erase a defender just
        # seen on the intended route. Do not extrapolate their speed.
        recent_marker = (frame.own and session.config.k1Tactics and opponent
                         and frame.player == session.restart_.owner and o.sightings >= 3
                         and o.confidence >= 60. and not o.expected_misses and age_s <= .90)
        if age_s > .55 and not recent_marker:
            continue
        age = age_s * 1000.0
        if (
            frame.own
            and frame.player == session.restart_.owner
            and opponent
            and o.label != "FallenRobot"
            and age <= 450.0
            and o.confidence >= 50.0
            and team_play.distance(p, frame.ball) <= 1.35
        ):
            exit_challengers.append(types.Obstacle(p, age=age * 0.001))
        if (
            not frame.own
            and (frame.kind == rules.Kind_throwIn or frame.corner)
            and opponent
            and o.label != "FallenRobot"
            and math.isfinite(o.confidence)
            and o.confidence >= 50.0
        ):
            restart_receivers.append(copy_value(p))

        if opponent or (not o.teammate and all(team_play.distance(t, p) >= 0.46 for t in teammate_poses)):
            obstacles.append(p)
            # Unmatched own shirts still occupy space; they do not sprint
            # to intercept the receiver. Unknown shirts remain rivals.
            if shirt == team_colors.Shirt_own and o.confidence >= 50.0:
                static_bodies.append(types.Obstacle(p, 0.36))
            else:
                racing_rivals.append(p)
    wall = None
    if frame.own and frame.goal_kick and (frame.player == session.restart_.owner):
        wall = rules.opponentGoalKickWall(session.restart_.anchor, frame.pitch)
        obstacles.append(wall)
    return Scene(
        pass_field,
        mates,
        teammate_poses,
        obstacles,
        static_bodies,
        racing_rivals,
        restart_receivers,
        exit_challengers,
        wall,
    )
