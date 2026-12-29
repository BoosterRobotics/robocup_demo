"""Observation and geometry shared by the restart phases. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from dataclasses import dataclass

from .. import state
from .._runtime import copy_value
from ..utils import pass_plan, team_play
from ..utils import set_play as rules


def xy(p):
    return team_play.Point(p.x, p.y)


@dataclass(slots=True)
class RestartFrame:
    """One observation of the restart. Never store this on the session."""

    session: state.StrategyState
    peers: list[int]
    kind: int
    own: bool
    stopped: bool
    pitch: rules.Pitch
    local: bool
    team_ball: bool
    ball: team_play.Point
    robot: team_play.Point
    seen_at: float
    placed_local: bool

    @property
    def player(self):
        return self.session.config.playerId

    @property
    def keeper(self):
        return self.session.data.activeGoaliePlayerId

    @property
    def now(self):
        return self.session.nowSeconds

    @property
    def context(self):
        return self.session.data.teamCoordination.restart

    @property
    def released(self):
        return not self.stopped

    @property
    def corner(self):
        return self.kind == rules.Kind_corner

    @property
    def goal_kick(self):
        return self.kind == rules.Kind_goalKick

    @property
    def near_placement(self):
        return self.placed_local and self.session.data.ball.range_ < 2.6

    def face(self, point):
        data = self.session.data
        data.restartLook = state.Pose2D(point.x, point.y, 0.0)
        data.restartLookValid = True
        return pass_plan.faceBall(self.robot, point, data.robotPoseToField.theta)

    def same_restart(self, mate):
        age = self.session.teamReportAge(mate)
        return (
            mate.modernRadio
            and mate.coordination.restart == self.context
            and 0.0 <= age < 2.4
            and team_play.upright(mate.intent)
            and (
                not mate.coordination.passOriginValid
                or team_play.distance(mate.coordination.passOrigin, self.session.restart_.anchor) < 1.25
            )
        )


def observe(session, peers) -> RestartFrame:
    kind, own = session.restart_.kind, session.restart_.own
    stopped = session.restart_.restartingStop
    pitch = rules.Pitch.from_pitch(session.config.fieldDimensions)
    local = bool(
        session.match.ball_location_known
        and session.data.ballDetected
        and (session.msecsSince(session.data.ball.timePoint) >= 0.0)
        and (session.msecsSince(session.data.ball.timePoint) < 320.0)
    )
    team = bool(session.match.tm_ball_pos_reliable)
    ball = copy_value(xy(session.data.ball.posToField) if local else xy(session.data.tmBall.posToField))
    self_pose = xy(session.data.robotPoseToField)
    seen_at = session.data.ball.timePoint.seconds()
    released = not stopped
    placed_local = bool(
        released
        and local
        and (session.data.ballEstSpeed < 0.52)
        and rules.placedBall(kind, ball, pitch, own, seen_at, session.restart_.placementEpoch)
    )

    return RestartFrame(
        session, peers, kind, own, stopped, pitch, local, team, ball, self_pose, seen_at, placed_local
    )
