"""Fuse source-timed reports and update the team ball once per frame. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from ._runtime import copy_value, math
from . import state as _strategy
from .utils import team_play as _utils_team_play
from .utils import team_world as _utils_team_world


def point(p):
    return _utils_team_play.Point(p.x, p.y)


def updateSharedBall(self, peers):
    reports = []
    selfLag = self.msecsSince(self.data.sendTime) * 0.001
    # Negative evidence can arrive between broadcasts. Once withdrawn,
    # only confirmSend can contribute a new self observation to consensus.
    if self.ballVisibility_.disappeared() or not self.match.ball_location_known or self.match.ball_out:
        self.data.sentBallKnown = False
    if (
        self.data.sentBallKnown
        and self.data.tmImAlive
        and self.data.upright
        and (self.data.sendTime.nanoseconds() > 0)
        and (selfLag >= 0.0)
        and self.world.accepts_ball(self.data.sendTime.value - self.data.sentBall.age)
        and not self.data.sentTeamCoordination.ballDisappeared
    ):
        sent = self.data.sentBall
        reports.append(_utils_team_world.BallReport(
            sent.player, sent.position, sent.velocity, sent.age + selfLag, selfLag,
            sent.range_, sent.confidence, sent.field_variance,
        ))
    for i in peers:
        mate = self.data.tmStatus[i]
        if not self.world.accepts_report_ball(mate):
            continue
        if not _utils_team_play.upright(mate.intent):
            continue
        lag = self.teamReportAge(mate)
        reports.append(_utils_team_world.BallReport(
            i + 1, point(mate.ballPosToField), mate.ballVelocity, mate.ballAge + lag,
            lag, mate.ballRange, mate.ballConfidence, mate.field_variance,
        ))
    fused = _utils_team_world.fuseBall(
        reports,
        _utils_team_play.Point(
            self.config.fieldDimensions.length * 0.5,
            self.config.fieldDimensions.width * 0.5,
        ),
        self.decelerationMps2,
    )
    known = bool(fused.sources > 0)
    self.data.teamBallAge = fused.age
    self.data.teamBallSources = fused.sources
    self.data.teamBallSamples = fused.samples
    self.data.teamBallVariance = fused.variance
    self.data.teamBallConfidence = fused.confidence
    self.data.teamBallAmbiguous = fused.ambiguous
    self.data.tmBallVelocity = fused.velocity
    self.match.tm_ball_pos_reliable = bool(known)
    if not known:
        self.data.tmBall = _strategy.Ball()
        return
    self.data.tmBall.posToField = _strategy.Point(
        fused.position.x, fused.position.y, 0.0
    )
    self.updateRelativePos(self.data.tmBall)
    if not self.match.ball_location_known:
        self.data.ball.posToField = copy_value(self.data.tmBall.posToField)
        self.updateRelativePos(self.data.ball)
        self.data.robotBallAngleToField = math.atan2(
            fused.position.y - self.data.robotPoseToField.y,
            fused.position.x - self.data.robotPoseToField.x,
        )
