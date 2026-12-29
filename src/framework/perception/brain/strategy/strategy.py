"""Explicit 5v5 behavior composition. See LICENSE and LICENSE.bhuman."""

from . import active_player, receive_pass, set_play, team_play
from .state import (
    Ball, Config, FlightSample, IncomingPass, KickExecution, Match, OpenPassTelemetry,
    OpeningPass, PENALTY_NONE, Pitch, Point, Pose2D, Restart, Stamp, StrategyState,
    TMStatus, TeamData, decelerationMps2, Stamp_nanoseconds, Stamp_seconds,
    TeamData_teammateAt, bhumanBallUsable, flightObservation, msecsSince,
    strategyBallAge, teamReportAge, updateRelativePos,
)


# Retain the public state imports used by callers of the original strategy module.
__all__ = [
    "Strategy",
    "Ball",
    "Config",
    "FlightSample",
    "IncomingPass",
    "KickExecution",
    "Match",
    "OpenPassTelemetry",
    "OpeningPass",
    "PENALTY_NONE",
    "Pitch",
    "Point",
    "Pose2D",
    "Restart",
    "Stamp",
    "StrategyState",
    "TMStatus",
    "TeamData",
    "decelerationMps2",
    "Stamp_nanoseconds",
    "Stamp_seconds",
    "TeamData_teammateAt",
    "bhumanBallUsable",
    "flightObservation",
    "msecsSince",
    "strategyBallAge",
    "teamReportAge",
    "updateRelativePos",
]


class Strategy(StrategyState):
    """One owner for all mutable state. Importing a skill never patches a class."""

    updateSharedBall = team_play.updateSharedBall
    updateFieldIntercept = active_player.updateFieldIntercept
    electActivePlayer = active_player.electActivePlayer
    updatePassReception = receive_pass.updatePassReception
    updateSetPlay = set_play.updateSetPlay
    updateOpeningPass = team_play.updateOpeningPass
    updateTeamTactics = team_play.updateTeamTactics
