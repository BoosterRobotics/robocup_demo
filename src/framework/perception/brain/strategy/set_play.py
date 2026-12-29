"""Restart lifecycle and phase ordering. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from . import state
from ._runtime import copy_value
from .restarts.departure import can_continue
from .restarts.lineup import assign_slots, assign_taker, assign_wall, collect
from .restarts.model import observe
from .restarts.placement import locate
from .restarts.scene import focus_ball, observe_players
from .restarts.support import position
from .restarts.taker import KickPlanner
from .utils import bhuman_play_ball, restart_touch
from .utils import set_play as rules


def _finish(session, peers, kind, playing, stopped) -> None:
    """Carry over touch protection and any in-flight pass, then reset the restart."""
    now = session.nowSeconds
    if session.restart_.kind == rules.Kind_none:
        return
    if (
        kind == rules.Kind_none
        and session.restart_.kind == rules.Kind_corner
        and (not session.restart_.own)
        and playing
        and (not stopped)
        and session.restart_.anchorKnown
    ):
        session.cornerSecondBall_.release(now)
    else:
        session.cornerSecondBall_ = rules.CornerSecondBall()
    # v20 can release the ball after a soft touch that never crosses
    # the local displacement threshold. Treat an early BALL_FREE
    # as a touch for the taker's double-touch guard, not as a pass.
    referee_touch = bool(
        kind == rules.Kind_none
        and playing
        and (not stopped)
        and (session.restart_.readySince > 0.0 or session.restart_.withdrawalExecuted)
        and (session.restart_.secondsRemaining > 2)
    )
    if (
        session.restart_.own
        and session.restart_.owner == session.config.playerId
        and (session.restart_.departed or referee_touch)
        and session.data.penalty[: min(session.config.numOfPlayers, 5)].count(state.PENALTY_NONE) >= 3
        # readPeer already excludes self, penalized players and stale or
        # unavailable reports. Only a live field teammate can take over.
        and any(i + 1 != session.data.activeGoaliePlayerId for i in peers)
    ):
        session.restartTouch_.begin()
    # BALL_FREE can arrive while the pass is still rolling. Keep
    # broadcasting the same flight token for the receiving skill.
    if (
        session.restart_.own
        and session.restart_.passLaunched
        and session.restart_.token
        and (session.restart_.owner == session.config.playerId)
    ):
        session.restartPassOrigin_ = copy_value(session.restart_.anchor)
        session.restartPassUntil_ = max(session.restartPassUntil_, now + 1.4)
    elif session.restart_.own and session.restart_.owner == session.config.playerId:
        session.data.teamIntent.offerTo = 0
    session.restart_ = state.Restart()


def _begin(session, peers) -> bool:
    coordination = session.data.teamCoordination
    coordination.outlet = coordination.taker = coordination.restart = 0
    coordination.restartCommitted = False
    kind = session.data.restartKind
    now = session.nowSeconds
    stopped = bool(session.match.gc_play_stopped or session.match.gc_game_sub_state == "STOP")
    playing = session.match.gc_game_state == "PLAY"
    own = bool(session.match.gc_is_sub_state_kickoff_side)
    session.data.restartPlan = playing and kind not in (rules.Kind_none, rules.Kind_penalty)
    session.data.restartStagingWaypoint = session.data.restartReceiving = False
    session.data.restartDirect = session.data.restartKick = session.data.restartMove = False
    session.data.restartLookValid = False
    session.data.restartTarget = state.Pose2D()
    session.data.restartLook = state.Pose2D()
    if not session.data.restartPlan:
        _finish(session, peers, kind, playing, stopped)
        return False
    if (
        session.restart_.kind != kind
        or session.restart_.own != own
        or (stopped and (not session.restart_.restartingStop))
    ):
        session.cornerSecondBall_ = rules.CornerSecondBall()
        session.restart_ = state.Restart()
        session.restartPositionRole_.reset()
        session.restart_.kind = kind
        session.restart_.own = bool(own)
        session.restartTouch_ = restart_touch.Guard()
        session.data.teamIntent.offerTo = 0
        session.openPass_ = state.OpenPassTelemetry()
        session.playBall_ = bhuman_play_ball.PlayBall()
        session.restartPassUntil_ = 0.0
    context = int(kind) + (8 if own else 0)
    session.data.teamCoordination.restart = context
    session.restart_.restartingStop = bool(stopped)
    session.restart_.secondsRemaining = session.match.gc_secondary_time
    if not stopped and (session.restart_.unpaused == 0.0):
        session.restart_.unpaused = now
        session.restart_.placementEpoch = now
    if not stopped and now - session.restart_.unpaused < 0.12:
        return False
    return True


def updateSetPlay(session, peers):
    """Advance a single restart without retaining per-frame objects."""
    if not _begin(session, peers):
        return
    frame = observe(session, peers)
    keep_offer = locate(frame)
    if not session.restart_.anchorKnown:
        return

    lineup = collect(frame)
    if not frame.own:
        assign_wall(frame, lineup)
    layout = assign_slots(frame, lineup)
    attention = focus_ball(frame, layout)
    if not assign_taker(frame, lineup, layout):
        return

    if not frame.own or frame.player != session.restart_.owner:
        position(frame, layout, observe_players(frame, lineup), attention)
        return
    if not can_continue(frame):
        return
    if session.restart_.readySince:
        # Aim is frozen. Departure above and the per-tick delivery guard
        # still inspect live observations; no need to solve staging again.
        session.restart_.restartGate = "committed"
        session.data.restartKick = bool(session.bhumanBallUsable())
        session.data.restartDirect = session.restart_.direct
        return
    KickPlanner(frame, layout, observe_players(frame, lineup)).update(keep_offer)
