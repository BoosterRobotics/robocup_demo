"""Python implementation of radio_budget. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from ._runtime import (
    Record,
    clamp,
    copy_value,
    dataclass,
    divide,
    field,
    math,
)
from ..reference_perception.physics import ROLL_DECELERATION
from .utils import team_play as _utils_team_play
from .utils import team_radio as _utils_team_radio
from .utils import team_radio_budget as _utils_team_radio_budget


def _on_ball(s):
    return (s.clockKind == 2 and s.alive and s.active and s.status.poseValid
            and _utils_team_play.upright(s.intent)
            and s.ballSeen and s.ballKnown and not s.status.ballDisappeared
            and s.ballAge <= .23 and s.ballRange < 1.1)


def _urgent_change(s, previous):
    # Releases matter as much as new claims: a delayed heartbeat otherwise
    # lets another player yield to someone who has already turned away.
    released = _on_ball(previous) and not s.active
    fallen = (previous.alive and _utils_team_play.upright(previous.intent)
              and not _utils_team_play.upright(s.intent))
    recovered = (previous.session and s.alive and s.status.poseValid
                 and _utils_team_play.upright(s.intent)
                 and (not previous.alive or not _utils_team_play.upright(previous.intent)))
    return s.clockKind == 2 and (released or fallen or recovered)


@dataclass
class Radio(Record):
    referee: _utils_team_radio_budget.RefereeBudget = field(
        default_factory=lambda: _utils_team_radio_budget.RefereeBudget()
    )
    retry: _utils_team_radio.PassRetry = field(
        default_factory=lambda: _utils_team_radio.PassRetry()
    )
    repeating: bool = False
    claim_at: float = -1.
    release_at: float = -1.
    response_at: float = -1.
    repeat_response: bool = False
    whistle_sends: int = 0
    sent: int = 0
    budget: _utils_team_radio_budget.Budget = field(
        default_factory=lambda: _utils_team_radio_budget.Budget()
    )
    previous: _utils_team_radio.Snapshot = field(
        default_factory=lambda: _utils_team_radio.Snapshot()
    )
    current: _utils_team_radio.Snapshot = field(
        default_factory=lambda: _utils_team_radio.Snapshot()
    )
    sentAt: float = -10.0
    changedAt: float = -1.0


def sent(radio, now):
    # Retry ACK/withdrawal once, measured from the successful datagram.
    # A failed or budget-suppressed send must not consume the retry.
    new, old = radio.current, radio.previous
    radio.whistle_sends = radio.whistle_sends + 1 if new.strongWhistle else 0
    if ((new.intent.readyToken != old.intent.readyToken and
         (_utils_team_play.acknowledged(new.intent) or _utils_team_play.acknowledged(old.intent)))
            or (old.intent.offerTo and not new.intent.offerTo)):
        radio.response_at = now
    elif radio.repeat_response or new.intent.offerTo or not new.alive:
        radio.response_at = -1.
    # One confirmation of a newly won close contest. Any intervening
    # successful broadcast already contains the same claim or its withdrawal.
    radio.claim_at = now if (new.alive and new.active and new.ballSeen and new.ballRange < 1.1
                             and not new.intent.offerTo and (not old.active or old.ballRange >= 1.3)) else -1.
    # A very recent claim can outlive a lost withdrawal. Repeat the release
    # only once; any successful intervening packet carries the new state.
    radio.release_at = now if (_on_ball(old) and not new.active and now - radio.sentAt < .50) else -1.
    radio.previous = copy_value(new)
    radio.sentAt = now
    radio.changedAt = -1.0
    radio.sent += 1
    radio.retry.sentReport(
        radio.current.intent, radio.current.status, now, radio.repeating
    )


def due(
    radio,
    packet,
    size,
    now,
    lastTeam,
    received,
    reported,
    playing,
    firstHalf,
    remaining,
    player,
    arrival,
    number,
    state,
    phase,
    stopped,
    penalized,
    scoreless,
    acknowledged,
    *, decoded=None, deceleration=ROLL_DECELERATION,
):
    s = decoded if decoded is not None else _utils_team_radio.Snapshot()
    if decoded is None and size and not _utils_team_radio.decode(packet, size, s):
        return False
    radio.current = s
    hasReport = bool(reported >= 0)
    counted = radio.sent + received
    if hasReport:
        next_ = _utils_team_radio_budget.RefereeBudget()
        next_.receivedAt = arrival
        next_.packetNumber = number
        next_.firstHalf = bool(firstHalf)
        next_.packets = reported
        next_.seconds = remaining
        next_.roster = 5
        next_.countedAtReceipt = counted
        next_.state = int(state)
        next_.phase = int(phase)
        next_.stopped = bool(stopped)
        next_.scoreless = bool(scoreless)
        next_.penalized = bool(penalized)
        radio.referee.accept(next_)
    radio.budget.update(radio.referee, counted)
    radio.repeating = bool(playing and not stopped and radio.retry.due(s.intent, s.status, now, acknowledged))
    previous = radio.previous
    close = playing and not stopped and s.alive and s.active and s.ballSeen and s.ballRange < 1.1
    repeat_release = (playing and not stopped and s.alive and not s.active and s.clockKind == 2
                      and radio.release_at >= 0. and 0. <= now - radio.release_at <= .40
                      and radio.budget.remaining > radio.budget.ordinaryFloor(5, False))
    radio.repeat_response = bool(
        playing and not stopped and s.alive and not s.intent.offerTo
        and s.intent.readyToken == previous.intent.readyToken and radio.response_at >= 0.
        and .30 <= now - radio.response_at <= .75)
    # Share the first two retries with normal traffic (including the pass
    # invitation). Only successful sends count, and retries cannot consume
    # the priority reserve. The observer bounds the entire burst to 1.4 s.
    repeat_whistle = (playing and not stopped and s.strongWhistle and s.clockKind == 2
                      and 0 < radio.whistle_sends < 3 and now - radio.sentAt >= .30
                      and radio.budget.remaining > radio.budget.ordinaryFloor(5, False))
    urgent = (
        radio.repeating or radio.repeat_response or repeat_release
        or (close and not s.intent.offerTo and radio.claim_at >= 0. and .30 <= now-radio.claim_at <= .60
            and radio.budget.remaining > radio.budget.ordinaryFloor(5, False))
        # Do not wait for the ordinary pose heartbeat when a player
        # actually reaches the ball. Respect all referee budget floors.
        or (close and (not previous.active or previous.ballRange >= 1.3) and now - radio.sentAt >= .30)
        or (playing and not stopped and _urgent_change(s, previous))
        or (previous.alive and not s.alive)
        or (previous.active and previous.ballKnown and s.status.ballDisappeared
            and not previous.status.ballDisappeared)
        or (s.whistle and not previous.whistle) or repeat_whistle
        or (s.alive and s.clockKind == 2 and s.waitingForKickoff != previous.waitingForKickoff)
        or _utils_team_radio.passEvent(s.intent, s.status, previous.intent, previous.status)
        or s.status.restart != previous.status.restart
        or (s.status.restartCommitted and not previous.status.restartCommitted)
        or (s.intent.readyToken and s.intent.readyToken != previous.intent.readyToken)
    )

    def end(p):
        return _utils_team_play.advanceBall(
            p.ball,
            p.ballVelocity,
            divide(math.hypot(p.ballVelocity.x, p.ballVelocity.y), deceleration),
            deceleration,
        )

    changed = bool(
        s.alive != previous.alive
        or _utils_team_play.upright(s.intent) != _utils_team_play.upright(previous.intent)
        or s.status.poseValid != previous.status.poseValid
        or s.status.taker != previous.status.taker
        or s.status.restartCommitted != previous.status.restartCommitted
        or s.status.ballDisappeared != previous.status.ballDisappeared
        or s.status.passFinalStep != previous.status.passFinalStep
        or s.active != radio.previous.active
        or s.ballSeen != radio.previous.ballSeen
        or s.kicking != radio.previous.kicking
        or (s.intent.offerTo != radio.previous.intent.offerTo)
        or (s.clockKind == 1 and not s.intent.offerTo
            and _utils_team_play.studioRunMarker in (s.intent.targetX, previous.intent.targetX)
            and (s.intent.targetX, s.intent.targetY) != (previous.intent.targetX, previous.intent.targetY))
        or (
            s.intent.offerTo
            and (
                s.intent.token != radio.previous.intent.token
                or _utils_team_play.distance(
                    _utils_team_play.target(s.intent),
                    _utils_team_play.target(radio.previous.intent),
                )
                > 0.4
            )
        )
        or (s.intent.tactic != radio.previous.intent.tactic)
        or (s.status.mirror != radio.previous.status.mirror)
        or (s.status.assignedMirror != radio.previous.status.assignedMirror)
        or (s.status.assignedTactic != radio.previous.status.assignedTactic)
        or (s.status.outlet != radio.previous.status.outlet)
        or (_utils_team_play.distance(s.pose, radio.previous.pose) > 0.35)
        or (abs(_utils_team_play.angle(s.yaw - radio.previous.yaw)) > 0.4)
        or (s.keeper != radio.previous.keeper)
        or (
            s.ballSeen
            and radio.previous.ballSeen
            and (
                _utils_team_play.distance(end(s), end(radio.previous))
                > 0.35 + 0.035 * max(s.ballRange, radio.previous.ballRange)
            )
        )
    )
    if not changed:
        radio.changedAt = -1.0
    elif radio.changedAt < 0.0:
        radio.changedAt = now
    delay = .08 + .42 * (clamp(s.ballRange / 6., 0., 1.) if s.ballKnown else 1.)
    return radio.budget.due(
        now, now - radio.sentAt, now - lastTeam,
        s.active != previous.active or (changed and now - radio.changedAt > delay),
        urgent, 5, player, s.sequence, False,
        onBall=close and _on_ball(s) and not s.intent.offerTo,
    )
