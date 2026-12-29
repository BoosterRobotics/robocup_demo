"""Pass lifecycle shared by open play and both kinds of restart.

A proposed packet is not a transmission. A model start is not evidence of
a launch. The receiving player's control acknowledgement is a third event.
"""

from dataclasses import dataclass
from enum import Enum

from .policy import validity
from .utils import team_play


class Phase(str, Enum):
    IDLE = "idle"
    PLANNING = "planning"
    OFFERED = "offered"
    READY = "ready"
    COMMITTED = "committed"
    EXECUTING = "executing"
    FLIGHT = "flight"
    RECEIVED = "received"
    CANCELLED = "cancelled"
    FAILED = "failed"


def next_token(session):
    """Reserve 23 non-overlapping tokens per player; opening tokens are separate."""
    token = 1 + (session.config.playerId - 1) * 23 + session.teamPassSequence_ % 23
    session.teamPassSequence_ += 1
    return token


def ack_reason(session, receiver, token, deadline, *, since=None):
    if not token or not 1 <= receiver <= 5:
        return "no_offer"
    mate = session.data.tmStatus[receiver - 1]
    reason = validity(session, mate).rejection(deadline)
    if reason:
        return reason
    if mate.waitingForKickoff:
        return "waiting_for_kickoff"
    transfer = getattr(session, "transfer", None)
    if transfer is None or (transfer.receiver, transfer.token) != (receiver, token):
        return "no_offer"
    if transfer.sent_at is None:
        return "unsent"
    if mate.clock_status == "offset" and (mate.clock.samples < 2 or mate.clock.spread > 15_000_000):
        return "clock"
    if transfer.receiver_origin is not None and mate.origin_epoch != transfer.receiver_origin:
        return "receiver_relocalized"
    if transfer.receiver_session and mate.radioSequence.session == transfer.receiver_session:
        if mate.radioSequence.last == transfer.previous_sequence:
            return "before_offer"
    if transfer.origin_epoch != session.origin_epoch:
        return "origin_changed"
    if transfer.receiver_session and transfer.receiver_session != mate.radioSequence.session:
        return "receiver_restarted"
    since = transfer.sent_at if since is None else max(since, transfer.sent_at)
    if mate.timeLastCom.value < since or (mate.modernRadio and mate.timeLastCom.value == transfer.sent_at):
        return "before_offer"
    if team_play.acknowledged(mate.intent) != token:
        return "token_mismatch"
    return ""


def observes_possession(session, receiver, token, deadline, since):
    """Spectators may release a lane but cannot authorize a kick on someone else's offer."""
    if not token or not 1 <= receiver <= 5:
        return False
    mate = session.data.tmStatus[receiver - 1]
    return (
        not mate.waitingForKickoff and not validity(session, mate).rejection(deadline)
        and mate.timeLastCom.value > since
        and team_play.acknowledged(mate.intent) == token
        and team_play.possession(mate.intent)
    )


def has_possession(session, receiver, token, deadline):
    return not ack_reason(session, receiver, token, deadline) and team_play.possession(
        session.data.tmStatus[receiver - 1].intent
    )


@dataclass
class PassSession:
    receiver: int = 0
    token: int = 0
    phase: Phase = Phase.IDLE
    since: float = 0.0
    sent_at: float | None = None
    reason: str = ""
    origin_epoch: int = 0
    receiver_session: int = 0
    receiver_origin: int | None = None
    previous_sequence: int = 0

    def transition(self, phase, now, reason=""):
        if phase != self.phase:
            self.since = now
        self.phase, self.reason = phase, reason

    def sent(self, session, intent):
        if self.receiver and (intent.offerTo, intent.token) == (self.receiver, self.token):
            peer = session.data.tmStatus[self.receiver - 1]
            run = peer.radioSequence.session
            if (
                self.sent_at is None
                or (self.receiver_session and run != self.receiver_session)
                or self.receiver_origin != peer.origin_epoch
            ):
                self.sent_at = session.nowSeconds
                self.receiver_origin = peer.origin_epoch
                self.previous_sequence = peer.radioSequence.last
            self.receiver_session = run
            if self.phase == Phase.PLANNING:
                self.transition(Phase.OFFERED, session.nowSeconds, "awaiting_reply")

    def update(self, session, decision):
        from .match_frame import Action_kick

        now = session.nowSeconds
        out = session.outgoing
        intent = out.intent
        if self.phase == Phase.IDLE and not intent.offerTo:
            return
        same = (self.receiver, self.token, self.origin_epoch) == (
            intent.offerTo,
            intent.token,
            session.origin_epoch,
        )
        if self.phase == Phase.RECEIVED:
            # A repeated flight announcement cannot start a second transfer.
            if same or (not intent.offerTo and now - self.since < 0.5):
                return
            self.receiver = self.token = self.receiver_session = 0
            self.sent_at = None
            self.transition(Phase.IDLE, now)
        if self.receiver and self.phase == Phase.FLIGHT and self.origin_epoch == session.origin_epoch:
            if self.sent_at is not None and has_possession(
                session, self.receiver, self.token, session.policy.receiver_age
            ):
                self.transition(Phase.RECEIVED, now)
                if same or not intent.offerTo:
                    return
        if not intent.offerTo or not intent.token:
            if self.receiver:
                phase = Phase.FAILED if self.phase == Phase.FLIGHT else Phase.CANCELLED
                self.transition(phase, now, session.delivery_reject or session.pass_end_reason or "withdrawn")
                self.receiver = self.token = self.receiver_session = 0
                self.sent_at = None
            elif now - self.since >= 0.5:
                self.transition(Phase.IDLE, now)
            return
        if not same:
            self.receiver, self.token = intent.offerTo, intent.token
            self.receiver_session = 0
            self.origin_epoch, self.sent_at = session.origin_epoch, None
            self.since = now
            self.transition(Phase.PLANNING, now, "awaiting_send")
        if team_play.inFlight(intent):
            self.transition(Phase.FLIGHT, now)
        elif (
            out.status.passArmed and session.adoptedKick.token == self.token and session.adoptedKick.start_ns
        ):
            self.transition(Phase.EXECUTING, now)
        elif decision.token == self.token and decision.action == Action_kick:
            self.transition(Phase.COMMITTED, now)
        elif self.sent_at is not None:
            deadline = (
                session.policy.opening_ack_age
                if session.openingPass_.receiver == self.receiver
                else session.policy.receiver_age
            )
            reason = ack_reason(session, self.receiver, self.token, deadline, since=self.sent_at)
            self.transition(Phase.OFFERED if reason else Phase.READY, now, reason)
