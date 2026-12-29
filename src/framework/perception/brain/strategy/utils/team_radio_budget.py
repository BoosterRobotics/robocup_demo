"""Python implementation of utils/team_radio_budget. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from .._runtime import (
    Record,
    clamp,
    copy_value,
    dataclass,
    deref,
    divide,
    field,
    math,
    replace,
    trunc_div,
)

MatchState_initial = 0
MatchState_ready = 1
MatchState_set = 2
MatchState_playing = 3
MatchState_finished = 4
MatchPhase_regulation = 0
MatchPhase_shootout = 1
MatchPhase_extraTime = 2
MatchPhase_timeout = 3
RefereeBudget_maxAge = 3.0
RefereeBudget_resyncPairMaxGap = 1.5


@dataclass
class RefereeBudget(Record):
    receivedAt: float = -1.0
    simulationReceivedAt: float = -1.0
    countedAtReceipt: int = 0
    packets: int = -1
    seconds: int = 0
    roster: int = 0
    packetNumber: int = 0
    state: object = field(default_factory=lambda: MatchState_initial)
    phase: object = field(default_factory=lambda: MatchPhase_regulation)
    firstHalf: bool = True
    penalized: bool = False
    stopped: bool = False
    scoreless: bool = False
    resynchronized: bool = False
    candidateTime_: float = -1.0
    candidateBalance_: int = 0
    candidatePacket_: int = 0
    candidatePhase_: object = field(default_factory=lambda: MatchPhase_regulation)
    candidateFirstHalf_: bool = True

    def competitive(self):
        return bool(
            self.phase == MatchPhase_regulation or self.phase == MatchPhase_extraTime
        )

    def counted(self):
        return bool(
            self.competitive()
            and (
                self.state == MatchState_ready
                or self.state == MatchState_set
                or self.state == MatchState_playing
            )
        )

    def fresh(self, now, simulationNow=-1.0):
        if self.receivedAt < 0.0 or now < self.receivedAt:
            return False
        if simulationNow < 0.0 or self.simulationReceivedAt < 0.0:
            return bool(now - self.receivedAt <= RefereeBudget_maxAge)
        return bool(
            simulationNow >= self.simulationReceivedAt
            and simulationNow - self.simulationReceivedAt <= RefereeBudget_maxAge
            and (now - self.receivedAt <= 5.0)
        )

    def startsMatchAfter(self, old):
        return bool(
            self.phase == MatchPhase_regulation
            and self.firstHalf
            and (self.state == MatchState_initial)
            and self.scoreless
            and (self.seconds >= 600)
            and (self.packets == 12000)
            and (old.state == MatchState_finished)
            and (not old.firstHalf or old.phase == MatchPhase_shootout)
        )

    def accept(self, next_):
        if (
            next_.roster <= 0
            or next_.packets < 0
            or next_.receivedAt <= self.receivedAt
        ):
            return False
        reacquired = False
        if self.receivedAt >= 0.0 and (not next_.startsMatchAfter(deref(self))):
            advance = next_.packetNumber - self.packetNumber & 255
            gap = (
                next_.simulationReceivedAt - self.simulationReceivedAt
                if self.simulationReceivedAt >= 0.0
                and next_.simulationReceivedAt >= 0.0
                else next_.receivedAt - self.receivedAt
            )
            if gap > RefereeBudget_maxAge or next_.receivedAt - self.receivedAt > 5.0:
                # After a long dropout an 8-bit packet number no longer
                # identifies the epoch. Require a pair of advancing reports
                # to resume, rather than making one delayed report current.
                step = next_.packetNumber - self.candidatePacket_ & 255
                if (
                    self.candidateTime_ >= 0.0
                    and next_.receivedAt - self.candidateTime_
                    <= RefereeBudget_resyncPairMaxGap
                    and (step > 0)
                    and (step <= 8)
                    and (next_.packets <= self.candidateBalance_)
                    and (next_.phase == self.candidatePhase_)
                    and (next_.firstHalf == self.candidateFirstHalf_)
                ):
                    reacquired = True
                else:
                    if (
                        self.candidateTime_ < 0.0
                        or step
                        or next_.receivedAt - self.candidateTime_ > RefereeBudget_maxAge
                    ):
                        self.candidateTime_ = next_.receivedAt
                        self.candidatePacket_ = next_.packetNumber
                        self.candidateBalance_ = next_.packets
                        self.candidatePhase_ = next_.phase
                        self.candidateFirstHalf_ = bool(next_.firstHalf)
                    return False
            elif not advance or advance >= 128:
                return False
        # duplicates and older UDP reports
        replace(self, copy_value(next_))
        self.resynchronized = bool(reacquired)
        return True


RefereeBudget.maxAge = RefereeBudget_maxAge
RefereeBudget.resyncPairMaxGap = RefereeBudget_resyncPairMaxGap
RefereeBudget_competitive = RefereeBudget.competitive
RefereeBudget_counted = RefereeBudget.counted
# stop as well if the simulator clock itself gets stuck
RefereeBudget_fresh = RefereeBudget.fresh
RefereeBudget_startsMatchAfter = RefereeBudget.startsMatchAfter
RefereeBudget_accept = RefereeBudget.accept
Budget_fastestSend = 0.16
Budget_refereeDelayMargin = 0.5
Budget_regulationFinishTarget = 1000


@dataclass
class Budget(Record):
    report: RefereeBudget = field(default_factory=lambda: RefereeBudget())
    lastCompetitive: RefereeBudget = field(default_factory=lambda: RefereeBudget())
    remaining: int = -1
    confirmed: int = -1
    extraAtOpening: int = 6000
    accounted: int = 0

    @staticmethod
    def safetyReserve(roster):
        return max(1, roster) * (
            2
            + int(
                math.ceil(
                    divide(
                        RefereeBudget_maxAge + Budget_refereeDelayMargin,
                        Budget_fastestSend,
                    )
                )
            )
        )

    def update(self, next_, counted):
        if next_.receivedAt > self.report.receivedAt:
            newMatch = bool(
                next_.startsMatchAfter(self.report)
                or next_.startsMatchAfter(self.lastCompetitive)
            )
            credit = 0
            firstExtra = bool(
                next_.phase == MatchPhase_extraTime
                and self.lastCompetitive.phase == MatchPhase_regulation
            )
            if firstExtra:
                credit = 6000
            if (
                next_.counted()
                and self.lastCompetitive.counted()
                and (next_.phase == self.lastCompetitive.phase)
                and (next_.firstHalf == self.lastCompetitive.firstHalf)
            ):
                # The regulation clock is reported in whole seconds. Only
                # a jump of approximately one minute or more authorizes a
                # refund; a new half's clock reset never creates credit.
                jump = next_.seconds - self.lastCompetitive.seconds
                if jump >= 55:
                    credit += trunc_div(jump + 5, 60) * 600
            if next_.resynchronized:
                credit = 0
            # lost clock/phase continuity cannot authorize a refund
            previousBalance = self.confirmed
            self.confirmed = (
                next_.packets
                if newMatch or self.confirmed < 0
                else min(next_.packets, self.confirmed + credit)
            )
            if firstExtra:
                self.extraAtOpening = max(6000, self.confirmed)
            self.report = copy_value(next_)
            if next_.competitive():
                self.lastCompetitive = copy_value(next_)
            # TeamMessageHandler::handleBudgetPreview resets the preview
            # only on a changed balance. Another packet number with the
            # same balance does not refund a burst the GC has not seen yet.
            if newMatch or self.confirmed != previousBalance:
                self.remaining = self.confirmed
                self.accounted = next_.countedAtReceipt
        if counted > self.accounted and self.remaining > 0:
            self.remaining -= int(min(counted - self.accounted, int(self.remaining)))
        self.accounted = counted

    def ordinaryFloor(self, roster, singlePeriod):
        finalReserve = self.safetyReserve(roster) + max(20, 4 * roster)
        opening = (
            self.extraAtOpening if self.report.phase == MatchPhase_extraTime else 12000
        )
        return (
            finalReserve + trunc_div(opening - finalReserve, 2)
            if self.report.firstHalf and (not singlePeriod)
            else finalReserve
        )

    def priorityFloor(self, roster, singlePeriod):
        return max(
            self.safetyReserve(roster),
            self.ordinaryFloor(roster, singlePeriod) - max(40, 12 * roster),
        )

    def mode(self, now, roster, singlePeriod, simulationNow):
        if not self.report.fresh(now, simulationNow):
            return "no_fresh_referee"
        if not self.report.counted() or self.report.penalized:
            return "inactive"
        if self.remaining <= self.safetyReserve(roster):
            return "safety_stop"
        if self.remaining <= self.priorityFloor(roster, singlePeriod):
            return "period_reserve"
        if self.remaining <= self.ordinaryFloor(roster, singlePeriod):
            return "priority_only"
        return "normal"

    def cadence(self, roster, singlePeriod):
        extraTime = bool(self.report.phase == MatchPhase_extraTime)
        period = 300.0 if extraTime else 600.0
        duration = period if singlePeriod else 2.0 * period
        timeLeft = max(0, self.report.seconds) + (
            period if self.report.firstHalf and (not singlePeriod) else 0.0
        )
        opening = self.extraAtOpening if extraTime else 12000
        finalFloor = self.ordinaryFloor(roster, True)
        finish = (
            finalFloor if extraTime else max(Budget_regulationFinishTarget, finalFloor)
        )
        spendable = max(0, opening - finish)
        nominalRate = divide(spendable, duration)
        target = finish + spendable * clamp(divide(timeLeft, duration), 0.0, 1.0)
        # Correct the spending rate over several reports instead of turning
        # a small rounding or reception lag into an abrupt cadence change.
        # Like TeamMessageHandler.calcTeamSendInterval, pace by the actual
        # balance left in this half. An extended clock can exceed 600 s;
        # clipping it to the nominal duration used to create a burst followed
        # by a 6.6 s heartbeat. Keep 10 s for overtime and cap the surplus.
        available = max(0, self.remaining - self.ordinaryFloor(roster, singlePeriod))
        sustainable = available / (max(0, self.report.seconds) + 10.)
        rate = clamp(sustainable, .75, nominalRate)
        playing = bool(
            self.report.state == MatchState_playing and (not self.report.stopped)
        )
        # Team spacing leaves time for an async sender to become eligible;
        # the per-robot heartbeat maintains fresh data in quiet play too.
        # READY and SET may hold their clock, so bursts there remain slower.
        spacing = max(0.048 if playing else 0.1, divide(0.62, rate))
        heartbeat = max(0.55 if playing else 1.0, divide(roster, rate))
        return Budget_Cadence(
            target, spacing, heartbeat, max(.45 if playing else .80, 0.90 * heartbeat)
        )

    def due(
        self,
        now,
        elapsed,
        gap,
        changed,
        urgent,
        roster,
        player,
        sequence,
        singlePeriod,
        simulationNow=-1.0,
        *,
        onBall=False,
    ):
        if (
            not self.report.fresh(now, simulationNow)
            or not self.report.counted()
            or self.report.penalized
            or (elapsed < Budget_fastestSend)
            or (self.remaining <= self.priorityFloor(roster, singlePeriod))
        ):
            return False
        floor = self.ordinaryFloor(roster, singlePeriod)
        pace = self.cadence(roster, singlePeriod)
        phase = 0.005 * ((player * 7 + sequence * 3) % 5)
        if urgent:
            # Key events may spend a small part of the half reserve, but
            # cannot repeatedly burst while the team is behind its budget.
            extraGap = clamp(0.5 * (pace.teamGap - 0.08), 0.0, 0.25)
            if (
                elapsed >= Budget_fastestSend + extraGap + phase
                and gap >= 0.035 + extraGap + phase
            ):
                return True
        if self.remaining <= floor:
            return False
        # Unlike an urgent transition, this is only an ordinary update.
        # Keep the player actually controlling the ball visible between
        # two lossy heartbeats. Back off with the sustainable rate, and
        # never take the priority reserve or the team's silence exception.
        if (onBall and pace.heartbeat <= .65 and elapsed >= .68 * pace.heartbeat + phase
                and gap >= pace.teamGap + phase):
            return True
        return bool(
            changed
            and elapsed >= pace.eventInterval + phase
            and (gap >= pace.teamGap + phase)
            or (
                elapsed >= pace.heartbeat + phase
                and (gap >= pace.teamGap + phase or elapsed >= 1.6 * pace.heartbeat)
            )
        )


Budget.fastestSend = Budget_fastestSend
Budget.refereeDelayMargin = Budget_refereeDelayMargin
Budget.regulationFinishTarget = Budget_regulationFinishTarget
Budget_safetyReserve = Budget.safetyReserve
Budget_update = Budget.update
Budget_ordinaryFloor = Budget.ordinaryFloor
Budget_priorityFloor = Budget.priorityFloor
Budget_mode = Budget.mode


@dataclass
class Budget_Cadence(Record):
    targetBalance: float = 0.0
    teamGap: float = 0.0
    heartbeat: float = 0.0
    eventInterval: float = 0.0


Budget_cadence = Budget.cadence
Budget_due = Budget.due
