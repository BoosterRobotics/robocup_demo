#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace team_radio {

// GameController v20 wire values. A timeout is broadcast as INITIAL with
// its own phase; in particular it must not be mistaken for a new match.
enum class MatchState : uint8_t { initial, ready, set, playing, finished };
enum class MatchPhase : uint8_t { regulation, shootout, extraTime, timeout };

struct RefereeBudget {
    static constexpr double maxAge = 3.; // official broadcasts at 2 Hz
    static constexpr double resyncPairMaxGap = 1.5;
    double receivedAt = -1.;              // receiver's monotonic clock in seconds
    double simulationReceivedAt = -1.;    // local sim frame at receipt, never used on hardware
    std::size_t countedAtReceipt = 0;
    int packets = -1, seconds = 0, roster = 0;
    uint8_t packetNumber = 0;
    MatchState state = MatchState::initial;
    MatchPhase phase = MatchPhase::regulation;
    bool firstHalf = true, penalized = false, stopped = false, scoreless = false;
    bool resynchronized = false;
    // Local to the GC receiver. The sender may skip several reports between polls.
    enum class Start { none, finished, initial, training };
    uint64_t matchGeneration = 0;
    Start matchStart = Start::none;

    bool competitive() const { return phase == MatchPhase::regulation || phase == MatchPhase::extraTime; }
    bool counted() const {
        return competitive() && (state == MatchState::ready || state == MatchState::set || state == MatchState::playing);
    }
    double age(double now, double simulationNow = -1.) const {
        if (receivedAt < 0. || now < receivedAt) return -1.;
        if (simulationNow < 0. || simulationReceivedAt < 0.) return now-receivedAt;
        return now-receivedAt <= 5. ? simulationNow-simulationReceivedAt : -1.;
    }
    bool fresh(double now, double simulationNow = -1.) const {
        const double elapsed = age(now, simulationNow);
        return elapsed >= 0. && elapsed <= maxAge;
    }
    bool awaitingConfirmation() const { return candidateTime_ >= 0.; }
    bool openingInitial() const {
        return phase == MatchPhase::regulation && firstHalf && state == MatchState::initial &&
            scoreless && seconds >= 600 && packets == 12000;
    }
    Start startCandidate(const RefereeBudget& next, bool trainingRecovery) const {
        if (receivedAt < 0.) return Start::none; // first report sets the baseline
        if (next.openingInitial()) {
            if (state == MatchState::finished && (!firstHalf || phase == MatchPhase::shootout))
                return Start::finished;
            if (counted() || state == MatchState::finished || packets < 12000)
                return Start::initial;
        }
        // v20 has no match ID. Only training may infer a missed INITIAL,
        // and only when both the first-half clock and the balance recovered.
        if (trainingRecovery && phase == MatchPhase::regulation && firstHalf &&
            (counted() || state == MatchState::finished) &&
            (state == MatchState::finished || next.receivedAt-receivedAt >= 10.) &&
            next.phase == MatchPhase::regulation && next.firstHalf && next.counted() &&
            next.scoreless && next.seconds >= 570 && next.seconds <= 600 &&
            next.seconds-seconds >= 55 && next.packets >= 11700 && next.packets <= 12000 &&
            next.packets > packets)
            return Start::training;
        return Start::none;
    }
    bool accept(const RefereeBudget& next, bool trainingRecovery = false) {
        if (next.roster <= 0 || next.packets < 0 || next.receivedAt <= receivedAt) return false;
        bool reacquired = false;
        const auto start = startCandidate(next, trainingRecovery);
        if (receivedAt >= 0. && start != Start::finished) {
            const auto advance = static_cast<uint8_t>(next.packetNumber - packetNumber);
            const double gap = simulationReceivedAt >= 0. && next.simulationReceivedAt >= 0. ?
                next.simulationReceivedAt-simulationReceivedAt : next.receivedAt-receivedAt;
            // At 2 Hz a short outage does not make an advancing number
            // ambiguous. Resume from that report without losing another pair.
            if (start != Start::none || gap >= 64. || next.receivedAt-receivedAt >= 64. || awaitingConfirmation()) {
                // After a long dropout an 8-bit packet number no longer
                // identifies the epoch. Require a pair of advancing reports
                // to resume, rather than making one delayed report current.
                const auto step = static_cast<uint8_t>(next.packetNumber - candidatePacket_);
                // A restarted controller can also reset its packet counter. Require
                // three matching opening reports before replacing the old balance.
                if (candidateTime_ >= 0. && next.receivedAt <= candidateTime_) return false;
                if (candidateTime_ >= 0. && candidateStart_ == start &&
                    next.receivedAt-candidateTime_ <= resyncPairMaxGap &&
                    step > 0 && step <= 8 && next.packets <= candidateBalance_ &&
                    next.phase == candidatePhase_ && next.firstHalf == candidateFirstHalf_) {
                    ++candidateCount_;
                } else if (candidateTime_ >= 0. && !step && next.receivedAt-candidateTime_ <= maxAge) {
                    return false;
                } else {
                    candidateCount_ = 1;
                }
                if (candidateCount_ < (start == Start::none ? 2 : 3)) {
                    candidateTime_ = next.receivedAt;
                    candidatePacket_ = next.packetNumber;
                    candidateBalance_ = next.packets;
                    candidatePhase_ = next.phase;
                    candidateFirstHalf_ = next.firstHalf;
                    candidateStart_ = start;
                    return false;
                }
                reacquired = true;
            } else if (!advance || advance >= 128) return false; // duplicates and older UDP reports
            else reacquired = gap > maxAge;
        }
        const auto generation = matchGeneration + (start != Start::none);
        const auto reason = start == Start::none ? matchStart : start;
        *this = next;
        matchGeneration = generation;
        matchStart = reason;
        resynchronized = reacquired;
        return true;
    }

private:
    Start candidateStart_ = Start::none;
    int candidateCount_ = 0;
    double candidateTime_ = -1.;
    int candidateBalance_ = 0;
    uint8_t candidatePacket_ = 0;
    MatchPhase candidatePhase_ = MatchPhase::regulation;
    bool candidateFirstHalf_ = true;
};

struct Budget {
    // Every transmission (including priority and legacy) has this minimum
    // local spacing. Reserve more slots than the entire roster can send in
    // maxAge plus one referee interval of transport/processing delay.
    static constexpr double fastestSend = .16;
    static constexpr double refereeDelayMargin = .50;
    // TeamMessageHandler.cfg (B-Human 2026), expressed in seconds.
    static constexpr int normalMessageReserve = 300, priorityMessageReserve = 15;
    static constexpr double minSendInterval = .050, minTeamSendIntervalFactor = 2.;
    static constexpr double maxOvertime = 10., lookahead = 5., reduceBudgetMalusTime = 30.;
    static int safetyReserve(int roster) {
        return std::max(1, roster) * (2 + static_cast<int>(std::ceil(
            (RefereeBudget::maxAge + refereeDelayMargin) / fastestSend)));
    }

    RefereeBudget report, lastCompetitive;
    int remaining = -1, confirmed = -1, extraAtOpening = 6000;
    std::size_t accounted = 0;
    bool reacquiring = false, setupFromTouchlines = false;
    double unpenalizedAt = -1.;

    void update(const RefereeBudget& next, std::size_t counted) {
        if (next.receivedAt > report.receivedAt) {
            const bool newMatch = next.matchGeneration != report.matchGeneration;
            if (newMatch) {
                // Keep the process-wide packet counters. Rebase at receipt and
                // charge packets observed since then in the common tail below.
                *this = Budget{};
            }
            int credit = 0;
            const bool firstExtra = next.phase == MatchPhase::extraTime &&
                lastCompetitive.phase == MatchPhase::regulation;
            if (firstExtra) credit = 6000;
            if (next.counted() && lastCompetitive.counted() && next.phase == lastCompetitive.phase &&
                next.firstHalf == lastCompetitive.firstHalf) {
                // The regulation clock is reported in whole seconds. Only
                // a jump of approximately one minute or more authorizes a
                // refund; a new half's clock reset never creates credit.
                const int jump = next.seconds-lastCompetitive.seconds;
                if (jump >= 55) credit += ((jump+5)/60)*600;
            }
            if (next.resynchronized) credit = 0; // lost clock/phase continuity cannot authorize a refund
            const int balance = confirmed < 0 ? next.packets : std::min(next.packets, confirmed+credit);
            // handleBudgetPreview: only a changed GC balance supersedes the
            // local model. A repeated balance cannot refund sent datagrams.
            if (balance != confirmed) {
                remaining = balance;
                accounted = next.countedAtReceipt;
            }
            confirmed = balance;
            if (firstExtra) extraAtOpening = std::max(6000, confirmed);
            if (report.penalized && !next.penalized) unpenalizedAt = next.receivedAt;
            if (next.state != MatchState::ready && next.state != MatchState::set)
                setupFromTouchlines = false;
            else if (next.state == MatchState::ready && report.state == MatchState::initial)
                setupFromTouchlines = report.receivedAt >= 0. && next.receivedAt - report.receivedAt < 5.;
            report = next;
            if (next.competitive()) lastCompetitive = next;
        }
        reacquiring = next.awaitingConfirmation();
        if (counted > accounted && remaining > 0)
            remaining -= static_cast<int>(std::min(counted-accounted, static_cast<std::size_t>(remaining)));
        accounted = counted;
    }

    int ordinaryFloor(int roster, bool singlePeriod) const {
        const int finalReserve = std::max(safetyReserve(roster), normalMessageReserve);
        const int opening = report.phase == MatchPhase::extraTime ? extraAtOpening : 12000;
        return report.firstHalf && !singlePeriod ? finalReserve + (opening-finalReserve)/2 : finalReserve;
    }

    int priorityFloor(int roster, bool singlePeriod) const {
        // Leave headroom for priority packets already in flight at halftime.
        const int halfReserve = report.firstHalf && !singlePeriod ?
            (report.phase == MatchPhase::extraTime ? extraAtOpening : 12000) / 2 + 2 * roster : 0;
        return std::max({safetyReserve(roster), priorityMessageReserve, halfReserve});
    }

    // A missing GC does not stop the local model. Beyond our normal margin,
    // also cover every other shirt sending at maximum rate out of earshot.
    int stopAt(int roster, double age) const {
        return safetyReserve(roster) + std::max(0, roster - 1) * static_cast<int>(std::ceil(
            std::clamp(age - RefereeBudget::maxAge, 0., 3600.) / fastestSend));
    }
    bool active(double now, double age) const {
        return age >= 0. && !reacquiring && report.counted() && !report.penalized &&
            (unpenalizedAt < 0. || now - unpenalizedAt >= 3.) &&
            (age <= RefereeBudget::maxAge || (!report.stopped && age <= report.seconds + maxOvertime));
    }
    const char* mode(double now, int roster, bool singlePeriod, double simulationNow) const {
        const double age = report.age(now, simulationNow);
        if (age < 0.) return "no_referee";
        if (reacquiring) return "resync";
        if (!active(now, age)) return "inactive";
        if (remaining <= stopAt(roster, age)) return "safety_stop";
        if (remaining <= priorityFloor(roster, singlePeriod)) return "period_reserve";
        if (setupFromTouchlines || remaining <= ordinaryFloor(roster, singlePeriod)) return "priority_only";
        return age > RefereeBudget::maxAge ? "local_model" : "normal";
    }

    struct Cadence {
        double targetBalance, teamGap, heartbeat;
    };

    // TeamMessageHandler::calcCurrentBudgetLimit / calcTeamSendInterval.
    // Ahead of the spending curve only the per-player interval applies.
    // Otherwise slow the whole team until its balance catches up.
    Cadence cadence(int roster, int activePlayers, bool singlePeriod, double age, double gap) const {
        const bool extraTime = report.phase == MatchPhase::extraTime;
        const double period = (extraTime ? 300. : 600.) + maxOvertime;
        const double duration = singlePeriod ? period : 2. * period;
        const double current = report.seconds - age + maxOvertime - lookahead;
        const double next = report.firstHalf && !singlePeriod ? period : 0.;
        const int opening = extraTime ? extraAtOpening : 12000;
        const double spendable = opening - ordinaryFloor(roster, true);
        const auto limit = [&](double offset) {
            const double left = std::max(0., current + offset) + next;
            return opening - spendable * (1. - std::clamp(left / duration, 0., 1.));
        };
        const double target = limit(0.);
        const double heartbeat = std::max(fastestSend, minSendInterval * std::max(1, activePlayers));
        if (remaining > target) return {target, 0., heartbeat};
        const double minGap = minTeamSendIntervalFactor * duration / spendable;
        const int available = remaining - ordinaryFloor(roster, singlePeriod);
        const double untilFloor = available > 0 ? current / available : std::numeric_limits<double>::infinity();
        const double penalty = minGap * (limit(gap) - remaining) / reduceBudgetMalusTime;
        return {target, std::max({minGap, untilFloor, penalty}), heartbeat};
    }

    bool due(double now, double elapsed, double gap, bool validPose, bool urgent, int roster,
             int activePlayers, bool singlePeriod, double simulationNow = -1.) const {
        const double age = report.age(now, simulationNow);
        if (!active(now, age) || elapsed < fastestSend || remaining <= stopAt(roster, age) ||
            remaining <= priorityFloor(roster, singlePeriod)) return false;
        if (urgent) return true;
        if (!validPose || setupFromTouchlines || remaining <= ordinaryFloor(roster, singlePeriod)) return false;
        const auto pace = cadence(roster, activePlayers, singlePeriod, age, gap);
        return elapsed >= pace.heartbeat && (pace.teamGap == 0. || gap > pace.teamGap);
    }
};

// Only fresh referee reports can substantiate a persistent balance mismatch.
struct BudgetMismatch {
    enum class Level { none, warning, error };
    double warningSince = -1., errorSince = -1.;
    Level logged = Level::none;

    Level observe(const Budget& budget, double now, double simulationNow = -1.) {
        const auto& report = budget.report;
        const int difference = std::abs(budget.remaining-report.packets);
        if (budget.reacquiring || !report.fresh(now, simulationNow) || difference <= 100) {
            *this = {};
            return Level::none;
        }
        if (warningSince < 0.) warningSince = now;
        if (difference <= 500) errorSince = -1.;
        else if (errorSince < 0.) errorSince = now;
        if (logged != Level::error && errorSince >= 0. && now-errorSince >= 3.)
            return logged = Level::error;
        if (logged == Level::none && now-warningSince >= 3.)
            return logged = Level::warning;
        return Level::none;
    }
};

} // namespace team_radio
