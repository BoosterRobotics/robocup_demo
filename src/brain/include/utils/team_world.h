#pragma once

#include "utils/team_play.h"

namespace team_world {
using team_play::Point;

struct Walk {
    Point target;       // field coordinates, metres
    double speed = -1.; // m/s; negative means no walking intent in this packet
};

// TeamData::getEstimatedPosition. Never extrapolate through the destination.
inline Point predict(Point pose, Walk walk, double age) {
    const double distance = team_play::distance(pose, walk.target);
    if (!(distance > 0. && age > 0. && walk.speed > 0.) || !std::isfinite(distance)) return pose;
    const double f = std::min(1., .5 * walk.speed * age / distance);
    return {pose.x + f * (walk.target.x - pose.x), pose.y + f * (walk.target.y - pose.y)};
}

struct Status {
    // Proposed mirror is independent of the position actually occupied.
    bool poseValid = false, mirror = false, assignedMirror = false;
    uint8_t assignedTactic = 0;
    // Context includes the restart kind and which team is taking it.
    uint8_t restart = 0, taker = 0, outlet = 0; // outlet: 1 left, 2 right
    bool restartCommitted = false; // taker confirmed by the sender; a self-report claims the role
    bool restartTakerReleased = false; // sender has withdrawn for this restart
    Point passOrigin;
    bool passOriginValid = false, passArmed = false;
    bool ballDisappeared = false, passFinalStep = false;
    bool poorLocalization = false;
    Walk walk;
    bool freeKickFlight = false; // The flight continues after BALL_FREE, without reviving a restart.
};

struct BallReport {
    int player;
    Point position, velocity;
    double age, lag, range, confidence;
    bool poorLocalization = false;
};

struct Ball {
    Point position, velocity;
    double age = 8.;
    int sources = 0;
};

inline bool finite(Point p) { return std::isfinite(p.x) && std::isfinite(p.y); }

constexpr double maxBallAge = 2.3;

inline bool onCarpet(Point p, Point halfField) {
    return finite(p) && std::abs(p.x) <= halfField.x + .65 && std::abs(p.y) <= halfField.y + .65;
}

inline Ball fuseBall(std::vector<BallReport> reports, Point halfField, double deceleration) {
    reports.erase(std::remove_if(reports.begin(), reports.end(), [&](const auto& r) {
        return !onCarpet(r.position, halfField) || !finite(r.velocity) || !std::isfinite(r.age) ||
            !std::isfinite(r.lag) || !std::isfinite(r.range) || !std::isfinite(r.confidence) ||
            r.age < 0. || r.age > maxBallAge || r.lag < 0. || r.lag > r.age || r.range < 0.;
    }), reports.end());
    std::sort(reports.begin(), reports.end(), [](const auto& a, const auto& b) {
        return a.player < b.player;
    });
    const auto weight = [](const auto& r) {
        const double trust = .25 + .75 * std::clamp(r.confidence / 100., 0., 1.);
        const double recency = 1. - std::tanh(2. * r.age / maxBallAge);
        return (r.poorLocalization ? .25 : 1.) * trust * recency / (1. + .23 * r.range);
    };
    for (auto& r : reports) {
        const double dt = r.lag, speed = std::hypot(r.velocity.x, r.velocity.y);
        r.position = team_play::advanceBall(r.position, r.velocity, dt, deceleration);
        const double left = speed > .05 ? std::max(0., 1. - dt * deceleration / speed) : 0.;
        r.velocity = {r.velocity.x * left, r.velocity.y * left};
    }
    reports.erase(std::remove_if(reports.begin(), reports.end(), [&](const auto& r) {
        return !onCarpet(r.position, halfField);
    }), reports.end());
    const auto agrees = [](const auto& a, const auto& b) {
        return team_play::distance(a.position, b.position) <= .64 + .045 * std::max(a.range, b.range);
    };
    const BallReport* anchor = nullptr;
    double best = 0.;
    for (const auto& r : reports) {
        if (r.poorLocalization) continue;
        double score = 0.;
        for (const auto& other : reports) if (agrees(r, other)) score += weight(other);
        if (score > best) { anchor = &r; best = score; }
    }
    Ball result;
    if (!anchor) return result;
    double total = 0.;
    for (const auto& r : reports) {
        if (!agrees(*anchor, r)) continue;
        const double w = weight(r);
        total += w;
        result.position.x += w * r.position.x; result.position.y += w * r.position.y;
        result.velocity.x += w * r.velocity.x; result.velocity.y += w * r.velocity.y;
        // A corroborating low-quality pose cannot make an old cluster
        // fresh enough for interception or a change of attention.
        if (!r.poorLocalization) result.age = std::min(result.age, r.age);
        ++result.sources;
    }
    result.position.x /= total; result.position.y /= total;
    result.velocity.x /= total; result.velocity.y /= total;
    return result;
}

// TeamBallModelProvider (B-Human 2026, LICENSE.bhuman). A packet describes a
// state at sentAt, already propagated from the image taken at sentAt - age.
// A faster strategy loop must neither integrate that displacement twice nor
// give more votes to a player who broadcasts more often.
struct BallSource {
    BallReport report;
    double sentAt;
    uint64_t packet; // session in the upper word, applied sequence in the lower
    Point observer;
};

template <size_t Players>
class TeamBallModel {
    struct Slot {
        BallSource source{};
        double seenAt = -1., after = -1.;
        bool valid = false;
    };
    std::array<Slot, Players> slots{};
    double lastTime = -1.;
    int placement = 0;

public:
    void reset(double now) {
        slots = {};
        for (auto& slot : slots) slot.after = now;
        lastTime = now;
    }

    Ball update(double now, bool active, int newPlacement, const std::vector<BallSource>& sources,
                Point halfField, double deceleration) {
        if (!active || now < lastTime || (newPlacement && newPlacement != placement))
            reset(now);
        placement = newPlacement;
        lastTime = now;
        if (!active) return {};
        std::array<bool, Players> eligible{};
        for (const auto& s : sources) {
            const auto& r = s.report;
            if (r.player < 1 || r.player > int(Players) || !finite(s.observer) ||
                !onCarpet(r.position, halfField) || !finite(r.velocity) ||
                !std::isfinite(r.range) || r.range < 0. || !std::isfinite(r.confidence) ||
                !(s.sentAt <= now && r.age >= 0. && r.age <= maxBallAge)) continue;
            const size_t index = r.player - 1;
            eligible[index] = true;
            auto& slot = slots[index];
            const double seen = s.sentAt - r.age;
            if (seen <= slot.after) continue;
            if (slot.valid) {
                const auto& old = slot.source;
                if (s.packet == old.packet) continue;
                const bool newSession = (s.packet >> 32) != (old.packet >> 32);
                if (s.sentAt < old.sentAt && !newSession) continue;
                const double dt = s.sentAt - old.sentAt;
                // No pose-jump stamp on V4. Reject a pre-jump measurement
                // when a peer restarts or moves farther than a K1 could walk.
                if (newSession ||
                    team_play::distance(s.observer, old.observer) > .702 + 1.25 * dt) {
                    slot.valid = false;
                    slot.after = now;
                    continue;
                }
                if (seen <= slot.seenAt + .025) {
                    const auto v = old.report.velocity;
                    if (seen >= slot.seenAt - .025 &&
                        std::hypot(r.velocity.x, r.velocity.y) > std::hypot(v.x, v.y) + .02)
                        slot.source = s; // Kick update, never a newer sighting.
                    continue;
                }
            }
            slot = {s, seen, slot.after, true};
        }
        std::vector<BallReport> reports;
        reports.reserve(Players);
        for (size_t i = 0; i < Players; ++i) {
            auto& slot = slots[i];
            if (!slot.valid) continue;
            if (!eligible[i]) {
                // Withdrawals, disappeared balls, falls and penalties must
                // also invalidate the image if it is retransmitted later.
                slot.after = now;
                slot.valid = false;
                continue;
            }
            auto r = slot.source.report;
            r.lag = now - slot.source.sentAt;
            r.age = now - slot.seenAt;
            if (r.age <= maxBallAge) reports.push_back(r);
        }
        return fuseBall(std::move(reports), halfField, deceleration);
    }
};

// FieldBall::useTeamBall. Only switch a remembered local ball for an
// independently newer observation. Never use this to authorize a kick.
inline bool useTeamBall(bool local, double age, bool disappeared, bool shared, double teamAge) {
    return shared && teamAge >= 0. && teamAge <= maxBallAge &&
        (!local || ((age > 1. || disappeared) && teamAge < age));
}

template <size_t N>
struct Vote {
    std::array<int, N> count{}, first{};
    Vote() { first.fill(std::numeric_limits<int>::max()); }
    void add(int player, int choice) {
        if (choice < 0 || static_cast<size_t>(choice) >= N) return;
        ++count[choice]; first[choice] = std::min(first[choice], player);
    }
    int winner(int fallback) const {
        int best = fallback;
        for (size_t i = 0; i < N; ++i)
            if (count[i] > count[best] || (count[i] == count[best] && first[i] < first[best]))
                best = static_cast<int>(i);
        return best;
    }
};

// Use sustained field territory to change the number of defenders,
// midfielders and wide forwards, with different enter/exit thresholds.
struct Tactic {
    int proposal = 1, pending = 0;
    double since = 0.;
    int update(int players, bool ballKnown, double x, double halfLength, double now) {
        int next = proposal;
        double delay = 1.5;
        if (players < 3) { next = 1; delay = 0.; }
        else if (proposal == 3 && players < 4) { next = 2; delay = 0.; }
        else if (ballKnown) {
            if (proposal == 1 && x > halfLength * .15) next = 2;
            if (proposal == 2 && x < -halfLength * .15) next = 1;
            if (proposal == 2 && players >= 4 && x > halfLength * .52) { next = 3; delay = 2.; }
            if (proposal == 3 && x < halfLength * .24) next = x < -halfLength * .15 ? 1 : 2;
        }
        if (next == proposal) { pending = 0; return proposal; }
        if (pending != next || now < since) { pending = next; since = now; }
        if (now - since >= delay) { proposal = next; pending = 0; }
        return proposal;
    }
};
}
