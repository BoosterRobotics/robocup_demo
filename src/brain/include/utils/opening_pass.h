#pragma once

#include "utils/kick_distance.h"
#include "utils/set_play_model.h"
#include "utils/team_play.h"
#include "utils/teammate_pose_estimator.h"

#include <optional>

namespace opening_pass {
// Ordinary and restart passes use 1..115 (five players × 23); 127 means
// observing the ball. Keep 120 for the first kickoff and key subsequent
// kickoffs by score so a previous offer or acknowledgment cannot carry over.
constexpr bool reservedToken(uint8_t token) { return token>=116 && token<127; }
constexpr uint8_t tokenForScore(int conceded) { return 116+(conceded+4)%11; }

struct Opening {
    // The GameController state byte has this order in both protocols.
    enum class State { initial, ready, set, play, finished };

    // Return true once per eligible kickoff so the caller can discard the
    // previous plan, including a motion request that was already armed.
    bool referee(State state, bool regulation, bool noSetPlay, bool firstHalf,
                 bool own, int ownScore, int opponentScore, bool stopped) {
        const bool scoreless=ownScore==0 && opponentScore==0;
        if (state==State::initial && regulation && firstHalf && scoreless) {
            *this={};
            lastOpponentScore_=0;
            return false;
        }
        const bool conceded=regulation && lastOpponentScore_>=0 && opponentScore>lastOpponentScore_;
        if (regulation) lastOpponentScore_=std::max(lastOpponentScore_,opponentScore);
        if (conceded) goalPending_=true;
        if (!firstHalf || !scoreless) firstPending_=false;
        if (state==State::initial || state==State::finished) {
            firstPending_=goalPending_=false;
        }
        if (!regulation || !noSetPlay) {
            phase_=Phase::idle;
            return false;
        }
        if (state==State::ready || state==State::set) {
            if (phase_==Phase::setup && own && !conceded) return false;
            phase_=Phase::idle;
            if (!own) {
                goalPending_=false;
                return false;
            }
            if (!firstPending_ && !goalPending_) return false;
            firstPending_=goalPending_=false;
            token_=tokenForScore(opponentScore);
            phase_=Phase::setup;
            return true;
        }
        if (state==State::play) {
            firstPending_=false;
            if (!stopped && !conceded && (phase_==Phase::play || (phase_==Phase::setup && own))) {
                phase_=Phase::play; // kicking team can become unassigned at Ball Free
                return false;
            }
            // Preserve a prepared pass while the referee temporarily holds PLAY.
            if (phase_==Phase::setup && stopped && own && !conceded) return false;
        }
        phase_=Phase::idle;
        return false;
    }
    bool preparing(bool own) const { return own && phase_==Phase::setup; }
    bool playing() const { return phase_==Phase::play; }
    uint8_t token() const { return token_; }

private:
    enum class Phase { idle, setup, play };
    Phase phase_=Phase::idle;
    bool firstPending_=true, goalPending_=false;
    int lastOpponentScore_=-1;
    uint8_t token_=0;
};

enum class TargetSource { measured, vision, assignedSlot };
// offerAge starts with the first successful broadcast for this kickoff;
// a committed plan waiting in the radio scheduler has a negative age.
inline bool mayRelease(bool ready, double kickoffAge, double offerAge) {
    return offerAge >= 0. && (ready || (kickoffAge >= 3.80 && offerAge >= 2.50));
}

struct Target {
    team_play::Point point;
    TargetSource source;
};

inline bool nearSlot(team_play::Point position, team_play::Point slot, double radius) {
    return position.y * slot.y > 0. && team_play::distance(position,slot) < radius;
}

// The taker stands still for one short sweep. Keep this fix in the kickoff
// plan: the general teammate filter correctly drops it when the shirt leaves view.
struct ReceiverScan {
    static constexpr double duration = .60, pan = 15. * 3.141592653589793 / 180.;
    static constexpr double holdVision = 1.5;
    set_play::Scan head;
    team_play::Point ball{};
    double center = 0.;
    teammate_pose::Estimate saved{};
    double savedAt = -1.;
    uint32_t session = 0;

    static team_play::Point aim(team_play::Point slot, std::optional<team_play::Point> radio) {
        return radio && nearSlot(*radio,slot,1.) ? *radio : slot;
    }

    teammate_pose::Estimate observe(double now, uint32_t currentSession, bool usable,
                                    team_play::Point slot, const teammate_pose::Estimate& live) {
        if (!usable || session != currentSession || now < savedAt || now - savedAt > holdVision)
            saved = {};
        // Freeze the first reliable fix. Reprojecting the same image with
        // a new radio prior must neither shift the aim nor extend the hold.
        if (!saved.valid && usable && live.valid && live.reliableVision && live.visionWeight > 0. &&
            nearSlot(live.position,slot,teammate_pose::openingVisualRadius)) {
            savedAt = now;
            session = currentSession;
            saved = live;
        }
        return saved.valid ? saved : live;
    }

    std::optional<double> update(double now, bool placed, bool localized,
                                 team_play::Point origin, double bearing) {
        if (head.finished) return std::nullopt;
        if (head.start < 0.) {
            if (!placed || !localized || saved.valid) return std::nullopt;
            head.start = now;
            center = bearing;
            ball = origin;
        }
        // Losing the ball is expected while looking up. Only check placement
        // at entry and again after a new local observation on the way down.
        const double elapsed = now - head.start;
        if (!localized || saved.valid || elapsed < 0. || elapsed >= duration) {
            head.finish(now);
            return std::nullopt;
        }
        return center + set_play::Scan::sweep(elapsed,duration,pan);
    }
};

// Every robot has the referee roster and the same ordered formation slots.
// Temporary pose reception differences must not reshuffle the set play.
inline std::vector<int> assignSlots(const std::vector<int>& roster) {
    auto ordered = roster;
    std::sort(ordered.begin(), ordered.end());
    std::vector<int> slots;
    slots.reserve(roster.size());
    for (int player : roster)
        slots.push_back(static_cast<int>(std::lower_bound(ordered.begin(),ordered.end(),player)-ordered.begin()));
    return slots;
}

inline std::optional<Target> passTarget(team_play::Point ball, team_play::Point slot,
                                        std::optional<team_play::Point> trustedRadio, double elapsed,
                                        const teammate_pose::Estimate& estimate = {}) {
    // The roster fixes the receiver's identity. A unique local track near
    // that slot can supply the position even when the receiver reports poor localization.
    const bool useEstimate = estimate.valid && (estimate.reliableVision || trustedRadio.has_value());
    const auto teammate = useEstimate ? std::optional<team_play::Point>{estimate.position} : trustedRadio;
    const double radius = estimate.reliableVision ? teammate_pose::openingVisualRadius : 1.;
    const bool reportedOnSide = teammate && nearSlot(*teammate,slot,radius);
    // Wait for fresh localization first. If no trusted pose comes in, the
    // receiver still owns the assigned wide slot and can move to it. Give a
    // teammate positively observed out of position more time to get there.
    if (!reportedOnSide && elapsed < (teammate ? 2.2 : .8)) return std::nullopt;
    const auto receivingPose = reportedOnSide ? *teammate : slot;
    const double distance = team_play::distance(ball, receivingPose);
    if (distance < .65) return std::nullopt;
    const team_play::Point feet{receivingPose.x + .16 * (ball.x - receivingPose.x) / distance,
                                receivingPose.y + .16 * (ball.y - receivingPose.y) / distance};
    const auto source = !reportedOnSide ? TargetSource::assignedSlot :
        useEstimate && estimate.visionWeight > 0. ? TargetSource::vision : TargetSource::measured;
    return Target{{team_play::coordinate(feet.x) / 8., team_play::coordinate(feet.y) / 8.}, source};
}

inline bool keepReceiverInSlot(team_play::Point slot, std::optional<team_play::Point> freshBall,
                               double elapsed) {
    if (elapsed >= 4.5) return false;
    if (!freshBall) return true;
    const double lateral = freshBall->y * (slot.y >= 0. ? 1. : -1.);
    // After a missed offer, stay on the agreed side while a centre or lateral
    // ball can still arrive. A fresh ball in the other channel ends the hold.
    return lateral >= -.55 && std::abs(freshBall->x - slot.x) <= 1.6;
}

inline double rollLength(team_play::Point from, team_play::Point target, double clearance,
                         double decay=kick_distance::nativeBallDeceleration) {
    // Give the receiver a slow ball to stop. On a contested lane allow a
    // little extra arrival speed; do not use the long-pass 10 m minimum.
    const double arrival=.35+.15*std::clamp((.90-clearance)/.55,0.,1.);
    // The field deceleration (m/s²) determines v0². The native constant only
    // encodes that request as the length consumed by nativeSpeedForLength().
    const double speedSquared = arrival * arrival + 2. * decay * team_play::distance(from, target);
    return speedSquared / (2. * kick_distance::nativeBallDeceleration);
}
}
