#pragma once

#include "utils/set_play.h"
#include "utils/team_world.h"
#include "utils/teammate_pose_estimator.h"
#include <optional>

// Adapted from B-Human 2026 TeamData and GlobalTeammatesTracker (LICENSE.bhuman).
// SI units. The walking target is already in field coordinates on our radio.
namespace set_play {
using team_play::Point;

using team_world::predict;

inline bool freeKickPass(const team_world::Status& state) {
    return ownFreeKickContext(state.restart) || state.freeKickFlight;
}

// A broadcast pass origin is a plan, not a sighting. Only camera times
// (local or reported) can extend the lifetime of our restart placement.
struct PlacementWatch {
    static constexpr double matchRadius = .85;
    double lastSeen = -1., missingSince = -1.;
    Point rejected{};
    double retryAfter = -1.;

    bool allowReport(Kind kind, Point p, double now) const {
        if (now >= retryAfter) return true;
        // Only corners and goal kicks have a single spot per side.
        if (kind == Kind::goalKick || kind == Kind::corner) return p.y * rejected.y < 0.;
        return team_play::distance(p, rejected) >= matchRadius;
    }

    bool expired(double now, Point anchor, double observedAt, bool staged, bool scanning, bool seenNear) {
        lastSeen = std::max(lastSeen, observedAt);
        if (!staged || scanning || seenNear) missingSince = -1.;
        else if (missingSince < 0.) missingSince = now;
        // The taker deliberately looks away during the pass scan. Once at
        // the ball, teammates cannot indefinitely overrule an empty view.
        if (scanning) return false;
        if (staged ? missingSince < 0. || now - missingSince < 1.5 : now - lastSeen < 3.) return false;
        if (staged) {
            rejected = anchor;
            retryAfter = now + 3.;
        }
        lastSeen = missingSince = -1.;
        return true;
    }
};

// Keep separate walking lanes while checking both possible spots, even
// with a lone field player. Only the gaze alternates, not the destination.
struct PlacementSearch { Point home, look; };
inline PlacementSearch fixedPlacementSearch(Kind kind, const Pitch& p, int player, double elapsed) {
    const double side = player % 2 ? 1. : -1.;
    const double phase = std::fmod(elapsed, 5.) < 2.5 ? side : -side;
    if (kind == Kind::corner)
        return {{p.x - 1.35, side * p.y * .62}, {p.x, phase * p.y}};
    const double x = std::min(0., -p.penX + .45 + 1.5 * ((player - 1) / 2));
    return {{x, side * p.boxY}, ownGoalKickSpot(p, phase)};
}

// SkillBehaviorControl::executeRequest (Default/skillBehaviorControl.cfg).
// A retained passTarget is still a request until the *message* times out.
// A new message withdrawing that target starts a separate, short grace period.
struct FreeKickReception {
    static constexpr double ignoreAfter = 10., continueFor = .5;
    double lastRequest = -1., placementEpoch = -1.;

    static bool current(double age, double now, double epoch) {
        return age >= 0. && age < ignoreAfter && epoch > 0. && now - age >= epoch - .15;
    }
    static bool request(const team_world::Status& state, int sender, int context, Point anchor,
                        double age, double now, double epoch) {
        return ownFreeKickContext(context) && state.restart == context && state.taker == sender &&
               !state.restartTakerReleased && state.passOriginValid &&
               team_play::distance(state.passOrigin, anchor) < 1.25 && current(age, now, epoch);
    }
    bool active() const { return lastRequest >= 0.; }
    bool continuing(double now) const {
        return active() && now >= lastRequest && now - lastRequest < continueFor;
    }
};

// A free kick is a one-way notification. Measured possession is a separate
// signal, never implied by proximity to the planned receiving position.
inline bool acknowledgePreparation(bool freeKick, bool opening, bool flying, double gap, double turn) {
    if (freeKick) return false;
    if (opening) return !flying && gap < .38 && std::abs(turn) < .48;
    return flying || (gap < .85 && std::abs(turn) < .75);
}

// Separate from the open-play prior: looking away must not undo a measured
// correction. Propagate only the delta since the previous estimate, never the
// entire displacement again. An observation is a measurement just once.
struct PlayerModel {
    Point position{}, extrapolated{};
    double xx = 0., xy = 0., yy = 0.;
    double lastAge = -1., lastVision = -1.;
    uint64_t packet = 0;
    unsigned generation = 0;

    bool valid() const { return lastAge >= 0.; }
    double variance() const { return .5 * (xx + yy); }
    bool recentVision(double now) const {
        return valid() && lastVision >= 0. && now >= lastVision && now - lastVision <= .35 && variance() <= .36;
    }
    bool freeKickAvailable(double now, bool poorLocalization) const {
        return valid() && (!poorLocalization || recentVision(now));
    }
    bool samePacket(uint64_t key, double age) const {
        return valid() && packet == key && std::isfinite(age) && age >= lastAge;
    }
    bool canTrackFreeKick(uint64_t key, double age, double now, double epoch, bool alive,
                          const team_play::Intent& intent) const {
        return team_play::supported(intent) && team_play::upright(intent) &&
               (samePacket(key, age) || (alive && FreeKickReception::current(age, now, epoch)));
    }

    void clear() {
        const auto next = generation + unsigned(valid());
        *this = {};
        generation = next;
    }

    void correct(Point z, double noise) {
        // H = I, R = noise * I. Retain the cross term for diagonal runs.
        const double det = (xx + noise) * (yy + noise) - xy * xy;
        const double kx = 1. - noise * (yy + noise) / det;
        const double ky = 1. - noise * (xx + noise) / det;
        const double kxy = noise * xy / det;
        const double dx = z.x - position.x, dy = z.y - position.y;
        position.x += kx * dx + kxy * dy;
        position.y += kxy * dx + ky * dy;
        xx = std::max(.0025, noise * kx);
        yy = std::max(.0025, noise * ky);
        xy = noise * kxy;
    }

    void update(uint64_t key, Point pose, team_world::Walk walk, double age, double noise,
                bool ownFreeKick = false) {
        // TeamData keeps active players during radio silence. Carry only a
        // track established in this restart; an old packet cannot seed one.
        const bool carry = ownFreeKick && samePacket(key, age);
        if (!team_world::finite(pose) || !(age >= 0. && (age < 3.6 || carry) && noise > 0. && noise < 100.)) {
            clear();
            return;
        }
        const Point next = predict(pose, walk, age);
        const bool same = valid() && key == packet;
        if (!valid() || (key >> 32) != (packet >> 32) || (same && age < lastAge) ||
            (!same && team_play::distance(pose, position) >= teammate_pose::communicationReset)) {
            clear();
            position = next;
            xx = yy = noise;
        } else if (!same) {
            correct(next, noise);
        } else {
            double dx = next.x - extrapolated.x, dy = next.y - extrapolated.y;
            // Vision may already have moved the estimate ahead of the radio
            // trajectory. Never advance it past the target along this run.
            const double step2 = dx * dx + dy * dy;
            if (step2 > 0.) {
                const double remaining = (walk.target.x - position.x) * dx + (walk.target.y - position.y) * dy;
                const double f = std::clamp(remaining / step2, 0., 1.);
                dx *= f;
                dy *= f;
            }
            position.x += dx;
            position.y += dy;
            // Time-based process noise, plus four times the standard deviation
            // along the walk direction. Scale by travel, independent of tick rate.
            const double travel = std::hypot(dx, dy);
            const double base = .025 * (age - lastAge) + .015 * travel;
            const double along = travel > 0. ? 15. * .015 / travel : 0.;
            xx += base + along * dx * dx;
            yy += base + along * dy * dy;
            xy += along * dx * dy;
        }
        packet = key;
        lastAge = age;
        extrapolated = next;
    }

    bool observe(Point seen, double noise, double stamp) {
        if (!valid() || !team_world::finite(seen) || !(noise > 0. && noise < 100.) ||
            !std::isfinite(stamp) || stamp <= lastVision ||
            team_play::distance(seen, position) >= teammate_pose::visualRadioMismatch ||
            team_play::distance(seen, extrapolated) >= teammate_pose::visualRadioMismatch)
            return false;
        lastVision = stamp;
        correct(seen, noise);
        return true;
    }
};

// GoToBallWaitAndKick / LookLeftAndRight (B-Human 2026). K1 takes
// absolute head angles rather than a velocity request. One complete sweep
// at 100 deg/s covers both wings and comes back through the middle.
struct Scan {
    static constexpr double duration = 2., minWait = 2.7, maxWait = 4.;
    static constexpr double pitch = .18;
    double start = -1., ballAfter = -1.;
    bool finished = false;

    static double sweep(double elapsed, double period, double amplitude) {
        const double t = 4. * std::fmod(elapsed, period) / period;
        return amplitude * (t < 1. ? t : t < 3. ? 2.-t : t-4.);
    }

    void finish(double now) {
        finished = true;
        ballAfter = now + .12;
    }

    std::optional<double> update(double now, bool staged, bool placed, bool canWait, bool keepLooking=false) {
        if (finished) return std::nullopt;
        if (start < 0.) {
            if (!staged || !placed || !canWait) return std::nullopt;
            start = now;
        }
        const double elapsed = now - start;
        // LookLeftAndRight continues in PassToTeammate::wait. Both phases
        // share a deadline and neither counts an old camera frame as new.
        if (!staged || !canWait || elapsed < 0. || elapsed >= maxWait ||
            (elapsed >= duration && !keepLooking)) {
            finish(now);
            return std::nullopt;
        }
        constexpr double pan = 50. * 3.141592653589793 / 180.;
        return sweep(elapsed,duration,pan);
    }

    bool waitingForBall(bool local, double seenAt) {
        if (local && seenAt > ballAfter) ballAfter = -1.;
        return ballAfter >= 0.;
    }
};
} // namespace set_play
