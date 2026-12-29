#pragma once

#include "utils/play_ball/team_colors.h"
#include "utils/teammate_pose_estimator.h"

namespace pass_identity {
using bhuman_play_ball::Shirt;
using team_play::Point;
constexpr double riskPenalty = .20;
constexpr double nearRange = 5.5, passRange = 12.;

// At long range a small change of foot pixel produces a large depth jump.
// Check angular continuity separately and keep the radial gate bounded.
inline double bearingGap(Point observer, Point a, Point b) {
    return std::abs(team_play::angle(std::atan2(a.y - observer.y, a.x - observer.x) -
                                     std::atan2(b.y - observer.y, b.x - observer.x)));
}

inline double farTrackCost(Point observer, Point previous, Point current) {
    const double angle = bearingGap(observer, previous, current);
    const double depth = std::abs(team_play::distance(observer, previous) - team_play::distance(observer, current));
    if (angle > .055 || depth > 2.2) return 1.;
    return .7 * angle / .055 + .3 * depth / 2.2;
}

// One accumulator per track AND player. B-Human 2026 GlobalOpponentsHypothesis:
// threshold 4, saturation at threshold squared. Unknown is not an opposing vote.
// A real opposing shirt still vetoes the association immediately.
constexpr int teamThreshold = 4;
constexpr double scanGap = 2.3, opponentLifetime = 5.;
struct Memory {
    int confirmed = 0, candidate = 0;
    double confirmedAt = -1., lastFrame = -1., lastOwn = -1.;
    unsigned frames = 0, ownFrames = 0;
    Point firstOdom{};
    double firstFrame = -1.;
    int evidence = 0;
    unsigned generation = 0;
    bool ownFreeKick = false;
};

struct Observation {
    Point position, odom;
    double stamp, age, variance;
    Shirt shirt;
    int fused;
    bool fallen;
    teammate_pose::VisualClass role;
    Memory& memory;
    bool distant = false;
    Point observer{};
    bool ownFreeKick = false;
};

struct Report {
    teammate_pose::Teammate mate;
    Point velocity;
    bool trusted;
    bool receiving;
    Point target;
    unsigned generation = 0;
    bool freeKickTrack = false;
};

struct Decision {
    int teammate = 0; // Only this ID is allowed to skip its own physical body.
    int suspected = 0;
    const char* reason = "unmatched";
    double gap = -1., radioAge = -1.;

    bool rival(Shirt shirt) const {
        return shirt == Shirt::opponent || (shirt == Shirt::unknown && !teammate && !suspected);
    }
};

inline bool movingTogether(const Observation& o, const Report& r, double odomToFieldYaw) {
    const auto& m = o.memory;
    const double dt = o.stamp - m.firstFrame;
    if (dt < .12 || dt > .65 || m.candidate != r.mate.id)
        return false;
    const double dx = o.odom.x - m.firstOdom.x, dy = o.odom.y - m.firstOdom.y;
    const double c = std::cos(odomToFieldYaw), s = std::sin(odomToFieldYaw);
    const Point delta{dx * c - dy * s, dx * s + dy * c};
    const double travel = std::hypot(dx, dy), speed = std::hypot(r.velocity.x, r.velocity.y);
    return travel >= .06 && speed >= .25 && team_play::dot(delta, r.velocity) > .80 * travel * speed &&
           std::abs(travel - dt * speed) < .12;
}

inline std::vector<Decision> associate(const std::vector<Observation>& seen,
                                       const std::vector<Report>& reports, double odomToFieldYaw) {
    std::vector<Decision> result(seen.size());
    std::vector<int> choice(seen.size(), -1);
    std::vector<unsigned> claims(reports.size());
    for (size_t i = 0; i < seen.size(); ++i) {
        const auto& o = seen[i];
        auto& d = result[i];
        if (o.shirt == Shirt::opponent || o.fallen || !(o.age >= 0. && o.age <= (o.ownFreeKick ? scanGap : .65))) {
            d.reason = o.shirt == Shirt::opponent ? "opponent" : "fallen_or_stale";
            o.memory = {};
            continue;
        }
        for (size_t j = 0; j < reports.size(); ++j) {
            const auto& r = reports[j];
            const auto& t = r.mate;
            // GlobalTeammatesTracker can still correct a predicted position
            // from a fresh own shirt. A stale radio track alone must never
            // turn an unknown body into a receiver or clear its pass lane.
            const bool own = o.shirt == Shirt::own;
            const bool visualFreeKick = o.ownFreeKick && r.freeKickTrack && r.trusted && own && o.age <= .35;
            if (!t.available || !(t.communicationAge >= 0. && (t.communicationAge <= 2.3 || visualFreeKick)))
                continue;
            const double gap = team_play::distance(o.position, t.communicationPosition);
            if (!std::isfinite(gap)) continue;
            const bool visualMatch = visualFreeKick && gap < teammate_pose::visualRadioMismatch;
            if (t.communicationAge > 2.3 && !visualMatch) continue;
            const bool fused = own && o.fused == t.id;
            if (!fused && o.fused) continue;
            if (own && o.role != teammate_pose::VisualClass::any &&
                (o.role == teammate_pose::VisualClass::goalkeeper) != t.goalkeeper) continue;
            if (d.gap < 0. || gap < d.gap) {
                d.gap = gap;
                d.radioAge = t.communicationAge;
            }
            const auto& history = o.memory;
            const bool continuous = history.ownFreeKick == o.ownFreeKick && history.generation == r.generation &&
                history.candidate == t.id && o.stamp >= history.lastFrame;
            const bool held = continuous && history.confirmed == t.id &&
                o.stamp + o.age - history.confirmedAt <= (o.ownFreeKick ? scanGap : .50) &&
                (!o.ownFreeKick || (r.trusted && history.evidence >= teamThreshold));
            const bool fresh = visualMatch ||
                (r.trusted && t.communicationAge <= (o.ownFreeKick ? 1.6 : .50) && o.age <= .35);
            const bool planned = r.receiving && team_play::distance(t.communicationPosition, r.target) < .65;
            const double uncertainty = std::sqrt(std::max(0., o.variance + t.communicationVariance));
            const double gate = std::clamp(.60 + uncertainty + (planned ? .30 : 0.), .60, 1.60);
            // A plan by itself cannot distinguish a receiver from a marker.
            // Accumulate a motion baseline before accepting a distant unknown.
            bool candidate = gap <= 1.60 && (held || (fresh && (own || gap <= gate)));
            if (o.distant) {
                const double angle = bearingGap(o.observer, o.position, t.communicationPosition);
                const double range = team_play::distance(o.observer, t.communicationPosition);
                const double radialGate = std::clamp(.23 * range + (planned ? .30 : 0.), 1.2, 2.4);
                candidate = angle <= .085 && gap <= radialGate &&
                    (held || (fresh && (own || gap <= .60 || (planned && angle <= .045))));
            }
            // A tick while the camera is pointed elsewhere is not a new
            // observation. Keep the accumulator, but never seed it from old data.
            if (o.ownFreeKick && (!r.trusted || (!held && !fresh))) continue;
            if (!fused && !candidate) {
                if (choice[i] == -1) d.reason = !fresh ? "stale_radio_or_vision" : "outside_gate";
                continue;
            }
            ++claims[j];
            if (choice[i] != -1) {
                choice[i] = -2;
                d.reason = "multiple_mates";
                continue;
            }
            choice[i] = static_cast<int>(j);
            d.reason = fused ? "fusion" : own ? "own_shirt" : held ? "recent_shirt" : "pending";
        }
    }
    for (size_t i = 0; i < seen.size(); ++i) {
        const auto& o = seen[i];
        auto& m = o.memory;
        auto& d = result[i];
        if (choice[i] < 0 || (claims[choice[i]] != 1 && !o.fused)) {
            if (choice[i] >= 0) d.reason = "multiple_tracks";
            m = {};
            continue;
        }
        const auto& r = reports[choice[i]];
        const int id = r.mate.id;
        d.radioAge = r.mate.communicationAge;
        d.gap = team_play::distance(o.position, r.mate.communicationPosition);
        const double frameGap = o.ownFreeKick && m.confirmed ? scanGap : .35;
        if (m.candidate != id || o.stamp < m.lastFrame || o.stamp - m.lastFrame > frameGap ||
            m.ownFreeKick != o.ownFreeKick || m.generation != r.generation ||
            (o.ownFreeKick && m.evidence && o.stamp + o.age - m.lastOwn > scanGap)) {
            m = {};
            m.candidate = id;
            m.generation = r.generation;
            m.ownFreeKick = o.ownFreeKick;
        }
        if (o.stamp != m.lastFrame) {
            if (!m.frames || o.stamp - m.firstFrame > .65) {
                m.firstOdom = o.odom;
                m.firstFrame = o.stamp;
            }
            m.lastFrame = o.stamp;
            m.frames = std::min(3u, m.frames + 1);
            m.ownFrames = o.shirt == Shirt::own ? std::min(3u, m.ownFrames + 1) : 0;
            if (o.ownFreeKick && o.shirt == Shirt::own) {
                m.evidence = std::min(teamThreshold * teamThreshold, m.evidence + 1);
                m.lastOwn = o.stamp;
            }
        }
        if (o.shirt == Shirt::own) {
            if (o.ownFreeKick ? m.evidence >= teamThreshold :
                (o.fused || m.ownFrames >= 3 || (m.confirmed == id && o.stamp - m.confirmedAt <= .50))) {
                d.teammate = m.confirmed = id;
                m.confirmedAt = o.stamp;
            } else d.reason = "own_unassigned";
        } else if (m.confirmed == id && o.stamp + o.age - m.confirmedAt <= (o.ownFreeKick ? scanGap : .50)) {
            d.teammate = id;
        } else if (m.frames >= 3 && (d.gap <= .60 || movingTogether(o, r, odomToFieldYaw))) {
            d.suspected = id;
            d.reason = d.gap <= .60 ? "close_track" : "motion";
        } else if (m.frames >= 3) d.reason = "no_motion_match";
    }
    return result;
}
} // namespace pass_identity
