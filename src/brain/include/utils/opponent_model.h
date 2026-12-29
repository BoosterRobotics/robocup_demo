#pragma once

#include "utils/play_ball/team_colors.h"
#include "utils/team_world.h"

// Tactical memory adapted from B-Human 2026 GlobalOpponentsTracker /
// GlobalOpponentsHypothesis (LICENSE.bhuman). K1 keeps estimates in odometry
// coordinates; a correction to our field pose therefore moves the whole view.
namespace team_world {
using bhuman_play_ball::Shirt;

class OpponentModel {
public:
    static constexpr double maxRange = 9., lifetime = 5., interceptionAge = 2.2;
    struct Percept {
        Point odom;
        double variance, radius;
        Shirt shirt;
        bool fallen;
        unsigned localId; // for matching a physical body / pass identity, 0 if distant
    };
    struct Track {
        Point odom;
        double variance, radius, stamp;
        unsigned localId, count, missed;
        int team;
        bool fallen, associated;

        bool usable(double now) const {
            return count >= 3 && team >= 0 && !associated && now >= stamp && now - stamp < lifetime;
        }
    };
    using Footprint = std::array<Point, 4>; // camera corners on the ground, in odometry

    struct Estimate {
        Point position;
        double age, radius;
        unsigned localId;
        bool identified, fallen;
    };

    std::vector<Estimate> estimates(double now, Point origin, double yaw, Point halfField) const {
        const double c = std::cos(yaw), s = std::sin(yaw);
        std::vector<Estimate> result;
        for (const auto& h : hypotheses) {
            if (!h.usable(now)) continue;
            const Point p{origin.x + c * h.odom.x - s * h.odom.y, origin.y + s * h.odom.x + c * h.odom.y};
            const double dx = std::max(0., std::abs(p.x) - halfField.x);
            const double dy = std::max(0., std::abs(p.y) - halfField.y);
            if (finite(p) && std::hypot(dx, dy) <= .5)
                result.push_back({p, now - h.stamp, h.radius, h.localId, h.team >= 4, h.fallen});
        }
        return result;
    }

    void clear() {
        hypotheses.clear();
        lastFrame = -1.;
    }

    // An unidentified obstacle matched to a radio teammate is not a
    // second, opposing player when the camera turns away.
    void associateTeammate(unsigned localId) {
        if (!localId) return;
        for (auto& h : hypotheses)
            if (h.localId == localId && h.team < 4) h.associated = true;
    }

    void update(double stamp, Point observer, const Footprint& view, const std::vector<Percept>& seen) {
        if (!std::isfinite(stamp) || !finite(observer) || stamp <= lastFrame) return;
        const double travel = lastFrame < 0. ? 0. : team_play::distance(observer, lastObserver);
        // 50 mm process noise per 30 Hz image. Unlike the local obstacle
        // smoother, also account for elapsed time and odometry motion.
        const double noise = .075 * (stamp - lastFrame) + travel * travel;
        lastObserver = observer;
        lastFrame = stamp;
        for (auto& h : hypotheses) h.variance = std::min(4., h.variance + noise);
        eraseExpired(stamp, observer);

        for (const auto& p : seen) {
            const double range = team_play::distance(observer, p.odom);
            if (!(range >= .13 && range <= maxRange && p.variance > 0. && p.variance <= 9. &&
                  p.radius > 0. && p.radius < 1.)) continue;
            const int vote = p.shirt == Shirt::own ? -1 : p.shirt == Shirt::opponent ? 1 : 0;
            // 30 cm at 1.5 m, rising to 1.1 m at 9 m.
            double best = .30 + .80 * std::clamp((range - 1.5) / 7.5, 0., 1.);
            Track* match = nullptr;
            for (auto& h : hypotheses) {
                if (h.stamp == stamp) continue; // one measurement per image
                const double d = team_play::distance(h.odom, p.odom);
                if (d < best) { best = d; match = &h; }
            }
            if (!match) {
                if (hypotheses.size() < 32)
                    hypotheses.push_back({p.odom, p.variance, p.radius, stamp, p.localId, 1, 0, vote,
                                          p.fallen, p.shirt == Shirt::own});
                continue;
            }
            auto& h = *match;
            // Robot projection provides a scalar variance on K1. For
            // isotropic covariance the 2-D Kalman gain is scalar as well.
            const double gain = h.variance / (h.variance + p.variance);
            h.odom.x += gain * (p.odom.x - h.odom.x);
            h.odom.y += gain * (p.odom.y - h.odom.y);
            h.variance = std::max(.0025, h.variance * (1. - gain));
            h.radius = (15. * h.radius + p.radius) / 16.;
            h.team = std::clamp(h.team + vote, -16, 16);
            // One spurious colour cannot flip an established defender.
            // A new, unidentified body can again be a rival after separation
            // from a previously matched teammate.
            if (vote < 0 && h.team <= 0) h.associated = true;
            if ((h.team >= 4 && vote > 0) || (h.team == 0 && p.localId != h.localId))
                h.associated = false;
            h.fallen = p.fallen;
            h.localId = p.localId;
            h.stamp = stamp;
            h.missed = 0;
            h.count = std::min(100u, h.count + 1);
        }
        mergeOverlaps();
        for (auto& h : hypotheses) {
            if (stamp - h.stamp < .30 || !inside(view, h.odom, h.radius)) continue;
            if (!occluded(h, observer, seen)) ++h.missed;
        }
        eraseExpired(stamp, observer);
    }

private:
    std::vector<Track> hypotheses;
    double lastFrame = -1.;
    Point lastObserver{};

    static bool inside(const Footprint& view, Point p, double margin) {
        int sign = 0;
        for (size_t i = 0; i < view.size(); ++i) {
            const Point a = view[i], b = view[(i + 1) % view.size()];
            const double cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
            if (!(std::abs(cross) > margin * team_play::distance(a, b))) return false;
            const int side = cross < 0. ? -1 : 1;
            if (sign && side != sign) return false;
            sign = side;
        }
        return true;
    }

    static bool occluded(const Track& h, Point observer, const std::vector<Percept>& seen) {
        const Point ray{h.odom.x - observer.x, h.odom.y - observer.y};
        const double length = std::hypot(ray.x, ray.y);
        for (const auto& p : seen) {
            const Point offset{p.odom.x - observer.x, p.odom.y - observer.y};
            const double along = team_play::dot(ray, offset);
            if (!p.fallen && along > 0. && along < length * length &&
                std::abs(ray.x * offset.y - ray.y * offset.x) <= (p.radius + h.radius) * length)
                return true;
        }
        return false;
    }

    void eraseExpired(double stamp, Point observer) {
        hypotheses.erase(std::remove_if(hypotheses.begin(), hypotheses.end(), [&](const Track& h) {
            const double range = team_play::distance(observer, h.odom);
            return h.missed >= 36 || stamp - h.stamp >= (h.count < 3 ? .85 : lifetime) ||
                   range > maxRange || range < .10;
        }), hypotheses.end());
    }

    void mergeOverlaps() {
        for (size_t i = 0; i < hypotheses.size(); ++i) {
            auto& a = hypotheses[i];
            for (size_t j = hypotheses.size(); j-- > i + 1;) {
                auto& b = hypotheses[j];
                if (std::abs(a.stamp - b.stamp) < .020 || a.team * b.team < 0 ||
                    team_play::distance(a.odom, b.odom) > a.radius + b.radius) continue;
                if (b.stamp > a.stamp) std::swap(a, b);
                const double gain = a.variance / (a.variance + b.variance);
                a.odom.x += gain * (b.odom.x - a.odom.x);
                a.odom.y += gain * (b.odom.y - a.odom.y);
                a.variance = std::max(.0025, a.variance * (1. - gain));
                a.count = std::max(a.count, b.count);
                a.team = std::clamp(a.team + b.team, -16, 16);
                if (a.team < 4) a.associated |= b.associated;
                hypotheses.erase(hypotheses.begin() + j);
            }
        }
    }
};
} // namespace team_world
