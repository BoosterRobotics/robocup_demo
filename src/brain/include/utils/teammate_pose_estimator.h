#pragma once

#include "utils/team_play.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace teammate_pose {

constexpr double visualRadioMismatch = 1.337;
constexpr double communicationReset = .702;
constexpr double openingVisualRadius = 1.337;

enum class VisualClass { any, fieldPlayer, goalkeeper };

struct Estimate {
    team_play::Point position{};
    double variance = 0.;
    bool valid = false;
    bool reliableVision = false;
    double visionWeight = 0.;
};

struct Teammate {
    int id = 0;
    team_play::Point communicationPosition{};
    double communicationVariance = .25;
    double communicationAge = 0.;
    bool available = false;
    bool goalkeeper = false;
    bool openingReceiver = false;
    team_play::Point openingSlot{};
};

struct VisualObservation {
    int key = -1;
    team_play::Point position{};
    double variance = .25;
    double stamp = 0.;
    double age = 0.;
    VisualClass classification = VisualClass::any;
    int previousTeammate = 0;
    unsigned sightings = 0;
    bool ownShirt = false;
    bool fallen = false;

    bool classified() const {
        return ownShirt && classification != VisualClass::any && !fallen && sightings > 0 &&
            age >= 0. && age <= .65 && std::isfinite(stamp) && variance > 0. && variance < 100. &&
            std::isfinite(position.x) && std::isfinite(position.y);
    }

    bool usable() const {
        return classified() && sightings >= 2;
    }

    bool reliable() const {
        return usable() && sightings >= 3 && age <= .35 && variance <= .36;
    }
};

struct Match {
    int visualKey = -1;
    int teammateId = 0;
    double separation = 0.;
    bool anchored = false;
};

class Filter {
public:
    void reset() {
        *this = {};
    }

    bool updateCommunication(uint64_t key, team_play::Point position, double variance, double age = 0.) {
        if (!finite(position) || !validVariance(variance) || !(age >= 0. && age <= 2.3)) {
            reset();
            return false;
        }
        if ((key >> 32) != (lastCommunicationKey_ >> 32) || (key == lastCommunicationKey_ && age < lastAge_))
            reset();
        const bool repeated = radio_.valid && key == lastCommunicationKey_;
        if (repeated) {
            // A prediction is not another independent measurement. Grow
            // uncertainty by elapsed time and distance, not by tick count.
            if (age > lastAge_)
                radio_.variance += .025 * (age - lastAge_) + .12 * team_play::distance(position, radioPosition_);
            radio_.position.x += position.x - radioPosition_.x;
            radio_.position.y += position.y - radioPosition_.y;
        } else if (!radio_.valid || team_play::distance(position, radio_.position) >= communicationReset ||
                   team_play::distance(position, estimate_.position) >= communicationReset) {
            radio_ = {position, variance, true};
            lastVisionStamp_ = -std::numeric_limits<double>::infinity();
        } else {
            radio_.variance += .12 * team_play::distance(position, radioPosition_);
            fuse(radio_, position, variance);
        }
        radioPosition_ = position;
        radioVariance_ = variance;
        lastCommunicationKey_ = key;
        lastAge_ = age;
        // Each strategy tick starts with a radio-only prior. A lost or ambiguous
        // association must immediately remove the previous visual correction.
        estimate_ = radio_;
        return !repeated;
    }

    bool updateVision(const VisualObservation& visual, bool anchored = false) {
        if (!radio_.valid || !visual.usable() || visual.stamp < lastVisionStamp_)
            return false;
        const double gap = team_play::distance(visual.position, radioPosition_);
        if (gap >= visualRadioMismatch && !(anchored && visual.reliable())) return false;
        lastVisionStamp_ = visual.stamp;
        // The tracker already smooths consecutive images. Reprojecting a frame
        // or receiving another packet must not count that image twice.
        estimate_ = radio_;
        if (visual.reliable()) {
            // Radio pose errors can be systematic. Repeated reports cannot
            // erase that uncertainty when a unique local track disagrees.
            const double priorVariance = std::max({radioVariance_, 2. * visual.variance, gap * gap});
            estimate_ = {radioPosition_, priorVariance, true, true};
        }
        estimate_.visionWeight = fuse(estimate_, visual.position, visual.variance);
        return true;
    }

    const Estimate& estimate() const { return estimate_; }
    team_play::Point communicationPosition() const { return radioPosition_; }

private:
    static bool finite(team_play::Point p) {
        return std::isfinite(p.x) && std::isfinite(p.y);
    }

    static bool validVariance(double variance) {
        return std::isfinite(variance) && variance > 0. && variance < 100.;
    }

    static double fuse(Estimate& estimate, team_play::Point measurement, double variance) {
        const double gain = estimate.variance / (estimate.variance + variance);
        estimate.position.x += gain * (measurement.x - estimate.position.x);
        estimate.position.y += gain * (measurement.y - estimate.position.y);
        estimate.variance = std::max(.0025, (1. - gain) * estimate.variance);
        return gain;
    }

    Estimate radio_, estimate_;
    team_play::Point radioPosition_{};
    double radioVariance_ = 0.;
    uint64_t lastCommunicationKey_ = 0;
    double lastAge_ = 0.;
    double lastVisionStamp_ = -std::numeric_limits<double>::infinity();
};

inline std::vector<Match> associate(const std::vector<Teammate>& teammates,
                                    const std::vector<VisualObservation>& observations) {
    struct Pair {
        size_t observation = 0;
        size_t teammate = 0;
        double score = 0.;
        double separation = 0.;
        bool anchored = false;
    };
    std::vector<Pair> pairs;
    for (size_t v = 0; v < observations.size(); ++v) {
        const auto& visual = observations[v];
        if (!visual.usable()) continue;
        for (size_t m = 0; m < teammates.size(); ++m) {
            const auto& mate = teammates[m];
            if (!mate.available || mate.id <= 0 || mate.communicationAge < 0. ||
                mate.communicationAge > 2.3) continue;
            if (visual.classification == VisualClass::fieldPlayer && mate.goalkeeper) continue;
            if (visual.classification == VisualClass::goalkeeper && !mate.goalkeeper) continue;
            const double separation = team_play::distance(visual.position, mate.communicationPosition);
            if (!std::isfinite(separation)) continue;
            double score = separation;
            if (visual.previousTeammate == mate.id) score -= .22;
            bool anchored = visual.previousTeammate == mate.id;
            if (mate.openingReceiver) {
                if (visual.position.y * mate.openingSlot.y <= 0.) continue;
                const bool competing = std::any_of(observations.begin(), observations.end(), [&](const auto& other) {
                    return other.key != visual.key && other.classified() &&
                        other.classification == visual.classification && other.position.y * mate.openingSlot.y > 0.;
                });
                if (competing) continue;
                const double slotDistance = team_play::distance(visual.position, mate.openingSlot);
                anchored = slotDistance < openingVisualRadius;
                if (!anchored) continue;
                score -= .30 * std::clamp(1. - slotDistance, 0., 1.);
            }
            if (separation >= visualRadioMismatch && !(anchored && visual.reliable())) continue;
            pairs.push_back({v, m, score, separation, anchored});
        }
    }

    constexpr double associationMargin = .20;
    std::vector<unsigned> visualCandidatesPerTeammate(teammates.size(),0);
    for (const auto& pair : pairs) ++visualCandidatesPerTeammate[pair.teammate];
    std::vector<Match> matches;
    for (size_t candidateIndex = 0; candidateIndex < pairs.size(); ++candidateIndex) {
        const auto& candidate = pairs[candidateIndex];
        if (visualCandidatesPerTeammate[candidate.teammate] != 1) continue;
        double bestForObservation = std::numeric_limits<double>::infinity();
        for (size_t otherIndex = 0; otherIndex < pairs.size(); ++otherIndex) {
            if (candidateIndex == otherIndex) continue;
            const auto& other = pairs[otherIndex];
            if (other.observation == candidate.observation)
                bestForObservation = std::min(bestForObservation, other.score);
        }
        const bool observationUnique = bestForObservation - candidate.score >= associationMargin;
        if (!observationUnique) continue;
        if (candidate.separation >= visualRadioMismatch && std::isfinite(bestForObservation)) continue;
        matches.push_back({observations[candidate.observation].key,
            teammates[candidate.teammate].id,candidate.separation,candidate.anchored});
    }
    return matches;
}

} // namespace teammate_pose
