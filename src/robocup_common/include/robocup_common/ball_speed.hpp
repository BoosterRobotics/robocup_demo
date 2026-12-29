// Adapted from B-Human Code Release 2026. See LICENSE.bhuman.
#pragma once

#include <algorithm>
#include <cmath>

namespace robocup_common::ball_speed {
inline constexpr double minimum = .50, maximum = 20.;
inline constexpr double minSpeed = .50, maxSpeed = 3.40, modelFactor = .10;
inline constexpr double nativeBallDeceleration = .30; // Default/K1 ballSpecification.cfg

// B-Human KickLengthConverter and K1 WalkingEngine, in metres and m/s.
inline double speedForLength(double length, double deceleration, bool strong = false) {
    if (strong) return maxSpeed;
    return std::clamp(std::sqrt(2. * deceleration * std::clamp(length, minimum, maximum)), minSpeed, maxSpeed);
}

// The model input uses the K1 ball specification independently of the estimator.
inline double nativeSpeedForLength(double length, bool strong = false) {
    return speedForLength(length, nativeBallDeceleration, strong);
}

inline double nativeDribbleLength(double ballX, double halfField, double penaltyDepth,
                                 double goalAreaDepth, bool close) {
    if (!close) return .75; // GoToBallAndDribble default
    const double begin = (halfField - penaltyDepth) * .5;
    const double end = halfField - goalAreaDepth;
    const double t = std::clamp((ballX - begin) / std::max(.01, end - begin), 0., 1.);
    const double far = std::min(5., end - begin);
    return far + (.50 - far) * t;
}

inline bool validSpeed(double mps) {
    return std::isfinite(mps) && mps >= minSpeed && mps <= maxSpeed + 1e-6;
}

inline double lengthForArrival(double distance, double arrivalSpeed, double deceleration) {
    return distance + arrivalSpeed * arrivalSpeed / (2. * std::max(.05, deceleration));
}
} // namespace robocup_common::ball_speed
