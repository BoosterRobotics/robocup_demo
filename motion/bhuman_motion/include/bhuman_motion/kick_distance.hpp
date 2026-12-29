#pragma once

#include <algorithm>
#include <cmath>

namespace kick_distance {
constexpr double minimum=.50, maximum=20.;
constexpr double minSpeed=.50, maxSpeed=3.40, modelFactor=.10;

// B-Human KickLengthConverter and K1 WalkingEngine, with metre units.
inline double speedForLength(double length, double deceleration, bool strong=false) {
    if (strong) return maxSpeed;
    return std::clamp(std::sqrt(2.*deceleration*std::clamp(length,minimum,maximum)),minSpeed,maxSpeed);
}
inline bool validSpeed(double mps) {
    return std::isfinite(mps) && mps>=minSpeed && mps<=maxSpeed+1e-6;
}
inline double lengthForArrival(double distance,double arrivalSpeed,double deceleration) {
    return distance+arrivalSpeed*arrivalSpeed/(2.*std::max(.05,deceleration));
}
}
