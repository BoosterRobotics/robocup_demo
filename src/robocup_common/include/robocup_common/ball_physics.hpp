#pragma once

#include <yaml-cpp/yaml.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace robocup_common {
// Positive magnitude in m/s². Only the rolling integrator uses signed acceleration.
inline double checkedRollingDeceleration(double value, const std::string& source) {
    if (!std::isfinite(value) || value < .05 || value > 3.)
        throw std::invalid_argument(source + ": expected rolling deceleration in [0.05, 3.0] m/s²");
    return value;
}

inline double loadRollingDeceleration(const std::string& path) {
    const auto config = YAML::LoadFile(path);
    const auto physics = config["ball_physics"];
    if (!physics.IsMap() || physics.size() != 1 || !physics["rolling_deceleration"])
        throw std::invalid_argument(path + ": expected ball_physics.rolling_deceleration");
    return checkedRollingDeceleration(physics["rolling_deceleration"].as<double>(), path);
}
} // namespace robocup_common
