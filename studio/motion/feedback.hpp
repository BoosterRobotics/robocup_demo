#pragma once

#include <chrono>
#include <cstdint>

namespace studio {
using Steady = std::chrono::steady_clock;
using Time = Steady::time_point;

// Studio may pause the physics engine indefinitely. A wall-clock gap should
// suppress readiness immediately on expiry, but must not drop the simulated
// robot into Damping while its world is frozen.
struct Feedback {
  static constexpr auto timeout = std::chrono::milliseconds(750);
  Time clock{}, sensor{}, mode{};
  std::int64_t sensor_us = -1, lost_us = -1;

  bool fresh(Time now, std::int64_t sim_us, double sensor_timeout) const {
    return sensor_us >= 0 && sim_us >= sensor_us && sim_us - sensor_us < sensor_timeout * 1e6 &&
           now - clock < timeout && now - sensor < timeout;
  }

  bool confirmed(Time now) const { return mode != Time{} && now - mode < timeout; }

  bool lost(bool valid, std::int64_t sim_us, double grace) {
    if (valid) lost_us = -1;
    else if (lost_us < 0) lost_us = sim_us;
    return lost_us >= 0 && sim_us - lost_us >= grace * 1e6;
  }
};
} // namespace studio
