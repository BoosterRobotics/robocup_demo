#pragma once

#include <algorithm>

namespace velocity_limits
{
struct Limits { double x, y, yaw; };
// Context limits remain independent of the normal-play command ceilings.
constexpr Limits kSetPlay{0.7, 0.43, 0.88};
constexpr Limits kAvoidance{0.5, 0.4, 1.0};

inline void apply(double &x, double &y, double &yaw, const Limits &limits)
{
    x = std::clamp(x, -limits.x, limits.x);
    y = std::clamp(y, -limits.y, limits.y);
    yaw = std::clamp(yaw, -limits.yaw, limits.yaw);
}
} // namespace velocity_limits
