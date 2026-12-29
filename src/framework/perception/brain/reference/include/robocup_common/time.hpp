#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>

namespace robocup_common::time {
// Only subtract timestamps from the same clock domain. DDS uses Unix wall
// stamps; each receiver reconstructs ages on its own steady clock. Simulation
// ticks use a separate elapsed clock and never renew the physical observation.
constexpr double nanosecondsBetween(std::int64_t end, std::int64_t start) {
    return static_cast<double>(end - start) * 1e-9;
}

inline std::int64_t secondsToNanoseconds(double seconds) {
    return std::llround(seconds * 1e9);
}

inline std::int64_t secondsToMicroseconds(double seconds) {
    return std::llround(seconds * 1e6);
}

inline std::int64_t wallNanoseconds() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
} // namespace robocup_common::time
