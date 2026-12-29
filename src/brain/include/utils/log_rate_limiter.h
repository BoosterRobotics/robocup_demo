#pragma once

#include <chrono>
#include <cmath>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

// Wall-clock sampling, independent of ROS/sensor timestamps. A different state
// is always recorded (e.g. geometry -> Clear -> geometry or a decision change).
class LogRateLimiter {
public:
    using Clock = std::chrono::steady_clock;

    bool due(std::string_view key, double hz, std::string_view state = {},
             Clock::time_point now = Clock::now()) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return dueLocked(key, hz, state, now);
    }

    bool accept(std::string_view key, double hz, std::string_view state = {},
                Clock::time_point now = Clock::now()) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!dueLocked(key, hz, state, now)) return false;
        entries_[std::string(key)] = {now, std::string(state)};
        return true;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
    }

private:
    struct Entry {
        Clock::time_point time;
        std::string state;
    };
    bool dueLocked(std::string_view key, double hz, std::string_view state, Clock::time_point now) const {
        if (hz <= 0.0) return true; // Explicitly retain original full-rate logging.
        if (!std::isfinite(hz)) return false;
        const auto it = entries_.find(std::string(key));
        return it == entries_.end() || it->second.state != state || now < it->second.time ||
               std::chrono::duration<double>(now - it->second.time).count() >= 1.0 / hz;
    }
    mutable std::mutex mutex_;
    std::unordered_map<std::string, Entry> entries_;
};
