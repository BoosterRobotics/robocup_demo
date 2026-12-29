#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>

// Shared by all BT instances in one Brain. A failed attempt consumes this
// algorithm/frame too, while other algorithms can still try their fallbacks.
// Called on the tick thread under brainStateMutex_. Times use the ROS clock.
class LocalizationAttemptGate {
public:
    bool allow(const std::string &algorithm, int64_t nowNs, int64_t frameNs, double intervalMs) {
        if (nowNs <= 0 || frameNs <= 0 || frameNs > nowNs ||
            !std::isfinite(intervalMs) || intervalMs < 0.) return false;
        if (lastNowNs_ > nowNs) entries_.clear(); // simulation/clock reset
        lastNowNs_ = nowNs;
        auto &entry = entries_[algorithm];
        if (entry.attemptNs > 0 &&
            (frameNs <= entry.frameNs || (nowNs - entry.attemptNs) / 1e6 < intervalMs)) return false;
        entry = {nowNs, frameNs};
        return true;
    }

private:
    struct Entry { int64_t attemptNs = 0, frameNs = 0; };
    std::unordered_map<std::string, Entry> entries_;
    int64_t lastNowNs_ = 0;
};
