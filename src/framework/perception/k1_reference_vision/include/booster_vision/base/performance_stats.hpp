#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace booster_vision {

struct VisionFrameTimings {
    enum Stage : size_t {
        Image, Sync, Preprocess, Inference, Postprocess, Result, Publish, Aux, Log,
        Schedule, Total, StageCount
    };
    std::array<double, StageCount> ms{};
    double input_age_ms = -1;
    double publish_age_ms = -1;
    size_t objects = 0;
    uint64_t publication = 0;
    double publication_interval_ms = -1;
};

class VisionPerformanceStats {
public:
    using Clock = std::chrono::steady_clock;
    struct Window {
        std::array<double, VisionFrameTimings::StageCount> sum_ms{};
        uint64_t frames = 0, published = 0, failed = 0, waiting = 0;
        uint64_t input_age_samples = 0, publish_age_samples = 0;
        double input_age_ms = 0, publish_age_ms = 0;
        double seconds = 0;
    };

    void Add(const VisionFrameTimings &frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++window_.frames;
        for (size_t i = 0; i < frame.ms.size(); ++i) window_.sum_ms[i] += frame.ms[i];
        if (frame.input_age_ms >= 0) {
            window_.input_age_ms += frame.input_age_ms;
            ++window_.input_age_samples;
        }
        if (frame.publish_age_ms >= 0) {
            window_.publish_age_ms += frame.publish_age_ms;
            ++window_.publish_age_samples;
        }
    }

    void Failed() { std::lock_guard<std::mutex> lock(mutex_); ++window_.failed; }
    void Waiting() { std::lock_guard<std::mutex> lock(mutex_); ++window_.waiting; }
    void Published() { std::lock_guard<std::mutex> lock(mutex_); ++window_.published; }

    Window Take(Clock::time_point now = Clock::now()) {
        std::lock_guard<std::mutex> lock(mutex_);
        Window result = window_;
        result.seconds = std::chrono::duration<double>(now - start_).count();
        start_ = now;
        window_ = {};
        return result;
    }

private:
    std::mutex mutex_;
    Window window_;
    Clock::time_point start_ = Clock::now();
};

} // namespace booster_vision
