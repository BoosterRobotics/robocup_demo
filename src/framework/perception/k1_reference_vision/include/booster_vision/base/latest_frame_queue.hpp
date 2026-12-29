#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

namespace booster_vision {

// A running frame is never interrupted. At most one newer frame waits for the
// single inference worker; replacing a pending frame bounds latency and memory.
template <typename T>
class LatestFrameQueue {
public:
    using Clock = std::chrono::steady_clock;
    struct Frame {
        T value;
        Clock::time_point received;
    };
    struct Counts {
        uint64_t received = 0;
        uint64_t superseded = 0;
    };

    void Push(T value, Clock::time_point received = Clock::now()) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopped_) return;
            ++counts_.received;
            if (pending_) ++counts_.superseded;
            pending_ = Frame{std::move(value), received};
        }
        ready_.notify_one();
    }

    bool Wait(Frame &frame) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this]() { return stopped_ || pending_.has_value(); });
        if (stopped_) return false;
        frame = std::move(*pending_);
        pending_.reset();
        return true;
    }

    // For a rate-limited consumer only: wait before processing the frame already
    // obtained by Wait(), then replace it with the newest pending frame. Taking
    // the latest *after* the wait avoids adding a full period of image latency.
    // The producer and other queues never wait here; Stop() interrupts the wait.
    bool WaitLatestUntil(Frame &frame, Clock::time_point deadline) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait_until(lock, deadline, [this]() { return stopped_; });
        if (stopped_) return false;
        if (pending_) {
            ++counts_.superseded; // The previously selected frame is replaced too.
            frame = std::move(*pending_);
            pending_.reset();
        }
        return true;
    }

    void Stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
            pending_.reset();
        }
        ready_.notify_all();
    }

    Counts TakeCounts() {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto counts = counts_;
        counts_ = {};
        return counts;
    }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::optional<Frame> pending_;
    bool stopped_ = false;
    Counts counts_;
};

} // namespace booster_vision
