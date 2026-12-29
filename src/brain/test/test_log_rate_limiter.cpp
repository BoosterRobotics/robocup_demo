#include "utils/log_rate_limiter.h"

#include <atomic>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    using Clock = LogRateLimiter::Clock;
    const Clock::time_point start{};
    LogRateLimiter limiter;
    check(limiter.due("image", 2, "sample", start), "first image due");
    check(limiter.due("image", 2, "sample", start), "due check must not consume sample");
    check(limiter.accept("image", 2, "sample", start), "first image admitted");
    check(!limiter.accept("image", 2, "sample", start + std::chrono::milliseconds(499)), "image capped at 2 Hz");
    check(limiter.accept("image", 2, "sample", start + std::chrono::milliseconds(500)), "exact period admitted");
    check(limiter.accept("other_image", 2, "sample", start), "entities sampled independently");
    check(limiter.accept("image", 2, "clear", start + std::chrono::milliseconds(501)), "clear immediately removes geometry");
    check(!limiter.accept("image", 2, "clear", start + std::chrono::milliseconds(502)), "repeated clears sampled");
    check(limiter.accept("image", 2, "sample", start + std::chrono::milliseconds(503)), "geometry restored immediately after clear");
    check(limiter.accept("state", 2, "chase", start), "initial decision recorded");
    check(limiter.accept("state", 2, "kick", start + std::chrono::milliseconds(1)), "decision changes not lost");
    check(!limiter.accept("state", 2, "kick", start + std::chrono::milliseconds(2)), "stable decision sampled");
    limiter.reset();
    check(limiter.accept("image", 2, "sample", start), "rotation re-emits first sample");
    for (int i = 0; i < 10; ++i) {
        check(limiter.accept("unlimited", 0, {}, start), "zero disables sampling");
        check(limiter.accept("unlimited", -1, {}, start), "negative disables sampling");
    }
    check(!limiter.accept("invalid", std::numeric_limits<double>::quiet_NaN(), {}, start), "NaN rejected");

    // Simulate 10 s of a 100 Hz control loop without sleeping or running ROS.
    limiter.reset();
    int visual = 0, debug = 0, scalar = 0, image = 0, depth = 0;
    for (int i = 0; i < 1000; ++i) {
        const auto now = start + std::chrono::milliseconds(10 * i);
        visual += limiter.accept("visual", 5, {}, now);
        debug += limiter.accept("debug", 2, {}, now);
        scalar += limiter.accept("scalar", 5, {}, now);
        image += limiter.accept("image", 2, {}, now);
        depth += limiter.accept("depth", 1, {}, now);
    }
    check(visual == 50 && debug == 20 && scalar == 50 && image == 20 && depth == 10,
          "category rates must bound samples, independently of 100 Hz producer");

    limiter.reset();
    std::atomic<int> admitted{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) threads.emplace_back([&]() {
        for (int j = 0; j < 100; ++j) admitted += limiter.accept("shared", 5, {}, start);
    });
    for (auto &thread : threads) thread.join();
    check(admitted == 1, "concurrent writers must not exceed rate");
    std::cout << "PASS: sampling counts, independent paths, events, clear/restore, rotation, concurrency\n";
}
