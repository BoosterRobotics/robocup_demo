#include "utils/motion_executor.h"
#include <atomic>
#include <chrono>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("isolated_motion_executor_test");
    std::atomic<int> beats{0};
    std::atomic<bool> blocked{false}, passed{false};
    MotionExecutor motion(*node);
    auto heartbeat = node->create_wall_timer(std::chrono::milliseconds(50), [&] { ++beats; }, motion.group());
    // Simulate JPEG/sensor work blocking the normal executor for longer than
    // the real 500 ms deadman. Exercise the actual production executor helper.
    rclcpp::executors::SingleThreadedExecutor normal;
    auto slow = node->create_wall_timer(std::chrono::milliseconds(20), [&] {
        if (blocked.exchange(true)) return;
        const int before = beats.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(800));
        passed = beats.load()-before >= 8;
        normal.cancel();
    });
    normal.add_node(node);
    motion.start();
    normal.spin();
    motion.stop();
    const int stopped = beats.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const bool ok = passed.load() && beats.load() == stopped;
    rclcpp::shutdown();
    if (!ok) { std::cerr << "heartbeat stalled behind normal callbacks, or survived shutdown\n"; return 1; }
    std::cout << "Motion executor: heartbeat continues across 800 ms main-executor stall; shutdown joins callbacks\n";
}
