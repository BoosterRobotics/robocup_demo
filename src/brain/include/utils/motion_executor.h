#pragma once

#include <rclcpp/rclcpp.hpp>
#include <thread>
#include <atomic>

// Heartbeat/status callbacks must not queue behind image encoding or sensor
// callbacks. Only explicitly assigned callbacks run here; BrainData stays on
// its existing executor/tick threads.
class MotionExecutor {
public:
    explicit MotionExecutor(rclcpp::Node& node)
    {
        group_ = node.create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
        rclcpp::ExecutorOptions options;
        options.context = node.get_node_base_interface()->get_context();
        context_ = options.context;
        executor_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>(options);
        executor_->add_callback_group(group_, node.get_node_base_interface());
    }
    ~MotionExecutor() { stop(); }
    const rclcpp::CallbackGroup::SharedPtr& group() const { return group_; }
    void start()
    {
        running_.store(true);
        thread_ = std::thread([this] {
            while (running_.load() && rclcpp::ok(context_))
                executor_->spin_once(std::chrono::milliseconds(50));
        });
    }
    void stop()
    {
        running_.store(false);
        executor_->cancel();
        if (thread_.joinable()) thread_.join();
    }
private:
    rclcpp::CallbackGroup::SharedPtr group_;
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    rclcpp::Context::SharedPtr context_;
};
