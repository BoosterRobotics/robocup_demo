#include <iostream>
#include <rclcpp/rclcpp.hpp>
#include <memory>
#include <thread>

#include "brain.h"
#include "kickoff_audio.h"

#define HZ 100

using namespace std;

int main(int argc, char **argv)
{

    rclcpp::init(argc, argv);

    std::shared_ptr<Brain> brain = std::make_shared<Brain>();

    // Load parameters and build the behavior tree before starting any worker.
    brain->init();

    // Run the strategy tick and kickoff audio on separate threads.
    std::atomic<bool> stopping{false};
    thread audio(runKickoffAudio,std::ref(*brain),std::cref(stopping));
    thread t([&brain, &stopping]() {
        using Clock = std::chrono::steady_clock;
        const auto period = std::chrono::milliseconds(1000 / HZ);
        auto next = Clock::now();
        while (!stopping && rclcpp::ok()) {
            const auto start = Clock::now();
            brain->tick();
            if (brain->log->enabled()) {
                const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
                brain->log->setTimeNow();
                brain->log->log("performance/brain_tick", rerun::Scalar(elapsed.count()));
            }
            next += period;
            const auto now = Clock::now();
            if (next < now) next = now + period;
            std::this_thread::sleep_until(next);
        }
    });

    // Isolate joystick, GameController and whistle callbacks in their own ROS context.
    rclcpp::Context::SharedPtr controllerContext = rclcpp::Context::make_shared();
    controllerContext->init(argc, argv);
    thread t1([&brain, &controllerContext]() {

        rclcpp::NodeOptions opt;
        opt.context(controllerContext);
        auto node = rclcpp::Node::make_shared("brain_node_ext", opt);
        auto sub1 = node->create_subscription<booster_interface::msg::RemoteControllerState>("/remote_controller_state", 10, bind(&Brain::joystickCallback, brain, std::placeholders::_1));
        // A backlog of referee messages is not a current budget or match state.
        auto sub2 = node->create_subscription<game_controller_interface::msg::GameControlData>(
            "/robocup/game_controller", 1, bind(&Brain::gameControlCallback, brain, std::placeholders::_1));
        auto whistle = node->create_subscription<std_msgs::msg::String>(
            "/whistle_detected",rclcpp::SensorDataQoS().keep_last(1),
            [brain](const std_msgs::msg::String& event) {
                if (event.data=="whistle_detected") brain->kickoffWhistle(brain->kickoffWhistleEpoch());
            });

        rclcpp::ExecutorOptions options;
        options.context = controllerContext;
        rclcpp::executors::SingleThreadedExecutor executor(options);
        executor.add_node(node);
        executor.spin();
    });

    // Process the remaining callbacks on the main thread.
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(brain);
    executor.spin();

    stopping = true;
    audio.join();
    controllerContext->shutdown("main executor stopped");
    t.join();
    t1.join();
    rclcpp::shutdown();
    return 0;
}
