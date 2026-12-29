#include "booster_vision/vision_node.h"

int main(int argc, char **argv) {
    // The K1 already runs separate TCP, inference and scanline workers. Avoid
    // waking a CPU-wide pool for each 544x448 conversion and 640x640 resize.
    cv::setNumThreads(2);
    const auto arguments = rclcpp::remove_ros_arguments(argc, argv);
    if (arguments.size() < 2 || arguments.size() > 3) {
        std::cerr << "Usage: vision_node <config_template_file> [config_file]" << std::endl;
        return -1;
    }
    rclcpp::init(argc, argv);

    std::string node_name = "vision_node";
    auto node = std::make_shared<booster_vision::VisionNode>(node_name);

    std::string config_template_path = arguments[1];
    std::string config_path = "";
    if (arguments.size() > 2) {
        config_path = arguments[2];
    }
    node->Init(config_template_path, config_path);

    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
    executor.add_node(node);
    executor.spin();
    node->StopDetection();

    return 0;
}
