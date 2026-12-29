#pragma once

#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "RoboCupGameControlData.h"
#include "game_controller_protocol_v20.h"
#include "game_controller_interface/msg/game_control_data.hpp"

class GameControllerNode : public rclcpp::Node
{
public:
    explicit GameControllerNode(const std::string &name);
    ~GameControllerNode() override;

    // Bind the UDP socket and start receiving GameController broadcasts.
    void init();

private:
    void spin();
    bool check_ip_white_list(const std::string &ip) const;

    // Map both wire formats to the same ROS 2 message.
    void handle_packet(const HlRoboCupGameControlData &data,
                       game_controller_interface::msg::GameControlData &msg);
    void handle_packet(const game_controller_protocol_v20::GameControlData &data,
                       game_controller_interface::msg::GameControlData &msg);

    int _port;
    bool _enable_ip_white_list;
    std::vector<std::string> _ip_white_list;
    int _socket = -1;
    std::atomic<bool> _stopping{false};
    std::thread _thread;
    rclcpp::Publisher<game_controller_interface::msg::GameControlData>::SharedPtr _publisher;
};
