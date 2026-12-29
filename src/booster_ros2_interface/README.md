# Booster robot interfaces

The ROS 2 package in this directory is named **`booster_interface`**.
Its [messages](msg/) define IMU and joint state, motor commands, odometry,
remote control and API data. [RpcService](srv/RpcService.srv) defines the
request and response for a service call. The separate
[`booster_msgs` package](../booster_msgs/msg/) supplies `BinaryData`,
`RpcReqMsg` and `RpcRespMsg`. Keep both packages available to Brain.

Build and inspect the interfaces from the workspace root with ROS 2 Humble.
These commands do not start a node or send a motion command.

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-up-to booster_interface booster_msgs
source install/setup.bash
ros2 interface show booster_interface/msg/LowState
ros2 interface show booster_interface/srv/RpcService
ros2 interface show booster_msgs/msg/RpcReqMsg
```

Field order, array sizes and types form part of the robot's wire contract.
Check the matching firmware and SDK before changing them. Rebuild downstream
packages and run the [DDS tests](../../CONTRIBUTING.md) after a schema change.
