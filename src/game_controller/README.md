# GameController receiver

This ROS 2 package decodes RoboCup Humanoid v12 and v20 UDP broadcasts and
publishes `game_controller_interface/msg/GameControlData` on
`/robocup/game_controller`. The brain sends return packets separately.

The [supervised demo](../../README.md) starts its own receiver. Set
`gc_ip:=ADDRESS` on the demo command line to select the referee's IPv4
address for both reception and return packets. Only one receiver can bind
the UDP port at a time.

## Test the receiver independently

From a ROS 2 Humble workspace root, build the receiver and launch it with
the referee's **sender address**. Replace the example address with the one
on your network.

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-up-to game_controller
source install/setup.bash
ros2 launch game_controller launch.py gc_ip:=192.168.30.236 port:=3838
```

The example shows the standalone launch defaults. In another terminal,
source the same ROS environment and workspace, then check the topic.

```bash
ros2 topic info -v /robocup/game_controller
ros2 topic echo /robocup/game_controller
```

If a publisher appears but no messages arrive, check the sender address,
UDP port and receiver logs for rejected packets. The receiver checks the
header, length and protocol version before publishing. Running the executable
directly with `ros2 run` disables address filtering by default. The standalone
launch file enables `enable_ip_white_list` and puts the supplied sender in
`ip_white_list`. An empty list with filtering enabled blocks every sender.

For independent boot services, see the optional
[GameController and joystick installer](utils/game_controller_package/readme.md).
