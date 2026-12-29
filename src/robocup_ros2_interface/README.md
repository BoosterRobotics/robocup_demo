# RoboCup perception and referee interfaces

Two ROS 2 packages connect external observations to the strategy node.

| Package | Producer | Messages to start with |
| --- | --- | --- |
| [vision_interface](src/vision_interface/msg/) | [Vision](../vision/) | `Detections`, `LineSegments`, `CalParam` |
| [game_controller_interface](src/game_controller_interface/msg/) | [GameController receiver](../game_controller/README.md) | `GameControlData`, `TeamInfo`, `RobotInfo` |

Run from the workspace root with ROS 2 Humble to generate both packages
and inspect the schemas without a camera, referee connection or robot.

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-up-to vision_interface game_controller_interface
source install/setup.bash
ros2 interface show vision_interface/msg/Detections
ros2 interface show game_controller_interface/msg/GameControlData
```

When adding a message, register its file and imported packages in the
corresponding `CMakeLists.txt` and declare dependencies in `package.xml`.
Rebuild producers and consumers together after changes. Check the referee
decoder separately against the wire format.
