std_msgs/Header header
float64 x # Ball x-coordinate in the robot frame.
float64 y # Ball y-coordinate in the robot frame.
float64 dir # Desired kick direction relative to the robot, in radians.
float64 goal_x # Target x-coordinate in the robot frame.
float64 goal_y # Target y-coordinate in the robot frame.
float64 robot_theta_to_field # Robot heading in the field frame, in radians.
float64 power # B-Human K1 launch speed in m/s (0.5–3.4). The factory backend uses its own units.
