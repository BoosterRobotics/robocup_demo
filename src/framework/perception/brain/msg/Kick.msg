std_msgs/Header header
float64 x # ball pos to robot x
float64 y # ball pos to robot y
float64 dir # disired kick dir relative to robot, rad
float64 goal_x # goal pos to robot x
float64 goal_y # goal pos to robot y
float64 robot_theta_to_field # robot theta to field, rad
float64 power # BHuman K1 target launch speed in m/s (0.5–3.4); factory backend retains its own command units.
