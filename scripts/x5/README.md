# BHuman X5 camera tools

`update_x5` is copied unchanged from
`BHumanCodeRelease/Util/X5Camera/update_x5` (ARM64).
SHA-256: `4ae65816aa0b48d2e6b9ac9f6ae316fe94d671a45e7b01e417eb723a8f260b3a`.
The matching receiver protocol is implemented in `src/vision/src/tcp_camera.cpp`.

This product includes software developed by B-Human (http://www.b-human.de).
See `LICENSE.bhuman`. The upstream binary installs the camera sender and chrony;
it is only needed on robots without `cam_stream.service`. Use
`scripts/install_x5_tcp.sh --install` on Orin, not BHuman's full install script.

`cache_topic_calibration.sh` is a demo compatibility helper, not part of the
upstream installer. It validates the robot's existing BHuman calibration cache
and configures the new ROS launcher to reuse it without rewriting EEPROM.
Use it only when the firmware's EEPROM decoder generated invalid calibration:
`scripts/camera_transport.sh topic --repair-topic-calibration`.
