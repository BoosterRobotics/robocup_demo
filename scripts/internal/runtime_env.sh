#!/usr/bin/env bash
# Runtime setup is independent of SDK sources and ONNX build directories.
# Standalone ROS tools can use the system installation before the first build.
set +u
source "${ROBOCUP_ROS_SETUP:-/opt/ros/humble/setup.bash}"
if [[ ${1:-} != --optional-workspace || -f "$ROBOCUP_ROOT/install/setup.bash" ]]; then
    source "$ROBOCUP_ROOT/install/setup.bash"
fi
set -u
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
if [[ -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" && -f /opt/booster/BoosterRos2/fastdds_profile_udp_only.xml ]]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE=/opt/booster/BoosterRos2/fastdds_profile_udp_only.xml
fi
