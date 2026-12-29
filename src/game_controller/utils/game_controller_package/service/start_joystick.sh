#!/usr/bin/env bash
set -e

usage() {
    printf '%s\n' \
        "Usage: ${0##*/} [-h|--help]" \
        "With no arguments, run the standalone ROS 2 joystick node from /opt/robocup" \
        "with automatic repeat disabled. Requires the ROS 2 Humble joy package."
}

if (( $# )); then
    if [[ $# == 1 && ( $1 == -h || $1 == --help ) ]]; then
        usage
        exit 0
    fi
    usage >&2
    exit 2
fi

source /opt/ros/humble/setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE=/opt/robocup/service/fastdds.xml
source /opt/robocup/install/setup.bash
exec ros2 run joy joy_node --ros-args -p autorepeat_rate:=0.0
