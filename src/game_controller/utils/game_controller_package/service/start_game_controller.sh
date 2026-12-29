#!/usr/bin/env bash
set -e

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            printf '%s\n' \
                "Usage: ${0##*/} [-h|--help] [gc_ip:=IPV4] [port:=PORT] [ROS 2 launch options]" \
                "Run the standalone GameController receiver from /opt/robocup." \
                "Set GC_IP for the allowed sender and GC_PORT for the UDP port (1-65535)."
            exit 0
            ;;
    esac
done

source /opt/ros/humble/setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE=/opt/robocup/service/fastdds.xml
source /opt/robocup/install/setup.bash

args=()
if [[ -n "${GC_IP:-}" ]]; then
    args+=("gc_ip:=$GC_IP")
fi
if [[ -n "${GC_PORT:-}" ]]; then
    args+=("port:=$GC_PORT")
fi
exec ros2 launch game_controller launch.py "${args[@]}" "$@"
