#!/usr/bin/env bash
set -euo pipefail
for argument in "$@"; do
    case "$argument" in
        -h|--help)
            echo "Usage: start_joystick.sh [ROS arguments...]"
            echo "Publish joystick input in the foreground. Example: start_joystick.sh -p device_id:=1"
            exit 0
            ;;
    esac
done
export ROBOCUP_ROOT
ROBOCUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROBOCUP_ROOT"
source ./scripts/internal/runtime_env.sh --optional-workspace
if ! ros2 pkg prefix joy >/dev/null; then
    echo "ROS 2 package 'joy' is required. On ROS 2 Humble, install ros-humble-joy." >&2
    exit 1
fi
exec ros2 run joy joy_node --ros-args -p autorepeat_rate:=0.0 "$@"
