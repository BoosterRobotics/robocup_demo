#!/usr/bin/env bash
set -euo pipefail
for argument in "$@"; do
    case "$argument" in
        -h|--help)
            echo "Usage: start_brain.sh [ROS launch arguments...]"
            echo "Run Brain in the foreground. Use --show-args to inspect the installed launch file."
            exit 0
            ;;
    esac
done
export ROBOCUP_ROOT
ROBOCUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROBOCUP_ROOT"
source ./scripts/internal/runtime_env.sh
exec ros2 launch brain launch.py "$@"
