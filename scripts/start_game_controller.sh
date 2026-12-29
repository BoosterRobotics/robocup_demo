#!/usr/bin/env bash
set -euo pipefail
for argument in "$@"; do
    case "$argument" in
        -h|--help)
            echo "Usage: start_game_controller.sh [ROS launch arguments...]"
            echo "Run the GameController receiver in the foreground. Use --show-args to inspect launch settings."
            exit 0
            ;;
    esac
done
export ROBOCUP_ROOT
ROBOCUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROBOCUP_ROOT"
source ./scripts/internal/runtime_env.sh
exec ros2 launch game_controller launch.py "$@"
