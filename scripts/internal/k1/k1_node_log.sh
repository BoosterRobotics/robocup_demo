#!/usr/bin/env bash
# ROS launch prefix. exec preserves the PID and signal handling of each node.
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
case "${1##*/}" in
    vision_node) log=vision ;;
    reference_vision_bridge) log=vision_bridge ;;
    localization_node) log=localization ;;
    game_controller_node) log=game_controller ;;
    python*) log=brain ;;
    *) echo "Unexpected ROS executable: $1" >&2; exit 1 ;;
esac
if [[ ${SOCCER_VISION_CONSOLE:-0} == 1 && ( $log == vision || $log == vision_bridge ) ]]; then
    # Keep the node as the launch process so Ctrl+C reaches it directly.
    exec > >(tee -a "$log.log") 2>&1
else
    exec >> "$log.log" 2>&1
fi
echo "--- $(date -Is) $log pid=$$ ---"
export PYTHONUNBUFFERED=1
exec stdbuf -oL -eL "$@"
