#!/usr/bin/env bash
# Only the camera, TensorRT detector, field lines and ROS bridge. No motion or strategy.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: scripts/start_vision.sh [show_det:=true|false] [show_seg:=true|false] [save_data:=false|true]'
    echo 'Defaults: show_det:=true show_seg:=false save_data:=false. show_seg previews field lines.'
    echo 'show_det:=true opens the Detection window with distance and x/y in metres (use ssh -X).'
    echo 'Switch camera video with scripts/camera_transport.sh tcp|topic. Ctrl+C to stop.'
    exit
fi
for arg in "$@"; do
    case "$arg" in
        show_det:=true|show_det:=false|show_seg:=true|show_seg:=false|save_data:=true|save_data:=false) ;;
        *) echo "Unknown option: $arg (only show_det:=, show_seg:= and save_data:= are supported)" >&2; exit 2 ;;
    esac
done
source scripts/internal/k1/k1_env.sh
source scripts/internal/camera/k1_camera.sh
k1_source_ros built
# Show detections and range without saving images. Command-line overrides take precedence.
camera_args vision show_det:=true save_data:=false "$@"
# A standalone preview must never replace a running match.
exec 9>"${XDG_RUNTIME_DIR:-/run/user/$UID}/soccer-python.lock"
flock -n 9 || { echo 'Source match or vision already running. Stop it first.' >&2; exit 1; }
prepare_camera
echo "Vision only. Live logs also saved to $PWD/vision.log and vision_bridge.log. Ctrl+C to stop."
export SOCCER_VISION_CONSOLE=1
exec systemd-run --user --scope --collect --quiet \
    --unit="soccer-python-$(systemd-escape --path "$PWD")-vision.scope" \
    -p KillSignal=SIGINT -p TimeoutStopSec=20s \
    ros2 launch scripts/internal/k1/k1_source.launch.py vision_only:=true "${vision_args[@]}"
