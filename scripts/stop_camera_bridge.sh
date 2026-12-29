#!/usr/bin/env bash
# Arbitrate the single X5 TCP connection and the legacy ROS RGB consumer.
set -euo pipefail
usage() {
    echo "Usage: stop_camera_bridge.sh [--if-tcp [name:=value ...] | --receivers-only | --video-mode tcp|topic]"
    echo "With no arguments, stop X5 TCP receivers and pause the legacy video service."
    echo "--if-tcp follows the configured transport and launch overrides. Offline mode leaves services alone."
    echo "--receivers-only skips video management. --video-mode manages only the legacy video service."
}
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
    esac
done

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
transport=tcp
receivers_only=false
video_only=false
if [[ "${1:-}" == --if-tcp ]]; then
    shift
    # Both the full demo and the standalone vision launcher forward ROS assignments.
    for arg in "$@"; do
        if [[ ! $arg =~ ^[a-zA-Z_][a-zA-Z_0-9]*:=.+ ]]; then
            usage >&2
            exit 2
        fi
        case "${arg%%:=*}" in
            offline_mode)
                value=${arg#*:=}
                case "${value,,}" in
                    true|false|yes|no|on|off|1|0) ;;
                    *) echo "Invalid offline_mode. Use true or false." >&2; exit 2 ;;
                esac ;;
            camera_transport)
                if [[ $arg != camera_transport:=tcp && $arg != camera_transport:=topic ]]; then
                    echo "Expected camera_transport:=tcp or camera_transport:=topic." >&2
                    exit 2
                fi ;;
            vision_config_path|show_det|show_seg|save_data|save_depth|save_fps|detection_model_path|\
            segmentation_model_path|camera_type|motion_backend|start_motion|motion_config|tree|pos|role|\
            sim|disable_log|disable_com|gc_ip) ;;
            *) echo "Unknown launch argument: $arg" >&2; exit 2 ;;
        esac
    done
    transport="$(python3 - "$root_dir" "$@" <<'PY'
from pathlib import Path
import sys
import yaml
install = Path(sys.argv[1]) / 'install'
directory = install / 'vision/share/vision/config'
if not (directory / 'vision.yaml').is_file():
    directory = install / 'share/vision/config'
config_override = ''
override = ''
offline = False
for arg in sys.argv[2:]:
    key, sep, value = arg.partition(':=')
    if key == 'vision_config_path' and sep:
        config_override = value
    if key == 'camera_transport' and sep:
        override = value
    if key == 'offline_mode' and sep:
        offline = value.lower() in ('true', 'yes', 'on', '1')
transport = 'topic'
if config_override and (Path(config_override) / 'vision.yaml').is_file():
    directory = Path(config_override)
for name in ('vision.yaml', 'vision_local.yaml'):
    path = directory / name
    if path.exists():
        config = yaml.safe_load(path.read_text()) or {}
        transport = (config.get('camera') or {}).get('transport', transport)
print('offline' if offline else (override or transport))
PY
)"
elif [[ $# == 1 && $1 == --receivers-only ]]; then
    receivers_only=true
elif [[ $# == 2 && $1 == --video-mode && ( $2 == tcp || $2 == topic ) ]]; then
    video_only=true
    transport="$2"
elif (( $# )); then
    usage >&2
    exit 2
fi
case "$transport" in
    offline) exit 0 ;;
    topic|tcp) ;;
    *) echo "Unknown camera transport: $transport" >&2; exit 1 ;;
esac
bdb=/opt/booster/bin/bdb
if [[ -f /opt/booster/env/containerd_ports.env ]]; then
    source /opt/booster/env/containerd_ports.env
elif [[ -f /opt/booster/env/containerd.env ]]; then
    source /opt/booster/env/containerd.env
fi
video_service() { python3 "$root_dir/scripts/internal/camera_video_service.py" "$transport" "$bdb"; }
if [[ "$transport" == topic || "$video_only" == true ]]; then
    video_service
    exit 0
fi
if [[ -x "$bdb" ]] && "$bdb" service status ros.booster.x5_camera.head --json >/dev/null 2>&1; then
    "$bdb" service kill ros.booster.x5_camera.head --json >/dev/null
fi
for unit in booster-x5-camera.service booster-x5-camera-depth.service; do
    if systemctl is-active --quiet "$unit"; then
        echo "Stopping $unit to release the X5 TCP camera connection."
        sudo systemctl stop "$unit"
    fi
done
if pgrep -f '^/[^ ]*/cam_stream_receiver_ros2( |$)' >/dev/null; then
    echo 'A camera TCP receiver is still running. Stop its owner before starting vision.' >&2
    exit 1
fi
if pgrep -f '(^|[[:space:]])[^[:space:]]*/tcp_camera_server\.py([[:space:]]|$)' >/dev/null; then
    echo 'A tcp_camera_server.py receiver is still running. Stop its owner before starting vision.' >&2
    exit 1
fi
if [[ "$receivers_only" == false ]]; then video_service; fi
