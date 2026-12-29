#!/usr/bin/env bash
# Arbitrate the single X5 TCP connection and the legacy ROS RGB consumer.
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
transport=tcp
receivers_only=false
video_only=false
if [[ "${1:-}" == --if-tcp ]]; then
    shift
    transport="$(python3 "$root_dir/scripts/internal/camera/set_camera_transport.py" "$root_dir" current "$@")"
elif [[ "${1:-}" == --receivers-only ]]; then
    receivers_only=true
elif [[ "${1:-}" == --video-mode ]]; then
    video_only=true
    transport="${2:?Expected tcp or topic}"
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
video_service() { python3 "$root_dir/scripts/internal/camera/camera_video_service.py" "$transport" "$bdb"; }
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
