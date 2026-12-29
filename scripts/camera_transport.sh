#!/usr/bin/env bash
# Run on Orin. Select the camera services by deployment, then switch transport.
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-status}"
print_usage() {
    echo "Usage: camera_transport.sh [status|tcp|topic] [--orin-bridge]"
    echo "       camera_transport.sh topic --repair-topic-calibration"
    echo "Default: query the camera backend over SSH. Switching changes services and vision settings."
    echo "--orin-bridge uses the local receiver. Repair reuses a validated calibration cache on X5."
}
usage() { print_usage >&2; exit 2; }
for argument in "$@"; do
    case "$argument" in -h|--help) print_usage; exit 0 ;; esac
done
case "$mode" in tcp|topic|status) ;; *) usage ;; esac
[[ $# -le 2 ]] || usage
option="${2:-}"
case "$option" in
    ''|--orin-bridge) ;;
    --repair-topic-calibration) [[ "$mode" == topic ]] || usage ;;
    *) usage ;;
esac
if [[ "$mode" != status ]] && pgrep -x vision_node >/dev/null; then
    echo 'Stop vision before changing transport; restart vision and brain after switching.' >&2
    exit 1
fi
# Some factory X5s always send TCP. On those robots the Orin receiver
# publishes the ROS topics and is the only service to switch.
bridge=booster-x5-camera-depth.service
if [[ "$option" == --orin-bridge ]]; then
    # Compatibility with callers that explicitly use a local receiver.
    backend=orin
else
    x5_host="${X5_HOST:-192.168.127.10}"
    ssh_args=(-o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new "root@$x5_host")
    ssh_cmd=(ssh)
    # systemctl may return a nonzero status for a missing unit. Keep that
    # distinct from SSH failures and systemd errors (neither identifies a robot).
    probe='state=$(systemctl show -p LoadState --value cam_stream.service) || [ "$state" = not-found ] || exit 1; printf "%s\n" "$state"'
    probe_status=0
    sender_state="$(ssh -o BatchMode=yes "${ssh_args[@]}" "$probe" 2>/dev/null)" || probe_status=$?
    if [[ "$probe_status" == 255 ]]; then
        command -v sshpass >/dev/null || { echo 'Install sshpass or configure X5 SSH keys.' >&2; exit 1; }
        if [[ -z "${X5_PASSWORD:-}" ]]; then
            read -r -s -p 'X5 root password: ' X5_PASSWORD || { echo 'Cannot identify the camera backend without X5 SSH access.' >&2; exit 1; }
            echo
        fi
        export SSHPASS="$X5_PASSWORD"
        ssh_cmd=(sshpass -e ssh)
        sender_state="$("${ssh_cmd[@]}" "${ssh_args[@]}" "$probe")"
    elif [[ "$probe_status" != 0 ]]; then
        echo "Could not query cam_stream.service on $x5_host; camera transport unchanged." >&2
        exit 1
    fi
    case "$sender_state" in
        loaded|masked) backend=x5 ;;
        not-found) backend=orin ;;
        *) echo "Unexpected X5 cam_stream.service LoadState: '${sender_state}'. Camera transport unchanged." >&2; exit 1 ;;
    esac
fi
if [[ "$backend" == orin ]]; then
    [[ "$option" != --repair-topic-calibration ]] || { echo 'X5 calibration repair is for the X5 topic backend.' >&2; exit 1; }
    if ! bridge_state="$(systemctl show -p LoadState --value "$bridge")" || [[ "$bridge_state" != loaded ]]; then
        echo "No usable Orin receiver: $bridge (LoadState: ${bridge_state:-unknown}). Camera transport unchanged." >&2
        exit 1
    fi
    echo "Using Orin ROS receiver: $bridge"
else
    echo "Using X5 camera services: cam_stream / start_camera / start_stereo ($x5_host)"
fi
if [[ "$mode" == status ]]; then
    if [[ "$backend" == orin ]]; then
        systemctl show "$bridge" -p ActiveState -p UnitFileState
        ss -tnp '( dport = :7654 )'
        exit 0
    fi
    "${ssh_cmd[@]}" "${ssh_args[@]}" 'systemctl is-active cam_stream start_camera start_stereo || true; systemctl is-enabled cam_stream start_camera start_stereo || true; ss -tnp | grep :7654 || true'
    exit 0
fi
state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/robocup_demo/camera/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$state_dir"
cp "$root_dir/src/vision/config/vision.yaml" "$state_dir/vision-before.yaml"
if [[ "$backend" == orin ]]; then
    systemctl show "$bridge" -p ActiveState -p UnitFileState > "$state_dir/orin-before.txt"
    if [[ "$mode" == topic ]]; then
        sudo systemctl start "$bridge"
        systemctl is-active --quiet "$bridge"
    else
        "$root_dir/scripts/stop_camera_bridge.sh" --receivers-only
    fi
else
    "${ssh_cmd[@]}" "${ssh_args[@]}" 'systemctl is-enabled cam_stream start_camera start_stereo || true; systemctl is-active cam_stream start_camera start_stereo || true' > "$state_dir/x5-before.txt"
    if [[ "$mode" == tcp ]]; then
        # Check deployment before stopping the existing stream.
        "${ssh_cmd[@]}" "${ssh_args[@]}" 'test -x /root/cam_test/build/cam_stream && test -s /etc/cam_stream/calib_eeprom.yaml && systemctl cat cam_stream.service >/dev/null'
        "$root_dir/scripts/stop_camera_bridge.sh" --receivers-only
    fi
    if [[ "$option" == --repair-topic-calibration ]]; then
        "${ssh_cmd[@]}" "${ssh_args[@]}" bash -s < "$root_dir/scripts/x5/cache_topic_calibration.sh"
    fi
    "${ssh_cmd[@]}" "${ssh_args[@]}" bash -s -- "$mode" <<'REMOTE'
set -euo pipefail
if [[ "$1" == tcp ]]; then
    systemctl stop start_stereo.service start_camera.service
    systemctl disable start_stereo.service start_camera.service
    for unit in cam_rectify_stream cam_raw_stream cam_extra_jpg_stream cam_wordcup_stream x5_camera start_high_resolution_camera; do
        if systemctl cat "$unit.service" >/dev/null 2>&1; then
            systemctl stop "$unit.service"
            systemctl disable "$unit.service"
        fi
    done
    systemctl unmask cam_stream.service
    systemctl enable --now cam_stream.service
    sleep 2
    systemctl is-active --quiet cam_stream.service
else
    systemctl disable --now cam_stream.service
    systemctl unmask start_camera.service start_stereo.service
    systemctl enable start_camera.service start_stereo.service
    systemctl start start_camera.service start_stereo.service
    sleep 2
    systemctl is-active --quiet start_camera.service start_stereo.service
fi
REMOTE
fi
python3 "$root_dir/scripts/internal/set_camera_transport.py" "$root_dir" "$mode"
"$root_dir/scripts/stop_camera_bridge.sh" --video-mode "$mode"
echo "Camera transport: $mode. Backup: $state_dir"
echo 'Restart vision and brain to use the selected transport.'
