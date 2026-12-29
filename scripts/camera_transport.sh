#!/usr/bin/env bash
# Run on Orin. Select the camera services by deployment, then switch transport.
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
camera_dir="$root_dir/scripts/internal/camera"
mode="${1:-status}"
usage() {
    echo "Usage: $0 --setup-ssh | --check-ssh"
    echo "       $0 tcp|topic|status [--orin-bridge]"
    echo "       $0 topic --repair-topic-calibration"
}
invalid_args() { usage >&2; exit 2; }
if [[ $mode == -h || $mode == --help ]]; then
    usage
    echo 'Run --setup-ssh once on the Orin to enroll a dedicated key if needed.'
    echo 'Use X5_HOST for the SSH host or alias. --check-ssh checks key access without touching the camera or clock.'
    echo 'Synchronizes X5 from Orin before switching. Stop vision, calibration and matches first.'
    echo 'TCP: auto-detect 490-byte left/right or 858-byte packed stereo calibration.'
    echo 'Topic: use ROS CameraInfo. Only --repair-topic-calibration replaces the X5 ROS cache.'
    exit 0
fi
x5_host="${X5_HOST:-192.168.127.10}"
[[ $x5_host =~ ^[a-zA-Z0-9][a-zA-Z0-9_.:-]*$ ]] || { echo 'Invalid X5_HOST address or SSH alias.' >&2; exit 2; }
key_dir="${XDG_CONFIG_HOME:-$HOME/.config}/soccer-python/x5/$x5_host"
identity="$key_dir/id_ed25519"
destination="root@$x5_host"
ssh_options=(-o ConnectTimeout=8 -o BatchMode=yes -o StrictHostKeyChecking=yes)
if [[ $mode == --setup-ssh || $mode == --check-ssh ]]; then
    # A shared connection can outlive the credentials used to open it.
    ssh_options+=(-o ControlPath=none)
fi
x5=(ssh "${ssh_options[@]}" "$destination")
use_identity() {
    x5=(ssh "${ssh_options[@]}" -o IdentitiesOnly=yes -i "$identity" "$destination")
}
if [[ -f $identity ]]; then
    use_identity
fi
ssh_help() {
    echo "Cannot connect to $destination. Run $0 --setup-ssh on the Orin or see docs/README.md." >&2
}

# Only explicit setup may prompt. Never change the user's SSH config or
# replace an existing identity, including after an interrupted setup.
setup_ssh() {
    if "${x5[@]}" true 2>/dev/null; then
        return
    fi
    for tool in ssh-keygen ssh-copy-id; do
        command -v "$tool" >/dev/null || { echo "Missing $tool. Install openssh-client." >&2; exit 1; }
    done
    umask 077
    # ssh-copy-id needs a scratch directory under ~/.ssh on a fresh Orin.
    mkdir -p "$HOME/.ssh" "$key_dir"
    exec 8>"$key_dir/setup.lock"
    flock -n 8 || { echo 'X5 SSH setup is already running.' >&2; exit 1; }
    if [[ ! -e $identity && ! -e $identity.pub && ! -L $identity && ! -L $identity.pub ]]; then
        ssh-keygen -q -t ed25519 -N '' -C "soccer-python X5" -f "$identity"
    elif [[ ! -f $identity || ! -f $identity.pub || -L $identity || -L $identity.pub ]]; then
        echo "Incomplete or linked key pair in $key_dir. Check both files before retrying." >&2
        exit 1
    fi
    echo "Enrolling the public key on $destination. Verify the board fingerprint if prompted."
    ssh-copy-id -o ConnectTimeout=8 -o StrictHostKeyChecking=ask -i "$identity.pub" "$destination"
    use_identity
}
if [[ $mode == --check-ssh || $mode == --setup-ssh ]]; then
    [[ $# == 1 ]] || invalid_args
    if [[ $mode == --setup-ssh ]]; then
        setup_ssh
    fi
    "${x5[@]}" true || { ssh_help; exit 1; }
    echo "X5 SSH access OK: $x5_host"
    exit 0
fi
case "$mode" in tcp|topic|status) ;; *) invalid_args ;; esac
[[ $# -le 2 ]] || invalid_args
option="${2:-}"
case "$option" in
    ''|--orin-bridge) ;;
    --repair-topic-calibration) [[ "$mode" == topic ]] || invalid_args ;;
    *) invalid_args ;;
esac
exec 9>"${XDG_RUNTIME_DIR:-/run/user/$UID}/soccer-python.lock"
if ! flock -n 9 || pgrep -x vision_node >/dev/null; then
    echo 'Stop vision, calibration or the match before synchronizing X5 or switching cameras.' >&2
    exit 1
fi

# Discover the backend without stopping anything. --orin-bridge still needs X5 clock sync.
bridge=booster-x5-camera-depth.service
probe='state=$(systemctl show -p LoadState --value cam_stream.service) || [ "$state" = not-found ] || exit 1; printf "%s\n" "$state"'
if [[ "$option" == --orin-bridge ]]; then probe='echo not-found'; fi
probe_status=0
sender_state="$("${x5[@]}" "$probe")" || probe_status=$?
if [[ "$probe_status" == 255 ]]; then
    ssh_help
    exit 1
elif [[ "$probe_status" != 0 ]]; then
    echo "Could not query cam_stream.service on $x5_host; camera transport unchanged." >&2
    exit 1
fi
case "$sender_state" in
    loaded|masked) backend=x5 ;;
    not-found) backend=orin ;;
    *) echo "Unexpected X5 cam_stream.service LoadState: '${sender_state}'. Camera transport unchanged." >&2; exit 1 ;;
esac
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
echo "Orin: $(date -u '+%F %T UTC'); synchronizing X5..."
if ! timeout 30 "${x5[@]}" python3 -u - "$(date +%s)" < "$root_dir/scripts/x5/sync_clock.py"; then
    echo 'Time sync FAILED. Camera services and configuration unchanged.' >&2
    exit 1
fi
echo 'X5 time sync OK.'
if [[ "$mode" == status ]]; then
    echo "Vision configuration: $(python3 "$camera_dir/set_camera_transport.py" "$root_dir" current)"
    if [[ "$backend" == orin ]]; then
        echo 'TCP: factory stream; Topic: Orin receiver CameraInfo'
        systemctl show "$bridge" -p ActiveState -p UnitFileState
        ss -tnp '( dport = :7654 )'
        exit 0
    fi
    "${x5[@]}" 'systemctl show cam_stream start_camera start_stereo -p Id -p ActiveState -p UnitFileState; ss -tnp | grep :7654 || true
        echo "TCP calibration: /etc/cam_stream/calib_eeprom.yaml"
        cache=$(systemctl show start_camera -p Environment --value | tr " " "\n" | sed -n "s/^CAMERA_CALIB_CACHE_DIR=//p")
        echo "Topic calibration: ${cache:-/run/booster/camera}/calibration.yaml (ROS CameraInfo)"
        if [ ! -s /usr/hobot/bin/sc132gs_tuning.json ] && [ -f /root/sc132gs_tuning-3.2.3.json ]; then
            echo "WARNING: missing SC132GS ISP tuning file /usr/hobot/bin/sc132gs_tuning.json"
        fi
        journalctl -u cam_stream -n 10 --no-pager | grep -E "cap L=|Timeout occurred" | tail -2 || true'
    exit 0
fi
# Repeating tcp on an already configured K1 needs only a fresh-frame check.
if [[ $mode == tcp && $backend == x5 && $sender_state == loaded ]] &&
   [[ $(python3 "$camera_dir/set_camera_transport.py" "$root_dir" current) == tcp ]] &&
   "${x5[@]}" 'systemctl is-active --quiet cam_stream.service &&
       systemctl is-enabled --quiet cam_stream.service &&
       ! systemctl is-active --quiet start_camera.service start_stereo.service'; then
    if [[ -n $(ss -Htn state established '( dport = :7654 )') ]]; then
        echo 'TCP already active and in use. Stop the camera client before checking frames.' >&2
        exit 1
    fi
    echo 'Camera already in TCP mode. Checking frames without switching services.'
    python3 "$root_dir/scripts/check_camera.py" tcp --require-calibration
    echo 'Camera transport: tcp'
    exit 0
fi
state_root="${XDG_STATE_HOME:-$HOME/.local/state}/soccer-python/camera"
mkdir -p "$state_root"
state_dir="$(mktemp -d "$state_root/$(date +%Y%m%d_%H%M%S)_XXXXXX")"
# Check and back up all relevant configs before changing the camera services.
python3 "$camera_dir/set_camera_transport.py" "$root_dir" "$mode" --backup-only "$state_dir"
if [[ "$backend" == orin ]]; then
    systemctl show "$bridge" -p ActiveState -p UnitFileState > "$state_dir/orin-before.txt"
    if [[ "$mode" == topic ]]; then
        sudo systemctl start "$bridge"
        systemctl is-active --quiet "$bridge"
    else
        "$camera_dir/stop_camera_bridge.sh" --receivers-only
    fi
else
    "${x5[@]}" 'systemctl is-enabled cam_stream start_camera start_stereo || true; systemctl is-active cam_stream start_camera start_stereo || true' > "$state_dir/x5-before.txt"
    if [[ "$mode" == tcp ]]; then
        # Check deployment before stopping the existing stream.
        "${x5[@]}" 'test -x /root/cam_test/build/cam_stream && test -s /etc/cam_stream/calib_eeprom.yaml && systemctl cat cam_stream.service >/dev/null'
        "$camera_dir/stop_camera_bridge.sh" --receivers-only
    fi
    if [[ "$option" == --repair-topic-calibration ]]; then
        "${x5[@]}" bash -s < "$root_dir/scripts/x5/cache_topic_calibration.sh"
    fi
    "${x5[@]}" bash -s -- "$mode" "$option" <<'REMOTE'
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
    # An already running ROS camera only reads the new cache on restart.
    if [[ ${2:-} == --repair-topic-calibration ]]; then
        systemctl stop start_stereo.service start_camera.service
    fi
    systemctl unmask start_camera.service start_stereo.service
    systemctl enable start_camera.service start_stereo.service
    systemctl start start_camera.service start_stereo.service
    sleep 2
    systemctl is-active --quiet start_camera.service start_stereo.service
fi
REMOTE
fi
python3 "$camera_dir/set_camera_transport.py" "$root_dir" "$mode"
"$camera_dir/stop_camera_bridge.sh" --video-mode "$mode"
echo "Checking $mode image and calibration. Backup: $state_dir"
if [[ "$mode" == topic ]]; then
    set +u
    source "$root_dir/scripts/internal/k1/setup_booster_env.sh"
    set -u
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
    export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
    export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-/opt/booster/BoosterRos2/fastdds_profile_udp_only.xml}"
fi
python3 "$root_dir/scripts/check_camera.py" "$mode" --require-calibration
echo "Camera transport: $mode"
echo 'Run ./scripts/start_vision.sh to preview or ./scripts/start_real.sh to play.'
