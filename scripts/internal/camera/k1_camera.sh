# Shared CLI and camera setup for native vision and match runs.
camera_args() {
    local mode=$1 arg name value
    shift
    local show_det=false show_seg=false show_distance=true save_data=false camera_transport=
    for arg in "$@"; do
        name=${arg%%:=*}
        value=${arg#*:=}
        case "$arg" in
            show_det:=*|show_seg:=*|show_distance:=*|save_data:=*)
                [[ $value == true || $value == false ]] || { echo "Expected true or false: $arg" >&2; return 2; }
                printf -v "$name" '%s' "$value" ;;
            camera_transport:=tcp|camera_transport:=topic) camera_transport=$value ;;
            *) echo "Unknown vision option: $arg" >&2; return 2 ;;
        esac
    done
    if [[ $show_det == true || $show_seg == true ]]; then
        if [[ -z ${DISPLAY:-} ]] || ! xdpyinfo >/dev/null 2>&1; then
            echo 'No usable X11 display. Reconnect with ssh -X, or set show_det:=false show_seg:=false.' >&2
            return 1
        fi
    elif [[ $mode == vision ]]; then
        echo 'Headless vision: no preview window. For a separate preview, stop this run first.'
        echo 'Connect with ssh -X and run ./scripts/start_vision.sh show_det:=true.'
    fi
    # Reject malformed compensation before stopping a match or taking control.
    python3 - <<'PY'
from scripts.internal.k1.robot_profile import LOCAL, camera_offsets
if LOCAL.exists():
    try:
        angles = camera_offsets(LOCAL)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{LOCAL}: {exc}")
    print(f"{LOCAL}: pitch={angles['pitch_compensation']} deg, yaw={angles['yaw_compensation']} deg")
PY
    selected_transport=$(python3 scripts/internal/camera/set_camera_transport.py "$PWD" current)
    if [[ -n $camera_transport && $camera_transport != "$selected_transport" ]]; then
        echo "Switch camera services first: ./scripts/camera_transport.sh $camera_transport" >&2
        return 1
    fi
    vision_args=("camera_transport:=$selected_transport" "show_det:=$show_det"
                 "show_distance:=$show_distance" "show_seg:=$show_seg" "save_data:=$save_data")
}

prepare_camera() {
    echo "Camera: $selected_transport"
    ./scripts/internal/camera/stop_camera_bridge.sh --if-tcp "camera_transport:=$selected_transport"
    python3 scripts/check_camera.py "$selected_transport"
}
