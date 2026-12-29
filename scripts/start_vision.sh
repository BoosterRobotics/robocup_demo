#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo "Usage: start_vision.sh [name:=value ...] [ros2 launch options]"
    echo "Start vision with recording off by default. Live mode may stop camera receivers or change video service state."
    echo "Use offline_mode:=true for replay, or --show-args / --print-description to inspect the launch file."
}
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
    esac
done

# Separate ROS launch options from the assignments used to select the camera.
# Validate the entire command before touching any service.
options=()
assignments=()
inspect=false
prefix=false
filter=false
while (( $# )); do
    arg=$1
    shift
    case "$arg" in
        --show-args|--show-arguments|--print|--print-description) inspect=true ;;
        --debug|--noninteractive|--show-all-subprocesses-output) ;;
        --launch-prefix|--launch-prefix-filter)
            if [[ -z ${1:-} || $1 == -* ]]; then usage >&2; exit 2; fi
            options+=("$arg" "$1")
            shift
            if [[ $arg == --launch-prefix ]]; then prefix=true; else filter=true; fi
            continue ;;
        --launch-prefix=?*) prefix=true ;;
        --launch-prefix-filter=?*) filter=true ;;
        -*)
            if [[ ! $arg =~ ^-[adnps]+$ ]]; then
                echo "Unknown ros2 launch option: $arg" >&2
                usage >&2
                exit 2
            fi
            if [[ $arg == *[ps]* ]]; then inspect=true; fi ;;
        *:=?*)
            key=${arg%%:=*}
            value=${arg#*:=}
            case "$key" in
                offline_mode|show_det|show_seg|save_data|save_depth)
                    case "${value,,}" in
                        true|false|yes|no|on|off|1|0) ;;
                        *) echo "Expected true or false for $key." >&2; exit 2 ;;
                    esac ;;
                save_fps)
                    if [[ ! $value =~ ^[+-]?[0-9]+$ ]]; then
                        echo "Expected an integer for save_fps." >&2
                        exit 2
                    fi ;;
                camera_transport)
                    if [[ $value != tcp && $value != topic ]]; then
                        echo "Expected camera_transport:=tcp or camera_transport:=topic." >&2
                        exit 2
                    fi ;;
                vision_config_path|detection_model_path|segmentation_model_path|camera_type) ;;
                *) echo "Unknown vision launch argument: $key" >&2; usage >&2; exit 2 ;;
            esac
            assignments+=("$arg")
            continue ;;
        *) echo "Invalid vision launch argument: $arg" >&2; usage >&2; exit 2 ;;
    esac
    options+=("$arg")
done
if [[ $filter == true && $prefix == false ]]; then
    echo "--launch-prefix-filter requires --launch-prefix." >&2
    exit 2
fi

export ROBOCUP_ROOT
ROBOCUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROBOCUP_ROOT"
source ./scripts/internal/runtime_env.sh
if [[ $inspect == true ]]; then
    exec ros2 launch vision launch.py "${assignments[@]}" "${options[@]}"
fi
./scripts/stop_camera_bridge.sh --if-tcp "${assignments[@]}"
# Only default to a GTK preview when the display is reachable (e.g. SSH -X).
preview=()
if [[ -n "${DISPLAY:-}" ]] && timeout 2s xdpyinfo >/dev/null 2>&1; then
    preview=(show_det:=true)
fi
for arg in "${assignments[@]}"; do
    [[ "$arg" == show_det:=* ]] && preview=()
done
exec ros2 launch vision launch.py "${preview[@]}" save_data:=false "${assignments[@]}" "${options[@]}"
