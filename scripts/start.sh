#!/usr/bin/env bash
set -euo pipefail
export ROBOCUP_ROOT
ROBOCUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROBOCUP_ROOT"
usage() {
    echo "Usage: start.sh [--check | --foreground] [--no-custom] [motion_backend:=bhuman] [role:=striker] [gc_ip:=IP] ..."
    echo "Stops this checkout's previous nodes, starts strategy, then requests Custom via change_custom.sh."
    echo "First stand still in factory Walk and release the sticks. After Custom ready: LT+A, then LT+B."
    echo "Default: supervised background group; stop with ./scripts/stop.sh. --check never starts nodes or takes over."
    echo "--no-custom starts strategy without requesting Custom (also supported with --foreground)."
    echo "Node logs: ./vision.log, ./brain.log, ./game_controller.log (appended); background summary: ./demo.log"
}
for argument in "$@"; do
    case "$argument" in
        --help|-h) usage; exit 0 ;;
    esac
done
if [[ ! -f install/setup.bash ]]; then
    echo "No installation found. Run ./scripts/install.sh and ./scripts/build.sh first." >&2
    exit 1
fi
source ./scripts/internal/runtime_env.sh
mode=start
custom=(--auto-custom)
arguments=()
for argument in "$@"; do
    case "$argument" in
        --check|--foreground)
            if [[ "$mode" != start ]]; then
                echo "Choose only one of --check and --foreground." >&2
                exit 1
            fi
            mode="${argument#--}"
            ;;
        --no-custom) custom=() ;;
        *) arguments+=("$argument") ;;
    esac
done
python3 ./scripts/preflight.py "${custom[@]}" -- "${arguments[@]}"
if [[ "$mode" == check ]]; then exit 0; fi
./scripts/stop.sh
./scripts/stop_camera_bridge.sh --if-tcp "${arguments[@]}"
echo "Node logs: $ROBOCUP_ROOT/{vision,brain,game_controller}.log"
exec python3 ./scripts/manage_demo.py "$mode" "${custom[@]}" "${arguments[@]}"
