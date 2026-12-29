#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo "Usage: change_custom.sh [--check] [--timeout SECONDS]"
    echo "Stand still in factory Walk mode, release the sticks, then run without --check."
    echo "Waits for Custom + BHuman readiness. --check reads status without sending a takeover request."
    echo "The timeout is 3 to 60 seconds and defaults to 10."
}
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
    esac
done

# Reject malformed requests before loading ROS or querying the deployed service.
validate_arguments() {
    local timeout
    while (( $# )); do
        case "$1" in
            --check) shift; continue ;;
            --timeout) shift; timeout=${1:-} ;;
            --timeout=*) timeout=${1#*=} ;;
            *) usage >&2; return 2 ;;
        esac
        if ! LC_ALL=C awk -v t="$timeout" 'BEGIN {
            exit !(t ~ /^[+]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/ && t+0 >= 3 && t+0 <= 60)
        }'; then
            echo "Expected --timeout between 3 and 60 seconds." >&2
            return 2
        fi
        shift
    done
}
validate_arguments "$@"

export ROBOCUP_ROOT
ROBOCUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROBOCUP_ROOT"
if [[ ! -f install/setup.bash ]]; then
    echo "No installation found. Run ./scripts/install.sh and ./scripts/build.sh first." >&2
    exit 1
fi
source ./scripts/internal/runtime_env.sh
python3 ./scripts/motion_service.py check
exec python3 ./scripts/internal/change_custom.py "$@"
