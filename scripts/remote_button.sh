#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo "Usage: remote_button.sh {localize|strategy|manual}"
    echo "Send one LT+A, LT+B or LT+X button press and verify who has control."
    echo "Strategy can move the robot. Manual mode is not an emergency stop."
}
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
    esac
done
if [[ ${1:-} == -- ]]; then shift; fi
if [[ $# != 1 || ! $1 =~ ^(localize|strategy|manual)$ ]]; then
    usage >&2
    exit 2
fi

export ROBOCUP_ROOT
ROBOCUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROBOCUP_ROOT/scripts/internal/runtime_env.sh"
exec python3 "$ROBOCUP_ROOT/scripts/internal/remote_button.py" "$@"
