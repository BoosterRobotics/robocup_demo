#!/usr/bin/env bash
# Also sourced by start_real.sh to hold the lifecycle lock until scope registration.
set -euo pipefail
case "${1:-}" in
    -h|--help) echo 'Usage: ./scripts/stop.sh  (stop this match and vision preview; keep B-Human motion)'; exit ;;
    '') ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$UID}"
match_scope="soccer-python-$(systemd-escape --path "$PWD").scope"
exec 8>"$XDG_RUNTIME_DIR/$match_scope.lock"
flock -w 30 8 || { echo 'Another K1 start/stop operation is pending.' >&2; exit 1; }

# A synchronous stop waits for all descendants, including orphaned ROS nodes.
for unit in "$match_scope" "${match_scope%.scope}-vision.scope"; do
    state=$(systemctl --user show --property=ActiveState --value "$unit")
    if [[ $state != inactive ]]; then
        systemctl --user stop "$unit"
        state=$(systemctl --user show --property=ActiveState --value "$unit")
        [[ $state == inactive ]] || { echo "Group $unit still $state; aborting." >&2; exit 1; }
    fi
done
echo 'Match and preview stopped. Independent B-Human motion unchanged.'
