#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo "Usage: stop.sh"
    echo "Revoke automatic takeover and stop strategy, vision and GameController for this checkout."
    echo "The independent motion service stays running. Camera services are left unchanged."
}
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
    esac
done
if (( $# )); then
    usage >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python3 ./scripts/manage_demo.py stop
