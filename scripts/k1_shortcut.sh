#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
args=("$@")
if [[ $# -gt 0 && $1 != -h && $1 != --help ]]; then
    set --
    source scripts/internal/k1/k1_env.sh
    k1_source_ros built
fi
exec python3 scripts/internal/k1/k1_shortcut.py "${args[@]}"
