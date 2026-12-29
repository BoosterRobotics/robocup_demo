#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Keep the chase preset independent of the automatic Custom handoff.
exec "$script_dir/start.sh" --no-custom tree:=chase disable_log:=true disable_com:=true save_data:=true "$@"
