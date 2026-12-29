#!/usr/bin/env bash
# Optional first-time deployment, on Orin only. Already installed robots only
# need camera_transport.sh. This is the original BHuman camera-only installer,
# not BHuman's full robot/motion installer.
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
usage() {
    echo "Usage: install_x5_tcp.sh --install"
    echo 'Deploys the bundled BHuman sender to X5 and configures chrony/camera services.'
    echo 'Replaces the X5 topic camera service. Existing installations: use camera_transport.sh instead.'
}
for argument in "$@"; do
    case "$argument" in -h|--help) usage; exit 0 ;; esac
done
if (( $# == 0 )); then usage; exit 0; fi
if (( $# != 1 )) || [[ "$1" != --install ]]; then
    usage >&2
    exit 2
fi
[[ "$(uname -m)" == aarch64 ]] || { echo 'Run this installer on the Orin robot.' >&2; exit 1; }
command -v sshpass >/dev/null || { echo 'Install sshpass first.' >&2; exit 1; }
"$root_dir/scripts/stop_camera_bridge.sh" --receivers-only
cd "$root_dir/scripts/x5"
sudo ./update_x5
"$root_dir/scripts/camera_transport.sh" tcp
