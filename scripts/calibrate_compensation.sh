#!/usr/bin/env bash
# Estimate head-to-camera pitch and yaw offsets from the touchline.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
    cat <<'EOF'
Usage: scripts/calibrate_compensation.sh --left|--right

Set field_type in config/local/player.json, then face your team's penalty mark:
  field_type  --left (x, y, yaw)    --right (x, y, yaw)
  SField      (-3.0, +3.0, -pi/2)   (-3.0, -3.0, +pi/2)
  MField      (-4.9, +4.5, -pi/2)   (-4.9, -4.5, +pi/2)
  LField      (-8.5, +7.0, -pi/2)   (-8.5, -7.0, +pi/2)
Stop any match or preview first.

The script enters Custom mode under B-Human manual control and moves the head
to six poses (pitch 10/30 deg, yaw -25/0/+25 deg). At each pose it waits for
3 s of stability, then captures 8 frames. Leave the sticks centered.
Press y to update both vision.yaml files and config/local/camera.json, and save
a copy at ~/Workspace/compensation_calibration/<timestamp>/camera.json.
Press n to skip or q to quit. Restart vision to apply the saved angles.
EOF
}
side=
for arg in "$@"; do
    case "$arg" in
        --left|--right)
            [[ -z $side ]] || { echo 'Choose exactly one of --left or --right.' >&2; exit 2; }
            side=${arg#--} ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -n $side ]] || { usage >&2; exit 2; }

source scripts/internal/k1/k1_env.sh
source scripts/internal/camera/k1_camera.sh
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$UID}"
exec 9>"$XDG_RUNTIME_DIR/soccer-python.lock"
flock -n 9 || { echo 'Match, preview or calibration already running. Stop it first.' >&2; exit 1; }
mkdir -p build
exec 8>build/k1-build.lock
flock -n 8 || { echo 'K1 build in progress. Wait for it to finish before calibrating.' >&2; exit 1; }
k1_source_ros built
python3 scripts/internal/motion/motion_service.py check
python3 - <<'PY'
from scripts.internal.k1.k1_agent_manager import control, DEFAULT_AGENT_ID
active = control("status", DEFAULT_AGENT_ID).get("result") or {}
if (active.get("agent") or {}).get("id") not in (None, "com.boosterobotics.default"):
    raise SystemExit("Stop the active Agent before calibration")
PY
camera_args vision
prepare_camera
# Reuse the preview scope so stop.sh can interrupt the sweep. The scope
# contains only this client and its vision children, never the motion service.
exec systemd-run --user --scope --collect --quiet \
    --unit="soccer-python-$(systemd-escape --path "$PWD")-vision.scope" \
    -p KillSignal=SIGINT -p TimeoutStopSec=20s \
    python3 -u -m scripts.internal.camera.calibrate_compensation --side "$side" --transport "$selected_transport"
