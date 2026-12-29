#!/usr/bin/env bash
set -euo pipefail
mode=background
options=()
for arg in "$@"; do
    case "$arg" in
        -h|--help)
            echo 'Usage: scripts/start_real.sh [--check|--foreground] [vision options]'
            echo 'Vision defaults: show_det:=false show_seg:=false show_distance:=true save_data:=false'
            echo 'Use true or false for each option. Previews require an X11 display (ssh -X).'
            echo 'Optional: camera_transport:=tcp or camera_transport:=topic must match the current camera mode.'
            echo 'To switch modes first, run ./scripts/camera_transport.sh tcp or ./scripts/camera_transport.sh topic.'
            echo 'Set team_id, player_id, game_controller_ip and field_type in config/local/player.json.'
            echo 'Training only: SOCCER_K1_JERSEYS=29:blue:blue,31:red:red (team:field:keeper).'
            echo 'Default: stop the previous match, request Custom mode while standing and start in the background.'
            echo '--foreground keeps the match attached to this terminal.'
            echo 'Logs: demo.log, brain.log, vision.log, vision_bridge.log, localization.log, game_controller.log'
            echo '--check only: no stop, camera switch, mode request or launch.'
            echo 'To stop, press LT+Y to return to manual control, then run ./scripts/stop.sh.'
            exit ;;
        --check|--foreground)
            [[ $mode == background ]] || { echo 'Choose --check or --foreground.' >&2; exit 2; }
            mode=${arg#--} ;;
        *) options+=("$arg") ;;
    esac
done
source "$(dirname "${BASH_SOURCE[0]}")/internal/k1/k1_env.sh"
if [[ ! -f install/setup.bash ]]; then echo 'Run scripts/build_real.sh first.' >&2; exit 1; fi
# Reject configuration errors before stopping a previous session or requesting control.
if [[ -n ${SOCCER_K1_JERSEYS:-} ]]; then
    python3 src/framework/perception/game_controller/game_controller/jerseys.py
fi
SOCCER_GAME_CONTROLLER_IP=$(python3 - <<'PY_PROFILE'
import sys
from src.framework.config import local_profile
try:
    player, controller = local_profile()
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc))
print(f"K1: team_id={player.team_id} player_id={player.player_id} game_controller_ip={controller} "
      f"field_type={player.field_type}", file=sys.stderr)
print(controller)
PY_PROFILE
)
export SOCCER_GAME_CONTROLLER_IP
source scripts/internal/camera/k1_camera.sh
camera_args match "${options[@]}"
if [[ $mode == check ]]; then
    bash scripts/internal/k1/check_env.sh --built
    k1_source_ros built
    ros2 launch scripts/internal/k1/k1_source.launch.py --show-args
    echo 'Source build and launch configuration OK. No nodes started.'
    if systemctl --user is-active --quiet robocup-bhuman-motion.service; then
        echo 'Startup blocked: robocup_demo motion service is active. Return to factory control and run ./scripts/build_real.sh to migrate the service.' >&2
        exit 1
    fi
    exec ./scripts/internal/motion/change_custom.sh --check
fi
set --
source ./scripts/stop.sh
exec 9>"$XDG_RUNTIME_DIR/soccer-python.lock"
flock -n 9 || { echo 'Another K1 source runtime is running.' >&2; exit 1; }
if systemctl --user is-active --quiet robocup-bhuman-motion.service; then
    echo 'robocup_demo motion service is active. Return to factory control and run ./scripts/build_real.sh to migrate the service.' >&2
    exit 1
fi
k1_source_ros built
# Finish interactive preflight (camera arbitration can require sudo) before detaching.
python3 - <<'PY'
from scripts.internal.k1.k1_agent_manager import control
active = control('status', 'com.boosterobotics.pysoccer').get('result') or {}
agent = active.get('agent') or {}
if agent.get('id') not in (None, 'com.boosterobotics.default'):
    raise SystemExit(f"Another Agent is active: {agent.get('id')}. Stop it before launching from source.")
PY
python3 -m src.real_player --check
./scripts/internal/motion/change_custom.sh --check
prepare_camera
echo "Logs: $PWD/{demo,brain,vision,vision_bridge,localization,game_controller}.log"
command=(systemd-run --user --scope --collect --quiet --unit="$match_scope"
    -p KillSignal=SIGINT -p TimeoutStopSec=20s /bin/bash scripts/internal/k1/k1_match.sh "${vision_args[@]}")
if [[ $mode == foreground ]]; then
    exec "${command[@]}"
fi
exec python3 scripts/internal/k1/k1_background.py "${command[@]}"
