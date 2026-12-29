#!/usr/bin/env bash
# Run from a terminal in the local Booster Studio desktop session.
set -Eeuo pipefail
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
studio_dir="$scripts/internal/studio"
cd -- "$scripts/.."

usage() {
    cat <<'EOF'
Usage: ./scripts/run_bhuman_soccer.sh [--build] [--record] | --deploy-only
Start a 14 x 9 m K1 5v5 match in local Studio (red: B-Human, blue: soccer-python).
  --build    Rebuild both teams and the blue motion library
  --record   Record the 3D window in the background under ~/Videos/studio/
  --deploy-only  Deploy existing packages to an open field for manual kickoff
Set PYSOCCER_SIM_CONTAINER to select a local K1.
EOF
}
build=()
record=0
deploy_only=0
for arg in "$@"; do
    case "$arg" in
        --build) build=(--build) ;;
        --record) record=1 ;;
        --deploy-only|--menu) deploy_only=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if (( deploy_only && (record || ${#build[@]}) )); then
    usage >&2
    exit 2
fi

# Old login sessions may not have acquired the user's Docker group yet.
if ! docker info >/dev/null 2>&1; then
    if [[ ${PYSOCCER_GROUP_REEXEC:-0} != 1 && " $(id -nG "$(id -un)") " == *' docker '* ]]; then
        export PYSOCCER_GROUP_REEXEC=1 PYSOCCER_ENTRY="$scripts/run_bhuman_soccer.sh"
        # Only the literal flags validated above can reach this point.
        exec sg docker -c "exec \"\$PYSOCCER_ENTRY\" $*"
    fi
    echo "Cannot connect to Docker. Check that the daemon is running and your user has Docker access." >&2
    exit 1
fi

container=${PYSOCCER_SIM_CONTAINER:-}
if [[ -z $container && -f .booster-studio/project.json ]]; then
    container=$(python3 - <<'PY'
import json
from pathlib import Path
target = json.loads(Path('.booster-studio/project.json').read_text()).get('agentDevTarget', {})
if target.get('model') == 'Booster K1' and target.get('deviceType') == 'virtual' and target.get('serialNumber'):
    print(target['serialNumber'] + '-k1')
PY
)
fi
if [[ -z $container ]]; then
    list=(-a)
    if (( deploy_only )); then list=(); fi
    devices=$(docker ps "${list[@]}" --filter label=simulator.protocol --format '{{.Names}}')
    mapfile -t candidates < <(printf '%s\n' "$devices" | grep -E -- '-k1$' || :)
    if (( ${#candidates[@]} != 1 )); then
        echo 'Add a local K1 in Studio. If you have several, set PYSOCCER_SIM_CONTAINER.' >&2
        exit 1
    fi
    container=${candidates[0]}
fi
[[ $container =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*-k1$ ]] || { echo "Invalid local K1: $container" >&2; exit 2; }

# Lock for this launch only; detached Studio/recorder children must not hold it.
if [[ ${PYSOCCER_MATCH_LOCK:-} != "$container" ]]; then
    export PYSOCCER_MATCH_LOCK=$container
    exec flock -n -o -E 75 "${XDG_RUNTIME_DIR:?}/pysoccer-match-$container.lock" "$scripts/run_bhuman_soccer.sh" "$@"
fi
sim=/usr/local/booster_robot/booster_robocup_sim
if (( deploy_only )); then
    if [[ ${1:-} == --menu && -t 0 ]]; then
        trap 'read -r -p "Press Enter to close this window." || true' EXIT
    fi
    docker exec -i -w "$sim" "$container" .venv/bin/python - < "$studio_dir/select_5v5_scene.py"
    if command -v powerprofilesctl >/dev/null && command -v systemd-run >/dev/null &&
            ! systemctl --user is-active --quiet "pysoccer-sim-power@$container.service"; then
        sim_id=$(docker inspect --format '{{.Id}}' "$container")
        unit=booster-studio-5v5-${sim_id:0:12}
        if ! systemctl --user is-active --quiet "$unit.service"; then
            systemd-run --user --collect --unit="$unit" \
                powerprofilesctl launch --profile performance --reason 'Booster Studio K1 5v5' \
                --appid booster-studio-5v5 docker wait "$sim_id" || echo "Performance mode unavailable."
        fi
    fi
    python3 "$scripts/deploy_sim_agent.py" --container "$container" --match
    echo "Both Agents are running. Start the match in the Studio referee panel."
    exit 0
fi
mkdir -p build/logs
stamp=$(date +%Y%m%d-%H%M%S)
report="build/logs/5v5-$stamp.json"
scene="${XDG_CONFIG_HOME:-$HOME/.config}/Booster Studio/simulator-library/scenes/soccer_python_5v5_K1.bscene"
if [[ ! -s $scene ]]; then
    python3 "$scripts/build_5v5_scene.py" --output "$scene"
fi

echo "[1/5] Opening PySoccer K1 5v5 ($container)"
# If Studio was already displaying this field the helper does not reopen it.
/usr/bin/python3 "$studio_dir/activate_studio_5v5.py" --container "$container"
docker exec -i -w "$sim" "$container" .venv/bin/python - --resume < "$studio_dir/select_5v5_scene.py"

echo "[2/5] Preparing team packages and motion assets"
"$studio_dir/prepare_studio_match.sh" --container "$container" "${build[@]}"

correct_teams() {
    local state
    state=$(python3 "$scripts/deploy_sim_agent.py" --container "$container" --check-runtime) || return 1
    printf '%s\n' "$state" | python3 -c '
import json, sys
s = next((json.loads(line) for line in sys.stdin if line.startswith("{")), {})
teams = {"1": "de.bhuman.studio.red", "2": "com.boosterobotics.pysoccer"}
players = {str(t): [f"robot{i}" for i in range(5*t-4,5*t+1)] for t in (1,2)}
sys.exit(0 if s.get("teams") == teams and s.get("players") == players else 1)'
}

echo "[3/5] Binding and verifying red robot1-5 and blue robot6-10"
if (( ${#build[@]} )) || ! correct_teams; then
    python3 "$scripts/deploy_sim_agent.py" --container "$container" --match
    correct_teams || { echo "Team bindings are not active. Match not started." >&2; exit 1; }
else
    echo "Both Agents and all ten players are already running."
fi

recording_started=0
cleanup() {
    local status=$?
    if (( status != 0 && recording_started )); then
        /usr/bin/python3 "$studio_dir/record_studio.py" stop || true
    fi
    exit "$status"
}
trap cleanup EXIT
if (( record )); then
    recording=$(/usr/bin/python3 "$studio_dir/record_studio.py" start --auto)
    printf 'Recording: %s\n' "${recording#*=}"
    if [[ $recording == STARTED=* ]]; then recording_started=1; fi
fi

echo "[4/5] Starting the referee (keep the score and clock of a running match)"
docker exec -i "$container" python3 - < "$studio_dir/start_studio_match.py"

echo "[5/5] Checking the field, referee and live joint feedback from ten players"
for sample in 1 2; do
    if docker exec -i "$container" bash -c '
        source /opt/ros/humble/setup.bash &&
        source /opt/booster/BoosterRos2/install/local_setup.bash &&
        export FASTRTPS_DEFAULT_PROFILES_FILE=/opt/booster/BoosterRos2/fastdds_profile_udp_only.xml &&
        exec /usr/local/booster_robot/booster_robocup_sim/.venv/bin/python - --seconds 12 --require-active
    ' < "$studio_dir/check_studio_5v5.py" > "$report"; then
        echo "5v5 started: red B-Human, blue soccer-python. All ten players passed. Report: $PWD/$report"
        exit 0
    fi
    python3 -c 'import json,sys; print("; ".join(json.load(open(sys.argv[1]))["errors"]))' "$report" >&2 || :
    if (( sample == 1 )); then echo 'Waiting for motion takeover before sampling again...' >&2; sleep 2; fi
done
echo "Match started, but live checks failed: $PWD/$report" >&2
exit 1
