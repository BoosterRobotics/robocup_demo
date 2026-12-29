#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"

TEAM_A_ID="${TEAM_A_ID:-1}"
TEAM_B_ID="${TEAM_B_ID:-2}"
PERCEPTION_MODE="${PERCEPTION_MODE:-real}"
SIM_DETECTION=""
declare -A TEAM_MODES=() TEAM_DETECTIONS=()
VISION_DEVICE="${VISION_DEVICE:-auto}"
MOTION_BACKEND="${SOCCER_MOTION_BACKEND:-booster}"
LOG_DIR="${SOCCER_SIM_LOG_DIR:-$REPO_ROOT/log/sim_5v5}"
ROS2_BIN="${ROS2_BIN:-ros2}"
SHUTDOWN_TIMEOUT=30
DRY_RUN=0

usage() {
  printf '%s\n' \
    'Usage: scripts/internal/studio/start_sim.sh [options]' \
    '' \
    'Start perception and optional motion nodes for ten robots using agent_sim.launch.py:' \
    '  robot1..robot5 -> team A, player 1..5' \
    '  robot6..robot10 -> team B, player 1..5' \
    '' \
    'The simulator, game_controller_node and platform agents must already be running.' \
    'This script does not deploy Agent packages or start the simulator.' \
    '' \
    'Options:' \
    '  --team-a-id ID          Team ID for robot1..robot5 (default: 1)' \
    '  --team-b-id ID          Team ID for robot6..robot10 (default: 2)' \
    '  --perception-mode MODE  real or perfect (default: real)' \
    '  --sim-detection BOOL    Override detection truth: true or false' \
    '                         Explicit truth flags override the mode in any order' \
    '                         Underscore alias: --sim_detection' \
    '  --team-perception-mode ID MODE   Mode for one team ID: real or perfect' \
    '  --team-sim-detection ID BOOL     Detection truth override for one team ID' \
    '                         Repeat for each team; IDs must match team A or B' \
    '                         Priority: team flag > global flag > team mode > global mode' \
    '  --motion-backend NAME  booster or bhuman (default: booster)' \
    '  --vision-device DEVICE  auto, cpu, or cuda (default: auto)' \
    '  --log-dir DIR           Parent directory for per-run logs' \
    '  --shutdown-timeout SEC  Wait for launch shutdown (default: 30 seconds)' \
    '  --dry-run               Print commands without loading ROS or starting agents' \
    '  -h, --help              Show this help' \
    '' \
    'Environment defaults (CLI options take precedence):' \
    '  TEAM_A_ID, TEAM_B_ID, PERCEPTION_MODE, VISION_DEVICE, SOCCER_MOTION_BACKEND' \
    '  SOCCER_SIM_LOG_DIR      Same purpose as --log-dir' \
    '  ROS2_BIN               ros2 executable (default: ros2; also accepts a path)' \
    '' \
    'Logs: log/sim_5v5/<run>/robotN.log. Press Ctrl+C to stop managed agents.'
}

die() {
  printf '[start_sim][ERROR] %s\n' "$*" >&2
  exit 1
}

valid_team_id() {
  [[ "$1" =~ ^[1-9][0-9]{0,2}$ ]] && (($1 <= 255))
}

mode_truth() {
  case "$1" in
    real) SIM_TRUTH=false ;;
    perfect) SIM_TRUTH=true ;;
    *) die "$2 must be 'real' or 'perfect': $1" ;;
  esac
}

valid_truth() {
  case "$1" in
    true|false) ;;
    *) die "$2 must be 'true' or 'false': $1" ;;
  esac
}

while (($# > 0)); do
  case "$1" in
    --team-perception-mode|--team-sim-detection)
      (($# >= 3)) && [[ -n "$2" && "$2" != --* && -n "$3" && "$3" != --* ]] \
        || die "$1 requires a team ID and a value"
      valid_team_id "$2" || die "$1 requires a team ID from 1 to 255 (no leading zeros)"
      case "$1" in
        --team-perception-mode) mode_truth "$3" "$1"; TEAM_MODES[$2]="$3" ;;
        --team-sim-detection) valid_truth "$3" "$1"; TEAM_DETECTIONS[$2]="$3" ;;
      esac
      shift 3
      ;;
    --motion-backend|--team-a-id|--team-b-id|--perception-mode|--sim-detection|--sim_detection|--vision-device|--log-dir|--shutdown-timeout)
      (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] \
        || die "$1 requires a value"
      case "$1" in
        --team-a-id) TEAM_A_ID="$2" ;;
        --team-b-id) TEAM_B_ID="$2" ;;
        --perception-mode) PERCEPTION_MODE="$2" ;;
        --sim-detection|--sim_detection) SIM_DETECTION="$2" ;;
        --vision-device) VISION_DEVICE="$2" ;;
        --motion-backend) MOTION_BACKEND="$2" ;;
        --log-dir) LOG_DIR="$2" ;;
        --shutdown-timeout) SHUTDOWN_TIMEOUT="$2" ;;
      esac
      shift 2
      ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

[[ "$SHUTDOWN_TIMEOUT" =~ ^[1-9][0-9]{0,3}$ ]] \
  || die 'shutdown timeout must be an integer from 1 to 9999 seconds'

valid_team_id "$TEAM_A_ID" || die "team A ID must be a decimal integer from 1 to 255 (no leading zeros)"
valid_team_id "$TEAM_B_ID" || die "team B ID must be a decimal integer from 1 to 255 (no leading zeros)"
[[ "$TEAM_A_ID" != "$TEAM_B_ID" ]] || die "team A and team B IDs must be different"
mode_truth "$PERCEPTION_MODE" 'perception mode'
[[ -z "$SIM_DETECTION" ]] || valid_truth "$SIM_DETECTION" '--sim-detection'
# Resolve only after parsing all arguments, so team IDs and overrides can appear
# in any order. Reject unused IDs rather than silently starting the wrong matchup.
for id in "${!TEAM_MODES[@]}" "${!TEAM_DETECTIONS[@]}"; do
  [[ "$id" == "$TEAM_A_ID" || "$id" == "$TEAM_B_ID" ]] \
    || die "team override ID $id does not match team A ($TEAM_A_ID) or team B ($TEAM_B_ID)"
done
for id in "$TEAM_A_ID" "$TEAM_B_ID"; do
  mode_truth "${TEAM_MODES[$id]:-$PERCEPTION_MODE}" "perception mode for team $id"
  TEAM_DETECTIONS[$id]="${TEAM_DETECTIONS[$id]:-${SIM_DETECTION:-$SIM_TRUTH}}"
done
case "$MOTION_BACKEND" in booster|bhuman) ;; *) die "motion backend must be booster or bhuman" ;; esac
case "$VISION_DEVICE" in
  auto|cpu|cuda) ;;
  *) die "vision device must be 'auto', 'cpu', or 'cuda': $VISION_DEVICE" ;;
esac

team_summary() {
  local id="$1" robots="$2" effective
  case "${TEAM_DETECTIONS[$id]}" in
    false) effective=real ;;
    true) effective=perfect ;;
  esac
  printf '[start_sim] %s: team_id=%s, player_id=1..5 perception=%s sim_detection=%s device=%s\n' \
    "$robots" "$id" "$effective" "${TEAM_DETECTIONS[$id]}" "$VISION_DEVICE"
}
team_summary "$TEAM_A_ID" robot1..robot5
team_summary "$TEAM_B_ID" robot6..robot10

# Use the same arguments for the preview and for the actual subprocess.
robot_command() {
  local index="$1"
  player_id=$(((index - 1) % 5 + 1))
  if ((index <= 5)); then
    team_id="$TEAM_A_ID"
  else
    team_id="$TEAM_B_ID"
  fi
  launch_args=(
    launch "$REPO_ROOT/src/framework/perception/launch/agent_sim.launch.py"
    "namespace:=robot$index"
    "sim_detection:=${TEAM_DETECTIONS[$team_id]}"
    "device:=$VISION_DEVICE"
  )
  launch_args+=("motion_backend:=$MOTION_BACKEND")
}

if ((DRY_RUN)); then
  for index in {1..10}; do
    robot_command "$index"
    printf '%q' "$ROS2_BIN"
    printf ' %q' "${launch_args[@]}"
    printf '\n'
  done
  exit 0
fi

((BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1))) \
  || die "Bash 5.1 or newer is required (wait -n -p)"

# Load ROS setup files before enabling nounset.
if [[ -f /opt/ros/humble/setup.bash ]]; then
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
fi
if [[ -f "$REPO_ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.venv/bin/activate"
fi
[[ -f "$REPO_ROOT/install/setup.bash" ]] \
  || die "install/setup.bash not found; build the workspace first (see README.md)"
# shellcheck disable=SC1091
source "$REPO_ROOT/install/setup.bash"
set -u
set +m

command -v "$ROS2_BIN" >/dev/null 2>&1 || die "ROS2 executable not found: $ROS2_BIN"
command -v setsid >/dev/null 2>&1 || die "setsid not found; install util-linux"
command -v ps >/dev/null 2>&1 || die "ps not found; install procps"
# GNU env resets SIGINT: noninteractive Bash otherwise makes background jobs
# inherit SIGINT ignored, which prevents graceful Ctrl+C shutdown.
env --default-signal=INT,QUIT true \
  || die "GNU env with --default-signal support is required"

mkdir -p -- "$LOG_DIR"
RUN_LOG_DIR="$(mktemp -d -- "$LOG_DIR/$(date '+%Y%m%d-%H%M%S')-XXXXXX")"
printf '[start_sim] logs: %s\n' "$RUN_LOG_DIR"

declare -a child_pids=()
declare -A pid_to_robot=()
stop_status=0

signal_launches() {
  local pid group state
  for pid in "${child_pids[@]}"; do
    group="" state=""
    read -r group state < <(ps -o pgid=,stat= -p "$pid") || true
    if [[ "$group" == "$pid" && "$state" != Z* ]]; then
      # launch forwards SIGINT to its nodes. Signalling the whole group here
      # would also reach the nodes directly and interrupt their cleanup twice.
      kill -INT -- "$pid" 2>/dev/null || true
    else
      # An already-exited launch cannot forward signals to orphaned nodes.
      kill -INT -- "-$pid" 2>/dev/null || true
    fi
  done
}

signal_child_groups() {
  local signal="$1" pid
  for pid in "${child_pids[@]}"; do
    kill "-$signal" -- "-$pid" 2>/dev/null || true
  done
}

groups_are_active() {
  local process_group state group_id
  # Exclude zombies: they cannot receive signals and may await an external
  # reaper after their launch parent exits. Still check descendants when a
  # group leader has already exited.
  while read -r process_group state; do
    [[ "$state" == Z* ]] && continue
    for group_id in "${child_pids[@]}"; do
      [[ "$process_group" == "$group_id" ]] && return 0
    done
  done < <(ps -eo pgid=,stat=)
  return 1
}

wait_for_groups() {
  local ticks="$1"
  while groups_are_active; do
    ((ticks > 0)) || return 1
    sleep 0.1
    ticks=$((ticks - 1))
  done
}

cleanup_children() {
  trap '' INT TERM
  ((${#child_pids[@]} > 0)) || return 0
  printf '[start_sim] stopping managed agents via launch; waiting up to %ss (please wait)\n' \
    "$SHUTDOWN_TIMEOUT" >&2
  signal_launches
  # Humble launch has its own SIGINT -> TERM -> KILL deadlines. Let launch
  # finish first (normally 5 + 10 seconds) before falling back to group signals.
  if ! wait_for_groups "$((SHUTDOWN_TIMEOUT * 10))"; then
    printf '[start_sim][WARNING] launch shutdown timed out; sending TERM to remaining groups\n' >&2
    signal_child_groups TERM
    if ! wait_for_groups 50; then
      printf '[start_sim][WARNING] TERM timed out; sending KILL; DDS SHM resources may remain\n' >&2
      signal_child_groups KILL
      if ! wait_for_groups 50; then
        printf '[start_sim][ERROR] managed processes remain after KILL; inspect logs: %s\n' \
          "$RUN_LOG_DIR" >&2
        return 1
      fi
    fi
  fi
  local pid
  for pid in "${child_pids[@]}"; do
    wait "$pid" 2>/dev/null || true
  done
  printf '[start_sim] managed process groups have exited; node shutdown logs: %s\n' \
    "$RUN_LOG_DIR" >&2
}

trap 'stop_status=130' INT
trap 'stop_status=143' TERM
trap cleanup_children EXIT

for index in {1..10}; do
  ((stop_status == 0)) || exit "$stop_status"
  robot_command "$index"
  # With job control disabled, setsid keeps $! as the session/group leader.
  setsid env --default-signal=INT,QUIT \
    "$ROS2_BIN" "${launch_args[@]}" \
    >"$RUN_LOG_DIR/robot$index.log" 2>&1 &
  pid=$!
  child_pids+=("$pid")
  pid_to_robot["$pid"]="robot$index"
  printf '[start_sim] started robot%s (team=%s player=%s pid=%s)\n' \
    "$index" "$team_id" "$player_id" "$pid"
done

((stop_status == 0)) || exit "$stop_status"
printf '[start_sim] launch processes started; press Ctrl+C to stop managed agents\n'
finished_pid=""
child_status=0
wait -n -p finished_pid "${child_pids[@]}" || child_status=$?
((stop_status == 0)) || exit "$stop_status"

if [[ -n "${finished_pid:-}" ]]; then
  printf '[start_sim][ERROR] %s exited unexpectedly (status=%s); log: %s/%s.log\n' \
    "${pid_to_robot[$finished_pid]}" "$child_status" "$RUN_LOG_DIR" \
    "${pid_to_robot[$finished_pid]}" >&2
else
  printf '[start_sim][ERROR] wait failed (status=%s)\n' "$child_status" >&2
fi
# Keep every process group in child_pids, including an exited launch's group:
# its nodes may still need cleanup. An unsolicited zero exit is also a failure.
exit 1
