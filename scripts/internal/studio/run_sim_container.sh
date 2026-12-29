#!/usr/bin/env bash
set -Eeuo pipefail

CONTAINER=""
WORKSPACE=/opt/soccer-python
DOCKER_BIN="${DOCKER_BIN:-docker}"
DRY_RUN=0
start_args=()

usage() {
  printf '%s\n' \
    'Usage: scripts/internal/studio/run_sim_container.sh --container NAME [options]' \
    '' \
    'Start ten robots in a container prepared by setup_sim_container.sh.' \
    'The simulator and global /soccer/game_controller must already be ready.' \
    'Press Ctrl+C to stop the managed robots.' \
    '' \
    '  --container NAME         Existing running container (required)' \
    '  --workspace DIR          Prepared root (default: /opt/soccer-python)' \
    '  --docker-bin PATH        Docker executable (default: DOCKER_BIN or docker)' \
    '  --perception-mode MODE   real or perfect (default: real)' \
    '                           perfect uses truth detection, localization defaults to physics truth' \
    '  --sim-detection BOOL     Override detection truth: true or false' \
    '                           Overrides apply regardless of argument order' \
    '                           Alias: --sim_detection' \
    '  --team-perception-mode ID MODE   Mode for one team ID: real or perfect' \
    '  --team-sim-detection ID BOOL     Detection truth override for one team ID' \
    '                           Repeat for each team; IDs must match team A or B' \
    '                           Priority: team flag > global flag > team mode > global mode' \
    '  --team-a-id ID           Team for robot1..robot5 (default: 1)' \
    '  --team-b-id ID           Team for robot6..robot10 (default: 2)' \
    '  --motion-backend NAME   booster or bhuman (default: booster)' \
    '  --vision-device DEVICE   auto, cpu, or cuda (default: auto)' \
    '  --log-dir DIR            Log parent directory inside the container' \
    '  --shutdown-timeout SEC   Wait for launch shutdown (default: 30 seconds)' \
    '  --dry-run                Print the Docker command without running it' \
    '  -h, --help               Show help'
}

die() { printf '[run_sim][ERROR] %s\n' "$*" >&2; exit 1; }

while (($#)); do
  case "$1" in
    --team-perception-mode|--team-sim-detection)
      (($# >= 3)) && [[ -n "$2" && "$2" != --* && -n "$3" && "$3" != --* ]] \
        || die "$1 requires a team ID and a value"
      start_args+=("$1" "$2" "$3")
      shift 3 ;;
    --motion-backend|--container|--workspace|--docker-bin|--perception-mode|--sim-detection|--sim_detection|--team-a-id|--team-b-id|--vision-device|--log-dir|--shutdown-timeout)
      (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || die "$1 requires a value"
      case "$1" in
        --container) CONTAINER="$2" ;;
        --workspace) WORKSPACE="$2" ;;
        --docker-bin) DOCKER_BIN="$2" ;;
        *) start_args+=("$1" "$2") ;;
      esac
      shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

[[ "$CONTAINER" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die '--container requires a valid container name or ID'
[[ "$WORKSPACE" == /* && "$WORKSPACE" != / ]] || die 'workspace must be an absolute dedicated directory'

# Pass user values as positional arguments, never as shell source. The physical
# run directory keeps a running match on its version if current is later changed.
startup='
set -eo pipefail
workspace="$1"
shift
cd -P -- "$workspace/current"
source scripts/internal/k1/setup_booster_env.sh
exec ./scripts/internal/studio/start_sim.sh "$@"
'
command_args=("$DOCKER_BIN" exec -it "$CONTAINER" bash --noprofile --norc -c "$startup"
  run-sim "$WORKSPACE" "${start_args[@]}")

if ((DRY_RUN)); then
  printf '%q ' "${command_args[@]}"
  printf '\n'
  exit 0
fi

command -v "$DOCKER_BIN" >/dev/null 2>&1 || die "executable not found: $DOCKER_BIN"
exec "${command_args[@]}"
