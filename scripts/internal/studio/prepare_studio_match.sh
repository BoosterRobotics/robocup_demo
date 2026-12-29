#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
CONTAINER=${PYSOCCER_SIM_CONTAINER:-}
BUILD=0

usage() {
  cat <<'EOF'
Usage: scripts/internal/studio/prepare_studio_match.sh --container NAME [--build]

Validate the two Studio match packages. With --build, rebuild the B-Human
simulation runtime, the soccer-python Agent and the B-Human red-team Agent.
The Studio K1 container must already be running with the 5v5 scene open.
EOF
}

while (($#)); do
  case $1 in
    --container)
      (($# >= 2)) || { usage >&2; exit 2; }
      CONTAINER=$2
      shift 2
      ;;
    --build)
      BUILD=1
      shift
      ;;
    --help|-h)
      usage
      exit
      ;;
    [A-Za-z0-9]*)
      [[ -z $CONTAINER || $CONTAINER == "$1" ]] || { usage >&2; exit 2; }
      CONTAINER=$1
      shift
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ $CONTAINER =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || {
  printf 'Set PYSOCCER_SIM_CONTAINER to the running local Studio K1 name.\n' >&2
  exit 2
}

docker info >/dev/null
if [[ $(docker inspect --type container --format '{{.State.Running}}' "$CONTAINER") != true ]]; then
  printf 'Studio K1 %s is not running. Open PySoccer K1 5v5 in Booster Studio first.\n' "$CONTAINER" >&2
  exit 1
fi

mkdir -p "$ROOT/build/logs"
LOG=$(mktemp "$ROOT/build/logs/prepare-studio-match.XXXXXXXX.log")
exec > >(tee -a "$LOG") 2>&1
printf '[studio-match-build] container=%s build=%s log=%s\n' "$CONTAINER" "$BUILD" "$LOG"

# Studio sometimes rebuilds the blue .agent without updating its sidecar. Verify
# bundled resources and metadata against this checkout before renewing its digest.
BLUE_ID=$(awk -F'"' '/^id[[:space:]]*=/ { print $2; exit }' "$ROOT/agent.toml")
BLUE_VERSION=$(awk -F'"' '/^version[[:space:]]*=/ { print $2; exit }' "$ROOT/agent.toml")
[[ -n $BLUE_ID && -n $BLUE_VERSION ]] || { echo 'Missing Agent ID/version in agent.toml.' >&2; exit 1; }
BLUE="$ROOT/build/$BLUE_ID-$BLUE_VERSION.agent"
RED="$ROOT/build/de.bhuman.studio.red-2.0.0.agent"

# The virtual robot’s writable layer survives stopping Studio, but not a
# container recreation. Check the installed resources rather than its name.
if ((BUILD)) || ! docker exec "$CONTAINER" sh -ec '
  p=/opt/soccer-python/current
  test -s "$p/.soccer-ready.json" &&
  test -s "$p/install_motion_sim/lib/libbhuman_motion_sim.so" &&
  test -s "$p/install_motion_sim/share/bhuman_motion/config/k1.yaml" &&
  for model in K1_walk K1_kick_inner K1_kick_inner_soft K1_fast_standup K1_getup; do
    test -s "$p/install_motion_sim/share/bhuman_motion/models/$model.onnx" || exit 1
  done'; then
  printf '[studio-match-build] Building blue motion and preparing the simulator runtime.\n'
  "$ROOT/scripts/setup_sim_container.sh" --container "$CONTAINER" \
    --backend cpu --motion-backend bhuman --skip-rosdep --apt-mirror none
fi

if ((BUILD)) || [[ ! -s $BLUE || ! -s $RED ]]; then
  # Use an installed local Humble bundler. An existing dev container mounting
  # this checkout carries its Studio signing configuration. Otherwise prefer the
  # previously validated 0.9.17 image; allow installations of newer versions too.
  DEV=${AGENT_DEV_CONTAINER:-}
  IMAGE=${AGENT_DEV_IMAGE:-}
  if [[ -z $DEV && -z $IMAGE ]]; then
    DEV=$(docker ps --filter name=agent-dev --filter "volume=$ROOT" --format '{{.Names}}' | head -n 1)
  fi
  if [[ -n $DEV ]]; then
    IMAGE=$(docker inspect --type container --format '{{.Config.Image}}' "$DEV")
  elif [[ -z $IMAGE ]]; then
    known='booster-robotics-registry.cn-beijing.cr.aliyuncs.com/agent-dev/agent-dev:0.9.17-alpha-humble'
    if docker image inspect "$known" >/dev/null 2>&1; then
      IMAGE=$known
    else
      IMAGE=$(docker image ls --format '{{.Repository}}:{{.Tag}}' | awk '/\/agent-dev:.*humble$/ {print}' | sort -V | tail -n 1)
      [[ -n $IMAGE ]] || { echo 'Missing Studio agent-dev image. Open the project and activate the development environment in Studio.' >&2; exit 1; }
    fi
  fi
fi
if ((BUILD)) || [[ ! -s $BLUE ]]; then
  printf '[studio-match-build] Building blue from source with %s.\n' "$IMAGE"
  "$ROOT/scripts/internal/agent/build_agent.sh" --image "$IMAGE" --no-refresh-apt
fi
if ((BUILD)) || [[ ! -s $RED ]]; then
  if [[ -z $DEV ]]; then
    DEV=$(docker ps --filter "ancestor=$IMAGE" --filter name=agent-dev --format '{{.Names}}' | head -n 1)
    if [[ -z $DEV ]]; then
      DEV=$(docker run -d --rm --entrypoint sleep "$IMAGE" infinity)
      trap 'docker rm -f "$DEV" >/dev/null || true' EXIT
    fi
  fi
  echo "[studio-match-build] Building the red C++ runtime and Agent."
  BUILD_JOBS=${BUILD_JOBS:-4} bash "$ROOT/scripts/internal/studio/build_bhuman_sim_agent.sh" "$CONTAINER" "$DEV"
fi

"$ROOT/scripts/verify_agent_artifact.sh" --write-checksum --allow-sim-x86-only "$BLUE"
"$ROOT/scripts/deploy_sim_agent.py" --container "$CONTAINER" --match --dry-run \
  --agent-source "$BLUE" --red-agent-source "$RED"
(cd "$ROOT/build" && sha256sum -- "${RED##*/}" > "${RED##*/}.sha256.new" && mv -- "${RED##*/}.sha256.new" "${RED##*/}.sha256")
printf '[studio-match-build] Both team packages and runtime libraries are ready.\n'
