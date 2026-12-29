#!/usr/bin/env bash
set -Eeuo pipefail

# Build the Booster Agent with the same bundler used by Booster Studio.
#
# The script is intentionally usable in two places:
#   1. inside an agent-dev container, where /sdk/agent_bundler/build_pyagent
#      is already available;
#   2. on a Linux host, where it starts the pinned agent-dev image and mounts
#      this repository into the container.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
AGENT_DEV_IMAGE="${AGENT_DEV_IMAGE:-booster-robotics-registry.cn-beijing.cr.aliyuncs.com/agent-dev/agent-dev:0.7.21-alpha-humble}"
DOCKER_BIN="${DOCKER_BIN:-docker}"
BUILD_SCRIPT="/sdk/agent_bundler/build_pyagent"
SIGN_KEYSTORE="${AGENT_SIGN_KEYSTORE:-/.agent_dev/keystore.p12}"
REFRESH_APT=1

usage() {
  cat <<'EOF'
Usage:
  scripts/internal/agent/build_agent.sh [options]

Build the agent with the official Booster Studio bundler. The output is written
to build/<agent-id>-<version>.agent and a matching .sha256 file.

Options:
  --image IMAGE       Agent-dev Docker image when running on the host.
  --docker-bin PATH   Docker CLI to use. Default: docker.
  --refresh-apt       Refresh cross-architecture APT indexes first (default).
  --no-refresh-apt    Skip the refresh when the image's APT indexes are known to be current.
  --help              Show this help.

Environment:
  AGENT_DEV_IMAGE             Override the default agent-dev image.
  AGENT_SIGN_KEYSTORE         Keystore path inside an agent-dev container.
  AGENT_SIGN_KEYSTORE_PASSWD  Set in the build environment or in the agent-dev image.

The source tree, build.toml and agent.toml stay in Git. The generated .agent
package remains a build/release artifact and is not committed to the source
repository.
Missing ARM64 std_msgs is built offline inside agent-dev before bundling.
EOF
}

log() {
  printf '[build_agent][%s] %s\n' "$(date '+%F %T')" "$*"
}

die() {
  printf '[build_agent][%s][ERROR] %s\n' "$(date '+%F %T')" "$*" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image)
      [[ -n ${2:-} ]] || die "--image requires an image name"
      AGENT_DEV_IMAGE="$2"
      shift 2
      ;;
    --docker-bin)
      [[ -n ${2:-} ]] || die "--docker-bin requires a path"
      DOCKER_BIN="$2"
      shift 2
      ;;
    --refresh-apt)
      REFRESH_APT=1
      shift
      ;;
    --no-refresh-apt)
      REFRESH_APT=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

[[ -f "$PROJECT_DIR/agent.toml" ]] || die "agent.toml not found under $PROJECT_DIR"
[[ -f "$PROJECT_DIR/build.toml" ]] || die "build.toml not found under $PROJECT_DIR"

run_local_bundler() {
  log "using local Booster Agent bundler: $BUILD_SCRIPT"
  export AGENT_SIGN_KEYSTORE="$SIGN_KEYSTORE"
  [[ -n ${AGENT_SIGN_KEYSTORE_PASSWD:-} ]] || die "Set AGENT_SIGN_KEYSTORE_PASSWD in the build environment before signing."
  export AGENT_SIGN_KEYSTORE_PASSWD
  python3 "$SCRIPT_DIR/prepare_agent_cross.py" --project "$PROJECT_DIR"
  if [[ "$REFRESH_APT" -eq 1 ]]; then
    log "refreshing shared APT caches"
    "$BUILD_SCRIPT" --update-apt-only
  fi
  "$BUILD_SCRIPT" "$PROJECT_DIR"
}

run_container_bundler() {
  command -v "$DOCKER_BIN" >/dev/null 2>&1 \
    || die "Docker CLI not found: $DOCKER_BIN"
  "$DOCKER_BIN" info >/dev/null 2>&1 \
    || die "cannot access Docker daemon; start Docker or run inside an agent-dev container"

  local uid gid
  uid="$(id -u)"
  gid="$(id -g)"
  log "using agent-dev image: $AGENT_DEV_IMAGE"
  local container_project_dir="/workspace/src/soccer-python"
  # Re-enter this script in agent-dev so local and host builds perform the same
  # sysroot preparation. Positional arguments preserve paths without shell eval.
  local refresh_option=--no-refresh-apt
  if [[ "$REFRESH_APT" -eq 1 ]]; then refresh_option=--refresh-apt; fi
  local command=(bash "$container_project_dir/scripts/internal/agent/build_agent.sh" "$refresh_option")
  # Forward only the variable name. An unset host variable must not erase
  # signing configuration supplied by agent-dev.
  local -a signing=()
  if [[ -n ${AGENT_SIGN_KEYSTORE_PASSWD:-} ]]; then
    signing=(-e AGENT_SIGN_KEYSTORE_PASSWD)
  fi
  "$DOCKER_BIN" run --rm \
    --user "${uid}:${gid}" \
    -e AGENT_SIGN_KEYSTORE="$SIGN_KEYSTORE" \
    "${signing[@]}" \
    -v "$PROJECT_DIR:/workspace/src/soccer-python" \
    -w /workspace/src/soccer-python \
    "$AGENT_DEV_IMAGE" \
    "${command[@]}"
}

if [[ -x "$BUILD_SCRIPT" ]]; then
  run_local_bundler
else
  run_container_bundler
  exit 0
fi

agent_id=$(awk -F'"' '/^id[[:space:]]*=/{print $2; exit}' "$PROJECT_DIR/agent.toml")
agent_version=$(awk -F'"' '/^version[[:space:]]*=/{print $2; exit}' "$PROJECT_DIR/agent.toml")
[[ -n "$agent_id" && -n "$agent_version" ]] || die "missing Agent ID or version in agent.toml"
artifact="$PROJECT_DIR/build/$agent_id-$agent_version.agent"
[[ -f "$artifact" ]] || die "bundler completed without producing $artifact"

"$PROJECT_DIR/scripts/verify_agent_artifact.sh" --write-checksum "$artifact"
log "agent artifact: $artifact"
log "sha256: $(cut -d' ' -f1 "${artifact}.sha256")"
