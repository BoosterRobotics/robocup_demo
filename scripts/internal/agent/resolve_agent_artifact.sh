#!/usr/bin/env bash
set -Eeuo pipefail

# Print the newest locally built Agent package. This is shared by deployment
# scripts so a fresh checkout never depends on an ignored root-level .agent.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if (( $# > 1 )) || [[ $# == 1 && "$1" != --allow-sim-x86-only ]]; then
  printf 'Usage: %s [--allow-sim-x86-only]\n' "$0" >&2
  exit 2
fi

if [[ -n "${SOCCER_AGENT_SOURCE:-}" ]]; then
  [[ -e "$SOCCER_AGENT_SOURCE" ]] \
    || { printf 'agent source not found: %s\n' "$SOCCER_AGENT_SOURCE" >&2; exit 1; }
  printf '%s\n' "$SOCCER_AGENT_SOURCE"
  exit 0
fi

mapfile -t artifacts < <(
  find "$PROJECT_DIR/build" -maxdepth 1 -type f -name '*.agent' -printf '%T@ %p\n' 2>/dev/null \
    | sort -nr \
    | cut -d' ' -f2-
)

if (( ${#artifacts[@]} == 0 )); then
  cat >&2 <<EOF
No Agent package found under $PROJECT_DIR/build.
Run $PROJECT_DIR/scripts/internal/agent/build_agent.sh or set SOCCER_AGENT_SOURCE to an existing package.
EOF
  exit 1
fi

failures=()
for artifact in "${artifacts[@]}"; do
  if details=$("$PROJECT_DIR/scripts/verify_agent_artifact.sh" "$@" "$artifact" 2>&1); then
    printf '%s\n' "$artifact"
    exit 0
  fi
  failures+=("$(basename "$artifact"): $details")
done

printf 'No Agent package passed verification under %s/build:\n' "$PROJECT_DIR" >&2
printf '%s\n' "${failures[@]}" >&2
cat >&2 <<EOF
Run $PROJECT_DIR/scripts/internal/agent/build_agent.sh or set SOCCER_AGENT_SOURCE to a verified package.
EOF
exit 1
