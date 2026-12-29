#!/usr/bin/env bash
# Install only. Native source launches do not require an Agent package.
set -euo pipefail
case "${1:-}" in
    -h|--help) echo 'Usage: scripts/internal/agent/install_agent.sh [--check] [FILE.agent]'; exit ;;
esac
check=0
if [[ ${1:-} == --check ]]; then check=1; shift; fi
if (( $# > 1 )); then echo 'Expected one .agent path.' >&2; exit 2; fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
if (( $# )); then
    file=$(realpath -- "$1")
else
    files=("$root"/build/real_jetson/*.agent)
    [[ ${#files[@]} == 1 && -f ${files[0]} ]] || {
        echo 'Specify the Jetson .agent path (with its .sha256 alongside).' >&2; exit 1;
    }
    file=${files[0]}
fi
bash "$root/scripts/verify_agent_artifact.sh" --real-jetson "$file"
if (( check )); then exit 0; fi
client=/opt/booster/BoosterAgent/install_agent_client
if [[ $(uname -m) != aarch64 || ! -f "$client" ]]; then
    echo 'Install on a K1 with BoosterAgent.' >&2; exit 1
fi
exec python3 "$client" "$file"
