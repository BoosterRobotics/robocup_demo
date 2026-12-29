#!/usr/bin/env bash
# Optional PC path. Keep the Studio simulator target and its artifact intact.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
case "${1:-}" in
    -h|--help)
        echo 'Usage: scripts/internal/agent/build_real_agent.sh [build_agent.sh options]'
        echo 'Build a real_jetson-only package in build/real_jetson/ using agent-dev.'
        exit ;;
esac
mkdir -p build/real_jetson
stage=$(mktemp -d "$PWD/build/real_jetson/work.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cp -a agent.toml build.toml pyproject.toml res src scripts "$stage/"
# Only stage public policy layers. Never copy robot-specific config/local/.
cp --parents motion/bhuman_motion/config/k1.yaml config/defaults.json \
    config/scenarios/5v5.json config/platforms/{studio,k1}.json "$stage/"
find "$stage" -type d -name __pycache__ -prune -exec rm -rf -- {} +
sed -i '/^\[platform\]/,/^\[.*\]/s/^supports[[:space:]]*=.*/supports = ["real_jetson"]/' "$stage/build.toml"
grep -Fxq 'supports = ["real_jetson"]' "$stage/build.toml" || {
    echo 'Cannot select real_jetson in build.toml' >&2; exit 1;
}
bash "$stage/scripts/internal/agent/build_agent.sh" "$@"
artifacts=("$stage"/build/*.agent)
[[ ${#artifacts[@]} == 1 && -f ${artifacts[0]} ]] || { echo 'Expected one .agent' >&2; exit 1; }
file=${artifacts[0]}
bash scripts/verify_agent_artifact.sh --real-jetson "$file"
mv -- "$file" "$file.sha256" build/real_jetson/
echo "Jetson package: $PWD/build/real_jetson/$(basename "$file")"
