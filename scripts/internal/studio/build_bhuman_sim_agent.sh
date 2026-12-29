#!/usr/bin/env bash
# Build the B-Human Studio player with robot-relative simulated visual percepts.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: $0 [--blue] CONTAINER [AGENT_DEV_CONTAINER]"
    echo "Set BHUMAN_SOURCE to B-Human. For a plain release, set BHUMAN_STUDIO_PORT to a Studio checkout."
    exit 0
fi
source_dir=${BHUMAN_SOURCE:-"$root/../BHumanCodeRelease-master"}
if [[ -z ${BHUMAN_SOURCE:-} && ! -f $source_dir/agent.toml && -d $root/../BHumanCodeRelease/Src ]]; then
    source_dir="$root/../BHumanCodeRelease"
fi
port="$source_dir"
if [[ ! -f $source_dir/Make/BoosterStudio/build ]]; then
    port=${BHUMAN_STUDIO_PORT:-"$root/../../BHumanCodeRelease-master"}
fi
side=red
if [[ ${1:-} == --blue ]]; then
    side=blue
    shift
fi
container=${1:-${PYSOCCER_SIM_CONTAINER:-}}
if [[ ! $container =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ || $# -gt 2 ]]; then
    echo "Specify the Studio K1 container name or set PYSOCCER_SIM_CONTAINER." >&2
    exit 2
fi
for input in agent.toml build.toml res/b-human.png Make/BoosterStudio/build Make/BoosterStudio/package; do
    if [[ ! -f "$port/$input" ]]; then
        echo "Missing $port/$input. Set BHUMAN_STUDIO_PORT to a Studio-compatible checkout." >&2
        exit 1
    fi
done
echo "Building B-Human ($side) from $source_dir"
output="$root/build"
mkdir -p "$output"
stage=$(mktemp -d "$output/build.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage"/{res,Config}
cp -a "$source_dir"/{Src,Make,Util} "$stage/"
cp -a "$source_dir"/Config/{Behavior,Locations,NeuralNets,Robots,Scenarios,settings.cfg} "$stage/Config/"
cp "$port"/{agent.toml,build.toml} "$stage/"
cp "$port/res/b-human.png" "$stage/res/"
apply_studio_patch() {
    patch --batch --fuzz=0 --forward --no-backup-if-mismatch -d "$stage" -p1 \
        < "$root/scripts/patches/bhuman_studio_$1.patch"
}
if [[ $port != "$source_dir" ]]; then
    echo "Adding Studio integration from $port"
    for dir in Make Src/Apps Config/Scenarios; do
        cp -a "$port/$dir/BoosterStudio" "$stage/$dir/"
    done
    apply_studio_patch platform
fi
# Older Studio ports boost both the main thread and its native workers.
if grep -Fq 'os.setpriority(os.PRIO_PROCESS, 0, -3)' "$stage/Make/BoosterStudio/agent/player.py"; then
    apply_studio_patch nice
fi
apply_studio_patch detections
if [[ $side == red ]]; then
    apply_studio_patch red
    apply_studio_patch red_decision_ball
    apply_studio_patch red_players
fi
cp "$root/scripts/internal/studio/bhuman_team_agent.py" "$stage/Make/BoosterStudio/agent/main.py"
cp "$root/src/team_roster.py" "$stage/Make/BoosterStudio/agent/"
"$stage/Make/BoosterStudio/build" "$container"
"$stage/Make/BoosterStudio/package" "${2:-}"
file=de.bhuman.studio.$side-2.0.0.agent
mv "$stage/Build/BoosterStudio/$file" "$output/$file"
(cd "$output" && sha256sum "$file" > "$file.sha256")
echo "$output/$file"
