#!/usr/bin/env bash
# Rebuild the K1 soccer tournament Agents with Booster Studio's official bundler.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
home_only=false
legacy=false
skip_brain=false
check=false
for arg in "$@"; do
    case "$arg" in
        --home-only) home_only=true ;;
        --legacy) legacy=true ;;
        --skip-brain) skip_brain=true ;;
        --check) check=true ;;
        -h|--help)
            cat <<'HELP'
Usage: ./studio/build.sh [--home-only | --legacy] [--skip-brain] [--check]
  --check        Verify local inputs without starting Docker or changing the project.
  --legacy       Rebuild the legacy Blue opponent instead of verifying B-Human Red.
  --home-only    Build only K1 Demo. Leave the B-Human package unchanged.
  --skip-brain   Reuse the compiled Brain and joint controller in res/brain.
                 Use this after changes to the Studio Python adapter only.

Run from the repository root or use absolute paths for these variables.
ROBOCUP_SIMULATOR_ROOT locates the sibling robocup-simulator checkout.
ONNXRUNTIME_ROOT overrides its .deps/onnxruntime (1.22.x, CPU, Linux x86_64).
BS_BHUMAN_RED_AGENT selects the verified B-Human Red 2.0.0 .agent file.
BS_BHUMAN_AGENT selects the original B-Human Blue 2.0 file for --legacy.
BS_VIRTUAL_ROBOT_IMAGE and AGENT_DEV_IMAGE override the Studio Docker images.
BS_BUILD_JOBS and BS_BUILD_MEMORY default to 2 jobs and 4g for the C++ build.
Requires Docker and Python 3.10+. Rebuilding C++ also requires rsync and patch.
HELP
            exit 0 ;;
        *) echo "Unknown argument $arg. Use --help for usage." >&2; exit 2 ;;
    esac
done

for tool in docker python3; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing $tool. Make sure Booster Studio's terminal can find it on PATH." >&2
        exit 1
    fi
done
inputs=(agent.toml build.toml res/logo.png studio/agent/{main,team,protocol}.py
        studio/build_brain.sh scripts/bs/{bundle_agent.sh,prepare_project.py})
if "$legacy" && "$home_only"; then
    echo "Use only one of --legacy and --home-only." >&2
    exit 2
fi
if "$legacy"; then
    inputs+=(scripts/bs/build_opponent.py src/bhuman_motion/LICENSE.bhuman
             studio/opponent/{agent.toml,build.toml,src/main.py,blue_kick.py,README.md,LICENSE.onnxruntime,setupPosesProvider.cfg})
fi
for path in "${inputs[@]}"; do
    if [[ ! -s "$path" ]]; then
        echo "Missing or empty $path. Restore the file from Git." >&2
        exit 1
    fi
done
# Fail early if the optional external archive is missing or incompatible.
if "$legacy"; then
    python3 scripts/bs/build_opponent.py --check
elif ! "$home_only"; then
    python3 scripts/bs/bs_opponent.py --check-red
fi
if "$check"; then
    python3 scripts/bs/prepare_project.py --check
else
    python3 scripts/bs/prepare_project.py
fi
if "$skip_brain"; then
    ./studio/build_brain.sh --check-only
elif "$check"; then
    ./studio/build_brain.sh --check
else
    ./studio/build_brain.sh
fi
if "$check"; then
    echo "Local Studio build inputs passed. Docker images and daemon were not checked."
    exit 0
fi

# Isolate the bundler from the robot workspace, the C++ build cache and the
# other team's output. Publish only a complete, verified package into build/.
mkdir -p .runtime/bs build
stage=$(mktemp -d "$root/.runtime/bs/home.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
chmod 755 "$stage"
mkdir -p "$stage/studio/agent" "$stage/res"
cp agent.toml build.toml "$stage/"
cp studio/agent/{main,team,protocol}.py "$stage/studio/agent/"
cp -a res/brain res/logo.png "$stage/res/"
chmod -R a+rX "$stage"
bash scripts/bs/bundle_agent.sh "$stage" k1demo

python3 - "$stage" <<'PY'
import json
from pathlib import Path
import sys
from zipfile import ZipFile

stage = Path(sys.argv[1])
artifact, = (stage / "build").glob("*.agent")
with ZipFile(artifact) as package:
    meta = json.loads(package.read("agent.json"))
    if (meta["requirements"]["platforms"] != ["sim_x86_64"]
            or "Booster K1" not in meta["requirements"]["models"]):
        raise SystemExit("Expected a K1 simulation Agent for sim_x86_64")
    name = meta["ros2"]["package_name"]
    prefix = f"agent/{name}/lib/python3.10/site-packages/{name}/"
    for source in (stage / "studio/agent").glob("*.py"):
        if package.read(prefix + source.name) != source.read_bytes():
            raise SystemExit(f"Incorrect Python adapter in package for {source.name}")
    for source in (stage / "res").rglob("*"):
        path = source.relative_to(stage).as_posix()
        if source.is_file() and package.read(path) != source.read_bytes():
            raise SystemExit(f"Incorrect Agent resource in package for {path}")
    for executable in ("brain/brain_node", "bhuman_motion/bs_motion"):
        mode = package.getinfo(f"res/brain/install/lib/{executable}").external_attr >> 16
        if not mode & 0o001:
            raise SystemExit(f"Packaged {executable} cannot be executed by the simulator user")
output = Path("build") / artifact.name
artifact.replace(output)
print(output.resolve())
PY

if "$legacy"; then
    python3 scripts/bs/build_opponent.py
fi
