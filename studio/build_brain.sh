#!/usr/bin/env bash
# Build the simulation-only Brain and joint controller in Studio's ROS image.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: ./studio/build_brain.sh [--check | --check-only]
  No arguments   Rebuild the simulation binaries and refresh res/brain/.
  --check        Validate the source overlay, models and local build inputs.
  --check-only   Verify cached resources for ./studio/build.sh --skip-brain.

Use ./studio/build.sh to produce installable Studio Agents.
HELP
}
if [[ $# -gt 1 ]]; then
    usage >&2
    exit 2
fi
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --check|--check-only|'') ;;
    *) usage >&2; exit 2 ;;
esac

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
simulator=${ROBOCUP_SIMULATOR_ROOT:-"$root/../robocup-simulator"}
image=${BS_VIRTUAL_ROBOT_IMAGE:-booster-robotics-registry.cn-beijing.cr.aliyuncs.com/virtual-robot/virtual-robot:0.9.14-alpha-humble}
jobs=${BS_BUILD_JOBS:-2}
# Studio hashes every file outside build/, .git/ and .venv/ on each Run.
# Keep the colcon cache out of that scan and out of the robot's source tree.
cache="$root/build/bs/brain-humble"
out="$root/res/brain"
compat="$simulator/third_party/strategy_deps/compat"
ort=${ONNXRUNTIME_ROOT:-"$simulator/.deps/onnxruntime"}

# The source manifest also lists an unused soft-kick variant. Ship just the
# networks consumed by OnnxPolicy and check cached copies against the same pins.
motion_models() {
    python3 - "$root/src/bhuman_motion/models" "$1/install/share/bhuman_motion/models" "$2" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

source, bundle = map(Path, sys.argv[1:3])
copy = sys.argv[3] == "copy"
manifest = json.loads((source / "sha256.json").read_text())
required = {name: manifest[name] for name in (
    "K1_walk.onnx", "K1_kick_inner.onnx", "K1_fast_standup.onnx", "K1_getup.onnx")}
if copy:
    bundle.mkdir(parents=True, exist_ok=True)
elif json.loads((bundle / "sha256.json").read_text()) != required:
    raise SystemExit("Stale Studio motion model manifest. Rebuild without --skip-brain.")
for name, digest in required.items():
    path = (source if copy else bundle) / name
    data = path.read_bytes() if path.is_file() else b""
    if sha256(data).hexdigest() != digest:
        raise SystemExit(f"Missing or invalid model {path}. Check Git LFS and rebuild without --skip-brain.")
    if copy:
        (bundle / name).write_bytes(data)
if copy:
    (bundle / "sha256.json").write_text(json.dumps(required, indent=2) + "\n")
PY
}

if [[ ${1:-} == --check-only ]]; then
    for file in brain/brain_node bhuman_motion/bs_motion; do
        if [[ ! -s "$out/install/lib/$file" || ! -x "$out/install/lib/$file" ]]; then
            echo "Missing or non-executable $out/install/lib/$file. Rebuild without --skip-brain." >&2
            exit 1
        fi
    done
    for file in LICENSE.{behaviortree_cpp,boost,onnxruntime} ThirdPartyNotices.onnxruntime.txt \
            vision/vision.yaml install/lib/{libbehaviortree_cpp.so,libboost_python310.so.1.74.0,libonnxruntime.so.1} \
            install/share/brain/{config/config.yaml,behavior_trees/game.xml} \
            install/share/bhuman_motion/{config/k1.yaml,LICENSE.bhuman,models/sha256.json}; do
        if [[ ! -s "$out/$file" ]]; then
            echo "Missing $out/$file. Rebuild without --skip-brain." >&2
            exit 1
        fi
    done
    motion_models "$out" check
    exit 0
fi

if [[ ! $jobs =~ ^[1-9][0-9]*$ ]]; then
    echo 'BS_BUILD_JOBS must be a positive integer.' >&2
    exit 2
fi
for tool in docker python3 rsync patch; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing $tool. Make sure Booster Studio's terminal can find it on PATH." >&2
        exit 1
    fi
done
for path in "$simulator/scripts/prepare_demo_sim.py" "$compat/cmake/Findrerun_sdk.cmake" "$compat/include/rerun.hpp"; do
    if [[ ! -f "$path" ]]; then
        echo "Missing $path. Set ROBOCUP_SIMULATOR_ROOT to the robocup-simulator checkout." >&2
        exit 1
    fi
done

# setup_native_onnxruntime.sh uses absolute links into the simulator's venv.
# Resolve them on the host so no host-only link escapes into Docker or the Agent.
ort_lib="$ort/lib/libonnxruntime.so.1"
[[ -s "$ort_lib" ]] || ort_lib="$ort/lib/libonnxruntime.so"
if [[ ! -s "$ort_lib" || ! -s "$ort/include/onnxruntime_cxx_api.h" || ! -s "$ort/include/onnxruntime_c_api.h" ]]; then
    echo "Missing ONNX Runtime in $ort. Run $simulator/scripts/setup_native_onnxruntime.sh or set ONNXRUNTIME_ROOT." >&2
    exit 1
fi
if ! grep -Eq '^#define[[:space:]]+ORT_API_VERSION[[:space:]]+22([[:space:]]|$)' "$ort/include/onnxruntime_c_api.h"; then
    echo "Expected ONNX Runtime 1.22 (API 22) headers in $ort/include. Check ONNXRUNTIME_ROOT." >&2
    exit 1
fi
ort_docs="$ort"
if [[ ! -s "$ort_docs/LICENSE" ]]; then
    ort_docs=$(dirname "$(dirname "$(realpath "$ort_lib")")")
fi
if [[ ! -s "$ort_docs/LICENSE" || ! -s "$ort_docs/ThirdPartyNotices.txt" ]]; then
    echo "Missing ONNX Runtime LICENSE or ThirdPartyNotices.txt in $ort_docs." >&2
    exit 1
fi

if [[ ${1:-} == --check ]]; then
    stage=$(mktemp -d "${TMPDIR:-/tmp}/k1-studio-check.XXXXXXXX")
else
    mkdir -p "$root/.runtime/bs"
    stage=$(mktemp -d "$root/.runtime/bs/brain-stage.XXXXXXXX")
fi
trap 'rm -rf -- "$stage"' EXIT
bundle="$stage/brain"
motion_models "$bundle" copy
# The overlay adds simulation_field_pose handling and role telemetry. Keep the
# real robot's tree, localization and SDK untouched. Rerun is disabled in BS.
python3 "$simulator/scripts/prepare_demo_sim.py" "$root" "$stage"
patch --batch --forward --fuzz=0 -d "$stage" -p1 < "$root/studio/brain.patch"
if [[ ${1:-} == --check ]]; then
    echo "Studio source overlay, motion models and local build inputs passed."
    exit 0
fi

# Do not reuse precompiled headers or binaries built against a different BT ABI.
if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker pull "$image"
fi
image_id=$(docker image inspect --format '{{.Id}}' "$image")
work="$cache/${image_id#sha256:}"
mkdir -p "$work/compat/cmake" "$work/compat/include" "$work/ort/lib"
touch "$cache/COLCON_IGNORE"
mkdir -p "$bundle/vision"
cp "$ort_docs/LICENSE" "$bundle/LICENSE.onnxruntime"
cp "$ort_docs/ThirdPartyNotices.txt" "$bundle/ThirdPartyNotices.onnxruntime.txt"
rsync -aL --checksum --no-times --delete "$ort/include/" "$work/ort/include/"
rsync -aL --checksum --no-times "$ort_lib" "$work/ort/lib/libonnxruntime.so.1"
# Avoid invalidating all C++ precompiled headers on an unchanged rebuild.
rsync -a --checksum --delete --no-times --delete-excluded \
    --exclude=/brain/config/config_local.yaml --exclude=/vision/config/vision_local.yaml \
    "$stage/src/" "$work/src/"
rsync -a --checksum --no-times "$compat/cmake/Findrerun_sdk.cmake" "$work/compat/cmake/"
rsync -a --checksum --no-times "$compat/include/rerun.hpp" "$work/compat/include/"

docker run --rm --network none --memory="${BS_BUILD_MEMORY:-4g}" --cpus="$jobs" \
    --user "$(id -u):$(id -g)" --env HOME=/tmp --env "MAKEFLAGS=-j$jobs" \
    --env "CMAKE_BUILD_PARALLEL_LEVEL=$jobs" --entrypoint /bin/bash \
    --mount "type=bind,src=$root/src,dst=/demo/src,readonly" \
    --mount "type=bind,src=$root/studio/motion,dst=/demo/studio/motion,readonly" \
    --mount "type=bind,src=$bundle/install,dst=/motion-install" \
    --mount "type=bind,src=$work,dst=/work" --workdir /work "$image_id" -ec '
        source /opt/ros/humble/setup.bash
        build=(colcon build --merge-install --executor sequential --base-paths src)
        flags=(-DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG")
        "${build[@]}" --packages-select booster_interface booster_msgs game_controller_interface \
            vision_interface robocup_common --cmake-args "${flags[@]}"
        "${build[@]}" --packages-select brain --cmake-args "${flags[@]}" \
            -DCMAKE_DISABLE_FIND_PACKAGE_ALSA=ON -DCMAKE_MODULE_PATH=/work/compat/cmake \
            -DBOOSTER_SDK_ROOT=/opt/booster/python3/site-packages
        # Both VR versions use the same SONAME for incompatible BT releases.
        cp -L /opt/ros/humble/lib/libbehaviortree_cpp.so install/lib/
        # The base 0.9.10 image has cv_bridge but lacks its Boost.Python runtime.
        cp -L /usr/lib/x86_64-linux-gnu/libboost_python310.so.1.74.0 install/lib/

        # Keep the standalone build out of the colcon tree and its cache.
        source /work/install/local_setup.bash
        cmake -S /demo/studio/motion -B motion-build -DCMAKE_BUILD_TYPE=Release \
            -DSTUDIO_BRAIN_INCLUDE=/work/src/brain/include \
            -DONNXRUNTIME_ROOT=/work/ort -DCMAKE_INSTALL_PREFIX=/motion-install
        cmake --build motion-build
        ctest --test-dir motion-build --output-on-failure --no-tests=error
        cmake --install motion-build
    '

# Ship only runtime code, ROS type support (including Python bindings), the
# overlay hooks and the files consumed by the strategy. No symlinks to /work.
rsync -aL --exclude=/include --exclude=cmake --exclude=rust --exclude=launch \
    --exclude=__pycache__ --exclude='*.pyc' --exclude='*.ps1' --exclude='*.zsh' \
    --exclude=/share/brain/config --exclude=/share/brain/behavior_trees \
    "$work/install/" "$bundle/install/"
# Incremental CMake installs can retain removed XML and robot-local YAML files.
# Ship the current overlay, including its BT.CPP compatibility transformations.
rsync -aL --exclude=__pycache__ --exclude='*.pyc' "$work/src/brain/config" \
    "$work/src/brain/behavior_trees" "$bundle/install/share/brain/"
cp "$work/src/vision/config/vision.yaml" "$bundle/vision/"
cp "$root/studio/"LICENSE.{behaviortree_cpp,boost} "$bundle/"
chmod -R a+rX "$bundle"
test -x "$bundle/install/lib/brain/brain_node"
test -x "$bundle/install/lib/bhuman_motion/bs_motion"
test -s "$bundle/install/share/brain/behavior_trees/game.xml"
test -s "$bundle/install/share/brain/config/config.yaml"

# Use the runner's default user. BoosterRos2's setup script is owner-only.
docker run --rm --network none --env HOME=/tmp \
    --mount "type=bind,src=$bundle,dst=/strategy,readonly" \
    --entrypoint /bin/bash "$image_id" -ec '
        source /opt/ros/humble/setup.bash
        source /opt/booster/BoosterRos2/install/local_setup.bash
        source /strategy/install/local_setup.bash
        export LD_LIBRARY_PATH="/strategy/install/lib:$LD_LIBRARY_PATH"
        export PYTHONPATH="/strategy/install/local/lib/python3.10/dist-packages:/opt/booster/python3/site-packages:$PYTHONPATH"
        ldd -r /strategy/install/lib/brain/brain_node > /tmp/libraries 2>&1
        if grep -E "not found|undefined symbol" /tmp/libraries; then exit 1; fi
        grep -Fq "libbehaviortree_cpp.so => /strategy/install/lib/libbehaviortree_cpp.so " /tmp/libraries
        ldd -r /strategy/install/lib/bhuman_motion/bs_motion > /tmp/libraries 2>&1
        if grep -E "not found|undefined symbol" /tmp/libraries; then exit 1; fi
        grep -Fq "libonnxruntime.so.1 => /strategy/install/lib/libonnxruntime.so.1 " /tmp/libraries
        /strategy/install/lib/bhuman_motion/bs_motion --self-test /strategy/install/share/bhuman_motion
        /usr/bin/python3 -B - <<PY
import numpy
if int(numpy.__version__.split(".")[0]) != 1:
    raise SystemExit(f"cv_bridge requires NumPy 1.x, got {numpy.__version__} from {numpy.__file__}")
from cv_bridge.boost.cv_bridge_boost import getCvType
from rclpy.serialization import serialize_message
from booster_interface.msg import LowState
from booster_msgs.msg import RpcReqMsg, RpcRespMsg
from brain.msg import Kick
from game_controller_interface.msg import GameControlData
from vision_interface.msg import Detections, DetectedObject
from geometry_msgs.msg import Pose2D, PoseStamped
from rosgraph_msgs.msg import Clock
from vision_msgs.msg import Detection2DArray
for kind in (LowState, RpcReqMsg, RpcRespMsg, Kick, GameControlData, Detections, DetectedObject, Detection2DArray,
             Pose2D, PoseStamped, Clock):
    serialize_message(kind())
PY
    '
mkdir -p "$out"
rsync -a --delete "$bundle/" "$out/"
echo "Booster Studio strategy ready at $out/install/lib/brain/brain_node"
echo "Booster Studio joint controller ready at $out/install/lib/bhuman_motion/bs_motion"
