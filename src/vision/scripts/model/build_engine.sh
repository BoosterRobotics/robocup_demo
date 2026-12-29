#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: build_engine.sh CHECKPOINT.pt

Convert a trusted YOLOv8s detection checkpoint using the current Python 3
environment and this workspace's TensorRT 8.6 build of yolov8_det.
TensorRT 10.3 requires a compatible prebuilt engine.

Writes exported_model/model.wts and exported_model/model.engine in the
current directory. Existing outputs are never replaced.
HELP
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

case ${1:-} in
    -h|--help) usage; exit 0 ;;
esac
[[ $# == 1 && $1 == *.pt ]] || { usage >&2; exit 2; }
[[ -f $1 && -s $1 && -r $1 ]] || fail "Expected a readable, nonempty checkpoint: $1"
checkpoint=$(realpath -- "$1")
if head -c 100 -- "$checkpoint" | grep -aq '^version https://git-lfs.github.com/spec/v1'; then
    fail "Fetch the checkpoint with Git LFS first: $checkpoint"
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd -- "$script_dir/../../../.." && pwd)
# Rebuilding with TensorRT 10.3 can leave an old executable in install/.
cache="$workspace/build/vision/CMakeCache.txt"
if [[ -r $cache ]] && grep -q '^VISION_TRT_10_3:INTERNAL=1$' "$cache"; then
    fail "This workspace uses TensorRT 10.3. Use a compatible prebuilt engine."
fi
converter="$workspace/install/vision/lib/vision/yolov8_det"
if [[ ! -x $converter ]]; then
    converter="$workspace/install/lib/vision/yolov8_det"  # Merged colcon install.
fi
if [[ ! -x $converter || ! -f $converter || ! -r $workspace/install/setup.bash ]]; then
    fail "Build vision with TensorRT 8.6 to install yolov8_det. On TensorRT 10.3, use a compatible prebuilt engine."
fi
command -v python3 >/dev/null || fail "Activate a Python 3 environment with PyTorch and Ultralytics."

output="$PWD/exported_model"
[[ ! -L $output ]] || fail "Refusing to write through a symlink: $output"
mkdir -p -- "$output"
for target in "$output/model.wts" "$output/model.engine"; do
    [[ ! -e $target && ! -L $target ]] || fail "Move the existing output before retrying: $target"
done

work=$(mktemp -d "$output/.build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
printf 'Only load trusted checkpoints. PyTorch can execute code from %s.\n' "$checkpoint" >&2
python3 "$script_dir/gen_wts.py" -w "$checkpoint" -o "$work/model.wts" -t detect
[[ -f $work/model.wts && -s $work/model.wts && ! -L $work/model.wts ]] || fail "The exporter produced no weights."

printf 'Building a TensorRT 8.6 engine...\n'
(
    set +u  # ROS setup scripts may reference unset variables.
    source "$workspace/install/setup.bash"
    "$converter" -s "$work/model.wts" "$work/model.engine" s
)
[[ -f $work/model.engine && -s $work/model.engine && ! -L $work/model.engine ]] ||
    fail "No engine was produced. Check the TensorRT version and converter output."

# Hard links fail if another process created either destination during export.
ln -T -- "$work/model.wts" "$output/model.wts"
ln -T -- "$work/model.engine" "$output/model.engine"
printf 'Wrote %s/model.wts and %s/model.engine\n' "$output" "$output"
