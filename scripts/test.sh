#!/usr/bin/env bash
# Unified checks; the default and --ros suites need no robot or GPU.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
    cat <<'EOF'
Usage: ./scripts/test.sh [--ros] [--motion-loopback] [--vision-loopback] [--vision-model]
                         [--build-dir DIRECTORY] [-- CTEST_OPTIONS...]

By default builds CPU-only strategy, motion, vision and deployment tests.
  --ros               Include ROS Humble motion/vision geometry and launch tests.
  --motion-loopback   Also build the SDK runner and test a fake K1 on loopback.
                      Needs LFS models, generated ROS messages and ONNX Runtime.
  --vision-loopback   Also test the installed Orin vision node against localhost.
  --vision-model      Also run the installed detector test with LFS model/image.
  --build-dir DIR     Default: build/checks.

Set ROBOCUP_ROS_SETUP for a nonstandard Humble setup, ROBOCUP_TEST_OVERLAY for
a built workspace setup.bash, and BOOSTER_SDK_ROOT / ONNXRUNTIME_ROOT for the
motion runner. Set CMAKE_BUILD_PARALLEL_LEVEL to change the default of 2.
EOF
}

build_dir=build/checks
ros=OFF
motion_loopback=OFF
vision_loopback=OFF
vision_model=OFF
while (($#)); do
    case "$1" in
        --ros) ros=ON ;;
        --motion-loopback) ros=ON; motion_loopback=ON ;;
        --vision-loopback) ros=ON; vision_loopback=ON ;;
        --vision-model) ros=ON; vision_model=ON ;;
        --build-dir)
            if (($# < 2)); then usage >&2; exit 2; fi
            build_dir=$2
            shift
            ;;
        --help|-h) usage; exit ;;
        --) shift; break ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

if [[ $ros == ON ]]; then
    # ROS setup scripts may read variables before defining them.
    source "${ROBOCUP_ROS_SETUP:-/opt/ros/humble/setup.bash}"
    if [[ -n ${ROBOCUP_TEST_OVERLAY:-} ]]; then
        source "$ROBOCUP_TEST_OVERLAY"
    fi
fi
set -u

configure=(
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
    "-DROBOCUP_TEST_WITH_ROS=$ros"
    "-DROBOCUP_TEST_MOTION_LOOPBACK=$motion_loopback"
    "-DROBOCUP_TEST_VISION_LOOPBACK=$vision_loopback"
    "-DROBOCUP_TEST_VISION_MODEL=$vision_model"
)
if [[ -n ${BOOSTER_SDK_ROOT:-} ]]; then
    configure+=("-DBOOSTER_SDK_ROOT=$BOOSTER_SDK_ROOT")
fi
if [[ -n ${ONNXRUNTIME_ROOT:-} ]]; then
    configure+=("-DONNXRUNTIME_ROOT=$ONNXRUNTIME_ROOT")
fi

cmake -S tests -B "$build_dir" "${configure[@]}"
cmake --build "$build_dir" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error "$@"
