#!/usr/bin/env bash
# CPU-only geometry and tracking tests; never launches robot nodes or uses DDS.
set -eo pipefail
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: test_ball_tracking.sh [BUILD_DIRECTORY]"
    echo "Build and run the ROS 2 geometry and ball tracking tests on CPU."
    exit 0
fi
if (( $# > 1 )) || [[ ${1:-} == -* ]]; then
    echo "Expected a single build directory. See --help." >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "${ROBOCUP_ROS_SETUP:-/opt/ros/humble/setup.bash}"
set -u
ball_test_build="${1:-build/ball-tracking-tests}"
cmake -S tests/ball_tracking -B "$ball_test_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ball_test_build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
ctest --test-dir "$ball_test_build" --output-on-failure
