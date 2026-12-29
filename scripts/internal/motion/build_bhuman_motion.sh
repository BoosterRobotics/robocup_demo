#!/usr/bin/env bash
# Explicit opt-in: the normal perception / Agent build never compiles this runner.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Usage: scripts/internal/motion/build_bhuman_motion.sh [cmake options] (run scripts/install.sh first on K1)'
    echo 'Requires CMake, C++17, Eigen3, yaml-cpp, matching Booster C++ SDK and ONNX Runtime.'
    echo 'Builds and installs only. Deploy separately with scripts/internal/motion/deploy_bhuman_motion.sh.'
    exit 0
fi
python3 scripts/internal/motion/check_bhuman_models.py
source scripts/internal/k1/k1_native_deps.sh
cmake -S motion/bhuman_motion -B build_motion \
    -DBHUMAN_MOTION_STANDALONE=ON -DCMAKE_BUILD_TYPE=Release \
    -UONNXRUNTIME_INCLUDE_DIR -UONNXRUNTIME_LIBRARY \
    -DBOOSTER_SDK_ROOT="$BOOSTER_SDK_ROOT" -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT" \
    -DCMAKE_INSTALL_PREFIX="$PWD/install_motion" "$@"
cmake --build build_motion --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
build_motion/bhuman_motion_runner --check \
    --config motion/bhuman_motion/config/k1.yaml --models motion/bhuman_motion/models
cmake --install build_motion
