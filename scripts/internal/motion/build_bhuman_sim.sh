#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Usage: scripts/internal/motion/build_bhuman_sim.sh [CMake options]'
    echo 'Builds the shared B-Human simulation core for this architecture (x86_64 or ARM64).'
    echo 'Requires CMake/C++17/Eigen3/yaml-cpp. No Booster C++ SDK or ONNX C++ SDK required.'
    echo 'Simulation uses Python ONNX Runtime; only walk/kick models are mandatory.'
    exit 0
fi
python3 scripts/internal/motion/check_bhuman_models.py --profile sim
cmake -S motion/bhuman_motion -B build_motion_sim \
    -DBHUMAN_MOTION_STANDALONE=ON -DBHUMAN_MOTION_BUILD_RUNNER=OFF \
    -DBHUMAN_MOTION_BUILD_SIM_BRIDGE=ON -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PWD/install_motion_sim" "$@"
cmake --build build_motion_sim --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
cmake --install build_motion_sim
