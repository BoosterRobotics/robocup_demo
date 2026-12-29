#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ./scripts/internal/build_env.sh

run_robocup_build --no-deploy-motion --symlink-install --cmake-args \
    -DCMAKE_BUILD_TYPE=Debug "-DCMAKE_CXX_FLAGS=-g -fno-omit-frame-pointer" "$@"
