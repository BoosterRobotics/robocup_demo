#!/usr/bin/env bash
# Build on K1; deploy only after the requested builds and checks have passed.
set -euo pipefail
target=all
deploy=true
ros_options=()
for arg in "$@"; do
    case "$arg" in
        -h|--help)
            echo 'Usage: scripts/build_real.sh [--ros-only|--motion-only|--config-only] [--force] [--no-deploy-motion]'
            echo '--config-only copies vision.yaml to an existing ROS installation. No compilation or deployment.'
            echo '--force runs colcon even if ROS inputs and outputs are unchanged.'
            echo 'Full and motion builds deploy only when the motion service is not current.'
            echo '--ros-only and --no-deploy-motion leave services unchanged. No Custom request.'
            exit ;;
        --no-deploy-motion) deploy=false ;;
        --force) ros_options=(--force) ;;
        --ros-only|--motion-only|--config-only)
            [[ $target == all ]] || { echo 'Choose only one build target.' >&2; exit 2; }
            target=$arg ;;
        *) echo "Unknown option: $arg" >&2; exit 2 ;;
    esac
done
source "$(dirname "${BASH_SOURCE[0]}")/internal/k1/k1_env.sh"
mkdir -p build
exec 8>build/k1-build.lock
flock -n 8 || { echo 'Another K1 build or calibration is in progress.' >&2; exit 1; }
if [[ $target == --config-only ]]; then
    exec python3 -m scripts.internal.k1.build_k1_ros --config-only
fi
bash scripts/internal/k1/check_env.sh
k1_source_ros
if [[ $target != --motion-only ]]; then
    python3 -m scripts.internal.k1.build_k1_ros "${ros_options[@]}"
fi
if [[ $target != --ros-only ]]; then
    dds=()
    if [[ -d /usr/local/share/fastrtps/cmake && -d /usr/local/lib/cmake/fastcdr ]]; then
        dds=(-Dfastrtps_DIR=/usr/local/share/fastrtps/cmake -Dfastcdr_DIR=/usr/local/lib/cmake/fastcdr)
    fi
    bash scripts/internal/motion/build_bhuman_motion.sh "${dds[@]}"
fi
if [[ $target == all ]]; then
    # The preflight already checked packages, wheels, shared libraries and model hashes.
    set +u
    source install/setup.bash
    set -u
    k1_check_build
fi
if [[ $target == --ros-only || $deploy == false ]]; then
    echo 'Build complete. Motion service unchanged.'
elif python3 scripts/internal/motion/motion_service.py check-build >/dev/null 2>&1; then
    echo 'Build complete. Matching motion service already active; skipping deployment.'
else
    echo 'Build complete. Deploying the independent K1 motion service...'
    exec bash scripts/internal/motion/deploy_bhuman_motion.sh
fi
