#!/usr/bin/env bash
# Shared build environment for the release, partial and debug wrappers.
# Handle help before sourcing machine settings. colcon build --help also exits
# successfully, which would otherwise take the deployment branch below.
for argument in "$@"; do
    case "$argument" in
        -h|--help)
            echo "Usage: ${0##*/} [--no-deploy-motion] [--serial-nodes | --parallel-nodes] [colcon options] [--cmake-args ...]"
            case "${0##*/}" in
                build_debug.sh)
                    echo "Build the workspace with debug symbols and symlink install. Never deploys motion."
                    ;;
                *)
                    if [[ "${0##*/}" == build_brain.sh ]]; then
                        echo "Build Brain, bhuman_motion and their dependencies."
                    else
                        echo "Build the K1 ROS 2 workspace."
                    fi
                    echo "A successful build deploys, enables and starts the motion service by default."
                    echo "Use --no-deploy-motion for compilation only, including partial package builds."
                    ;;
            esac
            echo "Full builds allow parallel node builds. --serial-nodes restores launch dependencies."
            echo "See colcon build --help for more options. Use ./scripts/test.sh for desktop tests."
            exit 0
            ;;
    esac
done

# Machine-specific paths stay outside the repository.
build_env_file="${ROBOCUP_BUILD_ENV:-${HOME}/.config/robocup_demo/build.env}"
if [[ -f "$build_env_file" ]]; then
    source "$build_env_file"
fi

ros_setup="${ROBOCUP_ROS_SETUP:-/opt/ros/humble/setup.bash}"
if [[ ! -f "$ros_setup" ]]; then
    echo "ROS setup not found: $ros_setup" >&2
    exit 1
fi
# ROS-generated setup scripts can reference unset variables.
set +u
source "$ros_setup"
set -u

if [[ -z "${ONNXRUNTIME_ROOT:-}" ]]; then
    case "$(uname -m)" in
        aarch64|arm64) ort_arch=aarch64 ;;
        x86_64) ort_arch=x64 ;;
        *) ort_arch="$(uname -m)" ;;
    esac
    ort_default="${HOME}/robocup_deps/onnxruntime-linux-${ort_arch}-1.22.0"
    if [[ -f "$ort_default/include/onnxruntime_cxx_api.h" && -f "$ort_default/lib/libonnxruntime.so" ]]; then
        export ONNXRUNTIME_ROOT="$ort_default"
    fi
fi
if [[ -z "${CUDACXX:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
    export CUDACXX=/usr/local/cuda/bin/nvcc
fi
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
# Otherwise colcon-cmake can append its own -j<nproc> after CMake's limit.
if [[ -z "${MAKEFLAGS:-}" ]]; then
    export MAKEFLAGS="-j${CMAKE_BUILD_PARALLEL_LEVEL}"
fi
build_workers="${ROBOCUP_BUILD_WORKERS:-2}"
# Package tests are opt-in for deployment builds. scripts/test.sh has its own build tree.
build_cmake_args=(-DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF)
if [[ -n "${ONNXRUNTIME_ROOT:-}" ]]; then
    # Explicit -D also repairs the empty value cached by an earlier failed build.
    build_cmake_args+=("-DONNXRUNTIME_ROOT=$ONNXRUNTIME_ROOT")
fi
if [[ -n "${BOOSTER_SDK_ROOT:-}" ]]; then
    build_cmake_args+=("-DBOOSTER_SDK_ROOT=$BOOSTER_SDK_ROOT")
fi
if [[ -n "${RERUN_SDK_DIR:-}" ]]; then
    build_cmake_args+=("-Drerun_sdk_DIR=$RERUN_SDK_DIR")
fi

run_robocup_build() {
    # Defaults precede caller arguments, allowing explicit command-line overrides.
    # Keep a single --cmake-args occurrence: argparse otherwise discards defaults.
    local -a colcon_args=() cmake_args=("${build_cmake_args[@]}")
    local in_cmake=false arg deploy_motion=true parallel_nodes=1
    for arg in "$@"; do
        if [[ "$arg" == --no-deploy-motion ]]; then
            deploy_motion=false
        elif [[ "$arg" == --parallel-nodes ]]; then
            parallel_nodes=1
        elif [[ "$arg" == --serial-nodes ]]; then
            parallel_nodes=0
        elif [[ "$arg" == --cmake-args ]]; then
            in_cmake=true
        elif [[ "$in_cmake" == true && "$arg" == --* ]]; then
            in_cmake=false
            colcon_args+=("$arg")
        elif [[ "$in_cmake" == true ]]; then
            cmake_args+=("$arg")
        else
            colcon_args+=("$arg")
        fi
    done
    # Partial builds need the complete launch dependency closure. Full builds
    # already select all nodes, so only wait for actual compile dependencies.
    for arg in "${colcon_args[@]}"; do
        case "$arg" in
            --packages-*|--paths|--paths=*|--base-paths|--base-paths=*) parallel_nodes=0 ;;
        esac
    done
    local -a command=(colcon build --parallel-workers "$build_workers" "${colcon_args[@]}")
    if (( ${#cmake_args[@]} )); then
        command+=(--cmake-args "${cmake_args[@]}")
    fi
    ROBOCUP_PARALLEL_NODES="$parallel_nodes" "${command[@]}" || return $?
    if [[ "$deploy_motion" == false ]]; then
        echo "Build complete. Motion service unchanged (--no-deploy-motion)."
        return 0
    fi
    echo "Build complete. Packages, K1 models and motion runtime are installed under install/."
    ./scripts/deploy_motion.sh || return $?
    echo "From standing factory Walk: ./scripts/start.sh (strategy + automatic Custom takeover)"
    echo "Check only: ./scripts/start.sh --check; manual walking only: ./scripts/change_custom.sh"
}
