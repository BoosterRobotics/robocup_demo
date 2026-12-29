# Shared by the native Jetson scripts; paths are relative to this checkout.
k1_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$k1_root"
if [[ $(uname -m) != aarch64 || ! -f /etc/nv_tegra_release ]]; then
    echo 'Expected a Jetson K1 (aarch64). For PC packaging use scripts/internal/agent/build_real_agent.sh.' >&2
    return 1
fi
source "$k1_root/scripts/internal/k1/k1_native_deps.sh"
export CUDACXX="${CUDACXX:-/usr/local/cuda/bin/nvcc}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
# K1 source match statistics interval in seconds. Override at startup; zero disables logging.
export SOCCER_K1_COMM_INTERVAL_SEC="${SOCCER_K1_COMM_INTERVAL_SEC:-5}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-/opt/booster/BoosterRos2/fastdds_profile_udp_only.xml}"
k1_packages=(
    build-essential cmake pkg-config libeigen3-dev libyaml-cpp-dev libopencv-dev libpcl-dev libgoogle-glog-dev libgflags-dev
    alsa-utils python3-colcon-common-extensions python3-numpy python3-opencv python3-scipy python3-yaml
    ros-humble-ament-cmake ros-humble-ament-cmake-python ros-humble-rosidl-default-generators ros-humble-rclcpp ros-humble-rclpy
    ros-humble-ros2launch ros-humble-rmw-fastrtps-cpp ros-humble-image-transport ros-humble-tf2-ros
    ros-humble-std-msgs ros-humble-sensor-msgs ros-humble-geometry-msgs ros-humble-nav-msgs ros-humble-vision-msgs
    python3-pip python3-packaging ros-humble-visualization-msgs ros-humble-tf2-ros-py
    ros-humble-tf2 ros-humble-ament-index-python ros-humble-fastrtps ros-humble-fastcdr
)

missing_k1_packages() {
    for pkg in "${k1_packages[@]}"; do
        if [[ $(dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null) != 'install ok installed' ]]; then
            echo "$pkg"
        fi
    done
}

k1_source_ros() {
    local shell_flags=$-
    set +u
    source scripts/internal/k1/setup_booster_env.sh
    # Some K1 images provide extra ROS interfaces through this overlay.
    if [[ -f /opt/booster/BoosterAgent/install/setup.bash ]]; then
        source /opt/booster/BoosterAgent/install/setup.bash
    fi
    if [[ ${1:-} == built ]]; then
        source install/setup.bash
    fi
    if [[ $shell_flags == *u* ]]; then set -u; fi
    prepend_path PYTHONPATH "$k1_root/build/k1-python"
}

k1_check_build() {
    python3 -m src.real_player --check
    install_motion/lib/bhuman_motion/bhuman_motion_runner --check \
        --config install_motion/share/bhuman_motion/config/k1.yaml \
        --models install_motion/share/bhuman_motion/models
}
