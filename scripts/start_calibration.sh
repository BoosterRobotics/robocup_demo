#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -gt 1 || ( $# == 1 && "$1" != --build-only ) ]]; then
    echo "Usage: $0 [--build-only]"
    if [[ $# == 1 && ( "$1" == --help || "$1" == -h ) ]]; then
        exit 0
    fi
    exit 2
fi

# Let CMake reuse the regular vision build and update stale calibration binaries.
./scripts/build.sh --no-deploy-motion --packages-up-to vision \
    --cmake-args -DVISION_BUILD_CALIBRATION=ON
if [[ ! -x install/vision/lib/vision/calibration_node && ! -x install/lib/vision/calibration_node ]]; then
    echo "Hand-eye calibration requires the ARM64 vision build." >&2
    exit 1
fi
if [[ "${1:-}" == --build-only ]]; then
    exit 0
fi

source ./install/setup.bash
# Only this invocation can request a privileged installation. The node
# writes the fallback after confirmation and a permission error.
work=$(mktemp -d)
fallback="$work/vision.yaml"
destination=/opt/booster/vision.yaml
stage=
cleanup_calibration() {
    rm -rf -- "$work"
    if [[ -n "$stage" ]]; then
        sudo rm -f -- "$stage"
    fi
}
trap cleanup_calibration EXIT
ROBOCUP_CALIBRATION_FALLBACK="$fallback" \
    ros2 run vision calibration_node handeye ./src/vision/config/vision.yaml

if [[ ! -e "$fallback" && ! -L "$fallback" ]]; then
    exit 0
fi
if [[ ! -f "$fallback" || ! -s "$fallback" || ! -O "$fallback" || -L "$fallback" ]]; then
    echo "Invalid calibration output. The system configuration is unchanged." >&2
    exit 1
fi

# Keep the previous configuration in place until the new copy is complete.
sudo mkdir -p /opt/booster
stage=$(sudo mktemp /opt/booster/.vision.yaml.XXXXXXXX)
sudo install -m 0644 -- "$fallback" "$stage"
sudo mv -fT -- "$stage" "$destination"
stage=
echo "[OK] Calibration result installed at $destination"
