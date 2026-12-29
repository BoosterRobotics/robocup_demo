#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    -h|--help) echo 'Usage: scripts/internal/k1/check_env.sh [--built]  (read-only Jetson dependency / native build check)'; exit ;;
    --built|'') ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
source "$(dirname "${BASH_SOURCE[0]}")/k1_env.sh"
echo "Booster SDK (selected): $BOOSTER_SDK_ROOT"
echo "SDK library: $k1_sdk_library"
echo "ONNX Runtime: $ONNXRUNTIME_ROOT"
failed=0
for file in /opt/ros/humble/setup.bash \
    "$BOOSTER_SDK_ROOT/include/booster/robot/b1/b1_loco_client.hpp" \
    "$k1_sdk_library" \
    "$ONNXRUNTIME_ROOT/include/onnxruntime_cxx_api.h" "$ONNXRUNTIME_ROOT/lib/libonnxruntime.so" \
    "$CUDACXX" /usr/include/aarch64-linux-gnu/NvInfer.h /usr/lib/aarch64-linux-gnu/libnvinfer.so \
    /usr/local/cuda/targets/aarch64-linux/lib/libcudart.so "$FASTRTPS_DEFAULT_PROFILES_FILE"; do
    if [[ ! -s "$file" ]] || head -c 80 "$file" | grep -q '^version https://git-lfs'; then
        case "$file" in
            "$BOOSTER_SDK_ROOT"/*|"$ONNXRUNTIME_ROOT"/*)
                echo "Missing native dependency: $file. Run ./scripts/install.sh or check SDK overrides." >&2 ;;
            *) echo "Missing file or Git LFS pointer: $file" >&2 ;;
        esac
        failed=1
    fi
done
while read -r pkg; do
    echo "Missing: $pkg (run scripts/install.sh)" >&2
    failed=1
done < <(missing_k1_packages)
(( failed == 0 )) || exit 1
if [[ ${1:-} == --built && ! -f install/setup.bash ]]; then
    echo 'Run scripts/build_real.sh first.' >&2; exit 1
fi
mode=${1:-}
k1_source_ros "${mode#--}"
requirements="$(python3 scripts/internal/k1/k1_python_deps.py)"
if [[ -n "$requirements" ]]; then echo "Run scripts/install.sh for: $requirements" >&2; exit 1; fi
python3 - <<'PY'
import ctypes, os
import cv2, rclpy, yaml, numpy, scipy, tf2_ros
from pathlib import Path
from scipy.spatial.transform import Rotation, Slerp
from vision_msgs.msg import Detection2DArray
import src.real_player
ctypes.CDLL(str(Path(os.environ["ONNXRUNTIME_ROOT"]) / "lib/libonnxruntime.so"))
print("ROS Humble, Python and native K1 strategy imports OK")
PY
python3 scripts/internal/motion/check_bhuman_models.py
python3 scripts/internal/camera/import_reference_models.py src/framework/perception/vision/models
if [[ ${1:-} == --built ]]; then
    k1_check_build
fi
echo 'K1 environment OK'
