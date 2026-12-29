#!/usr/bin/env bash
# Optional compatibility repair for the newer X5 ROS launcher. Run on X5 via
# camera_transport.sh topic --repair-topic-calibration. Never writes EEPROM.
set -euo pipefail
if (( $# )); then
    echo "Usage: cache_topic_calibration.sh"
    echo "Run on X5 via camera_transport.sh topic --repair-topic-calibration."
    echo "This configures the topic camera service to reuse the existing calibration cache."
    if (( $# == 1 )) && [[ $1 == -h || $1 == --help ]]; then exit 0; fi
    exit 2
fi
test -f /root/booster_x5_camera/shell/read_camera_calibration.sh
source_calib=/etc/cam_stream/calib_eeprom.yaml
python3 - "$source_calib" <<'PY'
import sys
import cv2
import numpy as np


def require(valid, message):
    if not valid:
        raise SystemExit(message)


f = cv2.FileStorage(sys.argv[1], cv2.FILE_STORAGE_READ)
require(f.isOpened(), 'Missing BHuman calibration cache')
w, h = f.getNode('image_width').real(), f.getNode('image_height').real()
require(1 <= w <= 4096 and 1 <= h <= 4096, 'Invalid calibration dimensions')
for key in ('left_camera_matrix', 'right_camera_matrix'):
    k = f.getNode(key).mat()
    require(k is not None and k.shape == (3, 3) and np.isfinite(k).all(), f'Invalid {key}')
    require(1 < k[0, 0] < 10000 and 1 < k[1, 1] < 10000, f'Invalid focal length in {key}')
    require(0 <= k[0, 2] < w and 0 <= k[1, 2] < h, f'Invalid principal point in {key}')
for key in ('left_distortion_coefficients', 'right_distortion_coefficients', 'R', 'T'):
    v = f.getNode(key).mat()
    require(v is not None and v.size and np.isfinite(v).all(), f'Invalid {key}')
require(.001 < np.linalg.norm(f.getNode('T').mat()) < 1., 'Invalid stereo baseline')
print('Validated existing BHuman calibration; EEPROM will not be changed')
PY
backup="/root/robocup-camera-backup/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup"
for file in /root/booster_x5_camera/config/yaml/cam.yaml /run/booster/camera/calibration.yaml; do
    if [[ -f "$file" ]]; then cp "$file" "$backup/$(basename "$(dirname "$file")")-$(basename "$file")"; fi
done
mkdir -p /etc/cam_stream/ros-cache /etc/systemd/system/start_camera.service.d
cp "$source_calib" /etc/cam_stream/ros-cache/calibration.yaml
cat > /etc/systemd/system/start_camera.service.d/90-robocup-calibration.conf <<'UNIT'
[Service]
# The firmware's EEPROM decoder produced an invalid calibration on this robot.
# Reuse its validated BHuman calibration without rewriting the device EEPROM.
Environment=CAMERA_CALIB_CACHE_DIR=/etc/cam_stream/ros-cache
UNIT
systemctl daemon-reload
echo "Topic calibration cache configured. Original files: $backup"
