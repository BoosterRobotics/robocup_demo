# K1 vision

The ROS 2 `vision_node` matches camera frames with head poses, runs object
detection and extracts field lines. The brain handles temporal ball tracking.
See the [workspace guide](../../README.md) for hardware, model files and build
instructions. Run the following commands from the workspace root. The model
and field paths in [vision.yaml](config/vision.yaml) are relative to that
directory.

## Run vision independently

Use a built robot workspace with the camera and pose publisher running. Stop
any existing vision node first. For a headless run with recording disabled,
use the [vision launcher](../../scripts/start_vision.sh). In TCP mode the
launcher stops conflicting camera bridge processes.

```bash
./scripts/start_vision.sh show_det:=false
```

In another terminal, inspect the available arguments and output rates.

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch vision launch.py --show-args
ros2 topic hz /booster_vision/detection
ros2 topic hz /booster_vision/line_segments
```

In TCP mode, inspect `[Camera Perf]` in the console or `vision.log`.
`tcp_rx_fps` measures incoming frames, `forwarded_fps` counts ROS image
publications and `line_fps` counts frames processed for field lines after
pose matching. Zero forwarding is normal without an image subscriber.
See the [K1 camera commands (中文)](../../docs/README.md) to check the sender and clocks.

The launch file reads `vision.yaml` and merges the optional
`vision_local.yaml` from the same directory. To try a separate configuration,
copy `vision.yaml` into a directory of your own and supply
`vision_config_path:=/absolute/path/to/directory`. Check the startup output
for fallback to the installed configuration if the base file is missing.
Use absolute paths for model overrides such as `detection_model_path`.
Relative launch overrides resolve under the installed vision package share.

| Input or output | Default behavior |
| --- | --- |
| Camera | The X5 sends RGB over TCP at `192.168.127.10:7654`. TCP mode disables depth. To change transports, use [camera_transport.sh](../../scripts/camera_transport.sh) so the X5 service matches the receiver. |
| Head pose | `camera.pose_source: bhuman` uses `/bhuman_motion/odometry`. The alternative `head_pose_stamped` uses `/head_pose_stamped`. |
| RGB preview | `/booster_vision/rgb` and its `/camera_info` subtopic are rate-limited by `camera.forward_fps`. This setting only affects forwarding. |
| Field lines | The default scanline extractor uses the configured line width and center-circle radius in metres. Enabling `segmentation_model.enabled` loads the legacy segmentation engine. |
| Replay | `offline_mode:=true` expects ROS image topics and `/booster_vision/t_head2base`. It uses the YAML camera intrinsics. Directory playback is available in the calibration tool below. |

## Alternative ROS camera publishers

The default K1 TCP input does not require a ZED or RealSense driver.
For a separate ROS camera, select topic transport and match the image topics,
camera type and intrinsics to the publisher.

- ZED: install the SDK for the target JetPack release and follow the
  [ZED ROS 2 wrapper instructions](https://github.com/stereolabs/zed-ros2-wrapper).
- RealSense: install `realsense2_camera`. Set `ROBOCUP_REALSENSE_SETUP` to the
  camera workspace's `install/setup.bash` and run
  [`./scripts/start_realsense.sh --show-args`](../../scripts/start_realsense.sh)
  to inspect the publisher settings. See the [RealSense configuration](config/vision_r.yaml).

## Legacy detector export

For TensorRT 10.3, use a trusted prebuilt engine matching the target GPU
and runtime. The [export script](scripts/model/build_engine.sh) requires
the `yolov8_det` executable from a TensorRT 8.6 build of this workspace.
It targets YOLOv8s detection with [nine classes and 640 × 640 input](include/booster_vision/model/trt/config.h).

Only use a trusted full-model checkpoint. Loading it with PyTorch can run
arbitrary code. Activate your Python environment first. The legacy
[Linux x86-64 Conda specification](scripts/model/requirements.txt) lists
Python 3.10, PyTorch 2.5.1 and Ultralytics 8.3.37.

```bash
./src/vision/scripts/model/build_engine.sh /path/to/trusted-detector.pt
```

The script writes `model.wts` and `model.engine` under `./exported_model/`
and refuses to replace either file. Test the engine on the target device
before changing the detector configuration.

## Record and archive frames

The supervised demo and `scripts/start_vision.sh` disable recording by default.
The standalone `ros2 launch vision launch.py` command defaults to
`save_data:=true` and `save_fps:=2`. The node samples every
`max(1, floor(30 / save_fps))` processed frames for positive rates. Actual
rates vary with the camera and detector. With `misc.save_data_nonstationary`
enabled, small head movements can also prevent a frame from being saved.

```bash
./scripts/start_vision.sh save_data:=true save_fps:=2 show_det:=false
```

Each session is stored in `~/Workspace/vision_log/YYYY-MM-DD-HH-MM-SS/`.
It contains a configuration snapshot and timestamped color, pose and
optional depth files. Keep a separate copy of the configuration for replay.
Recordings can contain people and identifying details. Restrict access to
both the source and archive before sharing data.

Stop recording before copying the newest session. The following example
uses Python 3.10 and an existing or newly created local archive directory.

```bash
tools=src/vision/scripts/logger_service
mkdir -p "$HOME/vision-archive"
python3 "$tools/move_data_to_storage.py" --once --rgb-only \
  --target-directory "$HOME/vision-archive"
```

The archive layout is `<target>/<device ID>/<YYYY-MM-DD>/`. The device ID
normally contains a network interface MAC address. The tool reads sessions
from 2023 onward and copies matching nonempty `color_<stamp>.jpg` and
`pose_<stamp>.yaml` pairs. Omit `--rgb-only` to require and copy a matching
`depth_<stamp>.png` as well. Other files, including the configuration,
stay local. The archive filesystem must support hard links. Existing files
are compared byte for byte. Conflicting contents produce an error and the
original files are preserved.

- Use `--source-directory PATH` to select another root of timestamped sessions.
  Source and target must be separate directory trees.
- Use `--simulation` only for timestamps relative to the session start. The
  tool adds the session's local start time in Unix seconds.
- Use `--watch` to scan every 10 seconds. It skips the newest session until a
  later one appears and retries incomplete frames on each scan. It skips
  unchanged, fully archived sessions while the same archive directory is
  present. Replacing the archive volume triggers a fresh scan. Use `--once`
  to rescan all sessions after stopping the recorder.
- Use `--remove-source` only after reviewing the destination and backing up
  irreplaceable recordings. It removes verified frame files from older
  sessions. It always skips the newest session. Incomplete frames remain
  local. Check the reported counts even when the command succeeds.

### Optional systemd service

Mount your archive at `/mnt/vision_data` and configure the mount to persist
across boots. The `booster` account must be able to read its vision logs and
write to that volume. Check a manual copy with `--require-mount --rgb-only`
first. The [installer](scripts/logger_service/install_service.sh) replaces
the scripts under `/opt/booster/vision` and the
[unit](systemd/booster-vision-data.service) under `/etc/systemd/system`.
It enables and restarts the service. Back up local changes first.

```bash
./src/vision/scripts/logger_service/install_service.sh
journalctl -u booster-vision-data.service -n 50
```

The service runs `--watch --require-mount --rgb-only` and retains local
files. Check the journal for a missing mount, permission errors or incomplete
frames. To stop the service and disable startup, run the following command.

```bash
sudo systemctl disable --now booster-vision-data.service
```

### Disk cleanup

**Cleanup can permanently delete unarchived data.** It runs independently
of the archive service and has no record of which files were copied.
Preview eligible sessions with the following command.

```bash
python3 src/vision/scripts/logger_service/disk_cleanup.py
```

Only use `--apply` on a dedicated log root after verifying your backups.
When filesystem usage exceeds 85%, it removes whole timestamped session
directories from oldest to newest until usage reaches 25% or only the newest
session remains. This includes incomplete frames and configuration files.
The optional `--watch` flag repeats the check every 30 minutes.

## Camera calibration

The optional ARM64 `calibration_node` requires Ceres and a graphical display.
The bundled Ceres build also needs the glog and gflags development packages
(`libgoogle-glog-dev` and `libgflags-dev` on Ubuntu).
Live calibration needs ROS images on `/boostercamera/head/rgb` and the
configured pose source. Select topic transport before using it.
The first valid camera model received on `camera.camera_info_topic` before
you select a frame replaces the YAML intrinsics. Otherwise, the YAML values
remain in use. All selected frames use the same camera model.

From the repository root, build vision with `-DVISION_BUILD_CALIBRATION=ON`
and start live hand-eye calibration with the following command.

```bash
./scripts/start_calibration.sh
```

The default board has 11 by 8 inner corners with 0.05 m squares. Press
`s` to select a frame, `c` to compute after collecting at least eight
frames, `r` to restart or `q` to quit. Press `h` for help.

Live results go under `~/Workspace/calibration_log/<mode>/<session>/`.
Review the saved YAML before applying it. In hand-eye mode, confirming an
input overwrite first creates a backup in that directory. A separate prompt
offers to write `/opt/booster/vision.yaml`. Type `y` and press Enter to
confirm each change or press Enter alone to decline. If an approved system
save fails for lack of permissions, the launcher stages this run's result
in a private temporary directory and requests `sudo` to install it. The
previous system configuration stays in place until the new file is ready.
An unsuccessful backup, requested write or installation returns a nonzero
exit status. The session result remains available if installation fails.

For field markers, verify the [field coordinates](config/field.yaml), then
build the tool without launching it and run `offset` directly.

```bash
./scripts/start_calibration.sh --build-only
source install/setup.bash
ros2 run vision calibration_node offset src/vision/config/vision.yaml
```

Direct invocations never request `sudo`. To replay a recorded session, use
its configuration snapshot and append `--offline`. Use a session containing
`color_<timestamp>.jpg` and `pose_<timestamp>.yaml` pairs. Replay cycles through
the frames in timestamp order and waits for a key on each frame. Press Space
to skip a frame. Images without a matching pose are skipped. If no pairs
remain or a paired image cannot be decoded, replay exits with an error.
Offline calibration saves its result alongside the snapshot and leaves the
input and system configurations unchanged.

```bash
ros2 run vision calibration_node handeye /path/to/session/vision_local.yaml --offline
```
