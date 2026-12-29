#!/usr/bin/env python3
"""Check actual camera input, without creating any strategy or motion nodes."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import socket
from statistics import median
import struct
import sys
import time

import yaml

if __package__:
    from .internal.camera.set_camera_transport import config_dirs, current
else:
    from internal.camera.set_camera_transport import config_dirs, current

ROOT = Path(__file__).resolve().parents[1]


def camera_config():
    directory = next(d for d in config_dirs(ROOT) if (d / "vision.yaml").is_file())
    camera = {}
    for name in ("vision.yaml", "vision_local.yaml"):
        path = directory / name
        if path.is_file():
            config = yaml.safe_load(path.read_text()) or {}
            values = config.get("camera") or {}
            camera["tcp"] = {**camera.get("tcp", {}), **(values.get("tcp") or {})}
            if "camera_info_topic" in values:
                camera["camera_info_topic"] = values["camera_info_topic"]
    return camera


def validate_intrinsics(w, h, fx, fy, cx, cy):
    if (w <= 0 or h <= 0 or not all(math.isfinite(v) for v in (fx, fy, cx, cy))
            or fx <= 0 or fy <= 0 or not 0 <= cx < w or not 0 <= cy < h):
        raise RuntimeError("Invalid camera dimensions or intrinsics")
    return f"fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}"


def tcp_calibration(payload):
    # Same packed little-endian layouts as k1_reference_vision/src/tcp_camera.cpp.
    if len(payload) == 490:
        w, h, fx, fy, cx, cy = struct.unpack_from("<HH4d", payload, 318)
        wire_size = (w, h)
    elif len(payload) == 858:
        w, h = struct.unpack_from("<HH", payload)
        wire_size = struct.unpack_from("<HH", payload, 462)
        if payload[28] or wire_size != (w, h * 2):
            raise RuntimeError("Expected rectified packed stereo calibration")
        # Left projection matrix P, row-major 3x4.
        p = struct.unpack_from("<12d", payload, 530)
        fx, fy, cx, cy = p[0], p[5], p[2], p[6]
    else:
        raise RuntimeError(f"Expected a 490- or 858-byte TCP calibration, got {len(payload)} bytes")
    if w % 2 or h % 2:
        raise RuntimeError(f"NV12 requires even width and height for each camera, got {w}x{h}")
    return wire_size, validate_intrinsics(w, h, fx, fy, cx, cy)


def tcp_frame(*, measure_fps=False):
    tcp = camera_config()["tcp"]
    address = (tcp["host"], int(tcp["port"]))
    with socket.create_connection(address, timeout=3) as sock:
        deadline = time.monotonic() + 4

        def read(size):
            data = bytearray()
            while len(data) < size:
                sock.settimeout(max(.01, deadline - time.monotonic()))
                chunk = sock.recv(size - len(data))
                if not chunk or time.monotonic() >= deadline:
                    raise RuntimeError("TCP stream ended or timed out")
                data.extend(chunk)
            return data

        magic, length = struct.unpack("<II", read(8))
        if magic != 0xCA11B42E or length not in (490, 858):
            raise RuntimeError(f"Invalid TCP calibration header: magic={magic:#010x}, length={length} bytes")
        wire_size, intrinsics = tcp_calibration(read(length))

        def read_frame():
            magic, eye, _, stamp, w, h, size = struct.unpack("<IBIQHHI", read(25))
            if (magic != 0xC0FFEE42 or eye > 1 or not stamp or w % 2 or h % 2
                    or not 0 < size == w * h * 3 // 2 <= 4194304):
                raise RuntimeError(f"Invalid NV12 frame header: magic={magic:#010x}, eye={eye}, "
                                   f"stamp={stamp}, dimensions={w}x{h}, length={size} bytes")
            if (w, h) != wire_size:
                raise RuntimeError(f"Frame {w}x{h} does not match TCP calibration {wire_size}")
            read(size)
            # Split and stacked stereo both carry one left exposure on channel 0.
            return stamp if eye == 0 else None

        age = None
        for _ in range(6):
            stamp = read_frame()
            if stamp is None:
                continue
            age = (time.time_ns() - stamp) / 1e9
            if -.05 <= age <= .5:
                desc = (f"TCP {address[0]}:{address[1]}, calibration={length}, NV12 {wire_size[0]}x{wire_size[1]}, "
                        f"raw intrinsics (before rotation): {intrinsics}")
                if not measure_fps:
                    return desc
                deadline = time.monotonic() + 4
                return desc + "\n" + tcp_cadence(read_frame, stamp)
        if age is None:
            raise RuntimeError("No left frame in the TCP stream")
        raise RuntimeError(f"No fresh left frame (age={age:.3f}s). Check 'date -u' and 'chronyc tracking' "
                           "on X5 and Orin before starting vision")


def tcp_cadence(read_frame, first_stamp):
    started = time.monotonic()
    prior = first_stamp
    periods = []
    while True:
        stamp = read_frame()
        if stamp is None:
            continue
        if stamp <= prior:
            raise RuntimeError("Left frame timestamp repeated or moved backwards")
        age = (time.time_ns() - stamp) / 1e9
        elapsed = time.monotonic() - started
        if not -.05 <= age <= .5:
            raise RuntimeError(f"Left frame timestamp out of range during measurement (age={age:.3f}s)")
        periods.append((stamp - prior) / 1e6)
        prior = stamp
        if elapsed >= 2.0:
            return (f"Left frames={len(periods) + 1}, "
                    f"timestamp_fps={len(periods) * 1e9 / (stamp - first_stamp):.2f}, "
                    f"tcp_rx_fps={len(periods) / elapsed:.2f}, "
                    f"median_period_ms={median(periods):.2f}, max_gap_ms={max(periods):.2f}")


def measure_tcp_fps():
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    with (Path(runtime) / "soccer-python.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Stop matches, previews and calibration before measuring TCP FPS") from exc
        return tcp_frame(measure_fps=True)


def topic_frame(require_calibration=False):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image

    rclpy.init(args=[])
    node = rclpy.create_node("soccer_camera_probe")
    from collections import deque
    frames, infos = deque(maxlen=1), deque(maxlen=1)
    topic = "/boostercamera/head/rgb"
    info_topic = camera_config().get("camera_info_topic", topic + "/camera_info")
    node.create_subscription(Image, topic, frames.append, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, info_topic, infos.append, qos_profile_sensor_data)
    try:
        end = time.monotonic() + 10
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.2)
            if frames:
                msg = frames[-1]
                if msg.width and msg.height and len(msg.data):
                    desc = f"ROS {topic}, {msg.encoding} {msg.width}x{msg.height}"
                    if not require_calibration:
                        return desc
                    if infos:
                        info = infos[-1]
                        if (msg.width, msg.height) != (info.width, info.height):
                            continue
                        if not all(math.isfinite(v) for v in info.d):
                            raise RuntimeError(f"Invalid distortion coefficients on {info_topic}")
                        k = info.k
                        intrinsics = validate_intrinsics(info.width, info.height, k[0], k[4], k[2], k[5])
                        return f"{desc}, CameraInfo {intrinsics}"
        if frames and require_calibration:
            raise RuntimeError(f"No matching CameraInfo on {info_topic}")
        raise RuntimeError(f"No image on {topic}")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["tcp", "topic"])
    parser.add_argument("--require-calibration", action="store_true",
                        help="Require matching ROS CameraInfo as well as an image when switching modes")
    parser.add_argument("--measure-fps", action="store_true",
                        help="Measure left-frame timestamps and TCP arrivals for 2 s without vision inference")
    args = parser.parse_args()
    mode = args.mode or current(ROOT, [])
    if args.measure_fps and mode != "tcp":
        parser.error("--measure-fps requires TCP mode")
    try:
        if mode == "tcp":
            result = measure_tcp_fps() if args.measure_fps else tcp_frame()
        else:
            result = topic_frame(args.require_calibration)
        print("Camera input OK:", result)
    except (KeyError, OSError, RuntimeError, ImportError) as exc:
        sys.exit(f"Camera {mode} check failed: {exc}. Check X5 capture and scripts/camera_transport.sh status.")
