#!/usr/bin/env python3
"""Capture six stable K1 head poses, then estimate camera pitch and yaw offline."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from booster_msgs.msg import RpcReqMsg, RpcRespMsg
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo, Image
from vision_interface.msg import Detections

from scripts.internal.motion.change_custom import CustomHandoff
from src.framework.config import local_player
from src.framework.perception.localization.localization.field_dimensions import FIELD_PRESETS
from scripts.internal.camera.compensation_config import confirm_update
from scripts.internal.camera.compensation_calibration import (
    CameraSample, Detection, HEAD_PRESETS, robot_pose, solve_compensation,
)

BEGIN, END, HEAD = 3001, 3002, 2004
KINDS = {"LCross": "L", "TCross": "T", "XCross": "X", "PenaltyPoint": "P"}
FRAMES = 8
POSE_STABLE_SECONDS = 3
POSE_STABLE_NS = POSE_STABLE_SECONDS * 1_000_000_000
PREFLIGHT_STABLE_NS = 1_000_000_000
# The solver uses measured head_to_ground, not the requested joint angles.
# Allow a static pitch tracking error after raising the head, not extra jitter.
PITCH_TOLERANCE = math.radians(5)
YAW_TOLERANCE = .06


@dataclass(frozen=True)
class Head:
    stamp: int
    pose: tuple
    angles: tuple  # measured yaw, pitch in calibrated joint coordinates


def camera_model(info):
    k = info.k
    intrinsics = (k[0], k[4], k[2], k[5])
    if (not np.isfinite(k).all() or not np.isfinite(info.d).all()
            or min(k[0], k[4]) <= 0 or not 0 <= k[2] < info.width or not 0 <= k[5] < info.height):
        raise ValueError("Invalid CameraInfo K or image dimensions")
    distortion = tuple(info.d)
    if any(distortion) and (info.distortion_model not in ("plumb_bob", "rational_polynomial")
                            or len(distortion) not in (4, 5, 8, 12, 14)):
        raise ValueError(f"Unsupported CameraInfo distortion model: {info.distortion_model}")
    return intrinsics, distortion, info.width, info.height


def markers(message, model):
    (fx, fy, cx, cy), distortion, width, height = model
    valid = [o for o in message.detected_objects if o.label in KINDS and 45 <= o.confidence <= 100
             and 0 < o.xmin < o.xmax < width and 0 < o.ymin < o.ymax < height]
    if not valid:
        return ()
    uv = np.array([[(o.xmin + o.xmax) / 2, (o.ymin + o.ymax) / 2] for o in valid])
    if any(distortion):
        k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        uv = cv2.undistortPoints(uv, k, np.asarray(distortion), P=k).reshape(-1, 2)
    return tuple(Detection(KINDS[o.label], u, v, o.confidence)
                 for o, (u, v) in zip(valid, uv) if math.isfinite(u) and math.isfinite(v))


class CompensationCalibrator(Node):
    def __init__(self, runtime, topic, vision):
        super().__init__("k1_compensation_calibrator")
        self.vision = vision
        self.runtime = runtime
        self.session = uuid.uuid4().hex
        self.status = {}
        self.lease = None
        self.target = None
        self.next_send = 0.
        self.heads = deque()
        self.pose_start_ns = 0
        self.pending = {}
        self.model = None
        self.captures = []
        self.start_ns = 0
        self.preset = ""
        self.request_id = self.response = None
        self.commands = self.create_publisher(RpcReqMsg, "/bhuman_motion/request", 10)
        self.create_subscription(RpcRespMsg, "/bhuman_motion/status", self.on_status, 10)
        self.create_subscription(RpcRespMsg, "/bhuman_motion/control_response", self.on_response, 10)
        self.create_subscription(RpcRespMsg, "/bhuman_motion/odometry", self.on_head, qos_profile_sensor_data)
        self.create_subscription(Image, topic, lambda msg: self.on_frame("image", msg), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, topic + "/camera_info",
                                 lambda msg: self.on_frame("info", msg), qos_profile_sensor_data)
        self.create_subscription(Detections, "/booster_vision/detection",
                                 lambda msg: self.on_frame("detections", msg), 10)

    def on_status(self, message):
        data = CustomHandoff.decode(message)
        if not data or data["stamp_ns"] <= self.status.get("stamp_ns", 0):
            return
        if data["runtime_id"] != self.runtime or data.get("simulation"):
            raise RuntimeError("Unexpected motion runtime; aborting calibration")
        self.status = data
        if not data.get("calibration_still"):
            self.heads.clear()

    def on_response(self, message):
        if message.uuid == self.request_id:
            data = CustomHandoff.decode(message)
            if data and data["runtime_id"] == self.runtime:
                self.response = data

    def on_head(self, message):
        data = json.loads(message.body)
        if not self.status.get("calibration_still") or data.get("runtime_id") != self.runtime:
            return
        stamp = data["stamp_ns"]
        if stamp < self.pose_start_ns or (self.heads and stamp <= self.heads[-1].stamp):
            return
        if (not data.get("head_pose_valid") or not data.get("odometry_valid")
                or data.get("kinematics_version") != 1 or not -.05 <= (time.time_ns() - stamp)*1e-9 <= .2):
            self.heads.clear()
            return
        pose = tuple(data["head_to_ground"])
        angles = tuple(q - offset for q, offset in zip(data["head_angles"], self.status["head_offsets"]))
        if (len(pose) != 7 or len(angles) != 2 or not all(map(math.isfinite, pose + angles))
                or not .99 < math.hypot(*pose[3:]) < 1.01):
            raise ValueError("Invalid B-Human head snapshot")
        if self.heads and stamp - self.heads[-1].stamp > 80_000_000:
            self.heads.clear()
        self.heads.append(Head(stamp, pose, angles))
        # Keep the sample straddling the window boundary, even at >100 Hz.
        while len(self.heads) > 1 and stamp - self.heads[1].stamp >= POSE_STABLE_NS:
            self.heads.popleft()

    def unsettled_reason(self):
        if not self.status.get("calibration_still"):
            return "motion reports stance not still"
        if not self.heads:
            return "no valid neck feedback"
        last = self.heads[-1]
        if time.time_ns() - last.stamp > 100_000_000:
            return "neck feedback older than 100 ms"
        required_ns = POSE_STABLE_NS if self.target else PREFLIGHT_STABLE_NS
        if last.stamp - self.heads[0].stamp < required_ns:
            return f"only {(last.stamp - self.heads[0].stamp)*1e-9:.2f} s of continuous feedback"
        # Require actual steady motion samples, not just elapsed wall time
        # or the commanded setpoint. q and -q describe the same orientation.
        for h in reversed(self.heads):
            if self.target:
                pitch, yaw = self.target
                if abs(h.angles[1] - pitch) > PITCH_TOLERANCE:
                    return f"pitch error {math.degrees(h.angles[1] - pitch):+.2f}° exceeds ±5°"
                if abs(h.angles[0] - yaw) > YAW_TOLERANCE:
                    return f"yaw error {math.degrees(h.angles[0] - yaw):+.2f}° exceeds ±{math.degrees(YAW_TOLERANCE):.2f}°"
            if math.dist(h.angles, last.angles) >= .012:
                return "neck joint variation >= 0.012 rad"
            if math.dist(h.pose[:3], last.pose[:3]) >= .008:
                return "neck translation variation >= 8 mm"
            if abs(sum(a*b for a, b in zip(h.pose[3:], last.pose[3:]))) <= .99995:
                return "head orientation variation >= 1.15°"
            if last.stamp - h.stamp >= required_ns:
                return None
        return "incomplete stability window"

    def stable(self):
        return self.unsettled_reason() is None

    def measured_angles(self):
        if not self.heads:
            return "no neck sample"
        yaw, pitch = self.heads[-1].angles
        return f"measured pitch={math.degrees(pitch):.2f}° yaw={math.degrees(yaw):+.2f}°"

    def on_frame(self, key, message):
        if not self.start_ns:
            return
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        if stamp < self.start_ns or not -.05 <= (time.time_ns() - stamp)*1e-9 <= .4:
            return
        # Detection and RGB forwarding run at different rates. Discard frames
        # without an exact timestamp match, irrespective of arrival order.
        if len(self.pending) >= 48 and stamp not in self.pending:
            self.pending.pop(next(iter(self.pending)))
        frame = self.pending.setdefault(stamp, {})
        frame[key] = message
        if len(frame) != 3 or not self.heads:
            return
        del self.pending[stamp]
        image, info = frame["image"], frame["info"]
        model = camera_model(info)
        if (image.width, image.height) != model[2:] or not len(image.data):
            raise ValueError("Image size/data does not match CameraInfo")
        if self.model is not None and self.model != model:
            raise ValueError("Camera calibration changed during capture")
        head = min(self.heads, key=lambda h: abs(h.stamp - stamp))
        if abs(head.stamp - stamp) > 25_000_000 or not self.stable():
            return
        self.model = model
        if self.preset:
            detections = markers(frame["detections"], model)
            if len(detections) < 2:
                return
            sample = CameraSample(stamp, self.preset, head.pose[:3], head.pose[3:], detections)
            self.captures.append((sample, head, image))
            self.start_ns = stamp + 50_000_000

    def send(self, api, body):
        ident = uuid.uuid4().hex
        if api != HEAD:
            self.request_id, self.response = ident, None
        header = dict(api_id=api, session=self.session, lease=self.lease or self.status["lease"],
                      sent_at_ns=time.time_ns())
        self.commands.publish(RpcReqMsg(uuid=ident, header=json.dumps(header), body=json.dumps(body)))

    def check_motion(self, *, preflight=False):
        s = self.status
        age_ms = (time.time_ns() - s["stamp_ns"]) / 1e6
        if (s.get("owner") != "manual" or not s.get("owns_control") or s.get("robot_mode") != 3
                or s.get("fault") or s.get("state") not in ("stand", "preparing", "sensor_hold")):
            raise RuntimeError(f"Lost B-Human manual stance: owner={s.get('owner')}, "
                               f"owns_control={s.get('owns_control')}, mode={s.get('robot_mode')}, "
                               f"state={s.get('state')}, fault={s.get('fault')}")
        if self.lease and (s["lease"] != self.lease or s["calibration_session"] != self.session):
            raise RuntimeError("Neck control released or cancelled")
        if (not -100 <= age_ms <= 400 or s["state"] != "stand" or not s.get("ready")
                or not s.get("sensor_fresh") or not s.get("mode_fresh")):
            detail = (f"B-Human status: age={age_ms:.1f} ms, state={s['state']}, ready={s.get('ready')}, "
                      f"sensor_fresh={s.get('sensor_fresh')}, mode_fresh={s.get('mode_fresh')}")
            if not preflight:
                raise RuntimeError(detail)
            return detail

    def wait(self, timeout, condition, failure, *, monitor=True, preflight=False):
        deadline = time.monotonic() + timeout
        pending_status = None
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.02)
            if monitor and self.vision.poll() is not None:
                raise RuntimeError("Vision exited early; check vision.log")
            if monitor:
                if not self.status:
                    pending_status = "no B-Human status received"
                    continue
                pending_status = self.check_motion(preflight=preflight)
                if pending_status:
                    # Before BEGIN we have no neck control. Require a new stable
                    # window and a matching image after a startup feedback gap.
                    self.heads.clear()
                    self.pending.clear()
                    self.model = None
                    continue
                if self.lease and self.target and time.monotonic() >= self.next_send:
                    pitch, yaw = self.target
                    self.send(HEAD, dict(pitch=pitch, yaw=yaw))
                    self.next_send = time.monotonic() + .08
            if condition():
                return
        if pending_status:
            failure += f"; {pending_status}"
        if self.target:
            reason = self.unsettled_reason()
            failure += f"; {self.measured_angles()}; {reason or 'neck stable'}"
        raise RuntimeError(failure)

    def capture(self):
        self.start_ns = time.time_ns()
        self.wait(35, lambda: self.model and self.stable() and self.commands.get_subscription_count(),
                  "Missing synchronized image/CameraInfo/detection, or unstable stance. Check vision.log",
                  preflight=True)
        self.start_ns = 0
        self.pending.clear()
        print(f"Camera {self.model[2]}x{self.model[3]}, fx fy cx cy = {self.model[0]}")
        self.send(BEGIN, dict(runtime_id=self.runtime))
        try:
            self.wait(2., lambda: self.response, "No calibration acknowledgement")
            if self.response["state"] != "ready":
                raise RuntimeError(self.response["detail"])
            self.wait(1., lambda: self.status["calibration_session"] == self.session,
                      "Runner did not grant neck control")
            self.lease = self.status["lease"]
            for index, (name, pitch, yaw) in enumerate(HEAD_PRESETS, 1):
                print(f"[{index}/6] {name}: pitch={math.degrees(pitch):.0f}° "
                      f"yaw={math.degrees(yaw):+.0f}°. Waiting for {POSE_STABLE_SECONDS} s of stability "
                      f"before capturing {FRAMES} frames.", flush=True)
                self.target = pitch, yaw
                self.next_send = 0.
                self.pose_start_ns = time.time_ns()
                self.heads.clear()
                self.wait(5. + POSE_STABLE_SECONDS, self.stable, f"{name}: measured neck pose did not settle")
                self.preset = name
                self.start_ns = time.time_ns()
                start = len(self.captures)
                self.wait(8., lambda: len(self.captures) - start >= FRAMES,
                          f"{name}: too few synchronized frames with field markers")
                self.start_ns = 0
                self.pending.clear()
                count = sum(len(s.detections) for s, _, _ in self.captures[start:])
                print(f"  {FRAMES} frames, {count} markers, {self.measured_angles()}")
        finally:
            self.start_ns = 0
            self.target = None
            if self.status.get("calibration_session") == self.session:
                self.send(END, {})
                self.wait(2., lambda: self.response and self.response["state"] == "done"
                          and self.status["calibration_session"] != self.session,
                          "No neck release confirmation; check motion status", monitor=False)


def save_image(path, image):
    w, h, step = image.width, image.height, image.step
    encoding = image.encoding.lower()
    rows = h + h // 2 if encoding == "nv12" else h
    data = np.frombuffer(image.data, np.uint8)
    if step < w or data.size != step * rows:
        raise ValueError("Unexpected image layout")
    pixels = data.reshape(rows, step)
    if encoding == "nv12":
        pixels = cv2.cvtColor(pixels[:, :w], cv2.COLOR_YUV2BGR_NV12)
    elif encoding in ("bgr8", "rgb8"):
        pixels = pixels[:, :w*3].reshape(h, w, 3)
        if encoding == "rgb8":
            pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    elif encoding == "mono8":
        pixels = pixels[:, :w]
    else:
        raise ValueError(f"Unsupported image format: {encoding}")
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"Failed to write {path}")


def save_samples(directory, captures, model, side):
    # Do disk I/O after release so slow storage cannot stall the neck watchdog.
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Samples: {directory}")
    with (directory / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for sample, head, image in captures:
            path = directory / f"{sample.preset}_{sample.stamp_ns}.png"
            save_image(path, image)
            row = dict(**asdict(sample), side=side, image=path.name, source_encoding=image.encoding,
                       width=image.width, height=image.height,
                       head_stamp_ns=head.stamp, head_angles=head.angles,
                       intrinsics=model[0], distortion=model[1])
            stream.write(json.dumps(row, allow_nan=False) + "\n")


@contextmanager
def vision_only(transport):
    with open("vision.log", "a") as log:
        process = subprocess.Popen(
            ["ros2", "launch", "scripts/internal/k1/k1_source.launch.py", "vision_only:=true",
             f"camera_transport:={transport}", "show_det:=false", "save_data:=false"],
            stdout=log, stderr=log, start_new_session=True)
        try:
            yield process
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=4)


def acquire(camera, directory, side, transport):
    # Use the same checked handoff as change_custom.sh. Check the extension
    # before requesting Custom on an older motion deployment.
    handoff = CustomHandoff()
    try:
        handoff.run(10., check_only=True)
        status = handoff.status
        if status.get("compensation_calibration_api") != 1 or status.get("simulation"):
            raise RuntimeError("Rebuild and deploy K1 motion with ./scripts/build_real.sh --motion-only")
        if status.get("calibration_session"):
            raise RuntimeError("Another calibration is active")
        handoff.run(20.)
        runtime = handoff.runtime_id
    finally:
        handoff.destroy_node()
    with vision_only(transport) as process:
        node = CompensationCalibrator(runtime, camera.get("forward_topic", "/booster_vision/rgb"), process)
        try:
            node.capture()
        finally:
            node.destroy_node()
    save_samples(directory, node.captures, node.model, side)
    return [sample for sample, _, _ in node.captures], node.model[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--transport", choices=("tcp", "topic"), required=True)
    args = parser.parse_args()
    config = Path(get_package_share_directory("k1_reference_vision")) / "config/vision.yaml"
    camera = yaml.safe_load(config.read_text())["camera"]
    extrin = np.array(camera["extrin"], dtype=float)
    z_m = float(camera.get("z_compensation", 0.))
    if (camera.get("pose_source") != "bhuman" or not math.isfinite(z_m)
            or extrin.shape != (4, 4) or not np.isfinite(extrin).all()
            or not np.allclose(extrin[3], [0, 0, 0, 1])
            or not np.allclose(extrin[:3, :3].T @ extrin[:3, :3], np.eye(3), atol=1e-3)
            or np.linalg.det(extrin[:3, :3]) < 0):
        raise ValueError(f"Expected B-Human head pose and valid camera extrinsics in {config}")
    directory = Path.home() / "Workspace/compensation_calibration" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    field_type = local_player().field_type
    field = FIELD_PRESETS[field_type]
    x, y, theta = robot_pose(args.side, field)
    print(f"{field_type} {args.side}: x={x:.2f} m, y={y:.2f} m, heading={math.degrees(theta):.0f} deg")
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    try:
        samples, intrinsics = acquire(camera, directory, args.side, args.transport)
    finally:
        rclpy.try_shutdown()
    result = solve_compensation(samples, args.side, extrin, intrinsics, z_m, field=field)
    print(f"Inliers: {result.inliers}/{result.observations}, viewpoints: {result.viewpoints}/6")
    print(f"Reprojection RMS: {result.residual_px:.3f} px; ground RMS: {result.residual_m:.3f} m")
    print("Absolute compensation angles (degrees):")
    print(f"pitch_compensation: {result.pitch_deg:.4f}")
    print(f"yaw_compensation: {result.yaw_deg:.4f}")
    confirm_update(Path(__file__).resolve().parents[3], result.pitch_deg, result.yaw_deg, sample_dir=directory)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.TimeoutExpired, cv2.error) as exc:
        sys.exit(f"Compensation calibration failed: {exc}")
