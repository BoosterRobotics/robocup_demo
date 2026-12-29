"""Exercise camera calibration, detection and scanline output against a loopback X5 on Orin."""
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import tempfile
import time

os.environ.update(ROS_DOMAIN_ID='218', ROS_LOCALHOST_ONLY='1')
import rclpy
from booster_msgs.msg import RpcRespMsg
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo
from vision_interface.msg import Detections, LineSegments
import yaml


def stamp_ns(msg):
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def check_field_lines(node, peer, width, height, intrinsics):
    # NV12 green turf with six rows of white paint. With a level neck, the
    # calibrated ground distance follows directly from the stripe's centre row.
    y = bytearray([100]) * (width * height)
    uv = bytearray([90, 75]) * (width * height // 4)
    y[318 * width:324 * width] = bytes([230]) * (6 * width)
    uv[159 * width:162 * width] = bytes([128]) * (3 * width)
    pixels = y + uv
    poses = node.create_publisher(RpcRespMsg, '/bhuman_motion/odometry', qos_profile_sensor_data)
    lines, detections = {}, set()
    node.create_subscription(LineSegments, '/booster_vision/line_segments',
                             lambda msg: lines.update({stamp_ns(msg): msg}), qos_profile_sensor_data)
    node.create_subscription(Detections, '/booster_vision/detection',
                             lambda msg: detections.add(stamp_ns(msg)), qos_profile_sensor_data)

    def send_frame(with_pose):
        stamp = time.time_ns()
        if with_pose:
            poses.publish(RpcRespMsg(body=json.dumps({
                'protocol': 1, 'kinematics_version': 1, 'head_pose_valid': True, 'runtime_id': 'test',
                'stamp_ns': stamp, 'head_to_ground': [0, 0, .79, 0, 0, 0, 1]})))
            time.sleep(.01)  # Allow the separate ROS pose callback to run before TCP reception.
        peer.sendall(struct.pack('<IBIQHHI', 0xC0FFEE42, 0, 1, stamp, width, height, len(pixels)) + pixels)
        deadline = time.monotonic() + .5
        while time.monotonic() < deadline and (stamp not in lines or stamp not in detections):
            rclpy.spin_once(node, timeout_sec=.01)
        return stamp

    deadline = time.monotonic() + 5.
    while time.monotonic() < deadline:
        stamp = send_frame(True)
        if stamp in detections and stamp in lines and lines[stamp].coordinates:
            break
    else:
        raise AssertionError('no matching detection and field line messages with a fresh pose')
    msg = lines[stamp]
    assert len(msg.coordinates) == len(msg.coordinates_uv) == 4
    fx, fy, cx, cy = intrinsics
    distance = (.79 + .092770) * fy / (320.5 - cy)
    for i in (0, 2):
        x, y = msg.coordinates[i:i + 2]
        u, v = msg.coordinates_uv[i:i + 2]
        assert 0 <= u < width and abs(v - 320.5) < 1.
        assert abs(x - (.060100 + distance)) < .02
        assert abs(y - (.035100 - (u - cx) * distance / fx)) < .02
    assert abs(msg.coordinates[1] - msg.coordinates[3]) > 1.

    time.sleep(.08)  # Pose is outside the 40 ms projection window.
    stamp = send_frame(False)
    assert stamp in lines and not lines[stamp].coordinates and not lines[stamp].coordinates_uv
    assert stamp in detections, 'the detection worker must continue without a matched pose'


def run_case(valid_header):
    width, height = 544, 448
    rect = (201.5, 202.5, 270., 220.)
    header = bytearray(490)
    struct.pack_into('<HH4d', header, 318, width, height, *rect)
    calibration = struct.pack('<II', 0xCA11B42E, len(header)) + header
    pixels = bytes(width * height * 3 // 2)
    node = rclpy.create_node('test_left_rectified_intrinsics')
    samples = []
    node.create_subscription(CameraInfo, '/booster_vision/rgb/camera_info', samples.append, qos_profile_sensor_data)
    cfg = Path('src/vision/config/vision.yaml')
    with socket.socket() as server, tempfile.TemporaryDirectory() as tmp:
        server.bind(('127.0.0.1', 0))
        server.listen()
        server.settimeout(40)
        override = Path(tmp) / 'camera.yaml'
        override.write_text(yaml.safe_dump({
            'camera': {'transport': 'tcp', 'pose_source': 'bhuman', 'tcp': {
                'host': '127.0.0.1', 'port': server.getsockname()[1]}},
            'segmentation_model': {'enabled': False, 'model_path': str(Path(tmp) / 'missing.engine')}}))
        log = Path(tmp) / 'vision.log'
        with log.open('w') as out:
            proc = subprocess.Popen(['install/vision/lib/vision/vision_node', str(cfg), str(override),
                                     '--ros-args', '-p', 'save_data:=false'], stdout=out, stderr=out)
        try:
            with server.accept()[0] as peer:
                if valid_header:
                    peer.sendall(calibration)
                    until = time.monotonic() + .7  # before any image or timestamp
                    while 'using received TCP left rectified' not in log.read_text() and time.monotonic() < until:
                        time.sleep(.01)
                    assert 'using received TCP left rectified' in log.read_text()
                start = time.monotonic()
                late = False
                while time.monotonic() - start < 9.:
                    age = time.monotonic() - start
                    if not valid_header and age > 5.5 and not late:
                        assert samples, 'valid headerless images must reach CameraInfo after timeout'
                        peer.sendall(calibration)  # must not silently switch a running projection
                        late = True
                        samples.clear()
                    peer.sendall(struct.pack('<IBIQHHI', 0xC0FFEE42, 0, 1, time.time_ns(), width, height, len(pixels)) + pixels)
                    rclpy.spin_once(node, timeout_sec=.03)
                    if samples and (valid_header or late):
                        break
                    if not valid_header and age < 4.8:
                        assert not samples, 'used YAML before startup deadline'
                    time.sleep(.02)
                assert samples and (valid_header or late)
                k = samples[-1].k
                y = yaml.safe_load(cfg.read_text())['camera']['intrin']
                expected = rect if valid_header else tuple(y[key] for key in ('fx', 'fy', 'cx', 'cy'))
                assert all(math.isclose(x, v, abs_tol=2e-5) for x, v in zip((k[0], k[4], k[2], k[5]), expected))
                logs = log.read_text()
                assert ('no valid TCP left rectified calibration received within 5.000 s' in logs) != valid_header
                assert 'field_lines=bhuman_scanlines' in logs
                check_field_lines(node, peer, width, height, expected)
                print('TCP startup:', 'header before first image' if valid_header else '5 s YAML fallback, late header ignored',
                      'CameraInfo fx/fy/cx/cy:', k[0], k[4], k[2], k[5], flush=True)
        except BaseException:
            print(log.read_text()[-5000:], flush=True)
            raise
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            node.destroy_node()


if __name__ == '__main__':
    rclpy.init()
    try:
        run_case(True)
        run_case(False)
    finally:
        rclpy.shutdown()
