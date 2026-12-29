"""Low priority Rerun writer. Only the child process imports the recording SDK."""

from datetime import datetime
from importlib import metadata, util
import json
import math
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import sys
import time
from uuid import uuid4

from .perception.brain.reference_perception.physics import BALL_RADIUS, field_details


def _sdk():
    sdk = metadata.distribution("rerun-sdk")
    if sdk.version != "0.20.1":
        raise ValueError(f"Expected rerun-sdk==0.20.1, found {sdk.version}")
    if util.find_spec("rerun") is None:
        sys.path.append(str(sdk.locate_file("rerun_sdk")))
    import rerun as rr
    return rr


def _layout(camera):
    import rerun.blueprint as bp
    field = bp.Spatial2DView(origin="/field", name="Field")
    top = bp.Horizontal(field, bp.Spatial2DView(origin="/camera", name="Left camera")) if camera else field
    charts = bp.Tabs(*(bp.TimeSeriesView(origin="/metrics/" + key, name=name)
                       for key, name in (("ball", "Ball"), ("motion", "Motion"), ("timing", "Timing"),
                                         ("head", "Head"))))
    return bp.Vertical(top, bp.Horizontal(charts, bp.TextLogView(name="Match events")), row_shares=[2, 1])


def _map(rr, dimensions):
    length, width, radius, penalty, gl, gw, pl, pw = dimensions
    x, y = length / 2, width / 2
    lines = [[(-x, -y), (x, -y), (x, y), (-x, y), (-x, -y)], [(0, -y), (0, y)],
             [(radius*math.cos(i*math.tau/64), radius*math.sin(i*math.tau/64)) for i in range(65)]]
    for side in (-1, 1):
        for depth, w in ((gl, gw), (pl, pw)):
            edge, inside = side*x, side*(x-depth)
            lines.append([(edge, -w/2), (inside, -w/2), (inside, w/2), (edge, w/2)])
    radius = field_details(length, width).line_width / 2
    return {"field/map/lines": rr.LineStrips2D(lines, radii=radius, colors=[255, 255, 255]),
            "field/map/marks": rr.Points2D([(penalty-x, 0), (x-penalty, 0)], radii=.06, colors=[255, 255, 255])}


def _field(rr, scene):
    """Group same-type shapes instead of producing one Arrow chunk per obstacle or path vertex."""
    data = {}
    for key, path, color in (("robot", "robot/0", [0, 255, 0]), ("target", "motion_target/10", [255, 125, 0])):
        if scene[key]:
            x, y, yaw = scene[key]
            dx, dy = .35*math.cos(yaw), -.35*math.sin(yaw)
            data[path] = rr.Arrows2D(origins=[[x-dx, -y-dy]], vectors=[[dx, dy]], radii=.05, colors=color)
    if scene["ball"]:
        x, y, ex, ey, vx, vy, seen = scene["ball"]
        data["ball/1"] = rr.Points2D([(x, -y)], radii=BALL_RADIUS, colors=[255, 255, 0 if seen else 255])
        data["ball/2"] = rr.Points2D([(ex, -ey)], radii=.06, colors=[255, 255, 0, 140])
        if math.hypot(vx, vy) > .08:
            data["ball/trajectory"] = rr.LineStrips2D([[(x, -y), (ex, -ey)]], radii=.015, colors=[255, 210, 60])
    for key, path, color in (("waypoint", "motion_waypoint/12", [255, 0, 255]),
                             ("team_ball", "team_ball/3", [0, 190, 255])):
        if scene[key]:
            x, y = scene[key][:2]
            data[path] = rr.Points2D([(x, -y)], radii=.08, colors=color)
    for key, path in (("path", "motion_path"), ("search", "search_points")):
        points = [(x, -y) for x, y in scene[key]]
        if points:
            data[path + "/points"] = rr.Points2D(points, radii=.05, colors=[0, 230, 245])
        if len(points) > 1:
            data[path + "/line"] = rr.LineStrips2D([points], radii=.02, colors=[0, 230, 245])
    positions = {}
    if scene["robot"]:
        positions[scene["player"]] = scene["robot"][:2]
    for pid, x, y, available, bx, by, valid in scene["mates"]:
        if available:
            positions[pid] = (x, y)
            data[f"teammates/{pid}"] = rr.Points2D([(x, -y)], radii=.11, colors=[25, 135, 255])
        if valid:
            data[f"teammate_balls/{pid}"] = rr.Points2D([(bx, -by)], radii=.05, colors=[255, 125, 0])
    for pid, (x, y) in positions.items():
        role = scene["roles"].get(str(pid), "")
        data[f"team_roles/{pid}"] = rr.Points2D([(x, -y)], radii=.02, labels=[f"P{pid} {role}"])
    if scene["obstacles"]:
        data["obstacles"] = rr.Points2D([(x, -y) for x, y, _ in scene["obstacles"]],
                                        radii=[max(.05, o[2]) for o in scene["obstacles"]], colors=[255, 50, 50, 95])
    points, labels, colors = [], [], []
    for x, y, track_id, side, keeper, color in scene.get("jerseys", ()):
        name = ("unknown", "own", "opponent")[side]
        role = "" if keeper is None else " GK" if keeper else " field"
        points.append((x, -y))
        labels.append(f"#{track_id} {name}{role} {color}".rstrip())
        colors.append(([155, 155, 155], [25, 135, 255], [255, 80, 40])[side])
    if points:
        data["jerseys"] = rr.Points2D(points, radii=.09, colors=colors, labels=labels)
    if scene["marks"]:
        data["observed_marks"] = rr.Points2D([(x, -y) for x, y, _ in scene["marks"]], radii=.045,
                                             labels=[str(m[2]) for m in scene["marks"]])
    return {"field/" + k: v for k, v in data.items()}


def _session(options):
    base = Path(options["log_dir"]).expanduser()
    if not base.is_absolute():
        raise ValueError("rerunLog.log_dir must be an absolute path")
    base.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_P{options['player']}_T{options['team']}"
    for i in range(1000):
        directory = base / (stem if not i else f"{stem}_{i:02}")
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            continue
    raise FileExistsError(stem)


def _text(rr, values, level="INFO"):
    return rr.TextLog("  ".join(f"{key}={v}" for key, v in values.items()), level=level)


class Recorder:
    def __init__(self, rr, options):
        self.rr, self.options = rr, options
        self.streams = {}
        self.visible = set()
        self.dimensions = None
        self.static = {}
        self.states = {}
        self.name = f"PySoccer/T{options['team']}-P{options['player']}"
        if options["robot"]:
            self.name += "/" + options["robot"]
        self.layout = _layout(options["image_hz"] > 0)
        if options.get("enable_tcp"):
            try:
                address = options["server_ip"].strip()
                if not address:
                    raise ValueError("Set rerunLog.server_ip")
                stream = rr.new_recording(self.name, recording_id=uuid4())
                rr.connect_tcp(address, recording=stream, default_blueprint=self.layout, flush_timeout_sec=.5)
                self.streams["TCP"] = stream
                print(f"Rerun TCP destination {address}, player {self.name}")
            except Exception as exc:
                print(f"Could not enable Rerun TCP: {exc}", file=sys.stderr)
        if options.get("enable_file"):
            try:
                self.directory = _session(options)
                self._rotate()
            except Exception as exc:
                self._disable("file", exc)

    def _check_space(self):
        if shutil.disk_usage(self.directory).free < 1024**3:
            raise OSError("Less than 1 GiB of free disk space")
        self.space_check = time.monotonic() + 5

    def _rotate(self):
        self._check_space()
        previous = self.streams.pop("file", None)
        if previous:
            previous.disconnect()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.directory / (stamp + ".rrd")
        if path.exists():
            path = self.directory / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".rrd")
        stream = self.rr.new_recording(self.name, recording_id=uuid4())
        self.rr.save(path, recording=stream, default_blueprint=self.layout)
        self.streams["file"] = stream
        self.deadline = time.monotonic() + (60 * self.options["max_log_file_mins"] or math.inf)
        print(f"Rerun recording: {path}")

    def _disable(self, key, exc=None):
        if exc:
            print(f"Rerun {key} output disabled: {exc}", file=sys.stderr)
        stream = self.streams.pop(key, None)
        if stream:
            try:
                stream.disconnect()
            except Exception as error:
                print(f"Could not close Rerun: {error}", file=sys.stderr)

    def write(self, stamp, rows, static=None):
        if "file" in self.streams:
            try:
                if time.monotonic() >= self.deadline:
                    self._rotate()
                    stream = self.streams["file"]
                    stream.set_time_seconds("time", stamp)
                    for path, shape in self.static.items():
                        stream.log(path, shape, static=True)
                    for key, values in self.states.items():
                        stream.log("state/" + key, _text(self.rr, values))
                elif time.monotonic() >= self.space_check:
                    self._check_space()
            except Exception as exc:
                self._disable("file", exc)
        for key, stream in list(self.streams.items()):
            try:
                stream.set_time_seconds("time", stamp)
                for path, shape in (static or {}).items():
                    stream.log(path, shape, static=True)
                for path, shape in rows.items():
                    stream.log(path, shape)
            except Exception as exc:
                self._disable(key, exc)

    def receive(self, packet):
        rr, rows, static = self.rr, {}, {}
        if "scene" in packet:
            scene = packet["scene"]
            if scene["field"] and self.dimensions != scene["field"]:
                self.dimensions = scene["field"]
                static = _map(rr, self.dimensions)
            rows = _field(rr, scene)
            visible = set(rows)
            rows.update({p: rr.Clear.flat() for p in self.visible - visible})
            self.visible = visible
        for key, values in packet.get("events", {}).items():
            fault = values.get("fault") or values.get("error") or values.get("recovery_error")
            rows["event/" + key] = _text(rr, values, "ERROR" if fault else "INFO")
        if "debug" in packet:
            rows["debug/ball"] = _text(rr, packet["debug"])
        if "world" in packet:
            rows["debug/world"] = _text(rr, packet["world"])
        if "metrics" in packet:
            for key, value in packet["metrics"].items():
                rows["metrics/" + key] = rr.Scalar(value)
        self.write(packet["time"], rows, static)
        self.static.update(static)
        self.states.update(packet.get("events", {}))

    def close(self):
        for key in list(self.streams):
            self._disable(key)


def _stamp(msg):
    t = msg.header.stamp
    return t.sec * 1_000_000_000 + t.nanosec


def _jpeg(msg):
    import cv2
    import numpy as np

    w, h, encoding = msg.width, msg.height, msg.encoding.lower()
    stride = msg.step or (w if encoding == "nv12" else 3*w)
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if encoding == "nv12":
        rows = raw.reshape(h*3//2, stride)[:, :w]
        bgr = cv2.cvtColor(rows, cv2.COLOR_YUV2BGR_NV12)
    elif encoding in ("bgr8", "rgb8"):
        bgr = raw.reshape(h, stride)[:, :3*w].reshape(h, w, 3)
        if encoding == "rgb8":
            bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError(f"Unknown camera image encoding: {encoding}")
    ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return jpg.tobytes()


class Camera:
    """Join the forwarded image to detections by exposure, never by arrival order."""

    def __init__(self, recorder):
        import cv2
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import Image
        from vision_interface.msg import Detections

        cv2.setNumThreads(1)
        self.recorder = recorder
        self.period = 1 / recorder.options["image_hz"]
        self.next_image = 0.
        self.detections = {}
        self.pending = None
        self.rclpy = rclpy
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("soccer_rerun_camera", enable_rosout=False,
                                      start_parameter_services=False)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.node.create_subscription(Image, "/booster_vision/rgb", self.image, qos)
        self.node.create_subscription(Detections, "/booster_vision/detection", self.detect, qos)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)

    def image(self, msg):
        now = time.monotonic()
        if now >= self.next_image and self.pending is None and _stamp(msg) > 0:
            self.pending = msg
            self.expiry = now + .15
            self.next_image = now + self.period

    def detect(self, msg):
        self.detections[_stamp(msg)] = msg
        if len(self.detections) > 16:
            del self.detections[next(iter(self.detections))]

    def poll(self):
        for _ in range(2):
            self.executor.spin_once(timeout_sec=0.)
        if self.pending is None:
            return
        stamp = _stamp(self.pending)
        found = self.detections.pop(stamp, None)
        if found is None and time.monotonic() < self.expiry:
            return
        msg, self.pending = self.pending, None
        rr = self.recorder.rr
        boxes = [o for o in found.detected_objects if o.xmax > o.xmin and o.ymax > o.ymin] if found else []
        rows = {"camera/image": rr.EncodedImage(contents=_jpeg(msg), media_type="image/jpeg"),
                "camera/boxes": rr.Boxes2D(
                    mins=[(o.xmin, o.ymin) for o in boxes],
                    sizes=[(o.xmax-o.xmin, o.ymax-o.ymin) for o in boxes],
                    colors=[[255, 225, 0] if o.label == "Ball" else [0, 220, 255] for o in boxes],
                    labels=[f"Robot {o.color or '?'} {o.confidence:.0f}" if o.label == "Opponent"
                            else f"{o.label} {o.confidence:.0f}" for o in boxes]) if boxes else rr.Clear.flat()}
        self.recorder.write(stamp / 1e9, rows)

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()
        self.rclpy.try_shutdown()


def run(channel, options):
    # systemd stops the whole match scope. Finish queued events and disconnect
    # the file sink even when SIGINT arrives before the player's socket EOF.
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    recorder = Recorder(_sdk(), options)
    camera = None
    try:
        if recorder.streams and options["image_hz"] > 0:
            try:
                camera = Camera(recorder)
            except Exception as exc:
                print(f"Could not enable Rerun images: {exc}", file=sys.stderr)
        while recorder.streams:
            if select.select([channel], [], [], .01 if camera else .2)[0]:
                # Amortize camera callbacks across queued events, without
                # letting a burst starve the camera or delaying an idle tick.
                for _ in range(4):
                    try:
                        data = channel.recv(65536, socket.MSG_DONTWAIT)
                    except BlockingIOError:
                        break
                    if not data:
                        return
                    recorder.receive(json.loads(data))
            elif stopping:
                break
            if camera:
                try:
                    camera.poll()
                except Exception as exc:
                    print(f"Rerun images disabled: {exc}", file=sys.stderr)
                    camera.close()
                    camera = None
    finally:
        recorder.close()
        if camera:
            camera.close()


if __name__ == "__main__":
    os.nice(10)
    try:
        with socket.socket(fileno=0) as channel:
            run(channel, json.loads(sys.argv[1]))
    except Exception as exc:
        print(f"Rerun startup or recording failed: {exc}", file=sys.stderr)
        sys.exit(1)
