"""Bridge the K1 Pro pitch to five isolated instances of the original C++ Brain."""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy
from game_controller_interface.msg import GameControlData
from geometry_msgs.msg import Pose2D, PoseStamped
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray
from vision_interface.msg import DetectedObject, Detections
import yaml

from protocol import (ROSTERS, VisionBall, game_message, is_opening_ready,
                      missing_initial, parameters, remaps, decode_vision, studio_shirts)


# Take only the latest pose and detection snapshots.
# Keep the referee, motion commands and acknowledgements reliable.
PITCH_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
TICK_PERIOD = 1 / 30.


def stamp_us(msg):
    return msg.header.stamp.sec * 1_000_000 + msg.header.stamp.nanosec // 1000


def planar_pose(msg):
    p, q = msg.pose.position, msg.pose.orientation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
    pose = [p.x, p.y, yaw]
    return pose if all(map(math.isfinite, pose)) else None


class Player:
    def __init__(self, node, name):
        self.name = name
        self.generation = 0
        self.permit_until = 0.
        self.playing = False
        self.node = node
        self.shirts = {}
        self.vision_stamp = 0
        self.vision = node.create_publisher(Detections, f"/k1_demo/{name}/booster_vision/detection", 1)
        self.away = node.team_id == 2
        self.ball = VisionBall()
        self.reset_us = -1
        self.pose = None
        self.field_velocity = None
        self.pose_at = 0.
        self.frame = -1
        prefix = f"/k1_demo/{name}/bhuman_motion/"
        self.pitch = node.create_publisher(String, prefix + "pitch", 1)
        node.create_subscription(Pose2D, f"/team{node.team_id}/{name}/soccer/sim/ground_truth/robot_pose",
                                 self.update_pose, PITCH_QOS)

        vision = f"/{name}/soccer/sim/vision/"
        node.create_subscription(PoseStamped, vision + "robot_pose_stamped", self.update_observer, PITCH_QOS)
        node.create_subscription(Detection2DArray, vision + "detections", self.on_detections, PITCH_QOS)

    def reset(self, frame=-1):
        self.reset_us = frame
        self.ball = VisionBall()
        self.generation += 1
        self.frame = -1
        self.pose = None
        self.field_velocity = None
        self.permit_until = 0.

    def update_observer(self, msg):
        frame, pose = stamp_us(msg), planar_pose(msg)
        if msg.header.frame_id != "world" or pose is None or frame < self.reset_us:
            return
        # Studio's vision pose is in world coordinates. Only that pose needs
        # mirroring for the away side, never the robot-relative detection.
        x, y, yaw = pose
        self.ball.set_observer(frame, (-x, -y, yaw + math.pi) if self.away else pose)

    def on_detections(self, msg):
        frame = stamp_us(msg)
        if (frame < self.reset_us or frame <= self.ball.frame or
                msg.header.frame_id not in ("base_footprint", f"{self.name}/base_footprint")):
            return
        now = time.time_ns()
        relative, objects = decode_vision(msg, self.shirts, DetectedObject)
        self.ball.observe(frame, relative, now)
        # Brain timestamps obstacles in wall time. Keep pose alignment checks
        # local to these objects so a delayed team pose cannot block ball intake.
        if not self.shirts or not self.fresh(time.monotonic(), self.node.sim_us) or frame > self.node.sim_us + 85_000:
            return
        age = max(0, (self.node.sim_us - frame) * 1000)
        stamp = max(self.vision_stamp + 1, now - age)
        if age > 300_000_000 or stamp > now:
            return
        out = Detections()
        out.header.frame_id = msg.header.frame_id
        out.header.stamp.sec, out.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
        out.detected_objects = objects
        self.vision.publish(out)
        self.vision_stamp = stamp

    def update_pose(self, msg):
        # Pose2D is already team-relative. Its receipt clock is an estimate,
        # not a physics capture timestamp.
        frame = self.node.sim_us
        if frame < 0:
            return
        pose = [msg.x, msg.y, msg.theta]
        if not all(map(math.isfinite, pose)):
            self.reset(frame)
            return
        x, y, _ = pose
        if self.pose and math.hypot(x - self.pose[0], y - self.pose[1]) > .8:
            self.reset(frame)
        if frame != self.frame:
            self.field_velocity = None
            dt = (frame - self.frame) * 1e-6
            if self.pose and .01 < dt < .2:
                v = [(x - self.pose[0]) / dt, (y - self.pose[1]) / dt]
                if math.hypot(*v) <= 3.5:
                    self.field_velocity = v
        self.pose = pose
        if self.frame != frame:
            self.pose_at = time.monotonic()
        self.frame = frame

    def fresh(self, now, clock_us):
        return self.pose is not None and now - self.pose_at < .5 and clock_us - self.frame < 500_000

    def publish(self, ns, now, clock_us):
        pose = self.pose if self.fresh(now, clock_us) else None
        allowed = pose is not None and now < self.permit_until
        data = {"stamp_ns": ns, "generation": self.generation,
                "allowed": allowed, "playing": allowed and self.playing,
                "simulation_field_pose": pose,
                "away": self.away, "pose_us": self.frame, "field_velocity": self.field_velocity if pose else None,
                "simulation_ball_model": self.ball.model(pose, ns, clock_us) if pose else None}
        self.pitch.publish(String(data=json.dumps(data, allow_nan=False)))


class Team(Node):
    def __init__(self, team_id=1):
        super().__init__("k1_demo_studio")
        self.team_id = team_id
        self.sim_us = -1
        self.create_subscription(Clock, "/clock", self.on_clock, PITCH_QOS)
        self.players = [Player(self, name) for name in ROSTERS[team_id]]
        self.game = None
        self.pending_ready = None
        self.clock_us = -1
        self.referee = self.create_publisher(GameControlData, "/k1_demo/game_controller", 1)
        self.create_subscription(String, "/soccer/game_controller", self.on_game, 1)
        self.create_timer(TICK_PERIOD, self.tick)

    def on_clock(self, msg):
        frame = msg.clock.sec * 1_000_000 + msg.clock.nanosec // 1000
        if frame < self.sim_us:
            self.rewind()
        self.sim_us = frame

    def rewind(self):
        self.clock_us = -1
        self.pending_ready = None
        for player in self.players:
            player.reset()

    def on_game(self, msg):
        try:
            game = game_message(json.loads(msg.data))
        except (ValueError, TypeError, AssertionError, KeyError) as error:
            self.pending_ready = None
            for player in self.players:
                player.permit_until = 0.
            self.get_logger().error(f"Invalid Studio referee packet: {error}", throttle_duration_sec=5.)
            return
        now = time.monotonic()
        initial = missing_initial(self.game, game)
        if initial is not None:
            # Brain keeps only one referee sample. Let it consume INITIAL
            # before forwarding READY, even when Studio sends no second packet.
            self._publish_game(initial, now)
            self.pending_ready = (now, game)
            return
        if self.pending_ready and now - self.pending_ready[0] < TICK_PERIOD and is_opening_ready(game):
            self.pending_ready = (self.pending_ready[0], game)
            return
        # STOP, a change of state or a different restart supersedes any pending kickoff.
        self.pending_ready = None
        self._publish_game(game, now)

    def _publish_game(self, game, received):
        if self.game is None or (game.state, game.stopped, game.first_half) != (self.game.state, self.game.stopped, self.game.first_half):
            print(f"[K1] referee state={game.state} stopped={game.stopped} first_half={game.first_half}")
        own = next(t for t in game.teams if t.team_number == self.team_id)
        shirts = studio_shirts(game, self.team_id)
        revoked = []
        for player, info in zip(self.players, own.players):
            player.shirts = shirts
            if self.game and game.first_half != self.game.first_half:
                player.reset(player.frame)
            allowed = game.state in (1, 3) and not game.stopped and game.game_phase != 3 and info.penalty == 0
            if not allowed and player.permit_until:
                revoked.append(player)
            player.permit_until = received + 1. if allowed else 0.
            player.playing = game.state == 3
        if revoked:
            # Start braking at the next inference, without waiting for the
            # next 30 Hz timer or a separate MOVE cancellation from Brain.
            ns, now = time.time_ns(), time.monotonic()
            frame = self._pitch_clock()
            for player in revoked:
                player.publish(ns, now, frame)
        self.game = game
        self.referee.publish(game)

    def _pitch_clock(self):
        # Team radio uses a common simulation clock even when nobody sees a ball.
        self.clock_us = max(self.clock_us, self.sim_us, *(p.ball.frame for p in self.players))
        return self.clock_us

    def tick(self):
        now = time.monotonic()
        if self.pending_ready and now - self.pending_ready[0] >= TICK_PERIOD:
            received, game = self.pending_ready
            self.pending_ready = None
            self._publish_game(game, received)
        ns = time.time_ns()
        frame = self._pitch_clock()
        for player in self.players:
            player.publish(ns, now, frame)


def run(root, tmp):
    side = os.environ.get("SOCCER_TEAM_ID")
    if (side not in ("1", "2") or os.environ.get("SOCCER_MATCH_FORMAT") != "5v5"
            or tuple(os.environ.get("SOCCER_ROBOT_NAMES", "").split(",")) != ROSTERS[int(side)]):
        raise RuntimeError("K1 Demo requires the ordered home or away roster on Studio's K1 Pro 5v5 pitch")
    team_id = int(side)
    share = root / "install/share/brain"
    base = yaml.safe_load((share / "config/config.yaml").read_text())
    binary = root / "install/lib/brain/brain_node"
    motion = root / "install/lib/bhuman_motion/bs_motion"
    motion_share = root / "install/share/bhuman_motion"
    env = dict(os.environ, K1_STUDIO_STATE_DIR=str(tmp))
    rclpy.init(args=[])
    team = Team(team_id)
    children = {}
    try:
        for i, player in enumerate(team.players, 1):
            name = player.name
            path = tmp / f"{name}.yaml"
            path.write_text(yaml.safe_dump(parameters(base, root, i, team_id), sort_keys=False))
            args = [str(binary), "--ros-args", "--params-file", str(path), *remaps(name)]
            children[f"{name} bs_motion"] = subprocess.Popen([str(motion), name, str(motion_share)], env=env)
            children[f"{name} brain_node"] = subprocess.Popen(args, cwd=share / "behavior_trees")

        def check_children():
            for name, child in children.items():
                if child.poll() is not None and rclpy.ok():
                    raise RuntimeError(f"{name} exited with code {child.returncode}")

        team.create_timer(.5, check_children)
        rclpy.spin(team)
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    finally:
        deadline = time.monotonic() + 1.5
        for child in children.values():
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
        for child in children.values():
            try:
                child.wait(timeout=max(0., deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        team.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir="/tmp/booster_agent", prefix="k1demo-") as folder:
        run(Path(sys.argv[1]).resolve(), Path(folder))
