#!/usr/bin/env python3
"""Exercise the real runner against a fake K1 on loopback/domain 219.

Requires generated brain, booster_interface and booster_msgs Python messages.
No hardware connection: both ROS and the SDK runner are restricted to loopback.
Usage: python3 test_runtime_loopback.py RUNNER CONFIG MODEL_DIR
This verifies command/state integration, not robot dynamics or stability.
"""
import fcntl
import json
import math
import os
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
import yaml

os.environ["ROS_DOMAIN_ID"] = "219"
os.environ["ROS_LOCALHOST_ONLY"] = "1"
os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from brain.msg import Kick
from booster_interface.msg import LowCmd, LowState, MotorState, RemoteControllerState
from booster_msgs.msg import RpcReqMsg, RpcRespMsg


class FakeK1(Node):
    def __init__(self):
        super().__init__("bhuman_loopback_fake_k1")
        sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.mode = 1
        self.mode_changes = 0
        self.reject_custom = False
        self.defer_custom = 0.
        self.apply_custom_at = None
        self.withhold_status_until = 0.
        self.primed_before_custom = False
        self.hold_frames_in_custom = 0
        self.mode_responses_enabled = True
        self.drop_mode_responses = 0
        self.mode_replies = 0
        self.state = {}
        self.odometry = [0.0, 0.0, 0.0]
        self.snapshot = {}
        self.heartbeat = False
        self.session = str(uuid.uuid4())
        self.sensor_enabled = True
        self.ball_enabled = True
        self.atomic_ball = False
        self.power = 3.0
        self.strong = False
        self.velocity = (0.0, 0.0, 0.0)
        self.velocity_enabled = True
        self.ball_position = (0.5, 0.05)
        self.ball_velocity = (0.0, 0.0)
        self.motor_frames = 0
        self.last_motor_command = None
        self.q = [0.0] * 22
        for j in (10, 16):
            self.q[j], self.q[j + 3], self.q[j + 4] = -0.2, 0.4, -0.25
        self.remote_pub = self.create_publisher(RemoteControllerState, "/remote_controller_state", 10)
        self.low_pub = self.create_publisher(LowState, "/low_state", sensor_qos)
        self.response_pub = self.create_publisher(RpcRespMsg, "/LocoApiTopicResp", 10)
        self.heartbeat_pub = self.create_publisher(RpcReqMsg, "/bhuman_motion/heartbeat", 32)
        self.hb_seq = self.hb_game = self.hb_recovery = 0
        self.hb_key = None
        self.hb_game_allowed = self.hb_recovery_allowed = False
        self.command_pub = self.create_publisher(RpcReqMsg, "/bhuman_motion/request", 10)
        self.kick_pub = self.create_publisher(Kick, "/kick_ball", 10)
        self.aux_pub = self.create_publisher(RpcReqMsg, "/bhuman_motion/ball_observation", 10)
        self.create_subscription(RpcReqMsg, "/LocoApiTopicReq", self.rpc, sensor_qos)
        self.create_subscription(LowCmd, "/joint_ctrl", self.motors, sensor_qos)
        self.create_subscription(RpcRespMsg, "/bhuman_motion/status", self.status, 10)
        self.create_subscription(RpcRespMsg, "/bhuman_motion/odometry", self.stamped_odometry, sensor_qos)
        self.create_timer(0.002, self.sensors)
        self.create_timer(0.05, self.ball)
        self.create_timer(0.1, self.refresh)

    def rpc(self, request):
        api = json.loads(request.header)["api_id"]
        body = {}
        status = 0
        if self.apply_custom_at is not None and time.monotonic() >= self.apply_custom_at:
            self.mode = 3
            self.apply_custom_at = None
            self.withhold_status_until = time.monotonic() + 1.05
        if api == 2000:
            self.mode_changes += 1
            requested = json.loads(request.body)["mode"]
            if requested == 3 and self.reject_custom:
                status = -1
            elif requested == 3 and self.defer_custom:
                self.primed_before_custom = self.is_pose_hold()
                self.apply_custom_at = time.monotonic() + self.defer_custom
                return  # server applies after the client's 1 s RPC deadline
            else:
                self.mode = requested
        elif api == 2017:
            if self.drop_mode_responses:
                self.drop_mode_responses -= 1
                return
            if not self.mode_responses_enabled:
                return
            self.mode_replies += 1
            body = {"mode": self.mode}
        elif api == 2018:
            if self.mode == 3 and time.monotonic() < self.withhold_status_until:
                return
            body = {'current_mode': self.mode,
                    'current_body_control': {0: 1, 1: 2, 2: 3, 3: 6}.get(self.mode, 0),
                    'current_actions': []}
        self.response_pub.publish(RpcRespMsg(
            uuid=request.uuid, header=json.dumps({'status': status}), body=json.dumps(body)))

    def status(self, message):
        self.state = json.loads(message.body)

    def stamped_odometry(self, message):
        data = json.loads(message.body)
        assert data['protocol'] == 1 and 0 < data['stamp_ns'] <= time.time_ns()
        assert data['kinematics_version'] == 1 and len(data['head_to_ground']) == 7
        self.snapshot = data
        self.odometry = data['pose']

    def motors(self, message):
        assert message.cmd_type == 1 and len(message.motor_cmd) == 22
        self.motor_frames += 1
        self.last_motor_command = [(m.q, m.kp, m.kd, m.tau) for m in message.motor_cmd]
        if self.mode == 3:
            if time.monotonic() < self.withhold_status_until and self.is_pose_hold():
                self.hold_frames_in_custom += 1
            self.q = [motor.q for motor in message.motor_cmd]

    def is_pose_hold(self):
        return self.last_motor_command and all(
            abs(target - q) < 1e-6 and kp > 0. and tau == 0.
            for (target, kp, _, tau), q in zip(self.last_motor_command, self.q))

    def sensors(self):
        if self.sensor_enabled:
            frame = LowState()
            frame.motor_state_serial = [MotorState(q=q) for q in self.q]
            frame.motor_state_parallel = [MotorState(q=q) for q in self.q]
            self.low_pub.publish(frame)

    def send(self, api, body, request_id=None):
        request_id = request_id or str(uuid.uuid4())
        channel = self.command_pub
        if api == 0:
            channel = self.heartbeat_pub
            body = dict(body)
            key = (self.session, self.state.get('lease', ''))
            if key != self.hb_key:
                self.hb_key = key
                self.hb_game = self.hb_recovery = 0
                self.hb_game_allowed = self.hb_recovery_allowed = False
            ctx = body.get('penalty_reentry', {})
            game = ctx.get('allowed', False) and not ctx.get('penalized', False)
            recovery = body.get('recovery_allowed', False)
            self.hb_game += int(self.hb_game_allowed and not game)
            self.hb_recovery += int(self.hb_recovery_allowed and not recovery)
            self.hb_game_allowed, self.hb_recovery_allowed = game, recovery
            self.hb_seq = body.setdefault('heartbeat_seq', self.hb_seq + 1)
            body.update(game_revocations=self.hb_game, recovery_revocations=self.hb_recovery)
        channel.publish(RpcReqMsg(uuid=request_id,
            header=json.dumps({"api_id": api, "sent_at_ns": time.time_ns(), "session": self.session, "lease": self.state.get("lease", "")}), body=json.dumps(body)))
        return request_id

    def handoff_script(self, *, check_only=False, expected=0):
        script = Path(__file__).resolve().parents[3] / 'scripts/internal/change_custom.py'
        # Use the real script's 10 s budget for DDS discovery and preparation;
        # overloaded hardware may need more than the previous test-only 4 s.
        command = [sys.executable, str(script), '--timeout', '10']
        if check_only:
            command.append('--check')
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            self.wait_for(lambda: process.poll() is not None, timeout=14.0)
            output = process.communicate(timeout=1)[0]
            assert process.returncode == expected, output + "\nRunner status: " + json.dumps(self.state)
            print(output.strip())
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=2)

    def remote(self, **values):
        self.remote_pub.publish(RemoteControllerState(**values))
        self.pump(0.15)

    def press(self, button):
        self.remote(lt=True, **{button: True})
        self.remote()

    def refresh(self):
        if self.heartbeat:
            self.send(0, {})
        if self.velocity_enabled:
            self.send(2001, dict(zip(("vx", "vy", "vyaw"), self.velocity)))

    def ball(self):
        if self.ball_enabled:
            stamp = time.time_ns()
            kick = Kick(x=self.ball_position[0], y=self.ball_position[1], dir=0.3, power=self.power)
            kick.header.stamp.sec = stamp // 1000000000
            kick.header.stamp.nanosec = stamp % 1000000000
            if not self.atomic_ball:
                self.kick_pub.publish(kick)
            snapshot = {"kick_snapshot": [*self.ball_position, .3, self.power, 4., .5],
                        "pass_token": 24} if self.atomic_ball else {}
            self.aux_pub.publish(RpcReqMsg(header="{}", body=json.dumps({
                "protocol": 2, "runtime_id": self.state.get('runtime_id', ''),
                "estimate_stamp_ns": stamp, "valid_until_ns": stamp + 600000000, "reference_odometry": self.odometry,
                "lease": self.state.get("lease", ""), "session": self.session, "stamp_ns": stamp, "real_ball_age_ms": 0.0,
                "vx": self.ball_velocity[0], "vy": self.ball_velocity[1],
                "kick_units": "m/s", "kick_strong": self.strong, **snapshot})))

    def wait_for(self, predicate, timeout=4.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.002)
            if predicate():
                return
        raise AssertionError(f"state timeout: {self.state}, robot_mode={self.mode}")

    def pump(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.002)

    def exit_to_walk(self, velocity):
        # Ensure an old ordinary velocity has been buffered during VisualKick.
        self.velocity = (0.7, -0.2, 0.3)
        self.pump(0.2)
        self.velocity_enabled = False
        request_id = self.send(2038, {"start": False})
        self.wait_for(lambda: self.state.get('visual_command_id') == request_id and
                      self.state.get('ready') and not self.state.get('visual_active') and
                      self.state.get('policy') == 'walk', timeout=0.6)
        assert self.state['state'] == 'walk', 'normal exit must not require stopping/standing'
        assert self.state['command_velocity'] == [0.0, 0.0, 0.0], 'exit reused pre-exit velocity'
        self.velocity = velocity
        self.velocity_enabled = True
        self.wait_for(lambda: all(abs(a-b) < 1e-5 for a, b in
                      zip(self.state['command_velocity'], velocity)), timeout=0.6)
        assert self.state['ready'] and self.state['state'] == 'walk' and not self.state['fault']
        self.velocity_enabled = False
        self.send(2038, {"start": False}, request_id=request_id)
        self.pump(0.15)
        assert all(abs(a-b) < 1e-5 for a, b in zip(self.state['command_velocity'], velocity)), \
            'retransmitted exit erased a newer walking command'
        self.velocity_enabled = True
        return request_id


def pause_fake_runner(node, runner):
    # This runner is launched by this test with domain 219/interface lo. Never
    # signal the deployed service. Pause at its regular sleep, outside inference.
    wchan = Path(f'/proc/{runner.pid}/task/{runner.pid}/wchan')
    node.wait_for(lambda: wchan.read_text().strip() == 'hrtimer_nanosleep')
    os.kill(runner.pid, signal.SIGSTOP)
    try:
        node.pump(0.12)
    finally:
        os.kill(runner.pid, signal.SIGCONT)


def main():
    rclpy.init()
    node = FakeK1()
    log = tempfile.TemporaryFile(mode="w+")
    gap_directory = tempfile.TemporaryDirectory(prefix="bhuman-gap-loopback-")
    gap_log = Path(gap_directory.name) / "sensor_gaps.jsonl"
    loop_log = Path(gap_directory.name) / "motion_loop_gaps.jsonl"
    runner = subprocess.Popen([sys.argv[1], "--config", sys.argv[2], "--models", sys.argv[3],
                               "--actuate", "--interface", "lo", "--domain", "219", "--sensor-gap-log", str(gap_log), "--loop-gap-log", str(loop_log)], stdout=log, stderr=log)
    try:
        node.wait_for(lambda: node.state.get("state") == "disabled")
        assert node.motor_frames == 0, "service startup must not command joints"
        node.remote()
        node.remote(ly=-0.55, lx=-0.55, rx=0.55)
        node.press('x')
        node.pump(0.3)
        assert node.mode == 1 and node.motor_frames == 0, 'joystick/buttons must not arm'
        node.handoff_script(check_only=True, expected=1)
        node.handoff_script(expected=1)  # no transition out of Prepare or damping
        assert node.mode_changes == 0
        node.mode = 2  # operator has stood still in factory Walk
        node.wait_for(lambda: node.state.get('takeover_ready'))
        node.wait_for(lambda: node.snapshot.get('head_pose_valid'))
        assert not node.snapshot['odometry_valid'], 'factory Walk geometry must not claim active BHuman odometry'
        assert not node.snapshot['feet_valid'], 'factory Walk must not provide contact evidence'
        assert node.motor_frames == 0, 'publishing head kinematics must not actuate'
        node.handoff_script(check_only=True)
        assert node.mode_changes == 0 and node.motor_frames == 0
        # A request based on a previous service instance must not arm the new one.
        node.send(3000, {'runtime_id': 'previous-runtime'})
        node.pump(0.2)
        assert node.mode == 2 and node.motor_frames == 0
        node.reject_custom = True
        node.handoff_script(expected=1)
        node.wait_for(lambda: not node.state.get('owns_control'))
        assert node.mode == 2 and node.mode_changes == 1, 'a rejected switch must leave factory Walk in control'
        node.reject_custom = False
        node.mode_changes = 0
        node.defer_custom = 4.25
        node.send(3000, {'runtime_id': node.state['runtime_id']})
        node.wait_for(lambda: node.mode_changes == 1)
        node.sensor_enabled = False
        node.wait_for(lambda: node.state.get('fault') == 'custom_handoff_stance_lost')
        node.sensor_enabled = True
        node.wait_for(lambda: node.mode == 0 and not node.state.get('owns_control'), timeout=7.)
        assert node.mode_changes == 2
        node.mode = 2
        node.wait_for(lambda: node.state.get('takeover_ready'))
        print('Startup rollback: kept tracking a timed-out request, then rolled back the late Custom switch.')
        node.mode_changes = 0
        node.hold_frames_in_custom = 0
        node.defer_custom = 1.22
        node.handoff_script()
        node.defer_custom = 0.
        node.wait_for(lambda: node.state.get('ready') and node.state.get('state') == 'stand')
        assert node.mode == 3 and node.mode_changes == 1
        assert node.primed_before_custom and node.hold_frames_in_custom >= 20
        print('Startup handoff: measured pose streamed before the switch and during delayed Custom confirmation.')
        node.handoff_script()  # repeated invocation is idempotent
        assert node.mode_changes == 1 and node.state['owner'] == 'manual'
        # Drop one GetMode reply only: the SDK waits 1 s, while LowState and
        # the main loop continue normally. A 600 ms mode watchdog failed here.
        assert abs(node.state['mode_timeout_ms'] - 2000.) < 0.1
        replies_before = node.mode_replies
        node.drop_mode_responses = 1
        node.wait_for(lambda: node.drop_mode_responses == 0)
        node.wait_for(lambda: node.state.get('mode_age_ms', 0.) >= 800.)
        assert not node.state['fault'] and node.state['ready'] and node.mode == 3
        node.wait_for(lambda: node.mode_replies > replies_before and
                      node.state.get('mode_age_ms', 3000.) < 300.)
        assert not node.state['fault'] and node.mode_changes == 1
        print('Mode feedback: one lost GetMode reply recovered without damping.')
        # The first new stick input after script readiness is immediately usable.
        node.remote(ly=-0.55, lx=-0.55, rx=0.55)
        node.wait_for(lambda: node.state.get("ready") and node.state.get("state") == "walk")
        node.pump(0.8)  # event-only remote: holding a stick needs no message heartbeat
        assert node.state["owner"] == "manual" and node.state["state"] == "walk"
        command = node.state["command_velocity"]
        assert command[0] > 0 and command[1] > 0 and command[2] < 0, command
        with open('/tmp/robocup_bhuman_deploy.lock', 'a') as gate:
            try:
                fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise AssertionError("deployment gate allowed an active motion replacement")
        # One writer disappears while another remains: do not hold the last speed.
        spare = node.create_publisher(RemoteControllerState, '/remote_controller_state', 10)
        node.wait_for(lambda: node.state.get('remote_publishers', 0) == 2)
        node.destroy_publisher(node.remote_pub)
        node.wait_for(lambda: node.state.get('remote_publishers') == 1 and node.state.get('state') == 'stand')
        node.remote_pub = spare
        node.remote()
        node.remote(ly=-0.55)
        node.wait_for(lambda: node.state.get('state') == 'walk')
        node.heartbeat = True
        node.send(2000, {"mode": 3})
        node.send(2038, {"start": True})
        node.pump(0.4)
        assert node.state["owner"] == "manual" and not node.state["visual_active"]
        node.remote(event=0x606)  # physical controller removal
        node.wait_for(lambda: node.state.get("state") == "stand")
        node.remote(ly=-0.5)  # no jump on reconnect with a held stick
        assert node.state["state"] == "stand"
        node.remote()
        node.press('a')
        node.wait_for(lambda: node.state.get("owner") == "localization")
        localization_lease = node.state['lease']
        node.press('a')
        node.wait_for(lambda: node.state.get('lease') != localization_lease)
        node.velocity = (0.4, 0.0, 0.0)
        node.pump(0.4)
        assert node.state["state"] == "stand", "localization must not accept strategy body velocity"
        node.press('b')
        node.wait_for(lambda: node.state.get("owner") == "strategy" and node.state.get("ready"))
        node.handoff_script(expected=1)  # does not steal a strategy session
        current_lease = node.state['lease']
        node.command_pub.publish(RpcReqMsg(uuid=str(uuid.uuid4()), header=json.dumps({
            'api_id': 2000, 'sent_at_ns': time.time_ns(), 'session': node.session,
            'lease': localization_lease}), body='{"mode":0}'))
        node.pump(0.2)
        assert not node.state['fault'] and node.state['lease'] == current_lease
        node.velocity = (0.2, -0.1, 0.3)
        node.wait_for(lambda: node.state.get("state") == "walk")
        node.velocity = (0.0, 0.0, 0.0)
        request_id = node.send(2038, {"start": True})
        node.wait_for(lambda: node.state.get("state") == "pass" and node.state.get("visual_command_id") == request_id)
        node.power = 3.4
        node.strong = True
        node.wait_for(lambda: node.state.get("state") == "shoot")
        node.exit_to_walk((0.4, -0.2, 0.3))
        node.pump(0.4)
        assert not node.state["visual_active"], "Kick stream restarted a cancelled session"
        # Reproduce the incident's far-ball approach, where normal deceleration
        # from 2 m/s would exceed the old 2.5 s brain confirmation deadline.
        node.ball_position = (5.0, 0.0)
        node.pump(0.1)
        node.send(2038, {"start": True})
        node.wait_for(lambda: node.state.get('state') == 'approach')
        node.ball_velocity = (0.0, 0.5)
        node.wait_for(lambda: node.state.get('approach_valid') and node.state.get('approach_ball', [0,0])[1] > .2)
        assert 1.0 <= node.state['approach_horizon_s'] <= 2.0
        assert node.state['kick_input_ball'] is None, 'approach waypoint must not be a kick input'
        assert node.snapshot['head_pose_valid'] and node.snapshot['odometry_valid']
        assert node.snapshot['feet_valid'], 'active motion must provide capture-time foot geometry'
        left_x, left_y, right_x, right_y = node.snapshot['feet']
        assert all(math.isfinite(v) for v in (left_x, left_y, right_x, right_y))
        assert left_y - right_y > .06, 'left and right foot centres must use the robot frame'
        node.ball_velocity = (0.0, 0.0)
        node.pump(2.2)
        old_exit_id = node.exit_to_walk((1.2, 0.4, -0.6))
        node.velocity = (0.0, 0.0, 0.0)
        node.wait_for(lambda: node.state.get('state') == 'stand')
        node.ball_position = (0.5, 0.05)
        node.pump(0.1)
        node.send(2038, {"start": True})
        node.wait_for(lambda: node.state.get("state") == "shoot")
        node.send(2038, {"start": False}, request_id=old_exit_id)
        node.pump(0.15)
        assert node.state['visual_active'], 'old exit retry cancelled a newer visual session'
        # Independent stale-ball stop at full approach speed can legitimately
        # outlast 2.5 s, but the cancellation ACK must be available immediately.
        node.ball_position = (5.0, 0.0)
        node.wait_for(lambda: node.state.get('state') == 'approach' and
                      node.state.get('internal_velocity', [0])[0] >= 1.99)
        node.ball_enabled = False
        node.wait_for(lambda: node.state.get('state') == 'stopping')
        assert node.state['stop_reason'] == 'ball_timeout'
        request_id = node.send(2038, {"start": False})
        node.wait_for(lambda: node.state.get('visual_command_id') == request_id and
                      not node.state['visual_active'], timeout=0.6)
        assert node.state['state'] == 'stopping', 'normal exit cancelled an existing stale-ball stop'
        assert not node.state['ready'] and not node.state['visual_command_error']
        node.wait_for(lambda: node.state.get('stop_elapsed_ms', 0) >= 2550, timeout=3.0)
        assert node.state['state'] == 'stopping' and not node.state['fault'] and node.mode == 3
        node.wait_for(lambda: node.state.get("state") == "stand")
        node.velocity = (0.2, 0.0, 0.0)
        node.wait_for(lambda: node.state.get("state") == "walk")
        request_id = node.send(2038, {"start": True}) # no fresh ball
        node.wait_for(lambda: node.state.get('visual_command_id') == request_id and
                      bool(node.state.get('visual_command_error')))
        assert node.state['state'] == 'walk' and not node.state['stopping'], \
            'rejecting a new kick must not stop ordinary walking'
        node.heartbeat = False
        node.wait_for(lambda: node.state.get("state") == "stand")
        assert node.state["owner"] == "manual"
        node.heartbeat = True
        old_session = node.session
        node.session = str(uuid.uuid4())
        node.pump(0.6)
        assert node.state["owner"] == "manual", "a restarted brain stole control"
        node.press('b')
        node.wait_for(lambda: node.state.get("owner_session") == node.session)
        current_session = node.session
        node.session = old_session
        node.send(2000, {"mode": 0})
        node.send(2038, {"start": True})
        node.session = current_session
        node.pump(0.2)
        assert not node.state["fault"] and not node.state["visual_active"], "old session controlled motion"
        node.atomic_ball = True
        node.ball_enabled = True
        node.ball_position, node.ball_velocity = (.5,.05), (0.,0.)
        node.power, node.strong = 3., False
        node.wait_for(lambda: 0 <= node.state.get("ball_transport_age_ms", -1) < 160)
        command_id = node.send(2038, {"start": True, "walk_to_ball": True})
        node.wait_for(lambda: node.state.get("visual_command_id")==command_id and
                      node.state.get("pass_token")==24 and node.state.get("kick_started_ns",0)>0 and
                      node.state.get("kick_request_stamp_ns",0)>0)
        node.exit_to_walk((0.,0.,0.))
        node.atomic_ball = False
        node.press('x')
        node.wait_for(lambda: node.state.get("owner") == "manual" and node.state.get("state") == "stand")
        node.remote(ly=-0.5)
        node.wait_for(lambda: node.state.get("state") == "walk")
        node.remote()
        node.wait_for(lambda: node.state.get('state') == 'stand')
        # Delayed control tick: no damping with the new switch disabled. Count
        # completed intervals, preserve wall labels and monotonic durations.
        initial_changes = node.mode_changes
        for _ in range(2):
            initial_count = node.state['control_loop_gap_count']
            pause_fake_runner(node, runner)
            node.wait_for(lambda: node.state.get('control_loop_gap_count', 0) > initial_count)
            node.wait_for(lambda: node.state.get('ready'))
            assert node.mode == 3 and node.mode_changes == initial_changes and not node.state['fault']
            assert not node.state['control_deadline_damping']
        node.pump(0.2)
        loop_records = [json.loads(line) for line in loop_log.read_text().splitlines()]
        intervals = [r for r in loop_records if r['event'] == 'control_loop_gap' and r['controlling']]
        assert len(intervals) >= 2
        for record in intervals[-2:]:
            assert record['gap_ms'] >= 100 and record['over_threshold_ms'] >= 50
            assert record['time_ns'] > record['last_update_ns']
            assert not record['control_deadline_damping'] and record['log_dropped'] == 0
        assert not node.state['control_loop_log_failed']
        # Diagnosis mode: a complete sensor blackout holds the last output and logs
        # one episode, without a ChangeMode or fresh-state readiness claim.
        node.remote()
        node.wait_for(lambda: node.state.get('state') == 'stand')
        node.pump(0.2)
        initial_count = node.state['sensor_gap_count']
        initial_changes = node.mode_changes
        node.sensor_enabled = False
        node.wait_for(lambda: node.state.get('state') == 'sensor_hold')
        held_command = node.last_motor_command
        frames_before = node.motor_frames
        node.pump(1.2)
        assert node.mode == 3 and node.mode_changes == initial_changes and not node.state['fault']
        assert not node.state['ready'] and not node.state['sensor_timeout_damping']
        assert node.motor_frames > frames_before and node.last_motor_command == held_command
        assert node.state['sensor_gap_count'] == initial_count + 1
        node.sensor_enabled = True
        node.wait_for(lambda: node.state.get('ready') and node.state.get('state') == 'stand')
        node.pump(0.2)
        records = [json.loads(line) for line in gap_log.read_text().splitlines()]
        episode = [r for r in records if r.get('count') == initial_count + 1]
        assert [r['event'] for r in episode].count('start') == 1
        assert any(r['event'] == 'ongoing' for r in episode)
        recovered = [r for r in episode if r['event'] == 'recovered']
        threshold_ms = yaml.safe_load(Path(sys.argv[2]).read_text())['timing']['sensor_timeout'] * 1000
        assert len(recovered) == 1 and recovered[0]['gap_ms'] >= 1200
        assert abs(recovered[0]['threshold_ms'] - threshold_ms) < .01
        assert recovered[0]['over_threshold_ms'] >= 1200 - threshold_ms - .01
        assert recovered[0]['controlling_at_start'] and recovered[0]['log_dropped'] == 0
        assert not node.state['sensor_gap_log_failed']
        # A second interval must be a distinct event, not another tick of episode one.
        node.sensor_enabled = False
        node.wait_for(lambda: node.state.get('sensor_hold'))
        node.pump(0.12)
        node.sensor_enabled = True
        node.wait_for(lambda: node.state.get('ready'))
        assert node.state['sensor_gap_count'] == initial_count + 2
        # Sustained missing mode replies must still trigger the 2 s protection.
        node.mode_responses_enabled = False
        node.wait_for(lambda: node.state.get('mode_age_ms', 0.) >= 1200.)
        assert not node.state['fault'] and node.state['ready'] and node.mode == 3
        node.wait_for(lambda: node.state.get('fault') == 'robot_mode_timeout')
        assert 2000. <= node.state['mode_age_ms'] < 2600., node.state
        assert node.state['sensor_fresh'], 'this case must isolate mode feedback loss'
        node.wait_for(lambda: node.mode == 0)
        node.mode_responses_enabled = True
        node.wait_for(lambda: node.state.get('mode_age_ms', 3000.) < 300.)
        print('Mode feedback: sustained loss triggered damping after 2 s.')
        node.mode = 2  # fake operator restores Walk; no physical robot involved
        node.wait_for(lambda: node.state.get('takeover_ready'))
        node.handoff_script()
        changes_before_external_switch = node.mode_changes
        node.mode = 1 # operator hands control back to another mode
        node.wait_for(lambda: node.state.get("fault") == "custom_mode_lost", timeout=0.7)
        node.pump(0.3)
        node.remote(ly=-0.5)
        node.pump(0.3)
        assert node.mode == 1 and node.mode_changes == changes_before_external_switch, "runner overwrote operator mode"
        assert node.motor_frames > 100
        # Restoring the configuration switch must restore the original damping action.
        runner.terminate()
        node.wait_for(lambda: runner.poll() is not None)
        strict = yaml.safe_load(Path(sys.argv[2]).read_text())
        strict['timing']['sensor_timeout_damping'] = True
        strict['timing']['control_deadline_damping'] = True
        strict_path = Path(gap_directory.name) / 'strict.yaml'
        strict_path.write_text(yaml.safe_dump(strict))
        node.state = {}
        node.mode = 2
        node.velocity = (0.0, 0.0, 0.0)
        runner = subprocess.Popen([sys.argv[1], '--config', str(strict_path), '--models', sys.argv[3],
            '--ball-physics', str(Path(sys.argv[2]).with_name('ball_physics.yaml')),
                                   '--actuate', '--interface', 'lo', '--domain', '219',
                                   '--sensor-gap-log', str(gap_log), '--loop-gap-log', str(loop_log)], stdout=log, stderr=log)
        node.wait_for(lambda: node.state.get('takeover_ready'))
        node.handoff_script()
        assert node.state['sensor_timeout_damping']
        node.sensor_enabled = False
        node.wait_for(lambda: node.state.get('fault') == 'low_state_timeout' and node.mode == 0)
        node.sensor_enabled = True
        node.pump(0.3)
        runner.terminate()
        node.wait_for(lambda: runner.poll() is not None)
        # Isolate the loop watchdog: a process pause can also delay sensor callbacks.
        strict['timing']['sensor_timeout_damping'] = False
        strict_path.write_text(yaml.safe_dump(strict))
        node.state = {}
        node.mode = 2
        runner = subprocess.Popen([sys.argv[1], '--config', str(strict_path), '--models', sys.argv[3],
            '--ball-physics', str(Path(sys.argv[2]).with_name('ball_physics.yaml')),
                                   '--actuate', '--interface', 'lo', '--domain', '219',
                                   '--sensor-gap-log', str(gap_log), '--loop-gap-log', str(loop_log)],
                                  stdout=log, stderr=log)
        node.wait_for(lambda: node.state.get('takeover_ready'))
        node.handoff_script()
        assert node.state['control_deadline_damping']
        pause_fake_runner(node, runner)
        node.wait_for(lambda: node.state.get('fault') == 'control_deadline_missed' and node.mode == 0)
        print("Runner loopback passed: explicit Walk-to-Custom script/check/idempotence, no joystick auto-arm, standalone manual axes, disconnect/reconnect, deployment lock, localization, strategy/session arbitration, <5 pass, =5 shoot, immediate visual exit to walking, idempotent exit retry, rejected start preserves walking, independent stale-ball stop >2.5s with immediate exit ACK, sensor-gap hold/log/recovery, loop timeout log-only and restored damping, timeout stop, manual return and external mode handoff")
    except Exception:
        log.seek(0)
        print(log.read()[-5000:], file=sys.stderr)
        raise
    finally:
        runner.terminate()
        deadline = time.monotonic() + 5.0
        while runner.poll() is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.01)
        if runner.poll() is None:
            runner.kill() # fake loopback process only; never used by deployment scripts
        runner.wait()
        log.close()
        gap_directory.cleanup()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
