#!/usr/bin/env python3
"""Custom get-up integration on virtual K1 only, DDS loopback/domain 219.

Usage: python3 test_recovery_loopback.py RUNNER CONFIG MODEL_DIR
The fixture injects posture feedback; it does not simulate get-up dynamics.
"""
import json
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from test_runtime_loopback import FakeK1, rclpy, RpcReqMsg
from booster_interface.msg import LowState, MotorState


class RecoveryK1(FakeK1):
    def __init__(self):
        super().__init__()
        self.mode = 2
        self.pitch = 0.0
        self.yaw = 0.0
        self.factory_getups = 0
        self.torque_frames = 0
        self.heartbeat = True
        self.ball_enabled = False
        self.recovery_allowed = True
        self.keep_pose = False
        self.stand_q = self.q.copy()

    def rpc(self, request):
        if json.loads(request.header)['api_id'] in (2008, 2025):
            self.factory_getups += 1
        super().rpc(request)

    def motors(self, message):
        q = self.q
        super().motors(message)
        if self.keep_pose:
            self.q = q
        if any(m.kp == 0. and abs(m.tau) > 1e-4 for m in message.motor_cmd[2:]):
            self.torque_frames += 1

    def sensors(self):
        if self.sensor_enabled:
            frame = LowState()
            frame.imu_state.rpy[1] = self.pitch
            frame.imu_state.rpy[2] = self.yaw
            frame.motor_state_serial = [MotorState(q=q) for q in self.q]
            frame.motor_state_parallel = [MotorState(q=q) for q in self.q]
            self.low_pub.publish(frame)

    def refresh(self):
        if self.heartbeat:
            self.send(0, {'recovery_allowed': self.recovery_allowed})
        if self.velocity_enabled:
            self.send(2001, dict(zip(('vx', 'vy', 'vyaw'), self.velocity)))

    def arm_strategy(self):
        self.pitch, self.mode = 0., 2
        self.q = self.stand_q.copy()
        self.heartbeat = self.recovery_allowed = True
        self.handoff_script()
        self.remote()
        self.press('b')
        self.wait_for(lambda: self.state.get('owner') == 'strategy' and self.state.get('ready'))

    def fall(self):
        self.keep_pose = True
        self.pitch = 1.57
        self.wait_for(lambda: self.state.get('recovery_phase') == 'fallen')
        assert self.mode == 3 and self.state['owner'] == 'strategy'
        self.velocity_enabled = False
        self.send(2008, {'max_attempts': 2})
        self.wait_for(lambda: self.state.get('recovery_phase') == 'waiting_still')


def main():
    rclpy.init()
    node = RecoveryK1()
    with tempfile.TemporaryDirectory(prefix='k1-recovery-loopback-') as directory:
        log = tempfile.TemporaryFile(mode='w+')
        runner = subprocess.Popen([sys.argv[1], '--config', sys.argv[2], '--models', sys.argv[3],
            '--actuate', '--interface', 'lo', '--domain', '219',
            '--sensor-gap-log', str(Path(directory)/'sensors.jsonl'),
            '--loop-gap-log', str(Path(directory)/'loop.jsonl')], stdout=log, stderr=log)
        try:
            node.wait_for(lambda: node.state.get('takeover_ready'))
            node.arm_strategy()
            node.velocity = (.4, 0., 0.)
            node.wait_for(lambda: node.state.get('state') == 'walk')
            before_lease, before_changes = node.state['lease'], node.mode_changes
            node.fall()
            recovery_lease = node.state['lease']
            node.heartbeat = False
            node.pump(2.5)  # wait elapsed; no permission to start even if still
            assert node.state['owner'] == 'strategy' and node.state['recovery_paused']
            assert node.mode == 3 and node.torque_frames == 0 and not node.state['fault']
            real_session = node.session
            node.session = str(uuid.uuid4())
            node.send(0, {'recovery_allowed': True})
            node.session = real_session
            node.heartbeat_pub.publish(RpcReqMsg(uuid=str(uuid.uuid4()), header=json.dumps({
                'api_id': 0, 'sent_at_ns': time.time_ns(), 'session': real_session,
                'lease': 'expired-lease'}), body=json.dumps({"heartbeat_seq": node.hb_seq+1, "recovery_allowed": True,
                    "game_revocations": 0, "recovery_revocations": 0})))
            node.pump(.1)
            assert node.state['recovery_paused'] and node.torque_frames == 0
            node.send(0, {'recovery_allowed': True})
            node.pump(.2)
            assert node.state['recovery_paused'] and node.state['lease'] == recovery_lease
            node.heartbeat = True
            node.wait_for(lambda: node.state.get('get_up_motion') == 'fast' and node.torque_frames > 0)
            node.send(2008, {'max_attempts': 2})
            assert node.state['recovery_attempts'] == 1 and not node.state['ready']
            assert not node.snapshot['head_pose_valid'] and not node.snapshot['odometry_valid']
            node.pitch, node.yaw = 0., 1.57
            node.q = node.stand_q.copy()
            node.wait_for(lambda: node.state.get('recovery_phase') == 'settling')
            assert not node.state['ready']
            node.wait_for(lambda: node.state.get('ready') and node.state.get('recovery_phase') == 'idle')
            node.wait_for(lambda: node.snapshot.get('odometry_valid') and
                          node.snapshot['stamp_ns'] >= node.state['recovery_completed_stamp_ns'])
            assert abs(node.odometry[2]-1.57) < .01, node.odometry
            assert abs(node.state['recovery_yaw_delta']-1.57) < .01
            assert node.mode == 3 and node.mode_changes == before_changes and node.factory_getups == 0
            assert node.state['owner'] == 'strategy' and node.state['lease'] not in (before_lease, recovery_lease)
            assert node.state['command_velocity'] == [0., 0., 0.] and not node.state['visual_active']
            node.keep_pose = False
            node.velocity_enabled = True
            node.wait_for(lambda: node.state.get('state') == 'walk')
            print('Passed: stable permission, joint torque and uninterrupted Custom through fresh strategy resume.')

            node.fall()
            node.wait_for(lambda: node.state.get('recovery_phase') == 'break_up', timeout=7.)
            node.wait_for(lambda: node.state.get('get_up_motion') == 'align', timeout=5.)
            node.wait_for(lambda: node.state.get('get_up_motion') == 'timed')
            assert node.state['recovery_attempts'] == 2 and node.mode == 3 and node.mode_changes == before_changes
            # Simulate the operator selecting Stand while the timed motion runs.
            node.mode = 1
            node.wait_for(lambda: node.state.get('fault') == 'recovery_external_mode')
            assert not node.state['owns_control'] and node.mode_changes == before_changes
            frames = node.motor_frames
            node.pump(.3)
            assert not node.state['ready'] and node.motor_frames == frames
            print('Passed: fast failure falls back to the timed model and respects an external mode change.')

            node.arm_strategy()
            node.fall()
            node.wait_for(lambda: node.state.get('get_up_motion') == 'fast')
            node.press('x')
            node.wait_for(lambda: node.state.get('fault') == 'recovery_cancelled_by_operator' and node.mode == 0)
            node.wait_for(lambda: not node.state.get('owns_control'))
            assert node.factory_getups == 0 and node.state['owner'] == 'manual'
            print('Passed: LT+X stops active get-up and requests damping.')
        except Exception:
            log.seek(0)
            print(log.read()[-10000:], file=sys.stderr)
            raise
        finally:
            runner.terminate()
            try:
                node.wait_for(lambda: runner.poll() is not None, timeout=5.)
            finally:
                if runner.poll() is None:
                    runner.kill()
                runner.wait()
                log.close()
                node.destroy_node()
                rclpy.shutdown()


if __name__ == '__main__':
    main()
