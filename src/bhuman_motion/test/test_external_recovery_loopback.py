#!/usr/bin/env python3
"""Actual runner and stop.sh against a fake K1; only loopback/DDS domain 219.

Usage: test_external_recovery_loopback.py RUNNER CONFIG MODEL_DIR [--allow-fake-sensor-jitter]
The injected sensor poses test ownership and RPC timing, not physical dynamics.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import yaml

from test_recovery_loopback import RecoveryK1
from test_runtime_loopback import rclpy, RpcRespMsg

ROOT = Path(__file__).resolve().parents[3]


class ExternalK1(RecoveryK1):
    def __init__(self, runtime):
        super().__init__()
        self.keep_pose = True
        self.velocity_enabled = False
        self.runtime = runtime
        self.seq = 0
        self.walk_body = 3
        self.custom_delay = 0.
        self.when_custom = None
        self.custom_confirmed = False
        self.stiff_before_confirmation = 0
        self.pending_walk_hold = None
        self.drop_custom_status = 0
        self.status_drops = 0
        self.damping_frames = 0
        self.localized = False
        self.stopplay = False
        self.penalized = False
        self.frozen_gc_stamp = None
        self.mode_history = []
        self.enable()

    def enable(self):
        self.token = uuid.uuid4().hex
        (self.runtime / 'strategy.run').write_text(self.token + '\n')

    def refresh(self):
        self.seq += 1
        if self.heartbeat:
            self.send(0, {'recovery_allowed': not (self.stopplay or self.penalized), 'heartbeat_seq': self.seq,
                          'strategy_run': self.token, 'getup_attempts': 2, 'penalty_reentry': {
                              'runtime_id': self.state.get('runtime_id', ''),
                              'context_lease': self.state.get('lease', ''),
                              'gc_stamp_ns': self.frozen_gc_stamp or time.time_ns(),
                              'penalized': self.penalized, 'stop_play': self.stopplay, 'allowed': not self.stopplay, 'localized': self.localized}})
        if self.velocity_enabled:
            self.send(2001, {'vx': .4, 'vy': 0., 'vyaw': 0.})

    def rpc(self, request):
        api = json.loads(request.header)['api_id']
        if api == 2000:
            desired = json.loads(request.body)['mode']
            self.mode_history.append(desired)
            if desired == 3 and self.custom_delay:
                self.pending_walk_hold = self.q.copy() if self.mode == 2 else None
                if self.pending_walk_hold is not None:
                    assert self.is_pose_hold(), 'Walk switch sent before priming the measured pose'
                self.mode_changes += 1
                assert self.when_custom is None
                self.when_custom = time.monotonic() + self.custom_delay
                self.custom_confirmed = False
                self.response_pub.publish(RpcRespMsg(uuid=request.uuid, header='{"status":0}', body='{}'))
                return
        elif api in (2017, 2018):
            if self.when_custom is not None and time.monotonic() >= self.when_custom:
                self.mode = 3
                if api == 2018 and time.monotonic() >= self.when_custom + .15:
                    self.when_custom = None
                    self.custom_confirmed = True
            if api == 2018:
                if self.mode == 3 and self.drop_custom_status:
                    self.drop_custom_status -= 1
                    self.status_drops += 1
                    return
                body = {0: 1, 1: 2, 2: self.walk_body, 3: 6 if self.custom_confirmed else 1}[self.mode]
                self.response_pub.publish(RpcRespMsg(uuid=request.uuid, header='{"status":0}', body=json.dumps({
                    'current_mode': self.mode, 'current_body_control': body, 'current_actions': []})))
                return
        super().rpc(request)
        if api == 2000 and self.mode == 3:
            self.custom_confirmed = True

    def motors(self, message):
        super().motors(message)
        if all(m.kp == m.tau == 0. for m in message.motor_cmd):
            self.damping_frames += 1
        if self.when_custom is not None and self.mode == 3 and not self.custom_confirmed:
            if (any(m.kp or m.tau for m in message.motor_cmd) and
                (self.pending_walk_hold is None or any(
                    abs(m.q - q) > 1e-6 or m.tau for m, q in zip(message.motor_cmd, self.pending_walk_hold)))):
                self.stiff_before_confirmation += 1

    def arm_strategy(self):
        self.custom_delay = 0.
        super().arm_strategy()
        self.wait_for(lambda: self.state.get('external_recovery_authorized'))


def main():
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] != '--allow-fake-sensor-jitter'):
        raise SystemExit(__doc__)
    rclpy.init()
    with tempfile.TemporaryDirectory(prefix='k1-external-loopback-') as directory:
        workspace = Path(directory) / 'workspace'
        workspace.mkdir()
        scripts = workspace / 'scripts'
        scripts.mkdir()
        for name in ('manage_demo.py', 'stop.sh'):
            shutil.copy2(ROOT / 'scripts' / name, scripts / name)
        runtime = workspace / '.runtime'
        runtime.mkdir()
        config = Path(sys.argv[2])
        test_config = yaml.safe_load(config.read_text())
        if len(sys.argv) == 5 and test_config['timing']['sensor_timeout'] < .1:
            # For older configs with shorter deadlines, allow more time for
            # Python DDS timers. Never shorten the configured feedback timeout.
            test_config['timing']['sensor_timeout'] = .1
            config = runtime / 'fake_k1.yaml'
            config.write_text(yaml.safe_dump(test_config))
            print('Fake sensors only: raised the temporary watchdog to 100 ms.')
        gc_timeout = test_config['recovery']['external_game_timeout']
        # Start near expiry to cross it while a short handoff phase is still active.
        near_expiry_age_ns = int((gc_timeout - .35) * 1e9)
        node = ExternalK1(runtime)
        log = tempfile.TemporaryFile(mode='w+')
        runner = subprocess.Popen([sys.argv[1], '--config', str(config), '--models', sys.argv[3],
            '--ball-physics', str(Path(sys.argv[2]).with_name('ball_physics.yaml')),
            '--actuate', '--interface', 'lo', '--domain', '219', '--strategy-run-dir', str(runtime),
            '--sensor-gap-log', str(runtime/'sensors.jsonl'), '--loop-gap-log', str(runtime/'loop.jsonl')],
            stdout=log, stderr=log)
        try:
            node.wait_for(lambda: node.state.get('takeover_ready'))
            node.arm_strategy()
            marker = len(node.mode_history)
            node.custom_delay = .25
            node.walk_body = 7
            node.frozen_gc_stamp = time.time_ns() - near_expiry_age_ns
            node.mode = 0  # same sequence as F1 before a manual Walk on hardware
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'waiting_factory')
            node.wait_for(lambda: node.state.get('external_recovery_game_age_ms', -1) >= gc_timeout * 1000 and
                          node.state.get('external_recovery_waiting_authorization'))
            assert node.state['owner'] == 'strategy' and not node.state['fault']
            assert len(node.mode_history) == marker, 'switched on expired authorization'
            node.mode = 2
            node.pump(.2)
            assert len(node.mode_history) == marker, 'took over before the factory get-up ended'
            node.walk_body = 12
            node.pump(.6)
            assert len(node.mode_history) == marker and node.state['owner'] == 'strategy'
            node.frozen_gc_stamp = None
            node.wait_for(lambda: len(node.mode_history) > marker)
            node.sensor_enabled = False
            node.pump(.6)
            assert node.custom_confirmed and node.state['external_recovery_phase'] == 'switching'
            assert not node.state['fault'] and all(kp == tau == 0 for _, kp, _, tau in node.last_motor_command)
            node.sensor_enabled = True
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'preparing')
            damping = node.damping_frames
            # The field failure happened in preparation (GC gap 1.936 s).
            # Start aging the current sample near expiry so preparation is
            # still underway at the configured boundary, then let stand dwell finish.
            node.frozen_gc_stamp = time.time_ns() - near_expiry_age_ns
            node.wait_for(lambda: node.state.get('external_recovery_waiting_authorization'))
            node.pump(1.7)
            assert node.state['external_recovery_phase'] == 'preparing' and not node.state['ready']
            assert node.state['command_velocity'] == [0., 0., 0.] and not node.state['fault']
            assert node.mode_history[marker:] == [3] and node.damping_frames == damping
            node.frozen_gc_stamp = None
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'localizing', timeout=7.)
            assert not node.state['ready'] and node.state['owner'] == 'localization'
            node.wait_for(lambda: node.state.get('external_recovery_authorized'))
            node.frozen_gc_stamp = time.time_ns()
            node.wait_for(lambda: node.state.get('external_recovery_game_age_ms', -1.) >= (gc_timeout - .4) * 1000,
                          timeout=gc_timeout + 1.)
            assert node.state['external_recovery_authorized'] and not node.state['external_recovery_waiting_authorization']
            node.wait_for(lambda: node.state.get('external_recovery_game_age_ms', -1.) >= gc_timeout * 1000 and
                          node.state.get('external_recovery_waiting_authorization'))
            node.localized = True
            node.send(2001, {'vx': .4, 'vy': 0., 'vyaw': 0.})
            node.pump(.2)
            assert node.state['external_recovery_phase'] == 'localizing' and not node.state['ready']
            assert node.state['command_velocity'] == [0., 0., 0.] and not node.state['fault']
            assert node.mode_history[marker:] == [3] and node.damping_frames == damping
            node.frozen_gc_stamp = None
            node.wait_for(lambda: node.state.get('ready') and node.state.get('owner') == 'strategy')
            assert node.mode_history[marker:] == [3] and node.stiff_before_confirmation == 0
            print('Walk: GC gaps in preparation and localization held zero speed; only fresh GC released the strategy.')

            node.wait_for(lambda: node.state.get('external_recovery_authorized'))
            marker = len(node.mode_history)
            node.mode, node.pitch = 0, 1.57
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'getting_up', timeout=5.)
            assert node.mode_history[marker:] == [3] and node.state['recovery_attempts'] == 0
            assert node.last_motor_command and all(kp == tau == 0 for _, kp, _, tau in node.last_motor_command)
            # F1 on hardware reached Custom damping, then the runner missed
            # more than 500 ms of strategy heartbeats with fresh GC and LowState.
            lease = node.state['lease']
            torque = node.torque_frames
            node.heartbeat = False
            node.wait_for(lambda: node.state.get('external_recovery_waiting_authorization') and
                          node.state.get('heartbeat_age_ms', -1.) > test_config['timing']['heartbeat_timeout']*1000)
            node.pump(.15)
            assert node.state['external_recovery_game_age_ms'] < test_config['recovery']['external_game_timeout']*1000
            assert node.state['owner'] == 'strategy' and node.state['lease'] == lease and not node.state['fault']
            assert node.state['recovery_phase'] == 'waiting_still' and node.torque_frames == torque
            assert node.mode_history[marker:] == [3]
            node.heartbeat = True
            node.wait_for(lambda: node.state.get('external_recovery_authorized'))
            assert node.state['lease'] == lease
            # Packet 152 -> 164 on the robot was a six-second gap while already
            # holding Custom damping. Heartbeats alone must not start an attempt.
            node.frozen_gc_stamp = time.time_ns() - near_expiry_age_ns
            node.sensor_enabled = False
            node.pump(.23)
            assert node.state['recovery_phase'] == 'waiting_still' and not node.state['fault']
            node.sensor_enabled = True
            node.wait_for(lambda: node.state.get('external_recovery_game_age_ms', -1) >= 6000., timeout=6.5)
            assert node.state['external_recovery_waiting_authorization'] and node.state['owner'] == 'strategy'
            assert node.state['recovery_phase'] == 'waiting_still' and not node.state['fault']
            assert node.torque_frames == torque and node.mode_history[marker:] == [3]
            node.frozen_gc_stamp = None
            node.wait_for(lambda: node.state.get('get_up_motion') == 'fast' and node.torque_frames > 0, timeout=6.)
            # Inject a gap slightly past the watchdog. Do not wait for DDS to
            # deliver the response before supplying the next LowState sample.
            node.wait_for(lambda: any(tau for _, _, _, tau in node.last_motor_command[2:]))
            damping = node.damping_frames
            node.sensors()
            node.sensor_enabled = False
            node.pump(test_config['timing']['sensor_timeout'] + .009)
            node.sensor_enabled = True
            node.sensors()
            torque = node.torque_frames
            node.wait_for(lambda: node.torque_frames > torque)
            assert node.damping_frames > damping
            node.pitch, node.yaw = 0., .5
            node.q = node.stand_q.copy()
            node.wait_for(lambda: node.state.get('recovery_phase') == 'settling')
            status_drops = node.status_drops
            node.drop_custom_status = 1
            node.wait_for(lambda: node.status_drops > status_drops)
            node.wait_for(lambda: node.state.get('ready') and node.state.get('recovery_phase') == 'idle', timeout=6.)
            assert node.mode_history[marker:] == [3] and node.factory_getups == 0 and node.stiff_before_confirmation == 0
            assert abs(node.state['recovery_yaw_delta']-.5) < .01
            log.seek(0)
            events = log.read()
            assert '"event":"recovery_feedback_resumed"' in events
            assert '"reason":"waiting for strategy heartbeat"' in events
            print('Damping: heartbeat and GC gaps paused recovery; one lost GetStatus reply during settling did not trigger damping.')

            node.wait_for(lambda: node.state.get('external_recovery_authorized'))
            marker = len(node.mode_history)
            node.mode, node.pitch = 0, -1.45
            node.wait_for(lambda: node.state.get('recovery_phase') == 'break_up', timeout=8.)
            node.wait_for(lambda: node.state.get('get_up_motion') == 'timed', timeout=5.)
            assert node.state['recovery_attempts'] == 2
            node.sensor_enabled = False
            node.wait_for(lambda: node.state.get('external_recovery_walk_only') and
                          node.state.get('fault') == 'recovery_low_state_timeout')
            node.sensor_enabled = True
            node.wait_for(lambda: node.state.get('external_recovery_walk_only') and
                          node.state.get('external_recovery_phase') == 'waiting_factory')
            assert node.state['owner'] == 'strategy' and node.mode == 0
            node.pump(1.)
            assert node.mode_history[marker:] == [3, 0], 'retried get-up after terminating the attempt'
            node.walk_body, node.mode = 7, 2
            node.pump(.6)
            assert node.mode_history[marker:] == [3, 0], 'interrupted an original factory action'
            node.walk_body = 12
            node.pump(.6)
            assert node.mode_history[marker:] == [3, 0], 'took over Walk with a fallen posture'
            node.localized = False
            node.pitch, node.q = 0., node.stand_q.copy()
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'localizing', timeout=7.)
            assert node.state['recovery_phase'] == 'idle' and not node.state['ready'] and not node.state['fault']
            node.localized = True
            node.wait_for(lambda: node.state.get('ready') and node.state.get('owner') == 'strategy')
            assert node.mode_history[marker:] == [3, 0, 3] and node.factory_getups == 0
            print('Failed timed get-up: kept the strategy lease chain for stable manual Walk, without another Damping takeover.')

            node.wait_for(lambda: node.state.get('external_recovery_authorized'))
            node.custom_delay = .7
            node.mode, node.pitch = 0, 1.57
            marker = len(node.mode_history)
            node.wait_for(lambda: len(node.mode_history) > marker, timeout=5.)
            assert node.when_custom is not None and node.mode == 0
            torque = node.torque_frames
            stopper = subprocess.Popen([str(scripts/'stop.sh')], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                node.wait_for(lambda: stopper.poll() is not None, timeout=10.)
                assert stopper.returncode == 0, stopper.communicate()[0]
            finally:
                if stopper.poll() is None:
                    stopper.kill()
                    stopper.wait()
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'idle')
            assert not (runtime/'strategy.run').exists() and node.mode == 0
            assert node.mode_history[marker:] == [3, 0], node.mode_history
            assert node.torque_frames == torque
            node.mode, node.pitch = 2, 0.
            node.pump(1.2)  # the fixture deliberately keeps sending the old, revoked heartbeat
            assert node.mode_history[marker:] == [3, 0] and node.mode == 2 and node.state['owner'] == 'manual'
            print('stop.sh: revoked an in-flight switch, waited for rollback, rejected subsequent old heartbeats.')

            node.enable()
            node.arm_strategy()
            marker = len(node.mode_history)
            node.mode = 1  # wait in factory Stand so no mode command is queued yet
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'waiting_factory')
            node.stopplay = True
            node.wait_for(lambda: node.state.get('owner') == 'manual' and
                          node.state.get('fault') == 'external_recovery_authorization_lost', timeout=1.)
            node.mode, node.pitch = 0, 1.57
            node.pump(3.)
            assert len(node.mode_history) == marker, 'StopPlay must not recover from Damping'
            node.mode = 2
            node.pump(.8)
            assert len(node.mode_history) == marker, 'fallen posture must not take over Walk'
            node.pitch = 0.
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'holding_stand', timeout=7.)
            node.localized = node.velocity_enabled = True
            node.send(2038, {'start': True})
            node.pump(.8)
            assert node.state['command_velocity'] == [0., 0., 0.] and not node.state['visual_active']
            assert node.mode_history[marker:] == [3] and not node.state['ready'] and not node.state['fault']
            node.stopplay = node.localized = node.velocity_enabled = False
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'localizing', timeout=7.)
            node.localized = True
            node.wait_for(lambda: node.state.get('ready') and node.state.get('owner') == 'strategy')
            assert node.mode_history[marker:] == [3]
            print('StopPlay: held stable Walk in Custom with no gameplay or Damping recovery until release.')

            node.wait_for(lambda: node.state.get('external_recovery_authorized'))
            marker = len(node.mode_history)
            node.mode = 1
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'waiting_factory' and
                          node.state.get('external_recovery_authorized'))
            node.heartbeat = False
            node.wait_for(lambda: node.state.get('external_recovery_waiting_authorization'))
            assert node.state['owner'] == 'strategy' and not node.state['fault']
            node.wait_for(lambda: node.state.get('owner') == 'manual' and
                          node.state.get('fault') == 'external_recovery_authorization_lost',
                          timeout=test_config['recovery']['heartbeat_grace'] + 1.)
            node.mode = 2
            node.pump(.8)
            assert len(node.mode_history) == marker
            node.heartbeat = True
            node.localized = False
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'localizing', timeout=7.)
            node.localized = True
            node.wait_for(lambda: node.state.get('ready') and node.state.get('owner') == 'strategy')
            assert node.mode_history[marker:] == [3]
            print('Heartbeat: a sustained loss cancelled the current recovery; the same running strategy reclaimed stable Walk after fresh permission.')

            node.wait_for(lambda: node.state.get('external_recovery_authorized'))
            marker = len(node.mode_history)
            node.mode, node.pitch = 0, 1.57
            node.wait_for(lambda: node.state.get('get_up_motion') == 'fast', timeout=8.)
            node.heartbeat = False
            node.wait_for(lambda: node.state.get('owner') == 'manual' and
                          node.state.get('fault') == 'external_recovery_authorization_lost', timeout=1.5)
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'idle')
            torque = node.torque_frames
            node.heartbeat = True
            node.pump(31.)
            assert node.torque_frames == torque and node.mode_history[marker:] == [3, 0]
            assert node.state['factory_walk_watch']
            node.walk_body, node.mode = 7, 2
            node.pump(.8)
            assert node.mode_history[marker:] == [3, 0]
            node.walk_body = 12
            node.pump(.8)  # raw Walk while still on the floor
            assert node.mode_history[marker:] == [3, 0]
            node.localized = False
            node.pitch, node.q = 0., node.stand_q.copy()
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'localizing', timeout=7.)
            node.localized = True
            node.wait_for(lambda: node.state.get('ready') and node.state.get('owner') == 'strategy')
            assert node.mode_history[marker:] == [3, 0, 3] and node.torque_frames == torque
            print('Walk watch: after an active get-up heartbeat fault, waited over 30 s and reclaimed only stable Walk without repeating get-up.')

            # Delay the firmware transition as on the third incident. A GC
            # gap must not requeue the sent RPC; LT+X must still cancel it.
            node.wait_for(lambda: node.state.get('external_recovery_authorized'))
            marker = len(node.mode_history)
            node.mode, node.custom_delay = 2, 1.4
            node.wait_for(lambda: node.mode_history[marker:] == [3])
            node.frozen_gc_stamp = time.time_ns() - near_expiry_age_ns
            node.wait_for(lambda: node.state.get('external_recovery_waiting_authorization'))
            assert node.state['external_recovery_phase'] == 'switching' and not node.state['fault']
            node.press('x')
            node.press('x')
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'idle')
            assert node.mode_history[marker:] == [3, 0] and node.state['owner'] == 'manual'
            assert node.state['fault'] == 'external_recovery_cancelled_by_operator'
            node.frozen_gc_stamp = None
            node.mode = 2
            node.pump(1.2)
            assert node.mode_history[marker:] == [3, 0] and not node.state['factory_walk_watch']
            print('Manual cancel: LT+X during a delayed Walk RPC rolled back once and revoked automatic takeover.')

            node.arm_strategy()
            marker = len(node.mode_history)
            node.mode = 2
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'preparing')
            node.frozen_gc_stamp = time.time_ns() - near_expiry_age_ns
            node.wait_for(lambda: node.state.get('external_recovery_waiting_authorization'))
            node.penalized = True
            node.frozen_gc_stamp = None
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'holding_stand', timeout=4.)
            assert not node.state['external_recovery_authorized'] and node.mode_history[marker:] == [3]
            # Re-enter Walk directly while already penalized, without factory Stand.
            node.mode = 2
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'holding_stand' and
                          len(node.mode_history) == marker+2, timeout=10.)
            node.localized = True
            # A real K1 delivers LowState independently of brain commands. Do
            # not let a blocked Python/DDS test callback starve the 150 ms sensor
            # watchdog during the long dwell. Stop this producer before any
            # subsequent sensor loss or change of physical pose.
            # Use a separate process: the Python ROS executor and its garbage
            # collector can stall all threads for longer than one sensor deadline.
            feeder = subprocess.Popen([sys.executable, '-c', """
import json, sys, time
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from booster_interface.msg import LowState, MotorState
rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # parent terminates this producer
node = rclpy.create_node('independent_standing_low_state')
pub = node.create_publisher(LowState, '/low_state', qos_profile_sensor_data)
frame = LowState()
frame.motor_state_serial = frame.motor_state_parallel = [MotorState(q=q) for q in json.loads(sys.argv[1])]
while True:
    pub.publish(frame)
    time.sleep(.008)
""", json.dumps(node.q)])
            try:
                node.send(2001, {'vx': .4, 'vy': 0., 'vyaw': 0.})
                node.pump(31.)  # a real penalty can outlast the localization deadline
                assert feeder.poll() is None
            finally:
                feeder.terminate()
                feeder.wait(timeout=5.)
            assert not node.state['ready'] and node.state['command_velocity'] == [0., 0., 0.]
            assert node.mode_history[marker:] == [3, 3] and not node.state['fault'], (node.mode_history, node.state)
            torque = node.torque_frames
            node.mode, node.pitch = 0, 1.57
            node.pump(3.5)
            assert node.mode_history[marker:] == [3, 3] and node.torque_frames == torque
            print('Penalty: direct stable Walk held Custom beyond 30 s; a subsequent Damping did not trigger get-up.')
        except Exception:
            log.seek(0)
            print(log.read()[-18000:], file=sys.stderr)
            raise
        finally:
            runner.terminate()
            try:
                node.wait_for(lambda: runner.poll() is not None, timeout=6.)
            finally:
                if runner.poll() is None:
                    runner.kill()
                runner.wait()
                log.close()
                node.destroy_node()
                rclpy.shutdown()


if __name__ == '__main__':
    main()
