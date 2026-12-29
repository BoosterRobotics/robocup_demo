#!/usr/bin/env python3
"""Automatic penalty reentry using the real SDK runner; only lo / DDS domain 219."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from test_recovery_loopback import RecoveryK1, rclpy
from test_runtime_loopback import RpcRespMsg


class ReentryK1(RecoveryK1):
    def __init__(self):
        super().__init__()
        self.velocity_enabled = False
        self.penalized = False
        self.game_allowed = self.game_fresh = True
        self.localized = False
        self.sequence = 0
        self.context_lease = None
        self.body = 3

    def rpc(self, request):
        if json.loads(request.header)['api_id'] == 2018 and self.mode == 2:
            self.response_pub.publish(RpcRespMsg(uuid=request.uuid, header='{"status":0}', body=json.dumps({
                'current_mode': self.mode, 'current_body_control': self.body, 'current_actions': []})))
            return
        super().rpc(request)

    def refresh(self):
        if not self.heartbeat:
            return
        self.sequence += 1
        self.send(0, {
            'heartbeat_seq': self.sequence,
            'recovery_allowed': self.recovery_allowed,
            'penalty_reentry': {
                'runtime_id': self.state.get('runtime_id', ''),
                'context_lease': self.context_lease if self.context_lease is not None else self.state.get('lease', ''),
                'gc_stamp_ns': time.time_ns() - (0 if self.game_fresh else 3_000_000_000),
                'penalized': self.penalized, 'allowed': self.game_allowed, 'localized': self.localized,
            },
        })
        if self.velocity_enabled:
            self.send(2001, dict(zip(('vx', 'vy', 'vyaw'), self.velocity)))

    def attach(self):
        self.mode, self.body = 2, 12
        self.penalized = self.localized = self.velocity_enabled = False
        self.game_fresh = self.game_allowed = True
        self.context_lease = None
        self.q = self.stand_q.copy()
        self.wait_for(lambda: self.state.get('takeover_ready'))
        self.handoff_script()  # first explicit takeover is unchanged
        self.remote()
        self.press('b')
        self.wait_for(lambda: self.state.get('owner') == 'strategy' and self.state.get('ready'))
        self.pump(.3)

    def penalize_and_stand(self):
        self.localized = self.velocity_enabled = False
        self.penalized = True
        self.wait_for(lambda: self.state.get('penalty_reentry_phase') == 'penalized')
        self.mode = 1  # back Stand button
        self.wait_for(lambda: not self.state.get('owns_control') and self.state.get('robot_mode') == 1)
        self.wait_for(lambda: self.state.get('penalty_reentry_phase') == 'waiting_walk')
        self.q = self.stand_q.copy()

    def assert_holding(self):
        assert self.state['command_velocity'] == [0., 0., 0.], self.state
        assert not self.state['visual_active'], self.state
        assert not self.state['penalty_reentry_movement_allowed'], self.state


def main():
    rclpy.init()
    node = ReentryK1()
    with tempfile.TemporaryDirectory(prefix='k1-auto-reentry-loopback-') as directory:
        log = tempfile.TemporaryFile(mode='w+')
        runner = subprocess.Popen([sys.argv[1], '--config', sys.argv[2], '--models', sys.argv[3],
            '--actuate', '--interface', 'lo', '--domain', '219',
            '--sensor-gap-log', str(Path(directory)/'sensors.jsonl'),
            '--loop-gap-log', str(Path(directory)/'loop.jsonl')], stdout=log, stderr=log)
        try:
            node.body = 7
            node.pump(1.5)
            assert not node.state.get('takeover_ready'), 'get-up body allowed initial takeover'
            assert node.mode == 2 and node.motor_frames == 0
            node.attach()
            # A penalty without the operator switching modes must leave existing control alone.
            node.penalized = True
            node.wait_for(lambda: node.state.get('penalty_reentry_phase') == 'penalized')
            changes = node.mode_changes
            node.penalized = False
            node.wait_for(lambda: node.state.get('penalty_reentry_phase') == 'idle')
            assert node.mode_changes == changes and node.state['owner'] == 'strategy'

            node.penalize_and_stand()
            old_lease = node.state['lease']
            changes = node.mode_changes
            node.mode, node.body = 2, 7
            node.pump(.8)
            frames = node.motor_frames
            assert node.mode == 2 and node.motor_frames == frames and node.mode_changes == changes
            node.body, node.pitch = 12, .5
            node.pump(.7)
            assert node.mode_changes == changes, 'tilted robot allowed automatic reentry'
            node.pitch = 0.
            # No LT+A or LT+B from now through official release.
            node.wait_for(lambda: node.state.get('owner') == 'localization' and node.state.get('ready'), timeout=7.)
            assert node.penalized and node.mode == 3 and node.state['lease'] != old_lease
            assert node.state['penalty_reentry_localization_required']
            node.assert_holding()
            node.velocity, node.velocity_enabled = (.4, -.1, .2), True
            node.pump(.5)
            node.assert_holding()
            assert node.state['owner'] == 'localization', 'localization failure must not start strategy'
            node.context_lease, node.localized = old_lease, True
            node.pump(.4)
            assert node.state['owner'] == 'localization', 'old localization lease accepted'
            node.context_lease = None
            node.wait_for(lambda: node.state.get('owner') == 'strategy' and node.state.get('penalty_reentry_waiting_release'))
            node.pump(1.)
            node.assert_holding()
            assert node.penalized, 'test must exercise localization and strategy before penalty expiry'
            node.send(2038, {'start': True})
            node.pump(.2)
            node.assert_holding()
            node.velocity_enabled = False
            node.pump(.2)
            node.penalized = False  # the actual GameController release, no timer shortcut
            node.wait_for(lambda: node.state.get('penalty_reentry_movement_allowed') and
                          node.state.get('penalty_reentry_phase') == 'idle')
            assert node.state['owner'] == 'strategy' and node.state['command_velocity'] == [0., 0., 0.]
            node.velocity_enabled = True
            node.wait_for(lambda: node.state.get('state') == 'walk')
            node.game_fresh = False
            node.wait_for(lambda: node.state['command_velocity'] == [0., 0., 0.])
            node.velocity_enabled = False
            node.game_fresh = True
            print('Passed: no extra buttons; penalized Stand/Walk -> Custom -> localization -> strategy holding -> official release; stale/old commands and get-up blocked.')

            node.penalize_and_stand()
            node.press('x')
            node.mode, node.body = 2, 12
            node.pump(1.)
            assert node.mode == 2 and not node.state.get('owns_control'), 'LT+X cancellation was undone'
            print('Passed: LT+X cancels this episode; Walk cannot recreate it.')

            node.attach()
            node.penalize_and_stand()
            node.mode = 2
            node.wait_for(lambda: node.state.get('penalty_reentry_phase') == 'localizing', timeout=7.)
            node.penalized = False  # penalty expires before the field can be localized
            node.velocity_enabled = True
            node.pump(.8)
            assert node.state['owner'] == 'localization', 'early release skipped failed localization'
            node.assert_holding()
            node.localized = True
            node.wait_for(lambda: node.state.get('owner') == 'strategy' and
                          node.state.get('penalty_reentry_movement_allowed'))
            node.velocity_enabled = False
            print('Passed: early penalty expiry waits for real localization, then resumes without buttons.')

            node.attach()
            node.penalize_and_stand()
            node.game_fresh = False
            node.wait_for(lambda: node.state.get('penalty_reentry_phase') == 'idle')
            node.game_fresh = True
            node.mode = 2
            node.pump(1.)
            assert node.mode == 2, 'stale game context recreated ticket'
            print('Passed: stale GameController data cancels pending automatic reentry.')

            node.attach()
            node.penalize_and_stand()
            node.reject_custom = True
            changes = node.mode_changes
            node.mode = 2
            node.wait_for(lambda: node.state.get('penalty_reentry_phase') == 'failed', timeout=6.)
            # The SDK can report a timeout for a rejected switch. Keep the
            # gate until fresh factory feedback rules out a late transition.
            node.wait_for(lambda: not node.state.get('owns_control'), timeout=4.)
            assert node.mode_changes == changes+1 and node.mode == 2 and not node.state['owns_control']
            print('Passed: rejected Custom stays in factory Walk with exactly one attempt.')
        except Exception:
            log.seek(0)
            print(log.read()[-16000:], file=sys.stderr)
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
