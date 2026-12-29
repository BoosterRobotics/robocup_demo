#!/usr/bin/env python3
"""Verify MOVE -> policy -> stamped odometry correlation with a separate virtual K1."""
import json
import subprocess
import sys
import tempfile
import time
import uuid

from test_runtime_loopback import FakeK1, RpcReqMsg, rclpy


def main():
    rclpy.init()
    node = FakeK1()
    node.mode = 2
    node.velocity_enabled = False
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile(mode='w+') as log:
        runner = subprocess.Popen([sys.argv[1], '--config', sys.argv[2], '--models', sys.argv[3],
            '--actuate', '--interface', 'lo', '--domain', '219', '--sensor-gap-log', tmp+'/sensor',
            '--loop-gap-log', tmp+'/loop'], stdout=log, stderr=log)
        try:
            node.wait_for(lambda: node.state.get('takeover_ready'))
            node.send(3000, {'runtime_id': node.state['runtime_id']})
            node.wait_for(lambda: node.state.get('ready') and node.state.get('state') == 'stand')
            node.heartbeat = True
            node.remote()
            node.press('a')
            node.wait_for(lambda: node.state.get('owner') == 'localization')
            node.press('b')
            node.wait_for(lambda: node.state.get('owner') == 'strategy')
            for want_hint in (False, True):
                sent = time.time_ns()
                move = {'vx': .2, 'vy': .3, 'vyaw': 0.}
                if want_hint:
                    move['intercept'] = {'runtime_id': node.state['runtime_id'], 'position': [.45, .26],
                        'velocity': [-1.8, -.35], 'reference_odometry': node.odometry,
                        'estimate_stamp_ns': sent, 'seen_stamp_ns': sent-20_000_000, 'seconds': .24, 'yaw': 0.}
                node.command_pub.publish(RpcReqMsg(uuid=str(uuid.uuid4()), header=json.dumps({
                    'api_id': 2001, 'sent_at_ns': sent, 'session': node.session,
                    'lease': node.state['lease'], 'pass_trace_token': 125}), body=json.dumps(move)))
                node.wait_for(lambda: node.snapshot.get('pass_step', {}).get('sent_ns') == sent and
                              node.snapshot['pass_step']['intercept_active'] == want_hint)
                step = node.snapshot['pass_step']
                assert step['token'] == 125 and sent <= step['received_ns'] <= step['policy_ns']
                assert step['hint_usable'] == want_hint and node.snapshot['odometry_valid']
            node.velocity_enabled = True
            node.wait_for(lambda: 'pass_step' not in node.snapshot)
            print('PASS: ordinary and intercept MOVEs correlate to policy time and odometry; untagged MOVE clears trace')
        except Exception:
            log.seek(0)
            print(log.read()[-4000:], file=sys.stderr)
            raise
        finally:
            runner.terminate()
            try:
                runner.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                runner.kill()
                runner.wait()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
