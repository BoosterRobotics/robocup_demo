#!/usr/bin/env python3
"""Dedicated heartbeat transport, denial ordering and timing; virtual K1 only."""
import json
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from test_external_recovery_loopback import ExternalK1
from test_runtime_loopback import RpcReqMsg, rclpy


def main():
    rclpy.init()
    with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile(mode='w+') as log:
        runtime = Path(temp)
        node = ExternalK1(runtime)
        runner = subprocess.Popen([sys.argv[1], '--config', sys.argv[2], '--models', sys.argv[3],
            '--actuate', '--interface', 'lo', '--domain', '219', '--strategy-run-dir', temp,
            '--sensor-gap-log', str(runtime/'sensor'), '--loop-gap-log', str(runtime/'loop')], stdout=log, stderr=log)
        try:
            node.wait_for(lambda: node.state.get('takeover_ready'))
            node.command_pub.publish(RpcReqMsg(header=json.dumps({'api_id': 0})))
            node.wait_for(lambda: node.state.get('heartbeat_wrong_topic', 0) == 1)
            node.arm_strategy()
            node.mode = 1
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'waiting_factory' and
                          node.state.get('external_recovery_authorized'))
            start = time.time_ns()
            start_seq = node.state['heartbeat_seq']
            count = [0]
            def load():
                until = time.monotonic() + 1.2
                while time.monotonic() < until:
                    msg = RpcReqMsg(header=json.dumps({'api_id': 2001, 'sent_at_ns': time.time_ns(),
                        'session': node.session, 'lease': 'not-the-owner-lease'}), body='{"vx":0,"vy":0,"vyaw":0}')
                    for _ in range(32):
                        node.command_pub.publish(msg)
                        count[0] += 1
                    time.sleep(.001)
            worker = threading.Thread(target=load)
            worker.start()
            try:
                node.wait_for(lambda: not worker.is_alive(), timeout=4.)
            finally:
                worker.join()
            end = time.time_ns()
            assert count[0] >= 500 and node.state['heartbeat_seq'] >= start_seq + 5
            assert not node.state['fault'] and node.state['external_recovery_authorized']
            # Explicit deny and re-grant with no spin/tick in between.
            node.stopplay = True
            node.refresh()
            node.stopplay = False
            node.refresh()
            node.wait_for(lambda: node.state.get('fault') == 'external_recovery_authorization_lost')
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'idle')

            # Let the Walk watch recreate a lease, then hide a full deny/grant
            # interval: only the next positive sample with a newer epoch arrives.
            node.mode = 2
            node.localized = True
            node.wait_for(lambda: node.state.get('owner') == 'strategy' and node.state.get('ready'), timeout=8.)
            node.wait_for(lambda: node.state.get('external_recovery_authorized'))
            node.mode = 1
            node.wait_for(lambda: node.state.get('external_recovery_phase') == 'waiting_factory' and
                          node.state.get('external_recovery_authorized'))
            node.hb_game += 1
            node.seq += 1
            node.refresh()
            hidden_seq = node.seq
            node.wait_for(lambda: node.state.get('fault') == 'external_recovery_authorization_lost')
            node.pump(.2)
            log.seek(0)
            rows = [json.loads(line.split('Heartbeat rx: ', 1)[1]) for line in log if line.startswith('Heartbeat rx: ')]
            samples = [r for r in rows if r['session'] == node.session and start < r['sent_ns'] < end
                       and r['result'] == 'processed']
            assert len(samples) >= 5 and all(r['sent_ns'] <= r['callback_ns'] <= r['processed_ns'] for r in samples)
            assert len({r['seq'] for r in samples}) == len(samples)
            assert any(r['seq'] == hidden_seq and r['result'] == 'revocation' for r in rows)
            ages = [(r['processed_ns']-r['sent_ns'])/1e6 for r in samples]
            print(f'{count[0]} ordinary requests; {len(ages)} heartbeats processed under load, '
                  f'median {statistics.median(ages):.2f} ms, max {max(ages):.2f} ms.')
            print('Passed: old topic cannot authorize; adjacent deny/grant and missing deny both cancel recovery.')
        finally:
            runner.terminate()
            try:
                node.wait_for(lambda: runner.poll() is not None, timeout=5.)
            finally:
                if runner.poll() is None:
                    runner.kill()
                runner.wait()
                node.destroy_node()
                rclpy.shutdown()


if __name__ == '__main__':
    main()
