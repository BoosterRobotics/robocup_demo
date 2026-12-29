#!/usr/bin/env python3
"""Switch a standing K1 from factory Prepare, Walk or Soccer to B-Human Custom mode.

Only the existing runner switches modes and publishes joints. This client sends
no velocity, kick, factory mode command, or strategy heartbeat.
"""
import argparse
import json
import math
import sys
import time
import uuid

import rclpy
from rclpy.node import Node
from booster_msgs.msg import RpcReqMsg, RpcRespMsg

ENTER_CUSTOM_API = 3000


class CustomHandoff(Node):
    def __init__(self, check_only=False):
        super().__init__('bhuman_change_custom')
        self.request_id = str(uuid.uuid4())
        self.runtime_id = None
        self.status = None
        self.status_received = 0.0
        self.response = None
        self.create_subscription(RpcRespMsg, '/bhuman_motion/status', self.on_status, 10)
        self.publisher = None
        if not check_only:
            self.publisher = self.create_publisher(RpcReqMsg, '/bhuman_motion/request', 10)
            self.create_subscription(RpcRespMsg, '/bhuman_motion/control_response', self.on_response, 10)

    @staticmethod
    def decode(message):
        body = json.loads(message.body)
        age = (time.time_ns() - body['stamp_ns']) * 1e-9
        if not math.isfinite(age) or not -0.1 <= age <= 0.5:
            return None
        return body

    def on_status(self, message):
        try:
            body = self.decode(message)
            if body and body.get('backend') == 'bhuman':
                self.status = body
                self.status_received = time.monotonic()
        except (KeyError, ValueError, TypeError):
            pass

    def on_response(self, message):
        if message.uuid != self.request_id:
            return
        try:
            body = self.decode(message)
            if body and body.get('runtime_id') == self.runtime_id:
                self.response = body
        except (KeyError, ValueError, TypeError):
            pass

    def send(self):
        self.publisher.publish(RpcReqMsg(
            uuid=self.request_id,
            header=json.dumps({'api_id': ENTER_CUSTOM_API, 'sent_at_ns': time.time_ns(),
                               'session': self.request_id}),
            body=json.dumps({'runtime_id': self.runtime_id})))

    def ready(self):
        status = self.status or {}
        return (status.get('robot_mode') == 3 and status.get('ready') and
                status.get('owns_control') and status.get('owner') == 'manual' and
                status.get('mode_fresh') and status.get('sensor_fresh') and not status.get('fault'))

    def run(self, timeout, check_only=False):
        deadline = time.monotonic() + timeout
        while self.status is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.status is None:
            raise RuntimeError('No motion status received; check the service, DDS profile and ROS_DOMAIN_ID')
        if self.status.get('protocol') != 2 or self.status.get('custom_takeover_api') != ENTER_CUSTOM_API:
            raise RuntimeError('The motion service does not support this handoff. '
                               'Run ./scripts/build_real.sh --motion-only to rebuild/deploy it.')
        self.runtime_id = self.status['runtime_id']
        print(f"Current mode={self.status['robot_mode']}, state={self.status['state']}, owner={self.status['owner']}", flush=True)
        source_mode = self.status.get('robot_mode')
        if (source_mode in (1, 4) and
                source_mode not in self.status.get('custom_takeover_source_modes', ())):
            raise RuntimeError(f'The motion service cannot take over from mode {source_mode}. '
                               'Run ./scripts/build_real.sh --motion-only to rebuild/deploy it.')
        # Allow a short standing window to settle; do not change the factory mode ourselves.
        while not self.ready():
            if (self.status.get('robot_mode') not in (1, 2, 4) or self.status.get('owns_control') or
                    time.monotonic() >= deadline):
                raise RuntimeError(self.status.get('takeover_blocker') or 'B-Human is not ready for a manual handoff')
            if (self.status.get('takeover_ready') and self.status.get('mode_fresh')
                    and self.status.get('sensor_fresh') and self.status.get('owner') == 'manual'):
                break
            self.spin_fresh()
        if check_only:
            print('Check passed; no takeover request sent.', flush=True)
            return
        if self.ready():
            print('Custom ready: B-Human manual control is already active. No request sent.', flush=True)
            return
        print('Requesting Custom; waiting for mode confirmation and B-Human readiness...', flush=True)
        next_send = 0.0
        while time.monotonic() < deadline:
            now = time.monotonic()
            # The same UUID is retried only until acknowledged. It cannot arm twice.
            if self.response is None and now >= next_send and self.publisher.get_subscription_count() > 0:
                self.send()
                next_send = now + 0.1
            self.spin_fresh()
            if self.response:
                state = self.response['state']
                if state in ('rejected', 'failed'):
                    detail = self.response['detail']
                    error = self.status.get('error')
                    if error and error not in detail:
                        detail += '; ' + error
                    raise RuntimeError(detail)
                if state == 'ready' and self.ready():
                    print('Custom ready: B-Human manual control is active. Keep the sticks centered to stand still.', flush=True)
                    print('With the strategy running: LT+A localizes, LT+B or LT+X gives control to the strategy, '
                          'and LT+Y returns to manual control.', flush=True)
                    return
        raise RuntimeError('Timed out waiting for Custom readiness. The request may have been accepted; '
                           'inspect /bhuman_motion/status before retrying. No extra mode command was sent.')

    def spin_fresh(self):
        rclpy.spin_once(self, timeout_sec=0.05)
        if time.monotonic() - self.status_received > 0.6:
            raise RuntimeError('Motion status lost; takeover outcome is unknown. Inspect the service before retrying')
        if self.status['runtime_id'] != self.runtime_id:
            raise RuntimeError('Motion service restarted during handoff. Run ./scripts/internal/motion/change_custom.sh --check before retrying')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Read prerequisites only; never send a takeover request')
    parser.add_argument('--timeout', type=float, default=10.0, help='Total discovery/takeover timeout (3 to 60 seconds)')
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or not 3.0 <= args.timeout <= 60.0:
        parser.error('--timeout must be between 3 and 60 seconds')
    rclpy.init(args=[])
    node = CustomHandoff(check_only=args.check)
    try:
        node.run(args.timeout, check_only=args.check)
        return 0
    except (RuntimeError, KeyboardInterrupt) as error:
        print(f'Custom handoff: {error or "interrupted; inspect motion status"}', file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
