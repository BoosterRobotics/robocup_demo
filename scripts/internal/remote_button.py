#!/usr/bin/env python3
"""Send one LT button combination to the K1 BHuman runner and verify ownership."""
import argparse
import json
import sys
import time

import rclpy
from booster_interface.msg import RemoteControllerState
from booster_msgs.msg import RpcRespMsg
from rclpy.node import Node


ACTIONS = {'localize': ('a', 'localization'), 'strategy': ('b', 'strategy'),
           'manual': ('x', 'manual')}


def press(node, action):
    status = {}

    def on_status(msg):
        body = json.loads(msg.body)
        if body.get('backend') == 'bhuman' and -0.1 <= (time.time_ns() - body['stamp_ns']) / 1e9 <= 0.5:
            status.update(body)

    node.create_subscription(RpcRespMsg, '/bhuman_motion/status', on_status, 10)
    pub = node.create_publisher(RemoteControllerState, '/remote_controller_state', 10)
    deadline = time.monotonic() + 5
    while not status or not pub.get_subscription_count():
        if time.monotonic() >= deadline:
            raise RuntimeError('Missing motion status or button subscriber. Check the service and ROS_DOMAIN_ID.')
        rclpy.spin_once(node, timeout_sec=0.1)
    runtime = status['runtime_id']
    if action != 'manual' and not (status.get('ready') and status.get('robot_mode') == 3):
        raise RuntimeError('Wait for start.sh to report Custom ready.')

    # The runner ignores a button edge on the first frame after a disconnect.
    # Keep the same DDS writer alive for neutral, press and release.
    deadline = time.monotonic() + 3
    while True:
        sent = time.time_ns()
        pub.publish(RemoteControllerState())
        until = time.monotonic() + 0.2
        while time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=0.05)
        if status['runtime_id'] != runtime:
            raise RuntimeError('Motion restarted. Check its status again.')
        if status['stamp_ns'] >= sent and status.get('remote_connected') and status.get('remote_centered'):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('Motion did not confirm centered sticks. No button combination sent.')

    button, owner = ACTIONS[action]
    old_lease = status['lease']
    try:
        pub.publish(RemoteControllerState(lt=True, **{button: True}))
        time.sleep(0.15)
    finally:
        pub.publish(RemoteControllerState())

    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if status['runtime_id'] != runtime:
            raise RuntimeError('Motion restarted. Check its status again.')
        if status.get('owner') == owner and status['lease'] != old_lease:
            print(f'LT+{button.upper()}: owner={owner}')
            return
    raise RuntimeError(f"Ownership change unconfirmed. owner={status.get('owner')}, error={status.get('error', '')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=ACTIONS)
    action = parser.parse_args().action
    rclpy.init(args=[])
    node = Node('bhuman_remote_button')
    try:
        press(node, action)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
