#!/usr/bin/env python3
"""Send one K1 gamepad shortcut and verify B-Human control ownership."""

import argparse
import json
import sys
import time


OWNERS = {"a": "localization", "b": "strategy", "x": "strategy", "y": "manual"}
BUTTON_DOWN = 0x603
BUTTON_UP = 0x604


def send_shortcut(node, key, topic):
    import rclpy
    from booster_interface.msg import RemoteControllerState
    from booster_msgs.msg import RpcRespMsg

    status = {}

    def on_status(message):
        nonlocal status
        body = json.loads(message.body)
        if body.get("backend") == "bhuman" and -0.1 <= (time.time_ns() - body["stamp_ns"]) / 1e9 <= 0.5:
            status = body

    node.create_subscription(RpcRespMsg, "/bhuman_motion/status", on_status, 1)
    publisher = node.create_publisher(RemoteControllerState, topic, 10)
    neutral = RemoteControllerState(event=BUTTON_UP)

    # On reconnect the runner consumes the first frame as a baseline. Its
    # publication-count monitor can also reset the connection during discovery.
    deadline = time.monotonic() + 5
    last_neutral = 0
    first_neutral_ns = None
    while time.monotonic() < deadline:
        now = time.monotonic()
        if publisher.get_subscription_count() and now - last_neutral >= 0.1:
            if first_neutral_ns is None:
                first_neutral_ns = time.time_ns()
            publisher.publish(neutral)
            last_neutral = now
        rclpy.spin_once(node, timeout_sec=0.05)
        if (first_neutral_ns is not None and status.get("stamp_ns", 0) > first_neutral_ns
                and status.get("remote_connected") and status.get("remote_publishers", 0) > 0):
            break
    else:
        raise RuntimeError(f"No shortcut sent. Check the B-Human service, ROS_DOMAIN_ID and gamepad topic {topic}.")

    baseline = status
    try:
        publisher.publish(RemoteControllerState(event=BUTTON_DOWN, lt=True, **{key: True}))
        time.sleep(0.15)
    finally:
        if rclpy.ok():
            publisher.publish(neutral)

    # B and X both select strategy. Even when the owner is unchanged, an
    # accepted button edge always creates a new lease in selectOwner().
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if status["runtime_id"] != baseline["runtime_id"]:
            raise RuntimeError("Motion restarted during the shortcut. Check the current owner.")
        if status.get("lease") != baseline.get("lease") and status.get("owner") == OWNERS[key]:
            print(f"LT+{key.upper()} applied; motion owner={status['owner']}")
            return
    detail = status.get("fault") or status.get("error") or f"owner={status.get('owner')}"
    raise RuntimeError(f"Sent LT+{key.upper()} but could not verify ownership ({detail}). Check /bhuman_motion/status.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", type=str.lower, choices=OWNERS, help="A: localize, B: ready, X: play, Y: stop and return to manual control")
    parser.add_argument("--topic", default="/remote_controller_state", help="ROS gamepad topic subscribed to by motion")
    args = parser.parse_args()

    import rclpy
    rclpy.init(args=[])
    node = rclpy.create_node("k1_shortcut")
    try:
        send_shortcut(node, args.key, args.topic)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
