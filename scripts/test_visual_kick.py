#!/usr/bin/env python3
"""Send factory VisionKick requests directly to /LocoApiTopicReq on a real robot.

Source ROS 2 and the workspace overlay, then run python3 scripts/test_visual_kick.py.
Start standing in factory walking mode with a clear area and an operator present.
"""
import json
import time
import uuid

import rclpy
from rclpy.node import Node
from booster_msgs.msg import RpcReqMsg


class VisionKickTest(Node):
    def __init__(self):
        super().__init__('vision_kick_test')
        self.pub = self.create_publisher(RpcReqMsg, 'LocoApiTopicReq', 10)
        time.sleep(1)  # Allow time for DDS discovery.

    def send(self, api_id, body_dict=None):
        msg = RpcReqMsg()
        msg.uuid = str(uuid.uuid4())
        msg.header = json.dumps({"api_id": api_id})
        msg.body = json.dumps(body_dict) if body_dict else ""
        self.pub.publish(msg)
        self.get_logger().info(f"Sent api_id={api_id}, body={msg.body}")

    def visual_kick_start(self):
        self.send(2038, {"start": True})

    def visual_kick_stop(self):
        self.send(2038, {"start": False})

    def change_mode_walking(self):
        self.send(2000, {"mode": "walking"})


def main():
    rclpy.init()
    node = VisionKickTest()

    print("\n=== Factory VisionKick test ===")
    print("Stand the robot in walking mode and clear the area.")
    print("Place the ball 0.5-1 m in front of the robot.")
    print()
    print("Commands")
    print("  1 - Send VisionKick start (api_id=2038)")
    print("  2 - Send VisionKick stop  (api_id=2038)")
    print("  3 - Send ChangeMode walking (api_id=2000)")
    print("  q - Quit")
    print()

    try:
        while True:
            cmd = input("> ").strip()
            if cmd == '1':
                node.visual_kick_start()
            elif cmd == '2':
                node.visual_kick_stop()
            elif cmd == '3':
                node.change_mode_walking()
            elif cmd == 'q':
                break
            else:
                print("Unknown command.")
    except (EOFError, KeyboardInterrupt):
        pass

    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
