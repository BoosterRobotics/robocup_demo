#!/usr/bin/env python3
"""Optional integration test after sourcing installed brain/booster message packages.

python3 test_dds_wire.py /path/to/dds_wire_probe
Only domain 219, loopback and bhuman_wire_test topics are used. No robot commands.
"""
import os
import subprocess
import sys
import time

os.environ["ROS_DOMAIN_ID"] = "219"
os.environ["ROS_LOCALHOST_ONLY"] = "1"
os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"

import rclpy
from brain.msg import Kick
from booster_interface.msg import Odometer
from booster_msgs.msg import RpcReqMsg, RpcRespMsg
from rclpy.qos import QoSProfile, ReliabilityPolicy


def main():
    peer = subprocess.Popen([sys.argv[1]])
    rclpy.init()
    node = rclpy.create_node("bhuman_wire_test")
    results = set()
    request_pub = node.create_publisher(RpcReqMsg, "/bhuman_wire_test/request", 10)
    kick_pub = node.create_publisher(Kick, "/bhuman_wire_test/kick", 10)

    def status(message):
        if message.uuid == "wire-test" and message.body == '{"start":true}':
            results.add("rpc")

    def odometry(message):
        if abs(message.x - 0.75) < 1e-5 and abs(message.y + 0.1) < 1e-5 and message.theta == 0.25:
            results.add("kick/odometer")

    node.create_subscription(RpcRespMsg, "/bhuman_wire_test/status", status, 10)
    node.create_subscription(Odometer, "/bhuman_wire_test/odometer", odometry,
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    request = RpcReqMsg(uuid="wire-test", header='{"api_id":2038}', body='{"start":true}')
    kick = Kick(x=0.75, y=-0.1, dir=0.25, power=5.0)
    kick.header.stamp.sec = 42
    try:
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline and len(results) < 2:
            request_pub.publish(request)
            kick_pub.publish(kick)
            rclpy.spin_once(node, timeout_sec=0.1)
        if len(results) != 2:
            raise RuntimeError(f"DDS wire test failed; received {results}")
        print("ROS2 <-> SDK RPC, Kick and Odometer wire compatibility passed")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        peer.terminate()
        peer.wait(timeout=3.0)


if __name__ == "__main__":
    main()
