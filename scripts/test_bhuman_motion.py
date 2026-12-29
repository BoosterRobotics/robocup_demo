#!/usr/bin/env python3
"""Interactive velocity client for the deployed motion service.

Stop brain first, then physically press LT+B to grant this session control.
Visual kicking is tested through brain so ball samples share its session/lease.
"""
import json
import math
import threading
import time
import uuid

import rclpy
from rclpy.node import Node
from booster_msgs.msg import RpcReqMsg, RpcRespMsg


class MotionTest(Node):
    def __init__(self):
        super().__init__("bhuman_motion_test")
        self.publisher = self.create_publisher(RpcReqMsg, "/bhuman_motion/request", 10)
        self.heartbeat_pub = self.create_publisher(RpcReqMsg, "/bhuman_motion/heartbeat", 32)
        self.seq = 0
        self.subscription = self.create_subscription(
            RpcRespMsg, "/bhuman_motion/status", self.on_status, 10)
        self.lock = threading.Lock()
        self.session = str(uuid.uuid4())
        self.lease = ""
        self.velocity = None
        self.last_state = None
        self.timer = self.create_timer(0.1, self.refresh)

    def send(self, api, body):
        message = RpcReqMsg()
        message.uuid = str(uuid.uuid4())
        with self.lock:
            lease = self.lease
        message.header = json.dumps({"api_id": api, "sent_at_ns": time.time_ns(),
                                     "session": self.session, "lease": lease})
        message.body = json.dumps(body)
        (self.heartbeat_pub if api == 0 else self.publisher).publish(message)

    def refresh(self):
        self.seq += 1
        self.send(0, {"heartbeat_seq": self.seq, "game_revocations": 0, "recovery_revocations": 0})
        with self.lock:
            velocity = self.velocity
        if velocity is not None:
            self.send(2001, dict(zip(("vx", "vy", "vyaw"), velocity)))

    def on_status(self, message):
        status = json.loads(message.body)
        with self.lock:
            self.lease = status.get("lease", "") if status.get("owner_session") == self.session else ""
        summary = (status["state"], status["policy"], status["fault"], status["error"])
        if summary != self.last_state:
            print("\nstate=%s policy=%s fault=%s error=%s" % summary)
            self.last_state = summary

    def stop_velocity(self):
        with self.lock:
            self.velocity = None
        self.send(2001, {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})


def main():
    rclpy.init()
    node = MotionTest()
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    print("move vx vy vtheta | stop | damp | q")
    print("Run change_custom.sh first. Stop brain, wait for DDS discovery, then physically press LT+B to grant this client control. LT+X returns manual.")
    try:
        while True:
            words = input("> ").split()
            if not words:
                continue
            if words == ["q"]:
                break
            if words == ["arm"]:
                print("Use change_custom.sh for Custom takeover, then LT+B to grant this client control.")
            elif words[0] == "move" and len(words) == 4:
                velocity = tuple(float(x) for x in words[1:])
                if not all(math.isfinite(x) for x in velocity):
                    raise ValueError("velocity must be finite")
                node.send(2038, {"start": False})
                with node.lock:
                    node.velocity = velocity
            elif words == ["kick"]:
                node.stop_velocity()
                print("Use the full brain/vision flow for kicking; this client supplies no ball observations.")
            elif words == ["stop"]:
                node.stop_velocity()
                node.send(2038, {"start": False})
            elif words == ["damp"]:
                node.stop_velocity()
                node.send(2000, {"mode": 0})
            else:
                print("Unknown command")
    except (KeyboardInterrupt, EOFError, ValueError):
        pass
    finally:
        node.stop_velocity()
        node.send(2038, {"start": False})
        # Let the exit command reach DDS while the executor is still running.
        time.sleep(0.2)
        rclpy.shutdown()
        spin.join(timeout=2.0)
        node.destroy_node()


if __name__ == "__main__":
    main()
