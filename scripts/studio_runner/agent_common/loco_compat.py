#!/usr/bin/env python3
"""Reject unaddressed Loco calls in a match with multiple robot targets.

The framework initializes a separate, unnamed B1LocoClient even when the soccer
agent controls named robots. Current SDKs discover both RPC and operation-event
endpoints. This service provides that contract but never executes robot commands.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys


class UnnamedLocoCompat:
    """Run ROS with the environment loaded by the runner, before starting agents."""

    def __init__(self, timeout: float = 10.0):
        ready_read, ready_write = os.pipe()
        self.process = None
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()),
                 "--ready-fd", str(ready_write)],
                stdin=subprocess.PIPE,
                pass_fds=(ready_write,),
            )
            os.close(ready_write)
            ready_write = -1
            readable, _, _ = select.select([ready_read], [], [], timeout)
            if not readable or os.read(ready_read, 1) != b"1":
                raise RuntimeError("unnamed Loco compatibility failed to initialize; see runner log")
            self.check()
        except BaseException:
            self.stop()
            raise
        finally:
            os.close(ready_read)
            if ready_write >= 0:
                os.close(ready_write)

    def check(self) -> None:
        code = self.process.poll()
        if code is not None:
            raise RuntimeError(f"unnamed Loco compatibility exited with code {code}")

    def stop(self) -> None:
        if self.process is None:
            return
        # EOF also stops the helper if the runner is killed without cleanup.
        self.process.stdin.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def reject_request(request, publisher, response_type) -> None:
    try:
        header = json.loads(request.header)
        if isinstance(header, dict):
            # SDK v1 uses expect_response; operation-capable SDKs use call_mode.
            if header.get("call_mode") == 2 or header.get("expect_response", True) is False:
                return
    except (ValueError, TypeError):
        pass
    publisher.publish(response_type(
        uuid=request.uuid,
        header='{"status":400}',
        body="unnamed loco channel has no robot target; use a named robot client",
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready-fd", required=True, type=int)
    args = parser.parse_args()

    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from booster_msgs.msg import RpcReqMsg, RpcRespMsg

    rclpy.init(args=[], domain_id=int(os.environ.get("ROS_DOMAIN_ID", "0")))
    node = rclpy.create_node(
        "football_unnamed_loco_compat", enable_rosout=False,
        start_parameter_services=False,
    )
    try:
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        # ROS adds the DDS 'rt/' prefix; do not put it in these ROS topic names.
        responses = node.create_publisher(RpcRespMsg, "/LocoApiTopicResp", qos)
        node.create_subscription(
            RpcReqMsg, "/LocoApiTopicReq",
            lambda request: reject_request(request, responses, RpcRespMsg), qos,
        )
        # Discovery is required by WaitForOperationService(require_event_path=true).
        # No operation is accepted, so there are no operation events to publish.
        node.create_publisher(RpcRespMsg, "/LocoApiOperationEvent", qos)
        print("unnamed Loco compatibility ready: RPC + operation events (commands rejected)", flush=True)
        os.write(args.ready_fd, b"1")
        os.close(args.ready_fd)
        while rclpy.ok():
            if select.select([sys.stdin], [], [], 0)[0] and not os.read(sys.stdin.fileno(), 1):
                break
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
