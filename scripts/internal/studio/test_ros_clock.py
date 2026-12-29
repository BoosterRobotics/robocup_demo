"""Exercise the Studio subscription clock in ROS, using a private clock topic."""

import json
import unittest
from unittest.mock import patch

import rclpy
from booster_msgs.msg import RpcRespMsg
from rclpy.node import Node
from rclpy.parameter import Parameter
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

from src.framework.config import PlayerInfo, RuntimeConfig
from src.framework.context.ros.parsers import parse_game_control
from src.framework.context.ros.source import RosContextSource


def referee_message():
    return String(
        data=json.dumps(
            {
                "version": 20,
                "receivedMonotonicNs": 9000000000,
                "packetNumber": 1,
                "playersPerTeam": 5,
                "competitionType": "MIDDLE",
                "stopped": False,
                "gamePhase": "NORMAL",
                "state": "PLAYING",
                "setPlay": "NONE",
                "firstHalf": True,
                "kickingTeam": 1,
                "secsRemaining": 600,
                "secondaryTime": 0,
                "teams": [],
            }
        )
    )


class RosClockTest(unittest.TestCase):
    @patch("src.framework.context.ros.parsers.time")
    def test_hardware_validates_monotonic_arrival(self, wall):
        wall.monotonic_ns.return_value = 10_000_000_000
        wall.time_ns.return_value = 80_000_000_000
        game = parse_game_control(referee_message(), local_receipt=True)
        self.assertEqual(game.arrival_ns, 9_000_000_000)
        self.assertEqual(game.received_wall_ns, 79_000_000_000)
        wall.monotonic_ns.return_value = 8_000_000_000
        with self.assertRaises(ValueError):
            parse_game_control(referee_message(), local_receipt=True)

    def test_simulated_receipts_and_rewind(self):
        rclpy.init(args=[])
        self.addCleanup(rclpy.shutdown)
        node = Node(
            "studio_time_test",
            namespace="clock_test",
            use_global_arguments=False,
            cli_args=["--ros-args", "-r", "/clock:=/clock_test/ticks"],
            parameter_overrides=[Parameter("use_sim_time", value=True)],
        )
        self.addCleanup(node.destroy_node)
        source = RosContextSource(
            node=node,
            player_info=PlayerInfo(1, 1, "clock_test"),
            config=RuntimeConfig(robot_type="sim", motion_backend="bhuman"),
        )
        self.addCleanup(source.close)
        parse = {spec.key: spec.parse for spec in source.context_registry.topics}
        referee = parse["referee.game_controller"]
        self.assertIsNone(referee(referee_message()))
        publisher = node.create_publisher(Clock, "/clock_test/ticks", 1)

        def tick(ns):
            msg = Clock()
            msg.clock.sec, msg.clock.nanosec = divmod(ns, 1_000_000_000)
            for _ in range(30):
                publisher.publish(msg)
                rclpy.spin_once(node, timeout_sec=0.1)
                if source.now_ns() == ns:
                    return
            self.fail("Private ROS clock did not advance")

        tick(1_380_000_000)
        with patch("src.framework.context.ros.parsers.time") as wall:
            game = referee(referee_message())
            self.assertFalse(wall.mock_calls)
        self.assertEqual(game.arrival_ns, 1_380_000_000)
        self.assertEqual(game.received_wall_ns, game.arrival_ns)
        source.context.update("referee.game_controller", game)
        status = parse["reference.status"](RpcRespMsg(body='{"protocol":2,"backend":"bhuman"}'))
        self.assertEqual(status["_received_monotonic"], 1.38)
        msg = Detection2DArray()
        msg.header.stamp.sec = 1
        parse["detections"](msg)
        frame = source.snapshot()
        self.assertEqual(frame.game.arrival_ns, game.arrival_ns)
        self.assertEqual(frame.get("reference.frames")[0]["_received_monotonic"], frame.now)
        self.assertTrue(frame.get("studio.simulation"))
        self.assertEqual(source.snapshot().dt, 0.0)
        tick(500_000_000)
        self.assertIsNone(source.snapshot().game)
