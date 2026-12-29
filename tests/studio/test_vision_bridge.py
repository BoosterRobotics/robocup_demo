"""Run inside the Studio Humble image with the built strategy sourced."""
import importlib.util
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("rclpy") and importlib.util.find_spec("vision_interface")
                     and importlib.util.find_spec("vision_msgs"), "requires Studio ROS interfaces")
class VisionBridgeTest(unittest.TestCase):
    def test_player_topics(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "studio/agent"), *sys.path]):
            from team import Team, rclpy, Detection2DArray, Detections, Pose2D, Clock, PITCH_QOS
        from vision_msgs.msg import Detection2D, ObjectHypothesisWithPose
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        node = Team()
        self.addCleanup(node.destroy_node)
        player = node.players[0]
        player.shirts = {"Teammate": "red", "Opponent": "blue"}
        frames = []
        node.create_subscription(Detections, "/k1_demo/robot1/booster_vision/detection", frames.append, 1)
        pub = node.create_publisher(Detection2DArray, "/robot1/soccer/sim/vision/detections", PITCH_QOS)
        clock_pub = node.create_publisher(Clock, "/clock", PITCH_QOS)
        pose_pub = node.create_publisher(Pose2D, "/team1/robot1/soccer/sim/ground_truth/robot_pose", PITCH_QOS)
        clock = Clock()
        clock.clock.sec = 10
        frame = Detection2DArray()
        frame.header.frame_id = "robot1/base_footprint"
        frame.header.stamp.sec = 10
        for label in ("Opponent", "Teammate", "Ball"):
            det = Detection2D()
            det.bbox.size_x, det.bbox.size_y = 20., 50.
            obj = ObjectHypothesisWithPose()
            obj.hypothesis.class_id, obj.hypothesis.score = label, .9
            obj.pose.pose.position.x = 1.
            det.results = [obj]
            frame.detections.append(det)

        def spin_until(ok):
            deadline = time.monotonic() + 2
            while not ok() and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.02)
            self.assertTrue(ok())

        spin_until(lambda: pub.get_subscription_count() and player.vision.get_subscription_count())
        spin_until(lambda: pose_pub.get_subscription_count() and clock_pub.get_subscription_count())
        clock_pub.publish(clock)
        spin_until(lambda: node.sim_us == 10_000_000)
        pose_pub.publish(Pose2D(x=1., y=-2., theta=.6))
        spin_until(lambda: player.pose == [1., -2., .6])
        pub.publish(frame)
        spin_until(lambda: len(frames) == 1)
        objects = frames[0].detected_objects
        self.assertEqual([o.color for o in objects], ["blue", "red"])
        self.assertEqual(list(objects[0].position_projection), [1., 0.])
        self.assertEqual(objects[0].confidence, 90.)
        self.assertLess(abs(frames[0].header.stamp.sec - time.time()), 2.)
        self.assertEqual(player.ball.relative, [1., 0.])
        frame.detections = []
        player.on_detections(frame)
        self.assertEqual(player.ball.seen_us, player.ball.frame)
        frame.header.stamp.nanosec = 20_000_000
        pub.publish(frame)
        spin_until(lambda: len(frames) == 2)
        self.assertEqual(frames[-1].detected_objects, [])
        self.assertEqual(player.ball.frame, 10_020_000)
        self.assertEqual(player.ball.seen_us, 10_000_000)
        player.reset(11_000_000)
        player.on_detections(frame)
        self.assertEqual(player.ball.frame, -1)


if __name__ == "__main__":
    unittest.main()
