"""Test the Studio team bridge and process supervisor without ROS or a simulator."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import yaml


class FakeNode:
    def __init__(self, name):
        self.create_publisher = Mock(side_effect=lambda *_: Mock())
        self.create_subscription = Mock()
        self.create_timer = Mock()
        self.get_logger = Mock()
        self.destroy_node = Mock()


ROOT = Path(__file__).resolve().parents[2]
MESSAGES = SimpleNamespace(GameControlData=SimpleNamespace, TeamInfo=SimpleNamespace,
                           RobotInfo=SimpleNamespace)
ROS = {
    "rclpy": Mock(),
    "rclpy.node": SimpleNamespace(Node=FakeNode),
    "rclpy.executors": SimpleNamespace(ExternalShutdownException=type("ExternalShutdownException", (Exception,), {})),
    "rclpy.qos": SimpleNamespace(QoSProfile=SimpleNamespace, ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=1)),
    "geometry_msgs.msg": SimpleNamespace(PoseStamped=SimpleNamespace, Pose2D=SimpleNamespace),
    "rosgraph_msgs.msg": SimpleNamespace(Clock=SimpleNamespace),
    "vision_msgs.msg": SimpleNamespace(Detection2DArray=SimpleNamespace),
    "vision_interface.msg": SimpleNamespace(DetectedObject=SimpleNamespace, Detections=lambda: SimpleNamespace(header=pose().header)),
    "std_msgs.msg": SimpleNamespace(String=SimpleNamespace),
    "game_controller_interface.msg": MESSAGES,
}
with patch.object(sys, "path", [str(Path(__file__).resolve().parent), str(ROOT / "studio/agent"), *sys.path]):
    from test_protocol import packet
    with patch.dict(sys.modules, ROS):
        import team


def pose(frame_us=1_000_000, x=0., y=0.):
    seconds, microseconds = divmod(frame_us, 1_000_000)
    stamp = SimpleNamespace(sec=seconds, nanosec=microseconds * 1000)
    position = SimpleNamespace(x=x, y=y)
    orientation = SimpleNamespace(w=1., x=0., y=0., z=0.)
    return SimpleNamespace(header=SimpleNamespace(stamp=stamp),
                           pose=SimpleNamespace(position=position, orientation=orientation))


def vision(frame_us=1_000_000, xy=(1., 3.), frame_id="base_footprint"):
    header = pose(frame_us).header
    header.frame_id = frame_id
    detections = []
    if xy is not None:
        result = SimpleNamespace(hypothesis=SimpleNamespace(class_id="Ball", score=.95),
                                 pose=pose(frame_us, *xy))
        detections.append(SimpleNamespace(results=[result]))
    return SimpleNamespace(header=header, detections=detections)


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.ns = 10_000_000_000
        clock = SimpleNamespace(monotonic=lambda: self.ns / 1e9, time_ns=lambda: self.ns)
        # game_message imports the ROS message types on each invocation.
        for stub in (patch.dict(sys.modules, ROS), patch.object(team, "time", clock),
                     patch.object(team, "print", create=True)):
            stub.start()
            self.addCleanup(stub.stop)
        self.node = team.Team()
        self.player = self.node.players[0]

    def referee(self, **changes):
        self.node.on_game(SimpleNamespace(data=json.dumps(dict(packet(), **changes))))

    def tick(self):
        self.node.tick()
        return [json.loads(p.pitch.publish.call_args.args[0].data) for p in self.node.players]

    def start_all(self):
        self.referee()
        for player in self.node.players:
            self.set_pose(player, x=1.)
            player.on_detections(vision())
        self.assertTrue(all(m["playing"] for m in self.tick()))

    def set_pose(self, player, frame_us=1_000_000, x=0., y=0.):
        self.node.on_clock(SimpleNamespace(clock=pose(frame_us).header.stamp))
        player.update_pose(SimpleNamespace(x=x, y=y, theta=0.))

    def test_pose_requires_clock_and_visual_frames_cannot_renew_it(self):
        self.referee()
        msg = SimpleNamespace(x=-1., y=2., theta=-.8)
        self.player.update_pose(msg)
        self.assertFalse(self.tick()[0]["allowed"])
        self.node.on_clock(SimpleNamespace(clock=pose().header.stamp))
        self.player.update_pose(msg)
        self.assertEqual(self.tick()[0]["simulation_field_pose"], [-1., 2., -.8])
        self.node.on_clock(SimpleNamespace(clock=pose(1_500_000).header.stamp))
        self.player.on_detections(vision(1_500_000))
        self.assertFalse(self.tick()[0]["allowed"])

    def test_isolated_motion_topics_and_shared_referee(self):
        topics = [c.args[1] for c in self.node.create_publisher.call_args_list]
        self.assertCountEqual(topics, [f"/k1_demo/{name}/bhuman_motion/pitch" for name in team.ROSTERS[1]]
                              + [f"/k1_demo/{name}/booster_vision/detection" for name in team.ROSTERS[1]]
                              + ["/k1_demo/game_controller"])
        self.start_all()
        self.node.referee.publish.assert_called_once()
        for m in self.tick():
            self.assertEqual(m["stamp_ns"], self.ns)
            self.assertEqual(m["simulation_field_pose"], [1., 0., 0.])
            self.assertEqual(m["simulation_ball_model"]["position"], [1., 3.])

    def test_shot_velocity_uses_distinct_receipt_times_and_resets(self):
        self.start_all()
        self.assertIsNone(self.tick()[0]["field_velocity"])
        self.set_pose(self.player, 1_040_000, 1.04, -.02)
        for _ in range(2):
            self.set_pose(self.player, 1_040_000, 1.04, -.02)
            frame = self.tick()[0]
            self.assertEqual(frame["pose_us"], 1_040_000)
            self.assertAlmostEqual(frame["field_velocity"][0], 1.)
            self.assertAlmostEqual(frame["field_velocity"][1], -.5)
        for stamp, x in [(1_060_000, 1.3), (1_500_000, 1.4), (1_540_000, 4.), (500_000, 4.)]:
            self.set_pose(self.player, stamp, x)
            self.assertIsNone(self.tick()[0]["field_velocity"])

    def test_referee_and_pose_required(self):
        self.referee()
        self.assertFalse(self.tick()[0]["allowed"])
        self.ns += 1_000_000_000
        self.set_pose(self.player)
        self.assertFalse(self.tick()[0]["allowed"])
        for change, allowed, playing in (
            (dict(state="READY"), True, False), (dict(state="PLAYING"), True, True),
            (dict(state="INITIAL"), False, False), (dict(state="SET"), False, False),
            (dict(state="FINISHED"), False, False), (dict(stopped=True), False, False),
            (dict(gamePhase="TIMEOUT"), False, False),
        ):
            with self.subTest(change=change):
                self.referee(**change)
                m = self.tick()[0]
                self.assertEqual((m["allowed"], m["playing"]), (allowed, playing))

    def test_stop_immediately_revokes_motion_before_next_tick(self):
        self.start_all()
        self.ns += 1_000_000
        self.referee(stopped=True)
        for p in self.node.players:
            m = json.loads(p.pitch.publish.call_args.args[0].data)
            self.assertEqual(m["stamp_ns"], self.ns)
            self.assertFalse(m["allowed"] or m["playing"])
            self.assertEqual(m["generation"], 0)
            self.assertEqual(m["simulation_field_pose"], [1., 0., 0.])
        self.referee(stopped=True)
        self.assertEqual(self.player.pitch.publish.call_count, 2)
        self.referee(state="READY")
        self.assertTrue(all(m["allowed"] and not m["playing"] for m in self.tick()))

    def test_penalty_applies_only_to_the_home_jersey_even_after_team_swap(self):
        self.start_all()
        teams = packet()["teams"]
        teams[0]["players"][2]["penalty"] = "PICKED_UP"
        self.referee(teams=teams[::-1])
        self.assertEqual([m["allowed"] for m in self.tick()], [True, True, False, True, True])

    def test_away_uses_team_two_coordinates_and_penalties_by_jersey(self):
        self.node = team.Team(2)
        topics = [c.args[1] for c in self.node.create_subscription.call_args_list]
        self.assertCountEqual(topics, ["/clock", "/soccer/game_controller",
                                      *[f"/robot{i}/soccer/sim/vision/robot_pose_stamped" for i in range(6, 11)],
                                      *[f"/robot{i}/soccer/sim/vision/detections" for i in range(6, 11)],
                                      *[f"/team2/robot{i}/soccer/sim/ground_truth/robot_pose"
                                        for i in range(6, 11)]])
        self.start_all()
        for frame in self.tick():
            self.assertTrue(frame["away"])
            self.assertEqual(frame["simulation_field_pose"], [1., 0., 0.])
            self.assertEqual(frame["simulation_ball_model"]["position"], [1., 3.])
        teams = packet()["teams"]
        teams[0]["players"][0]["penalty"] = "PICKED_UP"
        teams[1]["players"][4]["penalty"] = "PICKED_UP"
        self.referee(teams=teams[::-1])
        self.assertEqual([m["allowed"] for m in self.tick()], [True, True, True, True, False])

    def test_new_match_after_finished_delivers_initial_then_original_ready(self):
        self.referee(state="FINISHED", firstHalf=True, kickingTeam=255)
        self.set_pose(self.player)
        teams = packet()["teams"][::-1]
        teams[1]["players"][1].update(penalty="PICKED_UP", secsTillUnpenalised=27)
        ready = dict(state="READY", firstHalf=True, kickingTeam=1, teams=teams,
                     packetNumber=0, secsRemaining=600, secondaryTime=45)
        self.referee(**ready)
        self.assertFalse(self.tick()[0]["allowed"])
        self.ns += 40_000_000
        self.assertTrue(self.tick()[0]["allowed"])
        self.tick()
        self.referee(**dict(ready, packetNumber=1))
        games = [c.args[0] for c in self.node.referee.publish.call_args_list]
        self.assertEqual([(g.state, g.packet_number) for g in games], [(4, 255), (0, 255), (1, 0), (1, 1)])
        for game in games[1:]:
            self.assertEqual([t.team_number for t in game.teams], [2, 1])
            player = game.teams[1].players[1]
            self.assertEqual((player.penalty, player.secs_till_unpenalised), (6, 27))
            self.assertEqual((game.kick_off_team, game.secs_remaining, game.secondary_time), (1, 600, 45))

    def test_newer_referee_decision_supersedes_deferred_ready(self):
        for override, expected in ((dict(stopped=True), [4, 0, 1]), (dict(state="SET"), [4, 0, 2]),
                                   (dict(version=19), [4, 0])):
            with self.subTest(override=override):
                self.node.referee.publish.reset_mock()
                self.referee(state="FINISHED", firstHalf=True)
                self.set_pose(self.player)
                ready = dict(state="READY", firstHalf=True, packetNumber=3)
                self.referee(**ready)
                self.referee(**dict(ready, **override))
                self.ns += 50_000_000
                self.assertFalse(self.tick()[0]["allowed"])
                self.assertEqual([c.args[0].state for c in self.node.referee.publish.call_args_list], expected)

    def test_rapid_ready_update_preserves_latest_penalty(self):
        self.referee(state="FINISHED", firstHalf=True)
        self.set_pose(self.player)
        self.referee(state="READY", firstHalf=True, packetNumber=7)
        teams = packet()["teams"]
        teams[0]["players"][0]["penalty"] = "PICKED_UP"
        self.ns += 15_000_000
        self.referee(state="READY", firstHalf=True, packetNumber=8, teams=teams)
        self.assertEqual(self.node.game.state, 0)
        self.ns += 25_000_000
        self.assertFalse(self.tick()[0]["allowed"])
        self.assertEqual((self.node.game.state, self.node.game.packet_number), (1, 8))

    def test_invalid_referee_packet_revokes_every_permit(self):
        for data in ("{", json.dumps(dict(packet(), version=19))):
            self.start_all()
            self.node.referee.publish.reset_mock()
            self.node.on_game(SimpleNamespace(data=data))
            self.node.referee.publish.assert_not_called()
            self.assertFalse(any(m["allowed"] or m["playing"] for m in self.tick()))

    def test_personal_view_and_delayed_pose(self):
        self.referee()
        for player in self.node.players:
            self.set_pose(player)
        self.player.on_detections(vision(1_200_000, frame_id="robot2/base_footprint"))
        self.assertEqual(self.player.ball.frame, -1)
        self.player.on_detections(vision(1_200_000, frame_id="robot1/base_footprint"))
        models = [m["simulation_ball_model"] for m in self.tick()]
        self.assertEqual([m["seen"] for m in models], [True, False, False, False, False])
        self.assertTrue(all(m["frame_us"] == 1_200_000 for m in models))
        self.player.on_detections(vision(1_210_000, (float("nan"), 0.)))
        self.assertFalse(self.tick()[0]["simulation_ball_model"]["seen"])

    def test_away_mirrors_only_world_pose(self):
        player = team.Team(2).players[0]
        observer = pose(x=2., y=1.)
        observer.header.frame_id = "world"
        player.update_observer(observer)
        player.on_detections(vision())
        self.assertEqual(player.ball.relative, [1., 3.])
        self.assertAlmostEqual(player.ball.sample[1], -3.)
        self.assertAlmostEqual(player.ball.sample[2], -4.)

    def test_duplicate_pose_and_ball_do_not_extend_freshness(self):
        self.start_all()
        self.ns += 499_000_000
        self.set_pose(self.player, x=1.)
        self.player.on_detections(vision())
        self.assertTrue(self.tick()[0]["allowed"])
        self.ns += 1_000_000
        m = self.tick()[0]
        self.assertFalse(m["allowed"])
        self.assertIsNone(m["simulation_field_pose"])
        self.assertIsNone(m["simulation_ball_model"])
        self.set_pose(self.player, 1_010_000, x=1.)
        m = self.tick()[0]
        self.assertTrue(m["allowed"])
        ball = m["simulation_ball_model"]
        self.assertEqual((ball["seen"], ball["seen_stamp_ns"]), (False, 0))

    def test_simulation_skew_also_expires_a_pose(self):
        self.start_all()
        self.player.on_detections(vision(1_500_000, None))
        self.set_pose(self.player, 1_500_000, x=1.)
        self.assertEqual([m["allowed"] for m in self.tick()], [True, False, False, False, False])

    def test_teleport_and_invalid_pose_only_reset_one_player(self):
        self.start_all()
        self.set_pose(self.player, 1_010_000, x=2.)
        messages = self.tick()
        self.assertEqual([m["generation"] for m in messages], [1, 0, 0, 0, 0])
        self.assertEqual([m["allowed"] for m in messages], [False, True, True, True, True])
        self.referee()
        self.assertTrue(self.tick()[0]["allowed"])
        self.set_pose(self.player, 1_020_000, x=float("nan"))
        m = self.tick()[0]
        self.assertEqual(m["generation"], 2)
        self.assertFalse(m["allowed"])
        self.assertIsNone(m["simulation_field_pose"])

    def test_half_change_requires_new_poses(self):
        self.start_all()
        self.referee(firstHalf=True)
        for m in self.tick():
            self.assertEqual(m["generation"], 1)
            self.assertIsNone(m["simulation_field_pose"])
            self.assertFalse(m["allowed"])
        self.set_pose(self.player, 1_010_000)
        self.assertTrue(self.tick()[0]["allowed"])

    def test_rewinding_clock_resets_team_clock_and_permits(self):
        self.start_all()
        self.set_pose(self.player, 100_000, x=1.)
        messages = self.tick()
        self.assertTrue(all(m["generation"] == 1 and not m["allowed"] for m in messages))
        self.assertIsNone(messages[1]["simulation_field_pose"])
        ball = messages[0]["simulation_ball_model"]
        self.assertEqual((ball["frame_us"], ball["seen"]), (100_000, False))
        self.start_all()
        self.player.on_detections(vision(50_000))
        self.set_pose(self.player, 50_000)
        messages = self.tick()
        self.assertTrue(all(m["generation"] == 2 and not m["allowed"] for m in messages))
        ball = messages[0]["simulation_ball_model"]
        self.assertEqual((ball["frame_us"], ball["velocity"]), (50_000, [0., 0.]))
        self.referee()
        self.assertTrue(self.tick()[0]["allowed"])


class SupervisorTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.tmp = self.root / "state"
        self.tmp.mkdir()
        config = self.root / "install/share/brain/config/config.yaml"
        config.parent.mkdir(parents=True)
        config.write_text("brain_node:\n  ros__parameters: {}\n")
        self.node = team.Team()
        self.children = [Mock(**{"poll.return_value": None}) for _ in range(10)]
        self.launch = Mock(side_effect=self.children)
        self.ros = Mock(**{"ok.return_value": True})
        for stub in (patch.dict(os.environ, SOCCER_TEAM_ID="1", SOCCER_MATCH_FORMAT="5v5",
                                SOCCER_ROBOT_NAMES=",".join(team.ROSTERS[1])),
                     patch.object(team, "rclpy", self.ros), patch.object(team, "Team", return_value=self.node),
                     patch.object(team.subprocess, "Popen", self.launch)):
            stub.start()
            self.addCleanup(stub.stop)

    def test_wrong_pitch_does_not_launch_any_children(self):
        for key, value in (("SOCCER_TEAM_ID", "2"), ("SOCCER_MATCH_FORMAT", "3v3"),
                           ("SOCCER_TEAM_ID", "0"), ("SOCCER_TEAM_ID", "other"),
                           ("SOCCER_ROBOT_NAMES", "robot1,robot2")):
            with patch.dict(os.environ, {key: value}), self.assertRaisesRegex(RuntimeError, "ordered home or away roster"):
                team.run(self.root, self.tmp)
        self.launch.assert_not_called()

    def test_away_roster_maps_robot_six_to_ten_to_jerseys_one_to_five(self):
        names = [f"robot{n}" for n in range(6, 11)]
        team.Team.return_value = type(self.node)(2)
        with patch.dict(os.environ, SOCCER_TEAM_ID="2", SOCCER_ROBOT_NAMES=",".join(reversed(names))):
            with self.assertRaisesRegex(RuntimeError, "ordered home or away roster"):
                team.run(self.root, self.tmp)
        self.launch.assert_not_called()
        with patch.dict(os.environ, SOCCER_TEAM_ID="2", SOCCER_ROBOT_NAMES=",".join(names)):
            team.run(self.root, self.tmp)
        team.Team.assert_called_once_with(2)
        self.assertEqual(self.launch.call_count, 10)
        for i, name in enumerate(names):
            motion, brain = self.launch.call_args_list[2 * i:2 * i + 2]
            self.assertEqual(motion.args[0][1], name)
            self.assertIn(f"__ns:=/k1_demo/{name}", brain.args[0])
            path = self.tmp / f"{name}.yaml"
            self.assertIn(str(path), brain.args[0])
            params = yaml.safe_load(path.read_text())[f"/k1_demo/{name}/brain_node"]["ros__parameters"]
            self.assertEqual(params["motion"]["backend"], "bhuman")
            game = params["game"]
            self.assertEqual((game["team_id"], game["player_id"]), (2, i + 1))
            self.assertEqual(game["player_role"], "goal_keeper" if i == 0 else "striker")

    def test_each_brain_has_its_own_native_controller_and_failure_stops_team(self):
        failed = self.children[4]

        def spin(node):
            check = next(c.args[1] for c in node.create_timer.call_args_list if c.args[0] == .5)
            check()
            failed.poll.return_value = failed.returncode = 7
            check()

        self.ros.spin.side_effect = spin
        self.children[0].wait.side_effect = [subprocess.TimeoutExpired("bs_motion", 1.5), None]
        with self.assertRaisesRegex(RuntimeError, "robot3 bs_motion exited with code 7"):
            team.run(self.root, self.tmp)
        install = self.root / "install"
        self.assertEqual(self.launch.call_count, 10)
        for i, name in enumerate(team.ROSTERS[1]):
            motion, brain = self.launch.call_args_list[2 * i:2 * i + 2]
            self.assertEqual(motion.args[0], [str(install / "lib/bhuman_motion/bs_motion"), name,
                                              str(install / "share/bhuman_motion")])
            self.assertEqual(motion.kwargs["env"]["K1_STUDIO_STATE_DIR"], str(self.tmp))
            path = self.tmp / f"{name}.yaml"
            self.assertEqual(brain.args[0], [str(install / "lib/brain/brain_node"), "--ros-args",
                                             "--params-file", str(path), *team.remaps(name)])
            params = yaml.safe_load(path.read_text())[f"/k1_demo/{name}/brain_node"]["ros__parameters"]
            self.assertEqual(params["motion"]["backend"], "bhuman")
            self.assertEqual(params["game"]["player_id"], i + 1)
        for child in self.children:
            if child is failed:
                child.send_signal.assert_not_called()
            else:
                child.send_signal.assert_called_once_with(signal.SIGINT)
            self.assertTrue(child.wait.called)
        self.children[0].kill.assert_called_once()
        self.assertEqual(self.children[0].wait.call_args_list[-1], call())
        self.node.destroy_node.assert_called_once()
        self.ros.try_shutdown.assert_called_once()

    def test_partial_launch_failure_cleans_up_first_controller(self):
        first = self.children[0]
        self.launch.side_effect = [first, FileNotFoundError("brain_node")]
        with self.assertRaises(FileNotFoundError):
            team.run(self.root, self.tmp)
        first.send_signal.assert_called_once_with(signal.SIGINT)
        first.wait.assert_called_once()
        self.ros.try_shutdown.assert_called_once()


if __name__ == "__main__":
    unittest.main()
