"""Run with python3 -m unittest scripts.internal.studio.test_player_detection in the Studio ROS environment."""

import json
import unittest
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch

from geometry_msgs.msg import Pose2D
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from src import param
from src.framework.behaviors.head_control import HeadController
from src.framework.config import RuntimeConfig
from src.framework.context import Context
from src.framework.context.domains.ball.state import BallState, TeamBallState
from src.framework.context.domains.reference import ReferenceContextObserver, _select_ball
from src.framework.context.domains.referee.observer import RefereeObserver
from src.framework.context.domains.referee.state import GameControlState, GamePhase, GameState, SetPlay
from src.framework.context.registration import ContextRegistry
from src.framework.context.ros.topics import register_topics
from src.match.inputs import collect_obstacles

PLAYERS = ("Opponent", "Teammate", "Person", "Robot", "FallenRobot")
KICKOFF = GameControlState(state=GameState.PLAYING, kicking_team=1, players_per_team=5, arrival_ns=10**9)


def exposure(labels):
    msg = Detection2DArray()
    msg.header.stamp.sec = 1
    for i, label in enumerate(labels):
        result = ObjectHypothesisWithPose()
        result.hypothesis.class_id = label
        result.hypothesis.score = 1.0
        result.pose.pose.position.x = 0.5 + 0.55 * i
        msg.detections.append(Detection2D(results=[result]))
    return msg


def camera(robot_type="sim", sim_detection=True):
    config = RuntimeConfig(robot_type=robot_type, sim_detection=sim_detection, motion_backend="bhuman")
    ctx = Context(1, 1, self_pose=Pose2D())
    ctx.register("studio.simulation", config.is_virtual_robot)
    ctx.register_observer(RefereeObserver(), priority=10)
    ctx.register_observer(ReferenceContextObserver(simulation=config.is_virtual_robot), priority=20)
    registry = ContextRegistry(ctx, options=asdict(config))
    register_topics(registry, sim_clock_ns=lambda: 1_000_000_000)
    ctx.update(
        "reference.odometry",
        (
            {
                "stamp_ns": 10**9,
                "runtime_id": "test",
                "pose": [0.0] * 3,
                "simulation": config.is_virtual_robot,
            },
        ),
    )
    if config.sim_detection:
        ctx.update("reference.studio_poses", {10**9: (0.0, 0.0, 0.0)})
    return ctx, {topic.key: topic.parse for topic in registry.topics}


class StudioDetectionTest(unittest.TestCase):
    def ball_frame(self, ctx, parse, index, xy):
        msg = exposure(("Ball",) if xy else ())
        if xy:
            position = msg.detections[0].results[0].pose.pose.position
            position.x, position.y = xy
        msg.header.stamp.nanosec = index * 40_000_000
        stamp = 10**9 + msg.header.stamp.nanosec
        ctx.update("reference.studio_poses", {stamp: (0., 0., 0.)})
        ctx.set_detections(parse["detections"](msg))
        return ctx.snapshot(stamp / 1e9)

    def test_first_side_exposure_and_reacquisition_use_the_actual_position(self):
        ctx, parse = camera()
        ctx.update("referee.game_controller", replace(KICKOFF, kicking_team=255))
        for i, xy in enumerate([(-.68356, -2.15544)] + [(2., 0.)] * 4 + [(-.3153, .70245)]):
            frame = self.ball_frame(ctx, parse, i, xy)
            self.assertTrue(frame.ball.is_currently_detected, frame.get("reference.ball_tracking"))
            self.assertAlmostEqual(frame.ball.reference_seen_stamp, 1. + .04 * i)
            self.assertAlmostEqual(frame.ball.rel_x, xy[0])
            self.assertAlmostEqual(frame.ball.rel_y, xy[1])
            self.assertTrue(frame.ball.reference_usable)
        self.assertEqual((frame.ball.vel_x, frame.ball.vel_y), (0., 0.))

    def test_empty_exposure_never_renews_a_sighting(self):
        ctx, parse = camera()
        first = self.ball_frame(ctx, parse, 0, (.4, .1))
        self.assertTrue(first.ball.is_currently_detected)
        for i in (1, 2, 3):
            missed = self.ball_frame(ctx, parse, i, None)
            self.assertFalse(missed.ball.is_currently_detected)
            self.assertEqual(missed.ball.reference_seen_stamp, 1.)
            self.assertAlmostEqual(missed.ball.age, .04 * i)
        self.assertFalse(ctx.snapshot(2.1).ball.reference_usable)

    def test_only_studio_truth_bypasses_the_head_check(self):
        def reason(studio, confidence, position, covariance=(.01, 0., 0., .01)):
            obj = dict(label="Ball", position=position, confidence=confidence, covariance=covariance)
            return _select_ball([obj], None, None, (0., 0., 0.), (7., 4.5), False, studio=studio)[2]

        self.assertEqual(reason(False, 100., (-.7, 1.)), "outside_view_or_range")
        self.assertEqual(reason(True, 90., (-.7, 1.)), "outside_view_or_range")
        self.assertEqual(reason(True, 100., (10., 0.)), "outside_field")
        self.assertEqual(reason(True, 100., (-.7, 1.), (0., 0., 0., 0.)), "invalid_covariance")

    def test_close_ball_and_search_hint_only_steer_the_head(self):
        ball = BallState(is_known=True, is_currently_detected=True, rel_x=.3, field_x=.3,
                         vel_x=-3., age=.01, reference_odometry={})
        team = TeamBallState(is_known=True, confidence=.8, age=.1, field_x=1., field_y=-2.)
        ctx = SimpleNamespace(ball=ball, team_ball=team, ball_memory=None, self_pose=Pose2D(),
                              dt=.1, match=SimpleNamespace(localization_valid=True),
                              game=replace(KICKOFF, kicking_team=255), get=lambda key: None)
        head = HeadController(lambda pitch, yaw: None, studio_k1=True)
        head.track_studio(ctx)
        self.assertAlmostEqual(head.yaw, 0.)
        ctx.ball = replace(ball, is_currently_detected=False, age=.4)
        head.track_studio(ctx)
        self.assertLess(head.yaw, 0.)
        self.assertEqual(ctx.ball, replace(ball, is_currently_detected=False, age=.4))
        ctx.ball = BallState()
        head.track_studio(ctx)
        self.assertIsNotNone(head._pan_index)

    def test_only_our_six_restarts_enable_players(self):
        for play in SetPlay:
            for owner in (1, 2, 255):
                for state in (GameState.READY, GameState.SET, GameState.PLAYING):
                    with self.subTest(play=play, owner=owner, state=state):
                        ctx, parse = camera()
                        ctx.set_player_team(team_id=2)
                        game = replace(KICKOFF, kicking_team=owner, set_play=play, state=state)
                        ctx.update("referee.game_controller", game)
                        ctx.set_detections(parse["detections"](exposure(PLAYERS)))
                        frame = ctx.snapshot(1.0)
                        enabled = owner == 2 and play != SetPlay.PENALTY_KICK
                        self.assertEqual(bool(frame.detections.detections), enabled)
                        self.assertEqual(bool(collect_obstacles(frame)), enabled)

    def test_open_play_tracks_are_tactical_only_and_expire(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled), patch.object(param, "STUDIO_TACTICAL_PLAYER_DETECTION", enabled):
                ctx, parse = camera()
                ctx.update("referee.game_controller", replace(KICKOFF, kicking_team=255))
                for i in range(5):
                    msg = exposure(("Opponent", "Teammate", "Person", "Goalpost"))
                    msg.header.stamp.nanosec = i * 40_000_000
                    stamp = 10**9 + msg.header.stamp.nanosec
                    ctx.update("reference.studio_poses", {stamp: (0., 0., 0.)})
                    ctx.set_detections(parse["detections"](msg))
                    frame = ctx.snapshot(stamp / 1e9)
                    self.assertEqual([t.label for t in collect_obstacles(frame)], ["Goalpost"])
                    self.assertEqual(len(frame.obstacles), 1)
                    self.assertFalse(frame.get("reference.robots"))
                    if i < 2:
                        self.assertFalse(frame.get("reference.tactical_opponents"))
                rivals = frame.get("reference.tactical_opponents")
                self.assertEqual([r.color for r in rivals], ["red"] if enabled else [])
                self.assertFalse(ctx.snapshot(1.43).get("reference.tactical_opponents"))
                ctx.update("referee.game_controller", replace(KICKOFF, kicking_team=2, arrival_ns=1440000000))
                self.assertFalse(ctx.snapshot(1.44).get("reference.tactical_opponents"))

    def test_missing_stopped_and_inactive_referee_disable_players(self):
        for game in (None, replace(KICKOFF, stopped=True), replace(KICKOFF, state=GameState.INITIAL),
                     replace(KICKOFF, state=GameState.FINISHED), replace(KICKOFF, game_phase=GamePhase.TIMEOUT),
                     replace(KICKOFF, game_phase=GamePhase.PENALTY_SHOOT_OUT)):
            with self.subTest(game=game):
                ctx, parse = camera()
                ctx.update("referee.game_controller", game)
                ctx.set_detections(parse["detections"](exposure(PLAYERS)))
                self.assertFalse(collect_obstacles(ctx.snapshot(1.0)))

    def test_ball_free_drops_tracks_before_next_image_and_new_restart_needs_fresh_image(self):
        ctx, parse = camera()
        ctx.update("referee.game_controller", KICKOFF)
        msg = exposure(("Goalpost", "Teammate", "Opponent"))
        ctx.set_detections(parse["detections"](msg))
        first = ctx.snapshot(1.0)
        self.assertEqual(len(first.get("reference.robots")), 2)
        ctx.update("referee.game_controller", replace(KICKOFF, kicking_team=255, arrival_ns=1010000000))
        released = ctx.snapshot(1.01)
        self.assertFalse(released.get("reference.robots"))
        self.assertEqual([t.label for t in collect_obstacles(released)], ["Goalpost"])
        self.assertEqual(len(released.obstacles), 1)
        self.assertEqual(len(released.detections.detections), 1)
        self.assertEqual(len(first.detections.detections), 3)
        ctx.update("referee.game_controller", replace(KICKOFF, set_play=SetPlay.CORNER_KICK, arrival_ns=1020000000))
        self.assertEqual(len(ctx.snapshot(1.02).detections.detections), 1)
        msg = exposure(("Opponent",))
        msg.header.stamp.nanosec = 30000000
        ctx.update("reference.studio_poses", {1030000000: (0.0, 0.0, 0.0)})
        ctx.set_detections(parse["detections"](msg))
        self.assertTrue(ctx.snapshot(1.03).get("reference.robots"))

    def test_release_while_waiting_for_pose_preserves_non_players(self):
        ctx, parse = camera()
        ctx.update("referee.game_controller", KICKOFF)
        ctx.update("reference.studio_poses", {})
        ctx.set_detections(parse["detections"](exposure(("Goalpost", "Opponent"))))
        self.assertEqual(ctx.snapshot(1.).get("reference.ball_tracking"), "waiting_for_studio_pose")
        ctx.update("referee.game_controller", replace(KICKOFF, kicking_team=255, arrival_ns=1010000000))
        ctx.update("reference.studio_poses", {10**9: (0., 0., 0.)})
        frame = ctx.snapshot(1.01)
        self.assertEqual([t.label for t in collect_obstacles(frame)], ["Goalpost"])
        self.assertEqual(frame.get("reference.capture_stamp"), 1.)

    def test_only_player_labels_are_filtered(self):
        keep = ("Ball", "Goalpost", "T_cross")
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch.object(param, "STUDIO_PLAYER_DETECTION", enabled):
                ctx, parse = camera()
                ctx.update("referee.game_controller", KICKOFF)
                for i in range(5):
                    msg = exposure(keep + PLAYERS)
                    msg.header.stamp.nanosec = i * 40_000_000
                    stamp = 10**9 + msg.header.stamp.nanosec
                    ctx.update("reference.studio_poses", {stamp: (0.0, 0.0, 0.0)})
                    ctx.set_detections(parse["detections"](msg))
                    frame = ctx.snapshot(stamp / 1e9)
                labels = [d.results[0].hypothesis.class_id for d in frame.detections.detections]
                self.assertEqual(labels, list(keep + PLAYERS if enabled else keep))
                self.assertEqual(len(msg.detections), len(keep + PLAYERS))
                self.assertTrue(frame.ball.is_currently_detected)
                self.assertEqual(frame.get("reference.studio_pose_stamp_ns"), stamp)
                self.assertEqual(len(frame.get("reference.robots")), len(PLAYERS) if enabled else 0)
                self.assertIn("Goalpost", [t.label for t in collect_obstacles(frame)])
                self.assertEqual(any(t.label == "Robot" for t in collect_obstacles(frame)), enabled)
                self.assertEqual(len(frame.obstacles), len(collect_obstacles(frame)))

    def test_player_only_frame_still_advances_capture_time(self):
        with patch.object(param, "STUDIO_PLAYER_DETECTION", False):
            ctx, parse = camera()
            ctx.set_detections(parse["detections"](exposure(PLAYERS)))
            frame = ctx.snapshot(1.0)
            self.assertEqual(frame.get("reference.capture_stamp"), 1.0)
            self.assertEqual(frame.get("reference.frames")[-1]["objects"], [])
            self.assertFalse(collect_obstacles(frame))
            self.assertFalse(frame.obstacles)

    def test_k1_and_non_studio_inputs_keep_players(self):
        with patch.object(param, "STUDIO_PLAYER_DETECTION", False):
            for robot_type in ("real", "sim"):
                ctx, parse = camera(robot_type, sim_detection=False)
                msg = exposure(("Robot",))
                self.assertIs(parse["detections"](msg), msg)
                if robot_type == "real":
                    obj = {
                        "label": "Robot",
                        "confidence": 95.0,
                        "position": [0.5, 0.0],
                        "covariance": [0.01, 0.0, 0.0, 0.01],
                    }
                    raw = String(data=json.dumps({"stamp": 1.0, "objects": [obj]}))
                    ctx.update("reference.frames", parse["reference.frames"](raw))
                frame = ctx.snapshot(1.0)
                self.assertEqual([t.label for t in collect_obstacles(frame)], ["Robot"])
                self.assertEqual(len(frame.get("reference.robots")), 1)
