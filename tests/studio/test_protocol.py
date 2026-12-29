"""Run with python3 tests/studio/test_protocol.py, with or without ROS 2 installed."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
STUDIO = Path("/usr/share/booster-studio/resources/app/booster-native/statics/"
              "virtual-robot/robocup_sim_src")
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    from studio.agent import protocol


def packet():
    """Studio JSON uses British spelling and keeps all 20 roster slots."""
    teams = []
    for number in (1, 2):
        players = [dict(penalty="NONE" if i < 5 else "SUBSTITUTE",
                        secsTillUnpenalised=0, cautions=0) for i in range(20)]
        teams.append(dict(teamNumber=number, fieldPlayerColour=2-number, goalkeeperColour=number-1,
                          goalkeeper=1, score=0, penaltyShot=0, singleShots=0,
                          messageBudget=12000, players=players))
    return dict(version=20, packetNumber=255, playersPerTeam=5, competitionType="LARGE",
                stopped=False, gamePhase="NORMAL", state="PLAYING", setPlay="NONE",
                firstHalf=False, kickingTeam=2, secsRemaining=-7, secondaryTime=-2, teams=teams)


class VisionBallTest(unittest.TestCase):
    def test_shot_pose_requires_fresh_matching_detection(self):
        ns = 2_000_000_000
        for pose_first in (False, True):
            with self.subTest(pose_first=pose_first):
                ball = protocol.VisionBall()
                ball.set_observer(950_000, (0., 0., 0.))
                def model(age=0):
                    return ball.model((3., 2., -.5), ns + age * 1000, 1_000_000 + age)
                if pose_first:
                    ball.set_observer(1_000_000, (.05, -.025, .3))
                ball.observe(1_000_000, [.4, .1], ns)
                if not pose_first:
                    self.assertNotIn("shot_pose", model())
                    ball.set_observer(1_000_000, (.05, -.025, .3))
                capture = model()["shot_pose"]
                self.assertEqual((capture["us"], capture["yaw"]), (1_000_000, .3))
                self.assertAlmostEqual(capture["velocity"][0], 1.)
                self.assertAlmostEqual(capture["velocity"][1], -.5)
                ball.set_observer(1_050_000, (2., 1., .7))
                self.assertEqual(model(50_000)["shot_pose"], capture)
                self.assertNotIn("shot_pose", model(100_000))
                ball.observe(1_050_000, [.3, .1], ns + 50_000_000)
                self.assertIsNone(model(50_000)["shot_pose"]["velocity"])
                ball.observe(1_060_000, None, ns + 60_000_000)
                self.assertNotIn("shot_pose", model(60_000))

    def test_empty_duplicate_and_out_of_order_frames(self):
        ball = protocol.VisionBall()
        ns = 2_000_000_000
        ball.observe(100, [1., 2.], ns)
        ball.observe(200, None, ns + 1000)
        for frame in (150, 200):
            ball.observe(frame, [8., 9.], ns + 2000)
        model = ball.model((0., 0., 0.), ns + 3000, 200)
        self.assertFalse(model["seen"])
        self.assertEqual((model["seen_us"], model["seen_stamp_ns"]), (100, ns))
        self.assertEqual(model["position"], [1., 2.])
        for dt, clock in ((500_000_000, 200), (3000, 500_100)):
            self.assertEqual(ball.model((0., 0., 0.), ns + dt, clock)["seen_us"], -1)

    def test_unmatched_pose_is_never_used_for_projection(self):
        ball = protocol.VisionBall()
        ball.set_observer(100, (7., 7., 0.))
        ball.observe(200, [1., 2.], 1000)
        self.assertIsNone(ball.sample)
        self.assertTrue(ball.model((0., 0., 0.), 1000, 200)["seen"])
        ball.set_observer(200, (1., 0., 0.))
        ball.observe(300, None, 2000)
        self.assertEqual(ball.model((1.5, 0., 0.), 2000, 300)["position"], [.5, 2.])


class GameControllerTest(unittest.TestCase):
    def setUp(self):
        try:
            import game_controller_interface.msg
        except ModuleNotFoundError as exc:
            if exc.name != "game_controller_interface":
                raise
            messages = SimpleNamespace(GameControlData=SimpleNamespace, TeamInfo=SimpleNamespace,
                                       RobotInfo=SimpleNamespace)
            mock = patch.dict(sys.modules, {"game_controller_interface.msg": messages})
            mock.start()
            self.addCleanup(mock.stop)

    def test_shirt_mapping_and_projected_robots(self):
        msg = protocol.game_message(packet())
        home = protocol.studio_shirts(msg, 1)
        self.assertEqual(home, {"Teammate": "red", "Opponent": "blue"})
        self.assertEqual(protocol.studio_shirts(msg, 2), {"Teammate": "blue", "Opponent": "red"})
        self.assertEqual([(t.goalkeeper, t.goalkeeper_colour) for t in msg.teams], [(1, 1), (1, 0)])

        ns = SimpleNamespace
        def detection(label, w=20., score=.83, x=1.25):
            result = ns(hypothesis=ns(class_id=label, score=score),
                        pose=ns(pose=ns(position=ns(x=x, y=-.3))))
            return ns(results=[result], bbox=ns(center=ns(position=ns(x=40., y=70.)), size_x=w, size_y=50.))

        frame = ns(detections=[detection("Teammate"), detection("Opponent", w=80.),
                               detection("Person"), detection("Ball"), detection("Robot", score=math.nan),
                               ns(results=[]), detection("Opponent", x=math.inf), detection("Person", w=0.)])
        ball, objects = protocol.decode_vision(frame, home, ns)
        self.assertEqual(ball, [1.25, -.3])
        self.assertEqual([(o.label, o.color) for o in objects],
                         [("Robot", "red"), ("FallenRobot", "blue"), ("Robot", "")])
        obj = objects[0]
        self.assertEqual((obj.confidence, obj.position_projection), (83., [1.25, -.3]))
        self.assertEqual((obj.xmin, obj.ymin, obj.xmax, obj.ymax), (30, 45, 50, 95))
        self.assertEqual(protocol.decode_vision(ns(detections=[]), home, ns), (None, []))

    def test_roster_and_signed_timers(self):
        raw = packet()
        raw["teams"][1].update(goalkeeper=3, score=2, messageBudget=418, singleShots=257)
        raw["teams"][1]["players"][0].update(penalty="PICKED_UP", secsTillUnpenalised=42, cautions=1)
        raw["teams"][1]["players"][1]["penalty"] = "SENT_OFF"
        msg = protocol.game_message(raw)
        self.assertEqual(bytes(msg.header), b"RGme")
        self.assertEqual((msg.version, msg.packet_number, msg.players_per_team, msg.game_type), (20, 255, 5, 2))
        self.assertEqual((msg.state, msg.first_half, msg.secs_remaining, msg.secondary_time), (3, 0, -7, -2))
        self.assertEqual((msg.drop_in_team, msg.drop_in_time), (255, 65535))
        home, away = msg.teams
        self.assertEqual((home.field_player_colour, home.goalkeeper_colour), (1, 0))
        self.assertEqual((away.score, away.message_budget, away.single_shots), (2, 418, 257))
        for team in msg.teams:
            self.assertEqual((team.coach_sequence, list(team.coach_message)), (0, []))
        self.assertEqual([i for i, p in enumerate(away.players, 1) if p.goal_keeper], [3])
        player = away.players[0]
        self.assertEqual((player.penalty, player.secs_till_unpenalised, player.cautions), (6, 42, 1))
        self.assertEqual([p.penalty for p in away.players[1:]], [12, 0, 0, 0] + [13] * 15)

    def test_legacy_cards_follow_cautions_and_sent_off(self):
        raw = packet()
        players = raw["teams"][0]["players"]
        players[0].update(penalty="CAUTIONED", cautions=1)
        players[1].update(penalty="SENT_OFF", cautions=2)
        players[2].update(penalty="SENT_OFF", cautions=0)
        players[3].update(penalty="NONE", cautions=1)
        team = protocol.game_message(raw).teams[0]
        self.assertEqual([p.penalty for p in team.players[:5]], [11, 12, 12, 0, 0])
        self.assertEqual([p.red_card_count for p in team.players[:5]], [0, 1, 1, 0, 0])
        for src, dst in zip(players, team.players):
            self.assertEqual(dst.number_of_warnings, 0)
            self.assertEqual(dst.yellow_card_count, src["cautions"])
            self.assertEqual(dst.cautions, src["cautions"])

    def test_restarts(self):
        names = ("NONE", "DIRECT_FREE_KICK", "INDIRECT_FREE_KICK", "PENALTY_KICK",
                 "THROW_IN", "GOAL_KICK", "CORNER_KICK")
        for code, name in enumerate(names):
            with self.subTest(name=name):
                msg = protocol.game_message(dict(packet(), setPlay=name, stopped=True))
                self.assertEqual(msg.set_play, code)
                self.assertEqual(msg.secondary_state, (0, 4, 5, 6, 9, 8, 7)[code])
                self.assertEqual(list(msg.secondary_state_info), [2, 0, 0, 0])
                self.assertTrue(msg.stopped)
    def test_non_normal_phase_takes_priority_over_restart(self):
        for phase, name in enumerate(("PENALTY_SHOOT_OUT", "EXTRA_TIME", "TIMEOUT"), 1):
            with self.subTest(phase=name):
                msg = protocol.game_message(dict(packet(), gamePhase=name, setPlay="PENALTY_KICK"))
                self.assertEqual(msg.game_phase, phase)
                self.assertEqual(msg.set_play, 3)
                self.assertEqual(msg.secondary_state, phase)
                self.assertEqual(list(msg.secondary_state_info), [2, 1, 0, 0])

    def test_reject_incompatible_match(self):
        duplicate, short = packet(), packet()
        duplicate["teams"][1]["teamNumber"] = 1
        short["teams"][0]["players"].pop()
        for raw in (dict(packet(), version=19), dict(packet(), playersPerTeam=3), duplicate, short):
            with self.assertRaises(ValueError):
                protocol.game_message(raw)

    def test_initial_only_for_finished_to_first_half_scoreless_kickoff(self):
        finished = protocol.game_message(dict(packet(), state="FINISHED"))
        raw = dict(packet(), state="READY", firstHalf=True)
        ready = protocol.game_message(raw)
        for previous in (None, *(protocol.game_message(dict(packet(), state=s))
                                  for s in ("INITIAL", "READY", "SET", "PLAYING"))):
            self.assertIsNone(protocol.missing_initial(previous, ready))
        for changes in (dict(firstHalf=False), dict(stopped=True), dict(kickingTeam=255),
                        dict(state="INITIAL"), dict(state="SET"), dict(state="PLAYING"),
                        dict(gamePhase="EXTRA_TIME"), dict(gamePhase="PENALTY_SHOOT_OUT"),
                        dict(gamePhase="TIMEOUT"), dict(setPlay="PENALTY_KICK"),
                        dict(setPlay="DIRECT_FREE_KICK")):
            with self.subTest(changes=changes):
                self.assertIsNone(protocol.missing_initial(finished, protocol.game_message(dict(raw, **changes))))
        for team in ready.teams:
            team.score = 1
            self.assertIsNone(protocol.missing_initial(finished, ready))
            team.score = 0
        self.assertEqual(protocol.missing_initial(finished, ready).state, 0)

    @unittest.skipUnless((STUDIO / "extensions/game_control/core.py").is_file(), "Studio not installed")
    def test_studio_referee_sequence_after_side_swap(self):
        with patch.object(sys, "path", [str(STUDIO), *sys.path]):
            from extensions.game_control.core import GameControlInitialState, GameControlState
            from extensions.game_control.publishing.game_control import serialize_control_message_json
        initial = GameControlInitialState(players_per_team=5, field_orientation="homeDefendsRightGoal")
        match = GameControlState(initial_state=initial, protocol_version=20)
        for action, state, kicking_team in ((None, 0, 1), ("ready", 1, 1), ("set", 2, 1),
                                            ("playing", 3, 1), ("ballFree", 3, 255), ("finish", 4, 255)):
            if action:
                match.apply({"type": action})
            raw = json.loads(serialize_control_message_json(match.create_control_message()))
            msg = protocol.game_message(raw)
            self.assertEqual((msg.state, msg.kick_off_team), (state, kicking_team))
            self.assertEqual(list(msg.secondary_state_info), [kicking_team, 1, 0, 0])
            self.assertEqual([team.team_number for team in msg.teams], [2, 1])
            self.assertEqual([len(team.players) for team in msg.teams], [20, 20])
        # The toolbar can reset the previous game and request READY between broadcasts.
        match.apply({"type": "resetGame"})
        match.apply({"type": "ready"})
        ready = protocol.game_message(json.loads(serialize_control_message_json(match.create_control_message())))
        reset = protocol.missing_initial(msg, ready)
        self.assertEqual((reset.state, ready.state, ready.kick_off_team), (0, 1, 1))
        self.assertIsNone(protocol.missing_initial(reset, ready))


class TeamTest(unittest.TestCase):
    def test_isolated_players_with_shared_referee(self):
        base = {"brain_node": {"ros__parameters": {"game": {"team_id": 99}}}}
        self.assertEqual(protocol.HOME, ("robot1", "robot2", "robot3", "robot4", "robot5"))
        for jersey, robot in enumerate(protocol.HOME, 1):
            ns = f"/k1_demo/{robot}"
            config = protocol.parameters(base, ROOT, jersey)[ns + "/brain_node"]["ros__parameters"]
            self.assertTrue(config["strategy"]["stabilize_duel_direction"])
            game = config["game"]
            self.assertEqual((game["team_id"], game["player_id"], game["number_of_players"]), (1, jersey, 5))
            self.assertEqual(game["player_role"], "goal_keeper" if jersey == 1 else "striker")
            args = protocol.remaps(robot)
            self.assertTrue(all(arg == "-r" for arg in args[::2]))
            topics = dict(arg.split(":=") for arg in args[1::2])
            self.assertEqual(topics["__ns"], ns)
            self.assertEqual(topics["/low_state"], f"/{robot}/low_state")
            self.assertEqual(topics["/robocup/game_controller"], "/k1_demo/game_controller")
            for key in ("/bhuman_motion/request", "/booster_vision/detection", "/simulation/ball_player"):
                self.assertEqual(topics[key], ns + key)
        self.assertEqual(base["brain_node"]["ros__parameters"], {"game": {"team_id": 99}})

    def test_relative_ball_and_simulation_clock_reset(self):
        prev = protocol.ball_sample(None, 1_000_000, 2., 3.)
        ball = protocol.VisionBall()
        ball.set_observer(1_000_000, (0., 0., 0.))
        ball.observe(1_000_000, [2., 3.], 8_900_000_000)
        pose = (1.2, .9, math.pi / 2)
        ball.observe(1_100_000, [2., -1.], 9_000_000_000)
        ball.set_observer(1_100_000, pose)
        model = ball.model(pose, 9_000_000_000, 1_100_000)
        self.assertEqual((model["seen_stamp_ns"], model["seen_us"]), (9_000_000_000, 1_100_000))
        for actual, expected in zip(model["position"] + model["velocity"], [2., -1., -1., -2.]):
            self.assertAlmostEqual(actual, expected)
        for frame, x in ((0, 2.1), (1_000_000, 2.1), (1_260_000, 2.1), (1_010_000, 7.)):
            self.assertEqual(protocol.ball_sample(prev, frame, x, 3.)[3:], (0., 0.))


if __name__ == "__main__":
    unittest.main()
