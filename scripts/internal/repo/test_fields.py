"""Exercise the same geometry from localization through the five-player decision."""

import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from scripts.examples.kickoff import kickoff
from src.framework.config import local_player
from src.framework.context.domains.field import FieldDimensions, is_ball_inside_field
from src.framework.context.domains.referee.placement import expected_ball_positions
from src.framework.context.domains.referee.state import GameControlState, GameState, SetPlay
from src.framework.perception.brain.reference_perception.physics import BALL_RADIUS
from src.framework.perception.brain.strategy import Frame, Pitch, Pose2D, Session
from src.framework.perception.brain.strategy.opponent_release import placement_distance
from src.framework.perception.brain.strategy.restarts.placement import blind_side_limit
from src.framework.perception.brain.strategy.utils import active_player, set_play
from src.framework.perception.brain.strategy.utils.team_play import Point
from src.framework.perception.localization.localization.field_dimensions import (
    FIELD_PRESETS,
    calc_field_markers,
)


# Half-length, half-width, penalty mark x, painted line width, restart clearance.
PITCHES = {
    "SField": (4.5, 3.0, 3.0, 0.05, 1.2),
    "MField": (7.0, 4.5, 4.9, 0.05, 1.65),
    "LField": (11.0, 7.0, 8.5, 0.10, 2.15),
}


def playing(name, bx=0.0, by=0.0):
    return Frame(
        pitch=Pitch(*FIELD_PRESETS[name].to_list()),
        pose=Pose2D(bx - 0.35, by, 0.0),
        now=10.0,
        team=1,
        self_id=2,
        keeper=1,
        roster=0b111110,
        state=3,
        kickingTeam=255,
        remaining=300,
        firstHalf=True,
        regulation=True,
        known=True,
        detected=True,
        ballUsable=True,
        confidence=95.0,
        age=0.05,
        bx=bx,
        by=by,
        rx=0.35,
    )


class PitchTest(unittest.TestCase):
    def test_local_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config/local/player.json"
            path.parent.mkdir(parents=True)
            player = dict(team_id=1, player_id=2, _field_type_comment="Pitch length x width in metres.")
            path.write_text(json.dumps(player))
            self.assertEqual(local_player(root).field_type, "MField")
            for name in PITCHES:
                path.write_text(json.dumps(dict(player, field_type=name)))
                self.assertEqual(local_player(root).field_type, name)
            path.write_text(json.dumps(dict(player, field_type="invalid")))
            with self.assertRaisesRegex(ValueError, "field_type"):
                local_player(root)
            path.write_text(json.dumps(dict(player, field_type="MField", circle_radius_m=2.0)))
            with self.assertRaises(ValueError):
                local_player(root)

    def test_localization_and_restart_placement_agree(self):
        for name, (x, y, mark, _, clearance) in PITCHES.items():
            with self.subTest(name=name):
                field = FieldDimensions(*FIELD_PRESETS[name].to_list())
                markers = {(m.type, m.x, m.y) for m in calc_field_markers(FIELD_PRESETS[name])}
                pitch = set_play.Pitch.from_pitch(field)
                self.assertEqual(pitch.mark, mark)
                self.assertAlmostEqual(set_play.restart_clearance(pitch.circle), clearance)
                for team, sign in ((1, 1), (2, -1)):
                    game = GameControlState(
                        state=GameState.SET, set_play=SetPlay.PENALTY_KICK, kicking_team=team
                    )
                    self.assertEqual(expected_ball_positions(field, game, 1), [(sign * mark, 0.0)])
                    self.assertIn(("P", sign * mark, 0.0), markers)
                    game.set_play = SetPlay.CORNER_KICK
                    corners = expected_ball_positions(field, game, 1)
                    self.assertEqual(corners, [(sign * x, y), (sign * x, -y)])
                    for point in corners:
                        self.assertIn(("L", *point), markers)
                    game.set_play = SetPlay.GOAL_KICK
                    for point in expected_ball_positions(field, game, 1):
                        self.assertIn(("L", *point), markers)
                        self.assertTrue(
                            set_play.placedBall(
                                set_play.Kind_goalKick, Point(*point), pitch, team == 1, 2.0, 1.0
                            )
                        )

    def test_whole_ball_crossing_interception_and_shot(self):
        for name, (x, y, _, width, _) in PITCHES.items():
            with self.subTest(name=name):
                field = FieldDimensions(*FIELD_PRESETS[name].to_list())
                line = BALL_RADIUS + width / 2
                agent = active_player.Agent(position=Point(0.0, y - 0.2))
                for gap, live in ((line - 0.001, True), (line + 0.001, False)):
                    for sign in (-1, 1):
                        for bx, by in ((sign * (x + gap), 0.0), (0.0, sign * (y + gap))):
                            self.assertEqual(is_ball_inside_field(bx, by, field, radius=BALL_RADIUS), live)
                    agent.ball = active_player.Ball(
                        Point(1.0, y + gap), Point(-2.0, 0.0), age=0.0, known=True
                    )
                    intercept = active_player.crossing(agent, 0.3, active_player.Field.from_pitch(field))
                    self.assertEqual(intercept.valid, live)
                shot = Session(session=2).step(playing(name, x - 2.0))
                self.assertEqual(shot.skill, "shoot")
                self.assertAlmostEqual(shot.target.x, x + line)

    def test_corner_and_defensive_spacing(self):
        for name, radius in (("SField", 0.0), ("MField", 0.5), ("LField", 1.0)):
            with self.subTest(name=name):
                field = playing(name).pitch
                pitch = set_play.Pitch.from_pitch(field)
                limit = blind_side_limit(pitch.x, pitch.y, pitch.circle, True)
                for side in (-1, 1):
                    ball = Point(-pitch.x, side * (pitch.y - radius))
                    self.assertEqual(placement_distance(set_play.Kind_corner, field, ball.x, ball.y), 0.0)
                    self.assertTrue(set_play.cornerObservation(ball, pitch, False))
                    self.assertGreaterEqual(abs(ball.y) - limit, set_play.restart_clearance(pitch.circle))
                    ball.y -= side * 0.4
                    self.assertFalse(set_play.cornerObservation(ball, pitch, False))

    def test_kickoff_and_goalkeeper(self):
        for name, (x, y, *_) in PITCHES.items():
            with self.subTest(name=name):
                frame = playing(name)
                self.assertIn("target=player 3", kickoff(drop_replies=False, pitch=frame.pitch))
                self.assertIn("target=open space", kickoff(drop_replies=True, pitch=frame.pitch))
                for number in range(1, 6):
                    ready = replace(frame, state=1, kickingTeam=2, self_id=number)
                    target = Session(session=number).step(ready).target
                    self.assertTrue(-x < target.x < 0 and abs(target.y) < y)
                    self.assertGreater(math.hypot(target.x, target.y), frame.pitch.circleRadius)
                keeper = replace(frame, self_id=1, pose=Pose2D(-x + 0.75, 0.0), rx=x - 0.75)
                guard = Session(session=1).step(keeper)
                self.assertEqual(guard.skill, "guard")
                self.assertTrue(-x < guard.target.x < -x + frame.pitch.goalAreaLength)

    def test_out_of_range_shot_and_pitch_change(self):
        session = Session(session=2)
        frame = playing("LField", -10.0, 0.35)
        decision = session.step(frame)
        self.assertIn(decision.skill, ("clear", "defensive_clear", "advance"))
        self.assertGreater(decision.target.x, frame.bx)
        self.assertLessEqual(
            math.hypot(decision.target.x - frame.bx, decision.target.y - frame.by),
            decision.speed**2 / (2 * session.policy.pass_deceleration) + 1e-6,
        )
        epoch = session.origin_epoch
        session.step(replace(playing("SField"), now=10.1))
        self.assertNotEqual(session.origin_epoch, epoch)
        self.assertFalse(session.data.shotTargetValid)
