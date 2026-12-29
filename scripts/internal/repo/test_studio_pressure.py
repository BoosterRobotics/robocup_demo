"""Regression cases for Studio's choice of duel under side pressure."""

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

from scripts.internal.repo import test_duel
from src.framework.perception.brain.strategy.match_frame import Action_kick
from src.framework.perception.brain.strategy.play_ball import BallPlay
from src.framework.perception.brain.strategy.utils.play_ball import studio_clearance


def scene(degrees, side, bx=1.0, *, studio=True):
    game = test_duel.StudioDuelTest() if studio else test_duel.DuelTest()
    game.setUp()
    yaw = side * math.radians(degrees)
    game.place(bx - 0.55 * math.cos(yaw), side - 0.55 * math.sin(yaw), yaw, bx, side)
    return game


class StudioPressureTest(unittest.TestCase):
    def test_open_shot_under_side_pressure_matches_k1(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                rival = test_duel.body(1.15, side * 0.35)
                with patch.object(BallPlay, "studio_side_pressure", side_effect=AssertionError):
                    reference = scene(65, side, studio=False).tick(0, [rival])
                shot = scene(65, side).tick(0, [rival])
                self.assertEqual((shot.skill, shot.action, shot.avoidanceSide), ("duel_shot", Action_kick, 0))
                self.assertAlmostEqual(shot.kickHeading, reference.kickHeading)
                self.assertAlmostEqual(shot.speed, reference.speed)

    def test_closing_rival_keeps_open_shot_until_stop(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                studio = scene(75, side)
                k1 = scene(75, side, studio=False)
                for t in (0.0, 0.06, 0.12, 0.18, 0.24):
                    rival = test_duel.body(1.25, side * (0.15 + 0.38 * t), velocity=(0.0, side * 0.38))
                    reference = k1.tick(t, [rival])
                    shot = studio.tick(t, [rival])
                    self.assertEqual((shot.action, shot.avoidanceSide), (Action_kick, 0))
                    self.assertAlmostEqual(shot.kickHeading, reference.kickHeading)
                    self.assertAlmostEqual(shot.speed, reference.speed)
                self.assertNotEqual(studio.tick(0.30, [rival], stopped=True).action, Action_kick)

    def test_only_a_confirmed_closing_rival_changes_defensive_search(self):
        closing = test_duel.body(-3.75, 0.15, velocity=(0.0, 0.38))
        for degrees, rival, use_k1 in (
            (75, closing, True),
            (75, replace(closing, velocity=(0.0, -0.38)), False),
            (75, replace(closing, age=0.24), False),
            (75, replace(closing, sightings=1), False),
            (75, replace(closing, fallen=True), False),
            (75, replace(closing, teammate=2, color="blue"), False),
            (25, closing, False),
        ):
            with self.subTest(degrees=degrees, rival=rival):
                game = scene(degrees, 1, bx=-4.0)
                with patch.object(studio_clearance, "for_play", wraps=studio_clearance.for_play) as search:
                    decision = game.tick(0, [rival])
                self.assertEqual(search.called, not use_k1)
                self.assertEqual(decision.skill, "defensive_clear")
                self.assertGreater(decision.target.x, game.frame.bx)
