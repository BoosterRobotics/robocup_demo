"""Exercise defensive choices through the public match frame and the kick handoff."""

import math
import unittest
from unittest.mock import patch

from scripts.internal.repo import test_duel
from src.framework.perception.brain.strategy.match_frame import Action_kick
from src.framework.perception.brain.strategy.robocup_common import ball_speed
from src.framework.perception.brain.strategy.utils.play_ball import studio_clearance


def pocket(side, gap):
    """A short clear lane, with a teammate beyond it and the other shoulder covered."""
    return [
        test_duel.body(-5. + gap, side, color="blue"),
        test_duel.body(-5. + .81 * gap, side * (1. + .55 * gap), 2, color="blue"),
        test_duel.body(-4.85, 1.75 * side, 3),
    ]


class StudioClearanceTest(unittest.TestCase):
    def setUp(self):
        self.scene = test_duel.StudioDuelTest()
        self.scene.setUp()

    def test_full_power_survives_a_turn_at_the_toes_but_not_a_new_blocker(self):
        self.scene.place(-4.4, 1., 0., -4., 1.)
        first = self.scene.tick(0.)
        self.assertEqual((first.skill, first.strong, first.speed), ("defensive_clear", True, ball_speed.maxSpeed))
        self.scene.tick(.06)
        self.assertTrue(self.scene.session.finalKickStep_.adopted)
        for i in range(1, 8):
            yaw = math.radians(3 * i)
            distance = .4 - .03 * i
            self.scene.place(-4. - distance * math.cos(yaw), 1. - distance * math.sin(yaw), yaw, -4., 1.)
            d = self.scene.tick(.06 * (i + 1))
            self.assertTrue(d.strong)
            self.assertAlmostEqual(d.kickHeading, first.kickHeading)
        blocked = self.scene.tick(.54, tacticalOpponents=(test_duel.body(-2., 1.),))
        self.assertFalse(blocked.strong)

    def test_last_step_rechecks_the_full_lane_and_does_not_wind_up_again(self):
        self.scene.place(-4.4, 1., 0., -4., 1.)
        self.assertTrue(self.scene.tick(0.).strong)
        self.scene.tick(.06)
        self.assertTrue(self.scene.session.finalKickStep_.adopted)
        blocked = self.scene.tick(.12, tacticalOpponents=(test_duel.body(-2., 1.),))
        self.assertFalse(blocked.strong)
        self.assertLess(blocked.speed, ball_speed.maxSpeed)
        self.assertFalse(self.scene.tick(.18).strong)

    def test_lateral_clear_reselects_only_after_half_a_second_without_progress(self):
        yaw = math.radians(65.)
        rivals = (test_duel.body(-3.85, .35), test_duel.body(-2., 1., 2))
        for advancing in (False, True):
            self.scene.setUp()
            for i in range(12):
                distance = .33 if advancing and i >= 6 else .40
                self.scene.place(-4. - distance * math.cos(yaw), 1. - distance * math.sin(yaw), yaw, -4., 1.)
                decision = self.scene.tick(i * .06, tacticalOpponents=rivals)
                self.assertEqual((decision.skill, decision.strong), ("defensive_clear", False))
                self.assertAlmostEqual(math.degrees(decision.kickHeading), 65. if advancing or i < 9 else 40.)

    def test_back_facing_clearance_confirms_reversal_but_yields_to_a_blocker(self):
        for blocked in (False, True):
            self.scene.setUp()
            for i in range(30):
                if i < 10:
                    self.scene.place(-4.65, -.02, 2.17, -5.11, .22)
                elif i < 20:
                    self.scene.place(-4.69, .04, 2.83, -5.13, .25)
                else:
                    self.scene.place(-4.76, .06, -2.74, -5.13, .25)
                rivals = (test_duel.body(-4.003, -.271),) if i >= 20 else ()
                d = self.scene.tick(.02 * i, tacticalOpponents=rivals)
                self.assertEqual(d.skill, "defensive_clear")
                self.assertGreater(d.kickHeading, 0.)
            if blocked:
                rivals = (test_duel.body(-5., 1.05, 2),)
            d = self.scene.tick(.60, tacticalOpponents=rivals)
            self.assertEqual(d.kickHeading < 0., blocked)
            d = self.scene.tick(.78, tacticalOpponents=rivals)
            self.assertLess(d.kickHeading, 0.)

    def test_short_release_accounts_for_roll_and_yields_to_a_real_block(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                self.scene.setUp()
                self.scene.place(-5.36, side, 0., -5., side)
                first = self.scene.tick(0., pocket(side, 1.25))
                self.assertEqual((first.action, first.skill, first.avoidanceSide), (Action_kick, "defensive_clear", 0))
                roll = first.speed ** 2 / (2. * self.scene.session.passRolloutDeceleration_)
                self.assertGreaterEqual(roll, .60)
                self.assertLess(roll, 1.05)
                self.assertAlmostEqual(first.target.x, -5. + roll)
                held = self.scene.tick(.06, pocket(side, 1.30))
                self.assertEqual((held.kickHeading, held.speed), (first.kickHeading, first.speed))
                blocked = self.scene.tick(.12, pocket(side, .95))
                self.assertFalse(self.scene.session.finalKickStep_.active())
                self.assertNotEqual(blocked.action, Action_kick)

    def test_tackle_keeps_one_shoulder_when_challenger_crosses_centre(self):
        for index, offset in enumerate((0., .04, -.03, .07, -.04)):
            self.scene.place(-6.34 + index * .02, .2, 0., -5.65, .2)
            decision = self.scene.tick(index * .06, [test_duel.body(-5.19, .2 + offset)])
            self.assertEqual((decision.action, decision.avoidanceSide), (Action_kick, 0))
            self.assertLess(abs(decision.kickHeading), math.radians(25.))
            if not index:
                first = decision
            self.assertAlmostEqual(first.kickHeading, decision.kickHeading)
            self.assertAlmostEqual(first.speed, decision.speed)

    def test_keeper_uses_checked_near_touch_but_stops_for_a_blocked_ball(self):
        self.scene.place(-6.36, -.1, 0., -6., -.1, keeper=3)
        for time in (0., .06, .12):
            decision = self.scene.tick(time, [test_duel.body(-5.50, -.1)])
            self.assertEqual((decision.skill, decision.avoidanceSide), ("defensive_clear", 0))
            self.assertGreater(decision.target.x, -6.)
        covered = self.scene.tick(.16, [test_duel.body(-5.75, -.1)])
        self.assertNotEqual(covered.action, Action_kick)

    def test_unconfirmed_approach_does_not_lock_the_ball(self):
        self.scene.place(-5.36, 1., 0., -5., 1.)
        for time in (0., .06, .17, .32):
            self.scene.tick(time, pocket(1, 1.25), approaching=True)
        self.assertFalse(self.scene.session.finalKickStep_.active())
        lost = self.scene.tick(.35, detected=False, known=False, ballUsable=False)
        self.assertNotEqual(lost.action, Action_kick)

    def test_non_simulated_frame_never_runs_studio_search_even_with_studio_policy(self):
        self.scene.place(-5.36, 1., 0., -5., 1., simulation=False)
        with patch.object(studio_clearance, "for_play", side_effect=AssertionError):
            self.scene.tick(0., pocket(1, 1.25))
        self.assertFalse(self.scene.session.config.studioTactics)
        self.assertIsNone(self.scene.session.finalKickStep_.studioClearStart)
