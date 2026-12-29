"""Studio last-step continuity and progress-based approach recovery."""

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

from scripts.internal.repo import test_duel
from src.framework.perception.brain.strategy.match_frame import Action_kick, Action_walk
from src.framework.perception.brain.strategy.utils import team_play
from src.framework.perception.brain.strategy.utils.play_ball import studio_duel


class StudioCloseDuelTest(unittest.TestCase):
    def setUp(self):
        self.game = test_duel.StudioDuelTest()
        self.game.setUp()

    def turn(self, i, *, returning=False, extra=(), **changes):
        # Geometry from blue 2 near 08:30, with a single stationary challenger.
        pose = (-1.1953, 2.5251, 2.1885) if i < 4 or returning else (-1.181, 2.6464, 2.7648)
        self.game.place(*pose, -1.37, 2.73)
        return self.game.tick(.06 * i, [test_duel.body(-.668, 2.903), *extra], **changes)

    def test_one_frame_reversal_at_end_of_support_step(self):
        for i in range(7):
            self.assertEqual(self.turn(i).skill, "duel_steal")
        first = self.game.previous
        original = self.game.session.playBall_.duelPose.updatedAt
        held = self.turn(7)
        self.assertEqual((held.action, held.skill, held.avoidanceSide), (Action_kick, "duel_steal", 0))
        self.assertAlmostEqual(held.kickHeading, first.kickHeading)
        self.assertAlmostEqual(held.speed, first.speed)
        self.assertFalse(self.game.session.finalKickStep_.active())
        self.assertEqual(self.game.session.playBall_.duelPose.updatedAt, original)
        self.assertLessEqual(abs(self.turn(8, returning=True).kickHeading - held.kickHeading),
                             math.radians(15.) + 1e-6)

    def test_consistent_new_direction_is_released_after_confirmation(self):
        for i in range(10):
            d = self.turn(i)
            self.assertGreater(d.kickHeading, 0.)
        new = self.turn(10)
        self.assertEqual(new.skill, "duel_clear")
        self.assertLess(new.kickHeading, math.radians(-60.))

    def test_old_lane_blocked_or_motion_not_executing(self):
        for change in (dict(extra=[test_duel.body(-1.10, 3.12, 2, color="blue")]),
                       dict(approaching=True), dict(ballMisses=1)):
            with self.subTest(change=change):
                self.setUp()
                for i in range(7):
                    self.turn(i)
                self.assertLess(self.turn(7, **change).kickHeading, 0.)

    def test_pose_jump_cancels_the_issued_aim(self):
        for i in range(7):
            self.turn(i)
        self.assertNotEqual(self.turn(7, poseJump=True).action, Action_kick)
        self.assertIsNone(self.game.session.studioDuel)

    def test_small_correction_updates_the_held_direction_and_power(self):
        bx, by = -.4825, 2.0179
        decisions = []
        for count, yaw, x, y in ((5, 1.49, .33, 2.15), (3, 1.08, .37, 2.26), (6, .85, .39, 2.25)):
            self.game.place(bx - .25 * math.cos(yaw), by - .25 * math.sin(yaw), yaw, bx, by)
            for _ in range(count):
                decisions.append(self.game.tick(len(decisions) * .095, [test_duel.body(x, y)]))
        self.assertNotAlmostEqual(decisions[0].length, decisions[9].length)
        for d in decisions[10:12]:
            self.assertAlmostEqual(d.kickHeading, decisions[9].kickHeading)
            self.assertAlmostEqual(d.length, decisions[9].length)
        self.assertNotAlmostEqual(decisions[12].kickHeading, decisions[9].kickHeading)

    def test_ball_motion_and_session_boundaries_discard_the_anchor(self):
        self.turn(0)
        state = self.game.session.studioDuel
        frame = replace(self.game.frame, now=100.06, kicking=True, visualAcknowledged=True,
                        visualExecuting=True, requestNs=100_030_000_000)
        for change in (dict(simulation=False), dict(now=99.), dict(now=100.31), dict(restart=2),
                       dict(visualCancelPending=True), dict(adoptedToken=1), dict(odomKey=(1, 2)),
                       dict(vx=.60), dict(by=frame.by-.19), dict(rx=.66), dict(detected=False),
                       dict(age=.20), dict(stopped=True), dict(keeper=frame.self_id)):
            with self.subTest(change=change):
                self.assertFalse(replace(state).advance(replace(frame, **change)))
        self.assertTrue(state.advance(replace(frame, rx=.55, ry=0.)))

    def test_setup_stall_uses_a_checked_short_exit_before_resuming_shot(self):
        self.game.place(.93, .50, -1.08, 1., 0.)
        rival = test_duel.body(.60, .20)
        for i in range(7):
            d = self.game.tick(i * .12, [rival])
            self.assertEqual((d.skill, d.avoidanceSide), ("duel_shot", 1))
            self.assertEqual(self.game.session.studioDuel.stalled, i >= 5)
        for i in range(7, 18):
            d = self.game.tick(i * .12, [rival])
            self.assertEqual((d.action, d.skill, d.avoidanceSide), (Action_kick, "duel_steal", 0))
            self.assertTrue(d.justHit)
            self.assertGreater(d.target.x, self.game.frame.bx)
            self.assertLess(abs(team_play.angle(d.kickHeading - self.game.frame.pose.theta)), .10)
            self.assertLess(d.speed, 3.4)
        for i in range(18, 22):
            d = self.game.tick(i * .12, [test_duel.body(.3, .8)])
        self.assertIn(d.skill, ("duel_shot", "shoot"))
        self.assertEqual(d.avoidanceSide, 0)

    def test_physical_obstruction_blocks_then_releases_when_the_lane_opens(self):
        self.game.place(-.48, 0., 0., 0., 0.)
        body = test_duel.body(-.29, .22)
        for i in range(10):
            d = self.game.tick(i * .125, [body])
            self.assertNotEqual(d.avoidanceSide, 0)
        for i in range(10, 14):
            d = self.game.tick(i * .125, [body], visualCancelPending=i == 11)
            if i == 11:
                self.assertEqual(d.skill, "hold")
                continue
            self.assertEqual((d.action, d.skill), (Action_walk, "duel_block"))
            self.assertAlmostEqual(d.target.x, -.30)
        for i in range(14, 17):
            d = self.game.tick(i * .125, [test_duel.body(.7, .5)])
        self.assertEqual((d.action, d.avoidanceSide), (Action_kick, 0))

    def test_progress_is_measured_against_the_same_setup_in_simulation_time(self):
        self.game.place(-.6, 0., 0., 0., 0.)
        frame = replace(self.game.frame, now=100., kicking=True, visualAcknowledged=True)
        state = studio_duel.CloseDuel(frame.now, frame.odomKey, (0., 0.), 0.)
        state.measure(frame)
        for t in (.1, .2, .3, .4, .5):
            self.assertTrue(state.advance(replace(frame, now=100.+t, monotonicNs=1)))
        self.assertTrue(state.stalled)
        self.assertTrue(state.advance(replace(frame, now=100.6, rx=.54)))
        self.assertFalse(state.stalled)
        for i, distance in enumerate((.60, .54, .60, .54, .60)):
            self.assertTrue(state.advance(replace(frame, now=100.7+i*.1, rx=distance)))
        self.assertTrue(state.stalled)
        self.assertAlmostEqual(state.progress_at, 100.6)

    def test_detour_changes_do_not_reset_timer_and_real_frame_clears_it(self):
        self.game.place(-.80, 0., 0., .10, 0.)
        rival = test_duel.body(-.30, .15)
        for i in range(6):
            decision = self.game.tick(.12*i, [rival])
        state = self.game.session.studioDuel
        self.assertTrue(state.stalled)
        alternative = replace(decision, kickHeading=1.2, skill="duel_steal", avoidanceSide=1)
        saved = studio_duel.remember(self.game.session, self.game.frame, alternative)
        self.assertIs(saved, state)
        self.assertEqual(saved.progress_at, 100.)
        with (patch.object(studio_duel, "remember", side_effect=AssertionError),
              patch.object(studio_duel.CloseDuel, "advance", side_effect=AssertionError),
              patch.object(studio_duel.CloseDuel, "select", side_effect=AssertionError)):
            self.game.tick(.72, [rival], simulation=False)
            self.assertIsNone(self.game.session.studioDuel)

    def test_disabled_studio_policy_keeps_original_decisions(self):
        self.game.session.policy_override = replace(self.game.policy, studio_tactics=False)
        with patch.object(studio_duel, "remember", side_effect=AssertionError):
            for i in range(8):
                self.turn(i)
        self.assertIsNone(self.game.session.studioDuel)
