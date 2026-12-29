"""Studio K1 support-step geometry and the open-play motion handoff."""

import math
import unittest
from dataclasses import replace

from scripts.internal.repo import test_duel
from src.framework.perception.brain.strategy import Pose2D, Session, actions, load_policy
from src.framework.perception.brain.strategy.match_frame import Action_kick, Decision
from src.framework.perception.brain.strategy.utils import visual_avoidance as avoidance
from src.framework.perception.brain.strategy.utils.play_ball import studio_duel
from src.framework.perception.brain.strategy.utils.play_ball.contact_step import studioEarlyContact
from src.framework.perception.brain.strategy.utils.team_play import Point


class StudioContactTest(unittest.TestCase):
    def test_early_contact_and_close_block_are_studio_only(self):
        for platform, simulation, enabled in (
            ("studio", True, True), ("studio", False, False), ("k1", False, False), ("mujoco", True, False)
        ):
            with self.subTest(platform=platform, simulation=simulation):
                game = test_duel.StudioDuelTest()
                game.setUp()
                game.session = Session(session=42, policy_override=load_policy(test_duel.CONFIG, platform))
                yaw = math.radians(50.)
                game.place(1. - .72 * math.cos(yaw), -.72 * math.sin(yaw), yaw, 1., 0., simulation=simulation)
                shot = game.tick(0.)
                self.assertEqual(shot.justHit, enabled)
                if enabled:
                    self.assertEqual(shot.skill, "shoot")
                self.assertEqual(game.session.config.studioTactics, enabled)
                frame = replace(game.frame, pose=Pose2D())
                block = Decision(skill="duel_block", target=Pose2D(.06, 0., 0.))
                actions.paceWalk(block, frame, game.session.data, studio=game.session.config.studioTactics)
                self.assertEqual(block.velocity.vx > 0., enabled or not simulation)

    def test_settled_reception_keeps_the_shot_direction_and_checks_live_vision(self):
        game = test_duel.StudioDuelTest()
        game.setUp()
        game.place(-.51, 2.63, -1.44, -.56, 2.43)
        game.session.incomingPass_.nearContactAt = 99.94
        game.session.incomingPass_.flyingAt = 98.
        first = game.tick(0.)
        self.assertEqual((first.action, first.skill, first.justHit), (Action_kick, "shoot", True))
        self.assertAlmostEqual(game.tick(.06).kickHeading, first.kickHeading)
        frame = replace(game.frame, now=100.06)
        for changes in (dict(age=.2), dict(vx=.6), dict(restart=2), dict(visualCancelPending=True),
                        dict(ballMisses=1), dict(stopped=True), dict(adoptedToken=12)):
            with self.subTest(changes=changes):
                self.assertFalse(studio_duel.just_hit(game.session, replace(frame, **changes), "shoot"))
        game.session.restartTouch_.begin()
        self.assertFalse(studio_duel.just_hit(game.session, frame, "shoot"))

    def test_back_facing_central_exit_can_kick_before_full_alignment(self):
        for bx, skill in ((-4., "defensive_clear"), (-1., "duel_steal")):
            game = test_duel.StudioDuelTest()
            game.setUp()
            yaw = math.radians(150.)
            game.place(bx - .55 * math.cos(yaw), 1. - .55 * math.sin(yaw), yaw, bx, 1.)
            kick = game.tick(0.)
            self.assertEqual((kick.action, kick.skill, kick.justHit), (Action_kick, skill, True))
            self.assertGreater(kick.target.x, bx)

    def test_near_ball_turn_uses_direct_contact_only_for_central_long_shots(self):
        for bx, degrees, direct in ((1., 50., True), (1., 0., False), (4., 50., False)):
            match = test_duel.StudioDuelTest()
            match.setUp()
            yaw = math.radians(degrees)
            match.place(bx - .35 * math.cos(yaw), 1. - .35 * math.sin(yaw), yaw, bx, 1.)
            d = match.tick(0.)
            self.assertEqual((d.skill, d.justHit), ("shoot", direct))
            self.assertEqual(match.session.finalKickStep_.publishedMode[1], direct)

    def test_frontal_steal_with_room_stays_precise_until_the_rival_closes(self):
        match = test_duel.StudioDuelTest()
        match.setUp()
        match.place(.65, 1., 0., 1., 1.)
        for i, gap in enumerate((.48, .46, .35)):
            d = match.tick(.06 * i, tacticalOpponents=(test_duel.body(1. + gap, 1.04),))
            self.assertEqual((d.skill, d.justHit), ("duel_steal", gap < .40))

    def start_shot(self, fixture=test_duel.StudioDuelTest):
        match = fixture()
        match.setUp()
        match.place(.55, 0., 0., 1., 0.)
        self.assertEqual(match.tick(0., age=.03).skill, "shoot")
        return match

    def test_uncontested_angled_shot_stays_precise_through_the_turn(self):
        for fixture in (test_duel.StudioDuelTest, test_duel.DuelTest):
            match = fixture()
            match.setUp()
            for i, (distance, angle) in enumerate(((1.25, 45), (1.19, 45), (1.21, 20), (.50, 0))):
                yaw = math.radians(angle)
                match.place(1. - distance * math.cos(yaw), -distance * math.sin(yaw), yaw, 1., 0.)
                shot = match.tick(i * .05, approaching=i < 2)
                self.assertEqual((shot.action, shot.skill), (Action_kick, "shoot"))
                self.assertFalse(shot.justHit)
                self.assertFalse(match.session.referenceKick_.justHit)
                self.assertFalse(match.session.finalKickStep_.publishedMode[1])
                self.assertAlmostEqual(shot.kickHeading, 0.)
                self.assertAlmostEqual(shot.speed, 3.4)
            match.tick(.22, stopped=True)
            self.assertFalse(match.tick(.25).justHit)

    def test_uncontested_touchline_and_back_facing_exits_stay_precise(self):
        for pose, skill in (
            ((.65, 4.3, 0., 1., 4.3), "shoot"),
            ((-1.489, 3.026, 2.757, -1.848, 3.142), "duel_steal"),
            ((-3.783, 3.863, -2.55, -4.011, 3.866), "defensive_clear"),
        ):
            with self.subTest(skill=skill):
                match = test_duel.StudioDuelTest()
                match.setUp()
                match.place(*pose)
                decision = match.tick(0.)
                self.assertEqual((decision.action, decision.skill), (Action_kick, skill))
                self.assertFalse(decision.justHit)

    def test_only_a_recent_confirmed_challenger_allows_a_rushed_kick(self):
        rival = test_duel.body(.60, .20)
        for changes in (dict(color="blue"), dict(color=""), dict(fallen=True),
                        dict(age=.30), dict(sightings=1), dict(x=1.40)):
            with self.subTest(changes=changes):
                match = test_duel.StudioDuelTest()
                match.setUp()
                decision = match.tick(0., [replace(rival, **changes)])
                self.assertEqual(decision.action, Action_kick)
                self.assertFalse(decision.justHit)
        match = test_duel.StudioDuelTest()
        match.setUp()
        self.assertTrue(match.tick(0., [rival]).justHit)
        released = match.tick(.07)
        self.assertEqual(released.action, Action_kick)
        self.assertFalse(released.justHit)
        self.assertFalse(match.session.referenceKick_.justHit)

    def test_duel_clear_relaxes_earlier_without_waiting_for_a_contact_step(self):
        for gap in (.95, 1.05, 1.20):
            match = test_duel.StudioDuelTest()
            match.setUp()
            kick = match.tick(0., [test_duel.body(gap, .20)])
            self.assertEqual((kick.action, kick.skill, kick.justHit), (Action_kick, "duel_clear", True))
            self.assertTrue(match.session.referenceKick_.justHit)

    def test_blocked_cross_body_clear_uses_the_near_shoulder(self):
        for sign in (-1, 1):
            game = test_duel.StudioDuelTest()
            game.setUp()
            yaw = sign * math.radians(60.)
            game.place(-1. - .4 * math.cos(yaw), sign - .4 * math.sin(yaw), yaw, -1., float(sign))
            rival = test_duel.body(.05, 1.1 * sign)
            first = game.tick(0., tacticalOpponents=(rival,))
            self.assertEqual((first.action, first.skill, first.justHit), (Action_kick, "duel_steal", True))
            self.assertLess(abs(first.kickHeading - yaw), math.radians(50.))
            self.assertGreater(first.target.x, -1.)
            self.assertEqual(first.avoidanceSide, 0)
            for i in range(1, 11):
                d = game.tick(.05 * i, tacticalOpponents=(rival,))
                self.assertEqual((d.action, d.justHit), (Action_kick, True))
                self.assertAlmostEqual(d.kickHeading, first.kickHeading)

    def test_closing_rival_changes_precision_during_an_active_shot(self):
        match = test_duel.StudioDuelTest()
        match.setUp()
        for elapsed in (0., .06, .12, .18, .24):
            rival = test_duel.body(.15, 1.10 - .70 * elapsed, velocity=(0., -.70))
            shot = match.tick(elapsed, [rival])
            self.assertEqual(shot.skill, "duel_shot")
            self.assertEqual(shot.justHit, elapsed == .24)
            self.assertEqual(match.session.data.plannedKickJustHit, shot.justHit)
            self.assertEqual(match.session.finalKickStep_.publishedMode[1], shot.justHit)

    def test_pressure_cannot_override_a_pass_or_restart(self):
        match = test_duel.StudioDuelTest()
        match.setUp()
        self.assertTrue(match.tick(0., [test_duel.body(.35, 0.)]).justHit)
        frame = replace(match.frame, now=100.)
        for skill in ("pass", "duel_pass", "duel_outlet"):
            self.assertFalse(studio_duel.just_hit(match.session, frame, skill))
        for changes in (dict(restart=2), dict(kickingTeam=frame.team), dict(penalty=True),
                        dict(shootout=True), dict(detected=False), dict(age=.30)):
            self.assertFalse(studio_duel.just_hit(match.session, replace(frame, **changes), "shoot"))

    def test_uncontested_emergency_clearance_is_limited_to_goal_line_and_posts(self):
        for keeper in (1, 3):
            for bx, by, urgent in ((-6.4, .1, False), (-6.8, .1, True), (-6.7, 1.3, True)):
                with self.subTest(keeper=keeper, bx=bx, by=by):
                    match = test_duel.StudioDuelTest()
                    match.setUp()
                    match.place(bx - .35, by, 0., bx, by, keeper=keeper)
                    kick = match.tick(0.)
                    self.assertIn(kick.skill, ("defensive_clear", "goal_mouth_clear"))
                    self.assertEqual(kick.justHit, urgent)

    def test_close_follow_up_needs_a_recent_shot_towards_goal(self):
        for fixture, vx, expected in (
            (test_duel.StudioDuelTest, 0., False),
            (test_duel.StudioDuelTest, 2., True),
            (test_duel.DuelTest, 2., False),
        ):
            with self.subTest(fixture=fixture, vx=vx):
                match = fixture()
                match.setUp()
                match.place(6.1, .1, 0., 6.25, .1, vx=vx)
                self.assertFalse(match.tick(0.).justHit)
                match.place(6.1, .1, 0., 6.55, .1, vx=-.25)
                follow_up = match.tick(.20)
                self.assertEqual((follow_up.action, follow_up.skill), (Action_kick, "shoot"))
                self.assertEqual(follow_up.justHit, expected)
                match.place(6.1, .1, 0., 6.52, .1, vx=0.)
                self.assertFalse(match.tick(.70).justHit)

    def test_missed_ack_only_retries_a_recent_studio_shot(self):
        for fixture in (test_duel.StudioDuelTest, test_duel.DuelTest):
            match = self.start_shot(fixture)
            self.assertFalse(match.tick(.05).justHit)
            match.frame = replace(match.frame, now=100.10, kicking=True, visualAcknowledged=False)
            retry = match.session.step(match.frame)
            self.assertEqual(retry.action == Action_kick, match.simulation)
            if match.simulation:
                expired = match.session.step(replace(match.frame, now=100.21))
                self.assertNotEqual(expired.action, Action_kick)

    def test_only_studio_can_finish_the_same_hidden_shot(self):
        match = self.start_shot()
        heading = match.previous.kickHeading
        for elapsed in (.20, .46, .50, .70):
            held = match.tick(elapsed, age=.03 + elapsed, detected=False)
            self.assertEqual((held.action, held.skill), (Action_kick, "shoot"))
            self.assertAlmostEqual(held.kickHeading, heading)
        self.assertNotEqual(match.tick(.73, age=.76, detected=False).action, Action_kick)
        self.assertEqual(match.session.kickObservationGate, "lost")
        hardware = self.start_shot(test_duel.DuelTest)
        self.assertNotEqual(hardware.tick(.50, age=.53, detected=False).action, Action_kick)

    def test_hidden_shot_requires_current_confirmation_and_a_clear_ray(self):
        for changes in (
            {"ballMisses": 1}, {"poseJump": True}, {"visualCancelPending": True},
            {"approaching": True}, {"stopped": True}, {"ballUsable": False},
            {"vx": .36}, {"obstacles": [test_duel.body(1.43, 0.)]}, {"ballOut": True},
            {"bx": 1.12}, {"rx": .8}, {"adoptedToken": 2},
        ):
            with self.subTest(changes=changes):
                match = self.start_shot()
                self.assertEqual(match.tick(.50, age=.53, detected=False).action, Action_kick)
                decision = match.tick(.55, age=.58, detected=False, **changes)
                self.assertNotEqual(decision.action, Action_kick)

    def test_clearance_uses_the_open_foot_path_before_ack(self):
        # A rival beside the left foot intersects the 40 cm setup ray.
        # Waiting for the kick policy to start before yielding that ray
        # would leave the controller walking on every frame.
        match = test_duel.StudioDuelTest()
        match.setUp()
        yaw = math.radians(65.)
        rival = test_duel.body(-3.6, -1.3)
        for i in range(10):
            # The current approach must make progress during the support step.
            distance = .72 - i * .008
            match.place(-3. - distance * math.cos(yaw), -1. - distance * math.sin(yaw), yaw, -3., -1.)
            decision = match.tick(i * .03, [rival])
            self.assertEqual((decision.action, decision.skill, decision.avoidanceSide),
                             (Action_kick, "defensive_clear", 0))
            self.assertTrue(match.session.finalKickStep_.active())
            self.assertEqual(match.session.finalKickStep_.adopted, i > 0)
        blocked = match.tick(.30, [rival, test_duel.body(-3.15, -1.3, 2, fallen=True)])
        self.assertTrue(blocked.action != Action_kick or blocked.avoidanceSide != 0)

    def test_unacknowledged_step_cannot_renew_its_exemption(self):
        match = test_duel.StudioDuelTest()
        match.setUp()
        yaw = math.radians(65.)
        match.place(-3. - .72 * math.cos(yaw), -1. - .72 * math.sin(yaw), yaw, -3., -1.)
        rivals = [test_duel.body(-3.6, -1.3)]
        first = match.tick(0., rivals, approaching=True)
        self.assertEqual(first.avoidanceSide, 0)
        self.assertTrue(match.session.finalKickStep_.active())
        expired = match.tick(.15, rivals, approaching=True)
        self.assertFalse(match.session.finalKickStep_.active())
        self.assertTrue(expired.avoidanceSide or expired.kickHeading != first.kickHeading)

    rival = avoidance.Obstacle(Point(.195, .417), .27, .18, roughSetup=True)

    def side(self, *bodies, distance=.72, degrees=-50., goalie=False, **flags):
        options = dict(simulation=True, studioDuel=True, earlyContact=True)
        options.update(flags)
        return avoidance.walkingKickApproachSide(
            bodies, Point(distance, 0.), math.radians(degrees), goalie, **options,
        )

    def test_only_studio_can_release_an_early_setup_detour(self):
        self.assertEqual(self.side(self.rival), 0)
        for flags in (dict(earlyContact=False), dict(simulation=False), dict(studioDuel=False),
                      dict(goalie=True), dict(distance=.75), dict(degrees=-65.)):
            with self.subTest(flags=flags):
                self.assertNotEqual(self.side(self.rival, **flags), 0)
        self.assertFalse(studioEarlyContact(.72, 0., .6, 0.))
        self.assertFalse(studioEarlyContact(.72, .72, 1.35, 0.))

    def test_both_the_approach_and_the_turn_need_foot_clearance(self):
        for center in (Point(.19, .20), Point(.19, .39), Point(.24, .417)):
            # Direct obstruction, outside edge of the sole, final turn.
            with self.subTest(center=center):
                self.assertNotEqual(self.side(replace(self.rival, center=center)), 0)
        for changes in (dict(fallen=True), dict(fixed=True), dict(roughSetup=False), dict(vy=-.4)):
            with self.subTest(changes=changes):
                self.assertNotEqual(self.side(replace(self.rival, **changes)), 0)
        self.assertEqual(self.side(self.rival, replace(self.rival, center=Point(.19, -.41))), 2)


if __name__ == "__main__":
    unittest.main()
