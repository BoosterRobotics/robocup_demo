"""Replay goal-line, wing and support decisions with the Studio policy."""

import math
import unittest
from dataclasses import replace

from scripts.internal.repo import test_duel, test_studio_formation
from src.framework.perception.brain.strategy import Pose2D
from src.framework.perception.brain.strategy.match_frame import Action_kick
from src.framework.perception.brain.strategy.state import FlightSample
from src.framework.perception.brain.strategy.utils import bhuman_play_ball
from src.framework.perception.brain.strategy.utils.play_ball import passing, shot, types
from src.framework.perception.brain.strategy.utils.team_play import Point


class StudioPlayTest(unittest.TestCase):
    def match(self):
        game = test_duel.StudioDuelTest()
        game.setUp()
        return game

    def test_close_challenger_favors_reachable_short_turn(self):
        game = self.match()
        yaw, angle = math.radians(60.), math.radians(-40.)
        game.place(-1. - .32 * math.cos(yaw), .5 - .32 * math.sin(yaw), yaw, -1., .5)
        rival = test_duel.body(-1. + .7 * math.cos(angle), .5 + .7 * math.sin(angle))
        d = game.tick(0., [rival])
        self.assertEqual((d.skill, d.avoidanceSide), ("duel_steal", 0))
        self.assertLess(abs(d.kickHeading - yaw), math.radians(30.))
        self.assertGreater(d.target.x, game.frame.bx)

    def test_pressured_clearance_exits_box_past_central_blocker(self):
        for side in (-1, 1):
            game = self.match()
            game.place(-5.92, side * .2, 0., -5.6, side * .2)
            d = game.tick(0., [test_duel.body(-5.08, side * .2)])
            pitch = game.frame.pitch
            self.assertEqual(d.skill, "defensive_clear")
            self.assertGreater(d.target.x, -pitch.length * .5 + pitch.penaltyAreaLength)
            self.assertGreater(side * d.target.y, pitch.goalWidth * .5)

    def test_pressure_handoff_waits_for_keeper_radio_release_outside_goal_mouth(self):
        match = test_studio_formation.StudioFormationTest()
        match.start((-5.95, .2), [(.1, 1.), (-3., 1.), (-4., -.5), (-5., .3)])
        pressure = dict(tacticalOpponents=(test_duel.body(-5.54, .4),),
                        teamColors=(0,), opponentColors=(1,))
        d = match.advance(7, **pressure)
        self.assertEqual({a.owner for a in d.values()}, {5})
        self.assertGreater(d[4].target.x, match.ball[0])
        self.assertLess(d[3].target.y, d[4].target.y - .5)
        d = match.advance(1, **pressure)
        self.assertEqual((d[5].owner, d[4].owner), (4, 5))
        self.assertNotEqual(d[4].action, Action_kick)
        d = match.advance(2, **pressure)
        self.assertEqual({a.owner for a in d.values()}, {4})
        self.assertEqual(d[5].skill, "guard")
        self.assertEqual([i for i, a in d.items() if a.action == Action_kick], [4])

    def test_uncontested_keeper_keeps_ball_and_rebound_cover_expires(self):
        match = test_studio_formation.StudioFormationTest()
        match.start((-5.95, .2), [(.1, 1.), (-3., 1.), (-4., -.5), (-5., .3)])
        self.assertEqual({a.owner for a in match.advance(10).values()}, {5})
        match.ball = (-4.7, .25)
        match.advance(1)
        player = match.players[3]
        self.assertTrue(player.studioPlay.screening(player.nowSeconds, Point(*match.ball), match.pitch))
        match.advance(13)
        self.assertFalse(player.studioPlay.screening(player.nowSeconds, Point(*match.ball), match.pitch))

    def test_fast_incoming_ball_triggers_cover_only_in_studio(self):
        for simulation, vy, cover in ((True, 0., True), (True, 2., False), (False, 0., False)):
            match = test_studio_formation.StudioFormationTest()
            match.start((-1., .4), [(-1.3, .4), (2., 2.), (0., -1.), (-.5, 1.)], simulation=simulation)
            d = match.advance(10, vx=-3., vy=vy)
            player = match.players[4]
            self.assertEqual(player.studioPlay.screen_until > player.nowSeconds, cover)
            if cover:
                self.assertLess(d[3].target.x, d[4].target.x)
                self.assertLess(d[4].target.x, match.ball[0])
                self.assertGreater(d[2].target.x, 0.)
            match.advance(1, stopped=True)
            self.assertLess(player.studioPlay.screen_until, player.nowSeconds)

    def test_far_runner_second_ball_and_last_defender_are_separate(self):
        match = test_studio_formation.StudioFormationTest()
        match.start((4.2, .4), [(4., .4), (2., 2.), (0., -1.), (-2., 1.)])
        d = match.advance(30)
        self.assertGreater(d[2].target.x, match.ball[0])
        self.assertLess(d[2].target.y, -1.)
        self.assertGreater(d[3].target.y, 1.)
        self.assertLess(d[3].target.x, match.pitch.length * .5 - match.pitch.penaltyAreaLength)
        self.assertLess(d[4].target.x, 0.)

    def test_off_axis_build_up_uses_forward_receiver_but_keeps_aligned_shot(self):
        for yaw in (math.radians(60.), 0.):
            match = test_studio_formation.StudioFormationTest()
            match.start((-1., .4), [(-1.4, .4), (1.4, -.45), (-4., 1.), (-2., -1.)])
            match.poses[1] = Pose2D(-1. - .35 * math.cos(yaw), .4 - .35 * math.sin(yaw), yaw)
            d = match.advance(16)
            if yaw:
                self.assertEqual((d[1].skill, d[2].skill), ("pass", "receive"))
                self.assertGreater(d[1].target.x, 0.)
            else:
                self.assertEqual(d[1].skill, "shoot")
                run = match.players[1].studioPlay.called
                self.assertGreater(run.target.x, match.ball[0] + 1.)
                self.assertGreater(abs(run.target.y - match.ball[1]), 1.)

    def test_build_up_requires_a_winnable_executable_forward_pass(self):
        pitch = types.Field.from_pitch(self.match().frame.pitch)
        ball, mate = Point(-1., .4), types.Mate(2, Point(1.4, -.45))
        for enabled, race, reject, expected in (
            (False, 1., passing.PassReject_none, 0),
            (True, .74, passing.PassReject_none, 0),
            (True, 1., passing.PassReject_range_, 0),
            (True, 1., passing.PassReject_none, 2),
        ):
            choice = bhuman_play_ball.PlayBall().choose(
                ball, ball, .35, pitch, [mate], [], True, Point(-.5, .3), False, types.Kick,
                executable=lambda m: passing.PassDelivery(m.position, race=race, reject=reject),
                build_up=enabled)
            self.assertEqual(choice.receiver, expected)
            self.assertEqual(choice.directShotPriority, not expected)

    def test_side_challenge_does_not_add_a_walking_guard(self):
        game = self.match()
        game.place(-2.586, -3.624, 0., -2.236, -3.624)
        d = game.tick(0., tacticalOpponents=(test_duel.body(-1.856, -3.504),))
        self.assertEqual(len(game.session.world.current.opponents), 1)
        self.assertEqual((d.action, d.justHit, d.avoidanceSide), (Action_kick, True, 0))
        self.assertNotIn(d.skill, ("pass", "shoot", "duel_shot"))
        self.assertGreater(d.target.x, game.frame.bx)

    def test_tactical_gap_expires_from_real_sighting_and_never_rearms(self):
        for age, expires in ((.05, .13), (.18, .09)):
            game = self.match()
            game.place(3.6, 0., 0., 4., 0.)
            rival = replace(test_duel.body(4.53, .28), age=age)
            self.assertTrue(game.tick(0., tacticalOpponents=(rival,)).justHit)
            for t in (.03, .06):
                decision = game.tick(t)
                self.assertTrue(decision.justHit)
                self.assertEqual(decision.avoidanceSide, 0)
                self.assertAlmostEqual(game.session.world.current.opponents[0].stamp, 100. - age)
            self.assertFalse(game.tick(expires).justHit)
            self.assertFalse(game.session.world.current.opponents)

    def test_settled_side_pass_returns_motion_without_claiming_capture(self):
        for confirmed in (False, True):
            game = self.match()
            game.place(-4.03, -.69, 3.07, -4.46, -.23)
            game.tick(0., detected=False, known=False, ballUsable=False)
            plan = game.session.incomingPass_
            plan.sender, plan.token, plan.lastAnnouncement = 2, 97, 100.
            plan.origin, plan.target = Point(-6., -1.15), Point(-4.4, -.25)
            plan.confirmedFlight, plan.setPlay = confirmed, True
            plan.flyingAt, plan.nearContactAt = 99., 99.9
            for i in range(1, 6):
                sample = FlightSample(Point(-4.46, -.23), Point(), 99.99 + .05 * i)
                d = game.tick(.05 * i, flightSample=sample, age=.01)
                if i < 4 or not confirmed:
                    self.assertEqual(d.skill, "receive")
                else:
                    self.assertEqual(d.action, Action_kick)
                self.assertFalse(plan.capturedAt or game.session.data.receiveClaim)
                self.assertNotEqual(game.session.data.teamIntent.readyToken, 128 | plan.token)

    def test_emergency_replans_only_while_ball_is_stuck(self):
        for sign in (-1, 1):
            game = self.match()
            game.place(-6.62, sign * 1.59, -sign * 1.93, -6.804, sign * 1.175, keeper=3)
            first = game.tick(0.)
            for i in range(1, 10):
                d = game.tick(i * .1)
                self.assertEqual(d.skill, "goal_mouth_clear")
                self.assertGreater(d.target.x, game.frame.bx)
                self.assertGreaterEqual((d.target.y - game.frame.by) * sign, 0.)
            self.assertGreater(abs(d.kickHeading - first.kickHeading), math.radians(17.))
            game.tick(1., vx=1.)
            self.assertEqual(game.session.studioPlay.stalled_for, 0.)
            self.assertIsNone(game.session.studioPlay.failed_heading)

    def test_post_handoff_waits_for_keeper_release(self):
        match = test_studio_formation.StudioFormationTest()
        match.start((-6.804, -1.175), [(-3.2, 1.1), (-4., 1.), (-6.27, -.6), (-1., 1.)])
        match.poses[5] = Pose2D(-6.62, -1.59, 1.93)
        d = match.advance(8)
        self.assertEqual((d[3].owner, d[5].owner), (5, 5))
        self.assertNotEqual(d[3].action, Action_kick)
        d = match.advance(6)
        self.assertEqual((d[3].owner, d[5].owner), (3, 3))
        self.assertEqual(d[5].skill, "guard")
        self.assertEqual([i for i, action in d.items() if action.action == Action_kick], [3])
        match.advance(1, stopped=True)
        self.assertFalse(match.players[5].studioPlay.active)

    def test_counterpress_screens_goal_and_leaves_an_outlet(self):
        match = test_studio_formation.StudioFormationTest()
        match.start((-2.236, -3.624), [(-.9, 2.1), (-4., 1.1), (-2.5, -3.4), (-1.4, -1.8)])
        d = match.advance(10, tacticalOpponents=(test_duel.body(-2.2, -3.59),),
                          teamColors=(0,), opponentColors=(1,))
        self.assertEqual({a.owner for a in d.values()}, {3})
        self.assertGreater(d[1].target.x, 0.)
        self.assertLess(abs(d[2].target.y), .5)
        self.assertLess(d[4].target.x, match.ball[0])
        self.assertAlmostEqual(d[4].target.y / (d[4].target.x + 7.), match.ball[1] / (match.ball[0] + 7.))
        match.advance(20)
        self.assertLess(match.players[4].studioPlay.screen_until, match.players[4].nowSeconds)

    def test_kickoff_follow_up_is_infield_and_preserves_defender(self):
        match = test_studio_formation.StudioFormationTest()
        match.start((-1.12, 2.68), [(0., 0.), (-1., 2.33), (-4., 0.), (-2., -1.)])
        for state in (1, 2, 3):
            match.advance(4, kickingTeam=1, state=state)
        d = match.advance(15)
        self.assertEqual(d[2].owner, 2)
        self.assertGreater(d[2].target.x, match.ball[0])
        self.assertLess(abs(d[2].target.y), abs(match.ball[1]))
        self.assertLess(d[1].target.x, match.ball[0])
        self.assertGreater(d[4].target.x, 0.)
        self.assertLess(match.players[3].data.supportTarget.x, -2.5)
        match.advance(1, restart=1, kickingTeam=2)
        self.assertLess(match.players[2].studioPlay.opening_until, 0.)

    def test_shoot_away_from_keeper_and_send_one_rebound_runner(self):
        match = test_studio_formation.StudioFormationTest()
        match.start((4.5, .5), [(-2.5, .35), (4.2, .5), (1., 1.), (-1.5, -1.)])
        pitch = types.Field.from_pitch(match.pitch)
        for sign in (-1, 1):
            rival = types.Obstacle(Point(6.35, sign * .18), .50)
            kick = shot.shot(Point(4., 0.), pitch, [rival], True, physical=True, studio=True)
            self.assertLess(kick.target.y * sign, -.70)
            self.assertLess(abs(kick.target.y), pitch.goalWidth * .5 - pitch.postRadius)
        d = match.advance(16)
        self.assertEqual([i for i in (1, 3, 4) if d[i].target.x > match.ball[0]], [3])
        self.assertLess(d[3].target.y, -1.)

    def test_narrow_window_only_rewards_an_executable_pass(self):
        pitch = types.Field.from_pitch(self.match().frame.pitch)
        mate = types.Mate(2, Point(5., -1.))
        for reject in (passing.PassReject_none, passing.PassReject_range_):
            choice = bhuman_play_ball.PlayBall().choose(
                Point(4., 1.), Point(4., 1.), .4, pitch, [mate], [], True, Point(4.5, .8),
                False, types.Kick, executable=lambda m: passing.PassDelivery(m.position, race=1., reject=reject),
                narrow_window=True)
            self.assertEqual(choice.receiver, 2 if reject == passing.PassReject_none else 0)
