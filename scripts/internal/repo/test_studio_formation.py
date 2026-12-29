"""Open-play support with five independent sessions exchanging actual radio packets."""

import math
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts.examples.decision import adult_pitch
from scripts.examples.kickoff import PLAYING, observation
from scripts.internal.repo.test_duel import body
from src.framework.perception.brain.strategy import Peer, Pose2D, Session, load_policy
from src.framework.perception.brain.strategy.match_frame import Action_kick
from src.framework.perception.brain.strategy.utils import formation, set_play, team_play, team_world
from src.framework.perception.brain.strategy.utils.play_ball import passing

CONFIG = Path(__file__).resolve().parents[3] / "config"


class StudioFormationTest(unittest.TestCase):
    def start(self, ball, positions, *, simulation=True):
        self.pitch = adult_pitch()
        self.policy = load_policy(CONFIG, "studio")
        self.simulation = simulation
        self.ball = ball
        self.poses = {
            i: Pose2D(x, y, math.atan2(ball[1] - y, ball[0] - x))
            for i, (x, y) in enumerate([*positions, (-6.3, 0.)], 1)
        }
        self.players = {i: Session(session=10 + i, policy_override=self.policy) for i in self.poses}
        self.reports = {}
        self.tick = 0

    def advance(self, ticks, **changes):
        bx, by = self.ball
        for _ in range(ticks):
            decisions, reports = {}, {}
            for i, session in self.players.items():
                pose = self.poses[i]
                c, s = math.cos(pose.theta), math.sin(pose.theta)
                dx, dy = bx - pose.x, by - pose.y
                frame = replace(
                    observation(i, pose, self.tick, PLAYING, self.pitch),
                    simulation=self.simulation, roster=62, keeper=5, kickingTeam=255, secondary=0,
                    bx=bx, by=by, rx=dx * c + dy * s, ry=dy * c - dx * s,
                )
                peers = [r for j, r in self.reports.items() if j != i]
                decisions[i] = session.step(replace(frame, **changes), peers)
                session.confirmSend()
                reports[i] = Peer(id_=i, lag=.1, receivedNs=frame.monotonicNs, packet=decisions[i].packet)
            self.reports = reports
            self.tick += 1
        return decisions

    def test_clearance_has_a_midfielder_and_a_second_outlet(self):
        # Rounded poses from the Studio touchline clearance at 99 s.
        self.start((-3.2, -4.1), [(-.9, 2.1), (2., 0.), (-1.8, .3), (-3.2, -3.4)])
        decisions = self.advance(9)
        mid, forward = decisions[1], decisions[2]
        self.assertEqual((mid.owner, forward.owner), (4, 4))
        self.assertEqual((mid.skill, forward.skill, decisions[5].skill), ("support", "support", "guard"))
        self.assertLess(mid.target.y, 0.)
        self.assertLess(math.dist(self.ball, (mid.target.x, mid.target.y)),
                        passing.passDeliveryMaxTravel(self.policy.pass_deceleration))
        self.assertLess(forward.target.x, self.poses[2].x - .4)
        self.assertGreater(forward.target.x, mid.target.x + 1.)

    def test_owner_calls_one_second_striker_then_hands_over_a_loose_ball(self):
        self.start((0., 0.), [(-2.5, .35), (-.35, 0.), (0., 1.), (-1.5, -1.)])
        free = self.advance(12)
        contested = self.advance(6, tacticalOpponents=(body(.6, .1),),
                                 teamColors=(0,), opponentColors=(1,))
        self.assertEqual({d.owner for d in contested.values()}, {2})
        self.assertEqual([i for i, d in contested.items() if d.action == Action_kick], [2])
        self.assertEqual([i for i in (1, 3, 4) if contested[i].target.x > 0.], [3])
        runner = contested[3].target
        self.assertLess(runner.x, free[3].target.x)
        self.assertGreater(abs(runner.y), 1.)
        self.assertEqual(contested[3].skill, "support")
        self.assertEqual(self.players[2].outgoing.intent.offerTo, 0)
        self.assertFalse(self.players[2].outgoing.status.passOriginValid)
        self.ball = runner.x, runner.y
        self.poses[3] = Pose2D(runner.x - .35, runner.y, 0.)
        released = self.advance(6)
        self.assertEqual({d.owner for d in released.values()}, {3})
        self.assertEqual([i for i, d in released.items() if d.action == Action_kick], [3])
        self.assertEqual(self.players[3].studioPlay.called.runner, 2)

    def test_clearance_runner_stays_off_ray_then_tracks_measured_flight(self):
        self.start((-3.2, -4.1), [(-.9, 2.1), (2., 0.), (-1.8, .3), (-3.2, -3.4)])
        setup = self.advance(12)
        call = self.players[4].studioPlay.called
        self.assertTrue(call.clearance)
        self.assertEqual(call.runner, 2)
        self.assertEqual(setup[4].skill, "defensive_clear")
        self.assertAlmostEqual(setup[2].target.y, call.target.y, delta=.01)
        self.assertGreater(formation.lineDistance(setup[2].target, call.origin, setup[4].target), .8)
        for i in range(1, 7):
            self.ball = -3.2 + .24 * i, -4.1 + .025 * i
            receiving = self.advance(1, vx=2.3, vy=.25)
            target = receiving[2].target
            self.assertEqual(receiving[2].skill, "support")
            self.assertAlmostEqual(target.y, self.ball[1] + .25 * (target.x - self.ball[0]) / 2.3)
            self.assertFalse(self.players[2].data.receiveActive)
        self.advance(1, stopped=True)
        self.assertIsNone(self.players[2].studioPlay.following)
        self.assertIsNone(self.players[4].studioPlay.called)

    def test_addressed_pass_and_non_studio_never_carry_a_run(self):
        self.start((-3., 0.), [(-3.4, 0.), (1., .7), (-4., 1.), (-1.5, -1.)])
        decisions = self.advance(12)
        out = self.players[1].outgoing
        self.assertEqual((decisions[1].skill, decisions[2].skill), ("pass", "receive"))
        self.assertEqual(out.intent.offerTo, 2)
        self.assertNotEqual(out.intent.targetX, team_play.studioRunMarker)
        self.assertTrue(out.status.passOriginValid)
        for platform in ("k1", "mujoco"):
            self.start((0., 0.), [(-2.5, .35), (-.35, 0.), (0., 1.), (-1.5, -1.)],
                       simulation=platform != "k1")
            for session in self.players.values():
                session.policy_override = load_policy(CONFIG, platform)
            self.advance(12)
            for session in self.players.values():
                self.assertFalse(session.config.studioTactics)
                self.assertNotEqual(session.outgoing.intent.targetX, team_play.studioRunMarker)

    def test_forward_keeps_the_ball_while_midfielders_split_then_settle(self):
        self.start((3., 0.), [(-2.5, .35), (2.6, 0.), (0., 1.), (-1.5, -1.)])
        decisions = self.advance(24)
        slots = {team_play.slot(p.data.teamIntent): i for i, p in self.players.items() if i != 5}
        self.assertEqual(slots, {0: 1, 1: 2, 2: 3, 3: 4})
        self.assertEqual({d.owner for d in decisions.values()}, {2})
        self.assertFalse(self.players[1].positionRole_.receiving_run)
        high, deep = decisions[3], decisions[4]
        self.assertEqual((high.skill, deep.skill), ("support", "support"))
        self.assertGreater(high.target.x, self.ball[0] + .5)
        self.assertGreater(high.target.y, 1.)
        self.assertLess(deep.target.y, -1.)
        self.assertLess(deep.target.x, self.ball[0] - 1.)
        for i in (3, 4):
            target = decisions[i].target
            self.poses[i] = Pose2D(target.x, target.y, math.atan2(-target.y, 3. - target.x))
        settled = self.advance(32)
        self.assertEqual((settled[3].skill, settled[4].skill), ("hold", "hold"))

    def test_studio_tactic_requires_sustained_progress_and_recovers(self):
        tactic = team_world.Tactic()
        for t, x, expected in [(0., 1.01, 1), (1.4, 1.01, 1), (1.5, 1.01, 2),
                               (2., 5., 2), (5., 5., 2), (6., -.9, 2), (7., -1.1, 2), (8.5, -1.1, 1)]:
            self.assertEqual(tactic.update(4, True, x, 7., t, studio=True), expected)
        self.assertEqual(team_world.Tactic(2).update(2, True, 4., 7., 0., studio=True), 1)

    def test_real_frame_keeps_original_tactics_even_with_studio_policy(self):
        self.start((4., 0.), [(-2.5, .35), (3.6, 0.), (0., 1.), (-1.5, -1.)], simulation=False)
        with patch.object(formation, "_studio_base", side_effect=AssertionError):
            self.advance(41)
        self.assertEqual({p.data.teamCoordination.assignedTactic for p in self.players.values()}, {3})

    def test_restart_and_stop_do_not_start_a_run(self):
        self.start((3., 0.), [(-2.5, .35), (2.6, 0.), (0., 1.), (-1.5, -1.)])
        self.advance(20)
        with patch.object(formation, "_studio_base", side_effect=AssertionError):
            self.advance(3, stopped=True)
            self.advance(4, restart=set_play.Kind_throwIn, restartTeam=1, kickingTeam=1, secondary=12)
