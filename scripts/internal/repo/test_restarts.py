"""Compare K1 and Studio tactics with identical observations and live peer reports."""

import unittest
from dataclasses import replace
from math import cos, sin, hypot, radians, sqrt
from pathlib import Path
from unittest.mock import patch

import src.param as param
from scripts.examples.decision import adult_pitch
from scripts.examples.kickoff import PLAYING, READY, RECEIVER, SET, TAKER, observation
from scripts.internal.repo.test_duel import body
from src.framework.perception.brain.strategy import Peer, Pose2D, Session
from src.framework.perception.brain.strategy.policy import DEFAULT, load_policy
from src.framework.perception.brain.strategy.utils import set_play


def session(number, simulation):
    policy = (
        load_policy(Path(__file__).resolve().parents[3] / "config", "studio")
        if simulation
        else replace(DEFAULT, coordinate_claims=True, opening_tolerance=True)
    )
    return Session(session=number, policy_override=policy)


def exchanges(simulation, poses, states, *, restart=0, ball=(0.0, 0.0), drop_reply=False):
    players = {n: session(n, simulation) for n in poses}
    inbox = {}
    for tick, state in enumerate(states):
        outgoing = {}
        for number, player in players.items():
            pose = poses[number]
            dx, dy = ball[0] - pose.x, ball[1] - pose.y
            frame = observation(number, pose, tick, state, adult_pitch())
            frame = replace(
                frame,
                simulation=simulation,
                restart=restart,
                restartTeam=1 if restart else None,
                secondary=50 if restart else frame.secondary,
                bx=ball[0],
                by=ball[1],
                rx=dx * cos(pose.theta) + dy * sin(pose.theta),
                ry=dy * cos(pose.theta) - dx * sin(pose.theta),
            )
            decision = player.step(frame, inbox.get(number, ()))
            if state == READY:
                poses[number] = decision.target
            player.confirmSend()
            if number == TAKER:
                taker_decision = decision
            elif drop_reply and state == PLAYING:
                continue
            other = RECEIVER if number == TAKER else TAKER
            outgoing[other] = [Peer(id_=number, lag=0.1, receivedNs=frame.monotonicNs, packet=decision.packet)]
        inbox = outgoing
        yield players[TAKER], taker_decision


class RestartTest(unittest.TestCase):
    def test_deep_throw_releases_along_strip_only_when_open(self):
        for side in (-1, 1):
            for platform, blocked in (("studio", False), ("studio", True), ("k1", False), ("mujoco", False)):
                with self.subTest(side=side, blocked=blocked, platform=platform):
                    policy = load_policy(Path(__file__).resolve().parents[3] / "config", platform)
                    player = Session(session=1, policy_override=policy)
                    pose = Pose2D(-7.444, side * 4.639, -side * .157)
                    marker = (-6.51, 4.13) if blocked else (-5.135, 3.845)
                    rivals = (body(marker[0], side * marker[1], 4), body(-2.31, side * 2.727, 5))
                    for tick in range(51):
                        frame = replace(
                            observation(1, pose, tick, PLAYING, adult_pitch()),
                            simulation=platform != "k1", keeper=5, roster=62, restart=set_play.Kind_throwIn,
                            restartTeam=1, secondary=50, bx=-6.95, by=side * 4.45,
                            rx=.517, ry=-side * .11, teamColors=(0,), opponentColors=(1,),
                        )
                        decision = player.step(frame, obstacles=rivals)
                        player.confirmSend()
                        if decision.speed:
                            break
                    if blocked or platform != "studio":
                        self.assertEqual((decision.speed, player.restart_.restartGate), (0., "no_safe_outlet"))
                        continue
                    self.assertEqual((decision.skill, decision.token, decision.justHit), ("pass", 0, False))
                    self.assertAlmostEqual(decision.speed, .75)
                    roll = hypot(decision.target.x - frame.bx, decision.target.y - frame.by)
                    self.assertGreater(decision.target.x, frame.bx + .9)
                    for offset in (-10, 0, 10):
                        end = side * (frame.by + roll * sin(decision.kickHeading + radians(offset)))
                        self.assertGreater(end, frame.pitch.penaltyAreaWidth / 2.)
                        self.assertLess(end, abs(frame.by))

    def test_studio_compares_an_open_shot_with_a_short_pass(self):
        for simulation in (False, True):
            poses = {TAKER: Pose2D(2.55, 0.), RECEIVER: Pose2D(4., 1.5)}
            rounds = exchanges(simulation, poses, [PLAYING] * 8, restart=set_play.Kind_direct, ball=(3., 0.))
            player, _ = list(rounds)[-1]
            plan = player.restart_
            self.assertEqual((plan.receiver, plan.direct), (0, True) if simulation else (RECEIVER, False))

    @patch.object(param, "STUDIO_PREFER_SET_PLAY_PASS", True)
    def test_short_outlets(self):
        for kind, ball, offset in (
            (set_play.Kind_direct, (3.0, 0.0), (1.0, 1.5)),
            (set_play.Kind_throwIn, (1.0, 4.45), (1.0, -1.5)),
            (set_play.Kind_goalKick, (-5.95, 0.0), (1.75, 1.5)),
            (set_play.Kind_corner, (6.85, 4.35), (-1.0, -1.7)),
        ):
            with self.subTest(kind=kind):
                targets = []
                for simulation in (False, True):
                    poses = {
                        TAKER: Pose2D(ball[0] - 0.45, ball[1]),
                        RECEIVER: Pose2D(ball[0] + offset[0], ball[1] + offset[1]),
                    }
                    rounds = exchanges(simulation, poses, [PLAYING] * 8, restart=kind, ball=ball)
                    player, _ = list(rounds)[-1]
                    plan = player.restart_
                    self.assertEqual((plan.owner, plan.receiver, plan.direct), (TAKER, RECEIVER, False))
                    targets.append((plan.target.x, plan.target.y))
                self.assertEqual(*targets)

    def test_opening_requires_confirmation_or_checked_outlet(self):
        preparation = [READY] * 5 + [SET] * 2
        for lost in (False, True):
            with self.subTest(lost=lost):
                choices = []
                for simulation in (False, True):
                    poses = {TAKER: Pose2D(-1.45, -0.8), RECEIVER: Pose2D(-1.45, 2.0)}
                    rounds = exchanges(simulation, poses, preparation + [PLAYING] * 25, drop_reply=lost)
                    for tick, (player, decision) in enumerate(rounds):
                        if tick >= len(preparation) and decision.skill == "pass":
                            self.assertEqual(bool(decision.token), not lost)
                            self.assertEqual(player.openingPass_.direct, lost)
                            self.assertFalse(decision.justHit)
                            if not lost:
                                distance = hypot(decision.target.x, decision.target.y)
                                decay = .58 if simulation else .30
                                arrival_sq = .45**2 * (.55 / .30 if simulation else 1.)
                                self.assertAlmostEqual(decision.speed, sqrt(2 * decay * distance + arrival_sq))
                            if lost:
                                self.assertEqual(tick - len(preparation), 20)
                                self.assertGreater(decision.target.x, 0.0)
                            choices.append((tick, decision.target.x, decision.target.y))
                            break
                    else:
                        self.fail("No kickoff delivery")
                self.assertEqual(*choices)

    def test_prepared_opening_survives_set_to_ball_free(self):
        for simulation in (False, True):
            with self.subTest(simulation=simulation):
                player = session(TAKER, simulation)
                pose = Pose2D(-1.45, -0.8)
                for tick, state in enumerate([READY] * 5 + [SET] * 2 + [PLAYING]):
                    frame = replace(
                        observation(TAKER, pose, tick, state, adult_pitch()),
                        simulation=simulation,
                        kickingTeam=255 if state == PLAYING else 1,
                        secondary=0,
                    )
                    decision = player.step(frame)
                    player.confirmSend()
                    if state == READY:
                        pose = decision.target
                    self.assertEqual(player.outgoing.waitingForKickoff, state == SET)
                self.assertEqual(player.openingPass_.receiver, RECEIVER)
                self.assertTrue(player.openingKickoff_.playing())
                self.assertAlmostEqual(player.kickoffMemory.free_pass_until, frame.now + 2.0)
                self.assertEqual(decision.skill, "hold")

    def test_near_post_shot(self):
        headings = []
        for simulation in (False, True):
            frame = replace(
                observation(TAKER, Pose2D(6.35, 0.85), 1, PLAYING, adult_pitch()),
                simulation=simulation,
                kickingTeam=255,
                secondary=0,
                bx=6.7,
                by=0.85,
                rx=0.35,
                ry=0.0,
                age=0.03,
            )
            decision = session(TAKER, simulation).step(frame)
            self.assertEqual(decision.skill, "shoot")
            self.assertLess(decision.target.y, frame.by)
            headings.append(decision.kickHeading)
        self.assertAlmostEqual(*headings)
