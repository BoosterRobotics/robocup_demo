"""Reproduce a contested Studio clearance with independent robot sessions."""

import unittest
from dataclasses import replace

from scripts.internal.repo import test_duel
from src.framework.perception.brain.strategy import Peer, Session, load_policy
from src.framework.perception.brain.strategy.match_frame import Action_kick
from src.framework.perception.brain.strategy.utils import set_play


class KeeperHandoffTest(unittest.TestCase):
    def start(self, platform="studio", *, second_defender=False, keeper=(-6.25, -.95, -.65),
              defender_bx=-5.50, defender=(-5.20, -1.83, 2.99), **changes):
        # Blue 1 and 5 at 638.75 s. The keeper faces upfield and wins
        # the arrival bid despite the defender being 29 cm closer.
        match = test_duel.StudioDuelTest()
        match.setUp()
        policy = load_policy(test_duel.CONFIG, platform)
        poses = {1: defender, 5: keeper}
        if second_defender:
            poses[3] = (-5.20, -.94, 2.99)
        self.sessions, self.frames, self.reports = {}, {}, {}
        self.opponents = {i: [test_duel.body(-5.48, -1.95)] for i in poses}
        self.clock = 100.
        for i, pose in poses.items():
            match.place(*pose, -5.50 if i == 5 else defender_bx, -1.36, self_id=i, keeper=5, roster=62,
                        simulation=platform != "k1", **changes)
            self.frames[i] = match.frame
            self.sessions[i] = Session(session=90 + i, policy_override=policy)
        self.tick()

    def tick(self, dt=.10, **changes):
        self.clock += dt
        ns = round(self.clock * 1e9)
        decisions, reports = {}, {}
        for i, s in self.sessions.items():
            frame = replace(self.frames[i], now=self.clock, monotonicNs=ns, refereeNs=ns,
                            packetNumber=s.sequence, **changes)
            peers = [replace(r, lag=dt) for j, r in self.reports.items() if j != i]
            decisions[i] = s.step(frame, peers, self.opponents[i])
            s.confirmSend()
            reports[i] = Peer(id_=i, receivedNs=ns, packet=decisions[i].packet)
        self.reports = reports
        return decisions

    def test_guard_yields_to_one_defender_after_radio_confirmation(self):
        self.start()
        first = self.tick()
        self.assertEqual((first[1].skill, first[5].skill), ("support", "guard"))
        self.assertEqual(first[5].owner, 1)
        self.assertFalse(self.sessions[5].outgoing.active)
        for dt in (.10, .69, .10):
            decisions = self.tick(dt)
            self.assertEqual((decisions[1].owner, decisions[5].owner), (1, 1))
            self.assertEqual((decisions[1].action, decisions[5].skill), (Action_kick, "guard"))
            self.assertGreater(decisions[1].target.x, self.frames[1].bx)
            self.assertNotEqual(decisions[1].avoidanceSide, 0)
            self.assertTrue(self.sessions[1].outgoing.active)
            self.assertFalse(self.sessions[5].outgoing.active)
        self.assertEqual(self.sessions[5].owner_reason, "keeper_handoff")
        self.assertNotEqual(self.tick(stopped=True)[1].action, Action_kick)

    def test_settled_ball_at_defender_waits_for_release_then_keeps_the_step(self):
        self.start(keeper=(-6.35, -1.36, 0.), defender=(-5.20, -1.50, 2.7))
        self.opponents = {1: [], 5: []}
        release = self.tick()
        self.assertEqual((release[1].skill, release[5].skill), ("support", "guard"))
        self.assertFalse(self.sessions[5].outgoing.active)
        for _ in range(6):
            decisions = self.tick()
            self.assertEqual((decisions[1].owner, decisions[5].owner), (1, 1))
            self.assertEqual((decisions[1].action, decisions[5].skill), (Action_kick, "guard"))
            self.assertEqual(self.sessions[5].owner_reason, "keeper_handoff")

    def test_first_touch_does_not_displace_a_near_keeper_or_change_other_platforms(self):
        for platform, x in (("studio", -6.18), ("k1", -6.35), ("mujoco", -6.35)):
            with self.subTest(platform=platform):
                self.start(platform, keeper=(x, -1.36, 0.), defender=(-5.20, -1.50, 2.7))
                self.opponents = {1: [], 5: []}
                for _ in range(4):
                    decisions = self.tick()
                    self.assertEqual((decisions[1].owner, decisions[5].owner), (5, 5))

    def test_keeper_controls_its_own_touch_and_unopposed_clearance(self):
        self.start(keeper=(-5.75, -1.36, 0.))
        self.assertEqual(self.tick()[5].action, Action_kick)
        self.start()
        self.opponents[5] = []  # The defender alone sees a challenger.
        for _ in range(3):
            decisions = self.tick()
            self.assertEqual((decisions[1].owner, decisions[5].owner), (5, 5))
            self.assertEqual(decisions[5].action, Action_kick)

    def test_no_transfer_when_two_defenders_are_close_or_keeper_is_kicking(self):
        for options in (dict(second_defender=True), dict(visualExecuting=True, kicking=True)):
            with self.subTest(options=options):
                self.start(**options)
                self.assertEqual(self.tick()[5].owner, 5)
                self.assertNotEqual(self.sessions[5].owner_reason, "keeper_handoff")

    def test_unconfirmed_or_fallen_body_cannot_trigger_a_handoff(self):
        for props in (dict(color=""), dict(color="blue"), dict(fallen=True), dict(label="FallenRobot")):
            with self.subTest(props=props):
                self.start()
                self.opponents[5] = [test_duel.body(-5.48, -1.95, **props)]
                self.assertEqual(self.tick()[5].owner, 5)

    def test_stale_or_inconsistent_reports_do_not_grant_control(self):
        self.start()
        self.assertEqual(self.tick(.85)[5].owner, 5)
        self.start(defender_bx=-5.10)
        self.assertEqual(self.tick()[5].owner, 5)

    def test_goal_threat_and_restart_take_priority(self):
        self.start(vx=-2.5, vy=.7)
        self.assertEqual(self.tick()[5].skill, "guard")
        self.assertTrue(self.sessions[5].data.keeperGoalThreat)
        self.assertNotEqual(self.sessions[5].owner_reason, "keeper_handoff")
        self.start(restart=set_play.Kind_goalKick, restartTeam=29)
        self.tick()
        self.assertNotEqual(self.sessions[5].owner_reason, "keeper_handoff")

    def test_hardware_and_other_simulators_keep_original_election(self):
        for platform in ("k1", "mujoco"):
            with self.subTest(platform=platform):
                self.start(platform)
                self.tick()
                decisions = self.tick()
                self.assertEqual((decisions[1].owner, decisions[5].owner), (5, 5))
                self.assertEqual((decisions[1].skill, decisions[5].skill), ("support", "guard"))
