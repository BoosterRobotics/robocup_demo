"""K1 and Studio decisions under pressure, without robot or Rerun dependencies."""

import math
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.examples.decision import adult_pitch
from src.framework.bhuman_backend import _approach_fields
from src.framework.context.domains.ball.state import BallState
from src.framework.context.domains.field import FieldDimensions
from src.framework.context.domains.reference import _studio_object
from src.framework.perception.brain.reference_perception.visual import VisualTracker
from src.framework.perception.brain.strategy import (
    Frame, MatchPolicy, Obstacle, Peer, Pose2D, Session, actions, ball_conflict,
)
from src.framework.perception.brain.strategy.match_frame import Action_kick, Decision
from src.framework.perception.brain.strategy.policy import DEFAULT, load_policy
from src.framework.perception.brain.strategy.receive_pass import Reception
from src.framework.perception.brain.strategy.robocup_common import ball_speed
from src.framework.perception.brain.strategy.state import FlightSample
from src.framework.perception.brain.strategy.utils import opening_pass, team_play, visual_avoidance
from src.framework.perception.brain.strategy.utils.play_ball import passing, shot, types
from src.framework.perception.brain.strategy.utils.play_ball.contact_step import ContactStep
from src.framework.perception.brain.strategy.utils.team_play import Point
from src.match.inputs import BallInput

CONFIG = Path(__file__).resolve().parents[3] / "config"


def body(x, y, number=1, **kwargs):
    return Obstacle(
        x, y, 0.27, 0.05, kwargs.pop("color", "red"), track_id=number, sightings=5, confidence=90.0, **kwargs
    )


class JerseyTest(unittest.TestCase):
    def see(self, tracker, stamp, *samples):
        tracker.observe_frame(samples, stamp, stamp, (0., 0., 0.), image_size=(640, 480))
        return tracker.tracks

    def test_same_silhouette_votes_once_and_adjacent_players_remain_separate(self):
        tracker = VisualTracker()
        red = dict(label="Robot", confidence=93., position=(.52, .12), bbox=(35, 30, 260, 410), color="red")
        blue = dict(red, position=(.55, .14), bbox=(45, 32, 266, 418), color="blue")
        track, = self.see(tracker, 1., (red, 2), (blue, 1))
        self.assertEqual((track.shirt, track.sightings), (0, 1))
        self.assertGreater(track.radius, .19)
        self.see(tracker, 1.04, (red, 2))
        same, = self.see(tracker, 1.08, (blue, 1))
        self.assertIs(same, track)
        self.assertNotEqual(same.shirt, 1)
        adjacent = dict(blue, bbox=(280, 28, 542, 411))
        self.assertEqual(len(self.see(tracker, 1.12, (red, 2), (adjacent, 1))), 2)

    def test_edge_crop_cannot_recolor_or_latch_a_fall_in_one_exposure(self):
        tracker = VisualTracker()
        red = dict(label="Robot", confidence=90., position=(.44, .04), bbox=(12, 50, 330, 410), color="red")
        track, = self.see(tracker, 1., (red, 2))
        edge = dict(red, bbox=(0, 100, 334, 451), color="blue")
        for t in (1.04, 1.08, 1.12, 1.16):
            self.see(tracker, t, (edge, 1))
        self.assertEqual(track.color, "red")
        wide = dict(edge, bbox=(0, 350, 340, 480))
        self.see(tracker, 1.2, (wide, 0), (wide, 0))
        self.assertEqual((track.fallen, track.source), (0., "partial"))
        self.assertGreaterEqual(track.radius, .27)
        self.see(tracker, 1.24, (wide, 0))
        self.assertGreater(track.fallen, .52)
        confirmed, = self.see(VisualTracker(), 2., (dict(wide, label="FallenRobot"), 0))
        self.assertGreater(confirmed.fallen, .52)

    def test_conflicting_crops_need_independent_exposures(self):
        tracker = VisualTracker()
        tracker.set_teams((0,), (1,))

        def see(i, shirt):
            stamp = 10. + i * .04
            obj = dict(label="Robot", confidence=90., position=(.4, .05),
                       color=("", "blue", "red")[shirt])
            tracker.observe_frame([(obj, shirt)], stamp, stamp, (0., 0., 0.))
            self.assertEqual(len(tracker.tracks), 1)
            return tracker.tracks[0].color

        for i in range(12):
            self.assertEqual(see(i, 2), "red")
        for i in range(12, 17):
            self.assertEqual(see(i, 1), "red")
        for _ in range(20):
            self.assertEqual(see(16, 1), "red")
        # A real team change passes through an anonymous physical obstacle.
        colors = [see(i, 1) for i in range(17, 28)]
        self.assertIn("", colors)
        self.assertEqual(colors[-1], "blue")
        tracker.set_teams((1,), (0,))
        self.assertEqual(tracker.tracks[0].color, "")
        self.assertEqual(see(28, 2), "red")
        self.assertEqual(see(40, 0), "")


class DuelFixture(unittest.TestCase):
    simulation = False

    def setUp(self):
        self.policy = (
            load_policy(CONFIG, "studio")
            if self.simulation
            else replace(DEFAULT, coordinate_claims=True, opening_tolerance=True)
        )
        self.session = Session(session=42, policy_override=self.policy)
        self.previous = None
        self.frame = Frame(
            simulation=self.simulation,
            pitch=adult_pitch(),
            pose=Pose2D(-0.35, 0.0, 0.0),
            rx=0.35,
            team=29,
            self_id=3,
            keeper=1,
            roster=0b11110,
            state=3,
            kickingTeam=255,
            remaining=310,
            firstHalf=True,
            regulation=True,
            known=True,
            detected=True,
            ballUsable=True,
            confidence=95.0,
            age=0.05,
            odomKey=(1, 1),
            teamColors=(0,),
            opponentColors=(1,),
        )

    def place(self, x, y, yaw, bx, by, **changes):
        dx, dy = bx - x, by - y
        self.frame = replace(
            self.frame,
            pose=Pose2D(x, y, yaw),
            bx=bx,
            by=by,
            rx=dx * math.cos(yaw) + dy * math.sin(yaw),
            ry=dy * math.cos(yaw) - dx * math.sin(yaw),
            **changes,
        )

    def tick(self, elapsed, obstacles=(), *, approaching=False, **changes):
        requested = bool(self.previous and self.previous.action == Action_kick)
        executing = requested and not approaching and not self.previous.avoidanceSide
        frame = replace(
            self.frame,
            now=100.0 + elapsed,
            kicking=requested,
            visualAcknowledged=requested,
            visualExecuting=executing,
            requestNs=int((100.0 + elapsed - 0.03) * 1e9) if executing else 0,
            startNs=100_000_000_000 if executing else 0,
            **changes,
        )
        self.previous = self.session.step(frame, obstacles=obstacles)
        return self.previous


class K1MotionTest(DuelFixture):
    """Physical K1 feedback, shirt tracking and first-touch policy."""

    def test_republished_old_plan_is_not_an_ack_for_the_new_step(self):
        self.place(-.6, 0., 0., 0., 0.)
        bodies = [body(.6, 0.)]
        self.tick(0., bodies)
        self.tick(.06, bodies, executedPlanNs=100_000_000_000)
        self.tick(.12, bodies, executedPlanNs=100_000_000_000)
        execution = self.session.duel_execution
        self.assertEqual(execution.current.stamp, 100_000_000_000)
        self.assertEqual(self.session.adoptedKick.request_ns, 100_000_000_000)
        self.tick(.15, bodies, executedPlanNs=100_001_000_000)
        self.assertIsNone(execution.current)
        self.tick(.18, bodies, executedPlanNs=100_120_000_000, odomKey=(1, 2))
        self.assertIsNone(execution.current)

    def test_contact_respects_odometry_motion_and_epoch(self):
        step = ContactStep()
        key = (7, 3)
        self.assertTrue(step.start(1., 1, Point(2., 0.), 0., odom=(.4, 0.), key=key))
        corrected = Point(2.34, 0.)
        self.assertLess(step.displacement(corrected, (.42, 0.), key, slow=True), .05)
        self.assertGreater(step.displacement(corrected, (.42, 0.), key, slow=False), .30)
        self.assertGreater(step.displacement(Point(2., 0.), (.8, 0.), key, slow=True), .30)
        self.assertTrue(math.isinf(step.displacement(corrected, (.42, 0.), (7, 4), slow=True)))

    def test_toe_crossing_requires_adoption_and_keeps_intercept_available(self):
        for x, vx, approaching, contest in (
            (0., -.70, False, True), (0., -.70, True, False),
            (0., -1.60, False, False), (-6.3, -.88, False, False),
        ):
            with self.subTest(x=x, vx=vx, approaching=approaching):
                self.session, self.previous = Session(session=42), None
                for i, distance in enumerate((.81, .63, .46, .38)):
                    self.place(x-distance, 0., 0., x, 0., vx=vx, vy=-.10)
                    d = self.tick(i*.06, [body(x+.55, .25)], approaching=approaching,
                                  executedPlanNs=100_000_000_000 + (i-1)*60_000_000 if i else None)
                    self.assertGreater(d.interceptSeconds, 0.)
                    self.assertEqual(d.duelPath == "contact", contest and i >= 2)

    def test_support_is_bound_to_inference_not_to_republication(self):
        self.place(-.32, 0., 0., 0., 0.)
        rivals = [body(.55, .25, color="")]
        self.tick(0., rivals)
        step = dict(stamp_ns=100_050_000_000, phase=.2, hz=1.6, support=1,
                    feet=[.07, .09, .06, -.09])
        self.tick(.06, rivals, executedPlanNs=100_000_000_000, kickStep=step)
        execution = self.session.duel_execution
        self.assertEqual(execution.step.swing, (.06, -.09))
        self.assertAlmostEqual(execution.step.remaining, .14)
        self.assertIsNotNone(execution.touch_eta)
        self.assertIsNotNone(execution.rival_eta)
        self.tick(.14, rivals, executedPlanNs=100_000_000_000, kickStep=step)
        self.assertIsNone(execution.step)
        self.assertIsNone(execution.touch_eta)
        self.tick(.17, rivals, executedPlanNs=100_140_000_000,
                  kickStep=dict(step, stamp_ns=100_160_000_000, phase=math.nan))
        self.assertIsNone(execution.step)

    def test_adopted_dynamic_touch_is_bounded_and_rechecks_the_lane(self):
        self.place(1.8, 0., 0., 2., 0.)
        for blocked in (False, True):
            self.session, self.previous = Session(session=42), None
            self.tick(0., [body(2.35, .04)])
            first = self.tick(.04, [body(2.25, .10)])
            self.assertEqual(first.skill, "duel_steal")
            rear = body(1.65, .02, color="")
            for t in (.12, .16, .22):
                d = self.tick(t, [rear])
                self.assertEqual((d.skill, d.speed, d.avoidanceSide), (first.skill, first.speed, 0))
            if blocked:
                d = self.tick(.26, [rear, body(1.93, 0., 2, fallen=True)])
                self.assertFalse(self.session.duel_execution.held)
                self.assertFalse(d.action == Action_kick and d.avoidanceSide == 0)
            else:
                self.tick(.35, [rear])
                self.assertEqual(self.tick(.48, [rear]).skill, "duel_shot")

    def test_shirt_flip_keeps_pressure_but_protects_possible_teammate(self):
        self.place(-.18, 0., 0., 0., 0.)
        self.tick(0., [body(.04, .03)])
        blue = [body(.04, .03, color="blue")]
        d = self.tick(.07, blue)
        self.assertTrue(self.session.world.groups.visible[0].own_shirt)
        self.assertTrue(self.session.world.groups.nearby_rivals)
        self.assertFalse(d.action == Action_kick and d.avoidanceSide == 0)
        self.tick(.25, blue)
        self.assertFalse(self.session.world.groups.nearby_rivals)

    def test_duel_gait_excludes_body_overlap_and_incoming_foot(self):
        near = visual_avoidance.Obstacle(Point(.50, 0.), .27, .18)
        open_side = replace(near, center=Point(.70, 0.))
        self.assertTrue(visual_avoidance.can_step_in_place([open_side]))
        self.assertFalse(visual_avoidance.can_step_in_place([near]))
        self.assertFalse(visual_avoidance.can_step_in_place([replace(open_side, vx=-1.2)]))
        ball = Point(.38, 0.)
        memory = visual_avoidance.KickApproach(reason="setup")
        self.assertEqual(visual_avoidance.duel_path([open_side], ball, 1, memory), "setup")
        self.assertEqual(visual_avoidance.duel_path([near], ball, 1, memory), "step")
        self.assertEqual(visual_avoidance.duel_path([open_side], ball, 2, memory), "step")

    def test_shot_entering_duel_owns_one_step_not_a_new_shot(self):
        self.place(1.7, 0., 0., 2., 0.)
        first = self.tick(0.)
        for t, color in ((.04, "red"), (.10, ""), (.18, "red"), (.27, "")):
            d = self.tick(t, [body(3.68, 0., color=color)])
            self.assertTrue(self.session.duel_execution.finishing_shot)
            self.assertEqual((d.skill, d.speed, d.justHit, d.kickHeading),
                             (first.skill, first.speed, first.justHit, first.kickHeading))
        self.assertFalse(self.tick(.46, [body(3.68, 0.)]).strong)

    def test_direct_shot_requires_valid_adoption_and_clear_departure(self):
        for rival, changes in (
            (body(2.45, 0.), {}),
            (body(3.68, 0., color="blue"), {}),
            (body(3.68, 0., fallen=True), {}),
            (body(3.68, 0., velocity=(0., .6)), {}),
            (body(3.68, 0.), dict(approaching=True)),
            (body(3.68, 0.), dict(executedPlanNs=100_000_000_001)),
            (body(3.68, 0.), dict(visualCancelPending=True)),
        ):
            with self.subTest(rival=rival, changes=changes):
                self.session, self.previous = Session(session=42), None
                self.place(1.7, 0., 0., 2., 0.)
                self.assertTrue(self.tick(0.).strong)
                d = self.tick(.06, [rival], **changes)
                self.assertFalse(self.session.duel_execution.finishing_shot)
                self.assertFalse(d.action == Action_kick and d.strong)

    def test_contact_priority_can_be_disabled(self):
        self.session.policy_override = MatchPolicy(first_touch_priority=False)
        self.place(1.7, 0., 0., 2., 0.)
        self.assertTrue(self.tick(0.).strong)
        self.assertFalse(self.tick(.06, [body(3.68, 0.)]).strong)

    def test_one_contact_command_survives_new_tactical_preferences(self):
        for bx, rivals, skill in (
            (0., [], "shoot"),
            (0., [body(1., 0.)], "duel_clear"),
            (0., [body(.35, 0.)], "duel_steal"),
            (-4., [body(-3.36, .45)], "defensive_clear"),
        ):
            with self.subTest(skill=skill):
                self.session, self.previous = Session(session=42), None
                self.place(bx-.30, 0., 0., bx, 0.)
                first = self.tick(0., rivals)
                self.assertEqual(first.skill, skill)
                self.tick(.055, rivals, executedPlanNs=100_000_000_000)
                step = self.session.finalKickStep_
                self.assertTrue(step.adopted)
                deadline = step.until
                for t in (.10, .17, .25, .35):
                    # A retransmission and a new body beside the exit
                    # must neither change the swing nor renew its deadline.
                    d = self.tick(t, [*rivals, body(bx+.2, .95, 2, color="")])
                    self.assertTrue(self.session.duel_execution.controlling)
                    self.assertEqual((d.skill, d.kickHeading, d.speed, d.strong, d.justHit),
                                     (skill, first.kickHeading, first.speed, first.strong, first.justHit))
                    self.assertEqual(step.until, deadline)
                self.tick(.46, rivals)
                self.assertFalse(self.session.duel_execution.controlling)
                self.assertEqual(self.session.duel_execution.exit_reason, "step_complete")

    def test_path_clearance_does_not_restart_the_committed_swing(self):
        self.place(-.30, 0., 0., 0., 0.)
        initial = self.tick(0.)
        self.tick(.04)
        deadline = self.session.finalKickStep_.until
        blocked = self.tick(.08, [body(-.16, .02, color="blue")])
        self.assertEqual(blocked.avoidanceSide, 2)
        self.tick(.12)
        self.tick(.15, approaching=True)
        self.assertTrue(self.session.finalKickStep_.detour)
        resumed = self.tick(.19)
        self.assertFalse(self.session.finalKickStep_.detour)
        self.assertTrue(self.session.duel_execution.controlling)
        self.assertEqual(self.session.finalKickStep_.until, deadline)
        self.assertEqual((resumed.skill, resumed.speed, resumed.kickHeading, resumed.avoidanceSide),
                         (initial.skill, initial.speed, initial.kickHeading, 0))

    def test_unmatched_feedback_cannot_renew_the_adoption_wait(self):
        self.place(-.30, 0., 0., 0., 0.)
        rivals = [body(1., 0.)]
        self.tick(0., rivals)
        for t in (.04, .115, .152, .20):
            self.tick(t, rivals, executedPlanNs=100_000_000_001)
            self.assertFalse(self.session.finalKickStep_.adopted)
            self.assertEqual(self.session.duel_execution.controlling, t < .14)
        self.assertFalse(self.session.finalKickStep_.retried)

    def test_contact_releases_without_resurrecting_a_cancelled_request(self):
        for reason, changes in (
            ("cancel_pending", dict(visualCancelPending=True)),
            ("referee", dict(stopped=True)),
            ("lost", dict(ballUsable=False, age=.48, detected=False)),
            ("motion_changed", dict(executedPlanNs=100_000_000_001)),
        ):
            with self.subTest(reason=reason):
                self.session, self.previous = Session(session=42), None
                self.place(-.30, 0., 0., 0., 0.)
                rivals = [body(.35, 0.)]
                self.tick(0., rivals)
                self.tick(.05, rivals)
                self.assertTrue(self.session.duel_execution.controlling)
                d = self.tick(.11, rivals, **changes)
                self.assertFalse(self.session.duel_execution.controlling)
                self.assertEqual(self.session.duel_execution.exit_reason, reason)
                if reason != "motion_changed":
                    self.assertNotEqual(d.action, Action_kick)

    def test_clear_goal_precedes_side_steal_on_acquisition(self):
        yaw = math.radians(87.)
        self.place(-1. - .29*math.cos(yaw), -.29*math.sin(yaw), yaw, -1., 0.)
        d = self.tick(0., [body(-.75, .48)])
        self.assertEqual((d.skill, d.strong, d.avoidanceSide), ("duel_shot", True, 0))
        self.assertFalse(self.tick(.06, [body(-.55, 0.)]).strong)

    def test_waiting_for_ack_can_skip_only_the_stationary_setup(self):
        rear = visual_avoidance.Obstacle(Point(-.10, -.18), .16, .08)

        def side(o, direct=True):
            return visual_avoidance.walkingKickApproachSide(
                [o], Point(.30, 0.), .8, False, finishingContact=True, directContact=direct)

        self.assertNotEqual(side(rear, False), 0)
        self.assertEqual(side(rear), 0)
        for o in (replace(rear, teammate=True), replace(rear, fallen=True), replace(rear, fixed=True),
                  replace(rear, vx=.3), replace(rear, center=Point(.10, -.15))):
            self.assertNotEqual(side(o), 0)


class DuelTest(DuelFixture):
    def test_keep_control_at_feet(self):
        self.assertEqual(self.tick(0).owner, self.frame.self_id)
        self.assertEqual(self.session.owner_reason, "foot_control")

    def observe_peer(self, local, peer, obstacles=()):
        # Both players make an independent first decision before exchanging packets.
        other = Session(session=43, policy_override=self.policy)
        stamp = 100_000_000_000
        clock = dict(now=100.0, monotonicNs=stamp, refereeNs=stamp, packetNumber=1)
        packet = other.step(replace(peer, **clock)).packet
        self.session.step(replace(local, **clock), obstacles=obstacles)
        self.session.confirmSend()
        report = Peer(id_=peer.self_id, lag=0.1, receivedNs=stamp, packet=packet)
        clock.update(now=100.1, monotonicNs=stamp + 100_000_000, refereeNs=stamp + 100_000_000, packetNumber=2)
        return self.session.step(replace(local, **clock), [report], obstacles)

    def test_yield_when_approaching_from_different_angles(self):
        local = replace(self.frame, pose=Pose2D(-1.3, 0.0, 0.0), rx=1.3)
        peer = replace(self.frame, self_id=2, pose=Pose2D(-0.92, 1.16, -0.9), rx=1.48)
        self.assertEqual(self.observe_peer(local, peer).owner, 2)
        self.assertEqual(self.session.owner_reason, "shared_approach")

    def test_yield_to_visible_keeper_without_ball_report(self):
        local = replace(self.frame, pose=Pose2D(-5.25, 0.0, math.pi), bx=-5.8, rx=0.55)
        keeper = replace(
            self.frame, self_id=1, pose=Pose2D(-6.0, 0.0, 0.0), known=False, detected=False, ballUsable=False
        )
        d = self.observe_peer(local, keeper, [body(-6.0, 0.0, color="blue", teammate=1)])
        self.assertEqual(d.owner, 0)
        self.assertEqual(self.session.owner_reason, "keeper_at_ball")

    def test_brief_loss_of_challenger(self):
        self.tick(0, [body(0.35, 0)])
        self.tick(0.06)
        self.assertTrue(self.session.duelActive_)
        self.tick(0.50)
        self.assertFalse(self.session.duelActive_)

    def test_stale_ball_cannot_start_kick(self):
        self.assertNotEqual(self.tick(0, age=0.30, detected=False).action, Action_kick)
        self.assertEqual(self.session.kickObservationGate, "stale_start")
        self.assertEqual(self.tick(0.05).action, Action_kick)

    def test_head_on_challenge_in_stride(self):
        self.assertEqual(self.tick(0).skill, "shoot")
        # The challenger comes closer and the centre crosses the ball ray.
        for i, gap in enumerate((0.35, 0.25, 0.19, 0.13, 0.15), 1):
            d = self.tick(i * 0.05, [body(gap, (-1) ** i * 0.02)])
            self.assertEqual((d.action, d.avoidanceSide), (Action_kick, 0))
            self.assertTrue(d.justHit)
            self.assertGreater(d.speed, 0)
            self.assertLess(abs(d.kickHeading), math.radians(20))
        self.assertNotEqual(self.tick(0.30, stopped=True).action, Action_kick)

    def test_defensive_touchline(self):
        # Player 3, near our own corner: the ball and two tracks overlap
        # in the old disk model. Only an infield shoulder is useful.
        self.frame = replace(
            self.frame, pose=Pose2D(-4.95, -3.33, -1.33), bx=-4.95, by=-3.81, rx=0.47, ry=-0.11
        )
        d = self.tick(0, [body(-4.48, -4.06), body(-4.09, -4.15, 2), body(-4.48, -3.95, 3)])
        self.assertEqual((d.action, d.avoidanceSide), (Action_kick, 0))
        self.assertGreater(d.target.x, self.frame.bx)
        self.assertGreater(d.target.y, self.frame.by)

    def test_no_candidate_deadline_and_reopening(self):
        self.tick(0)
        self.tick(0.05, [body(0.35, 0)])
        crowd = [body(0.15, 0), body(0.08, 0.24, 2), body(0.08, -0.24, 3)]
        for t in (0.10, 0.20, 0.31):
            d = self.tick(t, crowd)
            self.assertEqual((d.action, d.avoidanceSide), (Action_kick, 0))
        self.assertEqual(self.tick(0.37, crowd).skill, "duel_block")
        self.assertEqual(self.tick(0.42, [body(0.35, 0)]).action, Action_kick)

    def test_corner_exit_and_approach_deadline(self):
        self.place(-4.84, -2.98, -1.66, -4.80, -4.10)
        bodies = [body(-4.15, -4.08), body(-4.11, -4.11, 2, color="blue")]
        self.tick(0, bodies, approaching=True)
        d = self.tick(0.05, bodies, approaching=True)
        self.assertEqual((d.action, d.avoidanceSide), (Action_kick, 0))
        # Cut back into the field, but pass outside our penalty area.
        self.assertGreater(d.target.x, -4.0)
        self.assertGreater(d.target.y, self.frame.by)
        self.assertLess(self.frame.by + (-4.0 - self.frame.bx) * math.tan(d.kickHeading), -3.0)
        bodies.append(body(-4.51, -3.79, 3))
        for t in (0.10, 0.18, 0.26):
            held = self.tick(t, bodies, approaching=True)
            self.assertEqual(held.action, Action_kick)
            self.assertAlmostEqual(held.kickHeading, d.kickHeading)
        self.assertEqual(self.tick(0.32, bodies, approaching=True).skill, "duel_block")

    def test_far_failed_clear_keeps_approaching_until_teammate_arrives(self):
        self.place(-0.41, 0.16, 2.25, -3.66, 0.58)
        bodies = [body(-3.42, 0.98), body(-3.2, 0.89, 2)]
        self.tick(0)
        for t in (0.05, 0.15, 0.35):
            d = self.tick(t, bodies, approaching=True)
            self.assertEqual((d.skill, d.action, d.avoidanceSide), ("advance", Action_kick, 0))
            self.assertGreater(d.target.x, self.frame.bx)
        bodies.append(body(-3.50, 0.58, 3, color="blue"))
        self.assertNotEqual(self.tick(0.40, bodies, approaching=True).action, Action_kick)

    def test_interception_survives_duel_entry_and_exit(self):
        self.place(-3.75, 1.63, -2.95, -4.94, 1.82, vx=1.53, vy=-0.44)
        teammate = body(-5.39, 2.60, 2, color="blue")
        first = self.tick(0, [teammate])
        for t, extras in ((0.05, [body(-6.06, 2.94)]), (0.10, [])):
            d = self.tick(t, [teammate, *extras], approaching=True)
            self.assertEqual(self.session.duelActive_, bool(extras))
            self.assertGreater(d.interceptSeconds, 0)
            self.assertLess(abs(d.kickHeading - first.kickHeading), math.radians(20))

    def test_off_axis_track_does_not_hide_a_head_on_challenge(self):
        self.place(2.11, -3.95, -0.19, 2.52, -3.95)
        first = self.tick(0, [body(2.96, -3.50), body(2.60, -3.51, 2)])
        d = self.tick(0.05, [body(2.72, -3.78), body(2.66, -3.75, 2)])
        self.assertEqual((d.action, d.avoidanceSide), (Action_kick, 0))
        self.assertLess(abs(d.kickHeading - first.kickHeading), math.radians(20))
        self.assertGreater(d.target.x, self.frame.bx)

    def test_shot_grace_is_shorter_than_steal_grace(self):
        self.tick(0)
        crowd = [body(0.15, 0), body(0.08, 0.24, 2), body(0.08, -0.24, 3)]
        self.assertEqual(self.tick(0.05, crowd).action, Action_kick)
        self.assertEqual(self.tick(0.23, crowd).action, Action_kick)
        self.assertEqual(self.tick(0.26, crowd).skill, "duel_block")

    def test_physical_block_ends_grace(self):
        self.tick(0, [body(0.35, 0)])
        crowd = [body(0.15, 0), body(0.02, 0.18, 2), body(0.02, -0.18, 3)]
        self.assertEqual(self.tick(0.05, crowd).avoidanceSide, 2)
        self.assertEqual(self.tick(0.10, crowd).skill, "duel_block")

    def test_no_blind_steal(self):
        self.tick(0, [body(0.35, 0)])
        d = self.tick(0.9, [body(0.35, 0)], detected=False, age=0.95)
        self.assertNotEqual(d.action, Action_kick)

    def test_foot_occlusion_follows_the_executing_ray_until_blocked(self):
        self.place(-.85, 0., 0., 0., 0., vx=.9)
        shot = self.tick(0, [body(.4, 1.)])
        self.assertEqual(shot.skill, "duel_shot")
        self.place(-.59, 0., 0., .26, 0., vx=.9)
        hidden = self.tick(.22, [body(.4, 1.)], detected=False, age=.10)
        self.assertEqual((hidden.skill, hidden.speed, hidden.kickHeading),
                         (shot.skill, shot.speed, shot.kickHeading))
        blocked = self.tick(.26, [body(.7, 0.)], detected=False, age=.14)
        self.assertEqual(blocked.action, Action_kick)
        self.assertFalse(blocked.strong)
        self.assertNotEqual(blocked.kickHeading, shot.kickHeading)

    def test_narrow_goal_does_not_rearm_its_own_grace(self):
        self.place(1.2, .3, -.4, 2.19, -.03)
        side = body(2.30, .65, color="")
        edge = body(2.9, -.270, 2, color="blue")
        first = self.tick(0., [side, edge])
        self.assertEqual(first.skill, "duel_shot")
        # The old ray is still clear, but a 5 mm shift takes the opening
        # below the acquisition width. Do not pulse the strong flag.
        narrow = [side, replace(edge, y=-.265)]
        for t in (.09, .18):
            d = self.tick(t, narrow)
            self.assertEqual((d.skill, d.speed), (first.skill, first.speed))
            self.assertAlmostEqual(d.kickHeading, first.kickHeading)
        self.assertEqual(self.tick(.31, narrow).skill, "duel_clear")

    def test_challenger_at_ball_does_not_cause_a_power_spike_on_approach(self):
        self.place(-1.7, 0., 0., 0., 0.)
        approach = self.tick(0., [body(1.5, 0.)])
        self.assertEqual(approach.skill, "duel_clear")
        tackle = self.tick(.1, [body(.4, 0.)])
        self.place(-1.46, 0., 0., 0., 0.)
        close = self.tick(.25, [body(.4, 0.)])
        self.assertEqual((tackle.skill, close.skill), ("duel_steal", "duel_steal"))
        self.assertAlmostEqual(tackle.speed, close.speed)
        self.assertAlmostEqual(tackle.kickHeading, close.kickHeading)

    def test_screened_shot_can_go_straight_to_a_tackle(self):
        self.place(-1.8, 0., 0., 0., 0.)
        shot = self.tick(0., [body(.38, .8)])
        self.assertEqual(shot.skill, "duel_shot")
        for t, y in ((.08, .24), (.14, .23), (.21, .09)):
            d = self.tick(t, [body(.38, y)], approaching=True)
            self.assertEqual(d.skill, "duel_steal")
            self.assertLess(abs(d.kickHeading - shot.kickHeading), math.radians(15.))
            self.assertFalse(d.strong)

    def test_new_goal_behind_a_rolling_clearance(self):
        self.place(-.8, 0., 0., 0., 0.)
        self.assertEqual(self.tick(0, [body(1.2, 0.)]).skill, "duel_clear")
        # A single zero velocity sample after the ball leaves the foot
        # is not a new stationary shot. A settled ball must be shootable.
        for t, x, speed in ((.16, .45, 2.5), (.23, .59, 2.5), (.31, .70, 0.)):
            self.place(-.8, 0., 0., x, 0., vx=speed)
            d = self.tick(t, [body(0., 1.)])
            self.assertEqual(d.skill, "duel_clear")
            self.assertFalse(d.strong)
        self.assertTrue(self.tick(.65, [body(0., 1.)]).strong)

    def test_close_tangent_needs_a_stationary_verified_opponent(self):
        ball = team_play.Point(1., 0.)
        rival = visual_avoidance.Obstacle(team_play.Point(.8, .15), .27, .18, roughSetup=True)
        side, route = visual_avoidance.race_tangent([rival], ball, -1, 0)
        self.assertEqual((side, route.kind), (-1, "upright"))
        self.assertGreater(route.waypoint_x, .15)
        self.assertLess(route.waypoint_y, 0.)
        self.assertGreaterEqual(visual_avoidance.clearance([rival], math.atan2(route.waypoint_y, route.waypoint_x)), .95)
        for change in (dict(roughSetup=False), dict(vy=.3), dict(fallen=True), dict(fixed=True)):
            self.assertIsNone(visual_avoidance.race_tangent([replace(rival, **change)], ball, -1, 0)[1])

    def test_detour_preserves_shot_past_a_trailing_body_only(self):
        self.place(1.2, 0., 0., 2.6, 0.)
        first = self.tick(0., [body(2.26, 0.)])
        self.assertEqual(first.skill, "duel_shot")
        for t, x in ((.05, 2.35), (.12, 2.40)):
            d = self.tick(t, [body(x, 0.)])
            self.assertEqual((d.skill, d.speed, d.kickHeading), (first.skill, first.speed, first.kickHeading))
            self.assertIn(d.avoidanceSide, (-1, 1))
        self.assertFalse(self.tick(.16, [body(2.92, 0.)]).strong)

    def test_anonymous_guard_distinguishes_virtual_pose_from_next_step(self):
        ball = Point(.8, 0.)
        guard = visual_avoidance.Obstacle(Point(.70, .40), .27, .18, track_id=42)
        known = replace(guard, roughSetup=True, anonymous=True)
        memory = visual_avoidance.KickApproach()

        def check(o):
            return visual_avoidance.walkingKickApproachSide([o], ball, -1.4, False, memory=memory)

        self.assertNotEqual(check(guard), 0)
        self.assertEqual((memory.blocker, memory.reason), (42, "setup"))
        self.assertEqual(check(known), 0)
        self.assertNotEqual(check(replace(known, center=Point(.40, .03))), 0)
        self.assertEqual((memory.blocker, memory.reason), (42, "step"))

    def test_contested_approach_waits_for_a_real_opening(self):
        self.place(-2.5, 0, 0, 1, 0)
        open_lane, blocked = [body(1.4, 0.9)], [body(1.4, 0)]
        shot = self.tick(0, open_lane, approaching=True)
        self.assertEqual(shot.skill, "shoot")
        advance = self.tick(0.05, blocked, approaching=True)
        self.assertEqual(advance.skill, "advance")
        for t, scene in ((0.10, open_lane), (0.25, blocked), (0.35, open_lane), (0.54, open_lane)):
            d = self.tick(t, scene, approaching=True)
            self.assertEqual((d.skill, d.speed), (advance.skill, advance.speed))
        recovered = self.tick(0.70, open_lane, approaching=True)
        self.assertEqual((recovered.skill, recovered.speed), (shot.skill, shot.speed))
        self.assertEqual(self.tick(0.75, blocked, approaching=True).skill, "advance")

    def test_forward_steal_keeps_the_same_shoulder_until_the_rival_backs_off(self):
        self.place(-0.75, 0, 0, 0, 0)
        first = self.tick(0, [body(0.95, 0.02)])
        self.assertEqual(first.skill, "duel_steal")
        for i, gap in enumerate((1.05, 0.99, 1.06, 0.97), 1):
            d = self.tick(i * 0.08, [body(gap, (-1) ** i * 0.02)], approaching=True)
            self.assertEqual((d.skill, d.speed), (first.skill, first.speed))
            self.assertAlmostEqual(d.kickHeading, first.kickHeading)
        self.assertEqual(self.tick(0.50, [body(1.4, 0)], approaching=True).skill, "duel_clear")

    def test_foot_occlusion_only_finishes_an_acknowledged_tackle(self):
        self.place(-.32, 0., 0., 0., 0.)
        for active in (False, True):
            self.session, self.previous = Session(session=42), None
            bodies = [body(.48, 0.)]
            for t in (0., .06, .12, .21, .28):
                first = self.tick(t, bodies, approaching=not active, detected=t <= .12, age=max(.05, t - .07))
            self.assertEqual(first.skill, "duel_steal")
            covered = self.tick(.36, bodies, approaching=not active, detected=False, age=.29)
            self.assertEqual(covered.skill == "duel_steal", active)
            if active:
                self.assertEqual((covered.kickHeading, covered.speed), (first.kickHeading, first.speed))
            expired = self.tick(.47, bodies, approaching=not active, detected=False, age=.40)
            self.assertNotEqual(expired.skill, "duel_steal")

    def test_stale_challenger_cannot_keep_a_forward_steal_alive(self):
        rival = body(0.35, 0)
        self.assertEqual(self.tick(0, [rival]).skill, "duel_steal")
        d = self.tick(0.35, [replace(rival, age=0.40)], approaching=True)
        self.assertEqual((d.action, d.skill), (Action_kick, "duel_clear"))

    def test_adopted_shot_during_duel_entry_still_checks_the_ray(self):
        self.place(-1, 0, 0, 0, 0, vx=0.55)
        first = self.tick(0)
        held = self.tick(0.06, [body(0.2, 1.1)], detected=False, age=0.11)
        self.assertTrue(self.session.duelActive_)
        self.assertEqual((held.skill, held.speed), ("shoot", first.speed))
        blocked = self.tick(0.12, [body(0.5, 0)], detected=False, age=0.17)
        self.assertEqual(blocked.action, Action_kick)
        self.assertFalse(blocked.strong)
        self.assertNotEqual(blocked.kickHeading, held.kickHeading)

    def test_defensive_clear_rechecks_pressure_before_releasing(self):
        self.place(-6.5, 0, 0, -4, 0)
        for i, gap in enumerate((0.4, 0.88, 0.75, 0.93, 0.82, 0.89, 1.35)):
            d = self.tick(i * 0.08, [body(-4 + gap, 0)], approaching=True)
            self.assertEqual(d.skill, "defensive_clear")
            self.assertGreater(d.target.x, self.frame.bx)
        released = self.tick(0.8, [body(-2.65, 0)], approaching=True)
        self.assertEqual((released.action, released.skill), (Action_kick, "clear"))

    def test_obstructions_still_preempt_the_kick(self):
        for obstacle in (
            body(0.12, 0, fallen=True),
            body(0.12, 0, post=True),
            body(0.12, 0, color="blue"),
            body(-0.15, 0),
        ):
            with self.subTest(obstacle=obstacle):
                self.session = Session(session=42, policy_override=self.policy)
                self.previous = None
                self.tick(0, [body(0.35, 0)])
                d = self.tick(0.05, [obstacle])
                self.assertTrue(d.action != Action_kick or d.avoidanceSide != 0)

    def test_toe_range_steal_needs_one_confirmed_stationary_opponent(self):
        for obstacle, playable in (
            (body(0.04, 0.03), True),
            (body(0.04, 0.03, color="blue"), False),
            (body(0.04, 0.03, color=""), False),
            (body(0.04, 0.03, velocity=(-0.8, 0)), False),
            (body(0.04, 0.03, fallen=True), False),
            (body(0.04, 0.03, post=True), False),
            (body(-0.12, 0.03), False),
        ):
            with self.subTest(obstacle=obstacle):
                self.session = Session(session=42, policy_override=self.policy)
                self.previous = None
                self.place(-0.18, 0, 0, 0, 0)
                self.tick(0, [body(0.4, 0)])
                d = self.tick(0.05, [obstacle])
                self.assertEqual(d.action == Action_kick and d.avoidanceSide == 0, playable)

    def goal_kick(self, t, bx=-6.0, speed=0.0, odom=None, age=0.055, player=2, distance=0.51):
        self.place(
            bx - distance, -2, 0, bx, -2, vx=speed, self_id=player, keeper=2, roster=28,
            remaining=5, kickingTeam=29, restart=5, restartTeam=29, secondary=43,
        )
        sample = FlightSample(team_play.Point(bx, -2), team_play.Point(speed, 0), 100 + t - age)
        return self.tick(t, age=age, odomBall=odom, flightSample=sample)

    def test_goal_kick_pose_correction_does_not_release_a_stationary_ball(self):
        self.goal_kick(0, odom=(-3, 1))
        self.assertEqual(self.goal_kick(0.16, odom=(-3, 1)).action, Action_kick)
        self.assertEqual(self.goal_kick(0.45, -5.58, 0.33, (-3, 1)).action, Action_kick)
        # A real launch blocks a second touch even if the field estimate returns.
        self.assertNotEqual(self.goal_kick(0.53, -5.53, 1.4, (-2.56, 1)).action, Action_kick)
        self.assertNotEqual(self.goal_kick(0.68, odom=(-3, 1)).action, Action_kick)

    def test_distant_goal_kick_taker_approaches_before_claiming_the_kick(self):
        self.goal_kick(0, player=4, distance=3.4)
        for i, distance in enumerate((3.4, 3.0, 2.5, 2.0, 1.55), 1):
            d = self.goal_kick(i * 0.3, player=4, distance=distance)
            self.assertEqual(d.skill, "restart_position")
        self.assertEqual(self.goal_kick(1.8, player=4, distance=1.4).action, Action_kick)

    def test_defensive_lane_survives_overlap_but_walking_still_stops(self):
        self.place(-4.37, -1.50, -1.47, -4.18, -2.05)
        guards = [body(-4.06, -2.01), body(-4.21, -1.75, 2, color="blue")]
        d = self.tick(0, guards)
        self.assertEqual((d.skill, d.action, d.avoidanceSide), ("defensive_clear", Action_kick, 2))
        self.assertGreater(d.target.x, self.frame.bx)
        self.assertLess(d.target.y, self.frame.by)
        self.assertNotEqual(d.approach.kind, "separate")
        for t in (.05, .18, .32):
            step = self.tick(t, guards)
            self.assertEqual((step.skill, step.avoidanceSide, step.approach.kind), (d.skill, 2, "separate"))
            self.assertEqual(step.approach.waypoint_x, 0.)
            self.assertLess(step.approach.waypoint_y, 0.)
            self.assertEqual(_approach_fields(step.approach, False)["avoidance_side"], 2)
            wire = _approach_fields(step.approach, True)
            self.assertEqual(wire["avoidance_side"], -1)
            self.assertEqual(wire["approach_constraint"]["kind"], "upright")
            self.assertEqual(len(wire["approach_constraint"]["guards"]), 2)
        self.assertNotEqual(self.tick(.41, guards).approach.kind, "separate")

    def test_escape_requires_a_fresh_clear_side_and_field_margin(self):
        ball = Point(.58, .1)
        near = visual_avoidance.Obstacle(Point(.26, .14), .27, .18, observed=True)
        step = visual_avoidance.KickApproach(stamp=10.)
        pose = self.frame.pose
        pitch = self.frame.pitch
        for change in (dict(observed=False), dict(vx=-.35), dict(fallen=True), dict(fixed=True)):
            self.assertIsNone(step.unpin([replace(near, **change)], ball, pose, pitch))
        other = replace(near, center=Point(.24, -.16))
        self.assertIsNone(step.unpin([near, other], ball, pose, pitch))
        edge = replace(pose, y=-pitch.width * .5 + .35)
        self.assertIsNone(step.unpin([near], ball, edge, pitch))
        self.assertIsNotNone(step.unpin([near], ball, pose, pitch))
        self.assertIsNone(step.unpin([other], ball, pose, pitch))

    def test_goal_kick_verifies_displacement_on_distinct_exposures(self):
        self.goal_kick(0)
        self.assertEqual(self.goal_kick(0.16).action, Action_kick)
        self.assertNotEqual(self.goal_kick(0.45, -5.58, 0.33).action, Action_kick)
        self.assertNotEqual(self.goal_kick(0.53, -5.58, 0.33, age=0.135).action, Action_kick)
        self.assertEqual(self.goal_kick(0.62, -5.99).action, Action_kick)
        self.goal_kick(0.72, -5.59)
        self.goal_kick(0.82, -5.57)
        self.assertNotEqual(self.goal_kick(0.94).action, Action_kick)


class StudioDuelTest(DuelTest):
    simulation = True

    def test_top_clipped_player_is_not_automatically_fallen(self):
        # A close opponent crossed the 1.25 threshold for a single frame.
        for label, top, width, expected in (
            ("Opponent", 0., 126., "Robot"),
            ("Teammate", 1., 130., "Robot"),
            ("Opponent", 0., 180., "FallenRobot"),
            ("Opponent", 6., 126., "FallenRobot"),
            ("Person", 0., 126., "FallenRobot"),
            ("FallenRobot", 0., 50., "FallenRobot"),
        ):
            with self.subTest(label=label, top=top, width=width):
                obj = dict(label=label, bbox=(0., top, width, top + 100.))
                result = _studio_object(obj, (0,), (1,))
                self.assertEqual(result["label"], expected)
                self.assertEqual(obj["label"], label)

    def test_deep_pass_survives_its_own_request_and_acknowledgement(self):
        # Blue 4 to 3 at 488.28 s. The act of offering the pass used to
        # make a full-power shot eligible again on the very next tick.
        self.place(-3.441, .316, 1.566, -3.647, .562, self_id=4, keeper=5, roster=62)
        stamp = 100_000_000_000
        peer = replace(self.frame, self_id=3, pose=Pose2D(.24, .677, math.pi),
                       rx=.24 - self.frame.bx, ry=.677 - self.frame.by,
                       now=100., monotonicNs=stamp, refereeNs=stamp, packetNumber=1)
        packet = Session(session=43, policy_override=self.policy).step(peer).packet
        report = Peer(id_=3, lag=.1, receivedNs=stamp, packet=packet)
        token = 0
        for i in range(11):
            t = stamp + 20_000_000 * (i + 1)
            frame = replace(self.frame, now=t * 1e-9, monotonicNs=t, refereeNs=t, packetNumber=i + 2,
                            kicking=i > 0, visualAcknowledged=i > 0, visualExecuting=i > 0,
                            adoptedToken=token if i >= 3 else 0, requestNs=t - 20_000_000 if i else 0,
                            startNs=stamp + 40_000_000 if i else 0)
            d = self.session.step(frame, [report], [body(-2.4, .59)] if i == 10 else [])
            self.session.confirmSend()
            if i == 0:
                token = d.token
                self.assertGreater(token, 0)
            if i < 10:
                self.assertEqual((d.action, d.skill, d.token), (Action_kick, "pass", token))
        self.assertEqual((d.skill, d.token), ("defensive_clear", 0))

    def test_back_facing_first_touch_keeps_the_ball_in_play(self):
        # Blue 2 at 274.82 s and blue 4 at 410.32 s, facing the passer.
        for pose, skill in (
            ((-1.489, 3.026, 2.757, -1.848, 3.142), "duel_steal"),
            ((-3.783, 3.863, -2.55, -4.011, 3.866), "defensive_clear"),
        ):
            with self.subTest(pose=pose):
                self.setUp()
                self.place(*pose)
                d = self.tick(0.)
                self.assertEqual((d.action, d.skill, d.avoidanceSide), (Action_kick, skill, 0))
                self.assertLess(abs(team_play.angle(d.kickHeading - pose[2])), math.pi / 2)
                self.assertGreater(d.target.x, self.frame.bx)
                self.assertLess(abs(d.target.y), self.frame.pitch.width / 2 - .35)

    def test_short_touch_survives_turn_and_range_noise(self):
        for i, (degrees, distance) in enumerate(((110, .77), (103, .79), (106, .77), (104, .55), (106, .55))):
            yaw = math.radians(degrees)
            self.place(-1. - distance * math.cos(yaw), -distance * math.sin(yaw), yaw, -1., 0.)
            d = self.tick(i * .06)
            if i == 0:
                first = d
                self.assertEqual(d.skill, "duel_steal")
            self.assertEqual(d.skill, first.skill)
            self.assertAlmostEqual(d.kickHeading, first.kickHeading)
            self.assertAlmostEqual(d.speed, first.speed)
        self.place(-1.55, 0., 0., -1., 0.)
        self.assertEqual(self.tick(.30).skill, "shoot")

    def test_defensive_clear_prefers_open_shoulder_until_obstructed(self):
        self.place(-4.32, 1., 0., -4., 1.)
        rival = body(-3.35, 1.)
        first = self.tick(0., [rival])
        self.assertEqual((first.skill, first.avoidanceSide), ("defensive_clear", 0))
        self.assertGreater(first.kickHeading, math.radians(30.))
        self.assertAlmostEqual(self.tick(.06, [body(-3.38, 1.01)]).kickHeading, first.kickHeading)
        blocked = self.tick(.12, [rival, body(-3.7, 1.4, 2, fallen=True)])
        self.assertTrue(blocked.action != Action_kick or blocked.avoidanceSide or blocked.kickHeading < 0.)

    def test_forward_steal_still_available_in_tight_defence(self):
        self.place(-4.32, 1., 0., -4., 1.)
        d = self.tick(0., [body(-3.85, 1.)])
        self.assertEqual((d.action, d.skill), (Action_kick, "duel_steal"))
        self.assertTrue(self.session.playBall_.duelPose.kick.forwardSteal)

    def test_clearance_limits_power_at_both_touchlines(self):
        for side in (-1, 1):
            self.setUp()
            for i, distance in enumerate((.89, .91, .89, .91)):
                self.place(-4., side * (3.1 - distance), side * math.pi / 2, -4., side * 3.1)
                d = self.tick(i * .06, [body(-3.35, side * 3.1)])
                self.assertEqual(d.skill, "defensive_clear")
                self.assertGreater(side * d.kickHeading, math.radians(60.))
                roll = d.speed ** 2 / (2. * self.session.passRolloutDeceleration_)
                self.assertLess(abs(self.frame.by + roll * math.sin(d.kickHeading)), self.frame.pitch.width / 2)

    def test_narrow_gap_favours_steal_before_shot_adoption_only(self):
        self.place(.44, 0., 0., 1., 0.)
        screen, challenger = body(3.9, .1, 2), body(1.35, -.35)
        self.assertEqual(self.tick(0., [screen, challenger]).skill, "duel_steal")
        self.setUp()
        self.place(.44, 0., 0., 1., 0.)
        first = self.tick(0., [screen])
        self.assertEqual(first.skill, "shoot")
        held = self.tick(.06, [screen, challenger])
        self.assertEqual((held.skill, held.speed), ("duel_shot", first.speed))
        self.assertLess(abs(held.kickHeading - first.kickHeading), math.radians(3.))

    def test_studio_duel_does_not_drop_detour_on_one_centimetre_jitter(self):
        memory = visual_avoidance.KickApproach()
        sides = []
        for y in (.25, .26, .25, .26, .31):
            rival = visual_avoidance.Obstacle(team_play.Point(.36, y), .27, .18, roughSetup=True)
            sides.append(visual_avoidance.walkingKickApproachSide(
                [rival], team_play.Point(.72, 0.), math.radians(-30.), False,
                memory=memory, simulation=True, studioDuel=True,
            ))
        self.assertEqual(sides, [-1, -1, -1, -1, 0])

    def test_early_contest_step_keeps_power_until_deadline(self):
        self.place(-.65, 0., 0., 0., 0.)
        first = self.tick(0., [body(.65, .01)])
        self.assertEqual(first.skill, "duel_steal")
        self.assertTrue(self.session.finalKickStep_.active())
        for t, y in ((.06, -.01), (.19, .02), (.32, -.01)):
            d = self.tick(t, [body(.62, y)])
            self.assertTrue(self.session.finalKickStep_.adopted)
            self.assertEqual((d.action, d.avoidanceSide, d.skill), (Action_kick, 0, first.skill))
            self.assertAlmostEqual(d.kickHeading, first.kickHeading)
            self.assertAlmostEqual(d.speed, first.speed)
        self.tick(.46, [body(.65, -.02)])
        self.assertFalse(self.session.finalKickStep_.active())

    def test_early_contest_step_yields_to_obstruction_or_stop(self):
        self.place(-.65, 0., 0., 0., 0.)
        rival = body(.65, .01)
        self.tick(0., [rival])
        self.tick(.06, [rival])
        self.assertTrue(self.session.finalKickStep_.adopted)
        blocked = self.tick(.10, [rival, body(-.29, .01, 2, fallen=True)])
        self.assertTrue(blocked.action != Action_kick or blocked.avoidanceSide != 0)
        self.assertNotEqual(self.tick(.14, [rival], stopped=True).action, Action_kick)

    def test_early_contest_step_cannot_override_lost_ball(self):
        self.place(-.65, 0., 0., 0., 0.)
        rival = body(.65, .01)
        self.tick(0., [rival])
        self.tick(.06, [rival])
        lost = self.tick(.12, [rival], detected=False, known=False, ballUsable=False)
        self.assertNotEqual(lost.action, Action_kick)

    def test_late_challenge_uses_shorter_turn(self):
        yaw = math.radians(75)
        self.place(1. - .57 * math.cos(yaw), -.57 * math.sin(yaw), yaw, 1., 0.)
        self.assertEqual(self.tick(0.).skill, "shoot")
        # Already in VisualKick when the defender arrives from the side.
        d = self.tick(.06, [body(1.25, -.65)])
        self.assertEqual((d.skill, d.action, d.avoidanceSide), ("duel_steal", Action_kick, 0))
        self.assertLess(abs(d.kickHeading - yaw), math.radians(15.))
        self.assertGreater(d.target.x, self.frame.bx)
        self.assertLess(abs(d.target.y), self.frame.pitch.width / 2)

    def test_deep_ball_does_not_toggle_full_power_on_shirt_loss(self):
        self.place(-4.21, 1.05, 0., -3.9, 1.05)
        for i, bodies in enumerate(([], [body(-3.1, 1.45)], [], [body(-3.1, 1.45)])):
            d = self.tick(.08 * i, bodies)
            self.assertEqual((d.action, d.skill), (Action_kick, "defensive_clear"))
            self.assertGreater(d.target.x, self.frame.bx)
            self.assertLess(d.speed, ball_speed.maxSpeed)

    def test_contested_post_keeps_upfield_clearance_and_post_guard(self):
        yaw = math.radians(67.)
        self.place(-6.86 - .5 * math.cos(yaw), 1.45 - .5 * math.sin(yaw), yaw,
                   -6.86, 1.45, keeper=self.frame.self_id)
        for i, (x, y) in enumerate(((.7, 0.), (.55, -.05), (.7, .05), (.68, -.1))):
            d = self.tick(.06 * i, [body(-6.86 + x, 1.45 + y)])
            self.assertEqual(d.skill, "defensive_clear")
            self.assertGreater(d.target.x, self.frame.bx)
            self.assertGreater(d.target.y, self.frame.by)
            self.assertLess(d.speed, ball_speed.maxSpeed)
            self.assertNotEqual(d.avoidanceSide, 0)
            self.assertEqual(d.approach.kind, "post")

    def test_shot_uses_middle_of_wider_opening_on_either_side(self):
        pitch = types.Field(7., 4.5, 2.6, 1., 3., 1.5)
        ball = team_play.Point(4., 0.)
        low, high = shot.goalAngles(ball, pitch)
        for side in (-1, 1):
            blockers = [types.Obstacle(team_play.Point(6., side * .10), .36)]
            old = team_play.Point(7.12, side * 1.)
            kick = shot.shot(ball, pitch, blockers, True, old, physical=True, studio=True)
            angle = math.atan2(kick.target.y, kick.target.x - ball.x)
            self.assertEqual(kick.action, "shoot")
            self.assertLess(side * angle, 0.)
            edge = low if side > 0 else high
            self.assertAlmostEqual(abs(angle - edge), kick.rating / 2.)

    def test_studio_opening_and_rolling_calibrations(self):
        self.tick(0)
        self.assertFalse(self.session.config.physicalK1)
        self.assertTrue(self.session.config.cushionPasses)
        self.assertAlmostEqual(self.session.config.studioCushionScale, math.sqrt(.55 / .30))
        self.assertEqual(self.session.passRolloutDeceleration_, 0.95)
        self.assertEqual(self.session.openingRolloutDeceleration_, 0.58)
        self.assertEqual(self.session.decelerationMps2, 0.55)
        self.assertEqual(ball_speed.nativeBallDeceleration, 0.30)
        length = opening_pass.rollLength(
            team_play.Point(), team_play.Point(-0.5, 2.75), 1.0, self.session.openingRolloutDeceleration_,
            cushion=True, studioScale=self.session.config.studioCushionScale,
        )
        self.assertAlmostEqual(ball_speed.nativeSpeedForLength(length), 1.90, places=2)

    def test_studio_ball_prediction_is_session_local(self):
        for platform, roll, opening, normal in (
            ("studio", 0.55, 0.58, 0.95),
            ("k1", 0.30, 0.30, 0.30),
            ("mujoco", 0.30, 0.75, 0.95),
        ):
            with self.subTest(platform=platform):
                player = Session(session=43, policy_override=load_policy(CONFIG, platform))
                frame = replace(self.frame, simulation=platform != "k1", now=100.0, bx=1.5, rx=1.85, vx=1.0)
                player.step(frame)
                self.assertAlmostEqual(player.fieldIntercept_.reference.x, 1.5 + 1.0 / (2.0 * roll))
                self.assertEqual(player.openingRolloutDeceleration_, opening)
                self.assertEqual(player.passRolloutDeceleration_, normal)
                self.assertEqual(player.config.studioTactics, platform == "studio")
                self.assertEqual(player.config.physicalK1, platform == "k1")
                self.assertEqual(player.config.cushionPasses, platform != "mujoco")

    def test_unknown_robot_near_keeper(self):
        self.place(-6.5, 0., 0., -5.5, 0., self_id=1, roster=0b11111)
        for platform, expected in (("studio", "guard"), ("k1", "guard"), ("mujoco", "defensive_clear")):
            with self.subTest(platform=platform):
                session = Session(session=43, policy_override=load_policy(CONFIG, platform))
                frame = replace(self.frame, now=100., simulation=platform != "k1")
                d = session.step(frame, obstacles=[body(-5.2, 0, color="")])
                self.assertEqual(d.skill, expected)

    def test_scan_turns_in_place_and_stops_on_sighting(self):
        blind = replace(self.frame, known=False, detected=False, ballUsable=False)
        self.session.step(replace(blind, now=100.))
        data = self.session.data
        data.supportTargetValid, data.supportWalk, data.searchPlayer = True, False, 2
        for elapsed, skill in ((0., "hold"), (.25, "hold"), (.50, "scan_sector")):
            d = Decision(skill="hold")
            actions._scan_uncovered_sector(self.session, replace(blind, now=100. + elapsed), d)
            self.assertEqual(d.skill, skill)
        self.assertEqual((d.velocity.vx, d.velocity.vy), (0., 0.))
        self.assertNotEqual(d.velocity.yaw, 0.)
        d = Decision(skill="hold")
        actions._scan_uncovered_sector(self.session, replace(self.frame, now=100.6), d)
        self.assertEqual(d.skill, "hold")
        self.assertIsNone(self.session.sector_scan)

    def test_studio_uses_only_local_exposure_for_sightings(self):
        point = team_play.Point(3.5, .25)
        sample = FlightSample(position=point, stamp=100.)
        local = BallState(
            is_known=True, is_currently_detected=True, age=0., confidence=1.,
            reference_usable=True, reference_seen_stamp=sample.stamp,
        )
        ctx = SimpleNamespace(
            ball=local, self_pose=self.frame.pose, field=FieldDimensions(**asdict(self.frame.pitch)),
            detections=None, team_ball=BallState(is_known=True, field_x=-3.),
            get={"reference.studio_detections": True, "reference.flight_sample": sample}.get,
        )
        source = BallInput()
        seen = replace(self.frame, now=100.)
        source.update(ctx, seen, self.policy.prediction_deceleration)
        self.assertEqual((seen.bx, seen.by, seen.detected), (point.x, point.y, True))
        ctx.ball = BallState(reference_usable=False)
        unseen = Frame(simulation=True, now=100.1)
        source.update(ctx, unseen, self.policy.prediction_deceleration)
        self.assertFalse(unseen.known or unseen.detected or unseen.ballUsable)
        self.assertIsNone(source.observed_ball)

    def test_visible_studio_ball_cannot_be_vetoed_by_peer(self):
        self.tick(0.)
        visible = replace(self.frame, now=100.1, bx=3.5, rx=3.85, confidence=72.)
        tracks = [body(3.5, 0.)]
        with patch.object(ball_conflict, "_credible_conflict", return_value=True) as conflict:
            self.assertIs(ball_conflict.filter_local_ball(self.session, visible, tracks, [1]), visible)
            conflict.assert_not_called()
            estimate = replace(visible, detected=False)
            rejected = ball_conflict.filter_local_ball(self.session, estimate, tracks, [1])
            self.assertFalse(rejected.known or rejected.detected or rejected.ballUsable)
            self.assertIs(ball_conflict.filter_local_ball(self.session, visible, tracks, [1]), visible)

    def test_open_play_receiver_waits_until_settled(self):
        self.tick(0.)
        r = Reception(self.session, [], 0)
        self.assertFalse(r.begin())
        plan = self.session.incomingPass_
        plan.sender, plan.token, plan.lastAnnouncement = 2, 9, 100.
        plan.origin = team_play.Point(-3., 0.)
        r.confirm_route()
        r.retain, r.look, r.heading = False, plan.origin, 0.
        for offset, token in ((.6, 0), (.15, 9)):
            r.target = team_play.Point(r.robot.x + offset, 0.)
            r.position_and_reply()
            self.assertEqual(self.session.data.teamIntent.readyToken, token)

    def test_studio_cushion_uses_rolling_fit_only_on_clear_lanes(self):
        self.tick(0.)
        field = SimpleNamespace(x=7., y=4.5, penaltyLength=2.)
        target = team_play.Point(1.5, 0.)
        for restart, rival, arrival in ((False, False, .70), (True, False, .55), (False, True, 1.)):
            opponents = [team_play.Point(.75, 1.2)] if rival else []
            delivery = passing.passDelivery(
                team_play.Point(), target, target, field, opponents, self.session.passRolloutDeceleration_,
                restart=restart, cushion=self.session.config.cushionPasses,
                studioScale=self.session.config.studioCushionScale,
            )
            self.assertTrue(delivery.valid())
            terminal_sq = arrival**2 * (1. if rival else .55 / .30)
            self.assertAlmostEqual(delivery.speed, math.sqrt(2 * .95 * 1.5 + terminal_sq) / .94)
