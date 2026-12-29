"""Test the away-side Studio adapter without the proprietary archive or ROS."""
from math import cos, pi, remainder, sin
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts/bs"), str(ROOT / "studio/opponent"), *sys.path]):
    import build_opponent
    from blue_kick import BlueBallMotion, BlueKickAdapter


class BlueKickTest(unittest.TestCase):
    def test_config_overrides_are_scoped_to_studio(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            k1 = runtime / "Config/Locations/Default/K1/ballSpecification.cfg"
            default = runtime / "Config/Scenarios/Default/ballPerceptFilter.cfg"
            studio = runtime / build_opponent.SCENARIO
            for directory in (k1.parent, default.parent, studio):
                directory.mkdir(parents=True)
            k1.write_text("radius = 95;\nmass = 0.3;\n")
            (studio / k1.name).write_text("radius = 110;\nmass = 0.41;\n")
            source = "requiredPerceptionCountNear = 2;\nrequiredPerceptionCountFar = 1;\n"
            default.write_text(source)
            build_opponent.configure_k1_ball(runtime)
            self.assertEqual((studio / k1.name).read_bytes(), k1.read_bytes())
            self.assertEqual((studio / default.name).read_text(), source.replace("2;", "0;"))
            self.assertEqual(default.read_text(), source)
            default.write_text("")
            with self.assertRaisesRegex(ValueError, "near-ball"):
                build_opponent.configure_k1_ball(runtime)

    def setUp(self):
        self.trace = BlueKickAdapter()
        self.state = dict(state="playing", motion="walkToBallAndKick", phase="walk", lastKick=0,
                          inWalkKick=False, ballLastSeen=101000)

    def sample(self, stamp, **kwargs):
        self.state.update(time=100000 + stamp, **kwargs)
        return self.trace.sample(self.state, stamp + 45)

    def test_match_raw_xy_by_exposure_and_never_reuse_occluded_ball(self):
        self.trace.record(1000, 1000 + 35, (203, -43))
        self.trace.record(1100, 1100 + 35, None)
        self.trace.record(1200, 1200 + 35, (201, 41))
        first = self.sample(1000)
        self.assertEqual(first["rawBallMm"], [203, -43])
        self.assertEqual(first["frameAgeMs"], 45)
        self.assertIsNone(self.sample(1050))
        occluded = self.sample(1100)
        self.assertTrue(occluded["frameMatched"])
        self.assertIsNone(occluded["rawBallMm"])
        self.assertEqual(occluded["seenAgeMs"], 100)
        self.assertEqual(self.sample(1200)["rawBallMm"], [201, 41])
        self.assertFalse(self.sample(1300)["frameMatched"])
        self.assertIsNone(self.sample(1800))

    def test_kick_events_bypass_throttle_even_without_a_detection(self):
        self.trace.record(1000, 1000 + 35, (2000, 20))
        self.assertIsNone(self.sample(1000))
        self.assertTrue(self.sample(1010, inWalkKick=True)["inWalkKick"])
        self.assertIsNone(self.sample(1020))
        kick = self.sample(1030, inWalkKick=False, lastKick=101025, motion="stand")
        self.assertEqual(kick["lastKickMs"], 1025)
        self.assertIsNone(kick["rawBallMm"])
        self.assertIsNone(self.sample(1170))

    def test_ball_motion_only_during_final_approach(self):
        for t in range(1000, 1101, 20):
            self.trace.motion.observe(t, [0.] * 22, (0., 0., .001*(t-1000)), True)
        original = (300., 40.)
        self.assertEqual(self.trace.record(1000, 1100, original), original)
        self.sample(900)
        x, y = self.trace.record(1000, 1100, original)
        self.assertEqual(x, 300.)
        self.assertAlmostEqual(y, -sin(.1)*300 + cos(.1)*40)
        info = self.sample(1000)
        self.assertEqual(info["rawBallMm"], list(original))
        self.assertEqual(info["correctionYMm"], round(y-40, 1))
        self.assertEqual(info["receiveAgeMs"], 100)
        self.assertEqual(info["appliedAgeMs"], 100)
        self.sample(1010, motion="walkToPose")
        self.assertEqual(self.trace.record(1020, 1100, original), original)
        self.sample(1020, motion="dribble")
        self.assertLess(self.trace.record(1030, 1100, original)[1], 40.)
        self.trace = BlueKickAdapter(compensate=False)
        self.sample(900)
        self.assertIsNone(self.trace.motion)
        self.assertEqual(self.trace.record(1000, 1100, original), original)

    def test_stance_translation_mirrors_between_legs(self):
        for side in (1, -1):
            motion = BlueBallMotion()
            for t in range(1000, 1101, 20):
                joints = [0.] * 22
                hip = 11 if side == 1 else 17
                joints[hip] = side*(.2 + (t-1000)*.001)
                joints[hip+4] = -joints[hip]
                motion.observe(t, joints, (0., 0., 0.), True)
            dy, age = motion.correction(1000, 1100, (300., 40.))
            self.assertEqual(age, 100)
            self.assertAlmostEqual(dy, -.5*side*(165.5 + 245.19)*(sin(.3) - sin(.2)))

    def test_yaw_wrap_interpolation_fade_and_limits(self):
        for side in (1, -1):
            motion = BlueBallMotion()
            for t in range(1000, 1101, 20):
                yaw = remainder(pi + (t-1050)*.003, 2*pi)
                motion.observe(t, [0.] * 22, (0., 0., side*yaw), True)
            def corrected(x, stamp=1000):
                return motion.correction(stamp, 1100, (x, 0.))[0]
            self.assertAlmostEqual(corrected(300, 1010), -side*sin(.27)*300)
            self.assertAlmostEqual(corrected(300, 1060), -side*sin(.12)*300*.5)
            self.assertEqual(corrected(600), -side*100)
            self.assertEqual(corrected(700), -side*50)
            self.assertEqual(corrected(800), 0.)
            self.assertEqual(corrected(300, 1080), 0.)

    def test_invalid_motion_samples_leave_ball_unchanged(self):
        for invalid in ("drop", "fall", "short", "jump", "nan", "clock_reset"):
            with self.subTest(invalid=invalid):
                motion = BlueBallMotion()
                for t in range(1000, 1101, 20):
                    mid = 1020 <= t <= 1060
                    if mid and invalid == "drop":
                        continue
                    joints = [0.] * (18 if mid and invalid == "short" else 22)
                    yaw = .001*(t-1000)
                    if mid and invalid == "nan":
                        joints[-1] = float("nan")
                    if mid and invalid == "jump":
                        yaw = 1.
                    motion.observe(t, joints, (0., 0., yaw), not (mid and invalid == "fall"))
                if invalid == "clock_reset":
                    motion.observe(0, [0.] * 22, (0., 0., 0.), True)
                self.assertEqual(motion.correction(1000, 1100, (320., 20.)), (0., 0))

    def test_unbracketed_and_stale_frames(self):
        motion = BlueBallMotion()
        for t in range(1000, 1501, 20):
            motion.observe(t, [0.] * 22, (0., 0., .001*(t-1000)), True)
        for stamp, now in ((990, 1100), (1500, 1400), (1100, 1500), (1300, 1580)):
            self.assertEqual(motion.correction(stamp, now, (320., 20.)), (0., 0))
