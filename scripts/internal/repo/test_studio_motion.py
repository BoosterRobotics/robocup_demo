"""Studio motion diagnostics, independent of ROS, ONNX Runtime and robot hardware."""

import unittest
from unittest.mock import Mock

from src.framework.bhuman_backend import BHumanBackend
from src.framework.perception.bhuman_sim.bhuman_sim.controller import SimulationController


class StudioMotionStatusTest(unittest.TestCase):
    def setUp(self):
        self.core = Mock(recovery_enabled=False)
        self.core.arm_status.return_value = 0
        timing = {"sensor_timeout": 0.15, "ball_seen_timeout": 1.0, "heartbeat_timeout": 0.3}
        self.controller = SimulationController(self.core, {"timing": timing, "fall_angle": 0.8})
        self.controller.observe(1.0, [0.0] * 22, [0.0] * 22, [0.0] * 3, [0.0] * 3)
        self.controller.mode, self.controller.mode_at = 3, 1.0
        self.controller.started = self.controller.control_ready = self.controller.visual = True
        self.controller.output = [0.0] * 96

    def send_ball(self, stamp, **changes):
        sim = self.controller
        body = {
            "protocol": 2, "runtime_id": sim.runtime_id, "session": sim.session, "lease": sim.lease,
            "stamp_ns": stamp, "estimate_stamp_ns": stamp, "valid_until_ns": stamp + 100_000_000,
            "reference_odometry": [0., 0., 0.], "vx": 0., "vy": 0., "real_ball_age_ms": 40.,
            "kick_snapshot": [.4, 0., 0., 2., 0., 0.], "kick_units": "m/s", "kick_strong": False,
        }
        self.controller.auxiliary(1., dict(body, **changes))

    def executing(self):
        sim = self.controller
        sim.session, sim.heartbeat_at = "blue", 1.
        self.core.step.return_value = [0.] * 94 + [2, 0]
        self.send_ball(980_000_000)
        sim.tick(1.)
        self.assertEqual(sim.execution, (0, 980_000_000, 1_000_000_000))
        return sim

    def test_touchline_limit_only_scales_the_approach(self):
        sim = self.controller
        self.core.kick_status.return_value = {}
        sim.session, sim.heartbeat_at = "blue", 1.
        stamp = 1_000_000_000
        odom = dict(runtime_id=sim.runtime_id, stamp_ns=stamp, pose=[0., 0., 0.])
        backend = Mock(
            _simulation=True, _key=(sim.runtime_id, sim.lease), _session=sim.session,
            _status=sim.status(1.), _odom=odom, _direction=0., _power=2., _goal=(0., 0.),
            _controlled_approach=False, _kick_intercept_seconds=0., _strong=False,
            _pass_token=0, _just_hit=False, _avoidance_side=0, _arm_mask=0, _approach=None,
            _ball=dict(x=.4, y=0., vx=3., vy=-4., approach_scale=.25, sim_reference=True,
                       odometry=odom, estimate_ns=stamp, seen_ns=stamp),
        )
        backend._now_ns.return_value = stamp
        observation = BHumanBackend._publish_ball(backend)
        sim.auxiliary(1., observation)
        self.assertEqual(self.core.ball.call_args.args[0][2:4], [.75, -1.])
        self.assertEqual(self.core.ball.call_args.kwargs["kick_velocity"], [3., -4.])
        backend._ball["approach_scale"] = 1.
        self.assertNotIn("kick_velocity_mps", BHumanBackend._publish_ball(backend))
        backend._ball["approach_scale"] = .25
        del backend._status["kick_velocity_v1"]
        self.assertNotIn("kick_velocity_mps", BHumanBackend._publish_ball(backend))

    def test_velocity_stays_paired_with_deferred_ball_and_clears_on_next_sample(self):
        sim = self.executing()
        self.send_ball(1_004_000_000, vx=.2, kick_velocity_mps=[1., 0.])
        self.send_ball(1_008_000_000, vx=.3, kick_velocity_mps=[1.5, 0.])
        self.assertIsNone(self.core.ball.call_args.kwargs["kick_velocity"])
        sim.tick(1.02)
        self.assertEqual(self.core.ball.call_args.args[0][2], .3)
        self.assertEqual(self.core.ball.call_args.kwargs["kick_velocity"], [1.5, 0.])
        self.send_ball(1_020_000_000)
        sim.tick(1.04)
        self.assertIsNone(self.core.ball.call_args.kwargs["kick_velocity"])

    def test_invalid_kick_velocity_does_not_replace_valid_snapshot(self):
        sim = self.executing()
        for invalid in (None, [1.], [0., 1., 2.], [True, 0.], [float("nan"), 1.], [0., float("inf")]):
            self.send_ball(1_000_000_000, kick_velocity_mps=invalid)
        self.assertEqual(sim.last_ball_stamp, 980_000_000)
        self.core.ball.assert_called_once()

    def test_future_snapshots_wait_for_clock_and_preserve_execution(self):
        sim = self.executing()
        self.send_ball(1_004_000_000)
        self.send_ball(1_008_000_000)
        sim.tick(1.002)
        self.core.ball.assert_called_once()
        self.assertEqual(sim.last_ball_stamp, 980_000_000)
        sim.tick(1.02)
        self.assertEqual(self.core.ball.call_count, 2)
        self.assertEqual(sim.execution, (0, 1_008_000_000, 1_000_000_000))
        self.assertAlmostEqual(sim.ball_until, 1.108)
        self.assertAlmostEqual(self.core.ball.call_args.args[0][6], 1.008)
        sim.tick(1.11)
        self.assertFalse(sim.visual)

    def test_a_block_preempts_a_queued_update(self):
        sim = self.executing()
        self.send_ball(1_004_000_000)
        self.send_ball(1_008_000_000, avoidance_side=2)
        self.assertEqual(sim.last_ball_stamp, 1_008_000_000)
        sim.tick(1.02)
        self.assertEqual(self.core.ball.call_args.args[3], 2)

    def test_current_block_is_processed_before_trimming_a_full_queue(self):
        sim = self.executing()
        for i in range(1, 10):
            self.send_ball(1_000_000_000 + i * 8_000_000)
        self.assertEqual(len(sim.pending_aux), 8)
        self.send_ball(1_000_000_000, avoidance_side=2)
        self.assertEqual(self.core.ball.call_args.args[3], 2)

    def test_do_not_defer_a_different_pass_token(self):
        sim = self.executing()
        self.send_ball(1_004_000_000, pass_token=3)
        self.assertEqual(sim.pass_token, 3)

    def test_delayed_observation_cannot_extend_its_own_deadline(self):
        sim = self.executing()
        self.send_ball(1_002_000_000)
        self.send_ball(1_004_000_000, valid_until_ns=1_014_000_000)
        sim.tick(1.02)
        sim.tick(1.04)
        self.core.ball.assert_called_once()
        self.assertEqual(sim.last_ball_stamp, 1_004_000_000)
        self.assertFalse(sim.visual)

    def test_cancel_drops_queued_observation(self):
        sim = self.executing()
        self.send_ball(1_004_000_000)
        header = {"api_id": 2038, "session": sim.session, "lease": sim.lease, "sent_at_ns": 1_000_000_000}
        sim.request(1., "cancel", header, {"start": False})
        sim.tick(1.02)
        self.assertFalse(sim.visual or sim.pending_aux or sim.pending_kicks)
        self.core.ball.assert_called_once()

    def test_referee_stop_interrupts_gait_and_kick_before_next_policy_deadline(self):
        sim = self.executing()
        sim.output[92] = 1.
        sim.velocity, sim.velocity_at = [1.5, .1, .3], 1.
        sim.arm_mask = 1
        self.send_ball(1_004_000_000)
        sim.observe(1.002, [.2, .3] + [0.] * 20, [0.] * 22, [0.] * 3, [0.] * 3)
        self.core.step.return_value = [0.] * 96
        lease = sim.lease
        sim.set_match_stopped(1.002, True)
        sim.tick(1.002)
        self.core.step.assert_called_with(1.002, .02, [0., 0., 0.], False, .3, .2)
        self.core.arms.assert_called_with(0, 0)
        self.core.walk_intercept.assert_called_with()
        self.core.ball.assert_called_with()
        self.assertFalse(sim.visual or sim.pending_aux or sim.pending_kicks)
        self.assertEqual(sim.execution, (0, 0, 0))
        self.assertEqual(sim.lease, lease)
        sim.set_match_stopped(1.01, True)
        sim.tick(1.03)
        self.core.resume.assert_called_once_with(1.002)
        self.core.reset.assert_called_once()  # initial construction only

    def test_stop_blocks_late_motion_until_fresh_commands_after_release(self):
        sim = self.executing()
        sim.config['speed'] = dict(forward=2., lateral=1.5, yaw=1.8)
        sim.set_match_stopped(1., True)
        sim.tick(1.)
        header = dict(session=sim.session, lease=sim.lease, sent_at_ns=1_008_000_000)
        move = dict(vx=1., vy=0., vyaw=.2)
        for now, stopped in ((1.01, True), (1.03, False)):
            sim.set_match_stopped(now, stopped)
            sim.request(now, 'move', dict(header, api_id=2001), move)
            sim.request(now, 'look', dict(header, api_id=2004), dict(pitch=.5, yaw=.3))
            sim.kick(now, header['sent_at_ns'], [.4, 0., 0., 2.])
            self.send_ball(header['sent_at_ns'])
            sim.request(now, 'kick', dict(header, api_id=2038), dict(start=True))
            self.assertFalse(sim.visual or sim.pending_aux or sim.pending_kicks or sim.error)
            self.assertEqual(sim.last_ball_stamp, -1)
            self.assertEqual(sim.velocity, [0., 0., 0.])
            self.assertEqual((sim.pitch, sim.yaw), (0., 0.))
        sim.request(1.04, 'move', dict(header, api_id=2001, sent_at_ns=1_040_000_000), move)
        sim.tick(1.04)
        self.assertEqual(self.core.step.call_args.args[2], [1., 0., .2])

    def test_short_stop_between_ticks_preserves_cancel_ack_and_brakes_once(self):
        sim = self.executing()
        sim.output[92] = 1.
        sim.set_match_stopped(1.002, True)
        header = dict(api_id=2038, session=sim.session, lease=sim.lease, sent_at_ns=1_003_000_000)
        sim.request(1.003, 'cancel', header, dict(start=False))
        self.assertEqual(sim.visual_id, 'cancel')
        sim.set_match_stopped(1.004, False)
        sim.tick(1.006)
        self.core.resume.assert_called_once_with(1.006)
        self.assertFalse(sim.visual)
        sim.clock(.1)
        self.assertEqual(sim.resume_ns, -1)

    def test_stop_does_not_restart_standing_or_override_fall_damping(self):
        sim = self.controller
        self.core.step.return_value = [0.] * 96
        sim.set_match_stopped(1., True)
        sim.tick(1.)
        self.core.resume.assert_not_called()
        sim.set_match_stopped(1.01, False)
        sim.config['joints'] = dict(damping=[1.] * 22)
        sim.config['recovery'] = dict(heartbeat_grace=3.)
        sim.recovery_enabled = sim.recovery_needed = sim.recovery_running = True
        sim.session, sim.heartbeat_at = 'blue', 1.
        sim.set_match_stopped(1.02, True)
        header = dict(api_id=0, session=sim.session, lease=sim.lease, sent_at_ns=1_030_000_000)
        sim.heartbeat(1.03, header, dict(heartbeat_seq=1, recovery_allowed=True, walk_requested=True,
                                       game_revocations=0, recovery_revocations=0))
        self.assertEqual(sim.tick(1.03), sim.damping())
        self.assertFalse(sim.permission or sim.walk_requested or sim.recovery_running or sim.fault)
        self.core.getup_step.assert_not_called()
        self.core.resume.assert_not_called()

    def test_report_native_reason_while_walking_on_a_visual_kick(self):
        self.core.kick_status.return_value = dict(
            kick_decision="blocked",
            kick_detour=2,
            avoidance_braking=True,
            kick_ball_range_m=0.35,
            kick_target_mps=None,
        )
        status = self.controller.status(1.0)
        self.assertTrue(status["visual_active"])
        self.assertEqual(status["policy"], "walk")
        for key, value in self.core.kick_status.return_value.items():
            self.assertEqual(status[key], value)

    def test_do_not_guess_reason_with_old_bridge(self):
        self.core.kick_status.return_value = {}
        status = self.controller.status(1.0)
        self.assertTrue(status["ready"])
        self.assertNotIn("kick_decision", status)
        self.assertNotIn("kick_detour", status)

    def test_do_not_repeat_last_reason_after_sensor_loss(self):
        self.assertNotIn("kick_decision", self.controller.status(1.2))
        self.core.kick_status.assert_not_called()
