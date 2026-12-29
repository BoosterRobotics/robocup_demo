"""Check the ONNX input with SOCCER_BHUMAN_SIM_PREFIX pointing to a Studio motion install."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.framework.perception.bhuman_sim.bhuman_sim.native import NativeCore


class StudioKickVelocityTest(unittest.TestCase):
    def test_kick_speed_is_independent_of_the_approach(self):
        prefix = Path(os.getenv("SOCCER_BHUMAN_SIM_PREFIX", "install_motion_sim"))
        share = prefix / "share/bhuman_motion"
        core = NativeCore(prefix / "lib/libbhuman_motion_sim.so", share / "config/k1.yaml", share / "models")
        self.addCleanup(core.close)
        zero = [0.] * 3

        def sense(t):
            core.observe(t, [0.] * 22, [0.] * 22, zero, zero, False)

        sense(1.)
        core.start(1.)
        for i in range(1, 101):
            t = 1. + i * .02
            sense(t)
            core.step(t, .02, zero, False, 0., 0.)

        session = core.sessions[1]
        with patch.object(session, "run", wraps=session.run) as infer:
            for t, strong, velocity, expected in (
                (3.02, False, [1.2, -.6], [.12, -.06]),
                (3.04, True, [3., -4.], [.12, -.16]),
                (3.06, False, None, [.02, -.01]),
            ):
                sense(t)
                core.ball([.15, 0., .2, -.1, 0., 2., t, t, t, t + .15, *core.snapshot()[:3]],
                          strong=strong, stamp=round(t * 1e9), kick_velocity=velocity)
                output = core.step(t, .02, zero, True, 0., 0.)
                self.assertEqual(output[94], 2 if strong else 1)
                infer.assert_called_once()
                observation = infer.call_args.args[1][session.get_inputs()[0].name]
                np.testing.assert_allclose(observation[0, 51:53], expected, atol=1e-6)
                infer.reset_mock()
