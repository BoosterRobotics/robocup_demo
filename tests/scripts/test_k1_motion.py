"""Exercise the service switch with real /proc and temporary locks, without robot IO."""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "k1-motion"
EXITED_PID = 2**31 - 1


def running(pid):
    return dict(LoadState="loaded", UnitFileState="enabled", ActiveState="active",
                SubState="running", MainPID=str(pid), LimitRTPRIOSoft="5", LimitRTPRIO="5")


class MotionSwitchTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_loader("k1_motion", SourceFileLoader("k1_motion", str(SCRIPT)))
        m = self.motion = importlib.util.module_from_spec(spec)
        with mock.patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
            spec.loader.exec_module(m)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        m.RUN = m.CPP = Path(tmp.name)
        m.GATE = m.RUN / "deploy.lock"
        m.DATA = m.RUN / "motion"
        self.manifest = m.DATA / "current/deployment.json"
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text(json.dumps(dict(workspace=str(m.CPP), domain=0, signature={})))
        m.ctl = mock.Mock(return_value="inactive")
        m.state = mock.Mock()
        m.manager = mock.Mock(return_value=(10, (10, 10)))
        m.time = mock.Mock()
        m.time.monotonic.return_value = 0
        m.subprocess = mock.Mock()
        m.subprocess.check_output.return_value = "test"

    def changes(self):
        return [c.args for c in self.motion.ctl.call_args_list if c.args[0] != "show"]

    def test_wrong_checkout_blocks_either_switch_before_strategy_locks(self):
        m = self.motion
        self.manifest.write_text(json.dumps(dict(workspace=str(m.CPP / "other"), domain=0, signature={})))
        for target in m.UNITS:
            with self.subTest(target=target), self.assertRaisesRegex(RuntimeError, "belongs to .*other"):
                m.select(target)
        self.assertFalse((m.CPP / ".runtime").exists())
        m.ctl.assert_not_called()
        m.state.assert_not_called()

    def test_busy_deployment_gate_blocks_manifest_read(self):
        m = self.motion
        with m.GATE.open("a") as lock:
            m.fcntl.flock(lock, m.fcntl.LOCK_EX)
            with mock.patch.object(m, "load_record") as load_record:
                with self.assertRaisesRegex(RuntimeError, "Lock busy"):
                    m.select("cpp")
                load_record.assert_not_called()
        m.ctl.assert_not_called()

    def test_malformed_or_missing_manifest_blocks_switch(self):
        m = self.motion
        for contents in ("{", "{}", '{"workspace": 42, "domain": 0, "signature": {}}', None):
            if contents is None:
                self.manifest.unlink()
            else:
                self.manifest.write_text(contents)
            for target in m.UNITS:
                with self.subTest(target=target, contents=contents):
                    with self.assertRaisesRegex(RuntimeError, "Invalid motion deployment manifest"):
                        m.select(target)
        m.ctl.assert_not_called()
        m.state.assert_not_called()

    def test_missing_snapshot_only_allowed_without_cpp_unit_for_python(self):
        m = self.motion
        self.manifest.unlink()
        self.manifest.parent.rmdir()
        m.ctl.return_value = "loaded"
        with self.assertRaisesRegex(RuntimeError, "Invalid motion deployment manifest"):
            m.select("python")
        m.ctl.side_effect = lambda *args: "not-found" if "LoadState" in args else "inactive"
        with self.assertRaisesRegex(RuntimeError, "Invalid motion deployment manifest"):
            m.select("cpp")
        m.state.side_effect = [running(os.getpid()), dict(running(0), LoadState="not-found"),
                               running(os.getpid())]
        m.fifo = mock.Mock(return_value=True)
        m.status = mock.Mock()
        m.select("python")
        m.status.assert_called_once()
        self.assertEqual(self.changes(), [])

    def test_cpp_exits_before_fd_scan_then_waits_for_restart(self):
        m = self.motion
        cpp, py = m.UNITS["cpp"], m.UNITS["python"]
        # select() opens the temporary gate in this process.
        states = {
            cpp: iter([running(EXITED_PID), dict(running(0), ActiveState="activating", SubState="auto-restart"),
                       running(42), running(42)]),
            py: iter([running(os.getpid()), dict(running(0), ActiveState="inactive", SubState="dead")]),
        }
        m.state.side_effect = lambda unit: next(states[unit])
        m.fifo = lambda pid: pid == 42
        m.status = mock.Mock()
        m.select("cpp")
        self.assertEqual(self.changes(), [("disable", "--now", py), ("restart", cpp)])

    def test_live_replacement_must_open_gate(self):
        m = self.motion
        m.state.side_effect = [running(EXITED_PID), running(42), running(42)]
        m.has_gate = mock.Mock(side_effect=[ProcessLookupError(), False, True])
        self.assertEqual(m.checked_state(m.UNITS["cpp"])["MainPID"], "42")
        self.assertEqual(m.has_gate.call_args_list, [mock.call(EXITED_PID), mock.call(42), mock.call(42)])

    def test_unverified_process_never_allows_switch(self):
        m = self.motion
        for result in (False, FileNotFoundError()):
            with self.subTest(result=result):
                m.state.return_value = running(42)
                m.has_gate = mock.Mock(side_effect=[result, result])
                m.time.monotonic.side_effect = [0, 1, 6]
                with self.assertRaisesRegex(RuntimeError, "deployment lock"):
                    m.select("cpp")
                self.assertEqual(self.changes(), [])

    def test_busy_checkout_blocks_switch_before_service_changes(self):
        m = self.motion
        runtime = m.CPP / ".runtime"
        runtime.mkdir()
        with (runtime / "strategy-lifecycle.lock").open("a") as lock:
            m.fcntl.flock(lock, m.fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "Lock busy"):
                m.select("cpp")
        m.state.assert_not_called()
        self.assertEqual(self.changes(), [])

    def test_permission_failure_is_not_a_process_exit(self):
        m = self.motion
        m.state.return_value = running(42)
        m.has_gate = mock.Mock(side_effect=PermissionError())
        with self.assertRaises(PermissionError):
            m.select("cpp")
        self.assertEqual(self.changes(), [])

    def test_exit_during_scheduler_checks_is_not_ready(self):
        m = self.motion
        self.assertFalse(m.fifo(EXITED_PID))
        with mock.patch.object(os, "sched_getscheduler", return_value=os.SCHED_FIFO):
            self.assertFalse(m.fifo(EXITED_PID))


if __name__ == "__main__":
    unittest.main()
