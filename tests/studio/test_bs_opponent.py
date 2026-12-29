"""Exercise the Studio tasks without changing a running simulation."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch
from zipfile import ZipFile, ZipInfo

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts/bs"), *sys.path]):
    import bs_opponent as bs
    from prepare_project import prepare_project

BOTH = bs.LEGACY
EMPTY = {"1": [], "2": [], "motion": [], "status": {}, "legacy": False}
FULL = {**EMPTY, **{group: [[str(n), str(start + n), "100"] for n in range(1, 6)]
                  for group, start in (("1", 10), ("2", 20), ("motion", 40))}}
FULL["status"] = {str(n): dict(pid=40 + n, mode=3, custom=True, ready=True, policy="walk",
                               waiting_clock=False, sim_us=1000000, error="")
                  for n in range(1, 6)}
PAUSED = {**FULL, "status": {key: dict(info, mode=-1, custom=False, ready=False, waiting_clock=True, sim_us=-1)
                            for key, info in FULL["status"].items()}}


class StudioProjectTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        self.project = self.directory / "project.json"
        shutil.copy(bs.ROOT / ".booster-studio/project.template.json", self.directory)

    def test_studio_settings_stay_out_of_agent_manifests(self):
        # The official bundler rejects IDE settings as unknown runtime fields.
        for path in ("agent.toml", "studio/opponent/agent.toml"):
            with self.subTest(path=path):
                manifest = (bs.ROOT / path).read_text(encoding="utf-8")
                self.assertNotRegex(manifest, r"(?m)^\s*\[\s*booster_studio\s*\]")

    def test_fresh_project_has_the_match_scene_without_a_device(self):
        prepare_project(self.directory)
        self.assertEqual(json.loads(self.project.read_text()), {
            "version": 2, "scene": {"mode": "pinned", "id": bs.SCENE}, "projectMode": "soccer-match"})

    def test_preserve_device_and_leave_configured_project_untouched(self):
        local = {"version": 2, "scene": {"mode": "follow-target"}, "updatedAt": 123,
                 "agentDevTarget": {"serialNumber": "test", "deviceType": "virtual"}}
        self.project.write_text(json.dumps(local))
        prepare_project(self.directory)
        project = json.loads(self.project.read_text())
        self.assertEqual(project["agentDevTarget"], local["agentDevTarget"])
        self.assertEqual(project["updatedAt"], 123)
        self.assertEqual(project["scene"], {"mode": "pinned", "id": bs.SCENE})
        self.assertEqual(project["projectMode"], "soccer-match")
        self.project.write_text(json.dumps(project, indent=2))
        prepare_project(self.directory)
        self.assertEqual(self.project.read_text(), json.dumps(project, indent=2))

    def test_invalid_or_newer_project_is_not_overwritten(self):
        for raw in ("{", "[]", '{"version": 3}', '{"agentDevTarget": []}'):
            self.project.write_text(raw)
            for check in (False, True):
                with self.subTest(raw=raw, check=check), self.assertRaises(ValueError):
                    prepare_project(self.directory, check=check)
            self.assertEqual(self.project.read_text(), raw)

    def test_check_preserves_new_and_legacy_workspaces(self):
        prepare_project(self.directory, check=True)
        self.assertFalse(self.project.exists())
        previous = '{"version": 1, "sceneId": "old", "agentDevTarget": null}'
        self.project.write_text(previous)
        prepare_project(self.directory, check=True)
        self.assertEqual(self.project.read_text(), previous)


@patch.object(bs, "docker")
class RunnerTest(unittest.TestCase):
    def test_sandbox_cleanup_precedes_final_team_status(self, docker):
        logs = "".join(f"[SANDBOX] kill cgroup {bs.CGROUP}/team_{n} pids=[]\n" for n in (1, 2))
        for args, teams in [(("--stop",), {}), (("--stop",), {"1": bs.DEMO}),
                            (("--team", "2", "--agent", bs.LEGACY_BLUE), BOTH),
                            (("--teams", bs.DEMO, bs.LEGACY_BLUE), BOTH)]:
            with self.subTest(args=args, teams=teams):
                docker.return_value = logs + json.dumps(teams) + "\n"
                self.assertEqual(bs.runner("pitch", *args), teams)

    def test_install_returns_agent_description(self, docker):
        args = ("--install", "home.agent", "--agent", bs.DEMO)
        description = dict(agentId=bs.DEMO, agentDirKey=None, manifest={"id": bs.DEMO})
        docker.return_value = "[SANDBOX] kill cgroup team_1 pids=[]\n" + json.dumps(description)
        self.assertEqual(bs.runner("pitch", *args), description)
        for value in (None, {}, {"agentId": bs.LEGACY_BLUE}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                docker.return_value = json.dumps(value)
                bs.runner("pitch", *args)

    def test_invalid_final_result_is_never_treated_as_stopped(self, docker):
        for output in ("", "[SANDBOX] kill cgroup team_1 pids=[]", "{}\nerror: failed", "{",
                       "null", "[]", "false", '{"error":"failed"}', '{"1":null}'):
            with self.subTest(output=output), self.assertRaises(ValueError):
                docker.return_value = output
                bs.runner("pitch", "--stop")

    def test_launcher_exit_failure_propagates_even_with_json(self, docker):
        docker.side_effect = subprocess.CalledProcessError(1, "docker", output="{}", stderr="error: failed")
        with self.assertRaises(subprocess.CalledProcessError):
            bs.runner("pitch", "--stop")


class StudioTaskTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.args = SimpleNamespace(container="pitch", legacy=True, check_red=False, status=False, stop=False,
                                    wait_home=False, redeploy=False, red_package=root / "red.agent",
                                    home_package=root / "home.agent", away_package=root / "away.agent")
        for path, agent in [(self.args.home_package, bs.DEMO), (self.args.away_package, bs.LEGACY_BLUE),
                            (self.args.red_package, bs.RED)]:
            with ZipFile(path, "w") as package:
                package.writestr("agent.json", json.dumps(dict(id=agent, requirements=dict(
                    models=["Booster K1"], platforms=["sim_x86_64"]))))
                if agent == bs.DEMO:
                    for name in bs.MOTION_FILES:
                        item = ZipInfo(name)
                        item.external_attr = 0o755 << 16
                        package.writestr(item, b"test")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(bs, "RED_SHA256", hashlib.sha256(self.args.red_package.read_bytes()).hexdigest()))
        stack.enter_context(patch.object(bs, "PACKAGES", root / "packages"))
        self.output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.cleanup = stack.enter_context(patch.object(bs.subprocess, "run"))
        self.docker = stack.enter_context(patch.object(bs, "docker", return_value="/tmp/k1demo.test"))
        self.game = stack.enter_context(patch.object(bs, "game_state", return_value="initial"))
        self.runner = stack.enter_context(patch.object(bs, "runner"))
        self.wait = stack.enter_context(patch.object(bs, "wait_for_players", return_value=FULL))
        self.snapshot = stack.enter_context(patch.object(bs, "player_snapshot", return_value=FULL))

    def test_switch_toolbar_to_original_red_and_demo_blue(self):
        self.args.legacy = False
        self.args.wait_home = True
        self.args.away_package.unlink()
        self.docker.side_effect = ["ready", "/tmp/k1demo.test", "", ""]
        self.runner.side_effect = [bs.TOOLBAR, bs.TOOLBAR, {}, {}, {}, {}, {}, bs.EXPECTED]
        bs.run(self.args)
        self.docker.assert_has_calls([
            call("cp", str(self.args.home_package), "pitch:/tmp/k1demo.test/away.agent"),
            call("cp", str(self.args.red_package), "pitch:/tmp/k1demo.test/home.agent")])
        self.assertEqual(self.runner.call_args_list, [
            call("pitch", "--status"), call("pitch", "--status"), call("pitch", "--stop"),
            call("pitch", "--status"),
            call("pitch", "--install", "/tmp/k1demo.test/home.agent", "--agent", bs.RED),
            call("pitch", "--install", "/tmp/k1demo.test/away.agent", "--agent", bs.DEMO),
            call("pitch", "--status"), call("pitch", "--publish-logs", "--teams", bs.RED, bs.DEMO)])
        self.wait.assert_called_once_with("pitch", bs.EXPECTED)
        self.assertIn("Blue ready 5/5", self.output.getvalue())
        self.assertIn("Click Start", self.output.getvalue())

    def test_redeploy_red_on_empty_pitch(self):
        self.args.legacy = False
        self.args.redeploy = True
        self.runner.side_effect = [{}, {}, {}, {}, {}, bs.EXPECTED]
        bs.run(self.args)
        self.assertNotIn(call("pitch", "--stop"), self.runner.call_args_list)
        self.runner.assert_called_with("pitch", "--publish-logs", "--teams", bs.RED, bs.DEMO)
        self.wait.assert_called_once_with("pitch", bs.EXPECTED)

    def test_check_red_offline_and_refuse_damaged_archive_before_switch(self):
        self.args.legacy = False
        self.args.check_red = True
        bs.run(self.args)
        self.game.assert_not_called()
        self.runner.assert_not_called()
        self.args.check_red = False
        self.runner.return_value = bs.TOOLBAR
        self.args.red_package.write_bytes(b"damaged")
        with self.assertRaisesRegex(SystemExit, "digest"):
            bs.run(self.args)
        self.runner.assert_called_once_with("pitch", "--status")
        self.docker.assert_not_called()

    def test_no_stop_if_referee_changes_during_copy(self):
        self.args.legacy = False
        self.runner.return_value = bs.TOOLBAR
        self.game.side_effect = ["initial", "ready"]
        with self.assertRaisesRegex(SystemExit, "changed"):
            bs.run(self.args)
        self.assertEqual(self.runner.call_args_list, [call("pitch", "--status")] * 2)
        self.cleanup.assert_called_once()

    def test_status_detects_demo_away_from_running_teams(self):
        self.args.status = True
        self.game.return_value = "playing"
        self.runner.return_value = bs.EXPECTED
        self.snapshot.return_value = dict(FULL, **{"1": FULL["1"][:-1]})
        bs.run(self.args)
        self.snapshot.assert_called_once_with("pitch", bs.EXPECTED)
        self.runner.assert_called_once_with("pitch", "--status")
        output = self.output.getvalue()
        self.assertIn("K1 Brain 5/5", output)
        self.assertIn("B-Human 4/5", output)
        self.assertIn("Blue ready 5/5", output)
        for n in range(6, 11):
            self.assertIn(f"robot{n}  Custom active", output)

    def test_switch_back_to_legacy_uses_saved_package_after_toolbar_clean(self):
        away = self.args.away_package
        bs.PACKAGES.mkdir()
        saved = away.rename(bs.PACKAGES / away.name)
        self.runner.side_effect = [bs.EXPECTED, bs.EXPECTED, {}, {}, {}, {}, {}, BOTH]
        with patch.object(bs, "DEFAULT_AWAY", away):
            bs.run(self.args)
        self.docker.assert_any_call("cp", str(saved), "pitch:/tmp/k1demo.test/away.agent")
        self.runner.assert_called_with("pitch", "--publish-logs", "--teams", bs.DEMO, bs.LEGACY_BLUE,
                                       "--away-agent-dir-key", bs.AWAY_KEY)
        self.wait.assert_called_once_with("pitch", BOTH)
        self.cleanup.assert_called_once()

    def test_install_and_start_both_when_idle(self):
        self.args.redeploy = True
        self.runner.side_effect = [{}, {}, {}, {}, {}, BOTH]
        bs.run(self.args)
        self.runner.assert_has_calls([
            call("pitch", "--install", "/tmp/k1demo.test/home.agent", "--agent", bs.DEMO),
            call("pitch", "--install", "/tmp/k1demo.test/away.agent", "--agent", bs.LEGACY_BLUE,
                 "--agent-dir-key", bs.AWAY_KEY),
            call("pitch", "--status"),
            call("pitch", "--publish-logs", "--teams", bs.DEMO, bs.LEGACY_BLUE, "--away-agent-dir-key", bs.AWAY_KEY)])
        self.cleanup.assert_called_once()
        self.wait.assert_called_once_with("pitch", BOTH)
        self.assertIn("Red ready 5/5", self.output.getvalue())
        self.assertIn("Click Start", self.output.getvalue())

    def test_redeploy_requires_empty_pitch(self):
        self.args.redeploy = True
        self.runner.return_value = BOTH
        self.game.return_value = "finished"
        with self.assertRaisesRegex(SystemExit, "A team is still running"):
            bs.run(self.args)
        self.runner.assert_called_once_with("pitch", "--status")
        self.docker.assert_not_called()

    def test_no_install_over_unrelated_away_team(self):
        for teams in ({"2": "another.project"}, {"1": bs.DEMO, "2": "another.project"},
                      {"2": bs.STUDIO_AI}):
            self.runner.return_value = teams
            with self.assertRaisesRegex(SystemExit, "Another away team"):
                bs.run(self.args)
        self.docker.assert_not_called()

    def test_no_stop_of_unrelated_away_team(self):
        self.args.stop = True
        self.runner.return_value = {"1": bs.DEMO, "2": "another.project"}
        with self.assertRaisesRegex(SystemExit, "Another away team"):
            bs.run(self.args)
        self.runner.assert_called_once_with("pitch", "--status")

    def test_replace_only_away_after_studio_launch(self):
        self.args.home_package.unlink()
        home = {"1": bs.DEMO}
        self.runner.side_effect = [home, home, BOTH]
        bs.run(self.args)
        self.runner.assert_called_with("pitch", "--team", "2", "--agent", bs.LEGACY_BLUE,
                                       "--agent-dir-key", bs.AWAY_KEY, "--package", "/tmp/k1demo.test/away.agent")
        self.assertEqual([c.args[0] for c in self.docker.call_args_list], ["exec", "cp"])
        self.wait.assert_called_once_with("pitch", BOTH)

    def test_no_start_prompt_when_players_fail(self):
        self.runner.return_value = BOTH
        self.wait.side_effect = SystemExit("Home team exited")
        with self.assertRaisesRegex(SystemExit, "Home team exited"):
            bs.run(self.args)
        self.assertNotIn("Click Start", self.output.getvalue())
        self.cleanup.assert_called_once()

    def test_paused_pitch_suggests_resuming_without_claiming_custom(self):
        self.runner.return_value = BOTH
        self.wait.return_value = PAUSED
        bs.run(self.args)
        self.assertIn("Custom 0/5", self.output.getvalue())
        self.assertIn("Red ready 0/5", self.output.getvalue())
        self.assertIn("Waiting for simulation clock", self.output.getvalue())
        self.assertIn("confirm Custom 5/5 and Red ready 5/5 before kickoff", self.output.getvalue())
        self.assertNotIn("Click Start", self.output.getvalue())

    def test_old_home_package_rejected_before_deploy(self):
        self.runner.return_value = {}
        with ZipFile(self.args.home_package) as packaged:
            meta = packaged.read("agent.json")
        with ZipFile(self.args.home_package, "w") as legacy:
            legacy.writestr("agent.json", meta)
        with self.assertRaisesRegex(SystemExit, "Missing motion files.*bs_motion"):
            bs.run(self.args)
        self.docker.assert_not_called()
        self.runner.assert_called_once_with("pitch", "--status")

    def test_old_home_running_prevents_replacement_of_away(self):
        self.runner.return_value = {"1": bs.DEMO, "2": bs.STUDIO_AI}
        self.snapshot.return_value = {**EMPTY, "1": FULL["1"], "legacy": True}
        with self.assertRaisesRegex(SystemExit, "legacy.*bs_motion"):
            bs.run(self.args)
        self.docker.assert_not_called()
        self.runner.assert_called_once_with("pitch", "--status")

    def test_packaged_motion_requires_execute_permission_for_simulator(self):
        self.runner.return_value = {}
        with ZipFile(self.args.home_package) as package:
            entries = [(item, package.read(item)) for item in package.infolist()]
        with ZipFile(self.args.home_package, "w") as package:
            for item, data in entries:
                if item.filename == bs.MOTION_BINARY:
                    item.external_attr = 0o644 << 16
                package.writestr(item, data)
        with self.assertRaisesRegex(SystemExit, "bs_motion is not executable"):
            bs.run(self.args)
        self.docker.assert_not_called()
        self.runner.assert_called_once_with("pitch", "--status")

    @patch.object(bs.time, "sleep")
    def test_toolbar_waits_for_both_ready_then_replaces_only_away(self, sleep):
        self.args.wait_home = True
        self.args.home_package.unlink()
        studio = {"1": bs.DEMO, "2": "com.booster.default3v3ai"}
        self.docker.side_effect = ["", "ready", "ready", "/tmp/k1demo.test", ""]
        self.runner.side_effect = [{}, studio, studio, BOTH]
        bs.run(self.args)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual([c.args[1] for c in self.runner.call_args_list],
                         ["--status", "--status", "--status", "--team"])
        self.assertEqual(self.runner.call_args.args[2], "2")

    def test_toolbar_does_not_cold_start_on_timeout(self):
        self.args.wait_home = True
        with patch.object(bs.time, "monotonic", side_effect=[0, 1, 181]), patch.object(bs.time, "sleep"):
            with self.assertRaisesRegex(SystemExit, "Studio deployment timed out"):
                bs.run(self.args)
        self.runner.assert_not_called()
        self.cleanup.assert_not_called()

    def test_toolbar_reports_new_failure_without_replacing_away(self):
        self.args.wait_home = True
        self.docker.return_value = "failed"
        with self.assertRaisesRegex(SystemExit, "Home team.*failed to start"):
            bs.run(self.args)
        self.runner.assert_not_called()
        self.cleanup.assert_not_called()

    @patch.object(bs.time, "sleep")
    def test_toolbar_waits_for_container_and_referee(self, sleep):
        self.args.container = None
        self.args.wait_home = True
        self.docker.side_effect = ["ready", "ready", "ready", "/tmp/k1demo.test", ""]
        self.game.side_effect = [bs.subprocess.CalledProcessError(7, "curl"),
                                 bs.StudioStarting(), "initial", "initial"]
        self.runner.side_effect = [BOTH, BOTH, BOTH]
        with patch.object(bs, "find_container", side_effect=[bs.StudioStarting(), "pitch", "pitch", "pitch"]):
            bs.run(self.args)
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual([c.args[1] for c in self.runner.call_args_list], ["--status", "--status", "--team"])

    def test_toolbar_rejects_another_project(self):
        self.args.wait_home = True
        self.docker.return_value = "ready"
        self.runner.return_value = {"1": "another.project", "2": "default"}
        with self.assertRaisesRegex(SystemExit, "Another home team"):
            bs.run(self.args)
        self.runner.assert_called_once_with("pitch", "--status")
        self.cleanup.assert_not_called()

    def test_rebuild_missing_default_away_after_studio_clean(self):
        away = self.args.away_package
        data = away.read_bytes()
        away.unlink()
        self.cleanup.side_effect = lambda cmd, **kw: away.write_bytes(data) if cmd[0] == sys.executable else None
        self.runner.side_effect = [BOTH, BOTH, BOTH]
        with patch.object(bs, "DEFAULT_AWAY", away):
            bs.run(self.args)
        self.assertEqual(self.cleanup.call_args_list[0], call(
            [sys.executable, str(bs.ROOT / "scripts/bs/build_opponent.py")], check=True))

    def test_missing_project_requires_a_unique_virtual_robot(self):
        with patch.object(Path, "read_text", side_effect=FileNotFoundError):
            self.docker.return_value = "a-k1 registry/virtual-robot:1"
            self.assertEqual(bs.find_container(), "a-k1")
            self.docker.return_value += "\nb-k1 registry/virtual-robot:1"
            with self.assertRaisesRegex(SystemExit, "Multiple K1 virtual robots"):
                bs.find_container()

    def test_malformed_project_cannot_select_a_container(self):
        for raw in ("[]", '{"agentDevTarget": []}', '{"agentDevTarget": "invalid"}'):
            with self.subTest(raw=raw), patch.object(Path, "read_text", return_value=raw):
                with self.assertRaises(ValueError):
                    bs.find_container()
        self.docker.assert_not_called()

    def test_select_studio_target_and_reject_ambiguity(self):
        self.docker.return_value = "a-k1 registry/virtual-robot:1\nb-k1 registry/virtual-robot:1"
        with patch.object(Path, "read_text", return_value="{}"):
            with self.assertRaises(SystemExit):
                bs.find_container()
        target = dict(robotType="RemoteVirtualRobot", serialNumber="b")
        with patch.object(Path, "read_text", return_value=json.dumps(dict(agentDevTarget=target))):
            self.assertEqual(bs.find_container(), "b-k1")

    def test_refuse_foreign_home_or_active_match(self):
        for teams, state in [({"1": "other.agent"}, "initial"), (BOTH, "playing")]:
            self.runner.return_value = teams
            self.game.return_value = state
            with self.assertRaises(SystemExit):
                bs.run(self.args)
        self.docker.assert_not_called()

    def test_virtual_device_without_robot_type_and_incompatible_targets(self):
        self.docker.return_value = "a-k1 registry/virtual-robot:1"
        target = dict(deviceType="virtual", serialNumber="a")
        with patch.object(Path, "read_text", return_value=json.dumps(dict(agentDevTarget=target))):
            self.assertEqual(bs.find_container(), "a-k1")
        for extra in (dict(robotType="PhysicalRobot"), dict(model="Booster T2"), dict(deviceType="real")):
            data = json.dumps(dict(agentDevTarget={**target, **extra}))
            with patch.object(Path, "read_text", return_value=data), self.assertRaises(SystemExit):
                bs.find_container()

    def test_abort_if_match_starts_during_install(self):
        self.game.side_effect = ["initial", "initial", "ready"]
        self.runner.return_value = {}
        with self.assertRaisesRegex(SystemExit, "changed"):
            bs.run(self.args)
        self.assertFalse(any("--teams" in c.args for c in self.runner.call_args_list))
        self.cleanup.assert_called_once()

    def test_status_is_read_only_even_during_play(self):
        self.args.status = True
        self.game.return_value = "playing"
        self.runner.return_value = BOTH
        status = dict(FULL["status"])
        status["3"] = dict(status["3"], ready=False, policy="fallen", error="recovery_attempts_exhausted")
        self.snapshot.return_value = {**FULL, "2": FULL["2"][:-1], "status": status}
        bs.run(self.args)
        self.assertIn("K1 Brain 5/5  •  bhuman_motion 5/5  •  Custom 5/5  •  B-Human 4/5", self.output.getvalue())
        self.assertIn("Red ready 4/5", self.output.getvalue())
        self.assertIn("robot1  Custom active  mode=3  ready=True  policy=walk", self.output.getvalue())
        self.assertIn("robot3  Custom active  mode=3  ready=False  policy=fallen  error=recovery_attempts_exhausted",
                      self.output.getvalue())
        self.snapshot.assert_called_once_with("pitch", BOTH)
        self.wait.assert_not_called()
        self.runner.assert_called_once_with("pitch", "--status")
        self.docker.assert_not_called()

    def test_stop_after_finish(self):
        self.args.stop = True
        self.game.return_value = "finished"
        self.runner.side_effect = [BOTH, {}]
        bs.run(self.args)
        self.runner.assert_called_with("pitch", "--stop")
        self.docker.assert_not_called()

    def test_stop_reports_remaining_team(self):
        self.args.stop = True
        self.runner.side_effect = [BOTH, {"1": bs.DEMO}]
        with self.assertRaisesRegex(SystemExit, "A team is still running"):
            bs.run(self.args)

    def test_wrong_package_fails_before_copy(self):
        self.args.away_package = self.args.home_package
        self.runner.return_value = {}
        with self.assertRaisesRegex(SystemExit, "Agent ID"):
            bs.run(self.args)
        self.docker.assert_not_called()

    def test_malformed_package_metadata_fails_before_copy(self):
        self.runner.return_value = {}
        for requirements in (None, [], {"models": "Booster K1", "platforms": "sim_x86_64"}):
            with self.subTest(requirements=requirements):
                with ZipFile(self.args.away_package, "w") as package:
                    package.writestr("agent.json", json.dumps({"id": bs.LEGACY_BLUE, "requirements": requirements}))
                with self.assertRaisesRegex(SystemExit, "must support K1"):
                    bs.run(self.args)
        self.docker.assert_not_called()


class ReadinessTest(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.runner = stack.enter_context(patch.object(bs, "runner", return_value=BOTH))
        self.snapshot = stack.enter_context(patch.object(bs, "player_snapshot", return_value=FULL))
        self.sleep = stack.enter_context(patch.object(bs.time, "sleep"))
        stack.enter_context(patch.object(bs.time, "monotonic", side_effect=range(60)))

    def test_wait_for_stable_processes_after_gap_and_pid_reuse(self):
        missing = {**FULL, "1": FULL["1"][:-1]}
        restarted = {**FULL, "2": [*FULL["2"][:-1], ["5", "25", "200"]]}
        self.snapshot.side_effect = [FULL, FULL, missing, FULL, FULL, *([restarted] * 5)]
        self.assertEqual(bs.wait_for_players("pitch", BOTH), restarted)
        self.assertEqual(self.sleep.call_count, 9)
        self.assertEqual(self.runner.call_args_list, [call("pitch", "--status")] * 10)

    def test_duplicate_and_invalid_numbers_cannot_be_ready(self):
        self.snapshot.return_value = {
            **FULL,
            "1": [*FULL["1"][:-1], ["4", "19", "100"]],
            "2": [*FULL["2"][:-1], ["6", "29", "100"]],
        }
        with self.assertRaisesRegex(SystemExit, "Timed out.*K1 Brain 4/5.*1, 2, 3, 4, 4.*B-Human 4/5.*4, 6"):
            bs.wait_for_players("pitch", BOTH)

    def test_wait_for_motion_restart_but_ignore_policy_changes(self):
        new_status = {**FULL["status"], "1": dict(FULL["status"]["1"], policy="kick")}
        restarted = {**FULL, "motion": [["1", "41", "200"], *FULL["motion"][1:]]}
        self.snapshot.side_effect = [FULL, FULL, restarted, restarted, restarted, restarted,
                                     dict(restarted, status=new_status)]
        self.assertEqual(bs.wait_for_players("pitch", BOTH)["status"], new_status)
        self.assertEqual(self.sleep.call_count, 6)

    def test_missing_controller_prevents_start(self):
        self.snapshot.return_value = {**FULL, "motion": FULL["motion"][:-1]}
        with self.assertRaisesRegex(SystemExit, "Timed out.*bhuman_motion 4/5"):
            bs.wait_for_players("pitch", BOTH)

    def test_incomplete_or_unconfirmed_custom_prevents_start(self):
        status = dict(FULL["status"])
        status["2"] = dict(status["2"], mode=2)
        status["3"] = dict(status["3"], custom=False)
        status["4"] = PAUSED["status"]["4"]
        del status["5"]
        self.snapshot.return_value = dict(FULL, status=status)
        with self.assertRaisesRegex(SystemExit, "Timed out.*Custom 1/5") as error:
            bs.wait_for_players("pitch", BOTH)
        self.assertIn("robot2  Custom inactive  mode=2", str(error.exception))
        self.assertIn("robot5  No valid motion status", str(error.exception))

    def test_all_controllers_waiting_for_clock_allows_paused_pitch(self):
        self.snapshot.return_value = PAUSED
        self.assertEqual(bs.wait_for_players("pitch", BOTH), PAUSED)
        self.assertEqual(self.sleep.call_count, 4)

    def test_wait_for_all_five_ready_even_when_already_in_custom(self):
        status = dict(FULL["status"])
        status["4"] = dict(status["4"], ready=False)
        self.snapshot.side_effect = [dict(FULL, status=status)] * 6 + [FULL]
        self.assertEqual(bs.wait_for_players("pitch", BOTH), FULL)
        self.assertEqual(self.sleep.call_count, 6)

    def test_custom_without_readiness_reports_failed_robot(self):
        status = dict(FULL["status"])
        status["1"] = dict(status["1"], ready=False, policy="fallen", error="recovery_attempts_exhausted")
        self.snapshot.return_value = dict(FULL, status=status)
        with self.assertRaisesRegex(SystemExit, "Timed out.*Custom 5/5.*Red ready 4/5") as error:
            bs.wait_for_players("pitch", BOTH)
        self.assertIn("robot1  Custom active  mode=3  ready=False  policy=fallen  error=recovery_attempts_exhausted",
                      str(error.exception))

    def test_waiting_controllers_require_stopped_clocks(self):
        status = dict(PAUSED["status"])
        status["3"] = dict(status["3"], sim_us=100)
        frozen = dict(PAUSED, status=status)
        self.snapshot.side_effect = [PAUSED] * 4 + [frozen] * 5
        self.assertEqual(bs.wait_for_players("pitch", BOTH), frozen)
        self.assertEqual(self.sleep.call_count, 8)

    def test_partial_clock_gap_does_not_bypass_readiness(self):
        status = dict(PAUSED["status"])
        status["3"] = FULL["status"]["3"]
        self.snapshot.return_value = dict(FULL, status=status)
        with self.assertRaisesRegex(SystemExit, "Timed out.*Custom 1/5.*Red ready 1/5"):
            bs.wait_for_players("pitch", BOTH)

    def test_extra_player_cannot_be_ready(self):
        self.snapshot.return_value = {**FULL, "1": [*FULL["1"], ["5", "19", "100"]]}
        with self.assertRaisesRegex(SystemExit, "Timed out.*4, 5, 5"):
            bs.wait_for_players("pitch", BOTH)

    def test_dead_or_replaced_runner_aborts_without_stopping_anyone(self):
        for result in ({"2": bs.LEGACY_BLUE}, {"1": bs.DEMO, "2": "other.project"}):
            self.runner.side_effect = [BOTH, result]
            with self.assertRaisesRegex(SystemExit, "exited or changed"):
                bs.wait_for_players("pitch", BOTH)
        self.assertEqual(self.runner.call_args_list, [call("pitch", "--status")] * 4)


class ProbeTest(unittest.TestCase):
    """Run the exact container probes against a simulated /proc and launcher."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.install = f"/extract/{bs.DEMO}/res/brain/install"
        self.folder = "/tmp/booster_agent/k1demo-match"

    def process(self, team, pid, argv, state="S"):
        cgroup = self.root / f"team_{team}"
        cgroup.mkdir(exist_ok=True)
        with (cgroup / "cgroup.procs").open("a") as members:
            members.write(f"{pid}\n")
        proc = self.root / str(pid)
        proc.mkdir()
        (proc / "cmdline").write_bytes(("\0".join(argv) + "\0").encode())
        (proc / "stat").write_text(f"{pid} (comm with ) spaces) {state} " + "0 " * 18 + "100 0")

    def probe(self, script, *args):
        return subprocess.check_output([sys.executable, "-B", "-c", script, self.root, *args],
                                       text=True).strip()

    def test_red_requires_matching_native_identity_and_demo_uses_away_names(self):
        player = (f"/extract/{bs.RED}/agent/de_bhuman_studio_red/lib/python3.10/"
                  "site-packages/de_bhuman_studio_red/player.py")
        runtime = f"/extract/{bs.RED}/res/bhuman"
        for n in range(1, 6):
            self.process(1, 10 + n, ["python3", player, str(n), "--runtime", runtime])
            record = self.root / f"{10+n}/root/tmp/booster_agent/robot{n}.ready.json"
            record.parent.mkdir(parents=True)
            info = dict(pid=10 + n, team_id=1, player_id=n, namespace=f"robot{n}")
            record.write_text(json.dumps(info))
            robot = f"robot{n+5}"
            self.process(2, 20 + n, [self.install + "/lib/brain/brain_node", "--ros-args", "--params-file",
                                     f"{self.folder}/{robot}.yaml", "-r", f"__ns:=/k1_demo/{robot}"])
            self.process(2, 40 + n, [self.install + "/lib/bhuman_motion/bs_motion", robot,
                                     self.install + "/share/bhuman_motion"])
            state = self.root / f"{40+n}/root{self.folder}/{robot}.motion"
            state.parent.mkdir(parents=True)
            state.write_text(json.dumps(FULL["status"][str(n)]))
        args = (bs.PLAYER_PROBE, self.root, bs.DEMO, bs.RED, "2")
        self.assertEqual(json.loads(self.probe(*args)), FULL)
        record.unlink()
        for change in (None, dict(pid=99), dict(team_id=2), dict(player_id=4), dict(namespace="robot10")):
            with self.subTest(change=change):
                if change:
                    record.write_text(json.dumps({**info, **change}))
                self.assertEqual(json.loads(self.probe(*args))["1"], FULL["1"][:-1])

    def test_cgroups_namespaces_and_jerseys(self):
        brain = self.install + "/lib/brain/brain_node"
        runtime = f"/extract/{bs.AWAY_KEY}/res/bhuman"
        for n in range(1, 6):
            home = [brain, "--ros-args", "--params-file", f"{self.folder}/robot{n}.yaml", "-r", f"__ns:=/k1_demo/robot{n}"]
            away = ["/usr/bin/python3", runtime + "/player.py", str(n), "--runtime", runtime]
            motion = [self.install + "/lib/bhuman_motion/bs_motion", f"robot{n}", self.install + "/share/bhuman_motion"]
            self.process(1, 40 + n, motion)
            directory = self.root / f"{40+n}/root{self.folder}"
            directory.mkdir(parents=True)
            (directory / f"robot{n}.motion").write_text(json.dumps(FULL["status"][str(n)]))
            self.process(1, 10 + n, home)
            self.process(2, 20 + n, away)
        self.process(1, 31, away)
        self.process(2, 32, home)
        self.process(1, 33, home, state="Z")
        self.process(2, 34, ["python3", "/another/player.py", "1", "--runtime", "/another"])
        self.process(2, 35, ["/bin/sh", "-c", " ".join(away)])
        self.process(2, 36, away)
        self.process(2, 38, motion)
        self.process(1, 39, motion, state="Z")
        (self.root / "36/cmdline").unlink()
        self.assertEqual(json.loads(self.probe(bs.PLAYER_PROBE, self.root, bs.DEMO, bs.AWAY_KEY, "1")), FULL)
        self.process(1, 37, [*home[:-1], "__ns:=/k1_demo/robot1"])
        roster = json.loads(self.probe(bs.PLAYER_PROBE, self.root, bs.DEMO, bs.AWAY_KEY, "1"))
        self.assertEqual(roster["1"][-1][0], "?")

    def test_missing_stale_malformed_or_unrelated_motion_heartbeat(self):
        home = [self.install + "/lib/brain/brain_node", "--ros-args", "--params-file",
                f"{self.folder}/robot1.yaml", "-r", "__ns:=/k1_demo/robot1"]
        motion = [self.install + "/lib/bhuman_motion/bs_motion", "robot1", self.install + "/share/bhuman_motion"]
        self.process(1, 11, home)
        self.process(1, 41, motion)
        directory = self.root / f"41/root{self.folder}"
        directory.mkdir(parents=True)
        state = directory / "robot1.motion"
        info = FULL["status"]["1"]
        for content in (None, "{", "[]", json.dumps(dict(info, pid=42)), json.dumps(dict(info, custom="false")),
                        json.dumps(dict(info, sim_us=None)), json.dumps(dict(info, ready="true")),
                        json.dumps(info)):
            if content is not None:
                state.write_text(content)
            if content == json.dumps(info):
                os.utime(state, (1, 1))
            roster = json.loads(self.probe(bs.PLAYER_PROBE, self.root, bs.DEMO, bs.AWAY_KEY, "1"))
            self.assertEqual(roster["status"], {})
            self.assertEqual(roster["motion"], [["1", "41", "100"]])

    def test_legacy_home_checked_inside_brain_mount(self):
        home = [self.install + "/lib/brain/brain_node", "--ros-args", "--params-file",
                f"{self.folder}/robot1.yaml", "-r", "__ns:=/k1_demo/robot1"]
        self.process(1, 11, home)
        binary = self.root / f"11/root/extract/{bs.DEMO}" / bs.MOTION_BINARY
        binary.parent.mkdir(parents=True)
        self.assertTrue(json.loads(self.probe(bs.PLAYER_PROBE, self.root, bs.DEMO, bs.AWAY_KEY, "1"))["legacy"])
        binary.touch()
        self.assertFalse(json.loads(self.probe(bs.PLAYER_PROBE, self.root, bs.DEMO, bs.AWAY_KEY, "1"))["legacy"])

    def test_no_team_cgroups(self):
        self.assertEqual(json.loads(self.probe(bs.PLAYER_PROBE, self.root, bs.DEMO, bs.AWAY_KEY, "1")), EMPTY)

    def test_toolbar_ignores_old_failures_and_other_agents(self):
        (self.root / "logs").mkdir()
        log = self.root / "logs/team_1.log"
        record = self.root / "team_1.instances.json"
        (self.root / "ready").touch()
        (self.root / "team_2.ready").touch()
        log.write_text("error: Agent supervisor exited while running: sandbox=team_1 pid=23\n")
        for agent, stopped in (("another.agent", True), (bs.DEMO, False)):
            record.write_text(json.dumps({"team_1": {"stopped": stopped, "agentId": agent}}))
            self.assertEqual(self.probe(bs.STUDIO_PROBE, "0", bs.DEMO), "")
        record.write_text(json.dumps({"team_1": {"stopped": True, "agentId": bs.DEMO}}))
        since = str(log.stat().st_mtime_ns + 1)
        self.assertEqual(self.probe(bs.STUDIO_PROBE, since, bs.DEMO), "")
        self.assertEqual(self.probe(bs.STUDIO_PROBE, "0", bs.DEMO), "failed")
        (self.root / "team_1.ready").touch()
        self.assertEqual(self.probe(bs.STUDIO_PROBE, since, bs.DEMO), "ready")


if __name__ == "__main__":
    unittest.main()
