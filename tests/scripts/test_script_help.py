"""Exercise operator commands without contacting ROS, a robot or host services."""

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import yaml


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
COMMANDS = ("stop", "stop_camera_bridge", "start_vision", "remote_button", "change_custom")


class ScriptHelpTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "K1 checkout"
        self.scripts = self.root / "scripts"
        self.scripts.mkdir(parents=True)
        self.events = self.root / "events"
        # The bridge also uses absolute vendor paths. Keep those inside the fixture.
        for name in COMMANDS:
            path = self.scripts / (name + ".sh")
            path.write_text((SCRIPTS / path.name).read_text().replace("/opt/booster", str(self.root / "vendor")))
            path.chmod(0o755)
        (self.scripts / "internal").mkdir()
        (self.scripts / "internal/runtime_env.sh").write_text('echo setup >> "$EVENTS"\n')
        (self.root / "install").mkdir()
        (self.root / "install/setup.bash").touch()
        # Only expose the few real utilities used for parsing. Everything else is a recorder.
        for name in ("bash", "dirname", "awk"):
            (self.scripts / name).symlink_to(shutil.which(name))
        for name in ("python3", "ros2", "sudo", "systemctl", "pgrep", "timeout"):
            self.recorder(name)
        self.env = dict(PATH=str(self.scripts), HOME=str(self.root), EVENTS=str(self.events))

    def recorder(self, name):
        path = self.scripts / name
        path.write_text("""#!/bin/bash
printf '%s' "${0##*/}" >> "$EVENTS"
printf ' <%s>' "$@" >> "$EVENTS"
echo >> "$EVENTS"
exit "${EXIT_CODE:-0}"
""")
        path.chmod(0o755)

    def invoke(self, name, *args, **env):
        self.events.unlink(missing_ok=True)
        return subprocess.run([self.scripts / (name + ".sh"), *args], cwd=self.root.parent,
                              env={**self.env, **env}, capture_output=True, text=True, timeout=5)

    def test_help_anywhere_requires_no_install_and_calls_nothing(self):
        shutil.rmtree(self.root / "install")
        for name in COMMANDS:
            for args in (("-h",), ("--help",), ("--check", "--help"), ("manual", "-h")):
                with self.subTest(name=name, args=args):
                    result = self.invoke(name, *args)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Usage: " + name + ".sh", result.stdout)
                    self.assertFalse(self.events.exists())

    def test_invalid_commands_fail_before_setup_or_service_calls(self):
        cases = {
            "stop": [("status",)],
            "stop_camera_bridge": [("--receivers-only", "--extra"), ("--video-mode",),
                                   ("--video-mode", "tcp", "extra"), ("--video-mode", "offline"),
                                   ("--if-tcp", "--show-args"), ("--if-tcp", "offline_mode:=typo"),
                                   ("--if-tcp", "camera_transport:=typo"), ("--if-tcp", "offline_mod:=true"),
                                   ("--if-tcp", "camera_transport:="), ("",)],
            "start_vision": [("camera_transport:=tcp", "--show-arg"), ("offline_mod:=true",),
                             ("show_det:=",), ("offline_mode:=typo",), ("save_fps:=2.5",),
                             ("camera_transport:=typo",), ("--launch-prefix",),
                             ("--launch-prefix-filter", "vision")],
            "remote_button": [(), ("walk",), ("manual", "strategy"), ("strategy", "--check")],
            "change_custom": [("--check", "-x"), ("--timeout",), ("--timeout=2",),
                              ("--timeout", "NaN"), ("--timeout", "60.1")],
        }
        for name, commands in cases.items():
            for args in [("--unknown",), *commands]:
                with self.subTest(name=name, args=args):
                    result = self.invoke(name, *args)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertTrue(result.stderr)
                    self.assertFalse(self.events.exists())

    def test_launch_inspection_skips_bridge_and_display_probe(self):
        self.recorder("stop_camera_bridge.sh")
        for flag in ("-s", "--show-args", "--show-arguments", "-p", "--print", "--print-description", "-ds"):
            with self.subTest(flag=flag):
                result = self.invoke("start_vision", "camera_transport:=tcp", flag, DISPLAY=":1", EXIT_CODE="7")
                self.assertEqual(result.returncode, 7, result.stderr)
                self.assertEqual(self.events.read_text().splitlines(), [
                    "setup", f"ros2 <launch> <vision> <launch.py> <camera_transport:=tcp> <{flag}>"])

    def test_demo_preflight_rejects_bad_assignments_before_stopping_nodes(self):
        for name in ("start.sh", "preflight.py"):
            shutil.copy2(SCRIPTS / name, self.scripts)
        (self.scripts / "python3").unlink()
        (self.scripts / "python3").symlink_to(sys.executable)
        self.recorder("stop.sh")
        self.recorder("stop_camera_bridge.sh")
        self.recorder("ldd")
        ament = self.scripts / "ament_index_python"
        ament.mkdir()
        (ament / "__init__.py").touch()
        (ament / "packages.py").write_text("""
def get_package_prefix(name):
    return 'install'
def get_package_share_directory(name):
    return 'install/share/' + name
""")
        # A small merged installation with the factory backend and fake binaries.
        fixtures = {
            "share/brain/launch/demo.launch.py": "",
            "share/brain/config/config.yaml": "brain_node: {ros__parameters: {motion.backend: booster}}",
            "share/brain/behavior_trees/game.xml": "<root/>",
            "share/vision/config/vision.yaml": "detection_model: {model_path: detector.engine}",
            "share/robocup_common/config/ball_physics.yaml": "ball_physics: {rolling_deceleration: 0.17}",
            "lib/brain/brain_node": "", "lib/vision/vision_node": "", "lib/game_controller/game_controller_node": "",
        }
        for name, content in fixtures.items():
            path = self.root / "install" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        (self.root / "detector.engine").touch()
        address = "gc_ip:=127.0.0.1"
        for args in [(), ("gc_ip:=invalid",), (address, "camera_transport:="), (address, "role:="),
                     (address, "show_det:=invalid"), (address, "save_data:=2"), (address, "sim:=typo"),
                     (address, "start_motion:=typo"), (address, "camera_transport:=oops", "camera_transport:=tcp")]:
            with self.subTest(args=args):
                result = self.invoke("start", *args)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("preflight:", result.stderr)
                self.assertEqual(self.events.read_text().splitlines(), ["setup"])
        for name, content, key in [
            ("brain/config/config_local.yaml", "- wrong", "the document"),
            ("brain/config/config_local.yaml", "brain_node: {ros__parameters: {game: false}}", "game"),
            ("brain/config/config_local.yaml", "brain_node: {ros__parameters: {motion: false}}", "motion"),
            ("vision/config/vision_local.yaml", "camera: [tcp]", "camera"),
            ("vision/config/vision_local.yaml", "camera: {transport: udp}", "camera.transport"),
        ]:
            with self.subTest(config=content):
                path = self.root / "install/share" / name
                path.write_text(content)
                result = self.invoke("start", address)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("preflight:", result.stderr)
                self.assertIn(key, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(self.events.read_text().splitlines(), ["setup"])
                path.unlink()
        result = self.invoke("start", "--check", address, "show_det:=1", "save_data:=oFf", "disable_log:=True")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Preflight OK", result.stdout)
        self.assertNotIn("stop", self.events.read_text())

        config = self.root / "install/share/brain/config"
        source = SCRIPTS.parent / "src/brain/config/config.yaml"
        shutil.copy2(source, config / "config.yaml")
        params = yaml.safe_load(source.read_text())["brain_node"]["ros__parameters"]
        game = params["game"]
        team = game["team_id"]
        role = game["player_role"]
        gc_ip = params["game_control_ip"]
        # Exercise the installed Brain config without a local file or motion service.
        result = self.invoke("start", "--check", "motion_backend:=booster")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"team_id={team}, player_id={game['player_id']}, role={role}, GameController={gc_ip}",
                      result.stdout)

        player = 4 if game["player_id"] != 4 else 5
        (config / "config_local.yaml").write_text(
            f"brain_node:\n  ros__parameters:\n    motion.backend: booster\n    game.player_id: {player}\n")
        result = self.invoke("start", "--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"team_id={team}, player_id={player}, role={role}, GameController={gc_ip}", result.stdout)
        result = self.invoke("start", "--check", address, "role:=goal_keeper", "camera_transport:=tcp")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"team_id={team}, player_id={player}, role=goal_keeper, GameController=127.0.0.1, camera=tcp",
                      result.stdout)
        self.assertNotIn("stop", self.events.read_text())

    def test_vision_launch_passes_typed_parameters_to_ros(self):
        # Exercise the same launch file used by both start.sh and start_vision.sh.
        modules = {name: mock.MagicMock() for name in
                   ("launch", "launch.actions", "launch.substitutions", "launch_ros.actions", "launch_ros.substitutions")}
        path = SCRIPTS.parent / "src/vision/launch/launch.py"
        spec = importlib.util.spec_from_file_location("vision_launch", path)
        launch = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, modules):
            spec.loader.exec_module(launch)
        launch.PathJoinSubstitution.return_value.perform.return_value = str(self.root)
        launch.LaunchConfiguration.side_effect = lambda key: mock.Mock(perform=lambda context: context[key])
        context = dict(vision_config_path="", offline_mode="0", show_det="1", show_seg="TrUe",
                       save_data="oFf", save_depth="yes", save_fps="08")
        launch.handle_configuration(context)
        params = launch.Node.call_args.kwargs["parameters"][0]
        for key, value in dict(offline_mode=False, show_det=True, show_seg=True, save_data=False, save_depth=True).items():
            self.assertIs(params[key], value)
        self.assertEqual(params["save_fps"], 8)
        with self.assertRaisesRegex(ValueError, "offline_mode"):
            launch.handle_configuration(dict(context, offline_mode="invalid"))

    def test_live_vision_keeps_assignments_and_ros_options_separate(self):
        self.recorder("stop_camera_bridge.sh")
        result = self.invoke("start_vision", "--debug", "vision_config_path:=/my config", "show_det:=false",
                             "--launch-prefix", "time -v", "save_data:=true", "--launch-prefix-filter=vision")
        self.assertEqual(result.returncode, 0, result.stderr)
        values = "<vision_config_path:=/my config> <show_det:=false> <save_data:=true>"
        self.assertEqual(self.events.read_text().splitlines(), [
            "setup", f"stop_camera_bridge.sh <--if-tcp> {values}",
            f"ros2 <launch> <vision> <launch.py> <save_data:=false> {values} "
            "<--debug> <--launch-prefix> <time -v> <--launch-prefix-filter=vision>"])

    def test_vision_defaults_and_explicit_preview(self):
        self.recorder("stop_camera_bridge.sh")
        for args, display, expected in [
            ((), "", "<save_data:=false>"),
            ((), ":1", "<show_det:=true> <save_data:=false>"),
            (("offline_mode:=true", "show_det:=false"), ":1",
             "<save_data:=false> <offline_mode:=true> <show_det:=false>"),
        ]:
            with self.subTest(args=args, display=display):
                result = self.invoke("start_vision", *args, DISPLAY=display)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.events.read_text().splitlines()[-1],
                                 "ros2 <launch> <vision> <launch.py> " + expected)

    def test_camera_failure_prevents_launch(self):
        self.recorder("stop_camera_bridge.sh")
        result = self.invoke("start_vision", EXIT_CODE="9")
        self.assertEqual(result.returncode, 9, result.stderr)
        self.assertEqual(self.events.read_text().splitlines(), ["setup", "stop_camera_bridge.sh <--if-tcp>"])

    def test_operator_commands_still_reach_their_clients(self):
        result = self.invoke("stop", EXIT_CODE="6")
        self.assertEqual(result.returncode, 6, result.stderr)
        self.assertEqual(self.events.read_text().strip(), "python3 <./scripts/manage_demo.py> <stop>")
        for action in ("manual", "localize", "strategy"):
            result = self.invoke("remote_button", action)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.events.read_text().splitlines(), [
                "setup", f"python3 <{self.scripts}/internal/remote_button.py> <{action}>"])
        for args in ((), ("--check", "--timeout", "3.5"), ("--timeout=60", "--check")):
            result = self.invoke("change_custom", *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.events.read_text().splitlines(), [
                "setup", "python3 <./scripts/motion_service.py> <check>",
                "python3 <./scripts/internal/change_custom.py>" + "".join(f" <{arg}>" for arg in args)])


if __name__ == "__main__":
    unittest.main()
