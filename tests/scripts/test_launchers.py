"""Exercise launch wrappers in an isolated workspace with fake ROS and colcon."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


class LauncherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "K1 checkout"
        self.scripts = self.root / "scripts"
        self.scripts.mkdir(parents=True)
        for name in ("start_brain", "start_game_controller", "start_joystick", "start_realsense",
                     "build", "build_brain", "build_debug", "chase", "start"):
            shutil.copy2(SCRIPTS / (name + ".sh"), self.scripts)
        (self.scripts / "internal").mkdir()
        for name in ("runtime_env.sh", "build_env.sh"):
            shutil.copy2(SCRIPTS / "internal" / name, self.scripts / "internal")
        shutil.copy2(SCRIPTS.parent / "build.sh", self.root)
        deploy = self.scripts / "deploy_motion.sh"
        deploy.write_text('#!/usr/bin/env bash\ntouch deployed\nexit "${DEPLOY_EXIT:-0}"\n')
        deploy.chmod(0o755)
        setup = self.root / "ros setup.bash"
        setup.write_text('export ROS_READY=yes\n')
        (self.root / "install").mkdir()
        (self.root / "install/setup.bash").write_text('export WORKSPACE_READY=yes\n')
        for name in ("ros2", "colcon"):
            path = self.scripts / name
            path.write_text("""#!/usr/bin/env bash
set -eu
[[ "$ROS_READY" == yes ]]
if [[ "$1" == pkg ]]; then exit "${FAKE_PKG_EXIT:-0}"; fi
printf '%s\\n' "$PWD" "${WORKSPACE_READY:-no}" "$@" > arguments
exit "${FAKE_EXIT:-0}"
""")
            path.chmod(0o755)
        self.env = dict(HOME=str(self.root), PATH=f"{self.scripts}:/usr/bin:/bin",
                        ROBOCUP_ROS_SETUP=str(setup))

    def invoke(self, name, *args, **env):
        return subprocess.run([self.scripts / (name + ".sh"), *args], cwd=self.root.parent,
                              env={**self.env, **env}, capture_output=True, text=True, timeout=10)

    def arguments(self):
        return (self.root / "arguments").read_text().splitlines()

    def test_help_runs_before_machine_configuration_or_deployment(self):
        config = self.root / "build.env"
        config.write_text("touch config-read\n")
        for name in ("../build", "build", "build_brain", "build_debug", "start_brain",
                     "start_game_controller", "start_joystick", "start_realsense"):
            for option in ("-h", "--help"):
                with self.subTest(name=name, option=option):
                    result = self.invoke(name, "other", option, ROBOCUP_BUILD_ENV=str(config),
                                         ROBOCUP_ROS_SETUP=str(self.root / "missing"))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Usage:", result.stdout)
                    for marker in ("arguments", "config-read", "deployed"):
                        self.assertFalse((self.root / marker).exists())

    def test_deploy_only_after_successful_release_build_and_unless_disabled(self):
        deployed = self.root / "deployed"
        for name in ("../build", "build_brain"):
            with self.subTest(name=name):
                result = self.invoke(name, FAKE_EXIT="3")
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertFalse(deployed.exists())
                result = self.invoke(name, "--no-deploy-motion")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(deployed.exists())
                if name == "build_brain":
                    self.assertIn("--packages-up-to", self.arguments())
                    self.assertIn("bhuman_motion", self.arguments())
                for status in (0, 9):
                    result = self.invoke(name, DEPLOY_EXIT=str(status))
                    self.assertEqual(result.returncode, status, result.stderr)
                    self.assertTrue(deployed.exists())
                    deployed.unlink()

    def test_standalone_nodes_preserve_arguments_and_exit_code(self):
        for name, command in {
            "brain": ["launch", "brain", "launch.py"],
            "game_controller": ["launch", "game_controller", "launch.py"],
            "joystick": ["run", "joy", "joy_node", "--ros-args", "-p", "autorepeat_rate:=0.0"],
        }.items():
            with self.subTest(name=name):
                result = self.invoke("start_" + name, "one argument", "gc_ip:=127.0.0.1", FAKE_EXIT="17")
                self.assertEqual(result.returncode, 17, result.stderr)
                self.assertEqual(self.arguments(), [str(self.root), "yes", *command,
                                                    "one argument", "gc_ip:=127.0.0.1"])

    def test_debug_build_never_deploys_and_reports_build_failure(self):
        for status in (0, 3):
            result = self.invoke("build_debug", "--packages-up-to", "brain", FAKE_EXIT=str(status))
            self.assertEqual(result.returncode, status, result.stderr)
            args = self.arguments()
            self.assertIn("-DCMAKE_BUILD_TYPE=Debug", args)
            self.assertIn("-DCMAKE_CXX_FLAGS=-g -fno-omit-frame-pointer", args)
            self.assertLess(args.index("--packages-up-to"), args.index("--cmake-args"))
            self.assertEqual("Build complete" in result.stdout, status == 0)
            self.assertFalse((self.root / "deployed").exists())

    def test_joystick_works_before_build_but_project_nodes_still_require_install(self):
        shutil.rmtree(self.root / "install")
        for launcher in ("start_brain", "start_game_controller"):
            with self.subTest(launcher=launcher):
                result = self.invoke(launcher)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("install/setup.bash", result.stderr)
                self.assertFalse((self.root / "arguments").exists())
        result = self.invoke("start_joystick", "-p", "device_id:=2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.arguments(), [str(self.root), "no", "run", "joy", "joy_node",
                                            "--ros-args", "-p", "autorepeat_rate:=0.0", "-p", "device_id:=2"])

    def test_missing_joy_package_reports_install_hint(self):
        result = self.invoke("start_joystick", FAKE_PKG_EXIT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ros-humble-joy", result.stderr)
        self.assertFalse((self.root / "arguments").exists())

    def test_chase_help_never_launches(self):
        result = self.invoke("chase", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--no-custom", result.stdout)
        self.assertFalse((self.root / "arguments").exists())

    def test_realsense_early_exit_leaves_no_pid(self):
        result = self.invoke("start_realsense", FAKE_EXIT="8")
        self.assertEqual(result.returncode, 8, result.stderr)
        self.assertIn("exited during startup", result.stderr)
        self.assertFalse((self.root / "log/realsense.pid").exists())

    def test_realsense_preview_runs_in_foreground(self):
        for option in ("-s", "--show-args", "--show-arguments", "-p",
                       "--print-description", "--print", "-ds", "-dp"):
            with self.subTest(option=option):
                result = self.invoke("start_realsense", "camera_name:=test", option, FAKE_EXIT="8")
                self.assertEqual(result.returncode, 8, result.stderr)
                self.assertEqual(self.arguments()[-2:], ["camera_name:=test", option])
                self.assertFalse((self.root / "log").exists())

    def test_realsense_missing_explicit_setup_is_an_error(self):
        result = self.invoke("start_realsense", ROBOCUP_REALSENSE_SETUP=str(self.root / "missing"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("setup not found", result.stderr)


if __name__ == "__main__":
    unittest.main()
