"""Exercise backend discovery and switching using separate fake Orin and X5 services."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
BRIDGE = 'booster-x5-camera-depth.service'


class CameraTransportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        bin_dir = root / 'bin'
        bin_dir.mkdir()
        scripts = root / 'scripts'
        scripts.mkdir()
        self.script = scripts / 'camera_transport.sh'
        shutil.copy2(SCRIPTS / self.script.name, self.script)
        (scripts / 'internal').mkdir()
        shutil.copy2(SCRIPTS / 'internal/set_camera_transport.py', scripts / 'internal')
        self.configs = [root / d / 'vision.yaml' for d in
                        ('src/vision/config', 'install/vision/share/vision/config')]
        for path in self.configs:
            path.parent.mkdir(parents=True)
            path.write_text('camera:\n  transport: topic\n')
        self.events = root / 'events'
        self.events.touch()
        self.env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", EVENTS=str(self.events),
                        XDG_STATE_HOME=str(root / 'state'), X5_STATE='not-found', ORIN_STATE='loaded',
                        TEST_SIDE='orin', X5_HOST='test-x5', X5_PASSWORD='fixture-only')
        for path, body in {
            bin_dir / 'pgrep': 'exit 1',
            bin_dir / 'sudo': 'exec "$@"',
            bin_dir / 'sleep': ':',
            bin_dir / 'ss': ':',
            bin_dir / 'sshpass': '[[ "$1" == -e ]] || exit 1; shift; exec "$@"',
            bin_dir / 'ssh': """
                if [[ "$*" == *BatchMode=yes* && -n "${PASSWORD_ONLY:-}" ]]; then exit 255; fi
                while [[ "$1" != root@test-x5 ]]; do shift; done
                shift; export TEST_SIDE=x5
                [[ "$1" != 'test -x '* ]] || exit 0  # Installed X5 sender for the tcp preflight.
                bash -c "$*"
            """,
            bin_dir / 'systemctl': """
                case "$1" in
                    show)
                        if [[ "$*" == *LoadState* ]]; then
                            if [[ "$TEST_SIDE" == x5 ]]; then state="$X5_STATE"; else state="$ORIN_STATE"; fi
                            [[ "$state" != query-error ]] || exit 1
                            echo "$state"; [[ "$state" != not-found ]]
                        fi ;;
                    start|stop|enable|disable|unmask) echo "$TEST_SIDE $*" >> "$EVENTS" ;;
                    cat|is-enabled) exit 1 ;;  # Units need not be enabled to be usable.
                    is-active) exit 0 ;;
                    *) exit 2 ;;
                esac
            """,
            scripts / 'stop_camera_bridge.sh': 'echo "bridge $*" >> "$EVENTS"',
        }.items():
            path.write_text('#!/bin/bash\n' + body + '\n')
            path.chmod(0o755)

    def run_mode(self, *args, **env):
        return subprocess.run([self.script, *args], env=self.env | env, text=True,
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=5)

    def test_help_and_argument_errors_need_no_services(self):
        # Only supply dirname and Bash. Even on an Orin there is no sudo,
        # SSH, ROS or service manager in the launchers' search path.
        root = self.script.parent.parent
        path = root / "offline"
        path.mkdir()
        for command in ("bash", "dirname"):
            (path / command).symlink_to(shutil.which(command))
        for script, args, status in [
                ("install_x5_tcp.sh", ["-h"], 0),
                ("install_x5_tcp.sh", ["--help"], 0),
                ("install_x5_tcp.sh", ["--install", "--help"], 0),
                ("install_x5_tcp.sh", ["--install", "typo"], 2),
                ("x5/cache_topic_calibration.sh", ["--help"], 0),
                ("x5/cache_topic_calibration.sh", ["typo"], 2),
                ("test_ball_tracking.sh", ["--help"], 0),
                ("camera_transport.sh", ["topic", "--help"], 0),
                ("camera_transport.sh", ["tcp", "--orin-bridge", "typo"], 2)]:
            with self.subTest(script=script, args=args):
                result = subprocess.run(
                    ["/bin/bash", SCRIPTS / script, *args], cwd=root,
                    env={"PATH": str(path), "HOME": str(root)}, text=True,
                    stdin=subprocess.DEVNULL, capture_output=True, timeout=5)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertIn("Usage:", result.stdout + result.stderr)
                self.assertNotIn("command not found", result.stderr)

    def check_round_trip(self, sender, backend):
        for mode in ('tcp', 'topic'):
            self.events.write_text('')
            result = self.run_mode(mode, X5_STATE=sender)
            self.assertEqual(result.returncode, 0, result.stderr)
            events = self.events.read_text().splitlines()
            self.assertIn('bridge --video-mode ' + mode, events)
            if backend == 'orin':
                self.assertFalse(any(action.startswith('x5 ') for action in events))
                self.assertIn('orin start ' + BRIDGE if mode == 'topic' else 'bridge --receivers-only', events)
            else:
                self.assertFalse(any(action.startswith('orin ') for action in events))
                self.assertIn('x5 enable --now cam_stream.service' if mode == 'tcp'
                              else 'x5 start start_camera.service start_stereo.service', events)
            for config in self.configs:
                self.assertEqual(config.read_text(), f'camera:\n  transport: {mode}\n')

    def test_x5_takes_precedence_even_with_installed_orin_receiver(self):
        self.check_round_trip('loaded', 'x5')

    def test_orin_receiver_need_not_be_enabled_or_running(self):
        self.check_round_trip('not-found', 'orin')

    def test_merge_install_switches_the_active_configuration(self):
        merged = self.script.parent.parent / 'install/share/vision/config/vision.yaml'
        merged.parent.mkdir(parents=True)
        self.configs[1] = self.configs[1].rename(merged)
        self.check_round_trip('not-found', 'orin')

    def test_unknown_deployment_or_probe_failure_preserves_mode(self):
        for sender, receiver in [('query-error', 'loaded'), ('error', 'loaded'), ('', 'loaded'),
                                 ('not-found', 'not-found'), ('not-found', 'masked')]:
            with self.subTest(sender=sender, receiver=receiver):
                self.assertNotEqual(self.run_mode('tcp', X5_STATE=sender, ORIN_STATE=receiver).returncode, 0)
                self.assertEqual(self.events.read_text(), '')
                for config in self.configs:
                    self.assertEqual(config.read_text(), 'camera:\n  transport: topic\n')

    def test_status_works_with_password_ssh_and_never_switches(self):
        result = self.run_mode('status', PASSWORD_ONLY='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Using Orin ROS receiver', result.stdout)
        self.assertEqual(self.events.read_text(), '')

    def test_legacy_override_bypasses_x5_probe(self):
        result = self.run_mode('topic', '--orin-bridge', X5_STATE='query-error')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('orin start ' + BRIDGE, self.events.read_text())


if __name__ == '__main__':
    unittest.main()
