"""Run the real start/supervisor scripts with fake launch and handoff executables.

No ROS, DDS, robot service or joint commands are used.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


class StartCustomTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        scripts = self.root / 'scripts'
        scripts.mkdir()
        (self.root / 'install').mkdir()
        (self.root / 'install/setup.bash').touch()
        for name in ('start.sh', 'stop.sh', 'manage_demo.py', 'preflight.py'):
            shutil.copy2(SCRIPTS / name, scripts / name)
        # The launch executable below is a fake. Host ROS processes (including
        # a running simulator) should not affect this fixture's lifecycle checks.
        manager = scripts / 'manage_demo.py'
        manager_source = manager.read_text()
        host_scan = 'active = conflicts(arguments) if command is None else []'
        self.assertIn(host_scan, manager_source)
        manager.write_text(manager_source.replace(host_scan, 'active = []', 1))
        stop = scripts / 'stop.sh'
        stop.write_text(stop.read_text().replace('set -euo pipefail',
            'set -euo pipefail\nprintf "stop\\n" >> "$(dirname "$0")/../events"'))
        (scripts / 'stop_camera_bridge.sh').write_text('#!/bin/bash\nexit 0\n')
        (scripts / 'stop_camera_bridge.sh').chmod(0o755)
        (scripts / 'internal').mkdir()
        (scripts / 'internal/runtime_env.sh').write_text('# no ROS or hardware environment\n')
        # Stub only the hardware preflight command. The supervisor must import
        # the real preflight module and read the installed Brain configuration.
        start = scripts / 'start.sh'
        start.write_text(start.read_text().replace('./scripts/preflight.py', './scripts/check_stub.py'))
        (scripts / 'check_stub.py').write_text('''
import os
from pathlib import Path
with Path('events').open('a') as stream:
    stream.write('check\\n')
raise SystemExit(int(os.environ.get('TEST_PREFLIGHT_EXIT', '0')))
''')
        ament = scripts / 'ament_index_python'
        ament.mkdir()
        (ament / '__init__.py').touch()
        (ament / 'packages.py').write_text('''
from pathlib import Path
def get_package_prefix(name):
    return str(Path('install').resolve())
def get_package_share_directory(name):
    return str(Path('install/share', name).resolve())
''')
        self.config = self.root / 'install/share/brain/config'
        self.config.mkdir(parents=True)
        (self.config / 'config.yaml').write_text('brain_node: {ros__parameters: {motion: {backend: bhuman}}}')
        # Both processes are isolated children; the fake handoff only appends a file.
        for name, code in {
            'ros2': '''
import os, signal, sys, time
with open('events', 'a') as f: f.write('launch\\n')
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
if os.environ.get('TEST_LAUNCH_FAIL'): sys.exit(7)
while True: time.sleep(.05)
''',
            'change_custom.sh': '''
import os, time
with open('events', 'a') as f: f.write('handoff\\n')
time.sleep(float(os.environ.get('TEST_HANDOFF_DELAY', '.4')))
with open('events', 'a') as f: f.write('handoff_done\\n')
raise SystemExit(int(os.environ.get('TEST_HANDOFF_EXIT', '0')))
''',
        }.items():
            path = scripts / name
            path.write_text(f'#!{sys.executable}\n' + code)
            path.chmod(0o755)
        self.env = dict(os.environ, PATH=str(scripts) + os.pathsep + os.environ['PATH'])
        self.foreground = None

    def tearDown(self):
        try:
            result = subprocess.run([sys.executable, str(self.root / 'scripts/manage_demo.py'), 'stop'],
                                    cwd=self.root, env=self.env, capture_output=True, text=True, timeout=40)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        finally:
            if self.foreground is not None:
                if self.foreground.poll() is None:
                    self.foreground.terminate()
                self.foreground.communicate(timeout=5)
            self.directory.cleanup()

    def run_start(self, *args):
        result = subprocess.run(['bash', str(self.root / 'scripts/start.sh'), *args],
                                cwd=self.root, env=self.env, capture_output=True, text=True, timeout=20)
        log = self.root / 'demo.log'
        if result.returncode and log.exists():
            result.stderr += '\n' + log.read_text(errors='replace')[-4000:]
        return result

    def state(self):
        path = self.root / '.runtime/demo.json'
        return json.loads(path.read_text()) if path.exists() else {}

    def events(self):
        path = self.root / 'events'
        return path.read_text().splitlines() if path.exists() else []

    def wait_state(self, expected):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            if self.state().get('state') == expected:
                return self.state()
            time.sleep(.05)
        self.fail(f'Expected {expected}: {self.state()}')

    def test_repeated_start_stops_previous_launch_before_replacement(self):
        result = self.run_start()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('Custom ready', result.stdout)
        self.assertTrue(self.state()['custom_ready'])
        self.assertEqual(self.events(), ['check', 'stop', 'launch', 'handoff', 'handoff_done'])
        previous = self.state()
        duplicate = self.run_start()
        self.assertEqual(duplicate.returncode, 0, duplicate.stdout + duplicate.stderr)
        self.assertEqual(self.events().count('handoff'), 2)
        self.assertNotEqual(previous['pid'], self.state()['pid'])
        spec = importlib.util.spec_from_file_location('manager_check', SCRIPTS / 'manage_demo.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for key in ('pid', 'launch_pid'):
            self.assertFalse(module.same_process(dict(previous, pid=previous[key],
                birth=previous['birth' if key == 'pid' else 'launch_birth'])))

    def test_check_and_failed_preflight_leave_current_launch_running(self):
        self.assertEqual(self.run_start('--no-custom').returncode, 0)
        previous = self.state()['pid']
        stops = self.events().count('stop')
        self.assertEqual(self.run_start('--check').returncode, 0)
        self.env['TEST_PREFLIGHT_EXIT'] = '4'
        self.assertEqual(self.run_start().returncode, 4)
        self.assertEqual(self.state()['pid'], previous)
        self.assertEqual(self.events().count('stop'), stops)

    def test_foreground_uses_same_handoff(self):
        self.foreground = subprocess.Popen(
            ['bash', str(self.root / 'scripts/start.sh'), '--foreground'],
            cwd=self.root, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        state = self.wait_state('running')
        self.assertTrue(state['custom_ready'])
        self.assertEqual(self.events(), ['check', 'stop', 'launch', 'handoff', 'handoff_done'])

    def test_stop_failure_aborts_before_launch(self):
        (self.root / 'scripts/stop.sh').write_text('#!/bin/bash\nexit 9\n')
        result = self.run_start('--no-custom')
        self.assertEqual(result.returncode, 9, result.stdout + result.stderr)
        self.assertEqual(self.events(), ['check'])
        self.assertEqual(self.state(), {})

    def test_missing_state_still_stops_supervisor_before_restarting(self):
        result = self.run_start('--no-custom')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        previous = self.state()
        (self.root / '.runtime/demo.json').unlink()
        result = self.run_start('--no-custom')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotEqual(previous['pid'], self.state()['pid'])
        spec = importlib.util.spec_from_file_location('manager_missing_state', SCRIPTS / 'manage_demo.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertFalse(module.same_process(previous))

    def test_handoff_failure_stops_new_strategy_and_returns_failure(self):
        self.env['TEST_HANDOFF_EXIT'] = '5'
        result = self.run_start()
        self.assertNotEqual(result.returncode, 0)
        state = self.wait_state('stopped')
        self.assertIn('exit code 5', state['startup_error'])
        self.assertNotIn('custom_ready', state)

    def test_interrupt_background_start_cancels_pending_handoff(self):
        self.env['TEST_HANDOFF_DELAY'] = '8'
        self.foreground = subprocess.Popen(
            ['bash', str(self.root / 'scripts/start.sh')], cwd=self.root, env=self.env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.wait_state('handoff')
        self.foreground.send_signal(signal.SIGINT)
        self.foreground.communicate(timeout=5)
        self.assertEqual(self.foreground.returncode, 130)
        self.wait_state('stopped')
        self.assertNotIn('handoff_done', self.events())

    def test_launch_failure_never_requests_custom(self):
        self.env['TEST_LAUNCH_FAIL'] = '1'
        result = self.run_start()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.events(), ['check', 'stop', 'launch'])

    def test_check_never_launches_or_takes_over(self):
        result = self.run_start('--check')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events(), ['check'])
        self.assertEqual(self.state(), {})

    def test_no_custom_starts_only_strategy(self):
        result = self.run_start('--no-custom')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events(), ['check', 'stop', 'launch'])
        self.assertNotIn('custom_ready', self.state())

    def test_booster_backend_skips_custom(self):
        for arguments in (['motion_backend:=booster'], []):
            with self.subTest(arguments=arguments):
                if not arguments:
                    (self.config / 'config_local.yaml').write_text(
                        'brain_node: {ros__parameters: {motion: {backend: booster}}}')
                result = self.run_start(*arguments)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn('handoff', self.events())
                subprocess.run([sys.executable, str(self.root / 'scripts/manage_demo.py'), 'stop'],
                               cwd=self.root, env=self.env, capture_output=True, timeout=40, check=True)

    def test_embedded_runner_requires_explicit_no_custom(self):
        self.assertEqual(self.run_start('--no-custom').returncode, 0)
        previous = self.state()['pid']
        events = self.events()
        # Restore real preflight for the rejected start. A dotted default and
        # nested local override must resolve just as they do in Brain launch.
        shutil.copy2(SCRIPTS / 'start.sh', self.root / 'scripts')
        launch = self.config.parent / 'launch'
        launch.mkdir()
        (launch / 'demo.launch.py').touch()
        (self.config / 'config.yaml').write_text('brain_node: {ros__parameters: {motion.backend: booster}}')
        (self.config / 'config_local.yaml').write_text(
            'brain_node: {ros__parameters: {motion: {backend: bhuman}, game_control_ip: 127.0.0.1}}')
        for args in (['start_motion:=true'], ['--foreground', 'start_motion:=1'], ['--check', 'start_motion:=True']):
            with self.subTest(args=args):
                result = self.run_start(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('--no-custom', result.stderr)
                self.assertEqual(self.events(), events)
                self.assertEqual(self.state()['pid'], previous)


if __name__ == '__main__':
    unittest.main()
