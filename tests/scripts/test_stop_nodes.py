"""Real Linux process cleanup with fake binaries, without ROS or robot IO."""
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


class StopNodeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name) / 'workspace'
        self.root.mkdir()
        spec = importlib.util.spec_from_file_location('manager_stop_test', SCRIPTS / 'manage_demo.py')
        self.manager = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.manager)
        self.manager.ROOT = self.root
        self.manager.RUNTIME = self.root / '.runtime'
        self.manager.RUNTIME.mkdir()
        self.manager.STATE = self.manager.RUNTIME / 'demo.json'
        self.manager.STOP_STAGES = ((signal.SIGINT, .2), (signal.SIGTERM, .2), (signal.SIGKILL, 1.))
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=3)
        self.directory.cleanup()

    def spawn(self, name, *, root=None, cwd=None):
        root = root or self.root
        path = root / 'install' / name / 'lib' / name / name
        path.parent.mkdir(parents=True, exist_ok=True)
        # A renamed multi-call /bin/sleep may exit immediately. Use a shell
        # blocked on a pipe so /proc/<pid>/exe points to our fake binary.
        shutil.copy2('/bin/sh', path)
        process = subprocess.Popen([str(path), '-c', 'read -r line'], stdin=subprocess.PIPE,
                                   cwd=cwd or root, start_new_session=True)
        self.addCleanup(process.stdin.close)
        self.processes.append(process)
        return process

    def wait_file(self, path):
        deadline = time.monotonic()+5
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertTrue(path.exists(), f'Missing child marker {path}')

    def test_standalone_nodes_stop_but_other_workspace_and_motion_survive(self):
        nodes = [self.spawn(name) for name in ('brain_node', 'vision_node', 'game_controller_node')]
        other = Path(self.directory.name) / 'other'
        other.mkdir()
        outsider = self.spawn('vision_node', root=other, cwd=self.root)
        motion = self.spawn('bhuman_motion_runner')
        # A stopped task cannot handle SIGINT/TERM, so this requires SIGKILL.
        os.kill(nodes[1].pid, signal.SIGSTOP)
        self.assertEqual(self.manager.stop(), 0)
        self.assertTrue(all(node.wait(timeout=2) is not None for node in nodes))
        self.assertEqual(nodes[1].returncode, -signal.SIGKILL)
        self.assertIsNone(outsider.poll())
        self.assertIsNone(motion.poll())
        self.assertEqual(self.manager.stop(), 0)

    def test_stop_revokes_before_waiting_for_inflight_mode_change(self):
        token = self.manager.RUNTIME / 'strategy.run'
        lock = self.manager.RUNTIME / 'strategy-motion.lock'
        marker = self.root / 'rollback-complete'
        token.write_text('a' * 32 + '\n')
        child = subprocess.Popen([sys.executable, '-c', '''
import fcntl, pathlib, sys, time
lock, token, marker = map(pathlib.Path, sys.argv[1:])
with lock.open('a') as fd:
    fcntl.flock(fd, fcntl.LOCK_SH)
    marker.with_suffix('.started').touch()
    while token.exists():
        time.sleep(.01)
    time.sleep(.2)  # the firmware may confirm an already-sent request later
    marker.touch()
''', str(lock), str(token), str(marker)], cwd=self.root)
        self.processes.append(child)
        self.wait_file(marker.with_suffix('.started'))
        self.assertEqual(self.manager.stop(), 0)
        self.assertFalse(token.exists())
        self.assertTrue(marker.exists())

    def test_ros_launch_wrapper_and_child_in_new_session_are_stopped(self):
        wrapper = self.root / 'ros2'
        marker = self.root / 'child.json'
        wrapper.write_text('''
import json, pathlib, signal, subprocess, sys, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)'], start_new_session=True)
pathlib.Path('child.json').write_text(json.dumps({'pid':child.pid}))
while True: time.sleep(.1)
''')
        process = subprocess.Popen([sys.executable, str(wrapper), 'launch', 'vision', 'launch.py'],
                                   cwd=self.root, start_new_session=True)
        self.processes.append(process)
        self.wait_file(marker)
        child_pid = json.loads(marker.read_text())['pid']
        child = self.manager.process_snapshot()[child_pid]
        try:
            self.assertEqual(self.manager.stop(), 0)
            self.assertIsNotNone(process.wait(timeout=2))
            self.assertFalse(self.manager.same_process(child))
        finally:
            if self.manager.same_process(child):
                os.kill(child_pid, signal.SIGKILL)

    def test_missing_supervisor_and_launch_do_not_hide_orphaned_children(self):
        marker = self.root / 'orphan.json'
        code = '''
import json, pathlib, signal, subprocess, sys, time
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)'])
pathlib.Path('orphan.json').write_text(json.dumps({'pid':child.pid}))
while True: time.sleep(.1)
'''
        launch = subprocess.Popen([sys.executable, '-c', code], cwd=self.root, start_new_session=True)
        self.processes.append(launch)
        self.wait_file(marker)
        child = self.manager.process_snapshot()[json.loads(marker.read_text())['pid']]
        record = {'boot': child['boot'], 'workspace': str(self.root), 'state': 'running',
                  'launch_pid': launch.pid, 'launch_birth': self.manager.birth(launch.pid)}
        launch.kill()
        launch.wait(timeout=2)
        self.manager.write_state(record)
        try:
            self.assertEqual(self.manager.stop(), 0)
            self.assertFalse(self.manager.same_process(child))
        finally:
            if self.manager.same_process(child):
                os.kill(child['pid'], signal.SIGKILL)

    def test_reused_launch_pid_is_not_treated_as_our_session(self):
        outsider = self.spawn('unrelated')
        identity = self.manager.process_snapshot()[outsider.pid]
        self.manager.write_state({'boot': identity['boot'], 'workspace': str(self.root),
            'launch_pid': outsider.pid, 'launch_birth': str(int(identity['birth'])-1)})
        self.assertEqual(self.manager.stop(), 0)
        self.assertIsNone(outsider.poll())


if __name__ == '__main__':
    unittest.main()
