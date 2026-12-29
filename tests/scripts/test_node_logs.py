"""Exercise native ROS launch IO routing using dummy processes, never robot nodes.

Run after sourcing /opt/ros/humble/setup.bash.
"""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HAS_LAUNCH = importlib.util.find_spec('launch_ros') is not None


@unittest.skipUnless(HAS_LAUNCH, 'source /opt/ros/humble/setup.bash for ROS launch log tests')
class NodeLogTests(unittest.TestCase):
    def test_separate_stdout_stderr_and_append_across_launches(self):
        bootstrap = r'''
import importlib.util
from pathlib import Path
import sys
from launch import LaunchDescription, LaunchService
from launch.actions import ExecuteProcess, GroupAction
spec = importlib.util.spec_from_file_location('demo_launch', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root = Path(sys.argv[2])
processes = []
for name in ('brain', 'vision', 'game_controller'):
    # A message split in the middle of UTF-8 must survive byte-for-byte. Include
    # both stderr and a final line without newline, as seen in crash diagnostics.
    code = ('import os,time; '
            'payload=' + repr((name + ': 90\u00b0\n').encode()) + '; '
            'os.write(1,payload[:-2]); time.sleep(.05); os.write(1,payload[-2:]); '
            'os.write(2,' + repr((name + ': stderr\n').encode()) + '); '
            'os.write(1,' + repr((name + ': final').encode()) + ')')
    processes.append(ExecuteProcess(cmd=[sys.executable, '-u', '-c', code],
                                    name=name + '_node', output='screen', emulate_tty=True))
service = LaunchService()
service.include_launch_description(LaunchDescription([
    *module.node_log_handlers(root), GroupAction(processes)]))
sys.exit(service.run())
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            environment = dict(os.environ, ROS_LOG_DIR=str(root / 'ros_logs'))
            (root / 'brain.log').write_text('previous brain output\n')
            (root / 'demo.log').write_text('previous supervisor output\n')
            command = [sys.executable, '-c', bootstrap,
                       str(ROOT / 'src/brain/launch/demo.launch.py'), str(root)]
            for _ in range(2):
                result = subprocess.run(command, env=environment, text=True, capture_output=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                # Normal launch output remains available to demo.log / foreground.
                self.assertIn('brain: stderr', result.stdout + result.stderr)
            for name in ('brain', 'vision', 'game_controller'):
                content = (root / f'{name}.log').read_text()
                self.assertEqual(content.count(name + ': 90\u00b0'), 2, content)
                self.assertEqual(content.count(name + ': stderr'), 2, content)
                self.assertEqual(content.count(name + ': final'), 2, content)
                self.assertEqual(content.count('started, pid='), 2, content)
                self.assertEqual(content.count('exited, code=0'), 2, content)
                for other in ('brain', 'vision', 'game_controller'):
                    if other != name:
                        self.assertNotIn(other + ':', content)
            self.assertTrue((root / 'brain.log').read_text().startswith('previous brain output\n'))
            self.assertEqual((root / 'demo.log').read_text(), 'previous supervisor output\n')


if __name__ == '__main__':
    unittest.main()
