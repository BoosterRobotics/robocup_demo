"""Test calibration installation without ROS, root access or a live robot."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[3] / 'scripts' / 'start_calibration.sh'


class CalibrationLauncherTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / 'K1 calibration'
        self.scripts = self.root / 'scripts'
        self.scripts.mkdir(parents=True)
        self.launcher = self.scripts / LAUNCHER.name
        shutil.copy2(LAUNCHER, self.launcher)
        self.system = self.root / 'fake system'
        self.system.mkdir()
        self.config = self.system / 'vision.yaml'
        self.config.write_text('previous')
        self.temporary = self.root / 'temporary files'
        self.temporary.mkdir()
        binary = self.root / 'install/vision/lib/vision/calibration_node'
        binary.parent.mkdir(parents=True)
        binary.touch(mode=0o755)
        (self.root / 'install/setup.bash').write_text('export READY=yes\n')
        self.command('build.sh', 'printf "%s\\n" "$@" > build.args')
        self.command('ros2', r'''
[[ "$READY" == yes && "$*" == "run vision calibration_node handeye ./src/vision/config/vision.yaml" ]]
output=$ROBOCUP_CALIBRATION_FALLBACK
[[ "$output" == "$TMPDIR"/*/vision.yaml && ! -e "$output" ]]
printf '%s\n' "$output" >> outputs
case "$MODE" in
    skip) exit 0 ;;
    empty) touch "$output" ;;
    symlink) ln -s "$SYSTEM/vision.yaml" "$output" ;;
    *) printf 'new calibration' > "$output" ;;
esac
exit "${ROS_EXIT:-0}"
''')
        self.command('sudo', r'''
printf '%s\n' "$1" >> sudo.calls
# Translate only the expected system paths into this test's temporary tree.
case "$1" in
    mkdir) [[ "$*" == "mkdir -p /opt/booster" ]] ;;
    mktemp) [[ "$2" == /opt/booster/.vision.yaml.XXXXXXXX ]]
            mktemp "$SYSTEM/.vision.yaml.XXXXXXXX" ;;
    install) [[ "$5" == "$TMPDIR"/*/vision.yaml && "$6" == "$SYSTEM"/.vision.yaml.* ]]
             if [[ "$MODE" == fail ]]; then exit 19; fi
             install -m 0644 -- "$5" "$6" ;;
    mv) [[ "$4" == "$SYSTEM"/.vision.yaml.* && "$5" == /opt/booster/vision.yaml ]]
        mv -fT -- "$4" "$SYSTEM/vision.yaml" ;;
    rm) [[ "$4" == "$SYSTEM"/.vision.yaml.* ]]
        unlink "$4" ;;
    *) exit 21 ;;
esac
''')

    def command(self, name, body):
        path = self.scripts / name
        path.write_text('#!/usr/bin/env bash\nset -eu\n' + body + '\n')
        path.chmod(0o755)

    def invoke(self, mode, *args, ros_exit=0):
        environment = dict(PATH=f'{self.scripts}:/usr/bin:/bin', HOME=str(self.root),
                           TMPDIR=str(self.temporary), SYSTEM=str(self.system),
                           MODE=mode, ROS_EXIT=str(ros_exit))
        return subprocess.run([self.launcher, *args], cwd=self.root.parent,
                              env=environment, capture_output=True, text=True, timeout=10)

    def test_build_only_does_not_run_or_deploy(self):
        result = self.invoke('save', '--build-only')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--no-deploy-motion', (self.root / 'build.args').read_text())
        self.assertFalse((self.root / 'outputs').exists())
        self.assertFalse((self.root / 'sudo.calls').exists())

    def test_only_fresh_successful_fallback_triggers_install(self):
        for mode, status in [('skip', 0), ('empty', 1), ('symlink', 1), ('save', 17)]:
            with self.subTest(mode=mode):
                result = self.invoke(mode, ros_exit=17 if status == 17 else 0)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertFalse((self.root / 'sudo.calls').exists())
                self.assertEqual(self.config.read_text(), 'previous')
                self.assertFalse(any(self.temporary.iterdir()))
        result = self.invoke('save')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.config.read_text(), 'new calibration')
        outputs = (self.root / 'outputs').read_text().splitlines()
        self.assertEqual(len(set(outputs)), 5)
        self.assertFalse(any(self.temporary.iterdir()))

    def test_staging_failure_preserves_previous_config_and_exit_code(self):
        result = self.invoke('fail')
        self.assertEqual(result.returncode, 19, result.stderr)
        self.assertEqual(self.config.read_text(), 'previous')
        self.assertEqual(list(self.system.iterdir()), [self.config])
        self.assertFalse(any(self.temporary.iterdir()))
        self.assertNotIn('[OK]', result.stdout)


if __name__ == '__main__':
    unittest.main()
