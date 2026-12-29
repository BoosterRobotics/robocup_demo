"""Exercise camera service arbitration using fake commands; no robot IO."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / 'stop_camera_bridge.sh'


class CameraBridgeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        scripts = self.root / 'scripts'
        scripts.mkdir()
        self.script = scripts / SCRIPT.name
        # The real bdb executable is an absolute path; isolate it as well.
        self.script.write_text(SCRIPT.read_text().replace('/opt/booster', str(self.root / 'no-booster')))
        (scripts / 'internal').mkdir()
        helper = Path('internal/camera_video_service.py')
        (scripts / helper).write_bytes((SCRIPT.parent / helper).read_bytes())
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.events = self.root / 'events'
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ['PATH'],
                        TEST_EVENTS=str(self.events), XDG_STATE_HOME=str(self.root / 'state'))
        for name, body in {
            'systemctl': '''
printf 'systemctl %s\\n' "$*" >> "$TEST_EVENTS"
if [[ "$1" == is-active ]]; then
    [[ " ${TEST_ACTIVE:-} " == *" $3 "* ]]
fi
''',
            'sudo': '''
printf 'sudo %s\\n' "$*" >> "$TEST_EVENTS"
exec "$@"
''',
            'pgrep': '''
[[ "${TEST_ORPHAN:-}" == tcp && "$2" == *tcp_camera_server* ]]
''',
        }.items():
            path = self.bin / name
            path.write_text('#!/bin/bash\n' + body)
            path.chmod(0o755)

    def tearDown(self):
        self.directory.cleanup()

    def run_script(self, *args):
        return subprocess.run(['bash', str(self.script), *args], env=self.env,
                              capture_output=True, text=True, timeout=10)

    def test_both_camera_services_stop_without_disabling_or_touching_motion(self):
        self.env['TEST_ACTIVE'] = 'booster-x5-camera.service booster-x5-camera-depth.service'
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.events.read_text().splitlines(), [
            'systemctl is-active --quiet booster-x5-camera.service',
            'sudo systemctl stop booster-x5-camera.service',
            'systemctl stop booster-x5-camera.service',
            'systemctl is-active --quiet booster-x5-camera-depth.service',
            'sudo systemctl stop booster-x5-camera-depth.service',
            'systemctl stop booster-x5-camera-depth.service',
        ])

    def test_topic_mode_preserves_receivers(self):
        config = self.root / 'install/vision/share/vision/config'
        config.mkdir(parents=True)
        (config / 'vision.yaml').write_text('camera:\n  transport: topic\n')
        self.env['TEST_ACTIVE'] = 'booster-x5-camera-depth.service'
        result = self.run_script('--if-tcp')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(self.events.exists())

    def test_tcp_override_stops_depth_receiver(self):
        config = self.root / 'install/vision/share/vision/config'
        config.mkdir(parents=True)
        (config / 'vision.yaml').write_text('camera:\n  transport: topic\n')
        self.env['TEST_ACTIVE'] = 'booster-x5-camera-depth.service'
        result = self.run_script('--if-tcp', 'camera_transport:=tcp')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('sudo systemctl stop booster-x5-camera-depth.service', self.events.read_text())

    def test_merge_install_honors_the_local_transport_override(self):
        config = self.root / 'install/share/vision/config'
        config.mkdir(parents=True)
        (config / 'vision.yaml').write_text('camera: {transport: topic}\n')
        (config / 'vision_local.yaml').write_text('camera: {transport: tcp}\n')
        self.env['TEST_ACTIVE'] = 'booster-x5-camera-depth.service'
        result = self.run_script('--if-tcp')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('sudo systemctl stop booster-x5-camera-depth.service', self.events.read_text())

    def test_receiver_outside_known_service_blocks_vision(self):
        self.env['TEST_ORPHAN'] = 'tcp'
        result = self.run_script()
        self.assertEqual(result.returncode, 1)
        self.assertIn('tcp_camera_server.py receiver is still running', result.stderr)

    def install_vendor(self, state='ONLINE'):
        vendor = self.root / 'no-booster'
        (vendor / 'bin').mkdir(parents=True)
        (vendor / 'env').mkdir()
        (vendor / 'env/containerd_ports.env').write_text('export TEST_MGMT_PORT=8321\n')
        self.state = self.root / 'vendor-state'
        self.state.write_text(state)
        self.env['TEST_STATE'] = str(self.state)
        command = vendor / 'bin/bdb'
        command.write_text('''#!/bin/bash
set -eu
[[ "${TEST_MGMT_PORT:-}" == 8321 ]]
if [[ "$3" == ros.booster.x5_camera.head ]]; then exit 1; fi
[[ "$3" == ros.booster.video_stream ]]
state=$(cat "$TEST_STATE")
echo "$2 video" >> "$TEST_EVENTS"
case "$state" in
 MISSING) echo '{"error":"Service \\"ros.booster.video_stream\\" not found"}' >&2; exit 1 ;;
 ERROR) echo 'containerd unavailable' >&2; exit 1 ;;
esac
if [[ "$2" == kill ]]; then state=OFFLINE; echo "$state" > "$TEST_STATE"; fi
if [[ "$2" == boot ]]; then state=ONLINE; echo "$state" > "$TEST_STATE"; fi
pid=null; code=143
if [[ "$state" == GAP ]]; then state=OFFLINE; code=0; echo ONLINE > "$TEST_STATE"; fi
if [[ "$state" == ONLINE ]]; then pid=37; code=null; fi
echo "{\\"name\\":\\"$3\\",\\"status\\":\\"$state\\",\\"pid\\":$pid,\\"exit_code\\":$code}"
''')
        command.chmod(0o755)

    def test_only_owned_pause_is_restored_and_offline_mode_is_neutral(self):
        self.install_vendor('GAP')
        config = self.root / 'custom'
        config.mkdir()
        (config / 'vision.yaml').write_text('camera: {transport: topic}\n')
        (config / 'vision_local.yaml').write_text('camera: {transport: tcp}\n')
        args = ('--if-tcp', f'vision_config_path:={config}')
        for extra, expected in [((), 'OFFLINE'), ((), 'OFFLINE'),
                                (('offline_mode:=true',), 'OFFLINE'),
                                (('camera_transport:=topic',), 'ONLINE'),
                                (('camera_transport:=topic',), 'ONLINE')]:
            result = self.run_script(*args, *extra)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.state.read_text().strip(), expected)
        events = self.events.read_text().splitlines()
        self.assertEqual(events.count('kill video'), 1)
        self.assertEqual(events.count('boot video'), 1)

    def test_previously_stopped_or_absent_service_is_not_enabled(self):
        self.install_vendor('OFFLINE')
        for state in ('OFFLINE', 'MISSING'):
            self.state.write_text(state)
            for mode in ('tcp', 'topic'):
                result = self.run_script('--video-mode', mode)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.state.read_text(), state)

    def test_management_failure_is_not_reported_as_missing_service(self):
        self.install_vendor('ERROR')
        result = self.run_script('--video-mode', 'tcp')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('containerd unavailable', result.stderr)


if __name__ == '__main__':
    unittest.main()
