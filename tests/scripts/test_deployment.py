"""No robot IO: dependency extraction and launch ownership regression tests."""
import fcntl
import importlib.util
import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BallPhysicsTests(unittest.TestCase):
    def test_mismatched_calibration_and_legacy_overrides_are_rejected(self):
        check = load('preflight').check_ball_physics
        with tempfile.TemporaryDirectory() as directory:
            pitch = Path(directory) / 'ball_physics.yaml'
            motion = Path(directory) / 'deployed.yaml'
            pitch.write_text('ball_physics: {rolling_deceleration: 0.17}')
            motion.write_text('ball_physics: {rolling_deceleration: 0.30}')
            with self.assertRaisesRegex(RuntimeError, 'rebuild'):
                check(pitch, {}, {}, motion)
            motion.write_bytes(pitch.read_bytes())
            self.assertEqual(check(pitch, {}, {}, motion), .17)
            for config in ({'strategy': {'team_play': {'pass_rollout_deceleration': 0.0}}},
                           {'strategy.team_play.pass_rollout_deceleration': .17}):
                with self.assertRaisesRegex(RuntimeError, 'pass_rollout_deceleration'):
                    check(pitch, config, {})
            with self.assertRaisesRegex(RuntimeError, 'ball_tracking.friction'):
                check(pitch, {}, {'ball_tracking': {'friction': -.17}})
            for invalid in ('0', '-0.10', '0.049', '3.01', '.nan', '.inf', 'true', 'null'):
                pitch.write_text(f'ball_physics: {{rolling_deceleration: {invalid}}}')
                with self.assertRaisesRegex(RuntimeError, 'rolling_deceleration'):
                    check(pitch, {}, {})


class ArchiveTests(unittest.TestCase):
    def test_install_only_requires_selected_engines(self):
        installer = load('install_deps')
        with tempfile.TemporaryDirectory() as directory:
            root = installer.ROOT = Path(directory)
            config = root / 'src/vision/config'
            config.mkdir(parents=True)
            detector = 'src/vision/model/detect.engine'
            segmentor = 'src/vision/model/seg.engine'
            (root / detector).parent.mkdir()
            (root / detector).write_bytes(b'detector')
            (root / 'motion.onnx').write_bytes(b'motion')
            manifest = {'assets': {name: installer.digest(root / name) for name in (detector, 'motion.onnx')}}
            manifest['assets'][segmentor] = '0' * 64
            base = {'detection_model': {'model_path': './' + detector}}
            (config / 'vision.yaml').write_text(json.dumps(base))
            installer.check_assets(manifest, offline=True, check=True)
            base['segmentation_model'] = {'enabled': False, 'model_path': './' + segmentor}
            (config / 'vision.yaml').write_text(json.dumps(base))
            installer.check_assets(manifest, offline=True, check=True)
            (config / 'vision_local.yaml').write_text('segmentation_model: {enabled: true}')
            with self.assertRaisesRegex(RuntimeError, 'Missing LFS data: ' + segmentor):
                installer.check_assets(manifest, offline=True, check=True)
            (config / 'vision_local.yaml').write_text('segmentation_model: {enabled: false}')
            (root / detector).write_bytes(b'wrong detector')
            with self.assertRaisesRegex(RuntimeError, 'checksum mismatch: ' + detector):
                installer.check_assets(manifest, offline=True, check=True)

    def test_wrong_digest_never_extracts(self):
        installer = load('install_deps')
        with tempfile.TemporaryDirectory() as directory:
            installer.ROOT = Path(directory)
            (installer.ROOT / 'fake.tar.gz').write_bytes(b'not the pinned archive')
            manifest = {'bundles': {'test': {'file': 'fake.tar.gz', 'root': 'bundle',
                                            'required': ['lib/library.so'], 'sha256': '0' * 64}}}
            with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                installer.install_bundle('test', manifest, installer.ROOT / 'installed',
                                         argparse.Namespace(check=False, offline=True))
            self.assertFalse((installer.ROOT / 'installed').exists())

    def test_traversal_and_links_are_rejected(self):
        installer = load('install_deps')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, link in [('bundle/../../escape', None), ('/absolute', None),
                               ('bundle/link', '../../escape')]:
                archive = root / 'bad.tar.gz'
                with tarfile.open(archive, 'w:gz') as writer:
                    info = tarfile.TarInfo(name)
                    if link:
                        info.type = tarfile.SYMTYPE
                        info.linkname = link
                        writer.addfile(info)
                    else:
                        info.size = 1
                        writer.addfile(info, io.BytesIO(b'x'))
                with self.assertRaises(RuntimeError):
                    installer.extract_verified(archive, root / 'out', 'bundle')

    def test_relative_library_symlink_is_preserved(self):
        installer = load('install_deps')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'good.tar.gz'
            with tarfile.open(archive, 'w:gz') as writer:
                info = tarfile.TarInfo('bundle/lib/library.so.1')
                info.size = 1
                writer.addfile(info, io.BytesIO(b'x'))
                link = tarfile.TarInfo('bundle/lib/library.so')
                link.type = tarfile.SYMTYPE
                link.linkname = 'library.so.1'
                writer.addfile(link)
            installer.extract_verified(archive, root / 'out', 'bundle')
            self.assertEqual((root / 'out/bundle/lib/library.so').read_bytes(), b'x')


class MotionServiceTests(unittest.TestCase):
    def test_service_rejects_a_changed_pitch_in_the_live_snapshot(self):
        service = load('motion_service')
        with tempfile.TemporaryDirectory() as directory:
            service.ROOT = Path(directory)
            service.DATA = service.ROOT / 'motion'
            installed = service.ROOT / 'install/bhuman_motion'
            current = service.DATA / 'current'
            pitch = Path('share/bhuman_motion/config/ball_physics.yaml')
            for base in (installed, current):
                (base / pitch).parent.mkdir(parents=True)
                (base / pitch).write_text('ball_physics: {rolling_deceleration: 0.17}')
            record = dict(workspace=str(service.ROOT), domain=4, signature=service.signature(installed))
            (current / 'deployment.json').write_text(json.dumps(record))
            with mock.patch.object(service, 'installed_prefix', return_value=installed), \
                    mock.patch.object(service, 'systemctl', return_value=subprocess.CompletedProcess([], 0)), \
                    mock.patch.dict(service.os.environ, ROS_DOMAIN_ID='4'):
                service.check_service(announce=False)
                (current / pitch).write_text('ball_physics: {rolling_deceleration: 0.30}')
                with self.assertRaisesRegex(RuntimeError, 'ball_physics.yaml'):
                    service.check_service(announce=False)

    def test_restart_history_is_cleared_only_before_candidate_starts(self):
        service = load('motion_service')
        for new_restarts in (0, 1):
            with self.subTest(new_restarts=new_restarts):
                state = {'count': 199, 'started': False}

                def ctl(action, *args, **kwargs):
                    if action == 'show':
                        return subprocess.CompletedProcess([], 0, stdout=str(state['count']))
                    if action == 'reset-failed':
                        self.assertFalse(state['started'])
                        state['count'] = 0
                    elif action == 'start':
                        state.update(started=True, count=new_restarts)
                    return subprocess.CompletedProcess([], 0)

                with mock.patch.object(service, 'systemctl', ctl), mock.patch.object(service.time, 'sleep'), \
                        mock.patch.object(service, 'check_service'):
                    if new_restarts:
                        with self.assertRaisesRegex(RuntimeError, 'restarted during deployment'):
                            service.start_candidate()
                    else:
                        service.start_candidate()
                    self.assertTrue(state['started'])

    def test_rollback_checks_manifest_runner_and_deployed_config(self):
        service = load('motion_service')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            install = root / 'install/bhuman_motion'
            release = root / 'release'
            runner = Path('lib/bhuman_motion/bhuman_motion_runner')
            config = Path('share/bhuman_motion/config/k1.yaml')
            for prefix in (install, release):
                (prefix / runner).parent.mkdir(parents=True)
                (prefix / runner).write_bytes(b'fake runner')
                (prefix / runner).chmod(0o755)
                (prefix / config).parent.mkdir(parents=True)
            (install / config).write_text('domain_id: 0 # source comment\n')
            (release / config).write_text('domain_id: 4\n')
            record = dict(workspace=str(root), domain=4, signature=service.signature(install))
            manifest = release / 'deployment.json'
            with mock.patch.object(service.subprocess, 'run') as cmd:
                manifest.write_text('')
                with self.assertRaisesRegex(RuntimeError, 'Invalid motion deployment manifest'):
                    service.validate_rollback(release)
                for legacy in (True, False):
                    if not legacy:
                        record['release_signature'] = service.signature(release)
                    manifest.write_text(json.dumps(record))
                    service.validate_rollback(release)
                    self.assertIn('--check', cmd.call_args.args[0])
                    cmd.reset_mock()
                    (release / config).write_text('domain_id: 5\n')
                    with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                        service.validate_rollback(release)
                    cmd.assert_not_called()
                    (release / config).write_text('domain_id: 4\n')
                (release / runner).write_bytes(b'')
                with self.assertRaisesRegex(RuntimeError, 'empty'):
                    service.validate_rollback(release)
                cmd.assert_not_called()

    def test_active_controller_blocks_deployment(self):
        service = load('motion_service')
        with tempfile.TemporaryDirectory() as directory:
            service.GATE = Path(directory) / 'gate.lock'
            with service.GATE.open('a') as runtime:
                fcntl.flock(runtime, fcntl.LOCK_SH | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, 'Motion owns the robot'):
                    with service.deployment_gate():
                        self.fail('deployment entered while robot is controlled')
            with service.deployment_gate():
                pass  # release permits a subsequent update

    def test_unit_routes_motion_logs_to_workspace(self):
        service = load('motion_service')
        with tempfile.TemporaryDirectory() as directory:
            service.ROOT = Path(directory) / 'workspace with spaces'
            service.DATA = Path(directory) / 'service'
            unit = service.unit_text()
            self.assertIn(f'StandardOutput=append:{service.ROOT / "motion.log"}', unit)
            self.assertIn(f'"--loop-gap-log" "{service.ROOT / "motion_loop_gaps.jsonl"}"', unit)
            self.assertIn(f'"--sensor-gap-log" "{service.ROOT / "sensor_gaps.jsonl"}"', unit)
            self.assertNotIn(f'StandardOutput=append:{service.DATA}', unit)

    def test_deployment_signature_detects_stale_install(self):
        service = load('motion_service')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / 'lib/bhuman_motion/bhuman_motion_runner'
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b'version 1')
            old = service.signature(root)
            binary.write_bytes(b'version 2')
            self.assertNotEqual(old, service.signature(root))


class SupervisorTests(unittest.TestCase):
    def test_lock_and_stop_only_owned_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = load('manage_demo')
            manager.ROOT = root
            manager.RUNTIME = root / '.runtime'
            manager.STATE = manager.RUNTIME / 'demo.json'
            bootstrap = '''
import importlib.util, pathlib, sys
spec=importlib.util.spec_from_file_location('manager',sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.ROOT=pathlib.Path(sys.argv[2]);m.RUNTIME=m.ROOT/'.runtime';m.STATE=m.RUNTIME/'demo.json'
try:
    sys.exit(m.supervise([],command=[sys.executable,'-c','import time; time.sleep(90)']))
except RuntimeError:
    sys.exit(19)
'''
            command = [sys.executable, '-c', bootstrap, str(SCRIPTS / 'manage_demo.py'), str(root)]
            outsider = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)'])
            owned = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    state = manager.read_state()
                    if state.get('state') == 'running':
                        break
                    time.sleep(.05)
                self.assertEqual(state.get('state'), 'running')
                duplicate = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.assertEqual(duplicate.returncode, 19)
                manager.stop()
                owned.wait(timeout=5)
                self.assertEqual(owned.returncode, 0)
                self.assertIsNone(outsider.poll(), 'Stop must not kill unrelated Python processes')
                self.assertFalse(manager.same_process(state))
                manager.stop()  # repeated stop is harmless
            finally:
                for process in (owned, outsider):
                    if process.poll() is None:
                        process.terminate()
                    process.wait(timeout=5)


if __name__ == '__main__':
    unittest.main()
