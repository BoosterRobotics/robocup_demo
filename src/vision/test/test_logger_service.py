"""Exercise the archive and retention tools without running system services."""

import argparse
import contextlib
from datetime import datetime
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'logger_service'))
import disk_cleanup
from log_sessions import SESSION_FORMAT, sessions
import move_data_to_storage as archive


class VisionLogTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name) / 'vision log'
        self.target = Path(workspace.name) / 'storage'
        self.target.mkdir()
        self.session = self.root / '2026-03-12-12-00-00'
        self.session.mkdir(parents=True)
        self.latest = self.root / '2026-03-12-13-00-00'
        self.latest.mkdir()
        self.destination = self.target / 'device' / '2026-03-12'
        self.args = argparse.Namespace(
            source_directory=self.root, target_directory=self.target,
            watch=False, require_mount=False, simulation=False,
            remove_source=False, rgb_only=False,
        )
        self.files = {
            'color_1.250000.jpg': b'image',
            'depth_1.250000.png': b'depth',
            'pose_1.250000.yaml': b'pose',
        }
        for name, contents in self.files.items():
            (self.session / name).write_bytes(contents)
        self.completed = {}

    def scan(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return archive.scan(self.args, 'device', self.completed)

    def check_sources(self):
        for name, expected in self.files.items():
            self.assertEqual((self.session / name).read_bytes(), expected)

    def test_repeated_copy_preserves_sources_and_timestamp_precision(self):
        self.assertTrue(self.scan())
        self.assertTrue(self.scan())
        self.check_sources()
        for name, expected in self.files.items():
            self.assertEqual((self.destination / name).read_bytes(), expected)

    def test_incomplete_frame_and_unrelated_image_survive(self):
        self.args.remove_source = True
        (self.session / 'depth_1.250000.png').unlink()
        (self.session / 'snapshot.jpg').write_bytes(b'snapshot')
        self.assertTrue(self.scan())
        self.assertEqual((self.session / 'color_1.250000.jpg').read_bytes(), b'image')
        self.assertEqual((self.session / 'snapshot.jpg').read_bytes(), b'snapshot')
        self.assertFalse(any(self.destination.iterdir()))
        self.args.remove_source = False
        self.args.rgb_only = True
        self.assertTrue(self.scan())
        self.assertEqual((self.destination / 'color_1.250000.jpg').read_bytes(), b'image')
        self.assertEqual((self.destination / 'pose_1.250000.yaml').read_bytes(), b'pose')

    def test_conflicting_destination_preserves_both_copies(self):
        self.args.remove_source = True
        self.destination.mkdir(parents=True)
        destination = self.destination / 'depth_1.250000.png'
        destination.write_bytes(b'other')
        self.assertFalse(self.scan())
        self.assertEqual(destination.read_bytes(), b'other')
        self.check_sources()

    def test_partial_copy_is_never_published(self):
        self.args.remove_source = True
        with patch.object(archive.shutil, 'copyfileobj', side_effect=OSError('disk full')):
            self.assertFalse(self.scan())
        self.check_sources()
        self.assertFalse(any(self.destination.iterdir()))

    def test_opt_in_removal_preserves_latest_session(self):
        self.args.remove_source = True
        for name, contents in self.files.items():
            (self.latest / name).write_bytes(contents)
        self.assertTrue(self.scan())
        self.assertFalse(any(self.session.iterdir()))
        for name, expected in self.files.items():
            self.assertEqual((self.destination / name).read_bytes(), expected)
            self.assertEqual((self.latest / name).read_bytes(), expected)

    def test_simulation_adds_local_session_epoch(self):
        self.args.simulation = True
        start = int(datetime.strptime(self.session.name, SESSION_FORMAT).timestamp())
        self.assertTrue(self.scan())
        self.assertEqual((self.destination / f'color_{start + 1}.250000.jpg').read_bytes(), b'image')

    def test_watch_skips_newest_and_unchanged_sessions(self):
        self.args.watch = True
        self.assertTrue(self.scan())
        self.assertEqual(set(self.completed), {self.session})
        with patch.object(archive, 'archive_session') as copy:
            self.assertTrue(self.scan())
            copy.assert_not_called()

    def test_watch_retries_incomplete_files_written_in_place(self):
        self.args.watch = True
        depth = self.session / 'depth_1.250000.png'
        depth.write_bytes(b'')
        modified = self.session.stat().st_mtime_ns
        self.assertTrue(self.scan())
        self.assertNotIn(self.session, self.completed)
        depth.write_bytes(b'depth')
        self.assertEqual(self.session.stat().st_mtime_ns, modified)
        self.assertTrue(self.scan())
        self.assertEqual((self.destination / depth.name).read_bytes(), b'depth')
        self.assertIn(self.session, self.completed)

    def test_watch_recopies_unchanged_sessions_to_replacement_storage(self):
        self.args.watch = True
        self.assertTrue(self.scan())
        self.target.rename(self.target.with_name('previous storage'))
        self.target.mkdir()
        self.assertTrue(self.scan())
        for name, expected in self.files.items():
            self.assertEqual((self.destination / name).read_bytes(), expected)

    def test_missing_roots_unmounted_storage_and_overlaps_are_rejected(self):
        self.args.require_mount = True
        with self.assertRaises(OSError):
            self.scan()
        self.args.require_mount = False
        self.args.target_directory = self.session
        with self.assertRaises(OSError):
            self.scan()
        self.args.target_directory = self.root / 'missing'
        with self.assertRaises(NotADirectoryError):
            self.scan()
        self.args.target_directory = self.target
        self.args.source_directory = self.root / 'missing'
        with self.assertRaises(NotADirectoryError):
            self.scan()
        self.check_sources()

    def test_symlinks_are_skipped_or_rejected(self):
        self.args.remove_source = True
        (self.root / '2026-03-11-12-00-00').symlink_to(self.session)
        self.assertEqual(sessions(self.root), [self.session, self.latest])
        depth = self.session / 'depth_1.250000.png'
        depth.unlink()
        depth.symlink_to(self.session / 'color_1.250000.jpg')
        self.assertTrue(self.scan())
        self.assertFalse(any(self.destination.iterdir()))
        depth.unlink()
        depth.write_bytes(b'depth')
        (self.destination / 'color_1.250000.jpg').symlink_to(self.session / 'color_1.250000.jpg')
        self.assertFalse(self.scan())
        self.check_sources()

    @patch.object(disk_cleanup, 'disk_usage_percent', return_value=90)
    def test_cleanup_preview_and_retention(self, usage):
        unrelated = self.root / '2026-99-01-12-00-00'
        unrelated.mkdir()
        (self.root / '2026-03-10-12-00-00').symlink_to(unrelated)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            disk_cleanup.cleanup(self.root, apply=False)
            self.check_sources()
            usage.return_value = 85
            disk_cleanup.cleanup(self.root, apply=True)
            self.check_sources()
            usage.return_value = 90
            disk_cleanup.cleanup(self.root, apply=True)
        self.assertIn(str(self.session), output.getvalue())
        self.assertNotIn(str(self.latest), output.getvalue())
        self.assertFalse(self.session.exists())
        self.assertTrue(unrelated.is_dir())
        self.assertTrue(self.latest.is_dir())

    def test_cleanup_stops_as_soon_as_target_is_met(self):
        oldest = self.root / '2026-03-01-12-00-00'
        oldest.mkdir()
        with patch.object(disk_cleanup, 'disk_usage_percent', side_effect=[86, 86, 25]):
            with contextlib.redirect_stdout(io.StringIO()):
                disk_cleanup.cleanup(self.root, apply=True)
        self.assertFalse(oldest.exists())
        self.check_sources()


if __name__ == '__main__':
    unittest.main()
