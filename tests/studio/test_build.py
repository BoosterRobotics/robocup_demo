"""Exercise the Studio build helpers without a Docker daemon or external archive."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts/bs"), *sys.path]):
    import build_opponent as blue


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.original = self.root / "soccer-python/build" / blue.ARCHIVE_NAME

    def test_explicit_path_and_environment_override_search(self):
        with patch.dict(os.environ, BS_BHUMAN_AGENT="from-env.agent"):
            self.assertEqual(blue.resolve_archive("from-cli.agent"), Path("from-cli.agent"))
            self.assertEqual(blue.resolve_archive(), Path("from-env.agent"))

    def test_legacy_archive_in_project_precedes_sibling(self):
        self.original.parent.mkdir(parents=True)
        self.original.touch()
        local = self.root / "demo/studio/opponent/packages" / blue.ARCHIVE_NAME
        local.parent.mkdir(parents=True)
        local.touch()
        with patch.dict(os.environ, BS_BHUMAN_AGENT=""), patch.object(blue, "ROOT", self.root / "demo"):
            self.assertEqual(blue.resolve_archive(), local)

    def test_sibling_precedes_localized_downloads(self):
        self.original.parent.mkdir(parents=True)
        self.original.touch()
        with (patch.dict(os.environ, BS_BHUMAN_AGENT=""),
              patch.object(blue, "ROOT", self.root / "demo"),
              patch.object(Path, "home", return_value=self.root),
              patch.object(subprocess, "check_output", return_value="/localized folder\n") as xdg):
            self.assertEqual(blue.resolve_archive(), self.original)
            xdg.assert_not_called()
            self.original.unlink()
            relative = self.original.relative_to(self.root)
            self.assertEqual(blue.resolve_archive(), Path("/localized folder") / relative)
            xdg.side_effect = FileNotFoundError
            self.assertEqual(blue.resolve_archive(), self.root / "Downloads" / relative)

    def test_archive_must_match_the_pinned_digest_before_reading(self):
        path = self.root / "blue.agent"
        with self.assertRaisesRegex(SystemExit, "--home-only"), blue.verified_archive(path):
            self.fail("A missing archive cannot be used")
        with ZipFile(path, "w") as archive:
            archive.writestr("player.py", b"stub")
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        with patch.object(blue, "ARCHIVE_SHA256", expected):
            with blue.verified_archive(path) as archive:
                self.assertEqual(archive.read("player.py"), b"stub")
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(SystemExit, "SHA-256"), blue.verified_archive(path):
                self.fail("An unverified archive cannot be used")


class BuildScriptTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="studio test ")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.docker_log = self.root / "docker.log"
        docker = self.root / "docker"
        docker.write_text(
            '#!/bin/bash\n'
            'printf "%s\\n" "$@" "$AGENT_SIGN_KEYSTORE" "$AGENT_SIGN_KEYSTORE_PASSWD" > "$DOCKER_LOG"\n'
        )
        docker.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", DOCKER_LOG=str(self.docker_log),
                        AGENT_SIGN_KEYSTORE="host-keystore", AGENT_SIGN_KEYSTORE_PASSWD="host-passphrase")

    def command(self, script, *args):
        return subprocess.run(["bash", script, *args], cwd=self.root, env=self.env,
                              capture_output=True, text=True, timeout=10)

    def test_help_and_unknown_options_never_build(self):
        for file in ("studio/build.sh", "studio/build_brain.sh", "scripts/bs/bundle_agent.sh"):
            script = blue.ROOT / file
            with self.subTest(script=file):
                help_result = self.command(script, "--help")
                self.assertEqual(help_result.returncode, 0, help_result.stderr)
                self.assertIn("Usage", help_result.stdout)
                self.assertEqual(self.command(script, "--unknown").returncode, 2)
        self.assertFalse(self.docker_log.exists())

    def test_cache_check_on_fresh_checkout_does_not_create_project_or_build(self):
        for file in ("studio/build.sh", "studio/build_brain.sh", ".booster-studio/project.template.json",
                     "agent.toml", "build.toml", "res/logo.png", "scripts/bs/prepare_project.py",
                     "scripts/bs/bundle_agent.sh", "studio/agent/main.py", "studio/agent/team.py",
                     "studio/agent/protocol.py"):
            destination = self.root / file
            destination.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy(blue.ROOT / file, destination)
        result = self.command("./studio/build.sh", "--home-only", "--skip-brain", "--check")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Rebuild without --skip-brain", result.stderr)
        for item in (".booster-studio/project.json", ".runtime", "build", "res/brain", "docker.log"):
            self.assertFalse((self.root / item).exists(), item)

    def test_bundler_isolates_signing_identity_and_staging_directory(self):
        for name in ("agent.toml", "build.toml"):
            (self.root / name).touch()
        helper = blue.ROOT / "scripts/bs/bundle_agent.sh"
        self.assertEqual(self.command(helper, self.root, "unknown").returncode, 2)
        self.assertFalse(self.docker_log.exists())
        for team in ("k1demo", "opponent"):
            with self.subTest(team=team):
                result = self.command(helper, self.root, team)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = self.docker_log.read_text().splitlines()
                target = f"/workspace/src/{team}"
                self.assertEqual(args[args.index("--mount") + 1], f"type=bind,src={self.root},dst={target}")
                self.assertEqual(args[args.index("--network") + 1], "none")
                self.assertEqual(args[-3:-1], [target, "/.agent_dev/keystore.p12"])
                self.assertNotIn("host-keystore", args)
                self.assertNotIn("host-passphrase", args)
                self.assertTrue(args[-1])


if __name__ == "__main__":
    unittest.main()
