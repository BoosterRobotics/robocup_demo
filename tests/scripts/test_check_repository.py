"""Check release diagnostics in a miniature Git checkout without Git LFS."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
MODEL = "src/bhuman_motion/models/walk.onnx"
TOOL = "scripts/x5/update_x5"


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def pointer(data):
    return f"version https://git-lfs.github.com/spec/v1\noid sha256:{checksum(data)}\nsize {len(data)}\n"


class RepositoryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        # Avoid global and system smudge/clean filters even on a developer workstation.
        self.env = dict(PATH=os.environ["PATH"], HOME=folder.name, GIT_CONFIG_NOSYSTEM="1",
                        GIT_CONFIG_GLOBAL=os.devnull)
        self.write("LICENSE", "Sample license")
        self.write(TOOL, "tool")
        self.write(".gitattributes", "*.onnx filter=lfs\n*.jpg filter=lfs\n")
        self.write("deps/manifest.json", json.dumps({
            "assets": {MODEL: checksum(b"model")}, "tools": {TOOL: checksum(b"tool")}, "bundles": {},
        }))
        self.write("src/bhuman_motion/models/sha256.json", json.dumps({"walk.onnx": checksum(b"model")}))
        self.write(MODEL, pointer(b"model"))
        self.write("fixture.jpg", pointer(b"photo"))
        for script in ("check_repository.py", "install_deps.py"):
            shutil.copyfile(SCRIPTS / script, self.root / "scripts" / script)
        for command in (["git", "init", "-q"], ["git", "add", "."]):
            subprocess.run(command, cwd=self.root, env=self.env, check=True)

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(value, encoding="utf-8")

    def check(self, *args, success=False):
        result = subprocess.run([sys.executable, "-B", "scripts/check_repository.py", *args],
                                cwd=self.root, env=self.env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0 if success else 1, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result.stderr

    def test_source_only_and_full_asset_modes(self):
        self.check(success=True)
        self.assertIn("LFS content required", self.check("--require-assets"))
        self.write(MODEL, "model")
        self.write("fixture.jpg", "photo")
        self.check("--require-assets", success=True)
        self.write("fixture.jpg", "wrong")
        self.assertIn("indexed LFS pointer", self.check("--require-assets"))
        (self.root / "fixture.jpg").unlink()
        self.assertIn("fixture.jpg: missing LFS file", self.check())

    def test_malformed_and_missing_assets(self):
        self.write(MODEL, pointer(b"model").replace("size 5", "size 0"))
        self.assertIn("malformed LFS pointer", self.check())
        self.write(MODEL, pointer(b"model").replace("size 5", "size 7"))
        self.assertIn("indexed LFS pointer", self.check())
        self.write(MODEL, "wrong")
        self.write(TOOL, "corrupt")
        errors = self.check()
        self.assertIn("SHA-256 differs from deps/manifest.json", errors)
        self.assertIn(f"{TOOL}: missing or incorrect", errors)
        (self.root / MODEL).unlink()
        self.assertIn(f"{MODEL}: missing LFS file", self.check())

    def test_document_links_exclude_code_and_ignored_files(self):
        self.write(".gitignore", "local.md\n")
        self.write("local.md", "never shipped")
        self.write("docs/space here.md", "")
        self.write("docs/start.md", """[file](space%20here.md#setup) [folder](/scripts/) [ref][id]
[id]: <space here.md>
`[example](missing)` [external](https://example.org) [internal](#heading)
~~~~
```
[example](missing)
~~~~
""")
        self.check(success=True)
        self.write("docs/start.md", "[![photo](../fixture.jpg)](../local.md)\n[ref]: missing.md\n")
        errors = self.check()
        self.assertIn("docs/start.md:1: broken relative link to ../local.md", errors)
        self.assertIn("docs/start.md:2: broken relative link to missing.md", errors)

    def test_only_known_placeholders_are_advisory(self):
        todo = "<package><license>TODO: License declaration</license></package>"
        self.write("src/booster_msgs/package.xml", todo)
        self.write("src/vision/thirdparty/vendor/package.xml", "<package/>")
        self.write("src/sdk/third_party/example/package.xml", "<package/>")
        self.assertIn("Warning:", self.check(success=True))
        self.assertIn("unresolved license", self.check("--strict-licenses"))
        self.write("src/new/package.xml", todo)
        self.assertIn("src/new/package.xml: unresolved license", self.check())
        self.write("src/new/package.xml", "<package/>")
        self.assertIn("missing <license>", self.check())
        self.write("src/new/package.xml", '<package><license file="COPYING">BSD</license></package>')
        self.assertIn("missing license file", self.check())
        self.write("LICENSE", "# TBD")
        self.assertIn("LICENSE: empty or placeholder", self.check())


if __name__ == "__main__":
    unittest.main()
