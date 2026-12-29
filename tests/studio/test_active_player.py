"""Compile the Studio election patch against the demo's standalone C++ headers."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
INCLUDE = Path("src/brain/include")
HEADER = INCLUDE / "utils/active_player.h"


class ActivePlayerTest(unittest.TestCase):
    def test_studio_election(self):
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".bs-active-") as folder:
            stage = Path(folder)
            (stage / HEADER).parent.mkdir(parents=True)
            shutil.copyfile(ROOT / HEADER, stage / HEADER)
            # Git prefixes the patch paths with the staging directory inside a checkout.
            subprocess.run(["git", "apply", "--no-index", f"--include=*{HEADER}",
                            ROOT / "studio/brain.patch"], cwd=stage, check=True)
            binary = stage / "test_active_player"
            subprocess.run(["c++", "-std=c++17", "-I", stage / INCLUDE, "-I", ROOT / INCLUDE,
                            Path(__file__).with_suffix(".cpp"), "-o", binary], check=True)
            subprocess.run([binary], cwd=stage, check=True)


if __name__ == "__main__":
    unittest.main()
