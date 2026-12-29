#!/usr/bin/env python3
"""Build the Studio 1.16 away-team package from the local B-Human Blue 2.0 binary."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "studio/opponent"
ARCHIVE_NAME = "de.bhuman.studio.blue-2.0.0.agent"
ARCHIVE_SHA256 = "2524ac74c18e768dde908556e85c768fc4588305b55706eddda071bc58c696b1"
PACKAGE = "local.bhuman.k1blue5v5-1.0.0.agent"
BRIDGE = "agent/de_bhuman_studio_blue/lib/python3.10/site-packages/de_bhuman_studio_blue/"
RUNTIME = "res/bhuman/"
MODULE = "studio_bhuman.cpython-310-x86_64-linux-gnu.so"
SCENARIO = "Config/Scenarios/BoosterStudio/"


def resolve_archive(path=None):
    """Prefer explicit inputs. Older workspaces keep soccer-python in Downloads."""
    configured = path or os.environ.get("BS_BHUMAN_AGENT")
    if configured:
        return Path(configured).expanduser()
    local = ROOT / "studio/opponent/packages" / ARCHIVE_NAME
    if local.is_file():
        return local
    relative = Path("soccer-python/build") / ARCHIVE_NAME
    sibling = ROOT.parent / relative
    if sibling.is_file():
        return sibling
    try:
        downloads = subprocess.check_output(["xdg-user-dir", "DOWNLOAD"], text=True,
                                            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        downloads = ""
    return (Path(downloads) if downloads else Path.home() / "Downloads") / relative


@contextmanager
def verified_archive(archive):
    """Verify the exact file being read before using the version-specific adapter."""
    if not archive.is_file():
        raise SystemExit(f"Missing B-Human Blue 2.0 package {archive}. "
                         f"Set BS_BHUMAN_AGENT to the path of {ARCHIVE_NAME} or pass it as an argument. "
                         "Use ./studio/build.sh --home-only to play against the default Studio AI.")
    with archive.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise SystemExit(f"Unsupported B-Human Blue archive {archive}. Expected SHA-256 {ARCHIVE_SHA256}, "
                             f"got {digest.hexdigest()}.")
        with ZipFile(stream) as original:
            yield original


def configure_k1_ball(runtime):
    # The stock Studio scenario overrides the K1 defaults with a 110 mm,
    # 410 g ball. The K1 Pro 5v5 scene uses the 95 mm, 300 g K1 ball.
    scenario = runtime / SCENARIO
    shutil.copyfile(runtime / "Config/Locations/Default/K1/ballSpecification.cfg",
                    scenario / "ballSpecification.cfg")
    # Studio provides metric "seen" observations. Accept the first near
    # observation after occlusion instead of waiting for two previous frames.
    default = (runtime / "Config/Scenarios/Default/ballPerceptFilter.cfg").read_text()
    near = "requiredPerceptionCountNear = 2;"
    if default.count(near) != 1:
        raise ValueError("Unsupported B-Human near-ball verification settings")
    (scenario / "ballPerceptFilter.cfg").write_text(
        default.replace(near, "requiredPerceptionCountNear = 0;"))


def adapt_kick_input(player):
    # Keep the original frame timestamp, pixels, field lines and landmarks.
    # StudioCameraProvider uses the first valid ball in each frame.
    for old, new in (
        ("from referee import translate", "from referee import translate\nfrom blue_kick import BlueKickAdapter"),
        ("self.frame_timing = FrameTiming()", "self.frame_timing = FrameTiming()\n"
         '            self.kick_adapter = BlueKickAdapter(os.getenv("BS_BLUE_BALL_COMPENSATION") != "0")'),
        ("self.native.joints(ms, [m.q for m in motors],",
         "positions = [m.q for m in motors]\n"
         "            if self.kick_adapter.motion:\n"
         "                self.kick_adapter.motion.observe(ms, positions, imu.rpy, self.upright)\n"
         "            self.native.joints(ms, positions,"),
        ("            marks = []", "            marks = []\n            have_ball = False"),
        ("marks.append(studio_bhuman.Landmark(kind, *values))",
         "if kind == 'Ball' and not have_ball:\n"
         "                            values = self.kick_adapter.record(stamp, clock, values[:2]) + values[2:]\n"
         "                            have_ball = True\n"
         "                        marks.append(studio_bhuman.Landmark(kind, *values))"),
        ("            self.native.detections(stamp,", "            if not have_ball:\n"
         "                self.kick_adapter.record(stamp, clock, None)\n"
         "            self.native.detections(stamp,"),
        ("                self.status_pub.publish(String(data=json.dumps(state)))",
         "                self.status_pub.publish(String(data=json.dumps(state)))\n"
         "                sample = self.kick_adapter.sample(state, self.clock_ms)\n"
         "                if sample is not None:\n"
         '                    self.get_logger().info(f"{self.name_on_pitch}: blue_kick {json.dumps(sample)}")'),
    ):
        if player.count(old) != 1:
            raise ValueError(f"Unexpected B-Human player bridge at {old.strip()}")
        player = player.replace(old, new)
    return player


def stage(archive, work):
    with verified_archive(archive) as original:
        for name in original.namelist():
            if name == "res/b-human.png" or name.startswith(RUNTIME):
                if ".." in PurePosixPath(name).parts:
                    raise ValueError(f"Invalid archive path {name}")
                original.extract(name, work)
        player = original.read(BRIDGE + "player.py").decode()
        referee = original.read(BRIDGE + "referee.py").decode()

    # BS 1.16 publishes detections and field lines with the same simulation clock.
    # Compare full nanoseconds to avoid a negative age after truncating to ms.
    player = player.replace(
        "time.time_ns() - (header.sec * 10**9 + header.nanosec)",
        "((msg.header.stamp.sec - header.sec) * 10**9\n"
        "                          + msg.header.stamp.nanosec - header.nanosec)")
    player = player.replace(
        "Studio stamps PoseArray at publication on its wall clock. Consume a\n"
        "            # recent line batch once; never treat that timestamp as simulation time.",
        "In Studio 1.16 PoseArray and detections carry simulation timestamps.")
    # K1.xml in robot_k1.basset. Live CameraInfo supersedes the fallback when
    # RGB rendering is enabled. Detection-only scenes still send image pixels.
    player = player.replace("self.lens = None", "self.lens = (320, 240, 122.772, 111.902, 160., 120.)")
    # A runtime shutdown (or launcher crash) can skip on_agent_close, and
    # the simulator may have no PulseAudio server. Reap the recorder on EOF.
    player = player.replace("pcm = self.samples.stdout.read(16384)",
                            "pcm = self.samples.stdout.read(16384) if self.samples.poll() is None else None")
    player = player.replace("while not stopping and rclpy.ok()",
                            "while not stopping and os.getppid() == owner and rclpy.ok()")
    player = player.replace("    runtime = args.runtime.resolve(strict=True)",
                            '    owner = int(os.environ.get("BHUMAN_TEAM_PID", os.getppid()))\n'
                            '    runtime = args.runtime.resolve(strict=True)')
    referee = referee.replace('"PICK_UP"', '"PICKED_UP"')
    player = adapt_kick_input(player)
    compile(player, "player.py", "exec")
    (work / RUNTIME / "player.py").write_text(player)
    shutil.copyfile(SOURCE / "blue_kick.py", work / RUNTIME / "blue_kick.py")
    configure_k1_ball(work / RUNTIME)
    (work / RUNTIME / "referee.py").write_text(referee)
    shutil.copyfile(SOURCE / "setupPosesProvider.cfg",
                    work / RUNTIME / SCENARIO / "setupPosesProvider.cfg")
    shutil.copyfile(ROOT / "src/bhuman_motion/LICENSE.bhuman", work / "res/LICENSE.bhuman")
    for name in ("README.md", "LICENSE.onnxruntime"):
        shutil.copyfile(SOURCE / name, work / "res" / name)
    for name in ("agent.toml", "build.toml"):
        shutil.copyfile(SOURCE / name, work / name)
    (work / "src").mkdir()
    shutil.copyfile(SOURCE / "src/main.py", work / "src/main.py")


def build(archive):
    scratch = ROOT / ".runtime/bs/opponent"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        work = Path(tmp)
        work.chmod(0o755)
        stage(archive, work)
        subprocess.run(["bash", ROOT / "scripts/bs/bundle_agent.sh", work, "opponent"], check=True)
        artifact = work / "build" / PACKAGE
        with ZipFile(artifact) as output:
            for file in ("player.py", "referee.py", "blue_kick.py", MODULE, "libonnxruntime.so.1",
                         SCENARIO + "ballSpecification.cfg", SCENARIO + "ballPerceptFilter.cfg",
                         "Config/Robots/SimulatedK1/motorParameters.cfg"):
                if output.read(RUNTIME + file) != (work / RUNTIME / file).read_bytes():
                    raise ValueError(f"Bundled runtime differs from staged file {file}")
            meta = json.loads(output.read("agent.json"))
            if meta["requirements"]["platforms"] != ["sim_x86_64"]:
                raise ValueError("B-Human must be packaged for sim_x86_64 only")
        # The Studio toolbar deploys the newest .agent directly under build/.
        # Keep that directory reserved for the Demo package.
        out = ROOT / "build/bs" / PACKAGE
        out.parent.mkdir(parents=True, exist_ok=True)
        os.replace(artifact, out)
        print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", help=f"Path to {ARCHIVE_NAME} (overrides BS_BHUMAN_AGENT)")
    parser.add_argument("--check", action="store_true", help="Verify the source archive without building or using Docker")
    args = parser.parse_args()
    try:
        archive = resolve_archive(args.archive)
        if args.check:
            with verified_archive(archive):
                print(f"Verified B-Human Blue 2.0 archive {archive}")
        else:
            build(archive)
    except (BadZipFile, OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Cannot prepare the B-Human away package: {error}\n")
