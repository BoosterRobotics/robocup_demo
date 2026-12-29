#!/usr/bin/env python3
"""Run the K1 Demo and B-Human in a local Booster Studio 5v5 Pro scene."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[2]
SCENE = "football_match_pro_pitch_10_K1"
DEMO = "com.booster.k1demo.five"
LEGACY_BLUE = "local.bhuman.k1blue5v5"
RED = "de.bhuman.studio.red"
PACKAGES = ROOT / "studio/opponent/packages"
RED_NAME = f"{RED}-2.0.0.agent"
RED_SHA256 = "49b65b066c8a04434253f1f1f78de8db12e739dce1596c384aa32694bd5560b0"
STUDIO_AI = "com.booster.default3v3ai"
AWAY_KEY = "football_imports/football5v5/away"
DEFAULT_AWAY = ROOT / "build/bs" / f"{LEGACY_BLUE}-1.0.0.agent"
RUNNER = "/tmp/booster_agent_deploy/football_team_runner/launcher.py"
RUN_DIR = str(Path(RUNNER).parent)
CGROUP = "/sys/fs/cgroup/football_team_runner"
JERSEYS = ("1", "2", "3", "4", "5")
EXPECTED = {"1": RED, "2": DEMO}
LEGACY = {"1": DEMO, "2": LEGACY_BLUE}
TOOLBAR = {"1": DEMO, "2": STUDIO_AI}
MOTION_BINARY = "res/brain/install/lib/bhuman_motion/bs_motion"
MOTION_FILES = [
    MOTION_BINARY, "res/brain/install/lib/libonnxruntime.so.1",
    "res/brain/install/share/bhuman_motion/config/k1.yaml",
    *[f"res/brain/install/share/bhuman_motion/models/K1_{name}.onnx"
      for name in ("walk", "kick_inner", "fast_standup", "getup")],
]
REBUILD_DEMO = "Run ./studio/build.sh --home-only, then run the Studio toolbar and match task again."
ENV = ["-e", "MATCH_FORMAT=5v5", "-e", "GAME_CONTROL_PLAYERS_PER_TEAM=5",
       "-e", "GAME_CONTROL_HOME_ROBOTS=robot1:1,robot2:2,robot3:3,robot4:4,robot5:5",
       "-e", "GAME_CONTROL_AWAY_ROBOTS=robot6:1,robot7:2,robot8:3,robot9:4,robot10:5"]


class StudioStarting(RuntimeError):
    """The local scene can still be starting while the IDE builds the Agent."""


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, stderr=subprocess.PIPE).strip()


def find_container():
    try:
        project = json.loads((ROOT / ".booster-studio/project.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        project = {}
    if not isinstance(project, dict):
        raise ValueError("Expected a JSON object in .booster-studio/project.json.")
    target = project.get("agentDevTarget")
    if target is None:
        target = {}
    if not isinstance(target, dict):
        raise ValueError("Invalid agentDevTarget in .booster-studio/project.json.")
    virtual = (target.get("robotType") == "RemoteVirtualRobot" or
               (not target.get("robotType") and target.get("deviceType") == "virtual"))
    if target and (not virtual or target.get("model", "Booster K1") != "Booster K1"):
        raise SystemExit("Select a local K1 virtual robot in Booster Studio.")
    serial = target.get("serialNumber")
    matches = []
    for line in docker("ps", "--format", "{{.Names}} {{.Image}}").splitlines():
        name, image = line.split(maxsplit=1)
        if name.endswith("-k1") and "virtual-robot" in image and (not serial or name == f"{serial}-k1"):
            matches.append(name)
    if not matches:
        raise StudioStarting("No local K1 virtual robot is running.")
    if len(matches) > 1:
        raise SystemExit("Multiple K1 virtual robots are running. Select one in Studio or pass --container.")
    return matches[0]


def game_state(container):
    scene = docker("exec", container, "grep", "^SCENE_KEY=", "/root/.env")
    if scene != f"SCENE_KEY={SCENE}":
        raise SystemExit(f"{container} is running {scene}. Launch Soccer Tournament (5v5 Pro) from this project.")
    status = json.loads(docker("exec", container, "curl", "-fsS", "--max-time", "5",
                               "http://127.0.0.1:38383/status"))
    game = status.get("game") or {}
    if not (status.get("gameControl") or {}).get("ready") or game.get("playersPerTeam") != 5:
        raise StudioStarting("The 5v5 referee is starting. Wait for the Studio pitch to load.")
    return game["state"]


def runner(container, *args):
    output = docker("exec", *ENV, container, "python3", "-B", RUNNER, *args)
    # Sandbox cleanup can print "[SANDBOX] kill cgroup ..." before the
    # launcher's final JSON line. Never fall back to an earlier result.
    line = output.rstrip().rpartition("\n")[-1]
    try:
        result = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON on the final line of the Studio launcher output: {line[:200]!r}") from error
    if not isinstance(result, dict):
        raise ValueError("The Studio launcher did not return a JSON object.")
    if "--install" in args:
        agent = result.get("agentId")
        if not agent or ("--agent" in args and agent != args[args.index("--agent") + 1]):
            raise ValueError("The Studio launcher did not confirm installation of the requested Agent.")
    elif any(team not in EXPECTED or not isinstance(agent, str) or not agent for team, agent in result.items()):
        raise ValueError("The Studio launcher returned an invalid team status.")
    return result


# Run inside the virtual robot. The launcher's --status reports the two team
# runners, which can be alive even when their players have failed to start.
PLAYER_PROBE = r"""
import json, os, sys, time
from pathlib import Path

cgroup, proc = map(Path, sys.argv[1:3])
demo, opponent, demo_team = sys.argv[3:]
offset = 5 if demo_team == "2" else 0
roster = {"robot" + str(n + offset): str(n) for n in range(1, 6)}
players = {"1": [], "2": [], "motion": [], "status": {}, "legacy": False}
state_dirs = {}
install = "/" + demo + "/res/brain/install"
runtime = "/" + opponent + "/res/bhuman"
red_player = ("/" + opponent + "/agent/de_bhuman_studio_red/lib/python3.10/"
              "site-packages/de_bhuman_studio_red/player.py")
for team in ("1", "2"):
    try:
        pids = (cgroup / ("team_" + team) / "cgroup.procs").read_text().split()
    except FileNotFoundError:
        continue
    for pid in pids:
        try:
            path = proc / pid
            argv = (path / "cmdline").read_bytes().decode(errors="replace").rstrip("\0").split("\0")
            stat = (path / "stat").read_bytes().rsplit(b")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if stat[0] in (b"Z", b"X", b"x"):
            continue
        jersey = "?"
        group = team
        if team == demo_team and argv[0].endswith(install + "/lib/brain/brain_node"):
            names = [arg for arg in argv if arg.startswith("__ns:=")]
            if len(argv) >= 4 and len(names) == 1 and names[0].startswith("__ns:=/k1_demo/robot"):
                name = names[0].removeprefix("__ns:=/k1_demo/")
                jersey = roster.get(name, "?")
                if (argv[1:3] != ["--ros-args", "--params-file"] or
                        not argv[3].endswith("/" + name + ".yaml")):
                    jersey = "?"
                else:
                    state_dirs[jersey] = Path(argv[3]).parent
            lib = path / "root" / Path(argv[0].lstrip("/")).parents[1]
            if lib.is_dir() and not (lib / "bhuman_motion/bs_motion").is_file():
                players["legacy"] = True
        elif team == demo_team and argv[0].endswith(install + "/lib/bhuman_motion/bs_motion"):
            group = "motion"
            if (len(argv) == 3 and argv[1].startswith("robot") and
                    Path(argv[2]) == Path(argv[0]).parents[2] / "share/bhuman_motion"):
                jersey = roster.get(argv[1], "?")
        elif (team != demo_team and len(argv) == 5 and Path(argv[0]).name.startswith("python3")
              and argv[3] == "--runtime" and argv[4].endswith(runtime)):
            if team == "1":
                if not argv[1].endswith(red_player):
                    continue
                # Red writes its identity only after native player initialization.
                record = path / "root/tmp/booster_agent" / ("robot" + argv[2] + ".ready.json")
                if argv[2] not in ("1", "2", "3", "4", "5"):
                    continue
                try:
                    info = json.loads(record.read_text())
                except (OSError, ValueError):
                    continue
                if not (isinstance(info, dict) and info.get("pid") == int(pid)
                        and info.get("team_id") == 1 and info.get("player_id") == int(argv[2])
                        and info.get("namespace") == "robot" + argv[2]):
                    continue
            elif argv[1] != argv[4] + "/player.py":
                continue
            jersey = argv[2]
        else:
            continue
        players[group].append([jersey, pid, stat[19].decode()])
for group in ("1", "2", "motion"):
    players[group].sort()

# The launcher isolates /tmp per team. Pair each controller with its Brain's
# parameter directory and read its heartbeat inside the controller's mount.
for jersey, pid, _ in players["motion"]:
    folder = state_dirs.get(jersey)
    if (jersey not in ("1", "2", "3", "4", "5") or not folder or
            folder.parent != Path("/tmp/booster_agent") or not folder.name.startswith("k1demo-")):
        continue
    state = proc / pid / "root" / folder.relative_to("/") / ("robot" + str(int(jersey) + offset) + ".motion")
    try:
        with state.open() as stream:
            info = json.load(stream)
            age = time.time() - os.fstat(stream.fileno()).st_mtime
    except (OSError, ValueError):
        continue
    if (0 <= age <= 2.5 and isinstance(info, dict) and info.get("pid") == int(pid)
            and type(info.get("mode")) is int and type(info.get("sim_us")) is int
            and isinstance(info.get("policy"), str)
            and all(type(info.get(k)) is bool for k in ("custom", "ready", "waiting_clock"))):
        players["status"][jersey] = info
print(json.dumps(players))
"""


def player_snapshot(container, lineup):
    demo_team = "2" if lineup == EXPECTED else "1"
    opponent = RED if demo_team == "2" else AWAY_KEY
    return json.loads(docker("exec", container, "python3", "-B", "-c", PLAYER_PROBE,
                             CGROUP, "/proc", DEMO, opponent, demo_team))


def custom_active(info):
    return info["custom"] and info["mode"] == 3 and not info["waiting_clock"]


def motion_ready(info):
    return custom_active(info) and info["ready"]


def player_counts(players, lineup):
    def count(team):
        ids = [p[0] for p in players[team]]
        details = "" if tuple(ids) == JERSEYS else f" (jerseys {', '.join(ids) or 'none'})"
        return f"{len(set(ids).intersection(JERSEYS))}/5{details}"
    custom = sum(custom_active(info) for info in players["status"].values())
    ready = sum(motion_ready(info) for info in players["status"].values())
    demo, opponent, color = ("2", "1", "Blue") if lineup == EXPECTED else ("1", "2", "Red")
    return (f"K1 Brain {count(demo)}  •  bhuman_motion {count('motion')}  •  "
            f"Custom {custom}/5  •  B-Human {count(opponent)}  •  {color} ready {ready}/5")


def motion_details(players, lineup):
    if players["legacy"]:
        return f"The legacy Demo Agent lacks bs_motion. {REBUILD_DEMO}"
    if not players["motion"]:
        return "No Demo bhuman_motion processes detected."
    lines = []
    for jersey in JERSEYS:
        robot = int(jersey) + (5 if lineup == EXPECTED else 0)
        info = players["status"].get(jersey)
        if info is None:
            lines.append(f"robot{robot}  No valid motion status")
            continue
        if info["waiting_clock"]:
            label = "Waiting for simulation clock"
        else:
            label = "Custom active" if custom_active(info) else "Custom inactive"
        error = f"  error={info['error']}" if info.get("error") else ""
        lines.append(f"robot{robot}  {label}  mode={info['mode']}  ready={info['ready']}  "
                     f"policy={info['policy']}{error}")
    return "\n".join(lines)


def wait_for_players(container, lineup):
    print("Checking both teams and K1 Demo's Custom mode and motion readiness...", flush=True)
    deadline = time.monotonic() + 45
    previous = None
    stable_since = None
    while True:
        players = player_snapshot(container, lineup)
        teams = runner(container, "--status")
        if teams != lineup:
            raise SystemExit(f"A team exited or changed. Current teams {teams}. {player_counts(players, lineup)}. "
                             f"Check the startup logs in {RUN_DIR}/logs/ inside the container.")
        now = time.monotonic()
        if players["legacy"]:
            raise SystemExit(motion_details(players, lineup))
        if now >= deadline:
            raise SystemExit(f"Timed out waiting for players. {player_counts(players, lineup)}. "
                             f"Check the Studio Agent logs.\n{motion_details(players, lineup)}")
        # A transient gap between clock ticks can set waiting_clock on every
        # player. Only report a pause after four seconds of unchanged clocks.
        processes = [players[group] for group in ("1", "2", "motion")]
        status = players["status"]
        complete = sorted(status) == list(JERSEYS)
        paused = complete and all(s["waiting_clock"] for s in status.values())
        clocks = tuple(status[j]["sim_us"] for j in JERSEYS) if paused else None
        if (processes, clocks) != previous:
            previous = (processes, clocks)
            stable_since = now
        if (now - stable_since >= 4 and all(tuple(p[0] for p in group) == JERSEYS for group in processes)
                and complete and (paused or all(motion_ready(s) for s in status.values()))):
            return players
        time.sleep(1)


def check_team(teams):
    # The built-in AI alone does not identify this project.
    if teams.get("1") not in (None, DEMO, RED):
        raise SystemExit(f"Another home team {teams['1']} is running. No teams were changed.")
    if teams != TOOLBAR and not any(teams.items() <= pair.items() for pair in (EXPECTED, LEGACY)):
        raise SystemExit(f"Another away team {teams.get('2')} is running. No teams were changed.")


STUDIO_PROBE = """
import json, sys
from pathlib import Path

root, since, home = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
record = root / "team_1.instances.json"
log = root / "logs/team_1.log"
if all((root / name).is_file() for name in ("ready", "team_1.ready", "team_2.ready")):
    print("ready")
elif not (root / "team_1.ready").exists() and record.is_file() and log.is_file():
    # Both files survive a failed run. Ignore any failure predating this wait.
    if min(record.stat().st_mtime_ns, log.stat().st_mtime_ns) >= since:
        instance = json.loads(record.read_text()).get("team_1", {})
        if instance.get("agentId") == home and instance.get("stopped"):
            lines = log.read_text(errors="replace").splitlines()
            if lines and lines[-1].startswith("error: Agent supervisor exited"):
                print("failed")
"""


def wait_for_studio(container):
    # Studio starts the scene and builds the project in parallel. The runner
    # lists PIDs before activation and only writes "ready" after both teams
    # have started. Never cold-start over the toolbar's pending deployment.
    print("Waiting for Studio to deploy both teams from the toolbar...", flush=True)
    since = str(time.time_ns())
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            name = container or find_container()
            ready = docker("exec", name, "python3", "-B", "-c", STUDIO_PROBE, RUN_DIR, since, DEMO)
            if ready == "failed":
                raise SystemExit(f"Home team {DEMO} failed to start. "
                                 f"Check {RUN_DIR}/logs/team_1.log and the Agent logs in the container.")
            if ready == "ready":
                state = game_state(name)
                teams = runner(name, "--status")
                check_team(teams)
                if len(teams) == 2:
                    return name, state, teams
        except (StudioStarting, subprocess.CalledProcessError):
            # Docker may be recreating the virtual robot, or the referee may
            # not have opened its status port yet. Never install in this state.
            pass
        time.sleep(1)
    raise SystemExit("Studio deployment timed out. Click Run in the toolbar and retry "
                     "after Agent Dev shows [start-agent] success.")


def check_package(path, agent):
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run the 'BS 5v5 - Build both Agents' task first.")
    with ZipFile(path) as package:
        meta = json.loads(package.read("agent.json"))
        if not isinstance(meta, dict) or meta.get("id") != agent:
            raise SystemExit(f"Agent ID in {path} does not match {agent}.")
        requirements = meta.get("requirements")
        if (not isinstance(requirements, dict) or not isinstance(requirements.get("models"), list)
                or "Booster K1" not in requirements["models"]
                or not isinstance(requirements.get("platforms"), list)
                or "sim_x86_64" not in requirements["platforms"]):
            raise SystemExit(f"{path} must support K1 x86_64 simulation.")
        if agent == DEMO:
            files = {item.filename: item for item in package.infolist() if item.file_size}
            missing = [name for name in MOTION_FILES if name not in files]
            if missing:
                raise SystemExit(f"Missing motion files in the Demo package: {', '.join(missing)}. {REBUILD_DEMO}")
            if not (files[MOTION_BINARY].external_attr >> 16) & 0o001:
                raise SystemExit(f"Demo package bs_motion is not executable. {REBUILD_DEMO}")


def check_red(path):
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Place {RED_NAME} in {PACKAGES} or set BS_BHUMAN_RED_AGENT.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != RED_SHA256:
        raise SystemExit(f"Unexpected B-Human Red package digest for {path}. Use the verified {RED_NAME}.")
    check_package(path, RED)
    print(f"Verified B-Human Red 2.0.0  {path}", flush=True)


def deploy(args, container, state, teams, lineup):
    keep_home = lineup == LEGACY and teams.get("1") == DEMO
    if keep_home:
        players = player_snapshot(container, lineup)
        if players["legacy"]:
            raise SystemExit(motion_details(players, lineup))
    else:
        check_package(args.home_package, DEMO)
    if lineup == EXPECTED:
        check_red(args.red_package)
        home, away = args.red_package, args.home_package
        install_key = launch_key = ()
    else:
        home, away = args.home_package, args.away_package
        if away == DEFAULT_AWAY and not away.is_file():
            # Studio can clean build/ when rebuilding from its toolbar.
            saved = PACKAGES / DEFAULT_AWAY.name
            if saved.is_file():
                away = saved
            else:
                print("Rebuilding the legacy B-Human away package...", flush=True)
                subprocess.run([sys.executable, str(ROOT / "scripts/bs/build_opponent.py")], check=True)
        check_package(away, LEGACY_BLUE)
        install_key = ("--agent-dir-key", AWAY_KEY)
        launch_key = ("--away-agent-dir-key", AWAY_KEY)

    def guard(expected):
        if runner(container, "--status") != expected or game_state(container) != state:
            raise SystemExit("The match state or teams changed. Check Studio and retry.")

    tmp = docker("exec", container, "mktemp", "-d", "/tmp/k1demo.XXXXXXXX")
    try:
        print(f"Deploying Red (home) {lineup['1']}  •  Blue (away) {lineup['2']}...", flush=True)
        docker("cp", str(away), f"{container}:{tmp}/away.agent")
        if not keep_home:
            docker("cp", str(home), f"{container}:{tmp}/home.agent")
        guard(teams)
        if keep_home:
            return runner(container, "--team", "2", "--agent", LEGACY_BLUE, *install_key,
                          "--package", f"{tmp}/away.agent")
        if teams:
            if runner(container, "--stop"):
                raise SystemExit("A team is still running. Check the Studio launcher logs.")
            guard({})
        runner(container, "--install", f"{tmp}/home.agent", "--agent", lineup["1"])
        runner(container, "--install", f"{tmp}/away.agent", "--agent", lineup["2"], *install_key)
        guard({})
        return runner(container, "--publish-logs", "--teams", lineup["1"], lineup["2"], *launch_key)
    finally:
        subprocess.run(["docker", "exec", container, "rm", "-rf", "--", tmp], check=False)


def run(args):
    if args.check_red:
        check_red(args.red_package)
        return
    if args.wait_home:
        container, state, teams = wait_for_studio(args.container)
    else:
        container = args.container or find_container()
        state = game_state(container)
        teams = runner(container, "--status")
    print(f"{container}  •  {state}  •  Home {teams.get('1', 'stopped')}  •  Away {teams.get('2', 'stopped')}",
          flush=True)
    if args.status:
        lineup = EXPECTED if teams.get("1") == RED or teams.get("2") == DEMO else LEGACY
        players = player_snapshot(container, lineup)
        print(player_counts(players, lineup))
        print(motion_details(players, lineup))
        return
    check_team(teams)
    if state not in ("initial", "finished", "timeout"):
        raise SystemExit("End the current match in the Studio referee panel first.")
    if args.redeploy and teams:
        raise SystemExit("A team is still running. Stop both Agents, then reset the pitch "
                         "in Studio before redeploying.")
    if args.stop:
        if teams and runner(container, "--stop"):
            raise SystemExit("A team is still running. Check the Studio launcher logs.")
        print("Both Agents have stopped.")
        return

    lineup = LEGACY if args.legacy else EXPECTED
    result = deploy(args, container, state, teams, lineup)
    if result != lineup:
        raise SystemExit(f"Teams failed to start. Current teams {result}")
    players = wait_for_players(container, lineup)
    print(player_counts(players, lineup))
    print(f"Red (home) {lineup['1']}  •  Blue (away) {lineup['2']}")
    color = "Red" if lineup == LEGACY else "Blue"
    if any(s["waiting_clock"] for s in players["status"].values()):
        print("Waiting for simulation clock. Custom mode is unconfirmed. Resume the Studio simulation, "
              f"run 'BS 5v5 - Show team status' and confirm Custom 5/5 and {color} ready 5/5 before kickoff.")
    else:
        print("Click Start in the Studio referee panel.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Default lineup is B-Human Red at home and K1 Demo away. "
        "Run --status first to inspect the match without making changes."))
    parser.add_argument("--container", help="Name or ID of a running local Studio container")
    parser.add_argument("--demo-package", "--home-package", dest="home_package", type=Path, default=ROOT / "build" / f"{DEMO}-1.7.0.agent",
                        help="K1 Demo package for either side")
    parser.add_argument("--legacy", action="store_true", help="Use K1 Demo red vs legacy B-Human blue")
    parser.add_argument("--red-package", type=Path,
                        default=Path(os.environ.get("BS_BHUMAN_RED_AGENT") or PACKAGES / RED_NAME).expanduser(),
                        help="Original B-Human Red 2.0.0 package")
    parser.add_argument("--away-package", type=Path, default=DEFAULT_AWAY,
                        help="With --legacy, use repackaged B-Human .agent file from scripts/bs/build_opponent.py")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-red", action="store_true", help="Validate the original Red package offline")
    mode.add_argument("--wait-home", action="store_true",
                      help="Wait for Studio's toolbar deployment before setting up the match")
    mode.add_argument("--redeploy", action="store_true",
                      help="Start both teams after stopping the Agents and resetting the pitch")
    mode.add_argument("--status", action="store_true", help="Inspect teams and referee without changing them")
    mode.add_argument("--stop", action="store_true", help="Stop both Agents after ending the match in Studio")
    try:
        run(parser.parse_args())
    except (StudioStarting, OSError, subprocess.CalledProcessError, BadZipFile, ValueError, KeyError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        sys.exit(f"{detail.strip()}\nCheck Docker, run this project in Studio "
                 "and wait for the 5v5 Pro pitch and launcher.")
