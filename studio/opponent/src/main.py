"""Launch five native B-Human players from Studio's single away-team process."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from booster_agent_framework import AgentBase, AgentFeatures


# The native bridge indexes robots as jersey + 5 and accepts team 2 only.
ROSTER = {
    "SOCCER_TEAM_ID": "2",
    "SOCCER_MATCH_FORMAT": "5v5",
    "SOCCER_PLAYERS_PER_TEAM": "5",
    "SOCCER_ROBOT_NAMES": "robot6,robot7,robot8,robot9,robot10",
    "SOCCER_OPPONENT_ROBOT_NAMES": "robot1,robot2,robot3,robot4,robot5",
}


class BlueTeamAgent(AgentBase):
    def __init__(self):
        super().__init__(AgentFeatures(enable_orchestration=False))
        self.players = []
        self.stop_event = threading.Event()
        self.monitor = None

    def on_agent_activated(self):
        if self.players:
            return
        for key, expected in ROSTER.items():
            if os.getenv(key) != expected:
                raise ValueError(f"B-Human requires the K1 5v5 away team ({key}={expected})")
        runtime = Path(os.environ["IMAGE_LOAD_PATH"]).resolve() / "res/bhuman"
        entry = runtime / "player.py"
        if not entry.is_file() or not (runtime / "Config").is_dir():
            raise RuntimeError(f"Incomplete B-Human package at {runtime}")
        env = dict(os.environ, BHUMAN_TEAM_PID=str(os.getpid()), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        udp = Path("/opt/booster/BoosterRos2/fastdds_profile_udp_only.xml")
        if udp.is_file():
            env["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(udp)
        self.stop_event.clear()
        try:
            for jersey in range(1, 6):
                self.players.append(subprocess.Popen(
                    [sys.executable, str(entry), str(jersey), "--runtime", str(runtime)],
                    cwd=runtime, env=env))
            self.monitor = threading.Thread(target=self._monitor, daemon=True)
            self.monitor.start()
        except BaseException:
            self._stop()
            raise

    def _monitor(self):
        while not self.stop_event.wait(.5):
            for jersey, player in enumerate(self.players, 1):
                result = player.poll()
                if result is not None and not self.stop_event.is_set():
                    print(f"B-Human jersey {jersey} exited ({result}), stopping team",
                          file=sys.stderr, flush=True)
                    os.kill(os.getpid(), signal.SIGTERM)
                    return

    def _stop(self):
        self.stop_event.set()
        if self.monitor and self.monitor.is_alive():
            self.monitor.join()
        self.monitor = None
        # Signal everyone before waiting to fit inside the runner's 3 s deadline.
        deadline = time.monotonic() + 2.
        for player in self.players:
            if player.poll() is None:
                player.terminate()
        for player in self.players:
            try:
                player.wait(timeout=max(0., deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                player.kill()
                player.wait()
        self.players.clear()

    def on_agent_deactivated(self):
        self._stop()

    def on_agent_close(self):
        self._stop()
