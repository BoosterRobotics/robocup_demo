"""K1 strategy process for a native source launch (no Agent manager activation)."""

import argparse
import logging
import os
import signal
import threading
import time
from pathlib import Path

from .framework.config import load_startup_config
from .framework.diagnostics.ball_decision import BallDecisionLog
from .framework.diagnostics.jetson import JetsonHealth
from .framework.runtime import SoccerRuntime
from .framework.perception.brain.strategy.policy import load_policy
from .strategy import StrategyState, play_frame


def check_perception():
    import subprocess

    from ament_index_python.packages import get_package_prefix
    from reference_perception.filters import library

    library()
    for package, executable in (
        ("game_controller", "game_controller_node"),
        ("localization", "localization_node"),
        ("vision", "reference_vision_bridge"),
        ("k1_reference_vision", "vision_node"),
    ):
        binary = Path(get_package_prefix(package)) / "lib" / package / executable
        if not os.access(binary, os.X_OK):
            raise SystemExit(f"Missing executable: {binary}")
        if package == "k1_reference_vision":
            deps = subprocess.check_output(["ldd", binary], text=True)
            if "not found" in deps:
                raise SystemExit(deps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    info, config = load_startup_config()
    if config.robot_type != "real" or config.motion_backend != "bhuman" or info.robot_name:
        parser.error("Native K1 requires real, bhuman and an empty namespace")
    if not (1 <= info.team_id <= 255 and 1 <= info.player_id <= 5):
        parser.error("Expected team_id=1..255 and player_id=1..5")
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("k1")
    log.info("player_info=%s, config=%s", info, config)
    policy = load_policy(Path(__file__).resolve().parents[1] / "config", "k1")
    if policy.fielded_players and info.player_id not in policy.fielded_players:
        parser.error(f"Player {info.player_id} missing from fielded_players={policy.fielded_players}")
    log.info("match_policy=%s", policy)
    hardware = JetsonHealth()
    hardware.report(log)
    if args.check:
        check_perception()
        return

    decisions = BallDecisionLog(log)

    def play(ctx, store, player):
        start = time.perf_counter()
        play_frame(ctx, store, player, runtime.broadcast)
        ctx.get("reference.timing")["strategy_ms"] = (time.perf_counter() - start) * 1000
        decisions.record(ctx, store, player)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    from .framework.perception.whistle import connect

    whistle = connect(log)
    runtime = SoccerRuntime(
        player_info=info, config=config, play=play, create_store=lambda: StrategyState(policy=policy), logger=log, whistle=whistle
    )
    try:
        runtime.start().result(timeout=35)
        if folder := os.getenv("SOCCER_READY_DIR"):
            (Path(folder) / "strategy").touch()
        while not stop.wait(0.5):
            if runtime._ros_error is not None:
                raise RuntimeError("ROS executor stopped") from runtime._ros_error
            hardware.report(log)
    finally:
        try:
            runtime.close()
        finally:
            if whistle is not None:
                whistle.close()


if __name__ == "__main__":
    main()
