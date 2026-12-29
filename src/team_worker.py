"""Run one team's player in its own interpreter until the team Agent closes stdin."""
import argparse
import logging
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory

from .framework.config import parse_startup_args
from .framework.perception.brain.strategy.policy import load_policy
from .framework.runtime import SoccerRuntime
from .strategy import StrategyState, play_frame
from .team_roster import player_ready, player_stopped, team_players


def run_player(identity, command, commands):
    info, config = parse_startup_args(identity)
    logger = logging.getLogger(info.robot_name)
    root = Path(get_package_share_directory("brain")) / "config"
    policy = load_policy(root, "studio")
    logger.info("Studio match_policy=%s", policy)

    def play(ctx, store, player):
        play_frame(ctx, store, player, runtime.broadcast)

    runtime = SoccerRuntime(player_info=info, config=config, play=play,
                            create_store=lambda: StrategyState(policy=policy), logger=logger)
    try:
        if command:
            runtime.set_game_control(command)
        runtime.start().result(timeout=35)
        player_ready(identity)
        for line in commands:
            runtime.set_game_control(line.strip())
    finally:
        player_stopped(identity)
        runtime.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int, choices=range(1, 6))
    parser.add_argument('command', nargs='?', choices=('locate', 'ready', 'play', 'stop'))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    run_player(team_players()[args.number - 1], args.command, sys.stdin)
