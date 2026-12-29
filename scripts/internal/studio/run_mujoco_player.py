#!/usr/bin/env python3
"""Connect one blue soccer-python player to robocup-simulator's native match."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sim-root', type=Path, required=True)
    parser.add_argument('--socket', type=Path, required=True)
    parser.add_argument('--player-id', type=int, choices=range(1, 6), required=True)
    args = parser.parse_args()
    # The simulator owns the ABI. Import it from the same checkout as the server.
    sys.path[:0] = [str(args.sim_root.resolve() / 'ros_bridge'), str(Path(__file__).resolve().parents[3])]
    import sim_ipc
    from src.mujoco_player import MujocoPlayer

    dimensions = json.loads(os.environ['ROBOCUP_NATIVE_FIELD_DIMENSIONS'])
    team_ids = tuple(int(os.environ.get(f'ROBOCUP_TEAM{i}_ID', 29 + i)) for i in (0, 1))
    controller = MujocoPlayer(sim_ipc, args.player_id, team_ids, dimensions)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(str(args.socket))
        config = sim_ipc.PerceptionConfigMsg(sim_ipc.BallPerceptionMode.REALISTIC_DROBOTICS)
        sim_ipc.send_message(connection, sim_ipc.MessageType.PERCEPTION_CONFIG, config)
        print(f'soccer-python MatchStrategy: blue team={team_ids[0]} player={args.player_id} socket={args.socket}',
              flush=True)
        while True:
            try:
                kind, payload = sim_ipc.receive_frame(connection)
            except sim_ipc.PeerClosed:
                return
            for response, value in controller.receive(kind, payload):
                sim_ipc.send_message(connection, response, value)
                if response == sim_ipc.MessageType.TEAM_COM_BROADCAST:
                    controller.confirm_radio()


if __name__ == '__main__':
    main()
