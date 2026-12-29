#!/usr/bin/env python3
"""Supervise one Agent; team/player profiles only change its launch arguments."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent_common import agent_framework as framework
from agent_common.football_profiles import AGENT_READY_TIMEOUT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('agent_id')
    parser.add_argument('--mode', choices=('team', 'player'), default='team')
    parser.add_argument('--agent-dir-key')
    parser.add_argument('--namespace')
    parser.add_argument('--team-id', type=int)
    parser.add_argument('--player-id', type=int)
    args = parser.parse_args(argv)
    if args.mode == 'player':
        if not re.fullmatch(r'robot[1-6]', args.namespace or ''):
            parser.error('Invalid player namespace')
        i = int(args.namespace[5:])-1
        if args.team_id != i//3+1 or args.player_id != i%3+1:
            parser.error('Robot namespace does not match team/player identity')
    elif not os.environ.get('SOCCER_TEAM_ID') or not os.environ.get('SOCCER_ROBOT_NAMES'):
        parser.error('SOCCER_TEAM_ID and SOCCER_ROBOT_NAMES are required')
    if args.agent_dir_key:
        allowed = 'football-player' if args.mode == 'player' else r'football(?:3v3|5v5)'
        if not re.fullmatch(f'football_imports/{allowed}/away', args.agent_dir_key):
            parser.error('Invalid imported Agent directory key')
    framework.AGENT_ACTIVE_MARKER.unlink(missing_ok=True)
    lock = framework.acquire_run_flock()
    client = state = process = None
    try:
        imported = framework.AGENT_ROOT / args.agent_dir_key if args.agent_dir_key else None
        directory, agent_id, package, launch = framework.load_agent_meta(args.agent_id, imported)
        env = framework.build_agent_env(agent_id, directory)
        command = ['ros2', 'launch', package, launch]
        if args.mode == 'player':
            env = {key: value for key, value in env.items() if not key.startswith('SOCCER_') and key != 'ROS2_NAMESPACE'}
            env['BOOSTER_AGENT_PLATFORM'] = 'sim_x86_64' if platform.machine().lower() in ('x86_64', 'amd64') else 'sim_aarch64'
            env['BOOSTER_AGENT_START_PARAMS'] = json.dumps({
                'team_id': args.team_id,
                'player_id': args.player_id,
                'namespace': args.namespace,
                'robot_type': 'sim',
            })
            command.extend([f'namespace:={args.namespace}', f'team_id:={args.team_id}', f'player_id:={args.player_id}'])
        else:
            namespace = env.pop('ROS2_NAMESPACE', None)
            if namespace:
                command.append(f'namespace:={namespace}')
        codec = framework.make_agent_ipc_codec()
        state = framework.AgentStateServer(codec)
        client = framework.AgentServiceClient(agent_id, codec)
        state.start()
        log_path = framework.build_log_file(agent_id)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        Path(env['ROS_LOG_DIR']).mkdir(parents=True, exist_ok=True)
        with log_path.open('ab', buffering=0) as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=log)
            def shutdown(_signal, _frame):
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
            signal.signal(signal.SIGINT, shutdown)
            signal.signal(signal.SIGTERM, shutdown)
            if not framework.run_agent_control(client, state, process, AGENT_READY_TIMEOUT):
                return 1
            framework.AGENT_ACTIVE_MARKER.write_text('active\n')
            return process.wait()
    finally:
        framework.AGENT_ACTIVE_MARKER.unlink(missing_ok=True)
        if client: client.close()
        if state: state.close()
        if lock: lock.close()
        if process and process.poll() is None:
            process.terminate()
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()


if __name__ == '__main__':
    raise SystemExit(main())
