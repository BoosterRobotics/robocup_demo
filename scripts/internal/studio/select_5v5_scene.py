"""Run inside the Studio K1 container before deploying the 5v5 teams."""
import json
import logging
import re
import sys
import time
from pathlib import Path
from zipfile import ZipFile

from core.physics_transport import PhysicsCommand, PhysicsTransportConfig
from transport.websocket.physics_ws_client import PhysicsWebSocketClient


SCENE = 'soccer_python_5v5_K1'
NAME = 'PySoccer K1 5v5'
SPEED = 0.8
PLAYERS = {f'robot{i}' for i in range(1, 11)}


def wait_for_state(client, condition, message):
    end = time.monotonic() + 90
    while time.monotonic() < end:
        state = client.get_latest_simulation_state()
        if state and condition(state):
            return state
        time.sleep(0.2)
    raise RuntimeError(message)


def select_scene(client, *, resume=False):
    state = wait_for_state(client, lambda s: s.runtime_scene_ready, 'Connect to the target K1 and open the 3D field in Studio, then retry.')
    if state.robot_model != 'K1':
        raise RuntimeError(f'Connected to {state.robot_model}. Select a local K1.')
    key = state.scene_key if re.fullmatch(SCENE + r'(?:_[0-9]+)?', state.scene_key or '') else SCENE
    path = Path('/opt/booster-studio/library/scenes') / (key + '.bscene')
    with ZipFile(path) as package:
        manifest = json.loads(package.read('manifest.json'))
        extensions = json.loads(package.read('extensions.json'))
    referee, = (e['params'] for e in extensions if e['name'] == 'game_control'
                and e['point'] == 'extension_process')
    if str(referee.get('protocol_version')) != '20':
        raise RuntimeError(f'{path.name} needs GameController v20. Rebuild it with '
                           'scripts/build_5v5_scene.py, reimport and reopen the 5v5 scene.')
    robots = manifest['robot_instances']
    profile = manifest.get('runtime_profile')
    if not isinstance(profile, str) or not profile.strip():
        raise RuntimeError(f'{path.name} has no runtime profile. Regenerate and import the local 5v5 scene.')
    if (manifest['id'] != key or len(robots) != len(PLAYERS)
            or {r['name'] for r in robots} != PLAYERS
            or any(r['asset_key'] != 'robot_k1' for r in robots)):
        raise RuntimeError(f'{path.name} must use ten stock Studio robot_k1 instances.')
    if state.scene_key != key:
        if state.runtime_profile != profile:
            raise RuntimeError(f'Current profile: {state.runtime_profile}. Target profile: {profile}.'
                               f'Select {NAME} for the local K1 in Studio and reactivate it before starting both teams.')
        if not state.scene_policy.switch_away:
            raise RuntimeError(f'The current scene is locked. Select {NAME} under Create Agent in Studio and open the field.')
        print(f'Switching from {state.scene_key} to {NAME}...', flush=True)
        client.request_command(PhysicsCommand.SWITCH_SCENE, {'scene_key': key}).result()
    state = wait_for_state(client, lambda s: s.scene_key == key and s.runtime_scene_ready
                           and set(s.all_robot_names) == PLAYERS and s.runtime_profile == profile,
                           f'Timed out waiting for ten players in {key}. Check the scene and runtime profile {profile} in Studio.')
    if state.target_speed_factor != SPEED:
        client.request_command(PhysicsCommand.SET_SPEED, {'speed_factor': SPEED}).result()
        state = wait_for_state(client, lambda s: s.scene_key == key and s.target_speed_factor == SPEED,
                               f'Studio has not confirmed the requested speed of {SPEED}x.')
    print(f'{manifest["name"]} is ready with ten stock K1 robots at a target speed of {SPEED}x.', flush=True)
    if state.paused and resume:
        client.request_command(PhysicsCommand.RESUME, {}).result()
        wait_for_state(client, lambda s: s.scene_key == key and not s.paused, 'Studio did not resume the simulation clock.')
    elif state.paused:
        print('Field paused. Click Resume in the 3D window before kickoff.', flush=True)


def main():
    logging.getLogger('transport.websocket.websocket_transport').setLevel(logging.ERROR)
    logging.getLogger('transport.websocket.physics_ws_client').setLevel(logging.WARNING)
    client = PhysicsWebSocketClient(PhysicsTransportConfig(), owner='pysoccer-5v5-launcher')
    try:
        client.connect()
        client.subscribe_simulation_state(lambda state: None)
        select_scene(client, resume='--resume' in sys.argv[1:])
    finally:
        client.disconnect()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        sys.exit(f'Could not start the 5v5 scene: {error}')
