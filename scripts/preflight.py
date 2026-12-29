#!/usr/bin/env python3
"""Read installed files and run --check only: no DDS/motor connection."""
import argparse
from ipaddress import IPv4Address
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import yaml


def real_file(path):
    if not path.is_file():
        raise RuntimeError(f'Missing file: {path}')
    with path.open('rb') as stream:
        if stream.read(64).startswith(b'version https://git-lfs.github.com/spec/v1'):
            raise RuntimeError(f'LFS pointer is not a binary: {path}. Run install.sh / git lfs pull and rebuild.')


def merge(target, incoming):
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value


def mapping(value, path, section):
    if not isinstance(value, dict):
        raise RuntimeError(f'{path}: expected a YAML mapping for {section}')
    return value


def load_configs(directory, names, ros=False):
    config = {}
    for index, name in enumerate(names):
        path = directory / name
        if index == 0:
            real_file(path)
        if path.is_file():
            values = yaml.safe_load(path.read_text())
            if values is None and index > 0:
                continue  # An empty local override is valid.
            values = mapping(values, path, 'the document')
            if ros:
                node = mapping(values.get('brain_node', {}), path, 'brain_node')
                values = mapping(node.get('ros__parameters', {}), path, 'brain_node.ros__parameters')
                mapping(values.get('game', {}), path, 'game')
                mapping(values.get('motion', {}), path, 'motion')
                strategy = mapping(values.get('strategy', {}), path, 'strategy')
                mapping(strategy.get('team_play', {}), path, 'strategy.team_play')
                # Match Brain launch precedence within each file, then apply
                # the local file even if it uses the other ROS key spelling.
                if 'motion.backend' in values:
                    values.setdefault('motion', {}).setdefault('backend', values.pop('motion.backend'))
                for key in ('team_id', 'player_id', 'player_role'):
                    if f'game.{key}' in values:
                        values.setdefault('game', {}).setdefault(key, values.pop(f'game.{key}'))
            else:
                for section in ('camera', 'detection_model', 'segmentation_model', 'ball_tracking'):
                    mapping(values.get(section, {}), path, section)
            merge(config, values)
    return config


def rolling_deceleration(path):
    real_file(path)
    values = yaml.safe_load(path.read_text())
    physics = values.get('ball_physics') if isinstance(values, dict) else None
    value = physics.get('rolling_deceleration') if isinstance(physics, dict) else None
    if type(value) not in (float, int) or not .05 <= value <= 3.0 or len(physics) != 1:
        raise RuntimeError(f'{path}: ball_physics.rolling_deceleration must be 0.05–3.0 m/s²')
    return value


def check_ball_physics(path, config, vision, motion_path=None):
    old = 'strategy.team_play.pass_rollout_deceleration'
    if old in config or 'pass_rollout_deceleration' in config.get('strategy', {}).get('team_play', {}):
        raise RuntimeError(f'Remove {old} from Brain config; use {path}')
    if 'friction' in vision.get('ball_tracking', {}):
        raise RuntimeError(f'Remove ball_tracking.friction from vision config; use {path}')
    value = rolling_deceleration(path)
    if motion_path is not None and rolling_deceleration(motion_path) != value:
        raise RuntimeError('Brain and motion have different ball_physics.yaml values; rebuild and redeploy motion')
    return value


def check_tree(path, seen=None):
    seen = set() if seen is None else seen
    path = path.resolve()
    if path in seen:
        return
    seen.add(path)
    real_file(path)
    tree = ET.parse(path)
    for include in tree.findall('./include'):
        check_tree(path.parent / include.attrib['path'], seen)


def launch_options(arguments):
    """Check the assignments before the launcher stops the current demo."""
    allowed = {'motion_backend', 'start_motion', 'motion_config', 'tree', 'pos', 'role', 'sim',
               'disable_log', 'disable_com', 'vision_config_path', 'gc_ip', 'show_det', 'save_data', 'camera_transport'}
    options = {}
    for argument in arguments:
        key, separator, value = argument.partition(':=')
        if not separator or key not in allowed:
            raise RuntimeError(f'Unknown launch argument: {argument}')
        if not value:
            raise RuntimeError(f'Empty launch argument: {key}. Omit it to use the default.')
        if key == 'camera_transport' and value not in ('tcp', 'topic'):
            raise RuntimeError('camera_transport must be tcp or topic')
        if key in ('show_det', 'save_data') and value.lower() not in ('true', 'false', 'yes', 'no', 'on', 'off', '1', '0'):
            raise RuntimeError(f'{key} must be true or false')
        # Brain's launch file accepts a narrower set of true values than vision.
        if key in ('sim', 'start_motion', 'disable_log', 'disable_com') and value not in (
                'true', 'True', '1', 'false', 'False', '0'):
            raise RuntimeError(f'{key} must be true or false')
        options[key] = value
    return options


def motion_backend(config, options, *, auto_custom):
    backend = options.get('motion_backend') or config.get('motion', {}).get('backend', 'bhuman')
    if backend not in ('bhuman', 'booster'):
        raise RuntimeError('motion.backend must be bhuman or booster')
    if backend == 'bhuman' and auto_custom and options.get('start_motion', 'false').lower() in ('true', '1'):
        raise RuntimeError('Automatic Custom takeover requires the independent motion service. '
                           'For start_motion:=true debugging, pass --no-custom.')
    return backend


def main(arguments, *, auto_custom=False):
    options = launch_options(arguments)
    from ament_index_python.packages import get_package_prefix, get_package_share_directory

    root = Path(__file__).resolve().parents[1]
    share = Path(get_package_share_directory('brain'))
    if not Path(get_package_prefix('brain')).resolve().is_relative_to((root / 'install').resolve()):
        raise RuntimeError('brain resolved to another workspace; build/source this checkout first')
    real_file(share / 'launch/demo.launch.py')
    config = load_configs(share / 'config', ('config.yaml', 'config_local.yaml'), ros=True)
    try:
        gc_ip = IPv4Address(str(options.get('gc_ip', config.get('game_control_ip', ''))))
    except ValueError as error:
        raise RuntimeError('Set game_control_ip in brain config or pass gc_ip:=ADDRESS with a valid IPv4 address') from error
    backend = motion_backend(config, options, auto_custom=auto_custom)
    if backend == 'bhuman' and options.get('sim', 'false').lower() in ('true', '1'):
        raise RuntimeError('BHuman hardware backend requires real time, not sim:=true')
    tree = options.get('tree', 'game.xml')
    if not tree.endswith('.xml'):
        tree += '.xml'
    check_tree(share / 'behavior_trees' / tree)
    vision_dir = Path(options.get('vision_config_path') or Path(get_package_share_directory('vision')) / 'config').resolve()
    vision = load_configs(vision_dir, ('vision.yaml', 'vision_local.yaml'))
    physics = Path(get_package_share_directory('robocup_common')) / 'config/ball_physics.yaml'
    external = backend == 'bhuman' and options.get('start_motion', 'false').lower() not in ('true', '1')
    motion_physics = (Path(get_package_share_directory('bhuman_motion')) / 'config/ball_physics.yaml'
                      if external else None)
    deceleration = check_ball_physics(physics, config, vision, motion_physics)
    source_physics = root / 'src/robocup_common/config/ball_physics.yaml'
    if source_physics.exists() and rolling_deceleration(source_physics) != deceleration:
        raise RuntimeError('Installed ball_physics.yaml differs from source; rebuild and redeploy motion')
    camera = vision.get('camera', {})
    transport = options.get('camera_transport', camera.get('transport', 'topic'))
    if transport not in ('topic', 'tcp'):
        raise RuntimeError(f'{vision_dir}: camera.transport must be tcp or topic')
    pose_source = camera.get('pose_source', 'head_pose_stamped')
    if pose_source not in ('bhuman', 'head_pose_stamped'):
        raise RuntimeError('camera.pose_source must be bhuman or head_pose_stamped')
    if pose_source == 'bhuman' and backend != 'bhuman':
        raise RuntimeError('Factory backend requires camera.pose_source: head_pose_stamped')
    for section in ('detection_model', 'segmentation_model'):
        if section == 'segmentation_model' and not vision.get(section, {}).get('enabled', False):
            continue
        path = Path(vision[section]['model_path'])
        real_file(path if path.is_absolute() else root / path)
    for package, executable in [('brain', 'brain_node'), ('vision', 'vision_node'),
                                ('game_controller', 'game_controller_node')]:
        binary = Path(get_package_prefix(package)) / 'lib' / package / executable
        real_file(binary)
        result = subprocess.run(['ldd', str(binary)], text=True, capture_output=True)
        if result.returncode or 'not found' in result.stdout:
            raise RuntimeError(f'Dynamic dependencies failed: {binary}\n{result.stdout}{result.stderr}')
    if backend == 'bhuman':
        if external:
            if options.get('motion_config'):
                raise RuntimeError('External service uses its deployed config; edit k1.yaml and redeploy, not motion_config:=')
            subprocess.run([sys.executable, str(root / 'scripts/motion_service.py'), 'check'], check=True)
        prefix = Path(get_package_prefix('bhuman_motion'))
        runner = prefix / 'lib/bhuman_motion/bhuman_motion_runner'
        config_path = Path(options.get('motion_config') or prefix / 'share/bhuman_motion/config/k1.yaml').resolve()
        motion_config = mapping(yaml.safe_load(config_path.read_text()), config_path, 'the document')
        timing = mapping(motion_config.get('timing', {}), config_path, 'timing')
        if 'ball_friction' in timing:
            raise RuntimeError(f'Remove timing.ball_friction from motion config; use {physics}')
        if float(vision.get('ball_tracking', {}).get('max_observation_age', 1.0)) > float(
                timing.get('ball_seen_timeout', 1.0)):
            raise RuntimeError('ball_tracking.max_observation_age exceeds motion ball_seen_timeout')
        subprocess.run([str(runner), '--check', '--config', str(config_path),
                        '--ball-physics', str(motion_physics if external else physics),
                        '--models', str(prefix / 'share/bhuman_motion/models')], check=True)
    profile = os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE')
    if profile:
        real_file(Path(profile))
        ET.parse(profile)
    print(f'Preflight OK: backend={backend}, tree={tree}, rolling_deceleration={deceleration} m/s², '
          f'ROS_DOMAIN_ID={os.environ.get("ROS_DOMAIN_ID", "0")}')
    game = config.get('game', {})
    role = options.get('role', game.get('player_role', 'unset'))
    print(f'Player: team_id={game.get("team_id", "unset")}, player_id={game.get("player_id", "unset")}, '
          f'role={role}, GameController={gc_ip}, camera={transport}')
    print('Files/models/libraries checked. Camera, RPC availability and physical motion are not exercised.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--auto-custom', action='store_true', help='Check automatic takeover compatibility')
    parser.add_argument('assignments', nargs='*', metavar='KEY:=VALUE')
    args = parser.parse_args()
    try:
        main(args.assignments, auto_custom=args.auto_custom)
    except (RuntimeError, OSError, ValueError, KeyError, yaml.YAMLError, ET.ParseError, subprocess.CalledProcessError) as error:
        print(f'preflight: {error}', file=sys.stderr)
        sys.exit(1)
