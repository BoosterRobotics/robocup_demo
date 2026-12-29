# coding: utf8

import os
import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, ExecuteProcess, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory, get_package_prefix


def handle_configuration(context, *args, **kwargs):
    vision_config_dir = context.perform_substitution(LaunchConfiguration('vision_config_path')).strip()
    default_vision_dir = os.path.join(get_package_share_directory('vision'), 'config')

    user_main_file = os.path.join(vision_config_dir, 'vision.yaml')
    reason = ""
    if not vision_config_dir:
        reason = "empty vision_config_path"
    elif not os.path.isdir(vision_config_dir):
        reason = f"directory '{vision_config_dir}' not found"
    elif not os.path.isfile(user_main_file):
        reason = f"'{user_main_file}' missing"

    if reason:
        print(f"[brain launch] {reason}, fallback to '{default_vision_dir}'")
        vision_config_dir = default_vision_dir

    vision_config_file = os.path.join(vision_config_dir, 'vision.yaml')
    vision_config_local_file = os.path.join(vision_config_dir, 'vision_local.yaml')
    if not os.path.isfile(vision_config_local_file):
        print(f"[brain launch] optional local override '{vision_config_local_file}' not present")

    config_path = os.path.join(os.path.dirname(__file__), '../config')
    config_file = os.path.join(config_path, 'config.yaml')
    config_local_file = os.path.join(config_path, 'config_local.yaml')

    behavior_trees_dir = os.path.join(os.path.dirname(__file__), '../behavior_trees')

    def make_tree_path(name):
        if not name.endswith('.xml'):
            name += '.xml'
        return os.path.join(behavior_trees_dir, name)

    tree = context.perform_substitution(LaunchConfiguration('tree'))
    tree_path = make_tree_path(tree)

    # Launch arguments override the YAML files for this run only.
    config = {
        "tree_file_path": tree_path,
        "vision_config_path": vision_config_file,
        "vision_config_local_path": vision_config_local_file,
    }

    # Empty arguments preserve the configured values.
    start_pos = context.perform_substitution(LaunchConfiguration('pos'))
    if start_pos:
        config['game.player_start_pos'] = start_pos
    role = context.perform_substitution(LaunchConfiguration('role'))
    if role:
        config['game.player_role'] = role
    gc_ip = context.perform_substitution(LaunchConfiguration('gc_ip'))
    if gc_ip:
        config['game_control_ip'] = gc_ip

    sim = context.perform_substitution(LaunchConfiguration('sim'))
    if sim in ['true', 'True', '1']:
        config['use_sim_time'] = True

    disableLog = context.perform_substitution(LaunchConfiguration('disable_log'))
    if disableLog in ['true', 'True', '1']:
        config['rerunLog.enable_file'] = False
        config['rerunLog.enable_tcp'] = False

    disableCom = context.perform_substitution(LaunchConfiguration('disable_com'))
    if disableCom in ['true', 'True', '1']:
        config['enable_com'] = False

    backend = "bhuman"
    parameter_files = []
    for path in (config_file, config_local_file):
        if os.path.isfile(path):
            parameter_files.append(path)
            with open(path, encoding="utf-8") as stream:
                parameters = (yaml.safe_load(stream) or {}).get("brain_node", {}).get("ros__parameters", {})
            backend = parameters.get("motion", {}).get("backend", parameters.get("motion.backend", backend))
    override = context.perform_substitution(LaunchConfiguration('motion_backend'))
    if override:
        backend = override
    if backend not in ("booster", "bhuman"):
        raise ValueError("motion_backend must be booster or bhuman")
    if backend == "bhuman" and sim in ['true', 'True', '1']:
        raise ValueError("BHuman SDK runner requires real time; use its offline checks for testing")
    config['motion.backend'] = backend
    brain_node = Node(package='brain', executable='brain_node', output='screen', emulate_tty=True,
                      parameters=parameter_files + [config])
    actions = []
    start_motion = context.perform_substitution(LaunchConfiguration('start_motion')) in ['true', 'True', '1']
    if backend == "bhuman" and start_motion:
        share = get_package_share_directory('bhuman_motion')
        prefix = get_package_prefix('bhuman_motion')
        motion_config = context.perform_substitution(LaunchConfiguration('motion_config'))
        command = [os.path.join(prefix, 'lib', 'bhuman_motion', 'bhuman_motion_runner'),
                   '--config', motion_config or os.path.join(share, 'config', 'k1.yaml'),
                   '--ball-physics', os.path.join(get_package_share_directory('robocup_common'), 'config', 'ball_physics.yaml'),
                   '--models', os.path.join(share, 'models'), '--actuate']
        if 'ROS_DOMAIN_ID' in os.environ:
            command += ['--domain', os.environ['ROS_DOMAIN_ID']]
        motion = ExecuteProcess(cmd=command, output='screen')
        actions.extend([
            RegisterEventHandler(OnProcessExit(target_action=motion, on_exit=[
                EmitEvent(event=Shutdown(reason='BHuman motion runner exited'))])),
            RegisterEventHandler(OnProcessExit(target_action=brain_node, on_exit=[
                EmitEvent(event=Shutdown(reason='brain exited; stop motion runner'))])),
            motion,
        ])
    actions.append(brain_node)
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gc_ip', default_value='', description='Override GameController return address'),
        DeclareLaunchArgument('motion_backend', default_value='',
                              description='Override motion.backend: bhuman or booster'),
        DeclareLaunchArgument('start_motion', default_value='false',
                              description='Debug only: spawn a runner instead of attaching to the deployed service'),
        DeclareLaunchArgument('motion_config', default_value='',
                              description='Optional absolute path to BHuman K1 runtime YAML'),
        DeclareLaunchArgument(
            'vision_config_path',
            default_value=os.path.join(get_package_share_directory('vision'), 'config'),
            description='Directory containing vision.yaml / vision_local.yaml'
        ),
        # Declare new launch arguments here and handle them in handle_configuration.
        DeclareLaunchArgument(
            'tree',
            default_value='game.xml',
            description='File name in src/brain/behavior_trees (the .xml extension is optional)'
        ),
        DeclareLaunchArgument(
            'pos',
            default_value='',
            description='Override game.player_start_pos, e.g. pos:=left'
        ),
        DeclareLaunchArgument(
            'role',
            default_value='',
            description='Override game.player_role, e.g. role:=striker'
        ),
        DeclareLaunchArgument(
            'sim',
            default_value='false',
            description='Use the ROS simulation clock'
        ),
        DeclareLaunchArgument(
            'disable_log',
            default_value='false',
            description='Disable both file and TCP logging'
        ),
        DeclareLaunchArgument(
            'disable_com',
            default_value='false',
            description='Disable team communication'
        ),
        OpaqueFunction(function=handle_configuration)
    ])
