"""One supervised strategy launch with separate node logs."""
from datetime import datetime
import os
from pathlib import Path
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit, OnProcessIO, OnProcessStart
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


BRAIN_ARGS = {
    'motion_backend': '', 'start_motion': 'false', 'motion_config': '',
    'tree': 'game.xml', 'pos': '', 'role': '', 'sim': 'false',
    'disable_log': 'false', 'disable_com': 'false',
}


class NodeLogs:
    """Copy raw process output without parsing console prefixes or UTF-8 chunks."""

    FILES = {
        'vision_node': 'vision.log',
        'brain_node': 'brain.log',
        'game_controller_node': 'game_controller.log',
    }

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        header = f'\n--- RoboCup start {datetime.now().astimezone().isoformat(timespec="seconds")} ---\n'
        for filename in self.FILES.values():
            with (self.directory / filename).open('ab') as stream:
                stream.write(header.encode('utf-8'))

    def path_for(self, event):
        # ROS launch adds a process counter, e.g. brain_node-3. This is the
        # process identity supplied by launch, not a prefix printed by the node.
        name, separator, counter = event.process_name.rpartition('-')
        if not separator or not counter.isdigit():
            name = event.process_name
        filename = self.FILES.get(name)
        return self.directory / filename if filename else None

    def append(self, event, data):
        path = self.path_for(event)
        if path:
            with path.open('ab') as stream:
                stream.write(data)

    def output(self, event):
        self.append(event, event.text)

    def started(self, event, _context):
        self.append(event, f'[launch] {event.process_name} started, pid={event.pid}\n'.encode())

    def exited(self, event, _context):
        self.append(event, f'\n[launch] {event.process_name} exited, code={event.returncode}\n'.encode())


def node_log_handlers(directory):
    logs = NodeLogs(directory)
    return [
        RegisterEventHandler(OnProcessStart(on_start=logs.started)),
        RegisterEventHandler(OnProcessIO(on_stdout=logs.output, on_stderr=logs.output)),
        RegisterEventHandler(OnProcessExit(on_exit=logs.exited)),
    ]


def configure(context):
    brain_share = Path(get_package_share_directory('brain'))
    vision_share = Path(get_package_share_directory('vision'))
    values = {key: LaunchConfiguration(key).perform(context) for key in BRAIN_ARGS}
    vision_config = LaunchConfiguration('vision_config_path').perform(context) or str(vision_share / 'config')
    gc_ip = LaunchConfiguration('gc_ip').perform(context)
    if not gc_ip:
        for name in ('config.yaml', 'config_local.yaml'):
            path = brain_share / 'config' / name
            if path.is_file():
                data = (yaml.safe_load(path.read_text()) or {}).get('brain_node', {}).get('ros__parameters', {})
                gc_ip = data.get('game_control_ip', gc_ip)
    if not gc_ip:
        raise ValueError('Set game_control_ip in brain config, or pass gc_ip:=ADDRESS')
    values.update(vision_config_path=vision_config, gc_ip=gc_ip)
    vision = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(vision_share / 'launch/launch.py')),
        launch_arguments={
            'vision_config_path': vision_config,
            'show_det': LaunchConfiguration('show_det').perform(context),
            'save_data': LaunchConfiguration('save_data').perform(context),
            'camera_transport': LaunchConfiguration('camera_transport').perform(context),
        }.items())
    brain = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(brain_share / 'launch/launch.py')),
        launch_arguments=values.items())
    controller = Node(
        package='game_controller', executable='game_controller_node', name='game_controller', output='screen',
        emulate_tty=True,
        parameters=[{'port': 3838, 'enable_ip_white_list': True, 'ip_white_list': [gc_ip]}])
    shutdown = RegisterEventHandler(OnProcessExit(on_exit=[
        EmitEvent(event=Shutdown(reason='A RoboCup process exited; stopping this launch group'))]))
    # Register before starting any included nodes; retain normal launch output
    # for demo.log/background or the foreground terminal as well.
    return [*node_log_handlers(os.environ.get('ROBOCUP_ROOT', os.getcwd())),
            shutdown, vision, controller, brain]


def generate_launch_description():
    declarations = [DeclareLaunchArgument(key, default_value=value) for key, value in BRAIN_ARGS.items()]
    declarations += [
        DeclareLaunchArgument('vision_config_path', default_value=''),
        DeclareLaunchArgument('gc_ip', default_value='', description='One address for receiver whitelist and brain return packets'),
        DeclareLaunchArgument('show_det', default_value='false'),
        DeclareLaunchArgument('save_data', default_value='false'),
        DeclareLaunchArgument('camera_transport', default_value='', description='tcp or topic; must match X5 service'),
    ]
    return LaunchDescription(declarations + [OpaqueFunction(function=configure)])
