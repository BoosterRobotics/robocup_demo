"""Launch the standalone GameController receiver with one allowed sender."""

from ipaddress import IPv4Address

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def configure(context):
    gc_ip = str(IPv4Address(LaunchConfiguration('gc_ip').perform(context)))
    port = int(LaunchConfiguration('port').perform(context))
    if not 1 <= port <= 65535:
        raise ValueError('GameController port must be between 1 and 65535')

    return [
        Node(
            package='game_controller',
            executable='game_controller_node',
            name='game_controller',
            output='screen',
            parameters=[{
                'port': port,
                'enable_ip_white_list': True,
                'ip_white_list': [gc_ip],
            }],
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'gc_ip', default_value='192.168.30.236',
            description='Accept broadcasts only from this GameController IPv4 address',
        ),
        DeclareLaunchArgument(
            'port', default_value='3838',
            description='UDP port for GameController broadcasts',
        ),
        OpaqueFunction(function=configure),
    ])
