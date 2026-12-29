"""Launch the standalone GameController UDP receiver."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    receiver = Node(
        package="game_controller",
        executable="game_controller_node",
        name="game_controller",
        output="screen",
        parameters=[
            {
                "port": 3838,
                # The receiver ignores this list unless source filtering is enabled.
                "enable_ip_white_list": False,
                "ip_white_list": ["127.0.0.1"],
            }
        ],
    )
    return LaunchDescription([receiver])
