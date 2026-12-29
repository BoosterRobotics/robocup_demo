import os
import json
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.conditions import UnlessCondition, IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node, PushRosNamespace
from localization.field_dimensions import DEFAULT_FIELD_TYPE, FIELD_PRESETS

DEFAULT_MOTION_BACKEND = 'bhuman'
SIM_TEAM_MOTION_BACKENDS = {1: 'bhuman', 2: 'bhuman'}


def default_motion_backend():
    # Team and individual launches supply the team through different contracts.
    params = json.loads(os.environ.get('BOOSTER_AGENT_START_PARAMS', '{}'))
    if not isinstance(params, dict):
        raise ValueError('BOOSTER_AGENT_START_PARAMS must be a JSON object')
    team = int(os.environ['SOCCER_TEAM_ID']) if 'SOCCER_ROBOT_NAMES' in os.environ else params.get('team_id')
    return os.environ.get('SOCCER_MOTION_BACKEND',
                          SIM_TEAM_MOTION_BACKENDS.get(team, DEFAULT_MOTION_BACKEND))

_PERCEPTION_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VISION_ORT_THREADS": "1",
    "VISION_OPENCV_THREADS": "1",
    "OMP_WAIT_POLICY": "PASSIVE",
    "KMP_BLOCKTIME": "0",
}


def generate_launch_description():
    namespace = DeclareLaunchArgument(
        "namespace",
        default_value="",
        description="Node namespace",
    )
    device = DeclareLaunchArgument(
        "device",
        default_value="auto",
        description="Vision inference device: auto, cuda or cpu",
    )
    object_detection_fps = DeclareLaunchArgument(
        "object_detection_fps",
        default_value="8",
        description="Maximum object detection rate in Hz (integer, 0 for unlimited)",
    )
    fieldline_detection_fps = DeclareLaunchArgument(
        "fieldline_detection_fps",
        default_value="1",
        description="Maximum line segmentation rate in Hz (integer, 0 for unlimited)",
    )
    max_pose_time_diff = DeclareLaunchArgument(
        "max_pose_time_diff",
        default_value="0.05",
        description="Maximum image-to-pose time difference in seconds",
    )
    sim_detection = DeclareLaunchArgument(
        "sim_detection",
        default_value="true",
        description="Use simulated ground-truth detections",
    )

    namespaces = (os.environ['SOCCER_ROBOT_NAMES'].split(',') if 'SOCCER_ROBOT_NAMES' in os.environ
                  else [LaunchConfiguration('namespace')])
    return LaunchDescription(
        [
            namespace,
            device,
            object_detection_fps,
            fieldline_detection_fps,
            max_pose_time_diff,
            sim_detection,
            DeclareLaunchArgument("field_type", default_value=DEFAULT_FIELD_TYPE, choices=list(FIELD_PRESETS),
                                  description="Initial pitch until /soccer/field_info is received"),
            DeclareLaunchArgument('sim_ground_truth', default_value='true',
                                  description='Use the referee physical robot pose for localization'),
            DeclareLaunchArgument('motion_backend', default_value=default_motion_backend(), choices=['bhuman', 'booster']),
            DeclareLaunchArgument('bhuman_sim_prefix', default_value=os.environ.get(
                'SOCCER_BHUMAN_SIM_PREFIX', '/opt/soccer-python/current/install_motion_sim')),
            *[player_nodes(name) for name in namespaces],
        ]
    )


def player_nodes(robot_namespace):
    return GroupAction(
        [
            PushRosNamespace(robot_namespace),
            Node(
                package='bhuman_sim', executable='bhuman_sim_runner',
                name='bhuman_sim_motion', output='screen',
                condition=IfCondition(PythonExpression(["'", LaunchConfiguration('motion_backend'), "' == 'bhuman'"])),
                parameters=[{
                    'use_sim_time': True,
                    'core_library': [LaunchConfiguration('bhuman_sim_prefix'), '/lib/libbhuman_motion_sim.so'],
                    'config_file': [LaunchConfiguration('bhuman_sim_prefix'), '/share/bhuman_motion/config/k1.yaml'],
                    'model_dir': [LaunchConfiguration('bhuman_sim_prefix'), '/share/bhuman_motion/models'],
                }],
            ),
            Node(
                package="vision",
                executable="vision_node",
                name="vision",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": True,
                        "mode": "sim",
                        "device": LaunchConfiguration("device"),
                        "object_detection_fps": LaunchConfiguration("object_detection_fps"),
                        "fieldline_detection_fps": LaunchConfiguration("fieldline_detection_fps"),
                        "max_pose_time_diff": LaunchConfiguration("max_pose_time_diff"),
                    }
                ],
                additional_env=_PERCEPTION_ENV,
                condition=UnlessCondition(LaunchConfiguration("sim_detection")),
            ),
            Node(
                package="vision",
                executable="obstacle_node",
                name="obstacle",
                output="screen",
                condition=IfCondition(PythonExpression(["'", LaunchConfiguration('motion_backend'), "' == 'booster'"])),
                parameters=[{"use_sim_time": True, "mode": "sim"}],
                additional_env=_PERCEPTION_ENV,
            ),
            Node(
                package="localization",
                executable="localization_node",
                name="localization",
                output="screen",
                parameters=[
                    {
                        "motion_backend": LaunchConfiguration("motion_backend"),
                        "sim_detection": LaunchConfiguration("sim_detection"),
                        "sim_ground_truth": LaunchConfiguration("sim_ground_truth"),
                        "field_type": LaunchConfiguration("field_type"),
                        "use_sim_time": True,
                    }
                ],
            ),
        ]
    )
