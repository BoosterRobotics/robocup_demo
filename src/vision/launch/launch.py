import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def boolean_argument(context, name):
    # ROS would otherwise infer integers for 0/1 and strings for mixed case.
    value = LaunchConfiguration(name).perform(context).lower()
    if value in ('true', 'yes', 'on', '1'):
        return True
    if value in ('false', 'no', 'off', '0'):
        return False
    raise ValueError(f'{name} must be true or false')


def handle_configuration(context, *args, **kwargs):
    default_config_path = PathJoinSubstitution([FindPackageShare('vision'), 'config']).perform(context)

    user_cfg_dir = LaunchConfiguration('vision_config_path').perform(context)
    config_path = default_config_path
    if user_cfg_dir and user_cfg_dir.strip():
        cand = user_cfg_dir.rstrip('/')
        if os.path.exists(os.path.join(cand, 'vision.yaml')):
            config_path = cand
        else:
            print(f"[vision launch] warning: {cand}/vision.yaml not found, fallback to {default_config_path}")
    config_file = os.path.join(config_path, 'vision.yaml')
    config_local_file = os.path.join(config_path, 'vision_local.yaml')

    return [
        Node(
            package='vision',
            executable='vision_node',
            name='vision_node',
            output='screen',
            emulate_tty=True,
            arguments=[config_file, config_local_file],
            parameters=[{
                'offline_mode': boolean_argument(context, 'offline_mode'),
                'show_det': boolean_argument(context, 'show_det'),
                'show_seg': boolean_argument(context, 'show_seg'),
                'save_data': boolean_argument(context, 'save_data'),
                'save_depth': boolean_argument(context, 'save_depth'),
                'save_fps': int(LaunchConfiguration('save_fps').perform(context)),
                'detection_model_path': LaunchConfiguration('detection_model_path'),
                'segmentation_model_path': LaunchConfiguration('segmentation_model_path'),
                'camera_type': LaunchConfiguration('camera_type'),
                'camera_transport': LaunchConfiguration('camera_transport')
            }]
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'vision_config_path',
            default_value='',
            description='Optional directory containing vision.yaml & vision_local.yaml (empty => use package default)'
        ),
        DeclareLaunchArgument(
            "offline_mode",
            default_value='false',
            description="Enable offline replay from ROS topics"
        ),
        DeclareLaunchArgument(
            "show_det",
            default_value='false',
            description="Show object detections"
        ),
        DeclareLaunchArgument(
            "show_seg",
            default_value='false',
            description="Show field line overlay"
        ),
        DeclareLaunchArgument(
            "save_data",
            default_value='true',
            description="Record camera frames and poses"
        ),
        DeclareLaunchArgument(
            "save_depth",
            default_value='true',
            description="Request depth recording when available"
        ),
        DeclareLaunchArgument(
            "save_fps",
            default_value='2',
            description="Target recording rate in frames per second"
        ),
        DeclareLaunchArgument(
            'detection_model_path',
            default_value="",
            description="Override detection_model.model_path if supplied"
        ),
        DeclareLaunchArgument(
            'segmentation_model_path',
            default_value="",
            description="Override segmentation_model.model_path if supplied"
        ),
        DeclareLaunchArgument(
            'camera_type',
            default_value="",
            description="Override camera.type if supplied"
        ),
        DeclareLaunchArgument(
            'camera_transport', default_value='',
            description='Set camera.transport to tcp or topic to match the X5 service'
        ),
        OpaqueFunction(function=handle_configuration)
    ])
