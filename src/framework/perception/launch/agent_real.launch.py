from ipaddress import IPv4Address
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, OpaqueFunction
from launch.conditions import UnlessCondition, IfCondition
from launch.substitutions import LaunchConfiguration, EnvironmentVariable, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from localization.field_dimensions import DEFAULT_FIELD_TYPE, FIELD_PRESETS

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


def _reference_vision_node(context):
    field_type = LaunchConfiguration("field_type").perform(context)
    return [Node(
        package="k1_reference_vision", executable="vision_node", name="reference_vision",
        output="screen",
        arguments=[
            PathJoinSubstitution([FindPackageShare("k1_reference_vision"), "config", "vision.yaml"]),
            LaunchConfiguration("camera_compensation_file"),
        ],
        parameters=[{
            "circle_radius_m": FIELD_PRESETS[field_type].circle_radius,
            "k1_config_path": ParameterValue(LaunchConfiguration("k1_config_path"), value_type=str),
            "jersey_team_id": ParameterValue(LaunchConfiguration("jersey_team_id"), value_type=int),
            "camera_transport": ParameterValue(LaunchConfiguration("camera_transport"), value_type=str),
            "show_det": LaunchConfiguration("show_det"),
            "show_distance": LaunchConfiguration("show_distance"),
            "show_seg": LaunchConfiguration("show_seg"),
            "save_data": LaunchConfiguration("save_data"),
            "detection_model_path": PathJoinSubstitution([FindPackageShare("vision"), "models", "best_digua_1223_10.3.engine"]),
        }],
    )]


def generate_launch_description():
    # Keep the existing K1 deployment default. A venue override must still name one IPv4 source.
    controller = str(IPv4Address(os.environ.get("SOCCER_GAME_CONTROLLER_IP", "192.168.30.131")))
    namespace = DeclareLaunchArgument(
        "namespace",
        default_value="",
        description="Node namespace",
    )
    device = DeclareLaunchArgument(
        "device",
        default_value="cuda",
        description="Vision inference device: auto, cuda or cpu",
    )
    object_detection_fps = DeclareLaunchArgument(
        "object_detection_fps",
        default_value="0",
        description="Maximum object detection rate in Hz (integer, 0 for unlimited)",
    )
    fieldline_detection_fps = DeclareLaunchArgument(
        "fieldline_detection_fps",
        default_value="0",
        description="Maximum line segmentation rate in Hz (integer, 0 for unlimited)",
    )
    max_pose_time_diff = DeclareLaunchArgument(
        "max_pose_time_diff",
        default_value="0.05",
        description="Maximum image-to-pose time difference in seconds",
    )
    disable_game_controller = DeclareLaunchArgument(
        "disable_game_controller",
        default_value="false",
        description="Disable the game_controller node",
    )

    motion_backend = DeclareLaunchArgument(
        "motion_backend",
        default_value=EnvironmentVariable("SOCCER_MOTION_BACKEND", default_value="bhuman"),
        choices=["booster", "bhuman"],
        description="Localization odometry source. Must match the Agent motion_backend (bhuman on K1 only)",
    )

    reference_vision = PythonExpression(["'", LaunchConfiguration("motion_backend"), "' == 'bhuman'"])

    return LaunchDescription(
        [
            namespace,
            device,
            object_detection_fps,
            fieldline_detection_fps,
            max_pose_time_diff,
            disable_game_controller,
            motion_backend,
            DeclareLaunchArgument("field_type", default_value=DEFAULT_FIELD_TYPE, choices=list(FIELD_PRESETS),
                                  description="Pitch preset for the robot"),
            DeclareLaunchArgument("jersey_team_id", default_value="0",
                                  description="GameController team number (0 for color detection only)"),
            DeclareLaunchArgument("k1_config_path", default_value=PathJoinSubstitution(
                [FindPackageShare("k1_reference_vision"), "config", "k1.yaml"])),
            DeclareLaunchArgument("vision_only", default_value="false", choices=["true", "false"]),
            DeclareLaunchArgument("show_det", default_value="false", choices=["true", "false"]),
            DeclareLaunchArgument("show_distance", default_value="true", choices=["true", "false"]),
            DeclareLaunchArgument("show_seg", default_value="false", choices=["true", "false"]),
            DeclareLaunchArgument("save_data", default_value="false", choices=["true", "false"]),
            DeclareLaunchArgument("camera_transport", default_value="", choices=["", "tcp", "topic"]),
            DeclareLaunchArgument("camera_compensation_file", default_value=""),
            GroupAction(
                [
                    Node(
                        package="game_controller",
                        executable="game_controller_node",
                        name="game_controller",
                        output="screen",
                        parameters=[
                            {
                                "use_sim_time": False,
                                "port": 3838,
                                "enable_ip_white_list": True,
                                "ip_white_list": [controller],
                            }
                        ],
                        condition=UnlessCondition(LaunchConfiguration("disable_game_controller")),
                    ),
                    PushRosNamespace(LaunchConfiguration("namespace")),
                    OpaqueFunction(function=_reference_vision_node, condition=IfCondition(reference_vision)),
                    Node(
                        package="vision", executable="reference_vision_bridge", name="reference_vision_bridge",
                        output="screen", condition=IfCondition(reference_vision),
                    ),
                    Node(
                        package="vision",
                        executable="vision_node",
                        condition=UnlessCondition(reference_vision),
                        name="vision",
                        output="screen",
                        parameters=[
                            {
                                "use_sim_time": False,
                                "mode": "real",
                                "device": LaunchConfiguration("device"),
                                "object_detection_fps": LaunchConfiguration("object_detection_fps"),
                                "fieldline_detection_fps": LaunchConfiguration("fieldline_detection_fps"),
                                "max_pose_time_diff": LaunchConfiguration("max_pose_time_diff"),
                            }
                        ],
                        additional_env=_PERCEPTION_ENV,
                    ),
                    Node(
                        package="vision",
                        executable="obstacle_node",
                        condition=UnlessCondition(reference_vision),
                        name="obstacle",
                        output="screen",
                        parameters=[
                            {
                                "use_sim_time": False,
                                "mode": "real",
                            }
                        ],
                        additional_env=_PERCEPTION_ENV,
                    ),
                    Node(
                        package="localization",
                        executable="localization_node",
                        name="localization",
                        condition=UnlessCondition(LaunchConfiguration("vision_only")),
                        output="screen",
                        parameters=[
                            {
                                "sim_detection": False,
                                "use_sim_time": False,
                                "field_type": LaunchConfiguration("field_type"),
                                "motion_backend": LaunchConfiguration("motion_backend"),
                            }
                        ],
                    ),
                ]
            ),
        ]
    )
