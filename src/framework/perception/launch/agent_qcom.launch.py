from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.conditions import UnlessCondition
from launch.substitutions import LaunchConfiguration, EnvironmentVariable
from launch_ros.actions import Node, PushRosNamespace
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
        default_value=EnvironmentVariable("SOCCER_MOTION_BACKEND", default_value="booster"),
        choices=["booster", "bhuman"],
        description="Localization odometry source. Must match the Agent motion_backend (bhuman on K1 only)",
    )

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
                            }
                        ],
                        condition=UnlessCondition(LaunchConfiguration("disable_game_controller")),
                    ),
                    PushRosNamespace(LaunchConfiguration("namespace")),
                    Node(
                        package="vision",
                        executable="vision_node",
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
