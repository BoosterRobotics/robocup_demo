cmake_minimum_required(VERSION 3.16)
project(robocup_demo_tests LANGUAGES C CXX)

include(CTest)
option(ROBOCUP_TEST_WITH_ROS "Build CPU tests that require ROS Humble" OFF)
option(ROBOCUP_TEST_MOTION_LOOPBACK "Build and test the SDK runner on loopback" OFF)
option(ROBOCUP_TEST_VISION_LOOPBACK "Test the installed Orin vision node on loopback" OFF)
option(ROBOCUP_TEST_VISION_MODEL "Run the installed vision detector against an LFS test image" OFF)
get_filename_component(DEMO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(BRAIN "${DEMO_ROOT}/src/brain")
set(GAME_CONTROLLER "${DEMO_ROOT}/src/game_controller")
set(MOTION "${DEMO_ROOT}/src/bhuman_motion")
set(VISION "${DEMO_ROOT}/src/vision")
set(COMMON_INCLUDE "${DEMO_ROOT}/src/robocup_common/include")

find_package(Eigen3 REQUIRED)
find_package(GTest REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core calib3d dnn imgproc)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
find_package(yaml-cpp REQUIRED)

# Some existing checks use assert(). Keep them active even in Release builds.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-UNDEBUG)
endif()

function(robocup_test suite target)
  add_executable(${target} ${ARGN})
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_include_directories(${target} PRIVATE "${COMMON_INCLUDE}")
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS "${suite}" TIMEOUT 60)
endfunction()

function(robocup_python_test suite name file)
  add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}" "${file}" ${ARGN})
  set_tests_properties(${name} PROPERTIES
    LABELS "${suite}" WORKING_DIRECTORY "${DEMO_ROOT}" TIMEOUT 120)
endfunction()

robocup_test(strategy test_alignment_core
  "${BRAIN}/test/test_alignment_core.cpp" "${BRAIN}/src/field_pose_ukf.cpp")
robocup_test(strategy test_team_coordination "${BRAIN}/test/test_team_coordination.cpp")
robocup_test("strategy;replay" test_world_model "${BRAIN}/test/test_world_model.cpp")
target_include_directories(test_world_model PRIVATE "${BRAIN}/include")
robocup_test(strategy test_restart_release "${BRAIN}/test/test_restart_release.cpp")
target_include_directories(test_restart_release PRIVATE "${BRAIN}/include")
target_link_libraries(test_restart_release PRIVATE opencv_core)
robocup_test(strategy test_goal_kick "${BRAIN}/test/test_goal_kick.cpp")
robocup_test("strategy;replay" test_opening_arrival_replay "${BRAIN}/test/test_opening_arrival_replay.cpp")
robocup_test(strategy test_throw_in_screen "${BRAIN}/test/test_throw_in_screen.cpp")
robocup_test(strategy test_corner_cover "${BRAIN}/test/test_corner_cover.cpp")
foreach(target IN ITEMS test_corner_kick test_corner_clear test_corner_receive test_set_play_defense)
  robocup_test(strategy ${target} "${BRAIN}/test/${target}.cpp")
  target_include_directories(${target} PRIVATE "${BRAIN}/include")
endforeach()
robocup_test(strategy test_ball_state_estimator
  "${BRAIN}/test/test_ball_state_estimator.cpp" "${BRAIN}/src/ball_state_estimator.cpp")
robocup_test(strategy test_depth_obstacle_grid "${BRAIN}/test/test_depth_obstacle_grid.cpp")
robocup_test(strategy test_kick_geometry "${BRAIN}/test/test_kick_geometry.cpp")
robocup_test(strategy test_localization_attempt_gate "${BRAIN}/test/test_localization_attempt_gate.cpp")
robocup_test(strategy test_pass_search "${BRAIN}/test/test_pass_search.cpp")
target_include_directories(test_pass_search PRIVATE "${BRAIN}/include")
target_link_libraries(test_pass_search PRIVATE Threads::Threads)
robocup_test(strategy test_log_rate_limiter "${BRAIN}/test/test_log_rate_limiter.cpp")
robocup_test(strategy test_velocity_limits "${BRAIN}/test/test_velocity_limits.cpp")
foreach(target IN ITEMS test_alignment_core test_team_coordination test_goal_kick test_opening_arrival_replay test_throw_in_screen test_corner_cover test_ball_state_estimator
    test_depth_obstacle_grid test_kick_geometry test_localization_attempt_gate
    test_log_rate_limiter test_velocity_limits)
  target_include_directories(${target} PRIVATE "${BRAIN}/include")
endforeach()
target_link_libraries(test_alignment_core PRIVATE Eigen3::Eigen)
target_link_libraries(test_ball_state_estimator PRIVATE Eigen3::Eigen)
target_link_libraries(test_depth_obstacle_grid PRIVATE Eigen3::Eigen opencv_core)
target_link_libraries(test_log_rate_limiter PRIVATE Threads::Threads)

add_executable(test_play_ball_replay "${BRAIN}/test/test_play_ball_replay.cpp")
target_compile_features(test_play_ball_replay PRIVATE cxx_std_17)
target_include_directories(test_play_ball_replay PRIVATE "${BRAIN}/include" "${COMMON_INCLUDE}")
add_test(NAME test_play_ball_replay
  COMMAND test_play_ball_replay "${BRAIN}/test/play_ball_replay.expected")
set_tests_properties(test_play_ball_replay PROPERTIES LABELS "strategy;replay" TIMEOUT 60)

robocup_python_test(strategy brain_log_sampling "${BRAIN}/test/test_brain_log_sampling.py")
foreach(check IN ITEMS behavior_trees fall_recovery reentry_context visual_kick_exit)
  robocup_python_test(strategy "brain_${check}" "${BRAIN}/test/test_${check}.py")
endforeach()

robocup_test("strategy;protocol" game_controller_protocol_v20_test
  "${GAME_CONTROLLER}/test/protocol_v20_test.cpp")
target_include_directories(game_controller_protocol_v20_test PRIVATE "${GAME_CONTROLLER}/include")
robocup_test("strategy;protocol" game_controller_udp_test "${GAME_CONTROLLER}/test/udp_receiver_test.cpp")
target_include_directories(game_controller_udp_test PRIVATE "${GAME_CONTROLLER}/include")

# Use the motion package's existing CTest definitions in both the standalone
# and SDK configurations, so the build uses the same MotionCore on K1.
set(BHUMAN_MOTION_STANDALONE ON)
set(BHUMAN_MOTION_BUILD_RUNNER "${ROBOCUP_TEST_MOTION_LOOPBACK}")
add_subdirectory("${MOTION}" motion)

robocup_python_test(vision vision_logger_service "${VISION}/test/test_logger_service.py")
robocup_python_test(vision vision_calibration_launcher "${VISION}/test/test_calibration_launcher.py")
robocup_test(vision test_calibration_files "${VISION}/test/test_calibration_files.cpp")
target_link_libraries(test_calibration_files PRIVATE GTest::gtest_main yaml-cpp)
robocup_test(vision test_forward_pacing "${VISION}/test/test_forward_pacing.cpp")
robocup_test(vision test_tcp_camera
  "${VISION}/test/test_tcp_camera.cpp" "${VISION}/src/tcp_camera.cpp")
robocup_test(vision test_detection_pipeline "${VISION}/test/test_detection_pipeline.cpp")
robocup_test(vision test_vision_intrinsics
  "${VISION}/test/base/test_intrin.cpp" "${VISION}/src/base/intrin.cpp")
robocup_test("vision;strategy" test_field_lines
  "${VISION}/test/test_field_lines.cpp" "${VISION}/src/field_lines.cpp"
  "${VISION}/src/base/intrin.cpp" "${BRAIN}/src/field_pose_ukf.cpp")
target_include_directories(test_field_lines PRIVATE "${BRAIN}/include" "${VISION}/include")
target_link_libraries(test_field_lines PRIVATE GTest::gtest_main Eigen3::Eigen yaml-cpp opencv_calib3d opencv_imgproc)
robocup_test(vision test_vision_config "${VISION}/test/base/test_utils.cpp")
foreach(target IN ITEMS test_forward_pacing test_tcp_camera test_detection_pipeline
    test_vision_intrinsics test_vision_config)
  target_include_directories(${target} PRIVATE "${VISION}/include")
endforeach()
target_link_libraries(test_forward_pacing PRIVATE Threads::Threads)
target_link_libraries(test_tcp_camera PRIVATE Threads::Threads)
target_link_libraries(test_detection_pipeline PRIVATE Threads::Threads opencv_dnn opencv_imgproc)
target_link_libraries(test_vision_intrinsics PRIVATE GTest::gtest_main yaml-cpp opencv_calib3d)
target_link_libraries(test_vision_config PRIVATE GTest::gtest yaml-cpp opencv_core opencv_imgproc)

foreach(check IN ITEMS camera_transport check_repository deployment k1_motion launchers
    script_help start_custom stop_camera_bridge stop_nodes)
  robocup_python_test(scripts "scripts_${check}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_${check}.py")
endforeach()

if(ROBOCUP_TEST_WITH_ROS)
  find_package(ament_cmake REQUIRED)
  find_package(rclcpp REQUIRED)
  robocup_test("strategy;ros" test_motion_executor "${BRAIN}/test/test_motion_executor.cpp")
  target_include_directories(test_motion_executor PRIVATE "${BRAIN}/include")
  ament_target_dependencies(test_motion_executor rclcpp)
  set_tests_properties(test_motion_executor PROPERTIES
    ENVIRONMENT "ROS_LOCALHOST_ONLY=1;ROS_DOMAIN_ID=217;ROS_LOG_DIR=${CMAKE_CURRENT_BINARY_DIR}/ros_logs")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import launch_ros"
    RESULT_VARIABLE launch_ros_import)
  if(NOT launch_ros_import EQUAL 0)
    message(FATAL_ERROR "ROS launch Python modules are not available for ${Python3_EXECUTABLE}")
  endif()
  robocup_python_test("scripts;ros" scripts_node_logs "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_node_logs.py")
  add_subdirectory(ball_tracking)
endif()

if(ROBOCUP_TEST_MOTION_LOOPBACK)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "from brain.msg import Kick; from booster_interface.msg import LowState; from booster_msgs.msg import RpcReqMsg"
    RESULT_VARIABLE motion_messages_import)
  if(NOT motion_messages_import EQUAL 0)
    message(FATAL_ERROR "Source the workspace with the generated Brain and Booster ROS messages")
  endif()
  robocup_python_test("motion;loopback" motion_dds_wire
    "${MOTION}/test/test_dds_wire.py" "$<TARGET_FILE:dds_wire_probe>")
  set_tests_properties(motion_dds_wire PROPERTIES RUN_SERIAL ON)
  foreach(check IN ITEMS runtime recovery external_recovery heartbeat reentry pass_trace)
    robocup_python_test("motion;loopback" "motion_${check}_loopback"
      "${MOTION}/test/test_${check}_loopback.py" "$<TARGET_FILE:bhuman_motion_runner>"
      "${MOTION}/config/k1.yaml" "${MOTION}/models")
    set_tests_properties("motion_${check}_loopback" PROPERTIES RUN_SERIAL ON TIMEOUT 300)
  endforeach()
endif()

if(ROBOCUP_TEST_VISION_LOOPBACK)
  if(NOT EXISTS "${DEMO_ROOT}/install/vision/lib/vision/vision_node")
    message(FATAL_ERROR "Vision loopback requires a built Orin workspace with a split install")
  endif()
  robocup_python_test("vision;loopback" vision_tcp_intrinsics_loopback
    "${VISION}/test/test_tcp_intrinsics_loopback.py")
  set_tests_properties(vision_tcp_intrinsics_loopback PROPERTIES RUN_SERIAL ON)
endif()

if(ROBOCUP_TEST_VISION_MODEL)
  set(vision_detector_test "${DEMO_ROOT}/install/vision/lib/vision/test_yolov8")
  if(NOT EXISTS "${vision_detector_test}")
    message(FATAL_ERROR "Build and install vision with -DBUILD_TEST=ON to run the detector model test")
  endif()
  add_test(NAME vision_detector_model COMMAND "${vision_detector_test}"
    "${VISION}/config/vision.yaml" "${VISION}/test/imgs/detection/raw.jpg")
  set_tests_properties(vision_detector_model PROPERTIES LABELS "vision;model"
    WORKING_DIRECTORY "${DEMO_ROOT}" TIMEOUT 60)
endif()
