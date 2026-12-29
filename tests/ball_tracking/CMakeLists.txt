cmake_minimum_required(VERSION 3.16)
project(ball_tracking_checks LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
get_filename_component(DEMO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(GTest REQUIRED)
find_package(tf2 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters segmentation search visualization)
include_directories(${DEMO}/src/vision/include ${OpenCV_INCLUDE_DIRS} ${PCL_INCLUDE_DIRS})
add_definitions(${PCL_DEFINITIONS})
add_executable(test_ball_pose
 ${DEMO}/src/vision/test/pose_estimator/test_ball_pose_estimator.cpp
 ${DEMO}/src/vision/test/pose_estimator/test_kinematic_projection.cpp
 ${DEMO}/src/vision/src/pose_estimator/pose_estimator.cpp
 ${DEMO}/src/vision/src/base/pose.cpp ${DEMO}/src/vision/src/base/intrin.cpp
 ${DEMO}/src/vision/src/base/pointcloud_process.cpp)
target_include_directories(test_ball_pose PRIVATE
  "${DEMO}/src/bhuman_motion/include" "${DEMO}/src/robocup_common/include")
if(TARGET bhuman_motion_core)
  target_link_libraries(test_ball_pose bhuman_motion_core)
else()
  target_sources(test_ball_pose PRIVATE
    "${DEMO}/src/bhuman_motion/src/core.cpp" "${DEMO}/src/bhuman_motion/src/config.cpp"
    "${DEMO}/src/bhuman_motion/src/fall_recovery.cpp"
    "${DEMO}/src/bhuman_motion/src/get_up_motion.cpp" "${DEMO}/src/bhuman_motion/src/penalty_reentry.cpp")
endif()
ament_target_dependencies(test_ball_pose geometry_msgs tf2)
target_link_libraries(test_ball_pose Eigen3::Eigen yaml-cpp ${OpenCV_LIBS} ${PCL_LIBRARIES} GTest::gtest_main)
enable_testing()
add_test(NAME ball_pose COMMAND test_ball_pose)
set_tests_properties(ball_pose PROPERTIES LABELS "vision;motion;ros" TIMEOUT 60)
if(NOT TARGET test_ball_state_estimator)
  add_executable(test_ball_state
    "${DEMO}/src/brain/test/test_ball_state_estimator.cpp" "${DEMO}/src/brain/src/ball_state_estimator.cpp")
  target_include_directories(test_ball_state PRIVATE
    "${DEMO}/src/brain/include" "${DEMO}/src/robocup_common/include")
  target_link_libraries(test_ball_state PRIVATE Eigen3::Eigen)
  add_test(NAME ball_state COMMAND test_ball_state)
endif()
add_executable(test_stamped_pose ${DEMO}/src/vision/test/test_stamped_pose.cpp
 ${DEMO}/src/vision/src/base/pose.cpp ${DEMO}/src/vision/src/base/data_syncer.cpp)
ament_target_dependencies(test_stamped_pose geometry_msgs tf2)
target_include_directories(test_stamped_pose PRIVATE "${DEMO}/src/robocup_common/include")
target_link_libraries(test_stamped_pose yaml-cpp ${OpenCV_LIBS} GTest::gtest_main)
add_test(NAME stamped_pose COMMAND test_stamped_pose)
set_tests_properties(stamped_pose PROPERTIES LABELS "vision;ros" TIMEOUT 60)
