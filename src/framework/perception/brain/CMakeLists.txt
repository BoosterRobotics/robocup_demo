cmake_minimum_required(VERSION 3.8)
project(brain)
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
ament_python_install_package(reference_perception PACKAGE_DIR reference_perception)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
add_library(soccer_reference_perception SHARED
  reference/src/ball_state_estimator.cpp
  reference/src/field_pose_ukf.cpp
  reference/src/python_bridge.cpp)
target_compile_features(soccer_reference_perception PRIVATE cxx_std_17)
target_include_directories(soccer_reference_perception PRIVATE reference/include)
target_link_libraries(soccer_reference_perception PRIVATE Eigen3::Eigen)
install(TARGETS soccer_reference_perception LIBRARY DESTINATION lib)
install(DIRECTORY reference/config DESTINATION share/${PROJECT_NAME}/reference)
install(FILES reference/LICENSE reference/LICENSE.bhuman reference/UPSTREAM.json
  DESTINATION share/${PROJECT_NAME}/reference)
rosidl_generate_interfaces(${PROJECT_NAME} "msg/Kick.msg" DEPENDENCIES std_msgs)
ament_export_dependencies(rosidl_default_runtime)
# Strategy modules are bundled with the Demo's Python source. This ROS
# package builds perception filters and messages, never a strategy library.
install(FILES strategy/LICENSE strategy/LICENSE.bhuman DESTINATION share/${PROJECT_NAME}/strategy)
# Packaged Agents have no checkout. Only ship public policy layers.
set(POLICY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../config")
install(FILES "${POLICY_ROOT}/defaults.json" DESTINATION share/${PROJECT_NAME}/config)
install(FILES "${POLICY_ROOT}/scenarios/5v5.json" DESTINATION share/${PROJECT_NAME}/config/scenarios)
install(FILES "${POLICY_ROOT}/platforms/studio.json" DESTINATION share/${PROJECT_NAME}/config/platforms)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
  install(FILES "${POLICY_ROOT}/platforms/k1.json" DESTINATION share/${PROJECT_NAME}/config/platforms)
endif()
ament_package()
