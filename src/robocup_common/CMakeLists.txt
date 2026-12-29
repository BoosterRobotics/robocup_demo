cmake_minimum_required(VERSION 3.16)
project(robocup_common LANGUAGES CXX)

find_package(Eigen3 REQUIRED)
add_library(robocup_common INTERFACE)
add_library(robocup_common::robocup_common ALIAS robocup_common)
target_compile_features(robocup_common INTERFACE cxx_std_17)
target_include_directories(robocup_common INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(robocup_common INTERFACE Eigen3::Eigen)

# Colcon builds this as a package. Standalone MotionCore and the simulator use
# the same target via add_subdirectory, without loading ROS.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  find_package(ament_cmake REQUIRED)
  install(DIRECTORY include/ DESTINATION include)
  install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
  install(FILES LICENSE.bhuman DESTINATION share/${PROJECT_NAME})
  install(TARGETS robocup_common EXPORT export_robocup_common)
  ament_export_dependencies(Eigen3)
  ament_export_targets(export_robocup_common)
  ament_package()
endif()
