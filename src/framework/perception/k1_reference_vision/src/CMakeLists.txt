add_subdirectory(base)
add_subdirectory(model)
add_subdirectory(pose_estimator)

option(BUILD_REFERENCE_CALIBRATION "Build optional hand-eye calibration tools" OFF)
if(BUILD_REFERENCE_CALIBRATION)
  add_subdirectory(calibration)
endif()

find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED)
add_executable(vision_node main.cpp
                           img_bridge.cpp
                           tcp_camera.cpp
                           field_lines.cpp
                           vision_node.cpp)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(vision_node PRIVATE -Wall -Wextra -Wpedantic)
endif()

target_link_libraries(vision_node Threads::Threads
                                     k1_observation_ring
                                     Eigen3::Eigen
                                     booster_vision_base
                                     booster_vision_pose_estimator
                                     yolov8_model
                                     ${typesupport_target}
                                     )

ament_target_dependencies(vision_node
  rclcpp
  ament_index_cpp
  std_msgs
  sensor_msgs
  geometry_msgs
  booster_msgs
  image_transport
  tf2
  builtin_interfaces
  vision_interface
)


install(TARGETS vision_node
  DESTINATION lib/${PROJECT_NAME})
