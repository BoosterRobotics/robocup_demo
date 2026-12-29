cmake_minimum_required(VERSION 3.10)
project(k1_reference_vision)
# TensorRT inference is a real K1 component. Simulator builds only install config.
find_package(ament_cmake REQUIRED)
# Packaged Agents do not have the source checkout available at runtime.
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../../../motion/bhuman_motion/config/k1.yaml"
  DESTINATION share/${PROJECT_NAME}/config)
option(BUILD_K1_OBSERVATION_RING "Build K1 transport for host replay" OFF)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64" OR BUILD_K1_OBSERVATION_RING)
  find_package(vision_interface REQUIRED)
  add_library(k1_observation_ring SHARED src/observation_ring.cpp)
  target_compile_features(k1_observation_ring PUBLIC cxx_std_17)
  target_include_directories(k1_observation_ring PUBLIC include)
  ament_target_dependencies(k1_observation_ring vision_interface)
  install(TARGETS k1_observation_ring DESTINATION lib)
endif()
if(NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
  install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
  install(FILES LICENSE.bhuman UPSTREAM.json MODELS.json DESTINATION share/${PROJECT_NAME})
  ament_package()
  return()
endif()

set(CMAKE_CXX_STANDARD 17)

option(ENABLE_ONNX "use onnx format model" OFF)

# find ros2 package
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(booster_msgs REQUIRED)
find_package(image_transport REQUIRED)
find_package(tf2 REQUIRED)
find_package(builtin_interfaces REQUIRED)

find_package(OpenCV 4.5 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(PCL REQUIRED)

# rosidl_generate_interfaces(${PROJECT_NAME}
#   "msg/DetectedObject.msg"
#   "msg/Detections.msg"
#   "msg/LineSegments.msg"
#   "msg/CalParam.msg"
#   DEPENDENCIES std_msgs builtin_interfaces
# )
# ament_export_dependencies(rosidl_default_runtime)
# rosidl_get_typesupport_target(typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")

include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/thirdparty/include
    ${OpenCV_INCLUDE_DIRS}
    ${YAML_CPP_INCLUDE_DIR}
    ${PCL_INCLUDE_DIRS}
)

add_subdirectory(src)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME})

install(FILES LICENSE.bhuman UPSTREAM.json MODELS.json DESTINATION share/${PROJECT_NAME})



ament_export_include_directories(include)
ament_package()
