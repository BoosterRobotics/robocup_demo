add_subdirectory(base)
add_subdirectory(model)
add_subdirectory(pose_estimator)

# Both the camera and calibration nodes use the same image conversion code.
add_library(booster_vision_img_bridge STATIC img_bridge.cpp)
ament_target_dependencies(booster_vision_img_bridge PUBLIC rcpputils sensor_msgs)
target_link_libraries(booster_vision_img_bridge PUBLIC opencv_core opencv_imgproc)

if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64" AND VISION_BUILD_CALIBRATION)
  add_subdirectory(calibration)
endif()

find_package(Threads REQUIRED)
set(BOOSTER_SDK_ROOT "${PROJECT_SOURCE_DIR}/../../../booster_robotics_sdk" CACHE PATH "Matching Booster SDK checkout")
set(BOOSTER_SDK_LIBRARY "${BOOSTER_SDK_ROOT}/lib/${CMAKE_SYSTEM_PROCESSOR}/libbooster_robotics_sdk.a")
if(NOT EXISTS "${BOOSTER_SDK_LIBRARY}")
  message(FATAL_ERROR "Booster SDK missing: ${BOOSTER_SDK_LIBRARY}; run scripts/install.sh --sdk-root PATH")
endif()
set(BOOSTER_ROBOTICS_SDK_DEPENDENCIES "${BOOSTER_SDK_LIBRARY}" Threads::Threads ${CMAKE_DL_LIBS} rt)

add_executable(vision_node main.cpp
                           tcp_camera.cpp
                           field_lines.cpp
                           vision_node.cpp)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(vision_node PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_options(booster_vision_img_bridge PRIVATE -Wall -Wextra -Wpedantic)
endif()

target_link_libraries(vision_node ${BOOSTER_ROBOTICS_SDK_DEPENDENCIES}
                                     booster_vision_img_bridge
                                     booster_vision_base
                                     booster_vision_pose_estimator
                                     yolov8_model
                                     )

ament_target_dependencies(vision_node
  ament_index_cpp
  rclcpp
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


