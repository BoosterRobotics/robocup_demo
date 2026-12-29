cmake_minimum_required(VERSION 3.8)
project(game_controller)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -Wno-unknown-pragmas)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(game_controller_interface REQUIRED)

add_executable(game_controller_node src/main.cpp src/game_controller_node.cpp)

ament_target_dependencies(game_controller_node game_controller_interface rclcpp)

target_include_directories(game_controller_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

include(CTest)
if(BUILD_TESTING)
  add_executable(game_controller_protocol_v20_test test/protocol_v20_test.cpp)
  # The protocol checks use assert(), including in Release builds.
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(game_controller_protocol_v20_test PRIVATE -UNDEBUG)
  endif()
  target_include_directories(game_controller_protocol_v20_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME game_controller_protocol_v20_test
    COMMAND game_controller_protocol_v20_test)

  add_executable(game_controller_udp_test test/udp_receiver_test.cpp)
  target_include_directories(game_controller_udp_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME game_controller_udp_test COMMAND game_controller_udp_test)
  set_tests_properties(game_controller_udp_test PROPERTIES TIMEOUT 5)
endif()

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME})
install(TARGETS
  game_controller_node
  DESTINATION lib/${PROJECT_NAME})

ament_package()
