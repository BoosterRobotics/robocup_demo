enable_testing()
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(NAME utest_logger_service
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_logger_service.py")
add_test(NAME utest_calibration_launcher
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_calibration_launcher.py")

add_executable(test_calibration_files test_calibration_files.cpp)
target_link_libraries(test_calibration_files ${YAML_CPP_LIBRARIES} gtest_main gtest Threads::Threads)
add_test(NAME utest_calibration_files COMMAND test_calibration_files)

add_executable(test_forward_pacing test_forward_pacing.cpp)
target_link_libraries(test_forward_pacing Threads::Threads)
add_test(NAME utest_forward_pacing COMMAND test_forward_pacing)

add_executable(test_tcp_camera test_tcp_camera.cpp ../src/tcp_camera.cpp)
target_link_libraries(test_tcp_camera Threads::Threads)
add_test(NAME utest_tcp_camera COMMAND test_tcp_camera)

add_executable(test_detection_pipeline test_detection_pipeline.cpp)
target_link_libraries(test_detection_pipeline ${OpenCV_LIBRARIES} Threads::Threads)
add_test(NAME utest_detection_pipeline COMMAND test_detection_pipeline)

add_executable(test_yolov8 model/test_yolov8.cpp)
target_link_libraries(test_yolov8 yolov8_model pthread
                                  gtest
                                  gtest_main
) 

add_executable(validate model/validator.cpp)
target_link_libraries(validate yolov8_model
) 

add_executable(test_utils base/test_utils.cpp)
target_link_libraries(test_utils booster_vision_base pthread
                                  gtest
                                  gtest_main
)

add_executable(test_intrin base/test_intrin.cpp)
target_link_libraries(test_intrin booster_vision_base pthread
                                  gtest
                                  gtest_main
)

add_executable(test_ball_pose_estimator pose_estimator/test_ball_pose_estimator.cpp)
target_link_libraries(test_ball_pose_estimator booster_vision_pose_estimator pthread
                                               gtest
                                               gtest_main
)

add_executable(test_color_classifier test_color_classifier.cpp)
target_link_libraries(test_color_classifier booster_vision_base pthread yolov8_model
)

add_test(NAME utest_utils COMMAND test_utils)
add_test(NAME utest_intrin COMMAND test_intrin)
add_test(NAME utest_ball_pose_estimator COMMAND test_ball_pose_estimator)
add_test(NAME utest_yolov8 COMMAND test_yolov8 ${PROJECT_SOURCE_DIR}/config/vision.yaml ${PROJECT_SOURCE_DIR}/test/imgs/detection/raw.jpg)
set_tests_properties(utest_yolov8 PROPERTIES
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/../.." TIMEOUT 60)

install(TARGETS test_yolov8
                test_utils
                test_intrin
                test_ball_pose_estimator
        DESTINATION lib/${PROJECT_NAME})
