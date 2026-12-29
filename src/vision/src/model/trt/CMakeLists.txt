enable_language(CUDA)

# Match the compiler's TensorRT headers, including the SDK paths from model/.
# Fall back to the full source set if the version cannot be confirmed.
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
get_directory_property(CMAKE_REQUIRED_INCLUDES INCLUDE_DIRECTORIES)
# Recheck on configure if the robot's SDK changed in an existing build tree.
unset(VISION_TRT_10_3 CACHE)
check_cxx_source_compiles("
  #include <NvInferVersion.h>
  #if NV_TENSORRT_MAJOR != 10 || NV_TENSORRT_MINOR != 3
  #error Not TensorRT 10.3
  #endif
  int main() { return 0; }
" VISION_TRT_10_3)
cmake_pop_check_state()

# 10.3 uses the CPU pre/post-processing path in impl.cpp. Keep the CUDA
# plugin registration in yololayer.cu for deserializing existing engines.
add_library(yolov8_trt SHARED impl.cpp yololayer.cu)
if(NOT VISION_TRT_10_3)
  target_sources(yolov8_trt PRIVATE block.cpp calibrator.cpp model.cpp
                                   postprocess.cpp postprocess.cu preprocess.cu)
endif()
target_link_libraries(yolov8_trt PRIVATE nvinfer
                                         cudart
                                 PUBLIC ${OpenCV_LIBS})
target_compile_options(yolov8_trt PRIVATE -w)
install(TARGETS yolov8_trt DESTINATION lib)

# These converters only print "hello world!" in their 10.3 branches.
if(NOT VISION_TRT_10_3)
  foreach(tool IN ITEMS yolov8_det yolov8_seg)
    add_executable(${tool} ${tool}.cpp)
    target_link_libraries(${tool} yolov8_trt nvinfer cudart)
    target_compile_options(${tool} PRIVATE -w)
    install(TARGETS ${tool} DESTINATION lib/${PROJECT_NAME})
  endforeach()
endif()
