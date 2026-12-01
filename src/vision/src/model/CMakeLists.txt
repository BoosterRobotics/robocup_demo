# Include and link CUDA/TensorRT only when that backend is enabled.
if(ENABLE_TENSORRT AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
  set(_cuda_target_candidates sbsa-linux aarch64-linux)
  set(_cuda_target_found "")
  foreach(_cuda_target IN LISTS _cuda_target_candidates)
    if(EXISTS "/usr/local/cuda/targets/${_cuda_target}/include" AND
       EXISTS "/usr/local/cuda/targets/${_cuda_target}/lib")
      set(_cuda_target_found "${_cuda_target}")
      break()
    endif()
  endforeach()

  if(_cuda_target_found)
    message(STATUS "Using CUDA target: ${_cuda_target_found}")
    include_directories("/usr/local/cuda/targets/${_cuda_target_found}/include")
    link_directories("/usr/local/cuda/targets/${_cuda_target_found}/lib")
  else()
    message(WARNING
      "No CUDA target directory found under /usr/local/cuda/targets; "
      "using CUDAToolkit defaults")
  endif()
elseif(ENABLE_TENSORRT)
  # cuda
  include_directories(/usr/local/cuda/include)
  link_directories(/usr/local/cuda/lib64)

  # tensorrt
  include_directories(/usr/local/TensorRT-8.6.1.6/include)
  link_directories(/usr/local/TensorRT-8.6.1.6/lib)
endif()

if(ENABLE_TENSORRT)
  add_subdirectory(trt)
endif()
if (ENABLE_ONNX)
  add_subdirectory(onnx)
endif()
if(ENABLE_RHINO)
  add_subdirectory(rhino)
endif()

add_library(yolov8_model SHARED detector.cc
                                segmentor.cc)

target_link_libraries(yolov8_model PUBLIC
  ${YAML_CPP_LIBRARIES}
  $<$<BOOL:${ENABLE_TENSORRT}>:yolov8_trt>
  $<$<BOOL:${ENABLE_ONNX}>:yolov8_onnx>
  $<$<BOOL:${ENABLE_RHINO}>:yolov8_rhino>)
target_compile_definitions(yolov8_model PRIVATE
  $<$<BOOL:${ENABLE_TENSORRT}>:ENABLE_TENSORRT>
  $<$<BOOL:${ENABLE_ONNX}>:ENABLE_ONNX>
  $<$<BOOL:${ENABLE_RHINO}>:ENABLE_RHINO>)
target_compile_options(yolov8_model PRIVATE -w)

install(TARGETS yolov8_model DESTINATION lib)
