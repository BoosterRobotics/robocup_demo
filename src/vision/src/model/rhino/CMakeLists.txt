add_library(yolov8_rhino SHARED detection_impl.cpp)

target_include_directories(yolov8_rhino PRIVATE
  ${RHINO_INCLUDE_DIR}
  ${HXIL_INCLUDE_DIR})

target_link_libraries(yolov8_rhino
  PUBLIC ${OpenCV_LIBS}
  PRIVATE ${RHINO_RUNTIME_LIB}
          ${HXIL_LIB}
          ${HXMEM_LIB}
          ${RPU_API_LIB}
          dl
          pthread)

target_compile_options(yolov8_rhino PRIVATE -Wall -Wextra)

install(TARGETS yolov8_rhino DESTINATION lib)
