add_library(qiskit_plugin SHARED qiskit_backend.cpp)

target_include_directories(qiskit_plugin PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(qiskit_plugin PRIVATE quantfx qiskit_ibm_runtime qiskit)

set_target_properties(qiskit_plugin PROPERTIES
OUTPUT_NAME "qiskit_plugin"
BUILD_RPATH "\$ORIGIN"
)
