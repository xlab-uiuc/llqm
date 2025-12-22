add_library(qfx_backend_qiskit SHARED qiskit_backend.cpp)

target_link_libraries(qfx_backend_qiskit PRIVATE quantfx qiskit_ibm_runtime qiskit)

target_include_directories(qfx_backend_qiskit PRIVATE include)

set_target_properties(qfx_backend_qiskit PROPERTIES
OUTPUT_NAME "qfx_backend_qiskit"
BUILD_RPATH "\$ORIGIN"
)
