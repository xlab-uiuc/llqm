add_library(qfx_backend_echo SHARED echo_backend.cpp)
target_link_libraries(qfx_backend_echo PRIVATE quantfx)
target_include_directories(qfx_backend_echo PRIVATE include)
set_target_properties(qfx_backend_echo PROPERTIES
OUTPUT_NAME "qfx_backend_echo"
BUILD_RPATH "\$ORIGIN"
)
