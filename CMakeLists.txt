cmake_minimum_required(VERSION 3.20)
project(quantfx LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(QFX_BUILD_PLUGINS "Build example plugins" ON)

add_library(quantfx SHARED
  src/core/ir.cpp
  src/core/qasm2_parser.cpp
  src/core/passes.cpp
  src/core/registry.cpp
  src/core/trace.cpp
  src/core/qec_sim.cpp
  src/backends/statevector_backend.cpp
)

target_include_directories(quantfx PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

if(UNIX AND NOT APPLE)
  target_link_libraries(quantfx PRIVATE dl)
endif()

set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)

add_executable(qfx-cli apps/qfx_cli.cpp)
target_link_libraries(qfx-cli PRIVATE quantfx)
set_target_properties(qfx-cli PROPERTIES BUILD_RPATH "\$ORIGIN")

add_executable(qfx-qec-sim apps/qfx_qec_sim.cpp)
target_link_libraries(qfx-qec-sim PRIVATE quantfx)
set_target_properties(qfx-qec-sim PROPERTIES BUILD_RPATH "\$ORIGIN")

if(QFX_BUILD_PLUGINS)
  add_library(qfx_backend_echo SHARED plugins/echo_backend/echo_backend.cpp)
  target_link_libraries(qfx_backend_echo PRIVATE quantfx)
  target_include_directories(qfx_backend_echo PRIVATE include)
  set_target_properties(qfx_backend_echo PROPERTIES
    OUTPUT_NAME "qfx_backend_echo"
    BUILD_RPATH "\$ORIGIN"
  )
endif()
