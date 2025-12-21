#=============================================================================
# Adds qiskit SDK
# TODO: If only a plugin relies on this,
# then maybe we move this from global dependencies
# to local plugin dependency?

cmake_minimum_required(VERSION 3.20)

# Define the external project qiskit_extern, which does the following:
# 1. Clones the Qiskit repository from GitHub (main branch)
# 2. Runs 'make cheader' to generate C header files at configure time
# 3. Builds the shared library at build time
# We do NOT preform any install operations
# We also specify the build byproducts so cmake can 
# configure the dependency graph correctly.
# Otherwise, these files will not be build when other targets depend on qiskit
include(ExternalProject)
ExternalProject_Add(qiskit_extern
  GIT_REPOSITORY https://github.com/Qiskit/qiskit.git
  GIT_TAG main
  GIT_PROGRESS true
  GIT_SHALLOW true
  UPDATE_DISCONNECTED ON
  CONFIGURE_COMMAND make cheader
  BUILD_COMMAND make c
  BUILD_IN_SOURCE true
  INSTALL_COMMAND ""
  BUILD_BYPRODUCTS <SOURCE_DIR>/dist/c/lib/libqiskit.so
                   <SOURCE_DIR>/dist/c/include/qiskit.h
  USES_TERMINAL_CONFIGURE ON
  USES_TERMINAL_BUILD ON
)
ExternalProject_Get_Property(qiskit_extern SOURCE_DIR)

# Extract the source directory, we cache so other files can utilize
set(QISKIT_SOURCE_DIR ${SOURCE_DIR} CACHE INTERNAL "Qiskit source directory")

# Create an imported library for the actual .so file
add_library(qiskit_lib SHARED IMPORTED)
set_property(TARGET qiskit_lib PROPERTY IMPORTED_LOCATION ${QISKIT_SOURCE_DIR}/dist/c/lib/libqiskit.so)

# The shared object target MUST depend on the external project
add_dependencies(qiskit_lib qiskit_extern)

# Create an interface library that bundles the library and headers
add_library(qiskit INTERFACE)

# The qiskit target MUST link to the imported shared library
target_link_libraries(qiskit INTERFACE qiskit_lib)

# The qiskit target MUST include the generated headers
target_include_directories(qiskit INTERFACE ${QISKIT_SOURCE_DIR}/dist/c/include)

add_dependencies(qiskit qiskit_extern)
