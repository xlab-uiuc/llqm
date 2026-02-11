#=============================================================================
# Adds qiskit IBM C runtime: qiskit_ibm_runtime, qiskit
# This pulls in the C wrappers around the IBM runtime,
# and also includes the qiskit C wrapper

cmake_minimum_required(VERSION 3.20)

include(FetchContent)

##
# We need a patch to fix a build error
# in this subproject 
##

set(patch_command
  COMMAND patch -s -f -N -l -p1 -i ${CMAKE_CURRENT_SOURCE_DIR}/path.patch || true)

FetchContent_Declare(qiskitr-extern
  GIT_REPOSITORY https://github.com/Qiskit/qiskit-ibm-runtime-c.git
  GIT_TAG main
  GIT_SHALLOW TRUE
  PATCH_COMMAND ${patch_command}
  SYSTEM
)

FetchContent_MakeAvailable(qiskitr-extern)

# Grab the path to the source directory
FetchContent_GetProperties(qiskitr-extern SOURCE_DIR QISKITR_SOURCE_DIR)

# Manually include the generated headers,
# which will include them in all projects that link to this library
target_include_directories(qiskit_ibm_runtime INTERFACE ${QISKITR_SOURCE_DIR}/include)
