#=============================================================================
# Adds qiskit IBM C runtime

cmake_minimum_required(VERSION 3.20)

include(FetchContent)

FetchContent_Declare(qiskitr-extern
  GIT_REPOSITORY https://github.com/Qiskit/qiskit-ibm-runtime-c.git
  GIT_TAG main
  SYSTEM
)

FetchContent_MakeAvailable(qiskitr-extern)
