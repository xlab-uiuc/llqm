cmake_minimum_required(VERSION 3.20)

# Group targets under one group

set(CMAKE_FOLDER plugins)

add_subdirectory(echo_backend)
add_subdirectory(qiskit)
