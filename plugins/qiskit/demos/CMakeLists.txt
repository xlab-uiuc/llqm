# Define each demo program

add_executable(simple_demo
    simple_demo.cpp
)

target_link_libraries(simple_demo PRIVATE qiskit quantfx qiskit_ibm_runtime)

# Set the RPATH so the executable can find libqiskit.so at runtime
set_target_properties(simple_demo PROPERTIES 
    BUILD_RPATH "${QISKIT_SOURCE_DIR}/dist/c/lib"
    INSTALL_RPATH "${QISKIT_SOURCE_DIR}/dist/c/lib"
)

# Provide the plugin path at compile time so the demo can dlopen the backend
target_compile_definitions(simple_demo PRIVATE
    QFX_QISKIT_PLUGIN_PATH="${CMAKE_BINARY_DIR}/plugins/qiskit/libqiskit_plugin.so")
