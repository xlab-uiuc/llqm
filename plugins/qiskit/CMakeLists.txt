# Pull in external dependencies

add_subdirectory(extern)

add_library(qiskit_plugin SHARED 
  qiskit_backend.cpp
  src/conv.cpp
)

target_include_directories(qiskit_plugin PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(qiskit_plugin PUBLIC quantfx qiskit_ibm_runtime qiskit)

set_target_properties(qiskit_plugin PROPERTIES
OUTPUT_NAME "qiskit_plugin"
BUILD_RPATH "\$ORIGIN"
)

# Ensure the imported Qiskit shared libs carry a SONAME so executables
# record a plain DT_NEEDED (libqiskit.so, libqiskit_ibm_runtime.so) instead of
# a build-relative path. Without this, the loader skips RUNPATH/RPATH when the
# working directory changes.
find_program(PATCHELF patchelf)
set(_qiskit_soname_fixes)
if(PATCHELF)
  foreach(_tgt qiskit qiskit_ibm_runtime)
    if(TARGET ${_tgt})
      get_target_property(_imp_loc ${_tgt} IMPORTED_LOCATION)
      if(_imp_loc)
        get_filename_component(_imp_abs "${_imp_loc}" REALPATH)
        get_filename_component(_soname "${_imp_abs}" NAME)
        set(_stamp "${_imp_abs}.soname.stamp")
        add_custom_command(
          OUTPUT "${_stamp}"
          COMMAND ${PATCHELF} --set-soname "${_soname}" "${_imp_abs}"
          COMMAND ${CMAKE_COMMAND} -E touch "${_stamp}"
          DEPENDS "${_imp_abs}"
          COMMENT "Setting SONAME on ${_soname}"
          VERBATIM
        )
        add_custom_target(${_tgt}_fix_soname ALL DEPENDS "${_stamp}")
        add_dependencies(${_tgt}_fix_soname ${_tgt})
        list(APPEND _qiskit_soname_fixes ${_tgt}_fix_soname)
      endif()
    endif()
  endforeach()
endif()

add_subdirectory(demos)

# Make consumers wait for SONAME fixes so their DT_NEEDED entries use basenames
if(_qiskit_soname_fixes)
  add_dependencies(qiskit_plugin ${_qiskit_soname_fixes})
  if(TARGET simple_demo)
    add_dependencies(simple_demo ${_qiskit_soname_fixes})
  endif()
endif()
