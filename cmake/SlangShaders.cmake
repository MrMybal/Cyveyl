# Cyveyl Slang shader compilation toolchain (offline .slang -> .spv + optional libslang discovery)

set(CYVEYL_SLANG_DIR "" CACHE PATH "Optional path to Slang SDK root directory (containing bin/slangc, include/, lib/)")

set(_cyveyl_slang_search_hints)
if(CYVEYL_SLANG_DIR)
    list(APPEND _cyveyl_slang_search_hints
        "${CYVEYL_SLANG_DIR}/bin"
        "${CYVEYL_SLANG_DIR}"
    )
endif()
if(DEFINED ENV{SLANG_DIR} AND NOT "$ENV{SLANG_DIR}" STREQUAL "")
    list(APPEND _cyveyl_slang_search_hints
        "$ENV{SLANG_DIR}/bin"
        "$ENV{SLANG_DIR}"
    )
endif()
if(DEFINED ENV{VULKAN_SDK} AND NOT "$ENV{VULKAN_SDK}" STREQUAL "")
    list(APPEND _cyveyl_slang_search_hints
        "$ENV{VULKAN_SDK}/Bin"
        "$ENV{VULKAN_SDK}/bin"
    )
endif()

find_program(CYVEYL_SLANGC_EXECUTABLE
    NAMES slangc slangc.exe
    HINTS ${_cyveyl_slang_search_hints}
)

if(CYVEYL_SLANGC_EXECUTABLE)
    set(CYVEYL_HAS_SLANGC TRUE)
    message(STATUS "Cyveyl: Found Slang compiler: ${CYVEYL_SLANGC_EXECUTABLE}")
else()
    set(CYVEYL_HAS_SLANGC FALSE)
    message(STATUS "Cyveyl: slangc not found (offline .slang compilation disabled; set CYVEYL_SLANG_DIR or SLANG_DIR to enable)")
endif()

# Optional libslang runtime discovery (never required to build Cyveyl core)
set(CYVEYL_HAS_SLANG_RUNTIME FALSE)
if(CYVEYL_ENABLE_SLANG_RUNTIME)
    set(_cyveyl_slang_root "${CYVEYL_SLANG_DIR}")
    if(NOT _cyveyl_slang_root AND DEFINED ENV{SLANG_DIR})
        set(_cyveyl_slang_root "$ENV{SLANG_DIR}")
    endif()
    if(NOT _cyveyl_slang_root AND CYVEYL_SLANGC_EXECUTABLE)
        get_filename_component(_slang_bin_dir "${CYVEYL_SLANGC_EXECUTABLE}" DIRECTORY)
        get_filename_component(_cyveyl_slang_root "${_slang_bin_dir}" DIRECTORY)
    endif()

    find_path(CYVEYL_SLANG_INCLUDE_DIR
        NAMES slang.h
        HINTS "${_cyveyl_slang_root}/include" "$ENV{VULKAN_SDK}/Include/slang"
    )
    find_library(CYVEYL_SLANG_LIBRARY
        NAMES slang libslang
        HINTS "${_cyveyl_slang_root}/lib" "${_cyveyl_slang_root}/bin" "$ENV{VULKAN_SDK}/Lib"
    )
    if(CYVEYL_SLANG_INCLUDE_DIR AND CYVEYL_SLANG_LIBRARY)
        set(CYVEYL_HAS_SLANG_RUNTIME TRUE)
        message(STATUS "Cyveyl: Enabled libslang runtime hot-reload (${CYVEYL_SLANG_LIBRARY})")
    else()
        message(STATUS "Cyveyl: CYVEYL_ENABLE_SLANG_RUNTIME requested, but slang.h / slang library not found (falling back to slangc CLI hot-reload)")
    endif()
endif()

function(cyveyl_compile_slang_shader)
    cmake_parse_arguments(ARG
        ""
        "SOURCE;ENTRY;STAGE;OUTPUT"
        "INCLUDE_DIRS;DEFINES;DEPENDS"
        ${ARGN}
    )

    if(NOT CYVEYL_HAS_SLANGC)
        message(WARNING "cyveyl_compile_slang_shader: slangc unavailable, skipping ${ARG_SOURCE}")
        return()
    endif()

    if(NOT ARG_SOURCE OR NOT ARG_ENTRY OR NOT ARG_STAGE OR NOT ARG_OUTPUT)
        message(FATAL_ERROR "cyveyl_compile_slang_shader requires SOURCE, ENTRY, STAGE, and OUTPUT")
    endif()

    get_filename_component(_out_dir "${ARG_OUTPUT}" DIRECTORY)
    set(_slang_args
        "${ARG_SOURCE}"
        -target spirv
        -profile spirv_1_6
        -emit-spirv-directly
        -Wno-41012
        -Wno-39001
        -entry "${ARG_ENTRY}"
        -stage "${ARG_STAGE}"
        -fvk-use-entrypoint-name
        -fvk-use-scalar-layout
    )

    foreach(_inc IN LISTS ARG_INCLUDE_DIRS)
        list(APPEND _slang_args -I "${_inc}")
    endforeach()
    foreach(_def IN LISTS ARG_DEFINES)
        list(APPEND _slang_args -D "${_def}")
    endforeach()

    set(_depfile_args)
    if(CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
        set(_depfile_path "${ARG_OUTPUT}.d")
        list(APPEND _slang_args -depfile "${_depfile_path}")
        set(_depfile_args DEPFILE "${_depfile_path}")
    endif()

    list(APPEND _slang_args -o "${ARG_OUTPUT}")

    add_custom_command(
        OUTPUT "${ARG_OUTPUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_out_dir}"
        COMMAND "${CYVEYL_SLANGC_EXECUTABLE}" ${_slang_args}
        DEPENDS "${ARG_SOURCE}" ${ARG_DEPENDS}
        ${_depfile_args}
        COMMENT "Compiling Slang shader ${ARG_SOURCE} [${ARG_ENTRY}:${ARG_STAGE}] -> ${ARG_OUTPUT}"
        VERBATIM
    )
endfunction()
