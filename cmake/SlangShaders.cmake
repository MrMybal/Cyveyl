# Cyveyl Slang shader compilation toolchain (offline .slang -> .spv + optional libslang discovery)
#
# This file is used both by the Cyveyl build tree and by consumers (installed next to
# CyveylConfig.cmake). It must therefore never bake an absolute build-machine path.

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

# ---------------------------------------------------------------------------
# Reference slangc flag list (THE single source of truth for offline SPIR-V).
# ShaderSystem.cpp (runtime hot-reload through the slangc CLI) must mirror exactly this list
# (in this order) so a hot-reloaded module produces the same SPIR-V as the precompiled one:
#   -target spirv -profile spirv_1_6 -emit-spirv-directly -Wno-41012 -Wno-39001
#   -entry <entry> -stage <stage> -fvk-use-entrypoint-name -fvk-use-scalar-layout
#   [-capability <cap>]... [-I <dir>]... [-D <define>]... [-depfile <out>.d] -o <out>
# -Wno-41012 (profile implicitly upgraded) is global on purpose: capabilities are declared per
# entry point. -Wno-39001 (explicit binding overlap) silences the INTENDED descriptor aliasing of
# shaders/cyveyl/common/Bindless.slang (one binding viewed as several resource types). A local
# `#pragma warning(disable: 39001)` is present in Bindless.slang, but Slang 2026.19 only honours it
# when Bindless is the sole imported module: with several imported modules the diagnostic is
# raised during global parameter binding of the entry-point program and ignores the pragma,
# so the flag has to stay global (no other module declares explicit bindings).
# ---------------------------------------------------------------------------
set(CYVEYL_SLANGC_COMMON_FLAGS
    -target spirv
    -profile spirv_1_6
    -emit-spirv-directly
    -Wno-41012
    -Wno-39001
)
set(CYVEYL_SLANGC_LAYOUT_FLAGS
    -fvk-use-entrypoint-name
    -fvk-use-scalar-layout
)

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

# cyveyl_compile_slang_shader(
#     SOURCE <file.slang> ENTRY <entryPoint> STAGE <stage> OUTPUT <file.spv>
#     [INCLUDE_DIRS <dir>...] [DEFINES <NAME[=VALUE]>...] [DEPENDS <file>...]
#     [CAPABILITIES <cap>...])
#
# STAGE is passed verbatim to slangc -stage: compute, vertex, fragment, mesh, amplification,
# raygeneration, closesthit, anyhit, miss, intersection, callable.
# DEFINES become slangc -D <NAME[=VALUE]> (e.g. CYVEYL_HW_SER=1 for the SER ray-gen variant).
# A depfile is emitted for every generator (CMake >= 3.21 supports DEPFILE with Ninja, Makefiles,
# Visual Studio and Xcode), so editing an imported module correctly rebuilds dependent SPIR-V.
function(cyveyl_compile_slang_shader)
    cmake_parse_arguments(ARG
        ""
        "SOURCE;ENTRY;STAGE;OUTPUT"
        "INCLUDE_DIRS;DEFINES;DEPENDS;CAPABILITIES"
        ${ARGN}
    )

    if(NOT CYVEYL_HAS_SLANGC)
        message(WARNING "cyveyl_compile_slang_shader: slangc unavailable, skipping ${ARG_SOURCE}")
        return()
    endif()

    if(NOT ARG_SOURCE OR NOT ARG_ENTRY OR NOT ARG_STAGE OR NOT ARG_OUTPUT)
        message(FATAL_ERROR "cyveyl_compile_slang_shader requires SOURCE, ENTRY, STAGE, and OUTPUT")
    endif()

    set(_known_stages compute vertex fragment pixel geometry hull domain mesh amplification task
        raygeneration closesthit anyhit miss intersection callable)
    if(NOT ARG_STAGE IN_LIST _known_stages)
        message(FATAL_ERROR "cyveyl_compile_slang_shader: unknown STAGE '${ARG_STAGE}' for ${ARG_SOURCE}")
    endif()

    get_filename_component(_out_dir "${ARG_OUTPUT}" DIRECTORY)
    set(_slang_args
        "${ARG_SOURCE}"
        ${CYVEYL_SLANGC_COMMON_FLAGS}
        -entry "${ARG_ENTRY}"
        -stage "${ARG_STAGE}"
        ${CYVEYL_SLANGC_LAYOUT_FLAGS}
    )

    foreach(_cap IN LISTS ARG_CAPABILITIES)
        list(APPEND _slang_args -capability "${_cap}")
    endforeach()

    foreach(_inc IN LISTS ARG_INCLUDE_DIRS)
        list(APPEND _slang_args -I "${_inc}")
    endforeach()
    foreach(_def IN LISTS ARG_DEFINES)
        list(APPEND _slang_args -D "${_def}")
    endforeach()

    set(_depfile_path "${ARG_OUTPUT}.d")
    list(APPEND _slang_args -depfile "${_depfile_path}")
    list(APPEND _slang_args -o "${ARG_OUTPUT}")

    add_custom_command(
        OUTPUT "${ARG_OUTPUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_out_dir}"
        COMMAND "${CYVEYL_SLANGC_EXECUTABLE}" ${_slang_args}
        DEPENDS "${ARG_SOURCE}" ${ARG_DEPENDS}
        DEPFILE "${_depfile_path}"
        COMMENT "Compiling Slang shader ${ARG_SOURCE} [${ARG_ENTRY}:${ARG_STAGE}] -> ${ARG_OUTPUT}"
        VERBATIM
    )
endfunction()
