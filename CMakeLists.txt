cmake_minimum_required(VERSION 3.24)
project(Cyveyl VERSION 2.7.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(cmake/CyveylTracing.cmake)

option(CYVEYL_ENABLE_CYNDOF "Enable optional CyNDOF shader in the HDR pass" OFF)
set(CYNDOF_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNDOF" CACHE PATH "CyNDOF sources")
option(CYVEYL_BUILD_TESTS "Build Cyveyl contract and headless GPU regression tests" OFF)
option(CYVEYL_BUILD_EXAMPLES "Build Cyveyl integration examples" OFF)
option(CYVEYL_BUILD_SANDBOX "Build Cyveyl interactive viewer sandbox" OFF)
option(CYVEYL_BUILD_MEASUREMENTS "Build Cyveyl GPU timestamp measurement benchmarks" OFF)
option(CYVEYL_ENABLE_VALIDATION "Enable Vulkan Validation Layers by default in tests/debug builds" ON)
option(CYVEYL_ENABLE_SLANG_RUNTIME "Enable optional in-process libslang runtime hot-reload if found" OFF)
option(CYVEYL_SANITIZE_ADDRESS "Enable AddressSanitizer/UBSan for validation builds" OFF)
option(CYVEYL_LIBRARY_THREADS "Let the library start threads of its own when the host gives no executor: the RenderGraph recording pool and one page-decoding thread per streamed mesh (OFF: that work runs on the calling thread)" ON)
option(CYVEYL_RUNTIME_SLANGC "Let ShaderSystem launch slangc at run time when a SPIR-V file is missing or older than its source (OFF: precompiled SPIR-V only, no process launched)" ON)
set(CYVEYL_HOST_SHADER_HOOKS_DIR "" CACHE PATH "Cyngine neural rendering: host directory holding cyveyl/hooks/PathHooks.slang. The path tracers are built with CYVEYL_PATH_HOOKS and this directory before Cyveyl's shaders (docs/NeuralHostIntegration.md)")
set(CYVEYL_HOST_SHADER_HOOKS_MODULE "" CACHE STRING "Name of the host's hooks module (e.g. MyPathHooks, or a dotted name), imported by the hooked path tracers instead of cyveyl.hooks.PathHooks (-DCYVEYL_PATH_HOOKS_MODULE): it is then chosen by name, whatever the include order. Empty: the host overrides cyveyl/hooks/PathHooks.slang by putting CYVEYL_HOST_SHADER_HOOKS_DIR first")
option(CYVEYL_PATH_HOOKS "Build the path tracers with their shader hook call sites and Cyveyl's default (no-op) hooks module (implied by CYVEYL_HOST_SHADER_HOOKS_DIR)" OFF)
option(CYVEYL_PATH_HOOKS_COOPVEC "Also build the VK_NV_cooperative_vector variant (<name>.coopvec.spv, CYVEYL_COOPVEC=1) of each hooked path tracer" OFF)
option(CYVEYL_ENABLE_NEURAL "Build the frozen, experimental Cyveyl::Neural inference library (separate, used by no pass and included by no Cyveyl header; Cyngine runs its networks with CyNNL: docs/NeuralRenderingPlan.md)" OFF)

include(cmake/SlangShaders.cmake)

# Consume Cyprisme::Runtime as the single geometry source of truth (zero duplication)
find_package(Cyprisme 0.9 CONFIG REQUIRED)
if(NOT DEFINED Cyprisme_SHADERS_DIR)
    get_filename_component(_cyprisme_prefix "${Cyprisme_DIR}/../../.." ABSOLUTE)
    set(Cyprisme_SHADERS_DIR "${_cyprisme_prefix}/share/Cyprisme/shaders")
endif()
if(NOT DEFINED Cyprisme_SHARED_HEADERS_DIR)
    get_filename_component(_cyprisme_prefix "${Cyprisme_DIR}/../../.." ABSOLUTE)
    set(Cyprisme_SHARED_HEADERS_DIR "${_cyprisme_prefix}/include/cyprisme/shared")
endif()
message(STATUS "Cyveyl: Found Cyprisme shaders at ${Cyprisme_SHADERS_DIR}")

# Cyngine foundation: CySokl (base types) and CySkalyr (deterministic maths). Use one flavour,
# static or shared, for both prefixes: a shared CySkalyr requires a shared CySokl.
find_package(CySokl 0.4.0 CONFIG REQUIRED)
find_package(CySkalyr 0.12.1 CONFIG REQUIRED)
get_target_property(CYVEYL_CYSKALYR_TYPE CySkalyr::CySkalyr TYPE)
message(STATUS "Cyveyl: CySkalyr ${CySkalyr_VERSION} (${CYVEYL_CYSKALYR_TYPE}), CySokl ${CySokl_VERSION}")

function(cyveyl_apply_strict_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

# Cyngine's own compile conditions (Engine/docs/libraries/handoff/Construction.md): warnings are
# errors in every target and the floating-point model never contracts. Use it with Cyngine's Clang
# toolchain file; docs/BuildManifest.md lists what the engine needs to know.
option(CYVEYL_CYNGINE_STRICT "Build with Cyngine's conditions: warnings as errors, -ffp-contract=off, -fno-fast-math" OFF)
if(CYVEYL_CYNGINE_STRICT)
    set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
    if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        add_compile_options(/clang:-ffp-contract=off /clang:-fno-fast-math)
    elseif(MSVC)
        add_compile_options(/fp:precise)
    else()
        add_compile_options(-ffp-contract=off -fno-fast-math)
    endif()
endif()

# MSVC: AddressSanitizer is incompatible with the run-time checks (/RTC1, /RTCs, /RTCu) that CMake
# adds to the Debug configuration by default -> strip them globally when ASan is requested.
if(CYVEYL_SANITIZE_ADDRESS AND MSVC)
    foreach(_cyveyl_flag_var
            CMAKE_C_FLAGS CMAKE_C_FLAGS_DEBUG CMAKE_C_FLAGS_RELWITHDEBINFO
            CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_DEBUG CMAKE_CXX_FLAGS_RELWITHDEBINFO)
        if(DEFINED ${_cyveyl_flag_var})
            string(REGEX REPLACE "/RTC[1csu]+" "" ${_cyveyl_flag_var} "${${_cyveyl_flag_var}}")
        endif()
    endforeach()
    # CMake >= 3.31 (CMP0184) expresses the runtime checks through this abstraction instead.
    set(CMAKE_MSVC_RUNTIME_CHECKS "")
endif()

function(cyveyl_apply_sanitizer target_name)
    if(CYVEYL_SANITIZE_ADDRESS AND TARGET ${target_name})
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /fsanitize=address /Zi)
            target_link_options(${target_name} PRIVATE /DEBUG /INCREMENTAL:NO)
        else()
            target_compile_options(${target_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${target_name} PRIVATE -fsanitize=address,undefined)
        endif()
    endif()
endfunction()

# Suppress third-party compiler warnings on vendored volk and VMA translation units
set(_cyveyl_third_party_sources
    third_party/volk/volk.c
    src/rhi/vulkan/VulkanVma.cpp
)
if(MSVC)
    set_source_files_properties(${_cyveyl_third_party_sources} PROPERTIES COMPILE_OPTIONS "/W0")
else()
    set_source_files_properties(${_cyveyl_third_party_sources} PROPERTIES COMPILE_OPTIONS "-w")
endif()

# ---------------------------------------------------------------------------
# Cyveyl::Rhi — RHI abstraction + Vulkan 1.3/1.4 backend + ShaderSystem
# ---------------------------------------------------------------------------
add_library(CyveylRhi STATIC
    third_party/volk/volk.c
    src/rhi/vulkan/VulkanVma.cpp
    src/rhi/vulkan/VulkanBindlessHeap.cpp
    src/rhi/vulkan/VulkanCommandList.cpp
    src/rhi/vulkan/VulkanSwapchain.cpp
    src/rhi/vulkan/VulkanDevice.cpp
    src/rhi/vulkan/VulkanFeatureChain.cpp
    src/rhi/vulkan/AdrenoSpirv.cpp
    src/interop/VulkanInterop.cpp
    src/shader/ShaderSystem.cpp
    src/core/Log.cpp
)
add_library(Cyveyl::Rhi ALIAS CyveylRhi)
set_target_properties(CyveylRhi PROPERTIES
    EXPORT_NAME Rhi
    DEBUG_POSTFIX "d"
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_compile_features(CyveylRhi PUBLIC cxx_std_20)
target_include_directories(CyveylRhi
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
# Vendored headers: their own warnings (VMA's Clang nullability specifiers) are not Cyveyl's.
target_include_directories(CyveylRhi SYSTEM
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/volk
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/vma/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include
)
target_compile_definitions(CyveylRhi
    PRIVATE
        VK_NO_PROTOTYPES
        $<$<PLATFORM_ID:Windows>:VK_USE_PLATFORM_WIN32_KHR>
        $<$<PLATFORM_ID:Android>:VK_USE_PLATFORM_ANDROID_KHR>
)
# Baking the build machine's absolute slangc path into the (installed, redistributable) static
# library is opt-in only. By default ShaderSystem resolves slangc at run time from the environment
# (CYVEYL_SLANG_DIR / SLANG_DIR / VULKAN_SDK); CTest exports CYVEYL_SLANG_DIR for the tests.
option(CYVEYL_EMBED_SLANGC_PATH
    "Bake the absolute build-machine slangc path into CyveylRhi (developer convenience, not for packages)" OFF)
if(CYVEYL_HAS_SLANGC AND CYVEYL_EMBED_SLANGC_PATH)
    target_compile_definitions(CyveylRhi
        PRIVATE CYVEYL_DEFAULT_SLANGC_PATH="${CYVEYL_SLANGC_EXECUTABLE}"
    )
    install(CODE "message(WARNING \"Cyveyl: CYVEYL_EMBED_SLANGC_PATH=ON -> the installed CyveylRhi library contains the build-machine path ${CYVEYL_SLANGC_EXECUTABLE}\")")
endif()
if(CYVEYL_HAS_SLANGC)
    get_filename_component(CYVEYL_SLANGC_BIN_DIR "${CYVEYL_SLANGC_EXECUTABLE}" DIRECTORY)
endif()
if(CYVEYL_HAS_SLANG_RUNTIME)
    target_compile_definitions(CyveylRhi PRIVATE CYVEYL_HAS_SLANG_RUNTIME=1)
    target_include_directories(CyveylRhi PRIVATE ${CYVEYL_SLANG_INCLUDE_DIR})
    target_link_libraries(CyveylRhi PRIVATE ${CYVEYL_SLANG_LIBRARY})
else()
    target_compile_definitions(CyveylRhi PRIVATE CYVEYL_HAS_SLANG_RUNTIME=0)
endif()
target_compile_definitions(CyveylRhi PRIVATE CYVEYL_RUNTIME_SLANGC=$<BOOL:${CYVEYL_RUNTIME_SLANGC}>)
if(UNIX AND NOT APPLE AND NOT ANDROID)
    target_link_libraries(CyveylRhi PRIVATE dl)
endif()
cyveyl_apply_strict_warnings(CyveylRhi)
# Vulkan structures are written `VkXxx info{VK_STRUCTURE_TYPE_XXX};`: every other member is meant
# to start at zero, which GCC and Clang (clang-cl included) report member by member.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    target_compile_options(CyveylRhi PRIVATE -Wno-missing-field-initializers)
endif()
cyveyl_apply_sanitizer(CyveylRhi)

# ---------------------------------------------------------------------------
# Cyveyl::RenderGraph — Declarative Frame Graph, Sync2 Barriers, VRAM Aliasing, GpuProfiler
# ---------------------------------------------------------------------------
add_library(CyveylRenderGraph STATIC
    src/graph/GpuProfiler.cpp
    src/graph/RenderGraph.cpp
)
add_library(Cyveyl::RenderGraph ALIAS CyveylRenderGraph)
set_target_properties(CyveylRenderGraph PROPERTIES
    EXPORT_NAME RenderGraph
    DEBUG_POSTFIX "d"
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_compile_features(CyveylRenderGraph PUBLIC cxx_std_20)
target_link_libraries(CyveylRenderGraph PUBLIC Cyveyl::Rhi)
target_compile_definitions(CyveylRenderGraph PRIVATE CYVEYL_LIBRARY_THREADS=$<BOOL:${CYVEYL_LIBRARY_THREADS}>)
target_include_directories(CyveylRenderGraph
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
cyveyl_apply_strict_warnings(CyveylRenderGraph)
cyveyl_apply_sanitizer(CyveylRenderGraph)

# ---------------------------------------------------------------------------
# Cyveyl::Core — GPU-Driven Scene, Cyprisme Streaming, Visibility Buffer, Renderer
# ---------------------------------------------------------------------------
add_library(CyveylCore STATIC
    src/scene/Camera.cpp
    src/scene/GpuScene.cpp
    src/scene/RtScene.cpp
    src/scene/StreamingManager.cpp
    src/scene/SkeletalRefitPipeline.cpp
    src/scene/TextureManager.cpp
    src/scene/OrderedUpload.cpp
    src/scene/VirtualTextures.cpp
    src/renderer/BuiltInHooks.cpp
    src/renderer/LightHistory.cpp
    src/renderer/VisibilityBufferPipeline.cpp
    src/renderer/Renderer.cpp
    src/renderer/FlatBufferPasses.cpp
)
add_library(Cyveyl::Core ALIAS CyveylCore)
target_compile_definitions(CyveylCore PRIVATE CYVEYL_LIBRARY_THREADS=$<BOOL:${CYVEYL_LIBRARY_THREADS}>)
set_target_properties(CyveylCore PROPERTIES
    EXPORT_NAME Core
    DEBUG_POSTFIX "d"
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_compile_features(CyveylCore PUBLIC cxx_std_20)
target_link_libraries(CyveylCore PUBLIC Cyveyl::RenderGraph Cyprisme::Runtime CySkalyr::CySkalyr)
target_include_directories(CyveylCore
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
cyveyl_apply_strict_warnings(CyveylCore)
cyveyl_apply_sanitizer(CyveylCore)

# ---------------------------------------------------------------------------
# Cyveyl::Cyveyl — Umbrella interface target
# ---------------------------------------------------------------------------
add_library(Cyveyl INTERFACE)
add_library(Cyveyl::Cyveyl ALIAS Cyveyl)
target_link_libraries(Cyveyl INTERFACE Cyveyl::Core)
target_compile_definitions(Cyveyl INTERFACE
    CYVEYL_ENABLE_VALIDATION=$<BOOL:${CYVEYL_ENABLE_VALIDATION}>
)

# ---------------------------------------------------------------------------
# Cyveyl::Gltf — Optional glTF 2.0 scene loader (links Cyprisme::Gltf; keeps Cyveyl::Core pure)
# ---------------------------------------------------------------------------
set(CYVEYL_EXPORT_TARGETS CyveylRhi CyveylRenderGraph CyveylCore Cyveyl)
if(TARGET Cyprisme::Gltf)
    add_library(CyveylGltf STATIC
        src/scene/GltfSceneLoader.cpp
    )
    add_library(Cyveyl::Gltf ALIAS CyveylGltf)
    set_target_properties(CyveylGltf PROPERTIES
        EXPORT_NAME Gltf
        DEBUG_POSTFIX "d"
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )
    target_compile_features(CyveylGltf PUBLIC cxx_std_20)
    target_link_libraries(CyveylGltf PUBLIC Cyveyl::Core PRIVATE Cyprisme::Gltf)
    target_include_directories(CyveylGltf
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    cyveyl_apply_strict_warnings(CyveylGltf)
    cyveyl_apply_sanitizer(CyveylGltf)
    list(APPEND CYVEYL_EXPORT_TARGETS CyveylGltf)
endif()

# ---------------------------------------------------------------------------
# Cyveyl::Neural — Experimental neural inference runtime (opt-in, CYVEYL_ENABLE_NEURAL)
# Cross-vendor only: VK_KHR_cooperative_matrix with ScalarF16 / ScalarF32 fallbacks.
# Frozen and separate from the core: no Cyveyl target links it, no Cyveyl header includes it, no
# render pass uses it. Neural rendering goes through the host (Cyngine: CyNNL) and the hooks of
# docs/NeuralHostIntegration.md. Kept unchanged for its op parity tests.
# ---------------------------------------------------------------------------
if(CYVEYL_ENABLE_NEURAL)
    add_library(CyveylNeural STATIC
        src/neural/ReferenceExecutor.cpp
        src/neural/NeuralRuntime.cpp
    )
    add_library(Cyveyl::Neural ALIAS CyveylNeural)
    set_target_properties(CyveylNeural PROPERTIES
        EXPORT_NAME Neural
        DEBUG_POSTFIX "d"
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )
    target_compile_features(CyveylNeural PUBLIC cxx_std_20)
    target_link_libraries(CyveylNeural PUBLIC Cyveyl::Core)
    target_compile_definitions(CyveylNeural PUBLIC CYVEYL_HAS_NEURAL=1)
    target_include_directories(CyveylNeural
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    cyveyl_apply_strict_warnings(CyveylNeural)
    cyveyl_apply_sanitizer(CyveylNeural)
    list(APPEND CYVEYL_EXPORT_TARGETS CyveylNeural)
endif()

# ---------------------------------------------------------------------------
# Install & Package Export
# ---------------------------------------------------------------------------
foreach(_cyveyl_instrumented_target IN LISTS CYVEYL_EXPORT_TARGETS)
    if(NOT _cyveyl_instrumented_target STREQUAL "Cyveyl")
        cyveyl_instrument_target(${_cyveyl_instrumented_target})
    endif()
endforeach()

install(TARGETS ${CYVEYL_EXPORT_TARGETS}
    EXPORT CyveylTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY shaders/ DESTINATION ${CMAKE_INSTALL_DATADIR}/Cyveyl/shaders OPTIONAL)
install(EXPORT CyveylTargets
    NAMESPACE Cyveyl::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Cyveyl
)
# Relocatable package paths (expanded relative to PACKAGE_PREFIX_DIR by @PACKAGE_INIT@)
set(CYVEYL_INSTALL_SHADERS_DIR "${CMAKE_INSTALL_DATADIR}/Cyveyl/shaders")
set(CYVEYL_INSTALL_SPIRV_DIR "${CMAKE_INSTALL_DATADIR}/Cyveyl/spv")
if(TARGET CyveylGltf)
    set(CYVEYL_CONFIG_CYPRISME_COMPONENTS "Runtime Gltf")
else()
    set(CYVEYL_CONFIG_CYPRISME_COMPONENTS "Runtime")
endif()
set(CYVEYL_CONFIG_HAS_SPIRV ${CYVEYL_HAS_SLANGC})
configure_package_config_file(
    cmake/CyveylConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/CyveylConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Cyveyl
    PATH_VARS CYVEYL_INSTALL_SHADERS_DIR CYVEYL_INSTALL_SPIRV_DIR
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/CyveylConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/CyveylConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/CyveylConfigVersion.cmake
    cmake/SlangShaders.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Cyveyl
)
install(DIRECTORY third_party/licenses/ DESTINATION ${CMAKE_INSTALL_DATADIR}/Cyveyl/licenses)
install(FILES LICENSE third_party/manifest.json docs/Licensing.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/Cyveyl
)
install(DIRECTORY Documentation/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/Cyveyl/Documentation OPTIONAL
)

# ---------------------------------------------------------------------------
# Shader Compilation Target (built whenever slangc is available; installed to share/Cyveyl/spv
# so consumers get the exact precompiled SPIR-V; also used by Tests, Measurements, Examples, Sandbox)
# ---------------------------------------------------------------------------
if(CYVEYL_ENABLE_CYNDOF)
    if(NOT EXISTS "${CYNDOF_DIR}/shaders/CyNDOF.slang")
        message(FATAL_ERROR "CYNDOF_DIR needs shaders/CyNDOF.slang")
    endif()
    target_compile_definitions(CyveylCore PUBLIC CYVEYL_ENABLE_CYNDOF=1)
    set(_cyveyl_dof_opts DEFINES CYVEYL_ENABLE_CYNDOF=1)
    set(_cyveyl_dof_include "${CYNDOF_DIR}/shaders")
    set(_cyveyl_dof_dep "${CYNDOF_DIR}/shaders/CyNDOF.slang")
endif()
set(_cyveyl_shader_out_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
set(_cyveyl_shader_includes
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    "${Cyprisme_SHADERS_DIR}"
    "${Cyprisme_SHARED_HEADERS_DIR}"
)
set(_cyveyl_spv_outputs)
set(_cyveyl_spv_test_outputs)
# Path tracers with the host's shader hooks (handoff B8): OfflinePathTracer.cs,
# HardwareRtPathTrace(Ser).rgen and WavefrontTrace.cs.
set(_cyveyl_path_hook_includes ${_cyveyl_shader_includes})
set(_cyveyl_path_hook_defines)
if(CYVEYL_HOST_SHADER_HOOKS_DIR OR CYVEYL_PATH_HOOKS)
    set(_cyveyl_path_hook_defines CYVEYL_PATH_HOOKS=1)
    if(CYVEYL_HOST_SHADER_HOOKS_MODULE)
        if(NOT CYVEYL_HOST_SHADER_HOOKS_DIR)
            message(FATAL_ERROR "CYVEYL_HOST_SHADER_HOOKS_MODULE needs CYVEYL_HOST_SHADER_HOOKS_DIR")
        endif()
        string(REPLACE "." "/" _cyveyl_hooks_module_file "${CYVEYL_HOST_SHADER_HOOKS_MODULE}")
        set(_cyveyl_hooks_module_file "${_cyveyl_hooks_module_file}.slang")
        list(APPEND _cyveyl_path_hook_defines "CYVEYL_PATH_HOOKS_MODULE=${CYVEYL_HOST_SHADER_HOOKS_MODULE}")
        target_compile_definitions(CyveylCore PRIVATE
            CYVEYL_BUILD_HOST_SHADER_HOOKS_MODULE="${CYVEYL_HOST_SHADER_HOOKS_MODULE}")
    else()
        set(_cyveyl_hooks_module_file "cyveyl/hooks/PathHooks.slang")
    endif()
    if(CYVEYL_HOST_SHADER_HOOKS_DIR)
        if(NOT EXISTS "${CYVEYL_HOST_SHADER_HOOKS_DIR}/${_cyveyl_hooks_module_file}")
            message(FATAL_ERROR "CYVEYL_HOST_SHADER_HOOKS_DIR: ${CYVEYL_HOST_SHADER_HOOKS_DIR}/${_cyveyl_hooks_module_file} not found")
        endif()
        list(PREPEND _cyveyl_path_hook_includes "${CYVEYL_HOST_SHADER_HOOKS_DIR}")
    endif()
    # A runtime recompile of these programs (SPIR-V older than a source, hot-reload) must use the
    # same options as this build: the Renderer puts them in its compile requests.
    target_compile_definitions(CyveylCore PRIVATE CYVEYL_BUILD_PATH_HOOKS=1)
    if(CYVEYL_HOST_SHADER_HOOKS_DIR)
        get_filename_component(_cyveyl_host_hooks_dir "${CYVEYL_HOST_SHADER_HOOKS_DIR}" ABSOLUTE)
        target_compile_definitions(CyveylCore PRIVATE
            CYVEYL_BUILD_HOST_SHADER_HOOKS_DIR="${_cyveyl_host_hooks_dir}")
    endif()
elseif(CYVEYL_PATH_HOOKS_COOPVEC)
    message(FATAL_ERROR "CYVEYL_PATH_HOOKS_COOPVEC needs CYVEYL_HOST_SHADER_HOOKS_DIR or CYVEYL_PATH_HOOKS")
endif()
if(CYVEYL_HAS_SLANGC)
    set(_spv_compute "${_cyveyl_shader_out_dir}/ComputeFill.cs.spv")
    set(_spv_vs "${_cyveyl_shader_out_dir}/FullscreenTriangle.vs.spv")
    set(_spv_fs "${_cyveyl_shader_out_dir}/FullscreenTriangle.fs.spv")
    set(_spv_cull "${_cyveyl_shader_out_dir}/ClusterCull.cs.spv")
    set(_spv_hiz "${_cyveyl_shader_out_dir}/HizDownsample.cs.spv")
    set(_spv_cluster_lod_cs "${_cyveyl_shader_out_dir}/ClusterLod.cs.spv")
    set(_spv_vis_vs "${_cyveyl_shader_out_dir}/VisibilityBuffer.vs.spv")
    set(_spv_vis_fs "${_cyveyl_shader_out_dir}/VisibilityBuffer.fs.spv")
    set(_spv_vis_ms "${_cyveyl_shader_out_dir}/VisibilityBuffer.ms.spv")
    set(_spv_vis_mfs "${_cyveyl_shader_out_dir}/VisibilityBufferMesh.fs.spv")
    set(_spv_vis_plain_vs "${_cyveyl_shader_out_dir}/VisibilityBufferPlain.vs.spv")
    set(_spv_vis_plain_fs "${_cyveyl_shader_out_dir}/VisibilityBufferPlain.fs.spv")
    set(_spv_vis_plain_ms "${_cyveyl_shader_out_dir}/VisibilityBufferPlain.ms.spv")
    set(_spv_vis_plain_mfs "${_cyveyl_shader_out_dir}/VisibilityBufferPlainMesh.fs.spv")
    set(_spv_vis_class_cs "${_cyveyl_shader_out_dir}/VisibilityClassDraws.cs.spv")
    set(_spv_dbg_cs "${_cyveyl_shader_out_dir}/DebugVisualize.cs.spv")
    set(_spv_pick_cs "${_cyveyl_shader_out_dir}/PickPixel.cs.spv")
    set(_spv_furnace_cs "${_cyveyl_shader_out_dir}/OpenPbrFurnace.cs.spv")
    set(_spv_shadow_vs "${_cyveyl_shader_out_dir}/Shadows.vs.spv")
    set(_spv_shadow_fs "${_cyveyl_shader_out_dir}/Shadows.fs.spv")
    set(_spv_shadow_tested_vs "${_cyveyl_shader_out_dir}/ShadowsTested.vs.spv")
    set(_spv_shadow_tested_fs "${_cyveyl_shader_out_dir}/ShadowsTested.fs.spv")
    set(_spv_gtao_cs "${_cyveyl_shader_out_dir}/Gtao.cs.spv")
    set(_spv_resolve_cs "${_cyveyl_shader_out_dir}/VisibilityResolve.cs.spv")
    set(_spv_ss_refract_cs "${_cyveyl_shader_out_dir}/ScreenSpaceRefraction.cs.spv")
    set(_spv_vol_inject_cs "${_cyveyl_shader_out_dir}/VolumetricInject.cs.spv")
    set(_spv_vol_accum_cs "${_cyveyl_shader_out_dir}/VolumetricAccumulate.cs.spv")
    set(_spv_vol_comp_cs "${_cyveyl_shader_out_dir}/VolumetricComposite.cs.spv")
    set(_spv_taa_cs "${_cyveyl_shader_out_dir}/Taa.cs.spv")
    set(_spv_autoexp_cs "${_cyveyl_shader_out_dir}/AutoExposure.cs.spv")
    set(_spv_bloom_cs "${_cyveyl_shader_out_dir}/Bloom.cs.spv")
    set(_spv_tonemap_cs "${_cyveyl_shader_out_dir}/ToneMapAgX.cs.spv")
    set(_spv_hybrid_cs "${_cyveyl_shader_out_dir}/HybridLighting.cs.spv")
    set(_spv_offline_pt_cs "${_cyveyl_shader_out_dir}/OfflinePathTracer.cs.spv")
    set(_spv_wf_primary_cs "${_cyveyl_shader_out_dir}/WavefrontPrimary.cs.spv")
    set(_spv_wf_prefix_cs "${_cyveyl_shader_out_dir}/WavefrontBucketPrefix.cs.spv")
    set(_spv_wf_scatter_cs "${_cyveyl_shader_out_dir}/WavefrontBucketScatter.cs.spv")
    set(_spv_restir_di_init_cs "${_cyveyl_shader_out_dir}/RestirDiInitial.cs.spv")
    set(_spv_restir_select_nb_cs "${_cyveyl_shader_out_dir}/RestirSelectNeighbours.cs.spv")
    set(_spv_restir_di_reuse_cs "${_cyveyl_shader_out_dir}/RestirDiReuse.cs.spv")
    set(_spv_wf_trace_cs "${_cyveyl_shader_out_dir}/WavefrontTrace.cs.spv")
    set(_spv_restir_gi_reuse_cs "${_cyveyl_shader_out_dir}/RestirGiReuse.cs.spv")
    set(_spv_restir_gi_dup_cs "${_cyveyl_shader_out_dir}/RestirGiDuplication.cs.spv")
    set(_spv_restir_pt_init_cs "${_cyveyl_shader_out_dir}/RestirPtInitialTemporal.cs.spv")
    set(_spv_restir_pt_shift_cs "${_cyveyl_shader_out_dir}/RestirPtSpatialShift.cs.spv")
    set(_spv_restir_pt_resample_cs "${_cyveyl_shader_out_dir}/RestirPtSpatialResample.cs.spv")
    set(_spv_svgf_temporal_cs "${_cyveyl_shader_out_dir}/SvgfTemporal.cs.spv")
    set(_spv_svgf_atrous_cs "${_cyveyl_shader_out_dir}/SvgfAtrous.cs.spv")
    set(_spv_dag_cut_cs "${_cyveyl_shader_out_dir}/DagCutGpu.cs.spv")
    set(_spv_skin_verts_cs "${_cyveyl_shader_out_dir}/SkinVertices.cs.spv")
    set(_spv_refit_bounds_cs "${_cyveyl_shader_out_dir}/RefitMeshletBounds.cs.spv")
    set(_spv_ibl_irr_cs "${_cyveyl_shader_out_dir}/IblPrefilterIrradiance.cs.spv")
    set(_spv_ibl_spec_cs "${_cyveyl_shader_out_dir}/IblPrefilterSpecular.cs.spv")
    set(_spv_cluster_lights_cs "${_cyveyl_shader_out_dir}/ClusteredLights.cs.spv")
    set(_spv_motion_blur_cs "${_cyveyl_shader_out_dir}/MotionBlur.cs.spv")
    set(_spv_flat_to_buffer_cs "${_cyveyl_shader_out_dir}/FlatBufferToBuffer.cs.spv")
    set(_spv_flat_to_texture_cs "${_cyveyl_shader_out_dir}/FlatBufferToTexture.cs.spv")
    set(_spv_dof_cs "${_cyveyl_shader_out_dir}/DepthOfField.cs.spv")
    set(_spv_massive_cull_cs "${_cyveyl_shader_out_dir}/MassiveInstanceCull.cs.spv")
    set(_spv_massive_retest_cs "${_cyveyl_shader_out_dir}/MassiveInstanceRetest.cs.spv")
    set(_spv_massive_shadow_cs "${_cyveyl_shader_out_dir}/MassiveShadowCull.cs.spv")
    set(_spv_shadow_cull_cs "${_cyveyl_shader_out_dir}/ShadowCull.cs.spv")
    set(_spv_vsm_mark_cs "${_cyveyl_shader_out_dir}/VsmMarkPages.cs.spv")
    set(_spv_vsm_alloc_cs "${_cyveyl_shader_out_dir}/VsmAllocatePages.cs.spv")
    set(_spv_vsm_draws_cs "${_cyveyl_shader_out_dir}/VsmBuildDraws.cs.spv")
    set(_spv_vsm_vs "${_cyveyl_shader_out_dir}/VsmShadowDepth.vs.spv")
    set(_spv_vsm_fs "${_cyveyl_shader_out_dir}/VsmShadowDepth.fs.spv")
    set(_spv_ddgi_trace_cs "${_cyveyl_shader_out_dir}/DdgiTraceProbes.cs.spv")
    set(_spv_ddgi_irr_cs "${_cyveyl_shader_out_dir}/DdgiUpdateIrradiance.cs.spv")
    set(_spv_ddgi_vis_cs "${_cyveyl_shader_out_dir}/DdgiUpdateVisibility.cs.spv")
    set(_spv_hwrt_rgen "${_cyveyl_shader_out_dir}/HardwareRtPathTrace.rgen.spv")
    set(_spv_hwrt_rgen_ser "${_cyveyl_shader_out_dir}/HardwareRtPathTraceSer.rgen.spv")
    set(_spv_hwrt_rahit "${_cyveyl_shader_out_dir}/HardwareRtAlphaTest.rahit.spv")
    set(_spv_hwrt_sh_rahit "${_cyveyl_shader_out_dir}/HardwareRtShadowAlphaTest.rahit.spv")
    set(_spv_hwrt_rchit "${_cyveyl_shader_out_dir}/HardwareRtHit.rchit.spv")
    set(_spv_hwrt_rmiss "${_cyveyl_shader_out_dir}/HardwareRtMiss.rmiss.spv")
    set(_spv_hwrt_sh_rchit "${_cyveyl_shader_out_dir}/HardwareRtShadow.rchit.spv")
    set(_spv_hwrt_sh_rmiss "${_cyveyl_shader_out_dir}/HardwareRtShadowMiss.rmiss.spv")
    set(_spv_fsr_up_cs "${_cyveyl_shader_out_dir}/FsrTemporalUpscale.cs.spv")
    set(_spv_fsr_rcas_cs "${_cyveyl_shader_out_dir}/FsrRcasSharpen.cs.spv")
    set(_spv_jb_temp_cs "${_cyveyl_shader_out_dir}/JointBilateralTemporal.cs.spv")
    set(_spv_jb_spat_cs "${_cyveyl_shader_out_dir}/JointBilateralSpatial.cs.spv")
    set(_spv_wboit_vs "${_cyveyl_shader_out_dir}/WboitAccum.vs.spv")
    set(_spv_wboit_fs "${_cyveyl_shader_out_dir}/WboitAccum.fs.spv")
    set(_spv_wboit_comp_cs "${_cyveyl_shader_out_dir}/WboitComposite.cs.spv")
    set(_spv_ext_sim_cs "${_cyveyl_shader_out_dir}/ExtHookSim.cs.spv")
    set(_spv_ext_quad_vs "${_cyveyl_shader_out_dir}/ExtHookQuad.vs.spv")
    set(_spv_ext_quad_fs "${_cyveyl_shader_out_dir}/ExtHookQuad.fs.spv")
    set(_spv_ol_capture_cs "${_cyveyl_shader_out_dir}/OpaqueLightingCapture.cs.spv")
    set(_spv_ol_paint_cs "${_cyveyl_shader_out_dir}/OpaqueLightingPaint.cs.spv")
    set(_spv_motion_probe_cs "${_cyveyl_shader_out_dir}/MotionProbe.cs.spv")
    set(_spv_stereo_vs "${_cyveyl_shader_out_dir}/StereoMultiview.vs.spv")
    set(_spv_stereo_fs "${_cyveyl_shader_out_dir}/StereoMultiview.fs.spv")
    set(_spv_stereo_tm_cs "${_cyveyl_shader_out_dir}/StereoToneMap.cs.spv")
    set(_spv_vis_motion_cs "${_cyveyl_shader_out_dir}/VisibilityMotion.cs.spv")
    set(_spv_vis_sky_motion_cs "${_cyveyl_shader_out_dir}/VisibilitySkyMotion.cs.spv")
    set(_spv_fwd_sort_cs "${_cyveyl_shader_out_dir}/ForwardLightSort.cs.spv")
    set(_spv_fwd_bins_cs "${_cyveyl_shader_out_dir}/ForwardDepthBins.cs.spv")
    set(_spv_fwd_tiles_cs "${_cyveyl_shader_out_dir}/ForwardTileCull.cs.spv")
    set(_spv_fwd_vs "${_cyveyl_shader_out_dir}/ForwardPlus.vs.spv")
    set(_spv_fwd_fs "${_cyveyl_shader_out_dir}/ForwardPlus.fs.spv")
    set(_spv_fwd_wave_fs "${_cyveyl_shader_out_dir}/ForwardPlusWave.fs.spv")
    set(_spv_fwd_sky_vs "${_cyveyl_shader_out_dir}/ForwardSky.vs.spv")
    set(_spv_fwd_sky_fs "${_cyveyl_shader_out_dir}/ForwardSky.fs.spv")
    set(_spv_fwd_st_tiles_cs "${_cyveyl_shader_out_dir}/ForwardTileCullStereo.cs.spv")
    set(_spv_fwd_st_vs "${_cyveyl_shader_out_dir}/ForwardPlusStereo.vs.spv")
    set(_spv_fwd_st_fs "${_cyveyl_shader_out_dir}/ForwardPlusStereo.fs.spv")
    set(_spv_fwd_st_wave_fs "${_cyveyl_shader_out_dir}/ForwardPlusStereoWave.fs.spv")
    set(_spv_fwd_st_sky_fs "${_cyveyl_shader_out_dir}/ForwardSkyStereo.fs.spv")
    set(_spv_cull_p1_cs "${_cyveyl_shader_out_dir}/ClusterCullPass1.cs.spv")
    set(_spv_cull_p2_cs "${_cyveyl_shader_out_dir}/ClusterCullPass2.cs.spv")
    set(_spv_ssr_cs "${_cyveyl_shader_out_dir}/HizSsr.cs.spv")
    set(_spv_mipfb_cs "${_cyveyl_shader_out_dir}/MipFeedback.cs.spv")
    set(_spv_vtfb_cs "${_cyveyl_shader_out_dir}/VirtualTextureFeedback.cs.spv")
    set(_spv_ae_hist_cs "${_cyveyl_shader_out_dir}/AutoExposureHistogram.cs.spv")
    set(_spv_ae_red_cs "${_cyveyl_shader_out_dir}/AutoExposureReduce.cs.spv")
    set(_spv_lightshafts_cs "${_cyveyl_shader_out_dir}/LightShafts.cs.spv")
    set(_spv_fxaa_lens_cs "${_cyveyl_shader_out_dir}/FxaaLensFx.cs.spv")
    set(_spv_frame_guides_cs "${_cyveyl_shader_out_dir}/FrameGuides.cs.spv")
    set(_spv_copy_texture_cs "${_cyveyl_shader_out_dir}/CopyTexture.cs.spv")

    set(_common_shader_deps
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Camera.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Sampling.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/SceneData.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Units.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Lights.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/SurfaceFrame.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/ToneMapping.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/FrameData.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/ClusterCullCommon.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/SlabInterface.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/OpenPbrBsdf.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/MaterialSampling.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/VirtualTexture.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/MaterialEval.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/OpaqueShading.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ShadowCommon.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ShadowCasters.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/atmosphere/SkyAndMultiScale.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/lighting/LtcAreaLight.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/lighting/DdgiCommon.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RayQueryCommon.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/WavefrontCommon.slang"
    )

    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/cyveyl/tests/ComputeFill.slang" ENTRY csMain STAGE compute OUTPUT "${_spv_compute}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang")
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/cyveyl/tests/FullscreenTriangle.slang" ENTRY vsMain STAGE vertex OUTPUT "${_spv_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang")
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/cyveyl/tests/FullscreenTriangle.slang" ENTRY fsMain STAGE fragment OUTPUT "${_spv_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang")
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/ClusterCull.slang" ENTRY csClusterCull STAGE compute OUTPUT "${_spv_cull}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/ClusterCull.slang" ENTRY csHizDownsample STAGE compute OUTPUT "${_spv_hiz}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY vsVisBuffer STAGE vertex OUTPUT "${_spv_vis_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY fsVisBuffer STAGE fragment OUTPUT "${_spv_vis_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY msVisBuffer STAGE mesh OUTPUT "${_spv_vis_ms}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY fsVisBufferMesh STAGE fragment OUTPUT "${_spv_vis_mfs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY vsVisBufferPlain STAGE vertex OUTPUT "${_spv_vis_plain_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY fsVisBufferPlain STAGE fragment OUTPUT "${_spv_vis_plain_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY msVisBufferPlain STAGE mesh OUTPUT "${_spv_vis_plain_ms}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY fsVisBufferPlainMesh STAGE fragment OUTPUT "${_spv_vis_plain_mfs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY csClassDraws STAGE compute OUTPUT "${_spv_vis_class_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY csDebugVisualize STAGE compute OUTPUT "${_spv_dbg_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY csPickPixel STAGE compute OUTPUT "${_spv_pick_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/OpenPbrBsdf.slang" ENTRY csFurnaceTest STAGE compute OUTPUT "${_spv_furnace_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Shadows.slang" ENTRY vsShadowDepth STAGE vertex OUTPUT "${_spv_shadow_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Shadows.slang" ENTRY fsShadowDepth STAGE fragment OUTPUT "${_spv_shadow_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Shadows.slang" ENTRY vsShadowDepthTested STAGE vertex OUTPUT "${_spv_shadow_tested_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Shadows.slang" ENTRY fsShadowDepthTested STAGE fragment OUTPUT "${_spv_shadow_tested_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Gtao.slang" ENTRY csGtao STAGE compute OUTPUT "${_spv_gtao_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/VisibilityResolve.slang" ENTRY csVisibilityResolve STAGE compute OUTPUT "${_spv_resolve_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ScreenSpaceRefraction.slang" ENTRY csScreenSpaceRefraction STAGE compute OUTPUT "${_spv_ss_refract_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/atmosphere/VolumetricFog.slang" ENTRY csVolumetricInject STAGE compute OUTPUT "${_spv_vol_inject_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/atmosphere/VolumetricFog.slang" ENTRY csVolumetricAccumulate STAGE compute OUTPUT "${_spv_vol_accum_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/atmosphere/VolumetricFog.slang" ENTRY csVolumetricComposite STAGE compute OUTPUT "${_spv_vol_comp_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/Taa.slang" ENTRY csTaa STAGE compute OUTPUT "${_spv_taa_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/AutoExposure.slang" ENTRY csAutoExposure STAGE compute OUTPUT "${_spv_autoexp_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/Bloom.slang" ENTRY csBloom STAGE compute OUTPUT "${_spv_bloom_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/ToneMapAgX.slang" ENTRY csToneMapAgX STAGE compute OUTPUT "${_spv_tonemap_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/HybridLighting.slang" ENTRY csHybridLighting STAGE compute OUTPUT "${_spv_hybrid_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/OfflinePathTracer.slang" ENTRY csOfflinePathTrace STAGE compute OUTPUT "${_spv_offline_pt_cs}" INCLUDE_DIRS ${_cyveyl_path_hook_includes} DEPENDS ${_common_shader_deps} DEFINES ${_cyveyl_path_hook_defines})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/WavefrontPrimary.slang" ENTRY csWavefrontPrimary STAGE compute OUTPUT "${_spv_wf_primary_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/WavefrontPrimary.slang" ENTRY csWavefrontBucketPrefix STAGE compute OUTPUT "${_spv_wf_prefix_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/WavefrontPrimary.slang" ENTRY csWavefrontBucketScatter STAGE compute OUTPUT "${_spv_wf_scatter_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    set(_restir_shader_deps ${_common_shader_deps}
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/LightHistory.slang")
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirDi.slang" ENTRY csRestirDiInitial STAGE compute OUTPUT "${_spv_restir_di_init_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_restir_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirDi.slang" ENTRY csRestirSelectNeighbours STAGE compute OUTPUT "${_spv_restir_select_nb_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_restir_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirDi.slang" ENTRY csRestirDiSpatioTemporal STAGE compute OUTPUT "${_spv_restir_di_reuse_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_restir_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/WavefrontTrace.slang" ENTRY csWavefrontTrace STAGE compute OUTPUT "${_spv_wf_trace_cs}" INCLUDE_DIRS ${_cyveyl_path_hook_includes} DEPENDS ${_common_shader_deps} DEFINES ${_cyveyl_path_hook_defines})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirGi.slang" ENTRY csRestirGiReuse STAGE compute OUTPUT "${_spv_restir_gi_reuse_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_restir_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirGi.slang" ENTRY csRestirGiDuplication STAGE compute OUTPUT "${_spv_restir_gi_dup_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_restir_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirPt.slang" ENTRY csRestirPtInitialTemporal STAGE compute OUTPUT "${_spv_restir_pt_init_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_restir_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirPt.slang" ENTRY csRestirPtSpatialShift STAGE compute OUTPUT "${_spv_restir_pt_shift_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_restir_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirPt.slang" ENTRY csRestirPtSpatialResample STAGE compute OUTPUT "${_spv_restir_pt_resample_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_restir_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/denoise/Svfg.slang" ENTRY csSvgfTemporal STAGE compute OUTPUT "${_spv_svgf_temporal_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/denoise/Svfg.slang" ENTRY csSvgfAtrous STAGE compute OUTPUT "${_spv_svgf_atrous_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/DagCutGpu.slang" ENTRY csDagCutSelect STAGE compute OUTPUT "${_spv_dag_cut_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/SkinningAndRefit.slang" ENTRY csSkinVertices STAGE compute OUTPUT "${_spv_skin_verts_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/SkinningAndRefit.slang" ENTRY csRefitMeshletBounds STAGE compute OUTPUT "${_spv_refit_bounds_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/atmosphere/IblPrefilter.slang" ENTRY csPrefilterIrradiance STAGE compute OUTPUT "${_spv_ibl_irr_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/atmosphere/IblPrefilter.slang" ENTRY csPrefilterSpecular STAGE compute OUTPUT "${_spv_ibl_spec_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ClusteredLights.slang" ENTRY csClusterLightCull STAGE compute OUTPUT "${_spv_cluster_lights_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/MotionBlur.slang" ENTRY csMotionBlur STAGE compute OUTPUT "${_spv_motion_blur_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/interop/FlatBuffer.slang" ENTRY csTextureToFlatBuffer STAGE compute OUTPUT "${_spv_flat_to_buffer_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/interop/FlatBuffer.slang" ENTRY csFlatBufferToTexture STAGE compute OUTPUT "${_spv_flat_to_texture_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/DepthOfField.slang" ENTRY csDepthOfField STAGE compute OUTPUT "${_spv_dof_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} ${_cyveyl_dof_include} DEPENDS ${_common_shader_deps} ${_cyveyl_dof_dep} ${_cyveyl_dof_opts})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/MassiveInstancing.slang" ENTRY csMassiveInstanceCull STAGE compute OUTPUT "${_spv_massive_cull_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/MassiveInstancing.slang" ENTRY csMassiveInstanceRetest STAGE compute OUTPUT "${_spv_massive_retest_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/MassiveInstancing.slang" ENTRY csMassiveShadowCull STAGE compute OUTPUT "${_spv_massive_shadow_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/ClusterLod.slang" ENTRY csClusterLod STAGE compute OUTPUT "${_spv_cluster_lod_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ShadowCull.slang" ENTRY csShadowCull STAGE compute OUTPUT "${_spv_shadow_cull_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/VirtualShadowMap.slang" ENTRY csVsmMarkPages STAGE compute OUTPUT "${_spv_vsm_mark_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/VirtualShadowMap.slang" ENTRY csVsmAllocatePages STAGE compute OUTPUT "${_spv_vsm_alloc_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/VirtualShadowMap.slang" ENTRY csVsmBuildDraws STAGE compute OUTPUT "${_spv_vsm_draws_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/VirtualShadowMap.slang" ENTRY vsVsmShadowDepth STAGE vertex OUTPUT "${_spv_vsm_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/VirtualShadowMap.slang" ENTRY fsVsmShadowDepth STAGE fragment OUTPUT "${_spv_vsm_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/lighting/Ddgi.slang" ENTRY csDdgiTraceProbes STAGE compute OUTPUT "${_spv_ddgi_trace_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/lighting/Ddgi.slang" ENTRY csDdgiUpdateIrradiance STAGE compute OUTPUT "${_spv_ddgi_irr_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/lighting/Ddgi.slang" ENTRY csDdgiUpdateVisibility STAGE compute OUTPUT "${_spv_ddgi_vis_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    # Ray-gen compiled twice: portable variant (plain TraceRay, spvRayTracingKHR only -> valid on every
    # VK_KHR_ray_tracing_pipeline device) and the SER variant (HitObject + ReorderThread, requires
    # VK_NV_ray_tracing_invocation_reorder). Same entry point name in both modules.
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/HardwareRtPathTracer.slang" ENTRY rgHardwareRtPathTrace STAGE raygeneration OUTPUT "${_spv_hwrt_rgen}" INCLUDE_DIRS ${_cyveyl_path_hook_includes} DEPENDS ${_common_shader_deps} DEFINES ${_cyveyl_path_hook_defines} CAPABILITIES spvRayTracingKHR)
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/HardwareRtPathTracer.slang" ENTRY rgHardwareRtPathTrace STAGE raygeneration OUTPUT "${_spv_hwrt_rgen_ser}" INCLUDE_DIRS ${_cyveyl_path_hook_includes} DEPENDS ${_common_shader_deps} DEFINES CYVEYL_HW_SER=1 ${_cyveyl_path_hook_defines} CAPABILITIES spvRayTracingKHR+spvShaderInvocationReorderNV)
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/HardwareRtPathTracer.slang" ENTRY ahHardwareRtAlphaTest STAGE anyhit OUTPUT "${_spv_hwrt_rahit}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps} CAPABILITIES spvRayTracingKHR)
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/HardwareRtPathTracer.slang" ENTRY ahHardwareRtShadowAlphaTest STAGE anyhit OUTPUT "${_spv_hwrt_sh_rahit}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps} CAPABILITIES spvRayTracingKHR)
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/HardwareRtPathTracer.slang" ENTRY chHardwareRtHit STAGE closesthit OUTPUT "${_spv_hwrt_rchit}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps} CAPABILITIES spvRayTracingKHR)
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/HardwareRtPathTracer.slang" ENTRY msHardwareRtMiss STAGE miss OUTPUT "${_spv_hwrt_rmiss}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps} CAPABILITIES spvRayTracingKHR)
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/HardwareRtPathTracer.slang" ENTRY chHardwareRtShadow STAGE closesthit OUTPUT "${_spv_hwrt_sh_rchit}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps} CAPABILITIES spvRayTracingKHR)
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/HardwareRtPathTracer.slang" ENTRY msHardwareRtShadowMiss STAGE miss OUTPUT "${_spv_hwrt_sh_rmiss}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps} CAPABILITIES spvRayTracingKHR)
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/FsrStyleUpscaler.slang" ENTRY csTemporalSuperRes STAGE compute OUTPUT "${_spv_fsr_up_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/FsrStyleUpscaler.slang" ENTRY csRcasSharpen STAGE compute OUTPUT "${_spv_fsr_rcas_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/denoise/JointBilateralDenoiser.slang" ENTRY csJointBilateralTemporal STAGE compute OUTPUT "${_spv_jb_temp_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/denoise/JointBilateralDenoiser.slang" ENTRY csJointBilateralSpatial STAGE compute OUTPUT "${_spv_jb_spat_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Wboit.slang" ENTRY vsWboitAccum STAGE vertex OUTPUT "${_spv_wboit_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Wboit.slang" ENTRY fsWboitAccum STAGE fragment OUTPUT "${_spv_wboit_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Wboit.slang" ENTRY csWboitComposite STAGE compute OUTPUT "${_spv_wboit_comp_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/cyveyl/tests/ExtensionHookTest.slang" ENTRY csExtParticleSim STAGE compute OUTPUT "${_spv_ext_sim_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/cyveyl/tests/ExtensionHookTest.slang" ENTRY vsExtParticleQuad STAGE vertex OUTPUT "${_spv_ext_quad_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/cyveyl/tests/ExtensionHookTest.slang" ENTRY fsExtParticleQuad STAGE fragment OUTPUT "${_spv_ext_quad_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/cyveyl/tests/MotionProbe.slang" ENTRY csMotionProbe STAGE compute OUTPUT "${_spv_motion_probe_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang")
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/cyveyl/tests/OpaqueLightingTest.slang" ENTRY csCaptureFrame STAGE compute OUTPUT "${_spv_ol_capture_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang")
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/cyveyl/tests/OpaqueLightingTest.slang" ENTRY csPaintSurfaces STAGE compute OUTPUT "${_spv_ol_paint_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang")
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/StereoMultiview.slang" ENTRY vsStereoMultiview STAGE vertex OUTPUT "${_spv_stereo_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/StereoMultiview.slang" ENTRY fsStereoMultiview STAGE fragment OUTPUT "${_spv_stereo_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/StereoMultiview.slang" ENTRY csStereoToneMap STAGE compute OUTPUT "${_spv_stereo_tm_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/VisibilityResolve.slang" ENTRY csVisibilityMotion STAGE compute OUTPUT "${_spv_vis_motion_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/VisibilityResolve.slang" ENTRY csVisibilitySkyMotion STAGE compute OUTPUT "${_spv_vis_sky_motion_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY csForwardLightSort STAGE compute OUTPUT "${_spv_fwd_sort_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY csForwardDepthBins STAGE compute OUTPUT "${_spv_fwd_bins_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY csForwardTileCull STAGE compute OUTPUT "${_spv_fwd_tiles_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY vsForwardPlus STAGE vertex OUTPUT "${_spv_fwd_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY fsForwardPlus STAGE fragment OUTPUT "${_spv_fwd_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY fsForwardPlusWave STAGE fragment OUTPUT "${_spv_fwd_wave_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY vsForwardSky STAGE vertex OUTPUT "${_spv_fwd_sky_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY fsForwardSky STAGE fragment OUTPUT "${_spv_fwd_sky_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY csForwardTileCullStereo STAGE compute OUTPUT "${_spv_fwd_st_tiles_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY vsForwardPlusStereo STAGE vertex OUTPUT "${_spv_fwd_st_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY fsForwardPlusStereo STAGE fragment OUTPUT "${_spv_fwd_st_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY fsForwardPlusStereoWave STAGE fragment OUTPUT "${_spv_fwd_st_wave_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/ForwardPlus.slang" ENTRY fsForwardSkyStereo STAGE fragment OUTPUT "${_spv_fwd_st_sky_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/ClusterCull.slang" ENTRY csClusterCullPass1 STAGE compute OUTPUT "${_spv_cull_p1_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/ClusterCull.slang" ENTRY csClusterCullPass2Retest STAGE compute OUTPUT "${_spv_cull_p2_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/HizSsr.slang" ENTRY csHizSsr STAGE compute OUTPUT "${_spv_ssr_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/scene/MipFeedback.slang" ENTRY csTextureMipFeedback STAGE compute OUTPUT "${_spv_mipfb_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/VirtualTextureFeedback.slang" ENTRY csVirtualTextureFeedback STAGE compute OUTPUT "${_spv_vtfb_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/AutoExposure.slang" ENTRY csAutoExposureHistogram STAGE compute OUTPUT "${_spv_ae_hist_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/AutoExposure.slang" ENTRY csAutoExposureReduce STAGE compute OUTPUT "${_spv_ae_red_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/CinematicPostFx.slang" ENTRY csLightShafts STAGE compute OUTPUT "${_spv_lightshafts_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/CinematicPostFx.slang" ENTRY csFxaaAndLensFx STAGE compute OUTPUT "${_spv_fxaa_lens_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/FrameGuides.slang" ENTRY csFrameGuides STAGE compute OUTPUT "${_spv_frame_guides_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/CopyTexture.slang" ENTRY csCopyTexture STAGE compute OUTPUT "${_spv_copy_texture_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})

    # Hooked path tracers (handoff B1 / B8): the VK_NV_cooperative_vector variants
    # (<name>.coopvec.spv, CYVEYL_PATH_HOOKS_COOPVEC) and, for tests/PathHooksRegression.cpp, the
    # same programs built with the test's hooks module (tests/shaders/pathhooks, not installed).
    set(_cyveyl_path_hook_programs
        "OfflinePathTracer.cs|OfflinePathTracer.slang|csOfflinePathTrace|compute||"
        "WavefrontTrace.cs|WavefrontTrace.slang|csWavefrontTrace|compute||"
        "HardwareRtPathTrace.rgen|HardwareRtPathTracer.slang|rgHardwareRtPathTrace|raygeneration|spvRayTracingKHR|"
        "HardwareRtPathTraceSer.rgen|HardwareRtPathTracer.slang|rgHardwareRtPathTrace|raygeneration|spvRayTracingKHR+spvShaderInvocationReorderNV|CYVEYL_HW_SER=1")
    function(_cyveyl_compile_path_hook_variants out_dir suffix includes defines coopvec out_var)
        set(_outs)
        foreach(_prog IN LISTS _cyveyl_path_hook_programs)
            string(REPLACE "|" ";" _f "${_prog}")
            list(GET _f 0 _name)
            list(GET _f 1 _src)
            list(GET _f 2 _entry)
            list(GET _f 3 _stage)
            list(GET _f 4 _caps)
            list(GET _f 5 _defs)
            set(_all_defs ${defines})
            if(_defs)
                list(APPEND _all_defs ${_defs})
            endif()
            if(coopvec)
                list(APPEND _all_defs CYVEYL_COOPVEC=1)
                if(_caps)
                    set(_caps "${_caps}+spvCooperativeVectorNV")
                else()
                    set(_caps spvCooperativeVectorNV)
                endif()
            endif()
            set(_out "${out_dir}/${_name}${suffix}.spv")
            if(_caps)
                cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/${_src}"
                    ENTRY ${_entry} STAGE ${_stage} OUTPUT "${_out}" INCLUDE_DIRS ${includes}
                    DEPENDS ${_common_shader_deps} DEFINES ${_all_defs} CAPABILITIES ${_caps})
            else()
                cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/${_src}"
                    ENTRY ${_entry} STAGE ${_stage} OUTPUT "${_out}" INCLUDE_DIRS ${includes}
                    DEPENDS ${_common_shader_deps} DEFINES ${_all_defs})
            endif()
            list(APPEND _outs "${_out}")
        endforeach()
        set(${out_var} ${_outs} PARENT_SCOPE)
    endfunction()
    if(CYVEYL_PATH_HOOKS_COOPVEC)
        _cyveyl_compile_path_hook_variants("${_cyveyl_shader_out_dir}" ".coopvec"
            "${_cyveyl_path_hook_includes}" "${_cyveyl_path_hook_defines}" TRUE _coopvec_outs)
        list(APPEND _cyveyl_spv_outputs ${_coopvec_outs})
    endif()
    set(_cyveyl_hook_test_includes "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/pathhooks" ${_cyveyl_shader_includes})
    set(_cyveyl_hook_test_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders-pathhooks-test")
    _cyveyl_compile_path_hook_variants("${_cyveyl_hook_test_dir}" ""
        "${_cyveyl_hook_test_includes}" "CYVEYL_PATH_HOOKS=1" FALSE _hook_test_outs)
    _cyveyl_compile_path_hook_variants("${_cyveyl_hook_test_dir}" ".coopvec"
        "${_cyveyl_hook_test_includes}" "CYVEYL_PATH_HOOKS=1" TRUE _hook_test_coopvec_outs)
    list(APPEND _cyveyl_spv_test_outputs ${_hook_test_outs} ${_hook_test_coopvec_outs})
    # The same hooks module chosen by name (CYVEYL_PATH_HOOKS_MODULE), Cyveyl's shaders first in the
    # include path: what a host does with Renderer::setPathTracerSpvDir().
    _cyveyl_compile_path_hook_variants("${CMAKE_CURRENT_BINARY_DIR}/shaders-pathhooks-named" ""
        "${_cyveyl_shader_includes};${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/pathhooks/cyveyl/hooks"
        "CYVEYL_PATH_HOOKS=1;CYVEYL_PATH_HOOKS_MODULE=PathHooks" FALSE _hook_named_outs)
    list(APPEND _cyveyl_spv_test_outputs ${_hook_named_outs})

    list(APPEND _cyveyl_spv_test_outputs
        "${_spv_compute}" "${_spv_vs}" "${_spv_fs}"
        "${_spv_ext_sim_cs}" "${_spv_ext_quad_vs}" "${_spv_ext_quad_fs}"
        "${_spv_motion_probe_cs}"
        "${_spv_ol_capture_cs}" "${_spv_ol_paint_cs}"
    )
    list(APPEND _cyveyl_spv_outputs
        "${_spv_cull}" "${_spv_hiz}"
        "${_spv_vis_vs}" "${_spv_vis_fs}"
        "${_spv_vis_ms}" "${_spv_vis_mfs}"
        "${_spv_vis_plain_vs}" "${_spv_vis_plain_fs}" "${_spv_vis_plain_ms}" "${_spv_vis_plain_mfs}" "${_spv_vis_class_cs}"
        "${_spv_dbg_cs}" "${_spv_pick_cs}"
        "${_spv_furnace_cs}"
        "${_spv_shadow_vs}" "${_spv_shadow_fs}" "${_spv_shadow_tested_vs}" "${_spv_shadow_tested_fs}"
        "${_spv_gtao_cs}" "${_spv_resolve_cs}"
        "${_spv_ss_refract_cs}"
        "${_spv_vol_inject_cs}" "${_spv_vol_accum_cs}" "${_spv_vol_comp_cs}"
        "${_spv_taa_cs}" "${_spv_autoexp_cs}"
        "${_spv_bloom_cs}" "${_spv_tonemap_cs}"
        "${_spv_hybrid_cs}" "${_spv_offline_pt_cs}"
        "${_spv_wf_primary_cs}" "${_spv_wf_prefix_cs}" "${_spv_wf_scatter_cs}"
        "${_spv_restir_di_init_cs}" "${_spv_restir_select_nb_cs}" "${_spv_restir_di_reuse_cs}"
        "${_spv_wf_trace_cs}" "${_spv_restir_gi_reuse_cs}" "${_spv_restir_gi_dup_cs}"
        "${_spv_restir_pt_init_cs}" "${_spv_restir_pt_shift_cs}" "${_spv_restir_pt_resample_cs}"
        "${_spv_svgf_temporal_cs}" "${_spv_svgf_atrous_cs}"
        "${_spv_dag_cut_cs}" "${_spv_skin_verts_cs}" "${_spv_refit_bounds_cs}"
        "${_spv_ibl_irr_cs}" "${_spv_ibl_spec_cs}"
        "${_spv_cluster_lights_cs}" "${_spv_motion_blur_cs}" "${_spv_dof_cs}"
        "${_spv_flat_to_buffer_cs}" "${_spv_flat_to_texture_cs}"
        "${_spv_massive_cull_cs}" "${_spv_massive_retest_cs}" "${_spv_massive_shadow_cs}" "${_spv_shadow_cull_cs}"
        "${_spv_cluster_lod_cs}"
        "${_spv_vsm_mark_cs}" "${_spv_vsm_alloc_cs}" "${_spv_vsm_draws_cs}" "${_spv_vsm_vs}" "${_spv_vsm_fs}"
        "${_spv_ddgi_trace_cs}" "${_spv_ddgi_irr_cs}" "${_spv_ddgi_vis_cs}"
        "${_spv_hwrt_rgen}" "${_spv_hwrt_rgen_ser}" "${_spv_hwrt_rchit}" "${_spv_hwrt_rmiss}" "${_spv_hwrt_sh_rchit}" "${_spv_hwrt_sh_rmiss}"
        "${_spv_hwrt_rahit}" "${_spv_hwrt_sh_rahit}"
        "${_spv_fsr_up_cs}" "${_spv_fsr_rcas_cs}"
        "${_spv_jb_temp_cs}" "${_spv_jb_spat_cs}"
        "${_spv_wboit_vs}" "${_spv_wboit_fs}" "${_spv_wboit_comp_cs}"
        "${_spv_stereo_vs}" "${_spv_stereo_fs}" "${_spv_stereo_tm_cs}"
        "${_spv_vis_motion_cs}" "${_spv_vis_sky_motion_cs}" "${_spv_fwd_sort_cs}" "${_spv_fwd_bins_cs}" "${_spv_fwd_tiles_cs}"
        "${_spv_fwd_vs}" "${_spv_fwd_fs}" "${_spv_fwd_wave_fs}" "${_spv_fwd_sky_vs}" "${_spv_fwd_sky_fs}"
        "${_spv_fwd_st_tiles_cs}" "${_spv_fwd_st_vs}" "${_spv_fwd_st_fs}" "${_spv_fwd_st_wave_fs}" "${_spv_fwd_st_sky_fs}"
        "${_spv_cull_p1_cs}" "${_spv_cull_p2_cs}"
        "${_spv_ssr_cs}" "${_spv_mipfb_cs}" "${_spv_vtfb_cs}"
        "${_spv_ae_hist_cs}" "${_spv_ae_red_cs}"
        "${_spv_lightshafts_cs}" "${_spv_fxaa_lens_cs}" "${_spv_frame_guides_cs}" "${_spv_copy_texture_cs}"
    )

    # Cyveyl Neural kernels (opt-in): one SPIR-V per op and storage variant.
    if(CYVEYL_ENABLE_NEURAL)
        set(_nn_dir "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/neural")
        set(_nn_deps "${_nn_dir}/NnCommon.slang")
        foreach(_nn_prec F32 F16)
            set(_nn_defines)
            if(_nn_prec STREQUAL "F16")
                set(_nn_defines DEFINES CYV_NN_F16=1)
            endif()
            set(_nn_out "${_cyveyl_shader_out_dir}/NnConv2d${_nn_prec}.cs.spv")
            cyveyl_compile_slang_shader(SOURCE "${_nn_dir}/NnConvScalar.slang" ENTRY csNnConv2d STAGE compute
                OUTPUT "${_nn_out}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_nn_deps} ${_nn_defines})
            list(APPEND _cyveyl_spv_outputs "${_nn_out}")
            foreach(_nn_op Add Mul Clamp Concat PixelShuffle PixelUnshuffle UpsampleBilinear2x AvgPool2x2 MaxPool2x2)
                set(_nn_out "${_cyveyl_shader_out_dir}/NnEltwise${_nn_op}${_nn_prec}.cs.spv")
                cyveyl_compile_slang_shader(SOURCE "${_nn_dir}/NnEltwise.slang" ENTRY csNn${_nn_op} STAGE compute
                    OUTPUT "${_nn_out}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_nn_deps} ${_nn_defines})
                list(APPEND _cyveyl_spv_outputs "${_nn_out}")
            endforeach()
        endforeach()
        set(_nn_out "${_cyveyl_shader_out_dir}/NnConv2dCoopMatF16.cs.spv")
        cyveyl_compile_slang_shader(SOURCE "${_nn_dir}/NnConvCoopMat.slang" ENTRY csNnConv2dCoopMat STAGE compute
            OUTPUT "${_nn_out}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_nn_deps}
            DEFINES CYV_NN_F16=1 CAPABILITIES spvCooperativeMatrixKHR)
        list(APPEND _cyveyl_spv_outputs "${_nn_out}")
    endif()

    # Test-only programs (tests/shaders) are neither installed nor built without the tests.
    if(NOT CYVEYL_BUILD_TESTS)
        set(_cyveyl_spv_test_outputs)
    endif()
    add_custom_target(cyveyl_shaders ALL DEPENDS ${_cyveyl_spv_outputs} ${_cyveyl_spv_test_outputs})
    # Runtime SPIR-V for consumers (test-only modules are not installed)
    install(FILES ${_cyveyl_spv_outputs} DESTINATION ${CYVEYL_INSTALL_SPIRV_DIR})
endif()

function(cyveyl_configure_app_target target_name)
    target_link_libraries(${target_name} PRIVATE Cyveyl::Cyveyl ${ARGN})
    target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    cyveyl_instrument_target(${target_name})
    cyveyl_deploy_trace_runtime(${target_name})
    target_compile_definitions(${target_name}
        PRIVATE
            CYVEYL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
            CYVEYL_SHADER_BINARY_DIR="${_cyveyl_shader_out_dir}"
            CYPRISME_SHADERS_DIR="${Cyprisme_SHADERS_DIR}"
            CYPRISME_SHARED_HEADERS_DIR="${Cyprisme_SHARED_HEADERS_DIR}"
    )
    if(TARGET cyveyl_shaders)
        add_dependencies(${target_name} cyveyl_shaders)
    endif()
    cyveyl_apply_strict_warnings(${target_name})
    cyveyl_apply_sanitizer(${target_name})
    # Shared CySkalyr / CySokl on Windows: put their DLLs next to the executable.
    if(WIN32 AND CYVEYL_CYSKALYR_TYPE STREQUAL "SHARED_LIBRARY")
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_RUNTIME_DLLS:${target_name}> $<TARGET_FILE_DIR:${target_name}>
            COMMAND_EXPAND_LISTS)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Validation Tests (opt-in)
# ---------------------------------------------------------------------------
if(CYVEYL_BUILD_TESTS)
    enable_testing()

    add_executable(cyveyl_trace_disabled tests/TraceDisabled.cpp)
    target_include_directories(cyveyl_trace_disabled PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(cyveyl_trace_disabled PRIVATE CYVEYL_TRACE_ENABLED=0)
    add_test(NAME cyveyl_trace_disabled COMMAND cyveyl_trace_disabled)
    set_tests_properties(cyveyl_trace_disabled PROPERTIES LABELS cpu)
    if(CYVEYL_TRACE)
        add_executable(cyveyl_trace_integration tests/TraceIntegration.cpp)
        cyveyl_configure_app_target(cyveyl_trace_integration CyInsightLib::Trace)
        add_test(NAME cyveyl_trace_integration COMMAND cyveyl_trace_integration)
        set_tests_properties(cyveyl_trace_integration PROPERTIES LABELS "cpu;trace")
    endif()

    set(CYVEYL_TEST_TIMEOUT 600 CACHE STRING "Per-test CTest timeout in seconds")

    # GPU tests exit with 77 (SKIP_RETURN_CODE) when a mandatory capability is missing
    # (validation layers with CYVEYL_ENABLE_VALIDATION, ray query for path-tracing comparisons...)
    # instead of silently passing on a fallback path.
    function(cyveyl_add_test test_name test_source)
        add_executable(${test_name} ${test_source})
        cyveyl_configure_app_target(${test_name} ${ARGN})
        target_include_directories(${test_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        target_compile_definitions(${test_name} PRIVATE
            CYVEYL_TESTS_REQUIRE_VALIDATION=$<BOOL:${CYVEYL_ENABLE_VALIDATION}>)
        add_test(NAME ${test_name} COMMAND ${test_name})
        set(_cyveyl_test_env)
        if(CYVEYL_SLANGC_BIN_DIR)
            list(APPEND _cyveyl_test_env "CYVEYL_SLANG_DIR=${CYVEYL_SLANGC_BIN_DIR}")
        endif()
        set_tests_properties(${test_name} PROPERTIES
            SKIP_RETURN_CODE 77
            LABELS gpu
            TIMEOUT ${CYVEYL_TEST_TIMEOUT}
            ENVIRONMENT "${_cyveyl_test_env}"
        )
    endfunction()

    cyveyl_add_test(cyveyl_contracts tests/Contracts.cpp)
    set_tests_properties(cyveyl_contracts PROPERTIES LABELS cpu)
    cyveyl_add_test(cyveyl_cyskalyr_link_contracts tests/CySkalyrLinkContracts.cpp)
    set_tests_properties(cyveyl_cyskalyr_link_contracts PROPERTIES LABELS cpu)
    target_compile_definitions(cyveyl_contracts PRIVATE CYVEYL_PROJECT_VERSION_STRING="${PROJECT_VERSION}")
    cyveyl_add_test(cyveyl_rhi_headless_regression tests/RhiHeadlessRegression.cpp)
    # RenderGraph culling / failure paths and ShaderSystem process, temp file and hot-reload contracts
    cyveyl_add_test(cyveyl_graph_shader_system_regression tests/GraphShaderSystemRegression.cpp)
    # Invalid handles in a command list, full bindless heap, bounded waits, range overflows.
    cyveyl_add_test(cyveyl_rhi_error_paths_regression tests/RhiErrorPathsRegression.cpp)
    # Neural-rendering host contract (handoff B1-B4): the test plays the host, with Vulkan types.
    cyveyl_add_test(cyveyl_host_interop_regression tests/HostInteropRegression.cpp)
    target_include_directories(cyveyl_host_interop_regression SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    # Frame data, ReconstructionHook and PostReconstruction (handoff B5-B6)
    cyveyl_add_test(cyveyl_reconstruction_hook_regression tests/ReconstructionHookRegression.cpp Cyprisme::Cook)
    # Path-tracer shader hooks with a test hooks module (handoff B8)
    cyveyl_add_test(cyveyl_path_hooks_regression tests/PathHooksRegression.cpp Cyprisme::Cook)
    target_compile_definitions(cyveyl_path_hooks_regression PRIVATE
        CYVEYL_PATH_HOOKS_TEST_SPV_DIR="${CMAKE_CURRENT_BINARY_DIR}/shaders-pathhooks-test"
        CYVEYL_PATH_HOOKS_NAMED_SPV_DIR="${CMAKE_CURRENT_BINARY_DIR}/shaders-pathhooks-named")
    target_include_directories(cyveyl_path_hooks_regression SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    # Neural textures: compressed formats, host images, provided mips (handoff B9)
    cyveyl_add_test(cyveyl_neural_texture_regression tests/NeuralTextureRegression.cpp Cyprisme::Cook)
    target_include_directories(cyveyl_neural_texture_regression SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    # The host's allocation functions given to Vulkan and VMA (handoff A4)
    cyveyl_add_test(cyveyl_host_allocation_regression tests/HostAllocationRegression.cpp Cyprisme::Cook)
    target_include_directories(cyveyl_host_allocation_regression SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    # A fake neural consumer: flat buffers, native pass, reconstruction hook together (handoff B11)
    cyveyl_add_test(cyveyl_fake_neural_consumer_regression tests/FakeNeuralConsumerRegression.cpp Cyprisme::Cook)
    target_include_directories(cyveyl_fake_neural_consumer_regression SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    # Frame generation: final image without UI, swapchain pacing (handoff B7)
    cyveyl_add_test(cyveyl_frame_interpolation_regression tests/FrameInterpolationRegression.cpp Cyprisme::Cook)
    target_include_directories(cyveyl_frame_interpolation_regression SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    # Tests that watch or replace Vulkan entry points through volk's function pointers: the
    # swapchain under driver failures, the synchronization of the skinning, the bindless slots
    # rewritten under the GPU, the draws of the shadow maps.
    cyveyl_add_test(cyveyl_swapchain_regression tests/SwapchainRegression.cpp)
    cyveyl_add_test(cyveyl_skinning_regression tests/SkinningRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_bindless_slot_regression tests/BindlessSlotRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_shadow_regression tests/ShadowRegression.cpp Cyprisme::Cook)
    # Uploads and acceleration structure builds do not wait for the GPU; upload batches
    cyveyl_add_test(cyveyl_device_work_regression tests/DeviceWorkRegression.cpp Cyprisme::Cook)
    foreach(_t cyveyl_swapchain_regression cyveyl_skinning_regression
               cyveyl_bindless_slot_regression cyveyl_shadow_regression
               cyveyl_device_work_regression)
        target_include_directories(${_t} SYSTEM PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/volk"
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    endforeach()
    # Host feature chain merge without a device: includes CyveylRhi's private Vulkan headers.
    cyveyl_add_test(cyveyl_feature_chain_merge_regression tests/FeatureChainMergeRegression.cpp)
    set_tests_properties(cyveyl_feature_chain_merge_regression PROPERTIES LABELS cpu)
    target_include_directories(cyveyl_feature_chain_merge_regression SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/volk"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vma/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    # These tests write raw Vulkan structures like CyveylRhi: `VkXxx info{VK_STRUCTURE_TYPE_XXX};`.
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        foreach(raw_vulkan_test cyveyl_host_interop_regression cyveyl_path_hooks_regression
                cyveyl_feature_chain_merge_regression
                cyveyl_neural_texture_regression cyveyl_host_allocation_regression
                cyveyl_fake_neural_consumer_regression cyveyl_frame_interpolation_regression
                cyveyl_swapchain_regression)
            target_compile_options(${raw_vulkan_test} PRIVATE -Wno-missing-field-initializers)
        endforeach()
    endif()
    cyveyl_add_test(cyveyl_visibility_buffer_regression tests/VisibilityBufferRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_cluster_culling_regression tests/ClusterCullingRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_cluster_lod_regression tests/ClusterLodRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_material_bsdf_regression tests/MaterialBsdfRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_raster_vs_pathtrace_regression tests/RasterVsPathTraceRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_realtime_pathtrace_regression tests/RealtimePathTraceRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_restir_pt_regression tests/RestirPtRegression.cpp Cyprisme::Cook)
    # ReSTIR DI / GI energy against the reference tracer (zero-weight reservoirs, GI visibility)
    cyveyl_add_test(cyveyl_restir_di_gi_regression tests/RestirDiGiRegression.cpp Cyprisme::Cook)
    # Rect light reflection: raster LTC lobe direction against the reference tracer
    cyveyl_add_test(cyveyl_ltc_reflection_regression tests/LtcReflectionRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_streaming_lwc_regression tests/StreamingAndLwcRegression.cpp Cyprisme::Cook)
    # Skinned meshes in raster: deformed normals / tangents and deformation motion vectors (P8)
    cyveyl_add_test(cyveyl_skinned_raster_regression tests/SkinnedRasterRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_scene_streaming_regression tests/SceneStreamingRegression.cpp Cyprisme::Cook)
    if(TARGET Cyveyl::Gltf)
        cyveyl_add_test(cyveyl_textured_pbr_picking_regression tests/TexturedPbrAndPickingRegression.cpp Cyprisme::Cook Cyveyl::Gltf)
        target_compile_definitions(cyveyl_textured_pbr_picking_regression PRIVATE CYVEYL_HAS_GLTF=1)
    else()
        cyveyl_add_test(cyveyl_textured_pbr_picking_regression tests/TexturedPbrAndPickingRegression.cpp Cyprisme::Cook)
        target_compile_definitions(cyveyl_textured_pbr_picking_regression PRIVATE CYVEYL_HAS_GLTF=0)
    endif()
    cyveyl_add_test(cyveyl_advanced_v03_regression tests/AdvancedMaterialsVolumetricsRtRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_runtime_async_v04_regression tests/RuntimePerformanceAndAsyncRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_pipelining_cinematic_v05_regression tests/PipeliningAndCinematicEffectsRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_nextgen_v06_regression tests/MassiveInstancingAndNextGenRtRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_wboit_regression tests/WboitRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_extension_hook_regression tests/ExtensionHookRegression.cpp Cyprisme::Cook)
    # enableOpaqueLighting = false + RenderStage::OpaqueLighting + enableRayScene
    cyveyl_add_test(cyveyl_opaque_lighting_regression tests/OpaqueLightingRegression.cpp Cyprisme::Cook)
    # Frame logic: zero extent, hook histories, folded wavefront dispatch, upscaler depth convention
    cyveyl_add_test(cyveyl_frame_logic_regression tests/FrameLogicRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_aaa_features_v07_regression tests/AaaFeaturesV07Regression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_upload_formats_regression tests/UploadAndFormatsRegression.cpp)
    cyveyl_add_test(cyveyl_host_integration_regression tests/HostIntegrationRegression.cpp Cyprisme::Cook)
    # Textures, meshes and materials created and destroyed one at a time; GPU memory given back.
    cyveyl_add_test(cyveyl_scene_lifecycle_regression tests/SceneLifecycleRegression.cpp Cyprisme::Cook)
    # Ray-traced techniques: pipelines created on first use or by prepareTechniques(), not at init.
    cyveyl_add_test(cyveyl_renderer_techniques_regression tests/RendererTechniquesRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_texture_on_demand_regression tests/TextureOnDemandRegression.cpp Cyprisme::Cook)
    # The options of DeviceDesc for the validation layer reach it (RHI A2)
    cyveyl_add_test(cyveyl_sync_validation_regression tests/SyncValidationRegression.cpp)
    target_include_directories(cyveyl_sync_validation_regression SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/volk"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    # Files in folders with letters outside ASCII and outside the Windows code page
    if(TARGET Cyveyl::Gltf)
        cyveyl_add_test(cyveyl_path_encoding_regression tests/PathEncodingRegression.cpp Cyprisme::Cook Cyveyl::Gltf)
        target_compile_definitions(cyveyl_path_encoding_regression PRIVATE CYVEYL_HAS_GLTF=1)
    else()
        cyveyl_add_test(cyveyl_path_encoding_regression tests/PathEncodingRegression.cpp Cyprisme::Cook)
        target_compile_definitions(cyveyl_path_encoding_regression PRIVATE CYVEYL_HAS_GLTF=0)
    endif()
    cyveyl_add_test(cyveyl_light_history_regression tests/LightHistoryRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_translucency_regression tests/TranslucencyRegression.cpp Cyprisme::Cook)
    # The planetary atmosphere from the ground
    cyveyl_add_test(cyveyl_atmosphere_regression tests/AtmosphereRegression.cpp Cyprisme::Cook)
    # The massive batches against ordinary instances: levels of detail, two-pass culling
    cyveyl_add_test(cyveyl_massive_batch_regression tests/MassiveBatchRegression.cpp Cyprisme::Cook)
    # Motion vectors, debug views, picks and captures
    cyveyl_add_test(cyveyl_frame_outputs_regression tests/FrameOutputsRegression.cpp Cyprisme::Cook)
    # Direct light of the reference path tracers against its analytic value, one bounce and more
    cyveyl_add_test(cyveyl_reference_path_tracer_regression tests/ReferencePathTracerRegression.cpp Cyprisme::Cook)
    # Emitters of 1000 nits and more in every mode, scenes in real lux, auto-exposure range
    cyveyl_add_test(cyveyl_photometric_range_regression tests/PhotometricRangeRegression.cpp Cyprisme::Cook)
    # Mip level of the material textures in every raster pass, generated mips
    cyveyl_add_test(cyveyl_texture_filtering_regression tests/TextureFilteringRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_virtual_texture_regression tests/VirtualTextureRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_forward_plus_regression tests/ForwardPlusRegression.cpp Cyprisme::Cook)
    # Stereo light frame, auto-exposure rate, DoF radius, FXAA + aberration, SSR, sky motion
    # vectors, clustered far slice (audit of 2026-12-05)
    cyveyl_add_test(cyveyl_raster_post_fixes_regression tests/RasterPostFixesRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_shadows_fog_regression tests/ShadowsAndFogRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_ibl_prefilter_regression tests/IblPrefilterRegression.cpp)
    if(CYVEYL_ENABLE_NEURAL)
        cyveyl_add_test(cyveyl_neural_contracts tests/NeuralContracts.cpp Cyveyl::Neural)
        set_tests_properties(cyveyl_neural_contracts PROPERTIES LABELS "cpu;neural")
        cyveyl_add_test(cyveyl_neural_op_parity_regression tests/NeuralOpParityRegression.cpp Cyveyl::Neural)
        set_tests_properties(cyveyl_neural_op_parity_regression PROPERTIES LABELS "gpu;neural")
    endif()
endif()

# ---------------------------------------------------------------------------
# GPU Timestamp Measurements Benchmark Suite (opt-in)
# ---------------------------------------------------------------------------
if(CYVEYL_BUILD_MEASUREMENTS)
    add_executable(cyveyl_measurements tests/Measurements.cpp)
    cyveyl_configure_app_target(cyveyl_measurements Cyprisme::Cook)
endif()

# ---------------------------------------------------------------------------
# Integration Examples (opt-in)
# ---------------------------------------------------------------------------
if(CYVEYL_BUILD_EXAMPLES)
    add_executable(cyveyl_example_headless_pathtrace examples/HeadlessPathTrace.cpp)
    cyveyl_configure_app_target(cyveyl_example_headless_pathtrace Cyprisme::Cook)

    add_executable(cyveyl_example_cygamesdk_viewport examples/CyGameSdkViewportIntegration.cpp)
    cyveyl_configure_app_target(cyveyl_example_cygamesdk_viewport Cyprisme::Cook)

    add_executable(cyveyl_example_multiscale_planet examples/MultiScalePlanetScene.cpp)
    cyveyl_configure_app_target(cyveyl_example_multiscale_planet Cyprisme::Cook)
endif()

# ---------------------------------------------------------------------------
# Interactive / Headless Sandbox Viewer (opt-in)
# ---------------------------------------------------------------------------
if(CYVEYL_BUILD_SANDBOX)
    add_executable(cyveyl_sandbox sandbox/SandboxMain.cpp)
    if(TARGET Cyveyl::Gltf)
        cyveyl_configure_app_target(cyveyl_sandbox Cyprisme::Cook Cyveyl::Gltf)
        target_compile_definitions(cyveyl_sandbox PRIVATE CYVEYL_HAS_GLTF=1)
    else()
        cyveyl_configure_app_target(cyveyl_sandbox Cyprisme::Cook)
        target_compile_definitions(cyveyl_sandbox PRIVATE CYVEYL_HAS_GLTF=0)
    endif()
endif()
