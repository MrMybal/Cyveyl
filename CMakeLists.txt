cmake_minimum_required(VERSION 3.24)
project(Cyveyl VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CYVEYL_BUILD_TESTS "Build Cyveyl contract and headless GPU regression tests" OFF)
option(CYVEYL_BUILD_EXAMPLES "Build Cyveyl integration examples" OFF)
option(CYVEYL_BUILD_SANDBOX "Build Cyveyl interactive viewer sandbox" OFF)
option(CYVEYL_BUILD_MEASUREMENTS "Build Cyveyl GPU timestamp measurement benchmarks" OFF)
option(CYVEYL_ENABLE_VALIDATION "Enable Vulkan Validation Layers by default in tests/debug builds" ON)
option(CYVEYL_ENABLE_SLANG_RUNTIME "Enable optional in-process libslang runtime hot-reload if found" OFF)
option(CYVEYL_SANITIZE_ADDRESS "Enable AddressSanitizer/UBSan for validation builds" OFF)

include(cmake/SlangShaders.cmake)

# Consume Cyprisme::Runtime as the single geometry source of truth (zero duplication)
find_package(Cyprisme CONFIG REQUIRED)
if(NOT DEFINED Cyprisme_SHADERS_DIR)
    get_filename_component(_cyprisme_prefix "${Cyprisme_DIR}/../../.." ABSOLUTE)
    set(Cyprisme_SHADERS_DIR "${_cyprisme_prefix}/share/Cyprisme/shaders")
endif()
if(NOT DEFINED Cyprisme_SHARED_HEADERS_DIR)
    get_filename_component(_cyprisme_prefix "${Cyprisme_DIR}/../../.." ABSOLUTE)
    set(Cyprisme_SHARED_HEADERS_DIR "${_cyprisme_prefix}/include/cyprisme/shared")
endif()
message(STATUS "Cyveyl: Found Cyprisme shaders at ${Cyprisme_SHADERS_DIR}")

function(cyveyl_apply_strict_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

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
    src/shader/ShaderSystem.cpp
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
if(CYVEYL_HAS_SLANGC)
    target_compile_definitions(CyveylRhi
        PRIVATE CYVEYL_DEFAULT_SLANGC_PATH="${CYVEYL_SLANGC_EXECUTABLE}"
    )
endif()
if(CYVEYL_HAS_SLANG_RUNTIME)
    target_compile_definitions(CyveylRhi PRIVATE CYVEYL_HAS_SLANG_RUNTIME=1)
    target_include_directories(CyveylRhi PRIVATE ${CYVEYL_SLANG_INCLUDE_DIR})
    target_link_libraries(CyveylRhi PRIVATE ${CYVEYL_SLANG_LIBRARY})
else()
    target_compile_definitions(CyveylRhi PRIVATE CYVEYL_HAS_SLANG_RUNTIME=0)
endif()
if(UNIX AND NOT APPLE AND NOT ANDROID)
    target_link_libraries(CyveylRhi PRIVATE dl)
endif()
cyveyl_apply_strict_warnings(CyveylRhi)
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
    src/renderer/VisibilityBufferPipeline.cpp
    src/renderer/Renderer.cpp
)
add_library(Cyveyl::Core ALIAS CyveylCore)
set_target_properties(CyveylCore PROPERTIES
    EXPORT_NAME Core
    DEBUG_POSTFIX "d"
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_compile_features(CyveylCore PUBLIC cxx_std_20)
target_link_libraries(CyveylCore PUBLIC Cyveyl::RenderGraph Cyprisme::Runtime)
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
# Install & Package Export
# ---------------------------------------------------------------------------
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
configure_package_config_file(
    cmake/CyveylConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/CyveylConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Cyveyl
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
# Shader Compilation Target (shared by Tests, Measurements, Examples, Sandbox)
# ---------------------------------------------------------------------------
set(_cyveyl_shader_out_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
set(_cyveyl_shader_includes
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    "${Cyprisme_SHADERS_DIR}"
    "${Cyprisme_SHARED_HEADERS_DIR}"
)
set(_cyveyl_spv_outputs)
if(CYVEYL_HAS_SLANGC AND (CYVEYL_BUILD_TESTS OR CYVEYL_BUILD_EXAMPLES OR CYVEYL_BUILD_SANDBOX OR CYVEYL_BUILD_MEASUREMENTS))
    set(_spv_compute "${_cyveyl_shader_out_dir}/ComputeFill.cs.spv")
    set(_spv_vs "${_cyveyl_shader_out_dir}/FullscreenTriangle.vs.spv")
    set(_spv_fs "${_cyveyl_shader_out_dir}/FullscreenTriangle.fs.spv")
    set(_spv_cull "${_cyveyl_shader_out_dir}/ClusterCull.cs.spv")
    set(_spv_hiz "${_cyveyl_shader_out_dir}/HizDownsample.cs.spv")
    set(_spv_vis_vs "${_cyveyl_shader_out_dir}/VisibilityBuffer.vs.spv")
    set(_spv_vis_fs "${_cyveyl_shader_out_dir}/VisibilityBuffer.fs.spv")
    set(_spv_vis_ms "${_cyveyl_shader_out_dir}/VisibilityBuffer.ms.spv")
    set(_spv_vis_mfs "${_cyveyl_shader_out_dir}/VisibilityBufferMesh.fs.spv")
    set(_spv_dbg_cs "${_cyveyl_shader_out_dir}/DebugVisualize.cs.spv")
    set(_spv_pick_cs "${_cyveyl_shader_out_dir}/PickPixel.cs.spv")
    set(_spv_furnace_cs "${_cyveyl_shader_out_dir}/OpenPbrFurnace.cs.spv")
    set(_spv_shadow_vs "${_cyveyl_shader_out_dir}/Shadows.vs.spv")
    set(_spv_shadow_fs "${_cyveyl_shader_out_dir}/Shadows.fs.spv")
    set(_spv_gtao_cs "${_cyveyl_shader_out_dir}/Gtao.cs.spv")
    set(_spv_resolve_cs "${_cyveyl_shader_out_dir}/VisibilityResolve.cs.spv")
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
    set(_spv_restir_di_reuse_cs "${_cyveyl_shader_out_dir}/RestirDiReuse.cs.spv")
    set(_spv_wf_trace_cs "${_cyveyl_shader_out_dir}/WavefrontTrace.cs.spv")
    set(_spv_restir_gi_reuse_cs "${_cyveyl_shader_out_dir}/RestirGiReuse.cs.spv")
    set(_spv_svgf_temporal_cs "${_cyveyl_shader_out_dir}/SvgfTemporal.cs.spv")
    set(_spv_svgf_atrous_cs "${_cyveyl_shader_out_dir}/SvgfAtrous.cs.spv")
    set(_spv_dag_cut_cs "${_cyveyl_shader_out_dir}/DagCutGpu.cs.spv")
    set(_spv_skin_verts_cs "${_cyveyl_shader_out_dir}/SkinVertices.cs.spv")
    set(_spv_refit_bounds_cs "${_cyveyl_shader_out_dir}/RefitMeshletBounds.cs.spv")

    set(_common_shader_deps
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Camera.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Sampling.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/SceneData.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/SlabInterface.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/OpenPbrBsdf.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/MaterialSampling.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/MaterialEval.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/atmosphere/SkyAndMultiScale.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RayQueryCommon.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/WavefrontCommon.slang"
    )

    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/tests/ComputeFill.slang" ENTRY csMain STAGE compute OUTPUT "${_spv_compute}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang")
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/tests/FullscreenTriangle.slang" ENTRY vsMain STAGE vertex OUTPUT "${_spv_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang")
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/tests/FullscreenTriangle.slang" ENTRY fsMain STAGE fragment OUTPUT "${_spv_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/common/Bindless.slang")
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/ClusterCull.slang" ENTRY csClusterCull STAGE compute OUTPUT "${_spv_cull}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/ClusterCull.slang" ENTRY csHizDownsample STAGE compute OUTPUT "${_spv_hiz}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY vsVisBuffer STAGE vertex OUTPUT "${_spv_vis_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY fsVisBuffer STAGE fragment OUTPUT "${_spv_vis_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY msVisBuffer STAGE mesh OUTPUT "${_spv_vis_ms}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY fsVisBufferMesh STAGE fragment OUTPUT "${_spv_vis_mfs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY csDebugVisualize STAGE compute OUTPUT "${_spv_dbg_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/VisibilityBuffer.slang" ENTRY csPickPixel STAGE compute OUTPUT "${_spv_pick_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/material/OpenPbrBsdf.slang" ENTRY csFurnaceTest STAGE compute OUTPUT "${_spv_furnace_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Shadows.slang" ENTRY vsShadowDepth STAGE vertex OUTPUT "${_spv_shadow_vs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Shadows.slang" ENTRY fsShadowDepth STAGE fragment OUTPUT "${_spv_shadow_fs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/Gtao.slang" ENTRY csGtao STAGE compute OUTPUT "${_spv_gtao_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/VisibilityResolve.slang" ENTRY csVisibilityResolve STAGE compute OUTPUT "${_spv_resolve_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/Taa.slang" ENTRY csTaa STAGE compute OUTPUT "${_spv_taa_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/AutoExposure.slang" ENTRY csAutoExposure STAGE compute OUTPUT "${_spv_autoexp_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/Bloom.slang" ENTRY csBloom STAGE compute OUTPUT "${_spv_bloom_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/postprocess/ToneMapAgX.slang" ENTRY csToneMapAgX STAGE compute OUTPUT "${_spv_tonemap_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/raster/HybridLighting.slang" ENTRY csHybridLighting STAGE compute OUTPUT "${_spv_hybrid_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/OfflinePathTracer.slang" ENTRY csOfflinePathTrace STAGE compute OUTPUT "${_spv_offline_pt_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/WavefrontPrimary.slang" ENTRY csWavefrontPrimary STAGE compute OUTPUT "${_spv_wf_primary_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/WavefrontPrimary.slang" ENTRY csWavefrontBucketPrefix STAGE compute OUTPUT "${_spv_wf_prefix_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/WavefrontPrimary.slang" ENTRY csWavefrontBucketScatter STAGE compute OUTPUT "${_spv_wf_scatter_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirDi.slang" ENTRY csRestirDiInitial STAGE compute OUTPUT "${_spv_restir_di_init_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirDi.slang" ENTRY csRestirDiSpatioTemporal STAGE compute OUTPUT "${_spv_restir_di_reuse_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/WavefrontTrace.slang" ENTRY csWavefrontTrace STAGE compute OUTPUT "${_spv_wf_trace_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/pathtracing/RestirGi.slang" ENTRY csRestirGiReuse STAGE compute OUTPUT "${_spv_restir_gi_reuse_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/denoise/Svfg.slang" ENTRY csSvgfTemporal STAGE compute OUTPUT "${_spv_svgf_temporal_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/denoise/Svfg.slang" ENTRY csSvgfAtrous STAGE compute OUTPUT "${_spv_svgf_atrous_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/DagCutGpu.slang" ENTRY csDagCutSelect STAGE compute OUTPUT "${_spv_dag_cut_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/SkinningAndRefit.slang" ENTRY csSkinVertices STAGE compute OUTPUT "${_spv_skin_verts_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})
    cyveyl_compile_slang_shader(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyveyl/geometry/SkinningAndRefit.slang" ENTRY csRefitMeshletBounds STAGE compute OUTPUT "${_spv_refit_bounds_cs}" INCLUDE_DIRS ${_cyveyl_shader_includes} DEPENDS ${_common_shader_deps})

    list(APPEND _cyveyl_spv_outputs
        "${_spv_compute}" "${_spv_vs}" "${_spv_fs}"
        "${_spv_cull}" "${_spv_hiz}"
        "${_spv_vis_vs}" "${_spv_vis_fs}"
        "${_spv_vis_ms}" "${_spv_vis_mfs}"
        "${_spv_dbg_cs}" "${_spv_pick_cs}"
        "${_spv_furnace_cs}"
        "${_spv_shadow_vs}" "${_spv_shadow_fs}"
        "${_spv_gtao_cs}" "${_spv_resolve_cs}"
        "${_spv_taa_cs}" "${_spv_autoexp_cs}"
        "${_spv_bloom_cs}" "${_spv_tonemap_cs}"
        "${_spv_hybrid_cs}" "${_spv_offline_pt_cs}"
        "${_spv_wf_primary_cs}" "${_spv_wf_prefix_cs}" "${_spv_wf_scatter_cs}"
        "${_spv_restir_di_init_cs}" "${_spv_restir_di_reuse_cs}"
        "${_spv_wf_trace_cs}" "${_spv_restir_gi_reuse_cs}"
        "${_spv_svgf_temporal_cs}" "${_spv_svgf_atrous_cs}"
        "${_spv_dag_cut_cs}" "${_spv_skin_verts_cs}" "${_spv_refit_bounds_cs}"
    )
    add_custom_target(cyveyl_shaders ALL DEPENDS ${_cyveyl_spv_outputs})
endif()

function(cyveyl_configure_app_target target_name)
    target_link_libraries(${target_name} PRIVATE Cyveyl::Cyveyl ${ARGN})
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
endfunction()

# ---------------------------------------------------------------------------
# Validation Tests (opt-in)
# ---------------------------------------------------------------------------
if(CYVEYL_BUILD_TESTS)
    enable_testing()

    function(cyveyl_add_test test_name test_source)
        add_executable(${test_name} ${test_source})
        cyveyl_configure_app_target(${test_name} ${ARGN})
        add_test(NAME ${test_name} COMMAND ${test_name})
    endfunction()

    cyveyl_add_test(cyveyl_contracts tests/Contracts.cpp)
    cyveyl_add_test(cyveyl_rhi_headless_regression tests/RhiHeadlessRegression.cpp)
    cyveyl_add_test(cyveyl_visibility_buffer_regression tests/VisibilityBufferRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_material_bsdf_regression tests/MaterialBsdfRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_raster_vs_pathtrace_regression tests/RasterVsPathTraceRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_realtime_pathtrace_regression tests/RealtimePathTraceRegression.cpp Cyprisme::Cook)
    cyveyl_add_test(cyveyl_streaming_lwc_regression tests/StreamingAndLwcRegression.cpp Cyprisme::Cook)
    if(TARGET Cyveyl::Gltf)
        cyveyl_add_test(cyveyl_textured_pbr_picking_regression tests/TexturedPbrAndPickingRegression.cpp Cyprisme::Cook Cyveyl::Gltf)
        target_compile_definitions(cyveyl_textured_pbr_picking_regression PRIVATE CYVEYL_HAS_GLTF=1)
    else()
        cyveyl_add_test(cyveyl_textured_pbr_picking_regression tests/TexturedPbrAndPickingRegression.cpp Cyprisme::Cook)
        target_compile_definitions(cyveyl_textured_pbr_picking_regression PRIVATE CYVEYL_HAS_GLTF=0)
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
