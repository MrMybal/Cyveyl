cmake_minimum_required(VERSION 3.24)
project(CyveylExternalExtensionPlugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Consume installed Cyveyl & Cyprisme packages exactly as a downstream engine/plugin would
find_package(Cyveyl CONFIG REQUIRED)
find_package(Cyprisme CONFIG REQUIRED)

set(_ext_spv "${CMAKE_CURRENT_BINARY_DIR}/ExternalOverlay.cs.spv")
cyveyl_compile_slang_shader(
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/ExternalOverlay.slang"
    ENTRY csExternalHudOverlay
    STAGE compute
    OUTPUT "${_ext_spv}"
    INCLUDE_DIRS ${Cyveyl_SLANG_INCLUDE_DIRS}
)
add_custom_target(external_plugin_shaders ALL DEPENDS "${_ext_spv}")

add_executable(cyveyl_external_extension_demo main.cpp)
add_dependencies(cyveyl_external_extension_demo external_plugin_shaders)
target_link_libraries(cyveyl_external_extension_demo PRIVATE Cyveyl::Cyveyl Cyprisme::Cook)
target_compile_definitions(cyveyl_external_extension_demo PRIVATE
    CYVEYL_SHADERS_DIR="${Cyveyl_SHADERS_DIR}"
    CYPRISME_SHADERS_DIR="${Cyprisme_SHADERS_DIR}"
    CYPRISME_SHARED_HEADERS_DIR="${Cyprisme_SHARED_HEADERS_DIR}"
    EXTERNAL_PLUGIN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    EXTERNAL_PLUGIN_SPV_DIR="${CMAKE_CURRENT_BINARY_DIR}"
)
# Use the package's precompiled SPIR-V so the renderer starts without slangc at runtime.
if(Cyveyl_HAS_SPIRV)
    target_compile_definitions(cyveyl_external_extension_demo PRIVATE
        CYVEYL_SPIRV_DIR="${Cyveyl_SPIRV_DIR}")
endif()
