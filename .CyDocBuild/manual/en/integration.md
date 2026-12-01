---
id: integration
title: Embed Cyveyl in an application
description: Link the SDK, initialize a renderer and manage an offscreen or swapchain target.
section: Integration
order: 7
revision: 2
previous: large-worlds
next: api
---

## Link the installed package {#cmake}

Configure your application with `CMAKE_PREFIX_PATH` containing the installed CySokl, CySkalyr, Cyprisme and Cyveyl prefixes. All of them must match your compiler, architecture and configuration, and CySkalyr and CySokl must be the same flavour (both static or both shared).

```cmake
find_package(Cyveyl CONFIG REQUIRED)
add_executable(MyViewport main.cpp)
target_link_libraries(MyViewport PRIVATE Cyveyl::Cyveyl)
target_compile_definitions(MyViewport PRIVATE
    CYVEYL_SHADERS_DIR="${Cyveyl_SHADERS_DIR}"
    CYPRISME_SHADERS_DIR="${Cyprisme_SHADERS_DIR}"
    CYPRISME_SHARED_HEADERS_DIR="${Cyprisme_SHARED_HEADERS_DIR}"
)
```

The installed package exports `Cyveyl::Rhi`, `Cyveyl::RenderGraph`, `Cyveyl::Core` and the umbrella `Cyveyl::Cyveyl`. Link `Cyveyl::Gltf` separately when it is available and needed. Shader include directories and precompiled SPIR-V are application deployment inputs; linking the library does not automatically deploy them.

## Initialize a device and renderer {#initialize}

The following function initializes a headless renderer. Supply paths to the installed Cyveyl shaders, Cyprisme shaders/shared headers and compiled SPIR-V directory. Keep these objects alive for the render loop in your application.

```cpp
#include <cyveyl/Cyveyl.h>
#include <filesystem>

cyveyl::Status initializeViewport(
    cyveyl::renderer::Renderer& renderer,
    cyveyl::rhi::Device& device,
    cyveyl::shader::ShaderSystem& shaders,
    const std::filesystem::path& shaderRoot,
    const std::filesystem::path& cyprismeShaders,
    const std::filesystem::path& cyprismeShared,
    const std::filesystem::path& spirvDirectory) {
    shaders.addDefaultIncludeDir(shaderRoot);
    shaders.addDefaultIncludeDir(cyprismeShaders);
    shaders.addDefaultIncludeDir(cyprismeShared);
    return renderer.initialize(device, shaders,
        {shaderRoot, spirvDirectory, 1024u});
}
```

Create the device with `rhi::createVulkanDevice(DeviceDesc)` and inspect its `Result` before taking ownership. Set `DeviceDesc::headless` for offscreen rendering. Construct `ShaderSystem` with the device pointer. Initialization returns a `Status`; display its message if setup fails.

## Render a frame {#frame}

Upload a Cyprisme asset to `GpuScene`, add materials, instances and lights, and configure `Camera`. Create a color texture with the usage required by the renderer, or acquire the next swapchain image. Fill `RenderTargetDesc` with its handle, extent, format and initial/final layouts, then call `renderFrame(scene, camera, target, settings)` and check the returned status.

The renderer submits and synchronizes its work. Present a swapchain image according to the swapchain API, or use the offscreen texture in your application with the correct layout and synchronization. Keep device, scene, shaders, target and optional hook implementations alive while in use. Shut down the renderer before destroying its device.

## Use the examples {#examples}

| Executable | Purpose |
| --- | --- |
| `cyveyl_example_headless_pathtrace` | Progressive path tracing; `--spp 32 --out image.ppm` exports an image |
| `cyveyl_example_cygamesdk_viewport` | Embedding a viewport and consuming its render target |
| `cyveyl_example_multiscale_planet` | Camera-relative scene with planetary atmosphere |

The examples are enabled with `CYVEYL_BUILD_EXAMPLES`. The viewport example demonstrates integration; it does not require a CyGameSDK installation.
