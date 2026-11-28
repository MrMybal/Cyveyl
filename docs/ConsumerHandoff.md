# Cyveyl Consumer Handoff Guide

This document defines the stable integration contract for downstream engines and applications (`CyGameSDK`, `CyUI`, `Cy3DView`, `CyVR_UI`, `Cyngine`) consuming an installed **Cyveyl** package.

## 1. Installed Package Layout (`build/install`)
- `lib/cmake/Cyveyl/CyveylConfig.cmake` — exports `Cyveyl::Rhi`, `Cyveyl::RenderGraph`, `Cyveyl::Core`, `Cyveyl::Cyveyl`, `Cyveyl_SHADERS_DIR`, and `SlangShaders.cmake`.
- `lib/Cyveyl{Rhi,RenderGraph,Core}.lib` (Release) and `lib/Cyveyl{Rhi,RenderGraph,Core}d.lib` (Debug).
- `include/cyveyl/Cyveyl.h` — umbrella header (0 Vulkan headers exposed).
- `share/Cyveyl/shaders/cyveyl/...` — complete Slang shader source tree.
- `share/Cyveyl/licenses/` + `share/Cyveyl/manifest.json` — third-party notices & SHA-256 manifest.

## 2. Minimal CMake Consumer Setup
```cmake
find_package(Cyveyl CONFIG REQUIRED)

add_executable(MyViewportApp main.cpp)
target_link_libraries(MyViewportApp PRIVATE Cyveyl::Cyveyl)
target_compile_definitions(MyViewportApp PRIVATE
    CYVEYL_SHADERS_DIR="${Cyveyl_SHADERS_DIR}"
)
```
Configure with `CMAKE_PREFIX_PATH="<Cyprisme>/build/install;<Cyveyl>/build/install"`.

## 3. Minimal C++20 Headless Viewport Embedding
```cpp
#include <cyveyl/Cyveyl.h>

auto device = cyveyl::rhi::createVulkanDevice({
    .applicationName = "MyViewport",
    .enableValidation = true,
    .headless = true,
}).takeValue();

cyveyl::shader::ShaderSystem shaders(device.get());
shaders.addDefaultIncludeDir(CYVEYL_SHADERS_DIR);
shaders.addDefaultIncludeDir(CYPRISME_SHADERS_DIR);
shaders.addDefaultIncludeDir(CYPRISME_SHARED_HEADERS_DIR);

cyveyl::renderer::Renderer renderer;
renderer.initialize(*device, shaders, {CYVEYL_SHADERS_DIR, precompiledSpvDir});

// Optional external plugins:
// renderer.setDenoiserHook(&myNrdHook);
// renderer.setUpscalerHook(&myDlssHook);

cyveyl::scene::GpuScene scene(*device);
// Upload CyprismeAsset(s), materials (MaterialBuilder), lights, planetary body...
// Call renderer.renderFrame(scene, camera, target, settings, &profiler);
```

## 4. Guaranteed Invariants
- Zero network downloads at configure or runtime.
- Zero Vulkan headers in `include/cyveyl/` (safe to include in backend-agnostic engine modules).
- Dynamic capability fallback: requesting `Hybrid`, `PathTraceRealtime`, or `PathTraceOffline` on a GPU without `VK_KHR_ray_query` automatically degrades to `RasterPure`.
- `GpuProfiler::exportChromeTraceJson()` exports standard Chrome Trace JSON directly loadable in `CyInsights` / `CyGPUInspector` / Perfetto.
