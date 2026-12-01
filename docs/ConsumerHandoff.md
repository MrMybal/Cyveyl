# Cyveyl Consumer Handoff Guide

This document defines the stable integration contract for downstream engines and applications (`CyGameSDK`, `CyUI`, `Cy3DView`, `CyVR_UI`, `Cyngine`) consuming an installed **Cyveyl** package.

## 1. Installed Package Layout (`build/install`)
- `lib/cmake/Cyveyl/CyveylConfig.cmake` — exports separate targets `Cyveyl::Rhi`, `Cyveyl::RenderGraph`, `Cyveyl::Core`, `Cyveyl::Cyveyl` (plus optional `Cyveyl::Gltf`), along with `Cyveyl_SHADERS_DIR`, `Cyveyl_SLANG_INCLUDE_DIRS`, and `SlangShaders.cmake`.
- `lib/Cyveyl{Rhi,RenderGraph,Core}.lib` (Release) and `lib/Cyveyl{Rhi,RenderGraph,Core}d.lib` (Debug).
- `include/cyveyl/Cyveyl.h` — umbrella header (0 Vulkan headers exposed), including `RenderExtension.h` and `FrameBlackboard.h`.
- `share/Cyveyl/shaders/cyveyl/...` — complete Slang shader source tree (`Bindless.slang`, `Camera.slang`, `OpenPbrBsdf.slang`, etc.).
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
Configure with `CMAKE_PREFIX_PATH="<Cyprisme>/build/install;<CySkalyr>/build/install;<CySokl>/build/install;<Cyveyl>/build/install"`
(CySkalyr 0.10 and CySokl 0.2, in the flavour Cyveyl was built with: static, or shared for both).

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

## 4. External Render Extensions (`IRenderExtension` & `FrameBlackboard`)

External engine modules (**VFX / Particles / Fluids**, **Procedural Terrain**, **In-Game HUD**, **Debug Draw `Cyphys`/`CyPhonyr`**, **`CyFold` GPU decompression**, **`CyUI`/ImGui**) inject GPU passes directly into Cyveyl's `RenderGraph` on the **same Vulkan device and Bindless heap** — never create a second `VkDevice`.

### Ordered `RenderStage` Injection Points
| Stage | Purpose | Key `FrameBlackboard` Handles |
| --- | --- | --- |
| `FrameUpload` | GPU compute decompression (e.g. `CyFold` → VRAM) & pre-frame staging | `device`, `scene`, `cameraUniforms` |
| `PreCullCompute` | GPU particle/fluid simulation, procedural terrain meshlet generation | `hiZPyramid` (previous frame), `cameraUniforms` (`deltaTime`, `frameIndex`, `gpuCameraBufferAddr`) |
| `GeometryOpaque` | Inject opaque instances/meshlets into Visibility Buffer / depth | `visibilityBuffer`, `depthBuffer`, `hiZPyramid`, `scene` |
| `PreRayTrace` | Register/refit dynamic BLAS/TLAS geometry before RT passes | `rtScene`, `tlasHandle`, `tlasBindlessIndex` |
| `TransparentAndVolumetric` | Sprites, ribbons, smoke/fire rendered into HDR before post-process | `hdrColorTarget` (`ColorAttachment \| Storage \| Sampled`), `depthBuffer`, `hiZPyramid`, `motionVectors`, `gbufferNormals`, `tlasHandle` |
| `DebugOverlay` | 3D debug lines/primitives (`Cyphys`/`CyPhonyr`, depth-tested or overlay) before ToneMap AgX | `hdrColorTarget`, `depthBuffer` |
| `UiOverlay` | In-game HUD & `CyUI`/ImGui viewport after ToneMap AgX | `ldrOutputTarget` |

### Minimal C++20 Extension Example
```cpp
#include <cyveyl/Cyveyl.h>

class MyVfxExtension final : public cyveyl::renderer::IRenderExtension {
public:
    std::string_view getName() const noexcept override { return "MyVfx"; }

    cyveyl::renderer::RenderStageMask getSupportedStages() const noexcept override {
        return cyveyl::renderer::RenderStageMask::PreCullCompute |
               cyveyl::renderer::RenderStageMask::TransparentAndVolumetric;
    }

    cyveyl::Status onRegister(cyveyl::renderer::ExtensionContext& ctx) override {
        // Compile external Slang shaders sharing Cyveyl's Bindless set 0 layout via ctx.shaderSystem
        // and create pipelines/buffers on ctx.device.
        return cyveyl::Status::ok();
    }

    void onUnregister() override {
        // Destroy extension-owned pipelines & buffers.
    }

    cyveyl::Status recordPasses(cyveyl::renderer::RenderStage stage,
                                cyveyl::graph::RenderGraph& rg,
                                const cyveyl::renderer::FrameBlackboard& bb) override {
        if (stage == cyveyl::renderer::RenderStage::TransparentAndVolumetric &&
            bb.hdrColorTarget.valid() && bb.depthBuffer.valid()) {
            rg.addPass("MyVfx_Sprites", cyveyl::rhi::QueueType::Graphics,
                [&](cyveyl::graph::PassBuilder& b) {
                    b.readTexture(bb.depthBuffer,
                                  cyveyl::rhi::PipelineStage::EarlyFragmentTests |
                                      cyveyl::rhi::PipelineStage::LateFragmentTests,
                                  cyveyl::rhi::AccessFlags::DepthStencilRead,
                                  cyveyl::rhi::TextureLayout::DepthStencilReadOnly);
                    b.readWriteColorAttachment(bb.hdrColorTarget);
                },
                [...](const cyveyl::graph::RenderGraphContext& ctx, cyveyl::rhi::CommandList& cmd) {
                    // RenderGraph inserts all Vulkan Sync2 layout & memory barriers automatically!
                });
        }
        return cyveyl::Status::ok();
    }
};

// Register with uniform priority or per-stage priorities (lower runs earlier):
renderer.registerExtension(&myVfx, /*priority=*/0);
// Or per-stage:
renderer.registerExtension(
    &myVfx,
    cyveyl::renderer::ExtensionStagePriorities{}
        .set(cyveyl::renderer::RenderStage::PreCullCompute, -10)
        .set(cyveyl::renderer::RenderStage::TransparentAndVolumetric, 5));
```

### Sharing Cyveyl Slang Modules in External Shaders
Pass `${Cyveyl_SLANG_INCLUDE_DIRS}` (or `${Cyveyl_SHADERS_DIR}`) to `cyveyl_compile_slang_shader(...)` or `ShaderSystem::addDefaultIncludeDir(...)` so external `.slang` shaders can directly import:
```hlsl
import cyveyl.common.Bindless;    // or: import Bindless;
import cyveyl.common.Camera;      // or: import Camera;
import cyveyl.material.OpenPbrBsdf; // or: import OpenPbrBsdf;
```

## 5. Guaranteed Invariants
- Zero network downloads at configure or runtime.
- Zero Vulkan headers in `include/cyveyl/` (safe to include in backend-agnostic engine modules).
- Dynamic capability fallback: requesting `Hybrid`, `PathTraceRealtime`, or `PathTraceOffline` on a GPU without `VK_KHR_ray_query` automatically degrades to `RasterPure`.
- `GpuProfiler::exportChromeTraceJson()` exports standard Chrome Trace JSON directly loadable in `CyInsights` / `CyGPUInspector` / Perfetto.
