# Cyveyl Consumer Handoff Guide

> **Known issue — Meta Quest 3 (Adreno 740).** Measured with 2.0.1 and not re-run since: 13 of the 19 tests crash in the shader compiler of the Adreno driver (`libllvm-qgl.so`) when their pipelines are created, as in 1.0.0, and `cyveyl_neural_op_parity_regression` exceeds its tolerance on two F16 convolutions. The 16 compute shaders that crash the compiler with both the 1.0.0 and the 2.0.x SPIR-V: `ClusterCull`, `ClusterCullPass1`, `ClusterCullPass2`, `ClusteredLights`, `DagCutGpu`, `DdgiTraceProbes`, `DdgiUpdateIrradiance`, `DdgiUpdateVisibility`, `DebugVisualize`, `DepthOfField`, `ExtHookSim`, `Gtao`, `HizSsr`, `HybridLighting`, `MassiveInstanceCull`, `MipFeedback`. Cyveyl's GPU passes therefore do not run on this headset. Details, probe and results: [`tools/quest3-adreno/`](../tools/quest3-adreno/README.md).
>
> **2.3.0 adds members to public structures** (`RenderSettings`, `DeviceDesc`, `DeviceCapabilities`,
> `FrameBlackboard`, `rhi::Swapchain`, `rhi::Format`...) and changes the layout of `renderer::Renderer`,
> `scene::GpuScene` and `scene::TextureManager`, as 2.2.0 changed `scene::StreamingManager`: every
> consumer must recompile against the 2.3.0 headers.

This document defines the stable integration contract for downstream engines and applications (`CyGameSDK`, `CyUI`, `Cy3DView`, `CyVR_UI`, `Cyngine`) consuming an installed **Cyveyl** package.

## 1. Installed Package Layout (`build/install`)
- `lib/cmake/Cyveyl/CyveylConfig.cmake` — exports separate targets `Cyveyl::Rhi`, `Cyveyl::RenderGraph`, `Cyveyl::Core`, `Cyveyl::Cyveyl` (plus optional `Cyveyl::Gltf`), along with `Cyveyl_SHADERS_DIR`, `Cyveyl_SLANG_INCLUDE_DIRS`, and `SlangShaders.cmake`.
- `lib/Cyveyl{Rhi,RenderGraph,Core}.lib`, plus `CyveylNeural.lib` only when built with `CYVEYL_ENABLE_NEURAL=ON` (frozen, linked by nothing) (Release only, like the CySkalyr and CySokl prefixes it links: a Debug consumer needs Debug builds of all three).
- `include/cyveyl/Cyveyl.h` — umbrella header (0 Vulkan headers exposed), including `RenderExtension.h` and `FrameBlackboard.h`. `include/cyveyl/interop/VulkanInterop.h` — opt-in host interop header (Vulkan types; not included by `Cyveyl.h`).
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
(Cyprisme 0.8, CySkalyr 0.12.1 and CySokl 0.4.0, in the flavour Cyveyl was built with: static, or shared for both).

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
- Zero Vulkan headers in `include/cyveyl/` apart from `cyveyl/interop/VulkanInterop.h` (every other header is safe to include in backend-agnostic engine modules).
- Dynamic capability fallback: requesting `Hybrid`, `PathTraceRealtime`, or `PathTraceOffline` on a GPU without `VK_KHR_ray_query` automatically degrades to `RasterPure`.
- `GpuProfiler::exportChromeTraceJson()` exports standard Chrome Trace JSON directly loadable in `CyInsights` / `CyGPUInspector` / Perfetto.

## 6. Host Engine Integration and Neural Rendering

A host engine (Cyngine) can own what Cyveyl would otherwise own, and bring its own neural rendering;
the full guide is [`NeuralHostIntegration.md`](NeuralHostIntegration.md).

- **Window and surface**: `DeviceDesc::headless = false` with `instanceExtensions`, and
  `SwapchainDesc::createSurface`.
- **Threads**: `RenderGraph::setRecordingExecutor` (parallel recording) and
  `StreamingManager::setPageExecutor` (page decoding); with both set, Cyveyl creates no thread.
- **Log, memory, shaders**: `setLogSink`, `DeviceDesc::hostAllocation` (Vulkan and VMA CPU
  allocations), `CYVEYL_RUNTIME_SLANGC=OFF` (no process launched; precompiled SPIR-V only).
- **Scene**: `GpuScene::removeInstance` (generational handles); `Renderer::captureLdrTexture`.
- **Neural rendering**: device extensions and features (`hostDeviceRequest`), Vulkan objects
  (`cyveyl/interop/VulkanInterop.h`), raw Vulkan passes (`addNativePass`), flat FP32 buffers
  (`FlatBufferPasses`), frame data (`RenderSettings::frameData`), `ReconstructionHook`, the final
  image without UI and presentation pacing (`presentWithId`, `waitForPresent`), path tracer shader
  hooks (`CYVEYL_HOST_SHADER_HOOKS_DIR`), host textures and mip providers. None of it costs
  anything when unused.
