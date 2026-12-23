# Cyveyl Consumer Handoff Guide

> **Known issue — Meta Quest 3 (Adreno 740).** Measured with 2.0.1 and not re-run since: 13 of the 19 tests crash in the shader compiler of the Adreno driver (`libllvm-qgl.so`) when their pipelines are created, as in 1.0.0, and `cyveyl_neural_op_parity_regression` exceeds its tolerance on two F16 convolutions. The 16 compute shaders that crash the compiler with both the 1.0.0 and the 2.0.x SPIR-V: `ClusterCull`, `ClusterCullPass1`, `ClusterCullPass2`, `ClusteredLights`, `DagCutGpu`, `DdgiTraceProbes`, `DdgiUpdateIrradiance`, `DdgiUpdateVisibility`, `DebugVisualize`, `DepthOfField`, `ExtHookSim`, `Gtao`, `HizSsr`, `HybridLighting`, `MassiveInstanceCull`, `MipFeedback`. Cyveyl's GPU passes therefore do not run on this headset. Details, probe and results: [`tools/quest3-adreno/`](../tools/quest3-adreno/README.md).
>
> **2.7.0 changes the layout of `RenderSettings`, `renderer::Renderer`, `scene::GpuScene`,
> `scene::Camera`, `DeviceDesc` and `DeviceCapabilities`, and adds functions to `rhi::Device`**:
> every consumer must recompile against the 2.7.0 headers, and rebuild all the shaders. A host that
> builds them from its own list adds the ten optional files named at the top of the 2.7.0 notes in
> [VERSION.md](../VERSION.md); without them everything is drawn, slower, cutouts and massive
> batches lose their exact shadows, and a massive instance that was hidden may show one frame late. What else a host may have to change: paths given as text are
> UTF-8; a host that submits to another `VkQueue` itself waits for
> `queueTimelineValue(QueueType::Graphics)` after an upload; an extension that reads the CPU
> descriptions of the lights divides them by `GpuScene::luminanceUnit()`.
>
> **2.6.0 changes the layout of `RenderSettings` and `renderer::Renderer`, and
> `RenderStage::Count`** (`enableOpaqueLighting`, `enableRayScene`, `RenderStage::OpaqueLighting`):
> every consumer must recompile against the 2.6.0 headers. A host that builds Cyveyl's shaders from
> its own list adds `VisibilitySkyMotion.cs.spv` (section 4, "Lighting the Opaque Surfaces").
>
> **2.5.0 changes the layout of `RenderSettings`, `renderer::Renderer`, `scene::GpuScene` and
> `scene::TextureManager`** (lifetime of textures, meshes and materials, mips loaded by the host,
> virtual textures): every consumer must recompile against the 2.5.0 headers.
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
(Cyprisme 0.9, CySkalyr 0.12.1 and CySokl 0.4.0, in the flavour Cyveyl was built with: static, or shared for both).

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
| `OpaqueLighting` | Light the opaque surfaces, or add to their lighting, under the transparency, SSR and fog (raster modes, Hybrid, stereo; see below) | `hdrColorTarget` (the opaque image, sky included), `visibilityBuffer`, `visibleClusters`, `depthBuffer`, `hiZPyramid`, `motionVectors`, `tlasHandle`; the `frameData` images are not written yet |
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

### Lighting the Opaque Surfaces (`RenderStage::OpaqueLighting`)
An extension that computes the lighting itself (radiance cache, neural lighting) sets, in the raster
modes or Hybrid:

- `RenderSettings::enableOpaqueLighting = false`: the pass `VisibilitySkyMotion` writes the sky, the
  motion vectors and black surfaces (0, 0, 0, 1). Not recorded any more: `VisibilityResolve_OpenPBR`,
  `ForwardPlus_*`, `HybridLighting_RayQuery_OpenPBR`, `GTAO`, `ClusteredLightCull_3D`,
  `LocalLightShadowAtlas`, and the sun's shadow maps unless the volumetric fog reads them.
- `RenderSettings::enableRayScene = true` when it traces rays in a raster mode: `tlasHandle`,
  `tlasBindlessIndex` and `rtScene` are then valid, without the cost of DDGI.
- `RenderStageMask::OpaqueLighting` in `getSupportedStages()`, and writes `bb.hdrColorTarget` there.
  It is the opaque image of the frame, only valid for that stage; WBOIT, refraction, SSR, fog, TAA and
  post-processing then run on what the extension wrote.

The stage is called whatever `enableOpaqueLighting` says, so an extension can also add to Cyveyl's own
lighting. It is not called by the path-traced modes nor by the direct visibility debug views; stereo
frames call it with their two-layer targets and always light the surfaces. The `frameData` images are
written after it. Settings to choose with it: `enableDdgi` keeps tracing its probes (turn it off when
nothing reads them), and `enableSsr` adds its reflections to the extension's image instead of
replacing an environment reflection (turn it off when the extension computes reflections).

A host that compiles Cyveyl's shaders from its own list (Cyngine: `Render.cymodule`) adds the entry
`csVisibilitySkyMotion` of `shaders/cyveyl/raster/VisibilityResolve.slang`, compute, output
`VisibilitySkyMotion.cs.spv`. Without that file everything else works, `enableOpaqueLighting = false`
is ignored and the log says so once.

## 5. Guaranteed Invariants
- Zero network downloads at configure or runtime.
- Zero Vulkan headers in `include/cyveyl/` apart from `cyveyl/interop/VulkanInterop.h` (every other header is safe to include in backend-agnostic engine modules).
- Dynamic capability fallback: requesting `Hybrid`, `PathTraceRealtime`, or `PathTraceOffline` on a GPU without `VK_KHR_ray_query` automatically degrades to `RasterPure`.
- File names in any letters. A path is a `std::filesystem::path`, or text in **UTF-8** (`DeviceDesc::pipelineCachePath`, `Device::savePipelineCache`, `ShaderCompileRequest::defines`, the messages of a `Status`, debug names), as in CySokl and Cyprisme. Convert with `pathToUtf8()` / `pathFromUtf8()` of `cyveyl/core/Path.h`, never with `path.string()`, which on Windows depends on the code page of the system and throws for a letter it does not have. Meshes and `.gltf` files with separate buffers are opened by Cyprisme, by a UTF-8 name since its version 0.8.1.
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

## 7. Textures, Meshes and Materials Owned by the Host

Everything here is off until the host calls it, creates no thread and opens no file. Uploads are
recorded in order on the graphics queue (after the asynchronous compute work in flight) and never
waited for inside a frame.

- **Lifetime**: `TextureManager::createTextureFromMips`, `replaceTextureMips`, `destroyTexture`,
  `isTextureAlive` (slots carry a generation, a destroyed slot samples the fallback texture);
  `GpuScene::removeMesh`, `removeMaterial` (anywhere; `meshCount` and `materialCount` still count
  slots, `liveMeshCount` and `liveMaterialCount` count the living ones), `MeshCpuData::None` or
  `HostKeeps` when the host keeps or drops the CPU data. `checkpoint` and `rollbackTo` keep their
  meaning.
- **Pipelines**: a technique's pipelines are created when a frame first needs them;
  `Renderer::prepareTechniques` creates them ahead of time (loading screens).
- **Mips loaded by the host**: `createTextureTail` with the coarse mips (`HostMipTextureDesc`,
  `firstMip` the finest one given), then `addFinerMips(handle, firstMip, mips)` with the mips from
  `firstMip` to the finest held, and `dropFinerMips(handle, keepFromMip)`. The new texture is
  sampled once its upload completed: `pollTextureUploads()` (also called by the mip feedback
  frame) installs it, `isTextureReady` and `targetTopMip` tell where it stands. With
  `RenderSettings::enableTextureMipFeedback`, `readTextureMipFeedback()` gives the mip each slot
  wants. Such a texture is never streamed by Cyveyl.
- **Sparse virtual textures** (`cyveyl/scene/VirtualTextures.h`): the host keeps the page table
  and decides which tile goes in which slot (CyTexyr's `SvtPageTable`, layouts copied in
  `scene::svt`, no dependency). `VirtualTextureManager::createVirtualTexture` takes the
  description, the mip tail and optionally the first page entries; `uploadTiles` copies tile
  payloads (borders included) into slots of the physical cache; `updatePageEntries` takes the
  changed entries (each virtual tile pointing at its finest resident ancestor). Order within a
  frame: entries of the evicted tiles, tiles, entries of the tiles loaded. The material takes
  `materialTextureIndex(handle)` in any of its four texture fields with a valid `samplerIndex`.
  Filtering is trilinear without anisotropy; the tracers, bounces, DDGI and ReSTIR read the
  finest resident tile. `RenderSettings::enableVirtualTextureFeedback` collects the tiles each
  view wants for the first 16 virtual textures (`feedbackSlot`), read one frame later with
  `Renderer::readVirtualTextureFeedback()` (packed words, sorted, unique).
- **Virtual against ordinary**: with every tile resident and a view at or under one texel per
  pixel, an RGBA8 virtual texture gives the image of the same ordinary texture within 1/255 per
  channel, BC1 within 4/255 (bilinear weights are 8-bit fractions of a texel in a cache of a
  different size). Further away the virtual texture filters the two nearest resident mips; the
  ordinary texture uses the hardware's trilinear and anisotropic filtering.

