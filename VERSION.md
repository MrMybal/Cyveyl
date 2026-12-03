# Cyveyl Version History

[Français](VERSION.fr.md)

## Current distribution

Version **2.1.0** is distributed as source with CMake package export (`find_package(Cyveyl CONFIG REQUIRED)`), optional sandbox, integration examples (including standalone external plugin consumer `examples/ExternalExtensionPlugin`), and 20 automated CTest suites. The local HTML manual is supplied in English and French as `Documentation/Documentation.html`, generated with CyDoc **0.2.0**.

### Current scope & notes

- The interactive sandbox uses Win32 on Windows x64; portable headless builds and Android ARM64 library builds are supported via presets/toolchains. No Metal or DirectX backend is bundled (RHI isolation keeps `include/cyveyl/` strictly Vulkan-free for future backends).
- Ray-traced modes require `VK_KHR_ray_query` and `VK_KHR_acceleration_structure` (with automatic graceful fallback to `RasterPure`); `VK_EXT_mesh_shader`, `VK_KHR_ray_tracing_pipeline`, CLAS, OMM, SER, VRS, `VK_EXT_descriptor_buffer` (capability only, not enabled) and `VK_NV_device_diagnostic_checkpoints` are probed dynamically.
- External `Cyprisme` and `Slang` toolchains must be installed before building offline (zero network downloads at configure time).

Use the [issue tracker](https://github.com/MrMybal/Cyveyl/issues) for reports.

## 2.1.0 — ReSTIR Neighbour Selection, Duplication Map and Optional Tracing

- **Recompile every consumer: the layout of `renderer::Renderer` changes.** It gains private members
  (two pipelines and three per-pixel buffers for the passes below); no public API changes.
  `PathTraceRealtime` allocates 24 more bytes per pixel (about 50 MB at 1920×1080).
- `PathTraceRealtime`: ReSTIR DI and GI spatial reuse picks up to 4 neighbours by G-buffer
  compatibility (Junkins et al., HPG 2026) among 32 candidates in an 8-pixel disk, in a new pass,
  `Restir_SelectNeighbours`, shared by both. The fixed offsets and the binary depth/normal test are gone.
- `PathTraceRealtime`: GI duplication map (ReSTIR PT Enhanced, Lin et al. 2026) in a new pass,
  `RestirGi_Duplication`. Temporal reuse lowers its confidence cap where a sample is duplicated around a
  pixel, trading correlation for a small energy loss (about 0.5 % of the luminance in the test scenes).
- Measured at 1920×1080 on an RTX 3090 against a 1024 spp offline reference, SVGF off: relative MSE
  of the 48-frame mean -7 % (simple room) and -17 % (cluttered room), lag-3 temporal correlation -18 %
  and -22 %. The two passes add 0.8 to 0.9 ms of GPU time. See
  [`docs/PathTracingPipeline.md`](docs/PathTracingPipeline.md).
- **Optional CyInsightLib tracing** (`-DCYVEYL_TRACE=ON`, off by default): CPU scopes, frame markers,
  validation logs and GPU pass timings; `--trace` and `--trace-live` in the sandbox and the examples.
  See [`docs/Tracing.md`](docs/Tracing.md). New test: `cyveyl_trace_disabled`.
- Meta Quest 3: not re-run. The two new compute shaders (`RestirSelectNeighbours`,
  `RestirGiDuplication`) have not been tried on the headset.

## 2.0.1 — Per-Frame Tables, Clean Builds and the Quest 3 Status

- **Recompile every consumer: the layout of `scene::GpuScene` and `scene::RtScene` changes.** They gain
  three private members (the per-frame instance tables below); no public API changes.
- `GpuScene::syncToGpu` and `RtScene::syncFromScene` keep their per-frame instance tables between frames
  instead of allocating them (12 MB for 50 176 instances): median time -35 % for both; the data written is
  bit-identical.
- No warning with GCC and the Android NDK either (vendored headers included as system headers; Vulkan
  structure initialisation; seven flag conditionals fixed).
- The manual and `docs/` describe 2.0's frame, units and dependencies.
- **Known issue — Meta Quest 3 (Adreno 740)**: 13 of the 19 tests crash in the Adreno driver's shader
  compiler, as in 1.0.0, and two F16 convolutions of the neural runtime exceed their tolerance. See
  [`tools/quest3-adreno/`](tools/quest3-adreno/README.md) for the 16 compute shaders involved.

## 2.0.0 — Cyngine Foundation: CySkalyr Maths, Cyngine's Frame and Centimetres

Breaking release: Cyveyl now uses the types, maths, frame and unit shared by every Cyngine library.
Applications and render extensions written for 1.x must be ported; see
[`docs/CyngineFrameMigration.md`](docs/CyngineFrameMigration.md).

- **Dependencies**: CySokl **0.2**, CySkalyr **0.10** and Cyprisme **0.5** (`find_package(Cyveyl)` finds
  them). Static or shared CySkalyr/CySokl, one flavour for both.
- **Types**: every public type is a CySkalyr type written out (`cyskalyr::Vec3`, `cyskalyr::DVec3`,
  `cyskalyr::Mat4`, `cyskalyr::Frustum`...). `cyprisme/math` and `cyveyl/neural/Half.h` are gone (half
  floats: `cyskalyr/extra/Half.h`).
- **Frame and units**: +X forward, +Y right, +Z up, left-handed; 1 unit = 1 cm for every length; view
  space is the camera's own frame (depth is `view.x`); reversed infinite depth in Vulkan's native clip
  space; front faces are clockwise (`FrontFace::Clockwise` is the pipeline default).
- **Photometry** unchanged and documented on every intensity field: candela (point, spot, sphere),
  lux (sun), nits (rect lights, emission).
- **API**: `LightDesc::angularRadius` (sun) split from `radius`; `PlanetaryBodyDesc::radius` and
  `atmosphereHeight` in cm; `Camera::setSectorPosition(SectorCoord, Vec3, f64)`; fog, DoF, SSR, DDGI,
  subsurface, transmission and massive-instancing distances in cm.
- **Formats**: Cyprisme files of format 1.x (metres, +Y up) are refused by Cyprisme 0.5 and by
  `GpuScene::uploadAsset`; pipeline-cache files written by 1.x are ignored (cache format 2).
- **Fixes**: meshlet LOD levels come from the cluster DAG nodes (coarser meshlets were drawn over LOD 0);
  the translucent visibility pass keeps the nearest translucent fragment whatever the drawing order;
  Linux (GCC) and Android builds.
- **Experimental**: `Cyveyl::Neural` inference runtime (milestone N0).

## 1.0.0 — Complete Production Rendering Core & External Extension Architecture

- **External RenderGraph Extension Architecture**: `IRenderExtension` (7 ordered `RenderStage` injection points: `FrameUpload`, `PreCullCompute`, `GeometryOpaque`, `PreRayTrace`, `TransparentAndVolumetric`, `DebugOverlay`, `UiOverlay`), `FrameBlackboard` (Sync2-tracked handles + LWC camera uniforms + TLAS + shared `Device`/`BindlessHeap`/`ShaderSystem`), `Cyveyl_SHADERS_DIR` & `Cyveyl_SLANG_INCLUDE_DIRS` CMake exports, validated by `cyveyl_extension_hook_regression` and standalone external CMake consumer `examples/ExternalExtensionPlugin`.
- **Stereo VR, Reflections, Cinematic Post-Process & Low-Level Performance**:
  - Single-pass Stereo VR (`VK_KHR_multiview` + dynamic `VK_KHR_fragment_shading_rate` VRS via `Renderer::renderStereoFrame`).
  - Hierarchical **Hi-Z Screen-Space Reflections (SSR)** and **GPU Texture Streaming Mip-Feedback** (`MipFeedback.slang` → `TextureManager::processMipFeedbackFrame`, wired via `Renderer::setTextureManager`).
  - **256-bin trimmed log-luminance Histogram Auto-Exposure**, **Volumetric Screen-Space Light Shafts**, **FXAA 3.11 + Chromatic Aberration + Vignette + Film Grain**, and built-in **LDR (`.bmp`/`.ppm`) & Linear HDR (`.hdr`) frame capture**.
  - **Two-Pass Exact Intra-Frame Hi-Z Occlusion Culling** (zero popping), **Multi-Threaded RenderGraph Batch CommandList Recording**, **GPU Crash Breadcrumbs / `VK_NV_device_diagnostic_checkpoints`**.
- **Order-Independent Transparency (WBOIT)**: McGuire & Bavoil (2013) weighted blended OIT with per-attachment `independentBlend` (`BlendMode::WboitRevealage`) across Modes 1 & 2 (`cyveyl_wboit_regression`).
- **Next-Gen RT, Instancing & Built-In Hooks (v0.6)**: 100k+ GPU Indirect Instancing, Paged Virtual Shadow Maps (VSM), Analytical Heitz LTC `AreaRect` Lights, DDGI ray-traced probes, Hardware `VK_KHR_ray_tracing_pipeline` + Hardware SER (`VK_NV_ray_tracing_invocation_reorder`), and concrete `SpatialTemporalUpscalerHook` & `JointBilateralDenoiserHook`.
- **Pipelining, IBL, Clustered Lights & Cinematic Effects (v0.5)**: 3-slot CPU/GPU Frames-in-Flight, HDRI `.hdr` + GPU IBL prefiltering, 3D Clustered Light Culling (16×9×24) + 2×2 Local Spot Shadow Atlas, Projected OBB Decals, physical Depth of Field, Motion Blur, and 3D `.cube` Color Grading LUTs.
- **Runtime Async Streaming, Multi-Queue Overlap & Robustness (v0.4)**: 100% async `cyprisme::AsyncPageLoader` over dedicated Transfer staging ring-buffer (zero `waitIdle()`), RenderGraph AsyncCompute overlap via Timeline Semaphores, disk `VkPipelineCache`, swapchain resize & `VK_ERROR_DEVICE_LOST` handling.
- **Advanced Materials, Hardware CLAS/OMM & Volumetrics (v0.3)**: Hardware `VK_NV_cluster_acceleration_structure`, `VK_EXT_opacity_micromap`, Beer-Lambert refractive glass, SSS, Screen-Space Refraction, 4-Cascade CSM, Froxel Volumetric Fog, and Volumetric Clouds.

## 0.1.0 — Core Architecture & Initial 4-Mode Pipeline (Milestones 0–6)

- Offline vendored Vulkan 1.3/1.4 RHI (`volk`, VMA, Vulkan-Headers), declarative RenderGraph, `Cyprisme::Runtime` Visibility Buffer, unified OpenPBR + Slang Slabs (White Furnace Test `< 1%`), Hybrid & Offline PT, Wavefront RT-PT + ReSTIR DI/GI + SVGF, DAG streaming + GPU skinning/BLAS refit + `10^8 km` LWC Multi-Scale atmosphere, sandbox, examples, and Android ARM64 toolchain.
