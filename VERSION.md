# Cyveyl Version History

[Français](VERSION.fr.md)

## Current distribution

Version **1.0.0** is distributed as source with CMake package export (`find_package(Cyveyl CONFIG REQUIRED)`), optional sandbox, integration examples (including standalone external plugin consumer `examples/ExternalExtensionPlugin`), and 15 automated CTest suites. The local HTML manual is supplied in English and French as `Documentation/Documentation.html`, generated with CyDoc **0.2.0**.

### Current scope & notes

- The interactive sandbox uses Win32 on Windows x64; portable headless builds and Android ARM64 library builds are supported via presets/toolchains. No Metal or DirectX backend is bundled (RHI isolation keeps `include/cyveyl/` strictly Vulkan-free for future backends).
- Ray-traced modes require `VK_KHR_ray_query` and `VK_KHR_acceleration_structure` (with automatic graceful fallback to `RasterPure`); `VK_EXT_mesh_shader`, `VK_KHR_ray_tracing_pipeline`, CLAS, OMM, SER, VRS, `VK_EXT_descriptor_buffer` (capability only, not enabled) and `VK_NV_device_diagnostic_checkpoints` are probed dynamically.
- External `Cyprisme` and `Slang` toolchains must be installed before building offline (zero network downloads at configure time).

Use the [issue tracker](https://github.com/MrMybal/Cyveyl/issues) for reports.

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
