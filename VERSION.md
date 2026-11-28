# Cyveyl Version History

[Français](VERSION.fr.md)

## Current distribution

Version **0.1.0** is distributed as source, with optional locally built sandbox, examples and tests. No prebuilt installer is included. The human manual is supplied in English and French as `Documentation/Documentation.html`, generated with CyDoc **0.2.0**; the rendering library remains **0.1.0**.

### Current limitations

- The interactive sandbox is Win32-only. Linux/headless and Android ARM64 have build support but require target validation; Android tooling builds libraries, not an application. There is no Metal or DirectX backend.
- A Vulkan 1.3 version string alone does not guarantee the required baseline features. Ray-traced modes require ray queries and acceleration structures; mesh shaders are optional.
- Denoiser/upscaler hooks are extension interfaces, without bundled NRD, OIDN, DLSS, FSR or XeSS adapters.
- The optional glTF scene loader requires `Cyprisme::Gltf`. It currently creates default OpenPBR colors and does not transfer a complete glTF texture/material setup.
- External Cyprisme and Slang toolchains must be installed before an offline rendering build. Matching shaders and runtime resources must be deployed by the application.

Use the [issue tracker](https://github.com/MrMybal/Cyveyl/issues) for reports. These notes do not provide a bug-by-bug ticket inventory.

## 0.1.0 — Architecture and rendering features (Milestones 0 through 6)

- **Milestone 0 — RHI Vulkan 1.3/1.4, Slang & Render Graph**:
  - Offline vendored Vulkan third-party dependencies (`volk`, `Vulkan-Headers`, `VulkanMemoryAllocator`) with pinned commits and SHA-256 `third_party/manifest.json`.
  - Standalone `Cyveyl::Rhi` (strict Vulkan isolation inside `src/rhi/vulkan/`), dynamic hardware probing (`DeviceCapabilities`), Graphics/AsyncCompute/Transfer Timeline Semaphores, VMA, Global `BindlessHeap`, BDA, Dynamic Rendering, Swapchain + Headless offscreen mode.
  - `ShaderSystem` (`slangc` offline + optional `libslang` hot-reload) and `Cyveyl::RenderGraph` (DAG, dead-pass culling, Sync2 barriers, linear-scan VRAM aliasing, `GpuProfiler` Chrome Trace JSON).
- **Milestone 1 — `Cyprisme::Runtime` & Visibility Buffer**:
  - Consumes `Cyprisme::Runtime` + `cyprisme/CyprismeShared.slang` directly (zero geometry format duplication).
  - LWC `Camera` (`WorldPos`, infinite Reversed-Z, Halton jitter, motion vectors), `GpuScene`, and GPU-driven clustered Visibility Buffer (Frustum + Normal Cone + 2-pass Hi-Z occlusion culling, `VK_EXT_mesh_shader` + Compute/Indirect fallback, debug views).
- **Milestone 2 — Unified `OpenPBR` + Slabs Slang & Pure Raster**:
  - Composable `ISlab` (`VerticalLayer`, `HorizontalMix`) and `OpenPbrSlab` (EON diffuse, F82-tint conductor, exact 16×16 multi-scatter GGX LUTs, thin-film iridescence, coat, fuzz) passing the White Furnace Test at `0.015%–0.786%` error (`< 1%`).
  - Complete 13-pass Pure Raster PBR pipeline (CSM/PCF shadows, GTAO, Sky IBL, TAA, Auto-Exposure, Bloom, AgX/ACES tone mapping).
- **Milestone 3 — RT Acceleration Structures, Hybrid & Offline Ground-Truth PT**:
  - `RtScene` (BLAS/TLAS/CLAS from `cyprisme::buildBlasBuildDesc`, `buildClusterGroupBlasDescs`, `buildClusterAccelerationDescs`), Mode 2 Hybrid (`HybridLighting.slang`), and Mode 4 Offline Ground-Truth PT (`OfflinePathTracer.slang`).
- **Milestone 4 — Real-Time Wavefront PT, ReSTIR DI/GI, SVGF & Hooks**:
  - 32-bucket material-sorted Wavefront compute path tracer, ReSTIR DI (many-light RIS + spatio-temporal reuse), ReSTIR GI, SVGF denoiser (albedo demodulation + temporal moments + 3× À-Trous), and public `DenoiserHook` (NRD/OIDN) / `UpscalerHook` (DLSS-RR/FSR/XeSS) interfaces.
- **Milestone 5 — Virtualized DAG Streaming, GPU Skinning Refit & Multi-Scale LWC**:
  - `StreamingManager` (`cyprisme::PageStreamer` + `selectDagCut` + `DagCutGpu.slang`, Root Page 0 pinned), `SkeletalRefitPipeline` (`SkinningAndRefit.slang` GPU LBS + meshlet bounds refit + `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` BLAS refit), and km-safe `SkyAndMultiScale.slang` planetary atmosphere composition validated at `10^8 km` (`1e11 m`) with zero jitter.
- **Milestone 6 — Sandbox, Examples, Android Toolchain & Documentation**:
  - `cyveyl_sandbox` interactive Win32 + headless viewer, 3 integration examples (`HeadlessPathTrace`, `CyGameSdkViewportIntegration`, `MultiScalePlanetScene`), `scripts/{build,validate,build_android}.py`, `cmake/toolchains/android-arm64.cmake`, and complete architecture documentation.
