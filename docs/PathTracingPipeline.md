# Cyveyl Path Tracing & Denoising Pipeline

Cyveyl supports four unified render modes selectable per-frame via `RenderSettings::mode`:

| Mode | Pipeline | Primary Visibility | Direct / Indirect Lighting | Target Use Case |
| :--- | :--- | :--- | :--- | :--- |
| `RasterPure` | Visibility Buffer + Deferred Resolve | Meshlet / Hi-Z (Mesh Shaders or Compute/Indirect) + Translucent Pass | 4-Cascade CSM (2×2 Atlas) + GTAO + Sky/Clouds + Screen-Space Refraction + Froxel Fog + OpenPBR | Universal Vulkan 1.3+ fallback |
| `Hybrid` | Visibility Buffer + `VK_KHR_ray_query` | Shared Visibility Buffer | Ray-traced soft shadows + stratified 1-bounce GI/reflections/refraction + RT Froxel Fog & Clouds | High-framerate RT visuals |
| `PathTraceRealtime` | Wavefront + ReSTIR DI/GI + SVGF | Shared Visibility Buffer | Transmission-aware 32-bucket Wavefront + ReSTIR DI/GI + Beer-Lambert Refraction + SVGF | Real-time 1 spp Path Tracing |
| `PathTraceOffline` | Progressive Unbiased PT | Pure `VK_KHR_ray_query` | Multi-bounce NEE + OpenPBR + Beer-Lambert Refraction & SSS + Volumetric Clouds | Ground-Truth reference & look-dev validation |

## 1. RT Acceleration Structures (`RtScene`)
- Consumes `cyprisme::buildBlasBuildDesc`, `buildClusterGroupBlasDescs`, `buildClusterAccelerationDescs`, `buildOmmBuildDesc`, and `buildDynamicBlasRefitDesc` directly from `Cyprisme::Runtime`.
- **Hardware CLAS (`VK_NV_cluster_acceleration_structure`)**: On supported GPUs (e.g., RTX 3090), LOD-0 meshlet clusters from `cyprisme::buildClusterAccelerationDescs` are built directly on GPU via the 2-stage CLAS pipeline (`BUILD_TRIANGLE_CLUSTER_NV` -> `BUILD_CLUSTERS_BOTTOM_LEVEL_NV`) with `geometryIndex = clusterIdx`, consumed natively by `VK_KHR_ray_query` (`CommittedGeometryIndex()`) with automatic fallback to standard BLAS when unavailable.
- **Hardware Opacity Micromaps (`VK_EXT_opacity_micromap`)**: Assets carrying `cyprisme::OmmData` build hardware `VkMicromapEXT` objects attached directly to BLAS geometry inputs.
- **Hardware SER (`VK_NV_ray_tracing_invocation_reorder`)**: Capability & hardware reordering hint are probed at device creation (`hasShaderExecutionReordering`, `hasHardwareSerReordering`) and paired with 32-bucket transmission/material-aware Wavefront ray sorting.
- TLAS is rebuilt camera-relative (double-precision subtraction on CPU) and bound into global Bindless Set 0, binding 4 (`RaytracingAccelerationStructure gAccelerationStructures[]`).
- Dynamic skeletal/deformed meshes execute in-place `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` refit via `RtScene::refitMeshBlas`.

## 2. Shadows, Volumetric Clouds & Froxel Volumetric Fog (`v0.3`)
- **4-Cascade CSM Shadow Atlas (`DirectionalShadowMap_CSM4`)**: Pure Raster renders 4 logarithmic-linear camera frustum cascades into a single 2×2 `D32_FLOAT` atlas (`2*res × 2*res`) with per-cascade PCF 3×3 filtering in `VisibilityResolve.slang`.
- **Volumetric Clouds (`SkyAndMultiScale.slang`)**: `evaluateVolumetricClouds` ray-marches a 1.5–3.8 km procedural 3D FBM cloud deck with dual-lobe Henyey-Greenstein phase + Beer-Powder multiple scattering, shared across Raster, Hybrid, and Path Tracing.
- **Froxel Volumetric Fog (`VolumetricFog.slang`)**: 3-pass compute pipeline (`csVolumetricInject` -> `csVolumetricAccumulate` -> `csVolumetricComposite`) on a `64×36×32` froxel grid tiled into 2D `RGBA16_FLOAT` images, shadowed via 4-cascade CSM in RasterPure or `VK_KHR_ray_query` in Hybrid/RT modes.

## 2. Wavefront Compute Path Tracing & ReSTIR DI/GI
1. `WavefrontPrimary.slang`: Decodes Visibility Buffer triangles into G-Buffer guides (`albedo`, `normalRoughness`, `linearDepth`, `motionVectors`, `emission`) and emits compacted primary bounce rays tagged with a 32-bucket material coherence key (with hardware SER capability flag).
2. `csWavefrontBucketPrefix` + `csWavefrontBucketScatter`: Groups rays by material/roughness bucket before traversal.
3. `RestirDi.slang`: Initial RIS candidate sampling (scales to thousands of lights in `O(M)`) + motion-vector temporal reuse + spatial reuse of up to 4 neighbours, with a shadow ray on the selected sample.
4. `WavefrontTrace.slang` + `RestirGi.slang`: Multi-bounce traversal populating GI reservoirs, followed by spatio-temporal GI reuse and combination with ReSTIR DI + emission.
5. `csRestirSelectNeighbours` (pass `Restir_SelectNeighbours`, after `RestirDi_Initial`) chooses the spatial neighbours of both DI and GI by G-buffer compatibility (Junkins et al., HPG 2026): 32 candidates drawn in an 8-pixel disk (R2 sequence, concentric mapping), score `exp(-|x - y| / s) * max(n.n', 0)^8` with `s = sqrt(0.05 d^2 / pi)`, and up to 4 kept without replacement (A-ES), stopping early once more than 4 candidates score above 0.5. The score only reads the G-buffer, so the choice adds no bias. The paper's 30-pixel radius assumes shifts that test visibility for every candidate; Cyveyl traces a shadow ray for the selected sample only, and at 1920x1080 a 30-pixel radius doubled the relative MSE while 12 pixels was already worse than 8.
6. `csRestirGiDuplication` (pass `RestirGi_Duplication`) builds a duplication map after GI reuse (ReSTIR PT Enhanced, Lin et al. 2026, Section 5): each pixel counts the pixels of its 17x17 neighbourhood that hold the same GI sample, divided by 288. The next frame's GI temporal reuse caps the history confidence at `lerp(20, 1, score^0.1)` times the current one. This reduces correlated blotches at the cost of a small energy loss where samples are duplicated. DI reservoirs carry no candidate identity (a point light gives the same sample to independent candidates), so the map applies to GI only.

## 3. SVGF Denoiser & Extensible Hooks
- **Native SVGF (`Svfg.slang`)**: Albedo demodulation, motion-vector temporal accumulation with normal/depth disocclusion rejection, variance/moments estimation, and 3-iteration edge-stopping À-Trous wavelet filtering (`step = 1, 2, 4`) + final albedo remodulation (and `DebugViewMode::Variance` heatmap).
- **External Hooks**:
  - `DenoiserHook` (`include/cyveyl/renderer/DenoiserHook.h`): Plug in NVIDIA NRD or Intel OIDN directly inside the RenderGraph.
  - `UpscalerHook` (`include/cyveyl/renderer/UpscalerHook.h`): Plug in DLSS-RR, AMD FSR, or Intel XeSS instead of native TAA.

## 4. Runtime Performance, Async Streaming & Multi-Queue Overlap (`v0.4`)
- **100% Asynchronous Streaming (`StreamingManager::updateMeshStreamingAsync`, `GpuScene`)**: Pairs `cyprisme::AsyncPageLoader` (`MemoryPageIoBackend` / `MappedFilePageIoBackend`) with `VulkanDevice`'s persistent **Staging Ring-Buffer** on the dedicated `QueueType::Transfer` family (`enqueueAsyncBufferUploads`) and timeline-tracked deferred buffer destruction (`deferDestroyBuffer` / `collectGarbage`) — **zero `waitIdle()` stalls during frame streaming**. Pages are decoded on one thread per loader, or with no thread created on a host executor given by `StreamingManager::setPageExecutor` (`cyprisme::IPageExecutor`).
- **Multi-Queue Async Compute Overlap (`RenderGraph::executeMultiQueue`)**: Greedy queue-coalescing DAG scheduler with concurrency-safe VRAM aliasing and Timeline Semaphore cross-queue synchronization:
  - `RasterPure`: overlaps `BuildHiZPyramid` + `GTAO` (`AsyncCompute`) with `DirectionalShadowMap_CSM4` (`Graphics`).
  - `PathTraceRealtime`: overlaps `WavefrontMaterialSort` + `WavefrontTrace_OpenPBR` (`AsyncCompute`) with `RestirDi_Initial` + `RestirDi_SpatioTemporal` (`Graphics`), and offloads `SVGF` to `AsyncCompute`.
  - `SkeletalRefitPipeline`: executes `ComputeSkinning_LBS` + `RefitMeshletBounds_GPU` directly on `AsyncCompute`.
- **Disk `VkPipelineCache`, Swapchain Resize & `VK_ERROR_DEVICE_LOST`**: `DeviceDesc::pipelineCachePath` loads/saves driver-validated `VkPipelineCache` blobs for instant warm startup (`>100×` faster pipeline init on RTX 3090); `VulkanSwapchain` cleanly handles `VK_SUBOPTIMAL_KHR`, `VK_ERROR_OUT_OF_DATE_KHR`, and minimized `0×0` windows; `VK_ERROR_DEVICE_LOST` triggers `DeviceLostCallback`, propagates `StatusCode::DeviceLost`, and allows clean shutdown and device recreation.

## 5. CPU/GPU Frames-in-Flight, HDRI IBL, Clustered Lights, Decals & Cinematic Post-FX (`v0.5`)
- **CPU/GPU Frames-in-Flight (`RenderSettings::framesInFlight = 1..3`)**: 3-slot parameter & scene buffer rings (`GpuScene::syncToGpu(..., frameSlot)` + `Renderer::inFlightSlots_`) allow up to 3 overlapping GPU frames (`frameSlot = frameCounter % framesInFlight`). Each slot is reclaimed by waiting on its own timeline value; every graph batch waits on the previous frame's Graphics and AsyncCompute timelines. `Swapchain::present()` no longer blocks the CPU (acquire/render-finished binary semaphores); `VK_SUBOPTIMAL_KHR` is a success that sets `needsResize()`. `Renderer::flushInFlightFrames()` drains everything.
- **HDRI IBL (`TextureManager` + `IblPrefilter.slang`)**: Native Radiance `.hdr` (RGBE) loader/writer + GPU `csPrefilterIrradiance` (128×64) and 5-mip GGX `csPrefilterSpecular` (256×128), consumed seamlessly across all 4 render modes via `SkyAndMultiScale.slang`.
- **3D Clustered Light Culling & Local Shadows (`ClusteredLights.slang`)**: `16×9×24` logarithmic frustum cluster grid running on `AsyncCompute` + 2×2 `LocalShadowAtlas` (`D32_FLOAT` reversed-Z perspective PCF 3×3) for up to 4 shadow-casting `Spot`/`Point` lights.
- **Projected OBB Decals & Cinematic Post-Processing**: Camera-relative `GpuDecal` OBB projection in `VisibilityResolve.slang`, thin-lens Vogel-disk `DepthOfField.slang`, velocity-driven `MotionBlur.slang`, and trilinear 3D Color Grading LUT (`.cube` parser + presets) in `ToneMapAgX.slang`.
