# Cyveyl Path Tracing & Denoising Pipeline

Cyveyl supports four unified render modes selectable per-frame via `RenderSettings::mode`:

| Mode | Pipeline | Primary Visibility | Direct / Indirect Lighting | Target Use Case |
| :--- | :--- | :--- | :--- | :--- |
| `RasterPure` | Visibility Buffer + Deferred Resolve | Meshlet / Hi-Z (Mesh Shaders or Compute/Indirect) | CSM/PCF Shadows + GTAO + Sky IBL + OpenPBR | Universal Vulkan 1.3+ fallback (0.53 ms @ 720p RTX 3090) |
| `Hybrid` | Visibility Buffer + `VK_KHR_ray_query` | Shared Visibility Buffer | Ray-traced soft shadows + stratified 1-bounce GI/reflections | High-framerate RT visuals (1.50 ms @ 720p RTX 3090) |
| `PathTraceRealtime` | Wavefront + ReSTIR DI/GI + SVGF | Shared Visibility Buffer | 32-bucket material-sorted Wavefront + ReSTIR DI + ReSTIR GI + SVGF | Real-time 1 spp Path Tracing (1.56 ms @ 720p RTX 3090) |
| `PathTraceOffline` | Progressive Unbiased PT | Pure `VK_KHR_ray_query` | Multi-bounce NEE + OpenPBR + Russian Roulette | Ground-Truth reference & look-dev validation |

## 1. RT Acceleration Structures (`RtScene`)
- Consumes `cyprisme::buildBlasBuildDesc`, `buildClusterGroupBlasDescs`, `buildClusterAccelerationDescs` (hardware CLAS probe via `VK_NV_cluster_acceleration_structure`), and `buildDynamicBlasRefitDesc` directly from `Cyprisme::Runtime`.
- TLAS is rebuilt camera-relative (double-precision subtraction on CPU) and bound into global Bindless Set 0, binding 4 (`RaytracingAccelerationStructure gAccelerationStructures[]`).
- Dynamic skeletal/deformed meshes execute in-place `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` refit via `RtScene::refitMeshBlas`.

## 2. Wavefront Compute Path Tracing & ReSTIR DI/GI
1. `WavefrontPrimary.slang`: Decodes Visibility Buffer triangles into G-Buffer guides (`albedo`, `normalRoughness`, `linearDepth`, `motionVectors`, `emission`) and emits compacted primary bounce rays tagged with a 32-bucket material coherence key (with hardware SER capability flag).
2. `csWavefrontBucketPrefix` + `csWavefrontBucketScatter`: Groups rays by material/roughness bucket before traversal.
3. `RestirDi.slang`: Initial RIS candidate sampling (scales to thousands of lights in `O(M)`) + motion-vector temporal reuse + 4-neighbor spatial reuse with visibility validation.
4. `WavefrontTrace.slang` + `RestirGi.slang`: Multi-bounce traversal populating GI reservoirs, followed by spatio-temporal GI reuse and combination with ReSTIR DI + emission.

## 3. SVGF Denoiser & Extensible Hooks
- **Native SVGF (`Svfg.slang`)**: Albedo demodulation, motion-vector temporal accumulation with normal/depth disocclusion rejection, variance/moments estimation, and 3-iteration edge-stopping À-Trous wavelet filtering (`step = 1, 2, 4`) + final albedo remodulation (and `DebugViewMode::Variance` heatmap).
- **External Hooks**:
  - `DenoiserHook` (`include/cyveyl/renderer/DenoiserHook.h`): Plug in NVIDIA NRD or Intel OIDN directly inside the RenderGraph.
  - `UpscalerHook` (`include/cyveyl/renderer/UpscalerHook.h`): Plug in DLSS-RR, AMD FSR, or Intel XeSS instead of native TAA.
