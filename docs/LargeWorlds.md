# Cyveyl Large World Coordinates (LWC), Multi-Scale Rendering & Virtualized Streaming

## 1. Camera-Relative Large World Coordinates (`10^8 km` / `1e13 cm`)
- Cyngine's frame and unit: +X forward, +Y right, +Z up, left-handed, 1 unit = 1 cm (see [`CyngineFrameMigration.md`](CyngineFrameMigration.md)).
- All scene transforms (`InstanceDesc::worldPos`, `LightDesc::worldPos`, `PlanetaryBodyDesc::worldPos`) and camera coordinates (`Camera::worldPosition()` / `cyskalyr::SectorCoord`) are `cyskalyr::DVec3` (`f64`).
- On every frame (`GpuScene::syncToGpu` & `RtScene::syncFromScene`), positions are converted to camera-relative `float3` via `cyskalyr::toCameraRelative(entityPos, cameraPos)` (subtracted in `f64`, rounded once to `f32`).
- The GPU camera always resides at `(0, 0, 0)` with an infinite **Reversed-Z** projection (`near -> 1.0`, `far -> 0.0`).
- Validated by `StreamingAndLwcRegression.cpp`: rendering at `10^8 km` (`1e13` cm) matches the same scene at the origin (raster 71.37 dB PSNR, hybrid ray-traced 35.13 dB: stochastic lighting; zero visible jitter).

## 2. Multi-Scale Planetary & Orbital Composition (`SkyAndMultiScale.slang`)
- `GpuScene::setPlanetaryBody(PlanetaryBodyDesc)` tracks Earth-sized or larger planetary bodies in `double` precision.
- Inside `SkyAndMultiScale.slang`, orbital ray-sphere intersections and 12-step Rayleigh + Mie atmospheric scattering operate in **kilometers** (`kKilometresPerUnit`, `common/Units.slang`) so planets millions of kilometers wide compose seamlessly behind 1:1 local scenes without float32 overflow or Z-fighting.

## 3. Virtualized DAG Streaming (`StreamingManager` + `DagCutGpu.slang`)
- Connects directly to `cyprisme::selectDagCut` (zero-allocation scratch buffers) and `cyprisme::PageStreamer` under a strict VRAM byte budget.
- **Root Page 0 is permanently pinned** so every asset remains immediately renderable even under aggressive eviction.
- `DagCutGpu.slang` evaluates projected screen-space geometric error on GPU for statistics/feedback; the authoritative cut selection runs on the CPU (`StreamingManager`). Known limitation: without a parent index in `GpuDagNode`, the GPU pass can select a fallback parent together with resident children.

## 4. GPU Compute Skinning & Fast Dynamic BLAS Refit (`SkeletalRefitPipeline`)
- Consumes `cyprisme::gpu::GpuSkinWeights` directly from `Cyprisme::Runtime`: 4 bones a vertex, 8 for a mesh that has `skinWeightsMore`.
- `SkinningAndRefit.slang`:
  1. `csSkinVertices`: Linear-blend skinning directly into a GPU `float4` buffer (`AccelerationStructureBuildInput`).
  2. `csRefitMeshletBounds`: Recomputes tight per-meshlet bounding spheres in parallel on GPU (`0` bounds violations, `0.000000` max error vs CPU `cyprisme::evaluatePageSkinning`).
  3. `RtScene::refitMeshBlas`: Runs `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` in-place for ray-traced animated geometry.
