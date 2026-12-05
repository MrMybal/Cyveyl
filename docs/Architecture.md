# Cyveyl Architecture

Cyveyl is a standalone C++20 (MIT) rendering engine organized into four clean, layered CMake targets:

| Target | Responsibility | Dependencies |
| :--- | :--- | :--- |
| `Cyveyl::Rhi` | Backend-neutral RHI abstraction + isolated Vulkan 1.3/1.4 backend (`volk`, `VMA`, `Vulkan-Headers`), BindlessHeap, BDA, Dynamic Rendering, RT BLAS/TLAS/CLAS, Swapchain & Headless, `ShaderSystem` (Slang). | Vendored `volk`, `VMA`, `Vulkan-Headers` |
| `Cyveyl::RenderGraph` | Declarative Frame Graph: DAG compilation, cycle detection, dead-pass culling, automatic Vulkan Sync2 barriers, linear-scan transient VRAM aliasing, `GpuProfiler` (Chrome Trace JSON). | `Cyveyl::Rhi` |
| `Cyveyl::Core` | LWC `Camera`, `GpuScene` (`Cyprisme::Runtime`), `RtScene`, `StreamingManager`, `SkeletalRefitPipeline`, `VisibilityBufferPipeline`, unified `Renderer` (5 modes), `DenoiserHook`, `UpscalerHook`, `ReconstructionHook`, `FlatBufferPasses`. | `Cyveyl::RenderGraph`, `Cyprisme::Runtime` |
| `Cyveyl::Cyveyl` | Umbrella interface target exporting the full rendering engine. | `Cyveyl::Core` |

## 1. Strict RHI Isolation Boundary
All Vulkan 1.3 / 1.4 code is strictly confined under `src/rhi/vulkan/`. Public headers in `include/cyveyl/` never include `<vulkan/vulkan.h>`, `volk.h`, or `vk_mem_alloc.h` (verified automatically by `scripts/validate.py`).

## 2. Global Bindless Model & Buffer Device Address (BDA)
Every graphics, mesh, and compute pipeline shares one global pipeline layout:
- **Descriptor Set 0** (`UPDATE_AFTER_BIND | PARTIALLY_BOUND`):
  - Binding 0: Storage Buffers (`RWByteAddressBuffer[]`)
  - Binding 1: Sampled Textures (`Texture2D<float4>[]` / `Texture2D<uint>[]`)
  - Binding 2: Storage Textures (`RWTexture2D<float4>[]`)
  - Binding 3: Samplers (`SamplerState[]`)
  - Binding 4: Acceleration Structures (`RaytracingAccelerationStructure[]`, enabled when `VK_KHR_ray_query` is supported)
- **Push Constants**: 128 bytes across `VK_SHADER_STAGE_ALL` carrying 64-bit BDA pointers and bindless indices.

## 3. Dynamic Hardware Capabilities (`DeviceCapabilities`)
The Vulkan backend requires only the Vulkan 1.3 baseline (`Dynamic Rendering`, `Synchronization2`, `Timeline Semaphores`, `Buffer Device Address`, `Descriptor Indexing`, `Scalar Block Layout`) and dynamically probes optional extensions:
- `VK_KHR_ray_query` + `VK_KHR_acceleration_structure` → enables `Hybrid`, `PathTraceRealtime`, and `PathTraceOffline` (otherwise falls back cleanly to `RasterPure`).
- `VK_EXT_mesh_shader` → enables hardware Mesh Shader Visibility Buffer (otherwise uses Compute Culling + `vkCmdDrawIndirectCount`).
- `VK_NV_cluster_acceleration_structure` → hardware CLAS capability flag alongside `cyprisme::buildClusterAccelerationDescs`.
- `VK_NV_ray_tracing_invocation_reorder` → SER coherence hint in Wavefront Path Tracing.
- `VK_EXT_descriptor_buffer` → capability probe only (the extension is not enabled; the bindless heap uses descriptor sets with UPDATE_AFTER_BIND where supported).

## 4. Zero-Duplication `Cyprisme::Runtime` Contract
Cyveyl consumes `Cyprisme::Runtime` directly for meshlets, quantized vertex streams, Cluster DAG streaming (`PageStreamer` + `selectDagCut`), skeletal skinning (`GpuSkinWeights`), RT acceleration descriptors (`buildBlasBuildDesc`, `buildClusterGroupBlasDescs`, `buildClusterAccelerationDescs`, `buildDynamicBlasRefitDesc`), Every vector, matrix and large-world type (`DVec3`, `SectorCoord`, `toCameraRelative`) comes from CySkalyr; base types from CySokl.
