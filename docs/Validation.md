# Cyveyl Validation

All GPU tests run headless with **Vulkan Validation Layers (`VK_LAYER_KHRONOS_validation`) enabled** and assert **0 errors and 0 warnings**.

## Automated Test Suite (8 CTest Targets)

| Target | Source | What It Validates |
| :--- | :--- | :--- |
| `cyveyl_contracts` | `tests/Contracts.cpp` | Pure CPU contracts: types, SPIR-V reflection, RenderGraph cycle detection, dead-pass culling, Sync2 barriers, VRAM aliasing. |
| `cyveyl_rhi_headless_regression` | `tests/RhiHeadlessRegression.cpp` | Live Vulkan 1.3/1.4 headless execution: BDA compute, BindlessHeap, Dynamic Rendering, VRAM aliasing savings, GpuProfiler timestamps, Slang hot-reload. |
| `cyveyl_visibility_buffer_regression` | `tests/VisibilityBufferRegression.cpp` | `Cyprisme::Runtime` asset rendering, LWC 10M-meter offset, Frustum + Normal Cone + Hi-Z occlusion culling, Mesh Shader vs Compute/Indirect pixel parity. |
| `cyveyl_material_bsdf_regression` | `tests/MaterialBsdfRegression.cpp` | **White Furnace Test** (`< 1%` energy conservation error across OpenPBR dielectrics, EON diffuse, F82 conductors, coated slabs) + 13-pass Pure Raster PBR render. |
| `cyveyl_raster_vs_pathtrace_regression` | `tests/RasterVsPathTraceRegression.cpp` | Cornell Box PBR comparison across Pure Raster, Hybrid (`VK_KHR_ray_query`), and 32 spp Offline Ground-Truth PT + BLAS/TLAS/CLAS verification. |
| `cyveyl_realtime_pathtrace_regression` | `tests/RealtimePathTraceRegression.cpp` | 32-light Real-Time 1 spp Wavefront PT + ReSTIR DI/GI + SVGF noise reduction (`>20×` cleaner), temporal stability (`>55 dB`), Ground-Truth convergence, Variance debug view, custom `DenoiserHook`/`UpscalerHook`. |
| `cyveyl_streaming_lwc_regression` | `tests/StreamingAndLwcRegression.cpp` | Strict-budget `Cyprisme` DAG streaming (Root Page 0 pinned + GPU `DagCutGpu.slang`), GPU compute skinning (`0.000000` error vs CPU) + meshlet bounds + dynamic BLAS refit, `10^8 km` (`1e11 m`) LWC zero-jitter parity (`72.79 dB`) & orbital multi-scale atmosphere. |
| `cyveyl_textured_pbr_picking_regression` | `tests/TexturedPbrAndPickingRegression.cpp` | KTX2 and compressed texture uploads, budgeted mip streaming, textured OpenPBR, GPU picking and optional glTF loading. |

## Measurements & One-Command Validation

```bash
python scripts/build.py --preset windows-x64-tests --examples --sandbox --measurements
python scripts/validate.py --run-examples --run-sandbox-headless
```

Set `VK_LAYER_PATH` to the directory containing `VkLayer_khronos_validation.json` and `VkLayer_khronos_validation.dll` if not globally installed.
