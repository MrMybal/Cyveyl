# Cyveyl Validation

All GPU tests run headless with **Vulkan Validation Layers (`VK_LAYER_KHRONOS_validation`) enabled** and assert **0 errors and 0 warnings** across both **Release** and **Debug** builds.

Synchronization validation is on in all of them (`DeviceDesc::enableSynchronizationValidation`, set by `tests/TestSupport.h`; the environment variable `CYVEYL_TESTS_NO_SYNC_VALIDATION` turns it off): a missing barrier fails the test. The layer does not see what a shader reaches through a device address or a bindless array; for those, the skinning, swapchain and device work suites watch the Vulkan calls themselves.

## Automated Test Suite (28 CTest Targets, 30 with `-DCYVEYL_ENABLE_NEURAL=ON`)

| Target | Source | What It Validates |
| :--- | :--- | :--- |
| `cyveyl_contracts` | `tests/Contracts.cpp` | Pure CPU contracts: version `2.6.0`, types, SPIR-V reflection, RenderGraph cycle detection, dead-pass culling, Sync2 barriers, VRAM aliasing. |
| `cyveyl_trace_disabled` | `tests/TraceDisabled.cpp` | CPU only: with `CYVEYL_TRACE_ENABLED=0` the tracing macros compile to nothing and never evaluate their arguments. |
| `cyveyl_cyskalyr_link_contracts` | `tests/CySkalyrLinkContracts.cpp` | CPU only: the CySokl / CySkalyr headers Cyveyl is compiled against match the linked libraries, a single CySokl in the process, no floating-point contraction or fast-math in Cyveyl or CySkalyr. |
| `cyveyl_rhi_headless_regression` | `tests/RhiHeadlessRegression.cpp` | Live Vulkan 1.3/1.4 headless execution: BDA compute, BindlessHeap, Dynamic Rendering, VRAM aliasing savings, GpuProfiler timestamps, Slang hot-reload. |
| `cyveyl_visibility_buffer_regression` | `tests/VisibilityBufferRegression.cpp` | `Cyprisme::Runtime` asset rendering, LWC 10M-meter offset, Frustum + Normal Cone + Hi-Z occlusion culling, Mesh Shader vs Compute/Indirect pixel parity. |
| `cyveyl_material_bsdf_regression` | `tests/MaterialBsdfRegression.cpp` | **White Furnace Test** (`< 1%` energy conservation error across OpenPBR dielectrics, EON diffuse, F82 conductors, coated slabs) + Pure Raster PBR render. |
| `cyveyl_raster_vs_pathtrace_regression` | `tests/RasterVsPathTraceRegression.cpp` | Cornell Box PBR comparison across Pure Raster, Hybrid (`VK_KHR_ray_query`), and 32 spp Offline Ground-Truth PT + BLAS/TLAS/CLAS verification. |
| `cyveyl_realtime_pathtrace_regression` | `tests/RealtimePathTraceRegression.cpp` | 32-light Real-Time 1 spp Wavefront PT + ReSTIR DI/GI + SVGF noise reduction (`>20×` cleaner), temporal stability (`>55 dB`), Ground-Truth convergence, Variance debug view, custom `DenoiserHook`/`UpscalerHook`. |
| `cyveyl_streaming_lwc_regression` | `tests/StreamingAndLwcRegression.cpp` | Strict-budget `Cyprisme` DAG streaming (Root Page 0 pinned + GPU `DagCutGpu.slang`), GPU compute skinning (`0.000000` error vs CPU) + meshlet bounds + dynamic BLAS refit, `10^8 km` (`1e13 cm`) LWC zero-jitter parity (raster `71.37 dB`, hybrid ray-traced `35.13 dB`) & orbital multi-scale atmosphere. |
| `cyveyl_textured_pbr_picking_regression` | `tests/TexturedPbrAndPickingRegression.cpp` | KTX2 and compressed texture uploads, budgeted mip streaming, textured OpenPBR, GPU picking and optional glTF loading. |
| `cyveyl_advanced_v03_regression` | `tests/AdvancedMaterialsVolumetricsRtRegression.cpp` | Hardware CLAS (`VK_NV_cluster_acceleration_structure`), Hardware OMM (`VK_EXT_opacity_micromap`), SER probing, Beer-Lambert refractive glass + SSS + Raster Screen-Space Refraction, 4-Cascade CSM shadow atlas, Froxel Volumetric Fog (Raster CSM + Hybrid RT), and Volumetric Clouds. |
| `cyveyl_runtime_async_v04_regression` | `tests/RuntimePerformanceAndAsyncRegression.cpp` | 100% async streaming (`cyprisme::AsyncPageLoader` memory & mapped-file backends, decoding on a host `IPageExecutor` and switching executors mid-stream, + dedicated `Transfer` queue staging ring-buffer, zero `waitIdle()`), `RenderGraph` multi-queue `AsyncCompute` overlap via Timeline Semaphores + bit-exact parity + multi-track Chrome Trace, disk `VkPipelineCache` cold-vs-warm reload, and `VK_ERROR_DEVICE_LOST` recovery. |
| `cyveyl_pipelining_cinematic_v05_regression` | `tests/PipeliningAndCinematicEffectsRegression.cpp` | 3-slot CPU/GPU Frames-in-Flight pipelining, Radiance `.hdr` HDRI + GPU IBL prefiltering (irradiance + 5-mip GGX specular), 3D Clustered Light Culling (128 local lights) + 2×2 Local Spot Shadow Atlas, Projected OBB Decals, physical Depth of Field, Velocity Motion Blur, and 3D Color Grading LUT (`.cube` + presets). |
| `cyveyl_nextgen_v06_regression` | `tests/MassiveInstancingAndNextGenRtRegression.cpp` | 100k+ Massive GPU Indirect Instancing, Paged Virtual Shadow Maps (VSM), Analytical Heitz LTC `AreaRect` Lights, DDGI ray-traced probes, Hardware `VK_KHR_ray_tracing_pipeline` + Hardware SER, and concrete `SpatialTemporalUpscalerHook` & `JointBilateralDenoiserHook`. More visible massive instances than the limit are counted, and all drawn once it is raised (Rendu B7) |
| `cyveyl_wboit_regression` | `tests/WboitRegression.cpp` | McGuire & Bavoil (2013) Order-Independent Transparency (WBOIT) with per-attachment `independentBlend`: bit-exact order-independence across `(R,G,B)`, `(B,G,R)`, `(G,B,R)` (`99.00 dB`), multi-layer depth weighting, Reversed-Z opaque occlusion (`99.00 dB`), and Mode 2 Hybrid glass WBOIT. |
| `cyveyl_extension_hook_regression` | `tests/ExtensionHookRegression.cpp` | External `IRenderExtension` & `FrameBlackboard` contract: per-stage priority ordering, `onRegister`/`onUnregister` lifecycle, automatic Sync2 barriers across `PreCullCompute` + `TransparentAndVolumetric` (`depthBuffer` + `hdrColorTarget`), and Hybrid TLAS exposure. |
| `cyveyl_opaque_lighting_regression` | `tests/OpaqueLightingRegression.cpp` | `enableOpaqueLighting = false` in `RasterPure`, `RasterForward` and Hybrid: sky and motion vectors identical, surfaces black, opaque-only passes absent; a colour written at `RenderStage::OpaqueLighting` seen through a transparent surface (WBOIT, refraction); fog shadows kept (CSM, VSM); `enableRayScene`; stage order, stereo, extension error. |
| `cyveyl_restir_di_gi_regression` | `tests/RestirDiGiRegression.cpp` | ReSTIR DI / GI against the offline path tracer: energy on rough surfaces (views A, B) and on smooth metal, clear coat and dielectric spheres in a closed room, still and moving camera (view C, 10 %). |
| `cyveyl_aaa_features_v07_regression` | `tests/AaaFeaturesV07Regression.cpp` | Single-pass Stereo VR (`VK_KHR_multiview` + `VK_KHR_fragment_shading_rate` VRS), Hi-Z Screen-Space Reflections (SSR), GPU Texture Mip-Feedback Streaming, 256-bin Histogram Auto-Exposure, Volumetric Light Shafts, FXAA 3.11 + Lens FX, exact intra-frame Two-Pass Hi-Z occlusion rescue (`99.00 dB`), Multi-Threaded CommandList Recording (`99.00 dB`), and GPU Crash Breadcrumbs/Checkpoints. |
| `cyveyl_upload_formats_regression` | `tests/UploadAndFormatsRegression.cpp` | Staged buffer/texture uploads and supported texture formats. |
| `cyveyl_forward_plus_regression` | `tests/ForwardPlusRegression.cpp` | `RasterForward` against the visibility-buffer resolve (same lighting, shadows, GTAO, sky, materials), 300 local lights through depth bins and tile bitmasks, MSAA 2x/4x/8x, translucent passes on top, fallback. |
| `cyveyl_restir_pt_regression` | `tests/RestirPtRegression.cpp` | ReSTIR PT Enhanced against the offline path tracer (512 spp): unbiased initial path trees and paired spatial + temporal reuse (standard-error statistics over independent sequences), default settings close, camera motion and technique switches. |
| `cyveyl_host_integration_regression` | `tests/HostIntegrationRegression.cpp` | Host engine additions: `GpuScene::removeInstance` (other instances undisturbed), `captureLdrTexture`, `setLogSink`, instance extensions of the host's window library. |
| `cyveyl_host_interop_regression` | `tests/HostInteropRegression.cpp` | Neural host contract B1–B4: extensions and feature structures merged into the device, Vulkan handles, native passes, flat-buffer conversions. |
| `cyveyl_host_allocation_regression` | `tests/HostAllocationRegression.cpp` | `DeviceDesc::hostAllocation`: partial sets refused, callbacks reach Vulkan and VMA, alignments honoured, every allocation freed at device destruction, same image as the default allocation. |
| `cyveyl_reconstruction_hook_regression` | `tests/ReconstructionHookRegression.cpp` | B5–B6: frame data images and parameters per mode (guides, demodulated diffuse / specular, reactive mask), `ReconstructionHook`, `PostReconstruction`, dynamic render scale and `resetHistory`. |
| `cyveyl_path_hooks_regression` | `tests/PathHooksRegression.cpp` | B8: path tracers built with a test hooks module (offline ray query / RT pipeline, wavefront): call counts, early termination, sampling through `BsdfAdapter`, host materials; same images with and without `VK_NV_cooperative_vector`. |
| `cyveyl_neural_texture_regression` | `tests/NeuralTextureRegression.cpp` | B9: BC / ASTC round trips at a mip and region, a host `VkImage` in the bindless heap (sampled by a material, never destroyed by Cyveyl), host submissions between frames, mips from a `TextureMipProvider`. |
| `cyveyl_frame_interpolation_regression` | `tests/FrameInterpolationRegression.cpp` | B7: `FinalWithoutUi` texel-exact (FXAA on and off), previous image validity, target unchanged by the bit; swapchain present ids, two presentations per frame, `waitForPresent` (Win32 window or `VK_EXT_headless_surface`, skipped without a surface). |
| `cyveyl_swapchain_regression` | `tests/SwapchainRegression.cpp` | Swapchain under driver answers a desktop never gives (Vulkan entry points replaced by the test): surface lost during a resize, creation refused, `VK_SUBOPTIMAL_KHR` for ever. |
| `cyveyl_skinning_regression` | `tests/SkinningRegression.cpp` | Skinning of animated meshes beyond the image: what the passes write is visible to the frames submitted next (barriers watched through the Vulkan entry points), shutdown while the GPU skins, meshes unregistered and registered again. All the characters of a frame in one call: two submissions, no wait. |
| `cyveyl_device_work_regression` | `tests/DeviceWorkRegression.cpp` | Uploads into GPU memory and acceleration structure builds do not wait for the GPU, `UploadBatch` makes one submission of them, and what is submitted next on any queue sees their result (waits and submissions counted through volk). |
| `cyveyl_bindless_slot_regression` | `tests/BindlessSlotRegression.cpp` | A stable texture slot given another texture while the GPU reads it (descriptor writes and submissions watched, GPU held late): no descriptor in use is written, nothing waits, each submission reads the texture it had. |
| `cyveyl_shadow_regression` | `tests/ShadowRegression.cpp` | Which light has which raster shadow map: the sun anywhere in the list (cascades, VSM), a spot after a rectangular light. Shadows of cutouts (same as the shadow rays of Hybrid), of glass and of translucent panels. A plate of a massive batch shadows as an ordinary one, seen by the camera or not (Rendu B7). In a scene of 4,100 clusters no map draws them all, and every cascade has its shadows, that of a caster 2 km above too (Rendu O1). The virtual shadow map makes room for 240,000 draws (Rendu B11) |
| `cyveyl_light_history_regression` | `tests/LightHistoryRegression.cpp` | ReSTIR DI, GI and PT when lights change: a lamp to the other side of a wall, a lamp that moves, a lamp removed from the middle of the list, each type of light; lights at rest give the same image bit for bit when the list is built again each frame; light ids of `GpuScene`. `--timing` prints the GPU time of the ReSTIR passes. |
| `cyveyl_reference_path_tracer_regression` | `tests/ReferencePathTracerRegression.cpp` | Direct light of a rectangle on a diffuse floor in both reference path tracers, with 1, 2 and 4 bounces: the analytic value within 1 %. |
| `cyveyl_atmosphere_regression` | `tests/AtmosphereRegression.cpp` | The ground of the planetary atmosphere, seen from 2 km under it to 3 m above, is that seen from 10 m (Rendu B9) |
| `cyveyl_frame_outputs_regression` | `tests/FrameOutputsRegression.cpp` | What a frame gives its host. Motion vectors of the wind of a massive batch: none while the time stands still, as long as the time step (Rendu B12). |
| `cyveyl_photometric_range_regression` | `tests/PhotometricRangeRegression.cpp` | Emitters of 1000 nits keep their value in every mode, behind a translucent surface, with SSR, fog and light shafts, and a million nits stay finite. A scene in real lux with `setLuminanceUnit` gives the image of the scene lit by a sun of 3. Auto-exposure reaches its target up to `autoExposureMin` and `autoExposureMax`. |
| `cyveyl_translucency_regression` | `tests/TranslucencyRegression.cpp` | A translucent panel in the raster modes is the mix of the background and of the same panel opaque, by its opacity: in the sun, in a shadow, under a rectangular light, through the default pass and WBOIT. Opaque surfaces, surfaces cut by their texture and translucent ones hide each other as they must in one image, with mesh shaders and with indirect draws. |
| `cyveyl_fake_neural_consumer_regression` | `tests/FakeNeuralConsumerRegression.cpp` | B11 integration: a fake consumer (reconstruction hook, flat buffers, raw Vulkan native pass reading them by `VkBuffer`) gives the expected image texel for texel, without any neural library. |
| `cyveyl_scene_lifecycle_regression` | `tests/SceneLifecycleRegression.cpp` | Texture, mesh and material lifetime: generations, slots reused, `removeMesh` / `removeMaterial` anywhere, `MeshCpuData`, `checkpoint` / `rollbackTo`, memory returned. |
| `cyveyl_renderer_techniques_regression` | `tests/RendererTechniquesRegression.cpp` | Pipelines created on first use per technique, `prepareTechniques`, same images as pipelines created up front. |
| `cyveyl_sync_validation_regression` | `tests/SyncValidationRegression.cpp` | The synchronization and GPU-assisted options of `DeviceDesc` reach the validation layer: a barrier left out on purpose is reported, in a command list and between two submissions. |
| `cyveyl_path_encoding_regression` | `tests/PathEncodingRegression.cpp` | Files in an accented folder and in a Japanese one: streamed meshes, pipeline cache, textures, environments, glTF, captures, shaders with what they include, and the compiler itself. |
| `cyveyl_texture_filtering_regression` | `tests/TextureFilteringRegression.cpp` | Mip level of the material textures from the pixel's UV derivatives: visibility resolve, Forward+, Hybrid, real-time path tracing primary hits, WBOIT (colour and opacity), refraction, stereo; the display resolution's mip under an upscaler. Generated mips: averages of light for sRGB images, of values for UNORM and alpha. |
| `cyveyl_texture_on_demand_regression` | `tests/TextureOnDemandRegression.cpp` | Mips loaded by the host: tail only, finer mips added one by one up to the whole texture's image, mips dropped (memory back), mip feedback near and far, destruction with an upload pending. |
| `cyveyl_virtual_texture_regression` | `tests/VirtualTextureRegression.cpp` | Sparse virtual textures with a host page table: tail, half of the tiles, RGBA8 and BC1 against the same ordinary texture (raster, Forward+, offline path tracing), feedback near and far, a feedback loop that converges and gives the same image after an eviction, destruction. `CYVEYL_VT_BENCH=1` measures GPU frame time with and without. |

### Frozen neural inference library tests (`-DCYVEYL_ENABLE_NEURAL=ON`, 2 extra targets, label `neural`)

| Target | Source | What It Validates |
| :--- | :--- | :--- |
| `cyveyl_neural_contracts` | `tests/NeuralContracts.cpp` | CPU only: exact f32 ↔ f16 conversion (special values, ties-to-even, subnormals, exhaustive round trip, nearest-value property), tensor / Conv2d / element-wise shape rules, hand-computed `ReferenceExecutor` results and f16 storage emulation, kernel-variant selection from synthetic capabilities. |
| `cyveyl_neural_op_parity_regression` | `tests/NeuralOpParityRegression.cpp` | Every op × every supported variant (`CoopMatF16`, `ScalarF16`, `ScalarF32`) against the CPU reference with reproducible random inputs: ScalarF32 within `1e-4 + 1e-4·|ref|`, f16 variants within 1 f16 ulp, CoopMat vs ScalarF16 within 2 ulp; a capability-supported variant must load; rejections of bad shapes / types; Conv2d 3×3 32→32 1920×1080 timing; 0 validation errors. `CYVEYL_TEST_DEVICE_INDEX`, `CYVEYL_NEURAL_FORCE_VARIANT`, `CYVEYL_NEURAL_SKIP_PERF` select the GPU / variant / skip the timing. |

Neural N0 measurements (median, Conv2d 3×3 32→32, 1920×1080, bias, one submission per dispatch, validation layers on):

| GPU | CoopMatF16 | ScalarF16 | ScalarF32 |
| :--- | ---: | ---: | ---: |
| NVIDIA GeForce RTX 3090 (driver 610.47) | 5.97 ms | 15.6 ms | 25.7 ms |
| AMD Radeon iGPU (driver 25.10) | 381 ms | 885 ms | 1957 ms |

## External Consumer Package Test (`examples/ExternalExtensionPlugin`)

Compiles and runs a standalone downstream CMake project against the installed `build/install` SDK using `find_package(Cyveyl CONFIG REQUIRED)`, `Cyveyl::Cyveyl`, `Cyveyl_SLANG_INCLUDE_DIRS`, an external `IRenderExtension` importing `Bindless` & `Camera`, and `.bmp` / `.ppm` / `.hdr` frame capture:

```powershell
cmake -S examples/ExternalExtensionPlugin -B build/external-consumer-test -DCMAKE_PREFIX_PATH="$env:CYPRISME_PREFIX;$env:CYSKALYR_PREFIX;$env:CYSOKL_PREFIX;$((Resolve-Path build/install).Path)"
cmake --build build/external-consumer-test --config Release
./build/external-consumer-test/Release/cyveyl_external_extension_demo.exe
```

## One-Command Validation

```bash
python scripts/build.py --preset windows-x64-tests --examples --sandbox --measurements
python scripts/validate.py --run-examples --run-sandbox-headless
```

Set `VK_LAYER_PATH` to the directory containing `VkLayer_khronos_validation.json` and `VkLayer_khronos_validation.dll` if not globally installed.

When `CYVEYL_ENABLE_VALIDATION=ON`, GPU tests require the Khronos validation layer and assert `validationErrorCount() == 0`; if the layer (or a capability a test needs, e.g. ray queries) is missing they exit with code `77` and CTest reports them as *Skipped* (`SKIP_RETURN_CODE 77`, label `gpu`). `scripts/validate.py` fails on skipped tests unless `--allow-skips` is passed. Shader compilation at runtime looks for slangc via `CYVEYL_SLANGC`, then `CYVEYL_SLANG_DIR`, then `PATH` (the build-machine path is only embedded with `-DCYVEYL_EMBED_SLANGC_PATH=ON`).
