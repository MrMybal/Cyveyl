<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual (local HTML)</a><br>
      <a href="https://github.com/MrMybal/Cyveyl">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>Cyveyl</strong></td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>2.7.0</strong></a><br><strong>Source distribution</strong></p>
      <p><sub>C++20 · Vulkan 1.3+</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">Cyveyl</h1>

A modular C++20 rendering engine for developers who need a Vulkan viewport, offscreen rendering or an engine rendering layer. Cyveyl combines a declarative render graph, Cyprisme virtualized geometry and a shared OpenPBR material model across five rendering modes.

> **2.7.0 · Source distribution**
>
> Build the libraries and optional sandbox from source. Read the [version notes and current limitations](VERSION.md), and report problems in the [issue tracker](https://github.com/MrMybal/Cyveyl/issues).

> **Known issue — Meta Quest 3 (Adreno 740).** Measured with 2.0.1 and not re-run since: 13 of the 19 tests crash in the shader compiler of the Adreno driver (`libllvm-qgl.so`) when their pipelines are created, as in 1.0.0, and `cyveyl_neural_op_parity_regression` exceeds its tolerance on two F16 convolutions. The 16 compute shaders that crash the compiler with both the 1.0.0 and the 2.0.x SPIR-V: `ClusterCull`, `ClusterCullPass1`, `ClusterCullPass2`, `ClusteredLights`, `DagCutGpu`, `DdgiTraceProbes`, `DdgiUpdateIrradiance`, `DdgiUpdateVisibility`, `DebugVisualize`, `DepthOfField`, `ExtHookSim`, `Gtao`, `HizSsr`, `HybridLighting`, `MassiveInstanceCull`, `MipFeedback`. Cyveyl's GPU passes therefore do not run on this headset. Details, probe and results: [`tools/quest3-adreno/`](tools/quest3-adreno/README.md).

## What you can do

Embed Cyveyl in your application, render into a texture or swapchain, and choose raster, hybrid lighting, real-time path tracing or progressive offline path tracing. The Windows sandbox provides a demo scene, debug views, camera controls and GPU picking. An optional glTF scene loader is available when Cyprisme supplies glTF support.

Open [Documentation/Documentation.html](Documentation/Documentation.html#/en/overview) from a downloaded checkout for the complete English/French manual. Keep `DocData/` beside it. The reader works directly from local files; GitHub's source view does not execute the HTML manual.

## Features

- **Public RHI:** backend-neutral headers (Vulkan types only in the opt-in host interop header `cyveyl/interop/VulkanInterop.h`), isolated Vulkan 1.3/1.4 backend, capability detection, bindless resources with GPU-safe deferred retirement and stable texture slots, per-attachment independent blending, `VK_KHR_multiview` + `VK_KHR_fragment_shading_rate` (VR stereo + VRS), GPU crash breadcrumbs & `VK_NV_device_diagnostic_checkpoints`, `VkPipelineCache` persistence, non-blocking semaphore-based present, swapchain resize & `VK_ERROR_DEVICE_LOST` handling.
- **Render graph:** resource dependencies, dead-pass culling, automatic synchronization2 barriers, transient VRAM aliasing with cross-frame pooling, multi-queue AsyncCompute overlap, multi-threaded batch CommandList recording, and GPU timestamps with Chrome Trace JSON export.
- **Cyprisme geometry:** clustered Visibility Buffer (`VK_EXT_mesh_shader` + indirect fallback), exact intra-frame Two-Pass Hi-Z occlusion culling, 100k+ GPU Indirect Instancing, async DAG page I/O and uploads over a dedicated Transfer staging ring (cut selection on CPU), GPU skinning and dynamic BLAS refit.
- **Shared OpenPBR shading & Transparency:** Slang `ISlab` composition (EON diffuse, F82 conductor, multi-scatter GGX, thin-film, coat, fuzz, SSS, Beer-Lambert glass), GPU Mip-Feedback KTX2/BC/ASTC texture streaming (`Renderer::setTextureManager`), Screen-Space Refraction, and McGuire & Bavoil **WBOIT** order-independent transparency.
- **Five scalable modes & AAA lighting:** `RasterPure`, `RasterForward` (Forward+ with depth bins, tile bitmasks and MSAA, mono and stereo), `Hybrid`, `PathTraceRealtime` (Wavefront + ReSTIR DI/GI + SVGF, or ReSTIR PT Enhanced) and `PathTraceOffline` (`VK_KHR_ray_tracing_pipeline` + optional Hardware SER `VK_NV_ray_tracing_invocation_reorder` with a portable non-SER variant + CLAS + OMM); Paged Virtual Shadow Maps (VSM) & 4-cascade CSM, 3D Clustered Lights + 2×2 Spot Shadows, Analytical Heitz LTC `AreaRect` Lights, DDGI ray-traced probes, Hi-Z SSR, OBB Decals, Froxel Volumetric Fog & Clouds.
- **Cinematic post-process & capture:** 256-bin trimmed histogram Auto-Exposure, Volumetric Light Shafts, DoF, Motion Blur, Bloom, TAA / `SpatialTemporalUpscalerHook`, FXAA 3.11 + Chromatic Aberration + Vignette + Film Grain, 3D `.cube` LUT + AgX/ACES, and built-in `.bmp`/`.ppm`/`.hdr` frame capture.
- **Large worlds & Stereo VR:** `double`-precision LWC coordinates, camera-relative GPU transforms, infinite Reversed-Z, planetary atmosphere multi-scale composition, and single-pass stereo VR `renderStereoFrame(...)`.
- **External extension architecture:** `IRenderExtension` (9 ordered `RenderStage` injection points) + `FrameBlackboard` + exported `Cyveyl_SHADERS_DIR` / `Cyveyl_SLANG_INCLUDE_DIRS` so external VFX, Terrain, HUD, Debug Draw, and `CyFold` modules share Cyveyl's single Vulkan device and Bindless heap (demonstrated in `examples/ExternalExtensionPlugin`).
- **Host engine integration & neural rendering through the host:** the host owns the window, the threads (recording and page-decoding executors), the log and the CPU allocations; it can add device extensions, raw Vulkan passes, flat-buffer conversions, frame data (guides, demodulated radiance, final image without UI), a reconstruction hook, path tracer shader hooks, host textures and mip providers, and pace presentation itself ([`docs/NeuralHostIntegration.md`](docs/NeuralHostIntegration.md)).

---

## Installation

This repository provides sources, without a prebuilt installer. The interactive sandbox uses Win32 on Windows x64. Portable/headless CMake presets and an Android ARM64 toolchain are included; other targets require their own builds and validation. No Metal or DirectX backend is supplied.

The raster baseline requires Vulkan 1.3 with descriptor indexing, buffer device address, dynamic rendering, synchronization2 and timeline semaphores. Ray-traced modes additionally require ray queries and acceleration structures; unsupported requests fall back to raster. Mesh shaders are optional.

## Source, build and required libraries

Use **CMake 3.24+**, a **C++20 compiler** and **Python 3**. Windows presets select Visual Studio 2022 x64; portable presets use Ninja. Install **Cyprisme 0.9** for the same architecture/configuration first: `Cyprisme::Runtime` is required, and examples, sandbox and GPU tests also use `Cyprisme::Cook`. The optional loader needs `Cyprisme::Gltf`.

Install **Slang** for rendering-shader compilation and **Khronos Vulkan validation layers** for validation-enabled runs. Set `SLANG_DIR` to the SDK root or put `slangc` on PATH. Vendored Vulkan headers, volk and VMA are included; CMake does not download dependencies. An offline build assumes external dependencies and tools are already installed.

```sh
git clone https://github.com/MrMybal/Cyveyl.git
cd Cyveyl
```

In PowerShell, adapt these example SDK paths:

```powershell
$env:CYPRISME_PREFIX = 'C:/SDK/Cyprisme'
$env:SLANG_DIR = 'C:/SDK/slang'
python scripts/build.py --preset windows-x64-tests --examples --sandbox --measurements
./build/windows-x64-tests/Release/cyveyl_sandbox.exe
```

**1–4** select render modes, **A/D** rotate the camera, **W/S** change orbit distance, **F1–F6** select debug views and the left mouse button requests a GPU pick.

<details>
<summary>Headless execution, SDK installation and portable builds</summary>

```sh
python scripts/validate.py --run-examples --run-sandbox-headless
cmake --install build/windows-x64-tests --config Release --prefix build/install
```

Applications link `Cyveyl::Cyveyl` through `find_package(Cyveyl CONFIG REQUIRED)`. The installed SDK includes headers, static libraries, shader sources, notices and the complete manual. Deploy your application's compiled shaders and runtime resources as well.

With Ninja and matching local Cyprisme, CySkalyr and CySokl prefixes (all static or all shared):

```sh
cmake --preset portable-tests -DCMAKE_PREFIX_PATH="/opt/cyprisme;/opt/cyskalyr;/opt/cysokl" -DCYVEYL_BUILD_EXAMPLES=ON -DCYVEYL_BUILD_SANDBOX=ON
cmake --build --preset portable-tests
```

Use `cyveyl_sandbox --headless --frames 4` outside Windows. The [manual](Documentation/Documentation.html#/en/quickstart/portable) explains the Android NDK build and its limits.

</details>

---

## License

Cyveyl uses the [MIT license](LICENSE). Copyright © 2026 MrMybal CyberAlien.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [Cyprisme 0.9](https://github.com/MrMybal/Cyprism) | [MIT](https://github.com/MrMybal/Cyprism/blob/main/LICENSE), plus its package notices | External geometry runtime; Cook for examples/tools; optional glTF |
| [volk](https://github.com/zeux/volk) | [MIT](third_party/licenses/volk.LICENSE.md) | Vendored Vulkan dynamic loader |
| [VulkanMemoryAllocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | [MIT](third_party/licenses/vma.LICENSE.txt) | Vendored GPU allocator |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OR MIT](third_party/licenses/vulkan-headers.LICENSE.md) | Vendored API headers |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 with LLVM exception and bundled notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | External shader compiler; optional runtime library |
| [Vulkan Validation Layers](https://github.com/KhronosGroup/Vulkan-ValidationLayers) | [Apache-2.0](https://github.com/KhronosGroup/Vulkan-ValidationLayers/blob/main/LICENSE.txt) | Optional development diagnostics |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/cydoc.LICENSE.txt) | Manual reader and generation tool, separate from the renderer |

Retain the complete notices for redistributed components. See [licensing details](docs/Licensing.md) and the [pinned vendor manifest](third_party/manifest.json). External denoiser/upscaler SDKs retain their own terms.

## References and links

- [English manual](Documentation/Documentation.html#/en/overview) · [Manuel français](Documentation/Documentation.html#/fr/overview)
- [Version notes and limitations](VERSION.md)
- [Repository](https://github.com/MrMybal/Cyveyl) · [Issues](https://github.com/MrMybal/Cyveyl/issues)
- [Architecture](docs/Architecture.md) · [Consumer integration](docs/ConsumerHandoff.md)
- [Debugging traces](Documentation/Documentation.html#/en/tracing) · [CyInsightLib / CMake](docs/Tracing.md)
