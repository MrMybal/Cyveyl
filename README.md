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
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>Source distribution</strong></p>
      <p><sub>C++20 · Vulkan 1.3+</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">Cyveyl</h1>

A modular C++20 rendering engine for developers who need a Vulkan viewport, offscreen rendering or an engine rendering layer. Cyveyl combines a declarative render graph, Cyprisme virtualized geometry and a shared OpenPBR material model across four rendering modes.

> **0.1.0 · Source distribution**
>
> Build the libraries and optional sandbox from source. Read the [version notes and current limitations](VERSION.md), and report problems in the [issue tracker](https://github.com/MrMybal/Cyveyl/issues).

## What you can do

Embed Cyveyl in your application, render into a texture or swapchain, and choose raster, hybrid lighting, real-time path tracing or progressive offline path tracing. The Windows sandbox provides a demo scene, debug views, camera controls and GPU picking. An optional glTF scene loader is available when Cyprisme supplies glTF support.

Open [Documentation/Documentation.html](Documentation/Documentation.html#/en/overview) from a downloaded checkout for the complete English/French manual. Keep `DocData/` beside it. The reader works directly from local files; GitHub's source view does not execute the HTML manual.

## Features

- **Public RHI:** backend-neutral headers, isolated Vulkan backend, capability detection, bindless resources, swapchain and headless rendering.
- **Render graph:** resource dependencies, dead-pass culling, synchronization2 barriers, transient texture memory aliasing and GPU timestamps with Chrome Trace JSON export.
- **Cyprisme geometry:** clustered visibility, mesh-shader or compute/indirect rendering, DAG streaming, GPU skinning and acceleration-structure refit.
- **Shared OpenPBR shading:** Slang slab composition, coat, thin-film and fuzz parameters, with texture management.
- **Four modes:** `RasterPure`, `Hybrid`, `PathTraceRealtime` and `PathTraceOffline`; wavefront compute, ReSTIR DI/GI and SVGF for the real-time path.
- **Large worlds:** double-precision positions, camera-relative GPU data, reversed-Z and planetary atmosphere composition.
- **Extension interfaces:** application-supplied denoiser/upscaler hooks. Vendor SDKs and adapters are separate integrations.

---

## Installation

This repository provides sources, without a prebuilt installer. The interactive sandbox uses Win32 on Windows x64. Portable/headless CMake presets and an Android ARM64 toolchain are included; other targets require their own builds and validation. No Metal or DirectX backend is supplied.

The raster baseline requires Vulkan 1.3 with descriptor indexing, buffer device address, dynamic rendering, synchronization2 and timeline semaphores. Ray-traced modes additionally require ray queries and acceleration structures; unsupported requests fall back to raster. Mesh shaders are optional.

## Source, build and required libraries

Use **CMake 3.24+**, a **C++20 compiler** and **Python 3**. Windows presets select Visual Studio 2022 x64; portable presets use Ninja. Install **Cyprisme** for the same architecture/configuration first: `Cyprisme::Runtime` is required, and examples, sandbox and GPU tests also use `Cyprisme::Cook`. The optional loader needs `Cyprisme::Gltf`.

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

With Ninja and a matching local Cyprisme prefix:

```sh
cmake --preset portable-tests -DCMAKE_PREFIX_PATH=/opt/cyprisme -DCYVEYL_BUILD_EXAMPLES=ON -DCYVEYL_BUILD_SANDBOX=ON
cmake --build --preset portable-tests
```

Use `cyveyl_sandbox --headless --frames 4` outside Windows. The [manual](Documentation/Documentation.html#/en/quickstart/portable) explains the Android NDK build and its limits.

</details>

---

## License

Cyveyl uses the [MIT license](LICENSE). Copyright © 2026 MrMybal CyberAlien.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [Cyprisme](https://github.com/MrMybal/Cyprism) | [MIT](https://github.com/MrMybal/Cyprism/blob/main/LICENSE), plus its package notices | External geometry runtime; Cook for examples/tools; optional glTF |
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
