# Cyveyl Third-Party Licensing

**Cyveyl** is licensed under the **MIT License** (Copyright © 2026 MrMybal CyberAlien). See [`LICENSE`](../LICENSE).

All core third-party dependencies are pinned and vendored offline inside `third_party/` with SHA-256 checksums recorded in [`third_party/manifest.json`](../third_party/manifest.json). Zero network downloads occur during CMake configuration or builds.

## Core Vendored Components

| Component | Version | Commit | License | Used By | License Notice |
| --- | --- | --- | --- | --- | --- |
| [volk](https://github.com/zeux/volk) | `vulkan-sdk-1.4.350.0` | `3ca312a4f38baa63d8006b6905abbeeb89c8087d` | MIT | `Cyveyl::Rhi` (dynamic Vulkan meta-loader) | [`third_party/licenses/volk.LICENSE.md`](../third_party/licenses/volk.LICENSE.md) |
| [VulkanMemoryAllocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | `3.3.0` | `1d8f600fd424278486eade7ed3e877c99f0846b1` | MIT | `Cyveyl::Rhi` (GPU memory allocator & transient VRAM aliasing) | [`third_party/licenses/vma.LICENSE.txt`](../third_party/licenses/vma.LICENSE.txt) |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | `vulkan-sdk-1.4.350.0` | `8864cdc896bbc2a9b6eb36b3218fc9ef57908d77` | Apache-2.0 OR MIT | `Cyveyl::Rhi` (Vulkan 1.3/1.4 C API headers) | [`third_party/licenses/vulkan-headers.LICENSE.md`](../third_party/licenses/vulkan-headers.LICENSE.md) |

## Optional External Toolchains / SDKs

External SDKs are discovered optionally at configure/runtime and are never required to build the core C++ libraries:

- **Slang** (`slangc` / `libslang`): Apache-2.0 with LLVM Exception — used for offline `.slang` → SPIR-V compilation and optional runtime shader hot-reload.
- **Khronos Vulkan Validation Layers**: Apache-2.0 — optionally enabled via `CYVEYL_ENABLE_VALIDATION` / `DeviceDesc::enableValidation`.

## External Geometry and Documentation

- **CyInsightLib 0.1.0**: MIT, copyright 2026 Cyberalien — optional shared debugging runtime when `CYVEYL_TRACE=ON`. See [tracing](Tracing.md). The default OFF build neither downloads nor links it. The official fetched package installs its own license and CMake package with the tracing SDK.

- **Cyprisme**: MIT, with its own package notices — required external geometry runtime. Examples, sandbox and tests also use `Cyprisme::Cook`; `Cyveyl::Gltf` is built only when `Cyprisme::Gltf` is available. Retain the notices supplied with the installed Cyprisme package, including those of its optional components.
- **CyDoc 0.2.0**: MIT — generation tooling and the distributed manual reader, separate from the rendering library. Its full notice is included at [`Documentation/DocData/cydoc.LICENSE.txt`](../Documentation/DocData/cydoc.LICENSE.txt). Node.js is needed to generate the manual, not to read it.

External denoiser and upscaler hooks do not bundle vendor SDKs or adapters. Those integrations retain their respective licensing and distribution requirements.
