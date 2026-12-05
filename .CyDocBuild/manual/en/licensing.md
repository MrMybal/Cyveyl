---
id: licensing
title: Licenses and distribution
description: Understand Cyveyl's MIT license and the scope of third-party components.
section: Reference
order: 10
revision: 2
previous: tracing
next:
---

## Cyveyl {#license}

Cyveyl is licensed under MIT, copyright 2026 MrMybal CyberAlien. Preserve the full `LICENSE` supplied with the sources or installed SDK. The MIT license permits use, modification and redistribution subject to its notice requirements and warranty disclaimer.

## Components {#components}

| Component | License | Scope |
| --- | --- | --- |
| Cyprisme | MIT; retain its own package notices | External geometry runtime; Cook for examples and tools; optional glTF support |
| volk | MIT | Vendored Vulkan dynamic loader |
| VulkanMemoryAllocator | MIT | Vendored GPU allocation implementation |
| Vulkan-Headers | Apache-2.0 OR MIT | Vendored Vulkan API headers |
| Slang | Apache-2.0 with LLVM exception and supplied third-party notices | External shader compiler; optional runtime library |
| Khronos Vulkan Validation Layers | Apache-2.0 | Optional development diagnostics |
| CyDoc 0.2.0 | MIT | This manual's reader and generation tool, separate from the rendering library |
| CyInsightLib 0.1.1 | MIT | Optional shared debugging runtime with `CYVEYL_TRACE=ON`; absent from the default OFF build |

Cyveyl ships vendored notices under `third_party/licenses/`; the SDK installs them under `share/Cyveyl/licenses/`. The source manifest records pinned revisions and SHA-256 file hashes. The manual's CyDoc notice is supplied in `DocData/cydoc.LICENSE.txt`. Retain these notices with the relevant redistributed components. The table is an index, not a replacement for the full texts or external package notices.

## Optional integrations {#optional}

External denoiser and upscaler SDKs have their own distribution terms. The hook interfaces do not include vendor code or grant vendor rights. Android requires a separately installed NDK; a Vulkan driver is supplied by the platform or hardware vendor.

## Project links {#links}

- [Source repository](https://github.com/MrMybal/Cyveyl)
- [Issue tracker](https://github.com/MrMybal/Cyveyl/issues)
- [CyDoc source](https://github.com/MrMybal/CyDoc)
