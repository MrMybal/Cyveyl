---
id: troubleshooting
title: Troubleshoot setup and rendering
description: Resolve missing packages, shader failures, device requirements and stale history.
section: Reference
order: 9
revision: 1
previous: api
next: licensing
---

## CMake cannot find Cyprisme {#package}

Check that the prefix contains `lib/cmake/Cyprisme/CyprismeConfig.cmake` and matches your build architecture. Set `CYPRISME_PREFIX` for the Windows presets or pass `-DCMAKE_PREFIX_PATH=...` to CMake. Reconfigure after changing the dependency. A successful configuration reports the installed Cyprisme shader path.

## Shaders are missing or fail to compile {#shaders}

Check that `slangc` is on PATH or that `SLANG_DIR` names the SDK root. Reconfigure and rebuild the shader target. Confirm that the Cyveyl shader root, Cyprisme shader/shared-header paths and precompiled SPIR-V directory match the current installation. Preserve the compiler diagnostics when a shader reports `ShaderCompileFailed`.

## The device fails or an RT mode shows raster output {#device}

Update the Vulkan driver and inspect device capabilities. The raster path requires more than a Vulkan version string; see [platform requirements](doc:overview#platforms). Missing ray-query support causes an intentional raster fallback. No window appears when `--headless` is used; on non-Windows systems this sandbox only provides the headless path.

If the validation layer cannot be found, install the Khronos Vulkan validation layers and set `VK_LAYER_PATH` to their manifest directory when needed. Validation diagnostics describe application/API misuse; address them before assuming a visual defect is in a material.

## Ghosting, stale accumulation or an unexpected pick {#history}

Reset temporal history after changing the camera abruptly or replacing a scene. Check target dimensions and the pixel coordinates sent with `RenderSettings::enablePick`. Read `Renderer::lastPickResult()` after the completed frame. A miss is a valid result when the selected pixel contains no geometry.

## The local manual is blank {#manual}

Copy the entire `Documentation/` directory. `Documentation.html` needs its sibling `DocData/` directory. Open the HTML itself rather than its JSON manifest. The exported reader does not need Node.js, a server or a network connection.
