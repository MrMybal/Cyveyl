---
id: sandbox
title: Explore the sandbox
description: Switch render modes, inspect debug views and load a glTF scene.
section: Guides
parent: quickstart
order: 2
revision: 1
previous: quickstart
next: rendering
---

## Navigate the demo {#controls}

Start `cyveyl_sandbox` after [building it](doc:quickstart#windows). The native interactive window is available on Windows. The built-in scene uses Cyprisme geometry and OpenPBR materials.

| Input | Action |
| --- | --- |
| 1 / 2 / 3 / 4 | RasterPure / Hybrid / PathTraceRealtime / PathTraceOffline |
| A / D | Rotate the camera around the scene |
| W / S | Decrease / increase the orbit distance |
| Left mouse button | Request a GPU visibility-buffer pick |
| M | Toggle the multi-scale atmosphere |
| R | Request shader hot reload |
| Escape | Close the window |

Changing modes and moving the camera resets temporal accumulation. An unsupported ray-traced mode falls back to raster rendering.

## Debug a frame {#debug}

F1 selects the regular image; F2 shows meshlet IDs, F3 DAG LOD levels, F4 normal cones, F5 world normals and F6 variance. F1–F6 are debug controls, not help keys. Variance is useful when inspecting the real-time path tracer and its denoising history.

## Load glTF {#gltf}

When your Cyprisme installation exports `Cyprisme::Gltf`, CMake adds the optional `Cyveyl::Gltf` target and enables glTF loading in the sandbox:

```sh
cyveyl_sandbox --gltf /path/to/demo.glb
```

Keep externally referenced textures and buffers beside `.gltf` files. Format support follows the installed Cyprisme loader. If the optional target is absent, rebuild Cyprisme with its glTF support before rebuilding Cyveyl.

## Run without a window {#headless}

```sh
cyveyl_sandbox --headless --frames 4
```

Use `--frames` to bound the run. Headless operation still needs a compatible Vulkan device and shaders. The three integration examples demonstrate progressive path tracing, viewport embedding and a multi-scale planetary scene; their executable names are listed in [application integration](doc:integration#examples).
