---
id: overview
title: Cyveyl
description: A modular Vulkan renderer for C++ applications and engine viewports.
section: Guides
order: 0
revision: 5
next: quickstart
---

> **Known issue — Meta Quest 3 (Adreno 740).** Measured with 2.0.1 and not re-run since: 13 of the 19 tests crash in the shader compiler of the Adreno driver when their pipelines are created, as in 1.0.0, and the neural parity test exceeds its tolerance on two F16 convolutions. The 16 compute shaders that crash the compiler: `ClusterCull`, `ClusterCullPass1`, `ClusterCullPass2`, `ClusteredLights`, `DagCutGpu`, `DdgiTraceProbes`, `DdgiUpdateIrradiance`, `DdgiUpdateVisibility`, `DebugVisualize`, `DepthOfField`, `ExtHookSim`, `Gtao`, `HizSsr`, `HybridLighting`, `MassiveInstanceCull`, `MipFeedback`. Cyveyl's GPU passes do not run on this headset. The probe and the results are in `tools/quest3-adreno/` in the source repository.

## What you can build {#purpose}

Cyveyl is a C++20 rendering engine for applications that need an offscreen viewport or a Vulkan swapchain. It combines a backend-neutral rendering interface, a render graph, Cyprisme virtualized geometry and a shared OpenPBR material model. You can render a scene with rasterization (visibility-buffer resolve or Forward+), hybrid lighting, real-time path tracing or progressive offline path tracing. A host engine can also own the window, threads, log and allocations, and bring its own neural rendering through Cyveyl's hooks.

The source distribution is version **2.7.0**, under the MIT license. There is no standalone installer in this distribution. Build the libraries and optional sandbox using your local compiler, CySokl 0.4.0, CySkalyr 0.12.1 and Cyprisme 0.8 installations and Slang tools.

## Start here {#getting-started}

1. [Build and run the sandbox](doc:quickstart) to get a first viewport.
2. [Choose a rendering mode](doc:rendering) and inspect the available GPU features.
3. [Embed the renderer](doc:integration) in your own application.
4. Explore [materials](doc:materials), the [render graph](doc:render-graph) and [large worlds](doc:large-worlds).

## Platform requirements {#platforms}

The interactive sandbox uses Win32 on Windows x64. Headless rendering and the portable CMake presets support development on other Vulkan systems; Linux and Android require their own toolchains and target testing. The Android ARM64 toolchain targets API 33 by default. No Metal or DirectX backend is included.

The raster baseline requires Vulkan 1.3 and the device features required by the RHI, including descriptor indexing, buffer device address, dynamic rendering, synchronization2 and timeline semaphores. Ray-traced modes additionally require ray queries and acceleration structures. A Vulkan version number alone does not establish that a GPU meets every requirement.

## Find an answer {#navigation}

Use the page tree for topics and Ctrl+K for local search. Choose English or Français in the reader. Deep links identify the same page and section in either language. This entire manual opens from local files; keep `DocData/` beside `Documentation.html` when copying it.
