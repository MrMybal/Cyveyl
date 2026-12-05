---
id: large-worlds
title: Stream geometry in large worlds
description: Keep double-precision world positions, budget geometry pages and compose planetary views.
section: Rendering
parent: rendering
order: 6
revision: 2
previous: render-graph
next: integration
---

## Keep world positions in double precision {#coordinates}

Cyveyl works in Cyngine's frame: +X forward, +Y right, +Z up, left-handed, and one unit is one centimetre. Use CySkalyr's `DVec3` and `SectorCoord` for the scene and camera. Instances, lights and planetary bodies retain double-precision world coordinates. During scene synchronization, the CPU subtracts the camera position before uploading floating-point camera-relative positions. Avoid converting absolute world positions to float in application code.

The camera's view space is its own frame (depth along +X) with an infinite reversed-Z projection, and front faces are clockwise. Keep the same coordinate and projection conventions when supplying transforms or composing another viewport. Reset history after teleporting the camera.

## Budget virtualized geometry {#streaming}

`StreamingManager` connects Cyprisme DAG selection and `PageStreamer` with a VRAM budget. Root page 0 remains pinned so an asset retains a renderable root under eviction. The GPU DAG-cut shader evaluates projected geometric error and emits residency feedback.

Choose budgets and level-of-detail targets for your scene. A pinned root maintains a coarse representation; it does not make higher-detail pages resident without memory and transfer work.

Pages are decoded in the background. By default each streamed mesh's loader decodes on one thread of its own. An engine with its own task system passes an executor with `StreamingManager::setPageExecutor` (a `cyprisme::IPageExecutor`): Cyveyl then creates no thread and hands the decoding work to that executor. The executor must outlive the manager.

## Animate and refit {#animation}

`SkeletalRefitPipeline` consumes Cyprisme GPU skin weights, performs linear-blend skinning and updates meshlet bounds. `RtScene::refitMeshBlas` supports in-place BLAS updates for dynamic geometry. Supply valid animation inputs and keep scene acceleration data synchronized with the rendered geometry.

## Add a planetary background {#planet}

Set a `PlanetaryBodyDesc` on `GpuScene` and enable `RenderSettings::enableMultiScaleAtmosphere`. The atmospheric shader uses kilometer-scale ray-sphere calculations and Rayleigh/Mie scattering behind the local scene. The multi-scale example demonstrates this composition. It is a rendering feature, not a terrain generator or a planetary simulation.
