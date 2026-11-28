---
id: render-graph
title: Organize rendering passes
description: Declare resource dependencies, synchronize passes and profile GPU work.
section: Rendering
parent: rendering
order: 5
revision: 1
previous: materials
next: large-worlds
---

## Declare resource use {#passes}

`cyveyl::graph::RenderGraph` builds a frame from passes that declare texture and buffer reads and writes. Import resources owned by the application, create transient intermediates and describe every access. Accurate declarations let the graph order the work and insert synchronization2 barriers.

Compilation detects cycles and reports `StatusCode::GraphCycle`. Passes that do not contribute to an imported output or a declared side effect can be removed. Mark externally visible work with `setSideEffect(true)` when it has no graph output.

## Reuse transient memory {#memory}

The graph computes resource lifetimes and can alias non-overlapping transient textures. Imported application resources remain under the caller's ownership. Describe initial and final layouts accurately at integration boundaries, and keep imported handles alive until GPU work completes.

Aliasing depends on lifetimes and compatible allocations; it does not imply that every resource shares memory. Examine the compiled plan and profiler for the workload you actually run.

## Profile a frame {#profiling}

Pass a `GpuProfiler` to `Renderer::renderFrame` to capture GPU timestamps around executed passes. `exportChromeTraceJson()` produces Chrome Trace JSON that can be inspected in compatible trace tools, including Perfetto. Keep the viewport, scene, quality settings and sampling budget fixed when comparing modes. One progressive sample step is not equivalent to a converged offline image.
