# Cyveyl Render Graph

`cyveyl::graph::RenderGraph` compiles declarative render passes into a synchronized, memory-aliased execution plan:

1. **Dependency DAG & Cycle Detection**: Tracks RAW, WAR, and WAW edges across transient and imported textures/buffers, sorting passes deterministically with Kahn's algorithm and rejecting cyclic graphs (`StatusCode::GraphCycle`).
2. **Dead-Pass Culling**: Marks passes writing imported resources or flagged with `setSideEffect(true)` as roots and retains only their transitive producer closure. The closure follows production edges only: the explicit dependencies of a pass (`dependsOn`), the last writer of each resource it reads, and the previous writer of each resource it writes (a write may be partial). Ordering-only edges (a reader before the next writer, a reader that changes a texture layout) keep no pass alive: a pass whose only use is to read a resource that a live pass overwrites later is culled, and the remaining passes are ordered again among themselves. A pass with an effect the graph cannot see must declare it with `setSideEffect(true)`.
3. **Transient VRAM Aliasing**: Computes live intervals `[firstPass, lastPass]` across executed passes and packs non-overlapping transient textures into shared VMA memory blocks (`VK_IMAGE_CREATE_ALIAS_BIT` + `vmaBindImageMemory2`).
4. **Automatic Synchronization2 Barriers**: Tracks per-resource `(stage, access, layout)` state to emit minimal `vkCmdPipelineBarrier2` calls before each pass plus final layout transitions for imported outputs.
5. **GPU Profiling**: Integrates `GpuProfiler` (`VK_QUERY_TYPE_TIMESTAMP`) around every executed pass and exports Chrome Trace JSON compatible with `CyInsights` / `CyGPUInspector`.
