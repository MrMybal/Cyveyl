---
id: api
title: Public API map
description: Locate the public headers, entry points and ownership contracts.
section: Integration
parent: integration
order: 8
revision: 1
previous: integration
next: troubleshooting
---

## Modules and headers {#modules}

Use `#include <cyveyl/Cyveyl.h>` for the engine umbrella. Public headers expose backend-neutral types; application modules do not need Vulkan, volk or VMA headers.

| Namespace / header | Role |
| --- | --- |
| `rhi/Device.h` | Device creation, capabilities, resources and queues |
| `rhi/CommandList.h` | Commands, barriers, copies and dispatch |
| `shader/ShaderSystem.h` | Shader compilation, SPIR-V inspection and hot reload |
| `graph/RenderGraph.h` | Pass declarations and resource dependencies |
| `graph/GpuProfiler.h` | Pass timings and trace export |
| `scene/GpuScene.h`, `scene/Camera.h` | Scene assets, instances, lighting and camera |
| `scene/Material.h`, `scene/TextureManager.h` | Material parameters and texture uploads |
| `renderer/Renderer.h`, `renderer/RenderSettings.h` | Renderer lifecycle, frame targets and quality settings |
| `renderer/DenoiserHook.h`, `renderer/UpscalerHook.h` | Application-supplied reconstruction extensions |

## Core entry points {#entry-points}

```cpp
// cyveyl::renderer::Renderer
Status initialize(rhi::Device&, shader::ShaderSystem&, const RendererDesc&);
Status renderFrame(scene::GpuScene&, scene::Camera&,
                   const RenderTargetDesc&, const RenderSettings&,
                   graph::GpuProfiler* profiler = nullptr);
void resetTemporalHistory() noexcept;
void shutdown();
```

`initialize` binds the device and shaders and prepares pipelines. `renderFrame` writes the supplied target and returns an error status on failure. `resetTemporalHistory` discards accumulated history. `shutdown` releases renderer-owned resources. These signatures belong to the renderer namespace and class; the snippet is a reference, not a standalone translation unit.

## Errors and ownership {#errors}

Operations use `Status` or `Result<T>`. Test `isOk()` or the boolean conversion before calling `value()` or `takeValue()`. Preserve `Status::message` when reporting failures. Resource handles belong to their device; destroy them through that device after dependent work completes. `Device::readBuffer` reads host-visible memory and requires the caller to wait for GPU writes before reading it.

The installed headers define the full public contract. This manual explains entry points without distributing implementation listings. Consult [integration](doc:integration) for a complete setup sequence and [troubleshooting](doc:troubleshooting) for common failures.
