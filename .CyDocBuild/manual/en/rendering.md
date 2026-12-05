---
id: rendering
title: Choose a render mode
description: Raster, hybrid lighting, real-time path tracing and progressive reference images.
section: Rendering
order: 3
revision: 3
previous: sandbox
next: materials
---

## Five modes, one scene {#modes}

Set `RenderSettings::mode` before calling `Renderer::renderFrame`. The scene, camera and OpenPBR materials are shared across modes.

| Mode | Pipeline | Use |
| --- | --- | --- |
| `RasterPure` | Clustered visibility buffer, OpenPBR resolve, shadow maps, GTAO and post-processing | Raster baseline without ray queries |
| `RasterForward` | Forward+: the visibility pass as depth prepass, lights binned by depth and screen tile, opaque geometry shaded while rasterized, optional MSAA | Raster with many lights or MSAA; also in stereo |
| `Hybrid` | Visibility buffer plus ray-query lighting | Ray-traced shadows, reflections and indirect lighting |
| `PathTraceRealtime` | Wavefront compute, material buckets, ReSTIR DI/GI and SVGF, or ReSTIR PT | Temporally reconstructed low-sample path tracing |
| `PathTraceOffline` | Progressive multi-bounce path tracing | Accumulated reference images and material comparisons |

The renderer selects `RasterPure` when a ray-traced mode is requested without ray-query support or an RT scene. Mesh shaders are optional; visibility rendering also has a compute/indirect path. Inspect `Device::capabilities()` to describe the actual device to your users.

## Tune quality {#quality}

`RenderSettings` controls frustum, normal-cone and Hi-Z culling, mesh-shader preference, shadows, GTAO, TAA, bloom and auto-exposure. Set `toneMapper` to `AgX`, `ACES` or `None`. Use `maxBounces` and `samplesPerPixel` for path-tracing work, and the `enableRestirDi`, `enableRestirGi` and `enableSvgf` switches for real-time reconstruction. ReSTIR spatial reuse picks its neighbours by G-buffer compatibility, and a duplication map lowers the weight of the GI history where one sample has been copied to many nearby pixels: less blotchy noise from frame to frame, for a small loss of energy.

In `PathTraceRealtime`, `realtimePathTracer = RealtimePathTracer::RestirPt` reuses whole paths (ReSTIR PT Enhanced) instead of separate direct and one-bounce reservoirs; `enableRestirPtTemporal`, `enableRestirPtSpatial`, `restirPtNeeCandidates`, `restirPtFireflyClamp` and `restirPtDuplicationCap` tune it. With both reuses off it gives the unbiased one-path-per-pixel estimate. In `RasterForward`, `forwardMsaaSamples` (1 to 8, limited by the device) sets the MSAA of the forward pass.

Offline rendering accumulates samples over successive frames. Use `pathTraceAccumulatedSamples()` to report progress. Call `resetTemporalHistory()` after a camera cut or a discontinuous scene change; otherwise history from the previous view can affect the new image.

## Extend reconstruction {#hooks}

`DenoiserHook` and `UpscalerHook` let an application contribute passes to the render graph. Attach an implementation with `setDenoiserHook` or `setUpscalerHook`; retain it while the renderer uses it. A null denoiser hook uses native SVGF, and a null upscaler hook uses native TAA. A `ReconstructionHook` (`setReconstructionHook`) replaces both: it receives the render-resolution colour, motion vectors, depth and the frame data you ask for (`RenderSettings::frameData`) and writes the display-resolution image; `renderScale` may change from frame to frame.

NRD, OIDN, DLSS, FSR and XeSS are possible application integrations. Their SDKs and adapters are not supplied by these hook interfaces. Check each vendor's terms and target requirements before integrating them.
