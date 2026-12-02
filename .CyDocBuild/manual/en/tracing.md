---
id: tracing
title: Capture debugging traces
description: Record Cyveyl CPU scopes, frame markers, diagnostics and GPU profiler results with CyInsightLib.
section: Reference
order: 9.5
previous: troubleshooting
next: licensing
revision: 1
---

## Enable tracing {#enable}

Configure your normal Cyveyl build with `-DCYVEYL_TRACE=ON`, then rebuild. This optional mode works independently of Release or Debug. It uses a single shared CyInsightLib runtime. An existing compatible shared package is reused; otherwise CMake retrieves the revision specified by the official integration guide. The private repository uses your normal Git credentials. A local checkout or installed package can support offline builds.

The default `CYVEYL_TRACE=OFF` removes instrumentation without evaluating its arguments. It requires no CyInsightLib runtime or download. Only Cyveyl is instrumented; its rendering dependencies are not changed.

## Record a run {#capture}

The sandbox and three built-in examples accept the same capture options:

```powershell
./build/trace/Release/cyveyl_sandbox.exe --headless --frames 4 --trace build/trace/sandbox.cytrace
```

Use the executable location from your build. `--trace-live` collects in memory without a file and prints a final summary. Neither option starts a separate rendering mode. If tracing cannot start, the application reports the error and continues its normal work. Without a capture option, these applications do not start a session.

The capture contains CPU scopes, frame markers, numeric rendering values and Vulkan warnings/errors. Trace files can contain source paths and diagnostics; keep captures with your debugging data.

## Use your own application session {#host}

When embedding Cyveyl, start your application's CyInsightLib session and use its frame macros around your loop. Cyveyl contributes to that same runtime. Keep the session alive until the producers and scopes have finished, then stop it before unloading instrumented modules. Library initialization does not start a session or open a file.

## GPU timings {#gpu}

Pass and resolve a `GpuProfiler` as usual to include named GPU pass timings. CPU tracing alone does not introduce GPU waits or queries. These GPU zones are uncalibrated and carry no CPU frame ID: their clock has not been aligned to the CPU, and delayed results must not be assigned to the current frame.

For complete CMake package and host integration instructions, see `docs/Tracing.md` in the source checkout and the [CyInsightLib integration guide](https://github.com/MrMybal/CyInsightLib/blob/main/docs/Integration.md).
