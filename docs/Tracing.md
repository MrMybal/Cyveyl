# Debugging Cyveyl with CyInsightLib

Cyveyl can emit CPU scopes, frame markers, numeric values, Vulkan validation logs and resolved GPU pass timings to a host-owned CyInsightLib session. Only Cyveyl implementation files are instrumented. CySokl, CySkalyr, Cyprisme, vendored code and their build options are untouched.

## Build modes

`CYVEYL_TRACE=OFF` is the default. Macros disappear without evaluating their arguments, no CyInsightLib headers/runtime are needed, and configuration does not fetch it. This choice is independent of Release/Debug optimization.

For tracing, add `-DCYVEYL_TRACE=ON` to the normal Cyveyl CMake configuration. Cyveyl first reuses an existing `CyInsightLib::CyInsightLib` target or an installed CyInsightLib 0.1.0 package. Otherwise it fetches the official private repository at revision `fc67532b4e4d4a848820e537b594ccb003ef3895`, as specified by the [integration guide](https://github.com/MrMybal/CyInsightLib/blob/main/docs/Integration.md). Use your normal Git credential manager; credentials do not belong in CMake variables or URLs.

```powershell
cmake -S . -B build/trace -DCYVEYL_TRACE=ON -DCYVEYL_BUILD_SANDBOX=ON -DCYVEYL_BUILD_EXAMPLES=ON -DCMAKE_PREFIX_PATH="$env:CYPRISME_PREFIX;$env:CYSKALYR_PREFIX;$env:CYSOKL_PREFIX"
cmake --build build/trace --config Release
./build/trace/Release/cyveyl_sandbox.exe --headless --frames 4 --trace build/trace/sandbox.cytrace
```

Provide Slang and Vulkan validation layers as in the main build instructions. A local checkout can be selected with `-DFETCHCONTENT_SOURCE_DIR_CYINSIGHTLIB=/path/to/CyInsightLib`. An installed shared package in `CMAKE_PREFIX_PATH` allows offline configuration. The runtime must match the application's compiler, architecture, standard library and C/C++ runtime.

Cyveyl uses a shared runtime so applications, DLLs and plugins can contribute to one session. It does not change `BUILD_SHARED_LIBS` or instrumentation flags in the rendering dependencies. The fetched runtime's options are function-scoped. Cyveyl executables copy the single runtime DLL beside themselves on Windows. The fetched runtime installs its own package and license alongside an installed tracing SDK; a pre-existing runtime remains the host's deployment responsibility.

## Capture an application

The sandbox and the three built-in examples accept `--trace file.cytrace`. `--trace-live` starts in-memory collection without a file; the final summary is printed after producers have stopped. Both options can be combined. Without either option, these executables do not start a session. Capture startup failure is reported and the rendering work continues. Requesting capture in an OFF build also reports how to enable it and continues rendering.

Frame guards close markers on early exits. The application session outlives renderers, devices and their worker activity. No library initializer, DLL entry point or static destructor starts/stops a session. Trace files are ignored by Git because they can contain source paths and diagnostics.

## Embed the library

A host application can include `<CyInsightLib/CyInsight.hpp>`, create its own `cyi::Session`, and bracket its frames with the CyInsightLib macros. Instrumented Cyveyl modules then emit into that same runtime. Do not start a second session for Cyveyl. Stop the host session after joining producers and closing scopes, and before unloading modules containing trace metadata. Read live snapshots outside measured frame work; Cyveyl does not poll the application's session from rendering functions.

The installed Cyveyl package calls `find_dependency(CyInsightLib 0.1.0 CONFIG)` only for an ON SDK. Rebuild Cyveyl with tracing OFF to remove instrumentation from its binaries. An OFF build does not depend on the trace runtime even if the host uses CyInsightLib for another component.

## Recorded data

- CPU scopes cover rendering stages, graph compilation/recording/submission, waits, uploads, shader compilation, streaming, glTF and Neural operations.
- Values include requested rendering mode, viewport dimensions, graph pass count and buffer upload size. Vulkan warnings/errors are copied into trace logs without replacing the existing callback.
- `GpuProfiler::resolve()` emits named GPU zones using its real timestamp queries. Queues are explicitly **uncalibrated** and GPU zones use `NoFrame`; Cyveyl does not invent CPU/GPU alignment or associate delayed results with the current CPU frame. A host must pass/resolve its `GpuProfiler` to collect these GPU timings; enabling CPU tracing does not add GPU waits or queries automatically.
- Immutable GPU pass metadata remains alive until the instrumented module unloads. Stop the session before unloading it, even if its `GpuProfiler` has already been destroyed.

CyInsightLib retains its [MIT license](https://github.com/MrMybal/CyInsightLib/blob/fc67532b4e4d4a848820e537b594ccb003ef3895/LICENSE). It is an optional debugging runtime, separate from the renderer's normal runtime requirements.
