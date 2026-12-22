# Cyveyl integration guide for agents

Cyveyl 2.6.0 is a C++20 Vulkan rendering library in Cyngine's frame (+X forward, +Y right, +Z up, left-handed, centimetres), built on CySokl, CySkalyr and Cyprisme. Its manual is generated with **CyDoc 0.2.0**. Read the human documentation in `Documentation.html` and public headers under `include/cyveyl/`. This sidecar is excluded from the reader's navigation and search.

- Start with `overview`, `quickstart`, `integration` and `api` in the manual. Route format: `Documentation.html#/en/integration/cmake` (or `fr`).
- Link `Cyveyl::Cyveyl`, keep Vulkan headers behind the RHI (except the opt-in `cyveyl/interop/VulkanInterop.h`), and consume Cyprisme geometry directly. `Cyveyl::Gltf` exists only when the Cyprisme installation exports `Cyprisme::Gltf`.
- Handle `Status` and `Result` before consuming outputs. Reset temporal history when changing the camera or render setup discontinuously. Read device capabilities before presenting optional GPU features.
- Denoiser/upscaler hooks are interfaces; their presence does not mean NRD, OIDN, DLSS, FSR or XeSS is bundled.
- Host engines (Cyngine) own the window, threads, log and CPU allocations through `DeviceDesc`, executors and `setLogSink`; neural rendering runs in the host (Cyveyl runs no network) through `hostDeviceRequest`, `cyveyl/interop/VulkanInterop.h` (the only public header with Vulkan types), `addNativePass`, `FlatBufferPasses`, `RenderSettings::frameData`, `ReconstructionHook`, path tracer shader hooks and swapchain pacing: see `docs/NeuralHostIntegration.md` in the source repository.
- On Windows, F1–F6 select sandbox debug views. They are not help shortcuts.
- Documentation sources and generation instructions live in `.CyDocBuild/` in the source repository. Use `build.mjs`, which requires official CyDoc 0.2.0; edit sources and regenerate the complete export.
- Keep private paths, credentials, development conversations and internal reports out of published sources and generated documentation. Preserve third-party license notices.
