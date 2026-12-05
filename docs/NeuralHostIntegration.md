# Neural Rendering Through the Host

Cyveyl runs no neural network in its frame. A host (Cyngine: CyNNL and the CyN* libraries) brings
the networks; Cyveyl gives it the device, the Vulkan objects, places in the render graph and in
the path tracers, the frame's data, and control over presentation. This page is the host's guide
to those entry points (items B1 to B9 of the Cyngine handoff). The plan behind it, and what became
of the former `Cyveyl::Neural` runtime, is in [`NeuralRenderingPlan.md`](NeuralRenderingPlan.md)
(in French).

Rules that hold for everything below:

- Cyveyl creates no thread and compiles no shader at run time for these entry points. Build with
  `CYVEYL_RUNTIME_SLANGC=OFF` to remove the `slangc` process launch from the library entirely.
- Without a consumer, nothing changes: no extra resource, no extra pass, the same images. The
  shader hooks exist only in builds that ask for them; the frame data images only when requested.
- Each entry point has a headless test (exit code 77 when the needed extension or the mandatory
  validation layer is missing), run with 0 validation errors and 0 warnings.

Headers: `cyveyl/Cyveyl.h` for the engine-neutral API, `cyveyl/interop/VulkanInterop.h` for the
Vulkan types (it is the only public header that includes `vulkan_core.h`).

## B1. The device the host needs

`rhi::DeviceDesc::hostDeviceRequest` is called once, after Cyveyl picked the physical device and
before `vkCreateDevice`. It receives the `VkInstance`, the `VkPhysicalDevice` and
`vkGetInstanceProcAddr` (`rhi::HostDeviceQuery`) and returns a `rhi::HostDeviceRequest`:

- `extensions`: device extensions to enable. One the device lacks is skipped, not an error;
  `Device::enabledDeviceExtensions()` lists what was enabled.
- `featureChain`: a `pNext` chain of feature structures (as `cynnl::vk::DeviceRequirements::
  featureChain()` gives). Structures Cyveyl already chains, or ones promoted to Vulkan 1.1–1.3,
  are ORed into Cyveyl's; known extension structures are copied and dropped when their extension
  was not enabled; unknown structures are linked as they are (the host keeps them alive). Every
  feature is then limited to what the device supports.

`DeviceCapabilities` says what was really enabled: `hasCooperativeVectorNv`
(`VK_NV_cooperative_vector`, never with `DeviceDesc::disableCooperativeVector`), `hasPresentId`,
`hasPresentWait`, plus the capabilities Cyveyl always probes (FP16, cooperative matrix shapes,
subgroup size control, atomic float, push descriptors...). `interop::VulkanDeviceInfo` gives the
final feature chain (`enabledFeatureChain`) and extension list.

Related host settings:

| Setting | Effect |
| --- | --- |
| `DeviceDesc::headless = false` + `instanceExtensions` | instance extensions of the host's window library; a missing one is an error |
| `SwapchainDesc::createSurface` | the host creates the `VkSurfaceKHR`; Cyveyl owns it from then on |
| `DeviceDesc::hostAllocation` | the host's allocate / reallocate / free, given to Vulkan as `VkAllocationCallbacks` for every object Cyveyl creates (instance and device included) and to VMA; all three or none |
| `cyveyl/core/Log.h` `setLogSink` | every message Cyveyl prints, validation messages included |

Test: `cyveyl_host_interop_regression` (B1–B4), `cyveyl_host_allocation_regression` (every host
allocation freed when the device is destroyed, same image as without).

## B2. Vulkan objects

`interop::vulkanDeviceInfo(device)`: instance, physical device, device, `vkGet*ProcAddr`, the API
version of the instance, the three queues (handle and family), the enabled feature chain and
extensions, Cyveyl's pipeline cache, and `allocationCallbacks` (the host's callbacks as Vulkan
sees them, or nullptr; create the surface of `SwapchainDesc::createSurface` with them).

| Function | Gives |
| --- | --- |
| `vulkanBuffer(device, handle)` | `VkBuffer`, offset, size, device address |
| `vulkanTexture(device, handle)` | `VkImage`, `VkImageView`, format, extent, mips, layers |
| `vulkanCommandBuffer(commandList)` | the `VkCommandBuffer` a `CommandList` records into |
| `invalidateCommandListState(commandList)` | forget Cyveyl's bound state after raw commands |
| `runOnQueue(device, queue, record)` | synchronous work outside the frame (upload a model, read back), from any thread |
| `withQueueLock(device, queue, fn)` | the host's own `vkQueueSubmit` on Cyveyl's queues, under Cyveyl's queue lock |
| `vulkanFormat`, `vulkanImageLayout` | enum conversions |

## B3. Native passes in the render graph

`RenderGraph::addNativePass(name, queue, setup, execute)` adds a pass recorded with raw Vulkan
(CyNNL's `record*()`). `setup` declares the resources as for any pass; the graph places the
barriers before the pass and takes each declared access as the state the pass leaves the resource
in. The pass finds every declared texture in its declared layout and leaves it there, synchronizes
its own internal resources itself, and may bind anything. `execute` receives a
`graph::NativePassContext`: the resources, the `CommandList` (`interop::vulkanCommandBuffer`), the
queue (Graphics or AsyncCompute), the frame-in-flight slot and the layout of each declared
texture.

## B4. Textures and flat buffers

`renderer::FlatBufferPasses` (`initialize` loads two precompiled compute pipelines) adds
`addTextureToBuffer` / `addBufferToTexture` passes between a 2D texture (mip 0) and a flat FP32
buffer of 1 to 4 floats per pixel, row-major, top row first. Each output component comes from one
input component through an affine map or a reciprocal (`FlatComponent`): sign flips, UV to pixels,
centimetres to metres or reversed-Z to linear depth are settings, not extra passes.

## B5. Frame data

`RenderSettings::frameData` (a `FrameDataMask`) asks for images that are then valid in the
`FrameBlackboard::frameData` of the later render stages and in `ReconstructionInputs::frameData`:

| Bit | Images |
| --- | --- |
| `Guides` | diffuse / specular albedo, normal + roughness, material, world position, view depth, emission (render resolution) |
| `DiffuseSpecular` | demodulated diffuse and specular radiance (`PathTraceRealtime` ReSTIR DI/GI) |
| `ReactiveMask` | cleared to 0 each frame; written by `TransparentAndVolumetric` extensions |
| `FinalWithoutUi` | the final image before `UiOverlay` and the previous frame's (B7) |

`FrameBlackboard::frameParams` (`FrameParameters`) holds the CPU values of the frame: exposure
buffer, jitter (NDC and pixels, current and previous), unjittered matrices, camera positions in
double precision, near plane, field of view, `resetHistory`, scene bounds. `FrameData.h` documents
the convention of every image (units, sky values, encodings).

## B6. Render resolution and reconstruction

With a `ReconstructionHook` (`Renderer::setReconstructionHook`), the frame renders at
`RenderSettings::renderScale` of the display, jittered (raster modes, Halton 16), and the hook
writes the display-resolution HDR image from `ReconstructionInputs` (noisy or aliased colour,
motion vectors, depth, frame data, parameters, `resetHistory`). `requiredFrameData()` adds frame
data bits; `onFrameCommitted` / `onFrameDiscarded` tell it whether the graph ran.
`RenderStage::PostReconstruction` runs extensions on the reconstructed HDR image at display
resolution, before auto-exposure and bloom.

Tests: `cyveyl_reconstruction_hook_regression`, and `cyveyl_fake_neural_consumer_regression`: a
fake consumer (a reconstruction hook whose native pass reads the colour and view depth through
the `VkBuffer` of their flat buffers and writes a known output) gives the expected image texel for
texel, without any neural library.

## B7. Frame generation and presentation

- `FrameDataMask::FinalWithoutUi`: the final image (tone mapped, FXAA and lens effects applied)
  goes to a persistent image, then is copied texel for texel to the target, where the `UiOverlay`
  extensions draw the interface. At `UiOverlay`, `frameData.finalWithoutUi` and
  `frameData.prevFinalWithoutUi` (the previous frame's, invalid on the first frame, after
  `resetHistory`, a size or format change, or a frame that did not produce it) can be read
  (`Sampled | Storage | TransferSrc`). The target is identical with and without the bit. Not
  produced by debug views, `PathTraceOffline` or `renderStereoFrame`.
- `rhi::Swapchain` presents any number of images per rendered frame: acquire an image, write the
  generated frame into it (Cyveyl's command lists or the host's own on the graphics queue),
  present. Neither call waits for the GPU or the display.
- Pacing: `presentWithId(image)` returns the presentation's id (`VK_KHR_present_id`, increasing,
  0 without it); `waitForPresent(id, timeoutNs)` waits until that presentation is shown
  (`VK_KHR_present_wait`; `StatusCode::Timeout` when the time ran out). Cyveyl never calls it: the
  host decides when each image is presented. `presentState()` gives the present mode, the image
  counts, the last presented and last known shown ids. Ask for `VK_KHR_present_id` and
  `VK_KHR_present_wait` with their feature structures in `hostDeviceRequest` (headless = false).
  `VK_EXT_present_timing` is not used yet.

Test: `cyveyl_frame_interpolation_regression` (the presentation part uses a hidden-from-taskbar
Win32 window, or `VK_EXT_headless_surface` elsewhere, and is skipped without a surface).

## B8. Path tracer hooks

The path tracers call host functions at every path vertex, from a Slang module the host provides
at build time, `cyveyl/hooks/PathHooks.slang`. Cyveyl's default module
(`shaders/cyveyl/hooks/PathHooks.slang`) does nothing and documents each hook:

| Hook | Called | For |
| --- | --- | --- |
| `pathHookResolveMaterial` | after the texture resolve of a vertex whose material has a host id | host-evaluated materials (CyNM) |
| `pathHookTerminate` | after emission, before light sampling; true ends the path with the host's cached radiance | radiance cache (CyNRC) |
| `pathHookSampleDirection` / `pathHookDirectionPdf` | instead of the BSDF sampling, and for MIS | path guiding (CyNPG) |
| `pathHookRecordVertex` / `pathHookEndPath` | once the continuation is chosen; when the path ends | training records |

The host module may import Cyveyl's modules: `cyveyl.material.BsdfAdapter` gives `CyveylBsdf`
(`sample`, `pdf`, `eval` of the vertex's OpenPBR slab in world space).

Hooked programs (`PathHookContext::program`):

| Program | SPIR-V | Entry point | Mode |
| --- | --- | --- | --- |
| `kPathHookOfflineQuery` | `OfflinePathTracer.cs.spv` | `csOfflinePathTrace` | `PathTraceOffline`, ray query |
| `kPathHookOfflineRtPipe` | `HardwareRtPathTrace.rgen.spv`, `HardwareRtPathTraceSer.rgen.spv` | `rgHardwareRtPathTrace` | `PathTraceOffline`, ray tracing pipeline |
| `kPathHookWavefront` | `WavefrontTrace.cs.spv` | `csWavefrontTrace` | `PathTraceRealtime`, ReSTIR DI/GI secondary paths |

ReSTIR PT is not hooked: its shift mappings replay paths from their random numbers.

| CMake | Effect |
| --- | --- |
| `CYVEYL_HOST_SHADER_HOOKS_DIR=<dir>` | builds the programs above with `CYVEYL_PATH_HOOKS` and `<dir>` before Cyveyl's shaders (`<dir>/cyveyl/hooks/PathHooks.slang` must exist) |
| `CYVEYL_PATH_HOOKS=ON` | the same with Cyveyl's no-op module |
| `CYVEYL_PATH_HOOKS_COOPVEC=ON` | also `<name>.coopvec.spv`, with `CYVEYL_COOPVEC` and `spvCooperativeVectorNV`; loaded only when the device enabled `VK_NV_cooperative_vector` (`Renderer::pathTracerCoopVec()`) |

Without these options, the SPIR-V of the four programs is byte-for-byte the same as without hooks.

Data: `Renderer::setPathHookData(deviceAddress)` sets `PathHookContext::hostData`, the device
address of the host's buffers (weights, queries, training records, counters), read through BDA;
its images go through the bindless heap. A material gets a host id with
`MaterialBuilder::hostMaterial(id)` (bits 16..31 of `surfaceFlags`).

Conventions: camera-relative positions in centimetres, unit directions in world axes, `wo`
towards the previous vertex, radiance in the renderer's linear HDR units.

Test: `cyveyl_path_hooks_regression` (a test module counts the calls, ends paths, samples through
the adapter, rewrites a host material; images compared with and without cooperative vectors).

## B9. Neural textures

- Formats: BC1–BC7 and ASTC 4×4 / 6×6 / 8×8 (UNORM and sRGB) in `rhi::Format`, with
  `formatBlockExtent`, `formatBlockSizeBytes`, `computeTextureMipBytes`; KTX2 files map to them.
- `interop::importHostTexture(device, HostTextureImport)`: a `VkImage` and view of the host in the
  bindless heap (sampled slot; storage slot for one mip). Cyveyl never destroys them;
  `destroyTexture` releases only the slots, after the frames in flight.
- `scene::TextureManager::createProvidedTexture(desc, provider)`: a texture whose mips a
  `TextureMipProvider` writes (decoded, transcoded or copied by the host) each time the streaming
  rebuilds it at a new top mip; an error keeps the resident mips.

Test: `cyveyl_neural_texture_regression`.
