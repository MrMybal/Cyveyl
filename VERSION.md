# Cyveyl Version History

[Français](VERSION.fr.md)

## Current distribution

Version **2.7.0** is distributed as source with CMake package export (`find_package(Cyveyl CONFIG REQUIRED)`), optional sandbox, integration examples (including standalone external plugin consumer `examples/ExternalExtensionPlugin`), and 61 automated CTest suites (63 with the frozen neural library). The local HTML manual is supplied in English and French as `Documentation/Documentation.html`, generated with CyDoc **0.2.0**.

### Current scope & notes

- The interactive sandbox uses Win32 on Windows x64; portable headless builds and Android ARM64 library builds are supported via presets/toolchains. No Metal or DirectX backend is bundled (RHI isolation keeps `include/cyveyl/` Vulkan-free for future backends, apart from the opt-in host interop header `cyveyl/interop/VulkanInterop.h`).
- Ray-traced modes require `VK_KHR_ray_query` and `VK_KHR_acceleration_structure` (with automatic graceful fallback to `RasterPure`); `VK_EXT_mesh_shader`, `VK_KHR_ray_tracing_pipeline`, CLAS, OMM, SER, VRS, `VK_EXT_descriptor_buffer` (capability only, not enabled) and `VK_NV_device_diagnostic_checkpoints` are probed dynamically.
- External `Cyprisme` and `Slang` toolchains must be installed before building offline (zero network downloads at configure time).

Use the [issue tracker](https://github.com/MrMybal/Cyveyl/issues) for reports.

## Unreleased — Levels of detail per cluster, 8 bones, specular texture, material slots

- **Needs the Cyprisme that has `MeshletPageData::skinWeightsMore`** (0.9.0 sources of 2026-12-24 or
  later). **Recompile every consumer and rebuild all the SPIR-V files**: `GpuMeshHeader`,
  `GpuSceneBuffers`, `InstanceDesc` and the cluster task list change. `ClusterLod.cs.spv` is new and
  **required** by the `Renderer`.
- **Levels of detail chosen per cluster at run time** (`GpuScene::setMeshDetailPixels`, new): meshes
  were always drawn at their finest level. A GPU pass now makes the cut of `cyprisme::selectDagCut` for
  every instance, every frame; the view, the shadow maps and stereo read the same list. The ray-traced
  modes keep the finest level, the one the rays meet. 0, the default: as before.
- **Room for the visible clusters**: past 262,144 of them the rest vanished from the image. The room
  grows up to 4,194,304; `Renderer::readClusterCullStats` (new) gives the clusters drawn and dropped.
- **Up to 8 bones a vertex** (`SkeletalRefitPipeline`): the bones after the fourth, for the meshes that
  have some.
- **Specular weight in a texture** (`MaterialBuilder::specularInOrmAlpha`, new): the alpha of the ORM
  texture multiplies the specular weight. Without it the alpha is not read, as before.
- **Material slots of a mesh** (`InstanceDesc::materialSlot` and `alsoSlotsFrom`, new): an instance can
  draw the meshlets of one slot, or of that slot and of all those from another one on. One instance per
  slot gives each its material. By default an instance draws every slot, as before.
- New suite `cyveyl_cluster_lod_regression`; vertices of 8 bones in `cyveyl_skinning_regression`.
- **The validation messenger is always freed**: it stayed alive when another library of the process had
  loaded an instance without `VK_EXT_debug_utils` after the device. New case in
  `cyveyl_sync_validation_regression`.

## 2.7.0 — Library Audit of 2026-12-22

- **Recompile every consumer**: `RenderSettings`, `Renderer`, `GpuScene`, `Camera`, `DeviceDesc`,
  `DeviceCapabilities` and `rhi::Device` change. A class that implements `rhi::Device` itself adds
  `retirePipeline()` and `retireQueryPool()`.
- **The shaders and the library go together**: rebuild all the SPIR-V files from the sources of this
  version. Ten are new, all optional: `VisibilityBufferPlain.{vs,fs,ms}.spv`,
  `VisibilityBufferPlainMesh.fs.spv`, `VisibilityClassDraws.cs.spv`, `ShadowsTested.{vs,fs}.spv`,
  `ShadowCull.cs.spv`, `MassiveShadowCull.cs.spv` and `MassiveInstanceRetest.cs.spv`. No asset has to be cooked again.
- **Every image with ordinary textures changes** in the raster modes, Hybrid, stereo and the primary
  hits of `PathTraceRealtime` (`RestirDiGi`): the textures are now sampled at the mip of the pixel's
  UV derivatives, with the sampler's anisotropy, instead of always mip 0. The alpha test, the path
  tracers, bounces, DDGI and ReSTIR stay at mip 0. Under an upscaler (`renderScale` below 1) the
  mip is the one of the display resolution (`Camera::setTextureGradientScale`, set by the renderer;
  `GpuCameraData::pad0` becomes `textureGradScale`, same layout). *(Rendu B4)*
- **Paths are UTF-8 text**: `cyveyl/core/Path.h` (new) has `pathToUtf8` and `pathFromUtf8`. Meshes
  stream from a folder with any letters (`registerStreamedMeshFromFile`): it threw an exception for
  letters outside the Windows code page. Letters outside the code page need Cyprisme 0.8.1 or later.
  *(RHI B1)*
- **`DeviceDesc::pipelineCachePath` and `Device::savePipelineCache` take UTF-8**: with an accent in
  the path the cache was never read again. A host that gives `path.string()` keeps its cache; prefer
  `pathToUtf8(path)`. *(RHI B2)*
- **The mips made by `createTextureRgba8` for sRGB images are brighter**, those of the light: the
  sRGB bytes were averaged without decoding them (a checkerboard kept 43 % of its light). Alpha,
  UNORM images and textures that come with their mips do not change. *(RHI B4)*
- **`Swapchain::surfaceLost()` is also set by `resize()`** (Android pause and resume): `resize()`
  gave `DeviceCreationFailed` where it now gives `SwapchainOutOfDate`, like acquire and present. After
  another failure of the creation, `needsResize()` is true and the next `resize()` starts afresh.
  *(RHI B15)*
- **One new swapchain, not one per frame**, for a driver that answers `VK_SUBOPTIMAL_KHR` for ever.
  *(RHI B16)*
- **Skinned vertices and meshlets are made visible to the next frame** by a barrier; none was
  recorded. *(RHI B17)*
- **A texture changed behind a stable slot no longer touches the frames in flight**
  (`Device::writeSampledTextureSlot`, host-loaded mips, texture streaming): they keep the previous
  texture, the next ones read the new one. The slot index does not change and nothing waits; up to
  three more copies of the bindless descriptor set are made, only when such a change happens. *(RHI B18)*
- **`shutdown()` of `SkeletalRefitPipeline` and `StreamingManager` waits for their last GPU work**
  before destroying their pipelines.
- **New: `SkeletalRefitPipeline::unregisterSkinnedMesh(scene, mesh)`** (and `(mesh)` for a mesh already
  removed from its scene), `isRegistered(mesh)`, `GpuScene::unbindDeformedPositions(mesh)`: the memory
  of an animated character comes back when it leaves. *(RHI B19)*
- **The sun keeps its shadow in raster wherever it sits in the list of lights.** Cascades and VSM were
  only sampled for `lights[0]`. `GpuLight::shadowSlot` is now 0 for the directional light of the
  cascades. *(Rendu B1)*
- **A rectangular light with `castShadows` no longer shifts the shadow maps of the spots and points
  after it**, nor takes one of the four tiles. *(Rendu B2)*
- **A skinned mesh may be streamed or reloaded**: `evaluateAndRefit()` notices the new geometry and
  skins it. It read the freed buffers of the old one. New `RtScene::canRefitMesh(mesh, version)`.
  Until the next `syncFromScene()` and evaluation, ray tracing sees the new mesh in its rest pose.
  *(RHI B3)*
- **A light that moves, comes or goes leaves no trail in `PathTraceRealtime`** (ReSTIR DI, GI and PT):
  the history named lights by their position in the list and kept the light of before for about 20
  frames (69 % of a lamp remained the frame after it left, and light k became light k + 1 when one
  was removed). The history now follows each light. New in `GpuScene`: `updateLight(id, desc)`,
  `removeLight(id)`, `isLightAlive(id)`, `lightIndex(id)`, `lightKeys()`, `lightsVersion()`;
  `addLight` returns the light's id, `lights()` has no hole. A host that calls `clearLights()` and
  adds everything again gets the same result as long as each light keeps its rank. A scene whose
  lights do not change gives the same image, bit for bit. *(Rendu B3)*
- **`MaterialBuilder::opacity()` is an opacity in `RasterPure` and `RasterForward`**: the default pass
  (screen-space refraction) added the surface to a background kept at 100 %, without shadow or
  ambient. The pixel is now `lerp(background, lit surface, opacity)`, the surface having the light,
  shadows and ambient it has when opaque; the part of a surface that does not transmit
  (`transmission` below 1) hides the background. WBOIT has the shadows and the ambient of the opaque
  surfaces too in these modes (it had no shadow, and about three times their sky light); in Hybrid it
  does not change. The highlights of glass are now shadowed, and a rectangular light no longer gives
  a transmissive surface the diffuse light of an opaque one. *(Rendu B5)*
- **Raster shadows read the materials** (cascades, virtual shadow maps, spots and points): a surface
  cut by its texture (`AlphaMasked`) shadows where the texture is opaque, like the shadow rays, and
  no longer as a full rectangle. A translucent surface shadows where it hides at least half of what
  is behind it (opacity times 1 - transmission): glass casts no shadow, a panel of opacity 0.9 does.
  In the ray modes any translucent surface still stops the shadow rays. New optional shaders
  `ShadowsTested.vs.spv` and `ShadowsTested.fs.spv`; without them cutouts keep their full shadow in
  the cascades and the spots. *(Rendu B6)*
- **Massive instance batches cast shadows in the raster modes** (`RasterPure`, `RasterForward`): in
  the finest cascades or virtual shadow map clipmaps, `RenderSettings::massiveShadowCascades`
  (default 2, 0 for none as before), and in the maps of the spots and points. An image with such
  batches changes, and costs the draws of their shadows. New optional shader
  `MassiveShadowCull.cs.spv`; without it they cast none. The rays still do not see them: documented
  in `GpuScene.h`. *(Rendu B7)*
- **The limit on visible massive instances can be set**: `GpuScene::setMaxVisibleMassiveInstances`
  (default 16384, as before), 240 bytes per instance and frame slot, never more than the instances
  added. `MassiveInstancingStats::visibleInstances` no longer counts the ones dropped: they are in
  the new `droppedInstances`, with `shadowInstances` and `droppedShadowInstances`, and a warning is
  logged once. `VsmStats::droppedDraws` (new) counts what does not fit in the virtual shadow maps,
  massive instances first. *(Rendu B7)*
- **The sky and environment reflected by an opaque surface follow its specular weight**
  (`specularColorWeight.w`, `MaterialBuilder::specularTint`) in the raster modes, like everything
  else: a dielectric of weight 0 no longer reflects them. Nothing changes at the default weight, 1.
- **Shadow maps of large scenes cost much less**: a compute pass (`ShadowCull.cs.spv`, new) lists the
  clusters each cascade and local light can show, each map draws its list with an indirect draw.
  Field of 196,608 clusters, RTX 3090: cascades 12.4 → 3.3 ms, four spots 15.3 → 0.27 ms. Same
  shadows. Without that SPIR-V file the maps draw everything as before, and the massive batches cast
  no shadow. *(Rendu O1)*
- **The visibility buffer draws opaque surfaces first, without the alpha test**, then those cut by
  their texture; the translucent passes (refraction, WBOIT) only draw the translucent clusters. Same
  images. RTX 3090, 96 full-screen walls: indirect draws 2.3-3.6 → 1.3-2.3 ms, translucent pass
  1.1-4.0 → 0.01 ms. Five new optional SPIR-V files (`VisibilityBufferPlain.{vs,fs,ms}.spv`,
  `VisibilityBufferPlainMesh.fs.spv`, `VisibilityClassDraws.cs.spv`): without them everything is
  drawn as before. New `GpuScene::hasAlphaTestedMaterials()` and
  `VisibilityBufferPipeline::addTranslucentDraws()`. *(Rendu O2)*
- **Real photometric units**: `GpuScene::setLuminanceUnit(nits)` (new, 1 by default) divides the
  lights, the sky, the environment map and the emission on their way to the GPU. With 32 768, a sun
  of 98,304 lux gives the image of a sun of 3. Extensions that read the CPU descriptions of the
  lights divide them by `luminanceUnit()`; the GPU buffers are already converted. New
  `RenderSettings::autoExposureMin` and `autoExposureMax` (0.1 and 16, as before). *(Rendu A2)*
- **Images change where a value was above 64**: Hybrid, refraction, WBOIT, stereo, SSR, fog and light
  shafts clipped it; an emitter of 1,000 nits now gives 1,000 in every mode, so its bloom is
  stronger. The limit is the one of half floats, 65,000. *(Rendu A2)*
- **`PathTraceOffline` no longer loses direct light at its last bounce** (area lights): with
  `maxBounces = 1` a floor kept 38 % of the light of a rectangle at 50 cm. With the default of 4 only
  the fourth bounce gets brighter. *(Rendu B8)*
- **Uploads and acceleration structure builds no longer wait for the GPU** (`uploadBuffer` into GPU
  memory, `uploadTextureMips`, `createBlas`, `createClasBlas`, `refitBlas`, `createTlas`). Nothing
  changes for a caller that submits through `rhi::Device`. **A host that submits to another
  `VkQueue` itself** waits for `queueTimelineValue(QueueType::Graphics)` before it reads what it just
  uploaded. *(RHI O1)*
- **New `rhi::UploadBatch`** (`Device::beginUploadBatch` / `endUploadBatch`): the uploads and builds
  of a thread in one submission. 200 uploads of 64 KiB: 19.7 → 1.1 ms. *(RHI O1)*
- **New `SkeletalRefitPipeline::evaluateAndRefit(scene, rtScene, std::span<const SkinnedPose>)`**:
  all the characters of a frame in two submissions, without waiting. 24 characters with ray tracing:
  about 25 → 0.6 ms of CPU. The version for one mesh stays, and no longer waits either; prefer the
  new one as soon as there are two characters. *(RHI O2)*
- **A streamed mesh has one upload in flight at a time**: the pages that arrive meanwhile go
  together in the next one (15 pages one by one: 1.1 → 0.4 MiB sent). New
  `GpuScene::hasPendingUpload(mesh)`. *(RHI O3)*
- **Every path given or returned as text is UTF-8**, messages included, and any letter is accepted in
  the name of a texture, an environment, a glTF file, a capture or a shader: a Japanese name on a
  French Windows ended in an exception. A `.gltf` with separate buffers in such a folder needs
  Cyprisme 0.8.1. A host that reads the messages of a `Status` in the code page of Windows now shows
  UTF-8. *(RHI A1, RHI B5)*
- **New `DeviceDesc::enableSynchronizationValidation`** (off by default): the validation layer reports
  a missing barrier. All the GPU tests of Cyveyl use it. **`enableGpuAssistedValidation` now does
  something**: it was silently ignored; a host that sets it will see the layer start slower and
  possibly report more. *(RHI A2)*
- The render graph orders a layout transition after the semaphore of the other queue. *(RHI B6)*
- **Mips made by `createTextureRgba8()` change for odd sizes**: every texel counts the same. *(RHI B7)*
- An `InstanceHandle` kept after `GpuScene::clear()` or `rollbackTo()` is refused; it could name a
  later instance. *(RHI B8)*
- The device going away no longer destroys the view of a texture imported by `importHostTexture()`.
  *(RHI B9)*
- `Swapchain::waitForPresent()` of an id presented before a resize returns at once. *(RHI B10)*
- **`StreamingManager::waitForAsyncStreamingIdle()` returns `StatusCode::Timeout`** when pages or
  uploads are still on their way after `maxWaitMs`; it returned Ok. *(RHI B14)*
- **`TextureManager::writeKtx2ToMemory()` writes conforming KTX2 files** (format descriptor, smallest
  mip first). The older files are still read. *(RHI B12)*
- **Textures beyond the limits of the GPU, or that break the rules of Vulkan, are refused** with
  `UnsupportedFeature` or `InvalidArgument` (size, layers, samples, mips), instead of undefined
  behaviour. *(RHI B13)*
- **New: `rhi::Device::retirePipeline()` and `retireQueryPool()`.** The `shutdown()` of `GpuProfiler`,
  `FlatBufferPasses`, `VisibilityBufferPipeline`, `StreamingManager`, `SkeletalRefitPipeline` and of
  the built-in upscaler and denoiser can be called while the GPU works, and none of them waits.
  *(RHI B11)*
- The planetary atmosphere (`enableMultiScaleAtmosphere`) shows the ground from under 0.8 m of
  altitude too, and from below the surface; it was black. `GpuSkyParams::iblParams.w` is now the
  altitude of the camera, written by `GpuScene`. *(Rendu B9)*
- The barrier before a shader write in the render graph also covers the reads of that shader: images
  blended with their history (DDGI), counters. *(Rendu B10)*
- The virtual shadow map grows with the scene, from 65,536 to 1,048,576 draws: the frame after an
  overflow has its shadows. New: `DeviceCapabilities::maxDrawIndirectCount`. *(Rendu B11)*
- The motion vectors of the wind of the massive batches come from the time given by
  `GpuScene::setAnimationTime()`, frame after frame, instead of a fixed 1/60 s. *(Rendu B12)*
- A pixel seen exactly along the normal keeps the light of the rectangular lights. *(Rendu B13)*
- The debug views (`MeshletId`, `DagLodLevel`, `NormalCone`, `DepthLinear`) fill the target with
  `renderScale` < 1. *(Rendu B14)*
- A texture whose usage is only `TransferSrc` or `TransferDst` no longer breaks a rule of Vulkan at its
  creation.
- `Renderer::captureLdrTexture()` and `captureLdrTextureToFile()` return `InvalidArgument` for a format
  other than RGBA8 or BGRA8, or an extent larger than the texture; the GPU could be lost.
  *(Rendu B16)*
- **`IRenderExtension::onUnregister()` is also called after an `onRegister()` that failed**, so that
  the extension releases what it had already made. It may have made only a part of it.
- **`PathTraceRealtime` with `RestirDiGi` shows the sphere and rectangle lights** seen directly by the
  camera, as `PathTraceOffline` and `RestirPt` do. They are in the emission given to the denoisers
  and to a `ReconstructionHook`: their outline stays sharp, with `RestirPt` as well. An image with an
  area light in view changes. *(known limit)*
- **The levels of detail keep every part of the mesh**: a small separate part, which has no coarser
  version, vanished from the massive batches beyond `lod1Distance` and from an instance with
  `forcedLodLevel`; a streamed mesh without a cut could be reduced to that part alone.
  `forcedLodLevel` beyond the last level now draws the coarsest surface instead of nothing. The
  fields of `GpuMassiveBatchHeader` change (same size). *(known limit)*
- **Two-pass Hi-Z culling covers the massive instances** (`enableTwoPassHizCulling`): a batch that
  comes out from behind something is drawn in that very frame, not in the next one, and a scene of
  batches alone gets the two passes. `TwoPassCullStats::pass2Rescued` counts their clusters too. It
  needs `MassiveInstanceRetest.cs.spv`; without it, as before. *(known limit)*

## 2.6.0 — Opaque Lighting by an Extension, ReSTIR GI on Smooth Surfaces

- **Recompile every consumer**: `RenderSettings`, `Renderer` and `RenderStage::Count` change.
- **An extension can light the opaque surfaces** (requested by CyNDL): with
  `RenderSettings::enableOpaqueLighting = false`, the raster modes and Hybrid write the sky, the
  motion vectors and black surfaces, and no longer record their opaque lighting nor the passes only
  it needs (GTAO, light lists, local shadows, and the sun's shadow maps unless the volumetric fog
  reads them). The new stage `RenderStage::OpaqueLighting` gives the opaque image to the extension,
  before transparency, SSR and fog; it is called with both values of the setting.
  `RenderSettings::enableRayScene` prepares the TLAS for the extensions in the raster modes, without
  DDGI. The defaults change nothing: the raster, Hybrid, offline and stereo images are those of
  2.5.0, bit for bit.
  GPU frame at 1920x1080 on an RTX 3090 (closed room, 6 walls and 4 spheres, one light, default
  settings), without the extension's own cost: `RasterPure` 1.94 ms to 0.44 ms, `RasterForward`
  1.46 ms to 0.44 ms, Hybrid 7.92 ms to 0.44 ms. With CyNDL as the lighting, in its demo room:
  16.5 ms to 11.3 ms, at the same quality.
- **ReSTIR GI no longer darkens smooth surfaces** (`RealtimePathTracer::RestirDiGi`): on smooth
  metals, clear coats and gloss, the reuse of neighbours and history now takes pairwise MIS weights,
  and the history follows the lag of the reflection under a moving camera. A steel sphere at
  roughness 0.08 in a closed room had 21 % of the light of the offline path tracer, it has 102 %;
  black gloss goes from 48 % to 99 %. Rough surfaces keep the former weights. The pass
  `RestirGi_SpatioTemporal` goes from 4.3 ms to 5.2 ms at 1920x1080 in that room with four smooth
  spheres, from 4.0 ms to 11.4 ms when one smooth sphere fills the screen, and from 4.65 ms to
  4.85 ms with rough surfaces only.
- **Hosts with their own shader list** add `VisibilitySkyMotion.cs.spv` (`csVisibilitySkyMotion` in
  `raster/VisibilityResolve.slang`); without it `enableOpaqueLighting = false` is ignored.
- **Tests**: `cyveyl_opaque_lighting_regression`; view C (smooth spheres, still and moving camera) in
  `cyveyl_restir_di_gi_regression`.

## 2.5.0 — Cyngine Handoff of 2026-12-13: Texture and Mesh Lifetime, Mips on Demand, Virtual Textures

- **Recompile every consumer**: `RenderSettings` (`enableVirtualTextureFeedback`), `GpuScene`,
  `TextureManager` and `Renderer` change layout; `GpuMaterial` texture indices may now carry a
  virtual texture (high bit set). Requires CySokl 0.4.0 and CySkalyr 0.12.1.
- **Textures**: `TextureManager::createTextureFromMips`, `replaceTextureMips`, `destroyTexture`,
  `isTextureAlive`; slots carry a generation and are reused, a destroyed slot samples the fallback
  texture. Non-streamable textures keep no CPU pixels.
- **Mips loaded by the host** (off unless used): `createTextureTail` makes a texture from its
  coarse mips, `addFinerMips` and `dropFinerMips` change its finest mip, `isTextureReady`,
  `targetTopMip`, `pollTextureUploads`. Uploads are recorded in order on the graphics queue,
  never waited for in a frame; the new mips are sampled once their upload completed. The mip
  feedback pass (`enableTextureMipFeedback`) tells the host which mip each texture wants.
- **Sparse virtual textures** (new `scene/VirtualTextures.h`, off unless created): the host keeps
  the page table and the tile cache plan (CyTexyr layout, no dependency); Cyveyl holds the
  physical cache, the mip tail and the page entries, takes tiles (`uploadTiles`) and entries
  (`updatePageEntries`), and gives the material index (`materialTextureIndex`). Every path that
  reads a material texture samples them: the visibility-buffer resolve, hybrid lighting, Forward+,
  stereo, WBOIT, SSR and refraction, frame guides, the wavefront primary (trilinear, with the
  screen derivatives), and the tracers, bounces, DDGI and ReSTIR (finest resident tile).
  `RenderSettings::enableVirtualTextureFeedback` writes the tiles each view wants
  (`Renderer::readVirtualTextureFeedback`, sorted, one frame of latency).
- **Meshes and materials**: `GpuScene::removeMesh` and `removeMaterial` anywhere,
  `liveMeshCount`, `liveMaterialCount`, `isMaterialAlive`; `MeshCpuData` (`Copy`, `HostKeeps`,
  `None`): no CPU copy when the host does not want one. `rollbackTo` frees the dropped slots
  newest first. `Device::memoryStats()` reports the VMA allocations.
- **Pipelines**: technique pipelines are created when a frame first needs them;
  `Renderer::prepareTechniques` creates them ahead of time.
- **Engine corrections**: atomic pipeline cache save, the instance table built on the host
  executor, the furnace test split in 16 passes, `PathVertex::radiance` for the hooks, path tracer
  hooks chosen by the host (`CYVEYL_HOST_SHADER_HOOKS_MODULE`, `Renderer::setPathTracerSpvDir`),
  two SPIR-V rewrites for Adreno drivers, `CYVEYL_LIBRARY_THREADS` (ON by default; OFF records and
  decodes on the calling thread when the host gives no executor), `CYVEYL_CYNGINE_STRICT`.
- **Shaders**: new modules `material/VirtualTexture.slang` and
  `raster/VirtualTextureFeedback.slang`, new SPIR-V `VirtualTextureFeedback.cs.spv`.
- **Tests**: 4 new suites (`cyveyl_scene_lifecycle_regression`,
  `cyveyl_renderer_techniques_regression`, `cyveyl_texture_on_demand_regression`,
  `cyveyl_virtual_texture_regression`), 44 in total, 46 with the neural library, all passing on
  Windows with Vulkan validation clean. Not run for this version: Linux and lavapipe, Android,
  Quest 3. The HTML manual in `Documentation/` was not regenerated.

## 2.4.0 — Corrections From the 2026-12-05 Audit

- **Recompile every consumer**: `GpuMeshHeader` grows from 96 to 128 bytes, `DeviceCapabilities`,
  `RendererDesc`, `RenderSettings`, `rhi::Swapchain` (new virtual `surfaceLost()`), the streaming
  and culling statistics gain members, and several GPU parameter blocks change size.
- **Path tracing and ReSTIR**: reservoirs with a zero weight keep their sample count (direct
  light was too bright with many lights), the ReSTIR GI visibility ray no longer hits the sample's
  own surface, the wavefront dispatch respects the device's group limit, the sun is found at any
  index of the light list, the fuzz lobe and the subsurface lobe conserve energy.
- **Raster lighting**: the specular LTC lobe of area lights points the right way, shadow cascades
  are selected by containment (no holes between cascades), far occluders toward the sun cast
  shadows, depth biases follow the texel size, the environment maps are prefiltered from a full
  mip chain, the volumetric fog noise is anchored to the world and fog continues past the froxels.
- **Skinned meshes in raster**: deformed normals, tangents and previous positions (lighting and
  motion vectors follow the animation).
- **Visibility**: every cluster task is tested (the output only is capped, and losses are
  counted), the Hi-Z test uses the previous frame's matrices, mesh task grids respect the device
  limits, `DagCutGpu` selects the same cut as the CPU. `enableNormalConeCull` now defaults to
  `false` (wrong on open meshes drawn without face culling).
- **Scene and streaming**: the BLAS of a streamed mesh is built from its resident cut, texture
  eviction has a hysteresis, mip feedback covers the whole bindless heap, failed page loads are
  counted and retried, `MeshHandle` carries a real generation.
- **RHI**: out-of-bounds write in the host feature chain merge, invalid handles in a command list
  now fail `submit`, a full bindless heap fails the creation, timestamp queries no longer wait
  forever, `waitTimeline` reports `Timeout`.
- **Renderer, render graph, shader system, post-process**: extension and hook lifetime, zero
  extent, culling liveness, exceptions in pass callbacks, slangc invocation and temporary files,
  frame-rate independent auto-exposure, depth of field radius, FXAA with chromatic aberration,
  SSR, GTAO radius, sky motion vectors.
- **Tests**: 12 new regression suites (40 in total, 42 with the neural library), all passing on
  Windows with Vulkan validation clean. Not re-run for this version: Linux (llvmpipe), Android,
  Quest 3, and the fingerprint comparison. The HTML manual in `Documentation/` was not regenerated.
- The detail of every finding, including the ones left open, is in
  [`AUDIT-2026-12-05.md`](AUDIT-2026-12-05.md) (in French).

## 2.3.0 — Forward+, ReSTIR PT and Neural Rendering Through the Host

- **Recompile every consumer**: public structures gain members (`RenderSettings`, `DeviceDesc`,
  `DeviceCapabilities`, `FrameBlackboard`, `rhi::Swapchain`, `rhi::Format`...) and the layouts of
  `renderer::Renderer`, `scene::GpuScene` and `scene::TextureManager` change.
- **Dependencies**: Cyprisme **0.8** and CySkalyr **0.12.0** (2.2.0 required 0.7 and 0.11.1);
  CySokl 0.3.1 and CyInsightLib 0.1.1 unchanged.
- **Forward+** (`RenderMode::RasterForward`): the visibility pass serves as depth prepass and
  culling, lights are binned by depth and by screen tile, and opaque geometry is shaded while it is
  rasterized, with optional MSAA (`RenderSettings::forwardMsaaSamples`, 1 to 8). Same lighting model,
  shadows, GTAO, sky, materials and translucent passes as `RasterPure`. `renderStereoFrame` supports
  it in one multiview pass with per-eye tile bitmasks. Test: `cyveyl_forward_plus_regression`.
  A sample count the device lacks is lowered to the next one it has: the new
  `DeviceCapabilities::msaaSampleCounts` lists every count usable for color and depth (a device may
  lack one below `maxMsaaSamples`; llvmpipe has 1 and 4).
- **ReSTIR PT Enhanced** (`RenderSettings::realtimePathTracer = RealtimePathTracer::RestirPt`, in
  `PathTraceRealtime`): whole paths reused with the hybrid shift, paired spatial reuse,
  footprint-based reconnection, duplication maps, vector-valued weights and dual motion vectors.
  `RestirDiGi` stays the default. Test: `cyveyl_restir_pt_regression` (unbiased against the
  offline tracer with reuse off and with reuse on, duplication cap off).
- **Host engine additions** (Cyngine handoff, part A):
  - `GpuScene::removeInstance`, `isInstanceAlive`, `liveInstanceCount`, `instanceAt`: a removed
    instance's slot is reused with a new generation; the others keep their slot and their history.
  - `RenderGraph::setRecordingExecutor` (`IRecordingExecutor`): parallel command recording on the
    host's threads; without an executor, everything is recorded on the calling thread.
  - `DeviceDesc::instanceExtensions` and `SwapchainDesc::createSurface`: the host owns the window.
  - `setLogSink` (`cyveyl/core/Log.h`): every message, validation messages included, goes to the
    host. `Renderer::captureLdrTexture`: a frame read back into memory.
  - `DeviceDesc::hostAllocation`: the host's allocation functions, given to Vulkan
    (`VkAllocationCallbacks` of every object, instance and device included) and to VMA. Without
    them, VMA's bookkeeping goes through `operator new`.
  - `CYVEYL_RUNTIME_SLANGC=OFF`: no `slangc` process launched at run time; precompiled SPIR-V only.
  - The test shaders moved from `shaders/cyveyl/tests` to `tests/shaders` and are no longer
    installed.
- **Neural rendering through the host** (Cyngine handoff, part B; guide:
  [`docs/NeuralHostIntegration.md`](docs/NeuralHostIntegration.md)). Cyveyl runs no network; it
  gives the host:
  - B1 `DeviceDesc::hostDeviceRequest`: extensions and feature structures merged into the device
    (`VK_NV_cooperative_vector`, `VK_KHR_present_id`, `VK_KHR_present_wait` among those reported
    in `DeviceCapabilities`); B2 `cyveyl/interop/VulkanInterop.h` (the only public header with
    Vulkan types): Vulkan handles, `runOnQueue`, `withQueueLock`;
  - B3 `RenderGraph::addNativePass` (raw Vulkan passes); B4 `FlatBufferPasses` (textures ↔ flat
    FP32 buffers);
  - B5 `RenderSettings::frameData` (`FrameDataMask`: guides, demodulated diffuse / specular
    radiance, reactive mask) and `FrameParameters`; B6 `ReconstructionHook`,
    `RenderStage::PostReconstruction`, dynamic `renderScale`;
  - B7 `FrameDataMask::FinalWithoutUi` (the final image before `UiOverlay`, this frame's and the
    previous one) and `Swapchain::presentWithId`, `waitForPresent`, `presentState` (several
    presentations per rendered frame, paced by the host; `VK_EXT_present_timing` not used yet);
  - B8 path tracer hooks (`cyveyl/hooks/PathHooks.slang`, `CYVEYL_HOST_SHADER_HOOKS_DIR`,
    `CYVEYL_PATH_HOOKS`, `CYVEYL_PATH_HOOKS_COOPVEC`, `Renderer::setPathHookData`,
    `MaterialBuilder::hostMaterial`) in `PathTraceOffline` and the ReSTIR DI/GI paths;
  - B9 BC1–BC6H and ASTC 6×6 / 8×8 formats, `interop::importHostTexture`,
    `TextureManager::createProvidedTexture` (mips written by a `TextureMipProvider`).
  - Without a consumer nothing changes: no extra resource or pass; the hooked programs exist only
    in builds that ask for them (the default SPIR-V is byte-identical).
- `Cyveyl::Neural` (`CYVEYL_ENABLE_NEURAL`, off by default) is frozen: a separate library no Cyveyl
  target links and no Cyveyl header includes. [`docs/NeuralRenderingPlan.md`](docs/NeuralRenderingPlan.md)
  is rewritten accordingly.
- New tests: `cyveyl_forward_plus_regression`, `cyveyl_restir_pt_regression`,
  `cyveyl_host_integration_regression`, `cyveyl_host_interop_regression`,
  `cyveyl_host_allocation_regression`, `cyveyl_reconstruction_hook_regression`,
  `cyveyl_path_hooks_regression`, `cyveyl_neural_texture_regression`,
  `cyveyl_frame_interpolation_regression`, `cyveyl_fake_neural_consumer_regression`.
- Meta Quest 3 (Adreno 740): unchanged known issue. Every test that creates the renderer's
  pipelines still crashes in the Adreno shader compiler (`libllvm-qgl.so`), as in 2.0.x; `contracts`,
  `cyskalyr_link_contracts`, `neural_contracts`, `rhi_headless`, `upload_formats`, `trace_disabled`
  and `host_interop` pass ([`tools/quest3-adreno/results/tests-2.3.0.txt`](tools/quest3-adreno/results/tests-2.3.0.txt)).
  `host_interop` found an Adreno defect: the last member of a push-constant array indexed in a loop
  read as 0. The flat buffer conversions now index it with constants only.

## 2.2.0 — Page Decoding on the Host's Executor (Cyprisme 0.7)

- **Recompile every consumer: the layout of `scene::StreamingManager` changes** (one private member).
- `StreamingManager::setPageExecutor(cyprisme::IPageExecutor*)`: with an executor, the page loaders hand
  their decoding work to it and Cyveyl creates no thread; without one (the default), each streamed mesh
  decodes on one thread of its own, as before. Meshes already registered move to the new choice and keep
  their pending pages.
- **Dependencies**: Cyprisme **0.7** (`IPageExecutor`); CySkalyr 0.11.1 and CySokl 0.3.1 unchanged.
- New check in `cyveyl_runtime_async_v04_regression`: streaming on a host executor, switching executors
  mid-stream.

## 2.1.1 — CySokl 0.3.1, CySkalyr 0.11.1, Cyprisme 0.6.1 and CyInsightLib 0.1.1

- **Dependencies**: `find_package(Cyveyl)` now requires Cyprisme **0.6.1**, CySkalyr **0.11.1** and
  CySokl **0.3.1** (2.1.0 required 0.5, 0.10 and 0.2). Optional tracing (`CYVEYL_TRACE=ON`) uses
  CyInsightLib **0.1.1**, fetched at its `v0.1.1` commit (`bc844721`) when no installed package is found.
- No Cyveyl source or API change; recompile against the new dependency prefixes. The 64 images and the
  CPU data of the fingerprint scenes are bit-identical to 2.1.0 (Windows, RTX 3090, validation on).

## 2.1.0 — ReSTIR Neighbour Selection, Duplication Map and Optional Tracing

- **Recompile every consumer: the layout of `renderer::Renderer` changes.** It gains private members
  (two pipelines and three per-pixel buffers for the passes below); no public API changes.
  `PathTraceRealtime` allocates 24 more bytes per pixel (about 50 MB at 1920×1080).
- `PathTraceRealtime`: ReSTIR DI and GI spatial reuse picks up to 4 neighbours by G-buffer
  compatibility (Junkins et al., HPG 2026) among 32 candidates in an 8-pixel disk, in a new pass,
  `Restir_SelectNeighbours`, shared by both. The fixed offsets and the binary depth/normal test are gone.
- `PathTraceRealtime`: GI duplication map (ReSTIR PT Enhanced, Lin et al. 2026) in a new pass,
  `RestirGi_Duplication`. Temporal reuse lowers its confidence cap where a sample is duplicated around a
  pixel, trading correlation for a small energy loss (about 0.5 % of the luminance in the test scenes).
- Measured at 1920×1080 on an RTX 3090 against a 1024 spp offline reference, SVGF off: relative MSE
  of the 48-frame mean -7 % (simple room) and -17 % (cluttered room), lag-3 temporal correlation -18 %
  and -22 %. The two passes add 0.8 to 0.9 ms of GPU time. See
  [`docs/PathTracingPipeline.md`](docs/PathTracingPipeline.md).
- **Optional CyInsightLib tracing** (`-DCYVEYL_TRACE=ON`, off by default): CPU scopes, frame markers,
  validation logs and GPU pass timings; `--trace` and `--trace-live` in the sandbox and the examples.
  See [`docs/Tracing.md`](docs/Tracing.md). New test: `cyveyl_trace_disabled`.
- Meta Quest 3: not re-run. The two new compute shaders (`RestirSelectNeighbours`,
  `RestirGiDuplication`) have not been tried on the headset.

## 2.0.1 — Per-Frame Tables, Clean Builds and the Quest 3 Status

- **Recompile every consumer: the layout of `scene::GpuScene` and `scene::RtScene` changes.** They gain
  three private members (the per-frame instance tables below); no public API changes.
- `GpuScene::syncToGpu` and `RtScene::syncFromScene` keep their per-frame instance tables between frames
  instead of allocating them (12 MB for 50 176 instances): median time -35 % for both; the data written is
  bit-identical.
- No warning with GCC and the Android NDK either (vendored headers included as system headers; Vulkan
  structure initialisation; seven flag conditionals fixed).
- The manual and `docs/` describe 2.0's frame, units and dependencies.
- **Known issue — Meta Quest 3 (Adreno 740)**: 13 of the 19 tests crash in the Adreno driver's shader
  compiler, as in 1.0.0, and two F16 convolutions of the neural runtime exceed their tolerance. See
  [`tools/quest3-adreno/`](tools/quest3-adreno/README.md) for the 16 compute shaders involved.

## 2.0.0 — Cyngine Foundation: CySkalyr Maths, Cyngine's Frame and Centimetres

Breaking release: Cyveyl now uses the types, maths, frame and unit shared by every Cyngine library.
Applications and render extensions written for 1.x must be ported; see
[`docs/CyngineFrameMigration.md`](docs/CyngineFrameMigration.md).

- **Dependencies**: CySokl **0.2**, CySkalyr **0.10** and Cyprisme **0.5** (`find_package(Cyveyl)` finds
  them). Static or shared CySkalyr/CySokl, one flavour for both.
- **Types**: every public type is a CySkalyr type written out (`cyskalyr::Vec3`, `cyskalyr::DVec3`,
  `cyskalyr::Mat4`, `cyskalyr::Frustum`...). `cyprisme/math` and `cyveyl/neural/Half.h` are gone (half
  floats: `cyskalyr/extra/Half.h`).
- **Frame and units**: +X forward, +Y right, +Z up, left-handed; 1 unit = 1 cm for every length; view
  space is the camera's own frame (depth is `view.x`); reversed infinite depth in Vulkan's native clip
  space; front faces are clockwise (`FrontFace::Clockwise` is the pipeline default).
- **Photometry** unchanged and documented on every intensity field: candela (point, spot, sphere),
  lux (sun), nits (rect lights, emission).
- **API**: `LightDesc::angularRadius` (sun) split from `radius`; `PlanetaryBodyDesc::radius` and
  `atmosphereHeight` in cm; `Camera::setSectorPosition(SectorCoord, Vec3, f64)`; fog, DoF, SSR, DDGI,
  subsurface, transmission and massive-instancing distances in cm.
- **Formats**: Cyprisme files of format 1.x (metres, +Y up) are refused by Cyprisme 0.5 and by
  `GpuScene::uploadAsset`; pipeline-cache files written by 1.x are ignored (cache format 2).
- **Fixes**: meshlet LOD levels come from the cluster DAG nodes (coarser meshlets were drawn over LOD 0);
  the translucent visibility pass keeps the nearest translucent fragment whatever the drawing order;
  Linux (GCC) and Android builds.
- **Experimental**: `Cyveyl::Neural` inference runtime (milestone N0).

## 1.0.0 — Complete Production Rendering Core & External Extension Architecture

- **External RenderGraph Extension Architecture**: `IRenderExtension` (7 ordered `RenderStage` injection points: `FrameUpload`, `PreCullCompute`, `GeometryOpaque`, `PreRayTrace`, `TransparentAndVolumetric`, `DebugOverlay`, `UiOverlay`), `FrameBlackboard` (Sync2-tracked handles + LWC camera uniforms + TLAS + shared `Device`/`BindlessHeap`/`ShaderSystem`), `Cyveyl_SHADERS_DIR` & `Cyveyl_SLANG_INCLUDE_DIRS` CMake exports, validated by `cyveyl_extension_hook_regression` and standalone external CMake consumer `examples/ExternalExtensionPlugin`.
- **Stereo VR, Reflections, Cinematic Post-Process & Low-Level Performance**:
  - Single-pass Stereo VR (`VK_KHR_multiview` + dynamic `VK_KHR_fragment_shading_rate` VRS via `Renderer::renderStereoFrame`).
  - Hierarchical **Hi-Z Screen-Space Reflections (SSR)** and **GPU Texture Streaming Mip-Feedback** (`MipFeedback.slang` → `TextureManager::processMipFeedbackFrame`, wired via `Renderer::setTextureManager`).
  - **256-bin trimmed log-luminance Histogram Auto-Exposure**, **Volumetric Screen-Space Light Shafts**, **FXAA 3.11 + Chromatic Aberration + Vignette + Film Grain**, and built-in **LDR (`.bmp`/`.ppm`) & Linear HDR (`.hdr`) frame capture**.
  - **Two-Pass Exact Intra-Frame Hi-Z Occlusion Culling** (zero popping), **Multi-Threaded RenderGraph Batch CommandList Recording**, **GPU Crash Breadcrumbs / `VK_NV_device_diagnostic_checkpoints`**.
- **Order-Independent Transparency (WBOIT)**: McGuire & Bavoil (2013) weighted blended OIT with per-attachment `independentBlend` (`BlendMode::WboitRevealage`) across Modes 1 & 2 (`cyveyl_wboit_regression`).
- **Next-Gen RT, Instancing & Built-In Hooks (v0.6)**: 100k+ GPU Indirect Instancing, Paged Virtual Shadow Maps (VSM), Analytical Heitz LTC `AreaRect` Lights, DDGI ray-traced probes, Hardware `VK_KHR_ray_tracing_pipeline` + Hardware SER (`VK_NV_ray_tracing_invocation_reorder`), and concrete `SpatialTemporalUpscalerHook` & `JointBilateralDenoiserHook`.
- **Pipelining, IBL, Clustered Lights & Cinematic Effects (v0.5)**: 3-slot CPU/GPU Frames-in-Flight, HDRI `.hdr` + GPU IBL prefiltering, 3D Clustered Light Culling (16×9×24) + 2×2 Local Spot Shadow Atlas, Projected OBB Decals, physical Depth of Field, Motion Blur, and 3D `.cube` Color Grading LUTs.
- **Runtime Async Streaming, Multi-Queue Overlap & Robustness (v0.4)**: 100% async `cyprisme::AsyncPageLoader` over dedicated Transfer staging ring-buffer (zero `waitIdle()`), RenderGraph AsyncCompute overlap via Timeline Semaphores, disk `VkPipelineCache`, swapchain resize & `VK_ERROR_DEVICE_LOST` handling.
- **Advanced Materials, Hardware CLAS/OMM & Volumetrics (v0.3)**: Hardware `VK_NV_cluster_acceleration_structure`, `VK_EXT_opacity_micromap`, Beer-Lambert refractive glass, SSS, Screen-Space Refraction, 4-Cascade CSM, Froxel Volumetric Fog, and Volumetric Clouds.

## 0.1.0 — Core Architecture & Initial 4-Mode Pipeline (Milestones 0–6)

- Offline vendored Vulkan 1.3/1.4 RHI (`volk`, VMA, Vulkan-Headers), declarative RenderGraph, `Cyprisme::Runtime` Visibility Buffer, unified OpenPBR + Slang Slabs (White Furnace Test `< 1%`), Hybrid & Offline PT, Wavefront RT-PT + ReSTIR DI/GI + SVGF, DAG streaming + GPU skinning/BLAS refit + `10^8 km` LWC Multi-Scale atmosphere, sandbox, examples, and Android ARM64 toolchain.
