#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/graph/GpuProfiler.h"
#include "cyveyl/graph/RenderGraph.h"
#include "cyveyl/renderer/DenoiserHook.h"
#include "cyveyl/renderer/FrameBlackboard.h"
#include "cyveyl/renderer/RenderExtension.h"
#include "cyveyl/renderer/RenderSettings.h"
#include "cyveyl/renderer/ReconstructionHook.h"
#include "cyveyl/renderer/UpscalerHook.h"
#include "cyveyl/renderer/VisibilityBufferPipeline.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/scene/Camera.h"
#include "cyveyl/scene/GpuScene.h"
#include "cyveyl/scene/RtScene.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <array>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cyveyl::scene {
class TextureManager;
} // namespace cyveyl::scene

namespace cyveyl::renderer {

class LightHistory;

struct RendererDesc {
    std::filesystem::path shaderSourceRoot;
    std::filesystem::path precompiledSpvDir;
    u32 shadowMapResolution = 1024u;
    // Upper bound of the X group count of the 1D wavefront dispatches (ray sort and trace), on
    // top of the device's maxComputeWorkGroupCount[0]. 0 = device limit only. Tests lower it to
    // exercise the multi-row dispatch that large resolutions need.
    u32 maxWavefrontDispatchGroupsX = 0u;
};

struct FrameGraphStats {
    u32 totalPasses = 0u;
    u32 asyncComputePasses = 0u;
    u32 submissionCount = 0u;
    u32 crossQueueSyncCount = 0u;
    bool hasAsyncComputeOverlap = false;
    u32 framesInFlightConfigured = 1u;
    u32 framesInFlightActive = 0u;
    // Mode actually rendered (after ray-query / pipeline / TLAS-readiness fallback)
    RenderMode effectiveMode = RenderMode::RasterPure;
    u32 localShadowCasters = 0u;
    bool usedClusteredLights = false;
    bool usedVirtualShadowMaps = false;
    bool usedDdgi = false;
    bool usedHardwareRtPipeline = false;
    bool usedHardwareSer = false;
    bool usedWboit = false;
    bool usedTwoPassHiz = false;
    bool usedSsr = false;
    bool usedMipFeedback = false;
    bool usedHistogramAutoExposure = false;
    bool usedLightShafts = false;
    bool usedFxaaLensFx = false;
    u32 parallelRecordedBatches = 0u;
    u32 lastGpuBreadcrumb = 0u;             // last marker reached on the Graphics queue
    u32 lastGpuBreadcrumbAsyncCompute = 0u; // last marker reached on the AsyncCompute queue
    u32 extensionStageInvocations = 0u;
    u32 massiveInstancedSubmitted = 0u;
    // RasterForward: MSAA samples used by the forward pass (0 when the mode did not run) and the
    // number of 32-light words of each screen tile bitmask
    u32 forwardMsaaSamples = 0u;
    u32 forwardLightWords = 0u;
    // PathTraceRealtime: the frame used ReSTIR PT (RealtimePathTracer::RestirPt) rather than the
    // ReSTIR DI + GI passes
    bool usedRestirPt = false;
};

// Ray-traced techniques whose pipelines are created when they are first needed: by the first
// frame that asks for them (RenderSettings::mode, realtimePathTracer, preferHardwareRtPipeline,
// enableDdgi), or ahead of time by Renderer::prepareTechniques(). Creating them takes from a few
// hundred milliseconds to seconds; a game that never asks for one never pays for it.
enum class RendererTechnique : u32 {
    None = 0u,
    Hybrid = 1u << 0u,               // RenderMode::Hybrid
    OfflinePathTracer = 1u << 1u,    // RenderMode::PathTraceOffline, compute (ray query) tracer
    HardwareRtPathTracer = 1u << 2u, // RenderMode::PathTraceOffline, VK_KHR_ray_tracing_pipeline
    RealtimePathTracer = 1u << 3u,   // RenderMode::PathTraceRealtime, ReSTIR DI + GI
    RestirPt = 1u << 4u,             // RenderMode::PathTraceRealtime, RealtimePathTracer::RestirPt
    Ddgi = 1u << 5u,                 // RenderSettings::enableDdgi
    All = (1u << 6u) - 1u,
};
[[nodiscard]] constexpr RendererTechnique operator|(RendererTechnique a, RendererTechnique b) noexcept {
    return static_cast<RendererTechnique>(static_cast<u32>(a) | static_cast<u32>(b));
}
[[nodiscard]] constexpr RendererTechnique operator&(RendererTechnique a, RendererTechnique b) noexcept {
    return static_cast<RendererTechnique>(static_cast<u32>(a) & static_cast<u32>(b));
}

struct ExtensionStagePriorities {
    std::array<i32, static_cast<usize>(RenderStage::Count)> priorities{};

    ExtensionStagePriorities() noexcept {
        priorities.fill(0);
    }
    explicit ExtensionStagePriorities(i32 uniformPriority) noexcept {
        priorities.fill(uniformPriority);
    }
    ExtensionStagePriorities& set(RenderStage stage, i32 priority) noexcept {
        priorities[static_cast<usize>(stage)] = priority;
        return *this;
    }
};

struct VsmStats {
    u32 requestedPages = 0u;
    u32 allocatedPhysicalPages = 0u;
    u32 emittedDraws = 0u;
    // Beyond the room for draws, 65536 at first: their shadow is missing. The renderer makes room
    // for them in the frame that reads this, up to a million draws.
    u32 droppedDraws = 0u;
};

struct IblEnvironmentSet {
    rhi::TextureHandle irradianceTex{};
    rhi::TextureHandle specularTex{};
    u32 envSampledIndex = kInvalidBindlessIndex;
    u32 irradianceSampledIndex = kInvalidBindlessIndex;
    u32 specularSampledIndex = kInvalidBindlessIndex;
    u32 samplerIndex = kInvalidBindlessIndex;
    u32 specularMipCount = 5u;
    f32 intensity = 1.0f; // unitless scale of the environment map's luminance (nits)

    [[nodiscard]] bool valid() const noexcept {
        return irradianceTex.valid() && specularTex.valid();
    }
};

struct RenderTargetDesc {
    rhi::TextureHandle colorTarget{};
    Extent2D extent{1280u, 720u};
    rhi::Format format = rhi::Format::RGBA8_UNORM;
    rhi::TextureLayout initialLayout = rhi::TextureLayout::Undefined;
    rhi::TextureLayout finalLayout = rhi::TextureLayout::TransferSrc;
};

struct StereoRenderTargetDesc {
    rhi::TextureHandle colorTargetArray{}; // 2-layer Texture2DArray (layer 0 = Left eye, layer 1 = Right eye)
    Extent2D eyeExtent{1280u, 720u};
    rhi::Format format = rhi::Format::RGBA8_UNORM;
    rhi::TextureLayout initialLayout = rhi::TextureLayout::Undefined;
    rhi::TextureLayout finalLayout = rhi::TextureLayout::TransferSrc;
    bool enableFoveatedVrs = false; // Optional dynamic VK_KHR_fragment_shading_rate
    u32 vrsFragmentWidth = 2u;
    u32 vrsFragmentHeight = 2u;
};

class Renderer {
public:
    Renderer();
    // Calls shutdown(). Registered raw-pointer extensions receive onUnregister() there, so they
    // MUST outlive the Renderer or be unregistered first; extensions registered through the
    // std::shared_ptr overload are kept alive by the Renderer itself.
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    // (Re-)initializes the renderer. On failure every partially created resource is released and
    // the Renderer is left uninitialized. Extensions registered before (or across a previous
    // initialize()/shutdown() cycle) are re-registered (onRegister) against the new device.
    [[nodiscard]] Status initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                    const RendererDesc& desc);
    // Path tracers built by the host with its own shader hooks module, without touching Cyveyl's
    // sources: `directory` holds the host's OfflinePathTracer.cs.spv, WavefrontTrace.cs.spv and
    // HardwareRtPathTrace(Ser).rgen.spv (and their .coopvec variants), compiled from Cyveyl's
    // sources with CYVEYL_PATH_HOOKS=1 and CYVEYL_PATH_HOOKS_MODULE=<hooksModule> (the name of
    // the host's module, e.g. "MyPathHooks"; empty when the host overrides
    // cyveyl.hooks.PathHooks by include order). Every other program still comes from
    // RendererDesc::precompiledSpvDir. These are loaded from SPIR-V only (no runtime recompile).
    // Read by the next initialize(); an empty directory (the default) gives Cyveyl's own tracers.
    // Not a field of RendererDesc, which callers fill positionally.
    void setPathTracerSpvDir(std::filesystem::path directory, std::string hooksModule = {}) {
        pathTracerSpvDir_ = std::move(directory);
        pathTracerHooksModule_ = std::move(hooksModule);
    }
    [[nodiscard]] const std::filesystem::path& pathTracerSpvDir() const noexcept {
        return pathTracerSpvDir_;
    }
    // Creates now the pipelines of `techniques` (e.g. during a loading screen) instead of in the
    // first frame that needs them. Blocks while the driver compiles them. A technique the device
    // cannot run, or whose pipelines fail, is left out without error (its mode falls back as
    // before); preparedTechniques() tells which are ready. Every initialize() starts with none.
    [[nodiscard]] Status prepareTechniques(RendererTechnique techniques);
    [[nodiscard]] RendererTechnique preparedTechniques() const noexcept;
    // Releases every GPU resource. Registered extensions receive onUnregister() but stay in the
    // registration list (re-registered by the next initialize()); call unregisterExtension() to
    // drop them for good.
    void shutdown();

    [[nodiscard]] bool isInitialized() const noexcept {
        return device_ != nullptr;
    }

    static constexpr u32 kMaxFramesInFlight = 3u;
    static constexpr u32 kMaxPathTraceSamplesPerFrame = 16u;

    // Renders one complete frame in the active RenderMode into `target` (offscreen texture or
    // swapchain image). Supports 1..3 pipelined Frames-in-Flight via `settings.framesInFlight`.
    // Temporal state (TAA/upscaler/denoiser history, Hi-Z, DDGI, PT accumulation, frame counter,
    // camera previous-frame matrices) is only committed when the frame executed successfully.
    // A zero-sized target (minimized window) returns InvalidArgument before any work or side
    // effect: skip the frame.
    [[nodiscard]] Status renderFrame(scene::GpuScene& scene, scene::Camera& camera,
                                     const RenderTargetDesc& target,
                                     const RenderSettings& settings,
                                     graph::GpuProfiler* profiler = nullptr);

    // Renders a VR stereo pair (Left + Right eyes) in a single VK_KHR_multiview graphics pass
    // (+ optional dynamic VK_KHR_fragment_shading_rate) into a 2-layer Texture2DArray.
    // Supported settings: exposureBias (manual exposure), toneMapper, enableMultiScaleAtmosphere
    // and every extension stage; with RenderMode::RasterForward (Forward+ multiview) also the
    // cascaded and local shadows, the culled light lists and MSAA. NOT supported in stereo
    // (ignored): shadows in the other modes, GTAO, TAA/upscaler/reconstruction hook, bloom,
    // auto-exposure, DoF, motion blur, fog, WBOIT, SSR, ray tracing (no TLAS is exposed).
    // A stereo frame invalidates the temporal histories of renderFrame() (TAA, upscaler,
    // reconstruction, realtime path tracing, Hi-Z): the scene and the frame counter advance.
    [[nodiscard]] Status renderStereoFrame(scene::GpuScene& scene, scene::Camera& leftEye,
                                           scene::Camera& rightEye,
                                           const StereoRenderTargetDesc& target,
                                           const RenderSettings& settings,
                                           graph::GpuProfiler* profiler = nullptr);

    // Waits for all pipelined Frames-in-Flight to finish and releases their transient allocations.
    [[nodiscard]] Status flushInFlightFrames();

    // Returns the number of frames currently executing on the GPU (non-blocking timeline check).
    [[nodiscard]] u32 inFlightFrameCount() const noexcept;

    // GPU-prefilters an equirectangular HDR environment texture into Diffuse Irradiance + 5-mip
    // GGX Specular IBL maps and binds them directly onto `scene` (v0.5).
    [[nodiscard]] Result<IblEnvironmentSet> buildAndBindIblEnvironment(
        scene::GpuScene& scene, u32 envSampledIndex, u32 samplerIndex, f32 intensity = 1.0f,
        f32 rotationRad = 0.0f);
    void destroyIblEnvironment(IblEnvironmentSet& ibl);

    // Invalidates every temporal history (non-blocking: in-flight frames are not drained; the
    // next frame simply starts without history).
    void resetTemporalHistory() noexcept {
        taaHistoryValid_ = false;
        upscalerHistoryValid_ = false;
        reconHistoryValid_ = false;
        ptAccumSampleCount_ = 0u;
        rtPtHistoryValid_ = false;
        rtPtPingPong_ = 0u;
        ddgiHistoryValid_ = false;
        finalNoUiPrevValid_ = false;
        visPipeline_.invalidateHizHistory();
    }

    // Restarts the PathTraceOffline progressive accumulation on the next frame (non-blocking).
    // Use it when the scene changes in a way the automatic detection cannot see (e.g. skinned
    // vertex deformation, texture content updates).
    void requestAccumulationReset() noexcept {
        ptAccumSampleCount_ = 0u;
    }

    // Optional external denoiser hook (e.g. NRD / OIDN); nullptr uses Cyveyl's native SVGF denoiser.
    // Not owned; set it between frames. Changing the hook waits for the frames in flight (they
    // may still run the previous hook's passes), so the previous hook can be destroyed afterwards.
    void setDenoiserHook(DenoiserHook* hook) noexcept;
    [[nodiscard]] DenoiserHook* denoiserHook() const noexcept {
        return denoiserHook_;
    }

    // Optional texture streaming: when set, every renderFrame() feeds the latest COMPLETED
    // frame's GPU mip-feedback readback (enable RenderSettings::enableTextureMipFeedback) to
    // TextureManager::processMipFeedbackFrame() and runs its streaming update. Not owned.
    void setTextureManager(scene::TextureManager* textureManager) noexcept {
        textureManager_ = textureManager;
    }
    [[nodiscard]] scene::TextureManager* textureManager() const noexcept {
        return textureManager_;
    }

    // Optional external upscaler hook (e.g. DLSS-RR / FSR / XeSS); nullptr uses native TAA.
    // Not owned; set it between frames. Changing the hook waits for the frames in flight.
    void setUpscalerHook(UpscalerHook* hook) noexcept;
    [[nodiscard]] UpscalerHook* upscalerHook() const noexcept {
        return upscalerHook_;
    }

    // Optional reconstruction hook (denoising + upscaling in one step, every visibility-buffer
    // mode; cyveyl/renderer/ReconstructionHook.h). When set, it replaces SVGF, the DenoiserHook,
    // native TAA and the UpscalerHook. nullptr restores them. Not owned; set it between frames.
    // Changing the hook waits for the frames in flight.
    void setReconstructionHook(ReconstructionHook* hook) noexcept;
    [[nodiscard]] ReconstructionHook* reconstructionHook() const noexcept {
        return reconstructionHook_;
    }

    // Device address given to the host's path-tracer shader hooks (PathHookContext::hostData of
    // shaders/cyveyl/hooks/PathHooks.slang; docs/NeuralHostIntegration.md): the host's buffers of
    // weights, queries, training records and counters are reached through it. 0 = none. Read
    // only by the programs built with CYVEYL_PATH_HOOKS; set it between frames.
    void setPathHookData(u64 deviceAddress) noexcept {
        pathHookData_ = deviceAddress;
    }
    [[nodiscard]] u64 pathHookData() const noexcept {
        return pathHookData_;
    }
    // True when the path tracers were loaded from their VK_NV_cooperative_vector variant
    // (<name>.coopvec.spv, built with CYVEYL_PATH_HOOKS_COOPVEC; the device enabled the extension).
    // False until a path tracer is loaded: by the first frame that needs it, or prepareTechniques().
    [[nodiscard]] bool pathTracerCoopVec() const noexcept {
        return pathTracerCoopVec_;
    }

    // External render extensions (VFX/Particles, Procedural Terrain, HUD, Cyphys/CyPhonyr Debug
    // Draw, CyFold GPU decompression, CyUI/ImGui). Lower priority executes earlier per RenderStage.
    // Thread-safe. Calls made while a frame is being rendered (from recordPasses() or from
    // another thread, from the entry of renderFrame() / renderStereoFrame() to its return) are
    // queued and applied once that frame has been executed; onRegister() errors of a deferred
    // registration are then reported by the next renderFrame() / renderStereoFrame().
    // onRegister() / onUnregister() may themselves register or unregister other extensions.
    // Raw-pointer overloads: the caller keeps ownership and the object must stay alive until it
    // is unregistered or the Renderer is destroyed.
    [[nodiscard]] Status registerExtension(IRenderExtension* extension, i32 priority = 0);
    [[nodiscard]] Status registerExtension(IRenderExtension* extension,
                                           const ExtensionStagePriorities& stagePriorities);
    // Shared-ownership overloads: the Renderer keeps the extension alive while registered.
    [[nodiscard]] Status registerExtension(std::shared_ptr<IRenderExtension> extension,
                                           i32 priority = 0);
    [[nodiscard]] Status registerExtension(std::shared_ptr<IRenderExtension> extension,
                                           const ExtensionStagePriorities& stagePriorities);
    bool unregisterExtension(IRenderExtension* extension);
    [[nodiscard]] usize extensionCount() const noexcept;

    [[nodiscard]] u32 pathTraceAccumulatedSamples() const noexcept {
        return ptAccumSampleCount_;
    }

    [[nodiscard]] const VisibilityBufferPipeline& visibilityPipeline() const noexcept {
        return visPipeline_;
    }

    // Last single-pixel GPU VisibilityBuffer pick result (valid after renderFrame with enablePick=true).
    [[nodiscard]] const PickResult& lastPickResult() const noexcept {
        return lastPickResult_;
    }

    // Last executed RenderGraph multi-queue scheduling telemetry (v0.4 Async Compute overlap).
    [[nodiscard]] const FrameGraphStats& lastFrameGraphStats() const noexcept {
        return lastFrameGraphStats_;
    }

    // GPU telemetry readbacks (VSM, massive instancing, two-pass culling, texture mip feedback).
    // Each frame copies its GPU counters into a per-frame-slot host buffer at the end of the
    // frame; these accessors return the most recent frame whose GPU work has COMPLETED (never a
    // buffer the GPU may still be writing). Zero/empty when no completed frame produced the data.
    [[nodiscard]] VsmStats readVsmStats() const;
    [[nodiscard]] MassiveInstancingStats readMassiveInstancingStats() const;
    // Clusters drawn and dropped, of the most recent finished frame too
    [[nodiscard]] ClusterCullStats readClusterCullStats() const;
    [[nodiscard]] TwoPassCullStats readTwoPassCullStats() const;
    // Texture Mip-Feedback array (indexed by bindless sampled texture slot; 0xFFFFFFFF = unseen).
    // Pass directly to TextureManager::applyGpuMipFeedback().
    [[nodiscard]] std::vector<u32> readTextureMipFeedback() const;
    // The virtual texture tiles the latest completed frame wanted
    // (RenderSettings::enableVirtualTextureFeedback): CyTexyr feedback words (tile, mip, the
    // feedback slot of VirtualTextureManager), each once, sorted. Empty when no frame with the
    // pass has completed. Pass them to SvtPageTable::addFeedback() of every virtual texture.
    [[nodiscard]] std::vector<u32> readVirtualTextureFeedback() const;

    // Cyngine: reads an RGBA8/BGRA8 LDR texture into memory as RGBA8, four bytes a pixel, top
    // row first, whatever the order of the texture's channels. Waits for the frames in flight.
    // Any other format, or an extent larger than the texture: InvalidArgument.
    [[nodiscard]] Status captureLdrTexture(
        rhi::TextureHandle texture, Extent2D extent, rhi::TextureLayout currentLayout,
        std::vector<u8>& outRgba,
        rhi::TextureLayout restoreLayout = rhi::TextureLayout::Undefined);

    // Captures an RGBA8/BGRA8 LDR texture to disk (`.bmp` 24-bit or `.ppm` P6 binary, zero external deps).
    [[nodiscard]] Status captureLdrTextureToFile(
        rhi::TextureHandle texture, Extent2D extent, rhi::TextureLayout currentLayout,
        const std::filesystem::path& outputPath,
        rhi::TextureLayout restoreLayout = rhi::TextureLayout::Undefined);

    // Captures the progressive linear HDR PathTraceOffline accumulation buffer to Radiance `.hdr` (RGBE).
    [[nodiscard]] Status capturePathTraceHdrToFile(const std::filesystem::path& outputPath);

    [[nodiscard]] const scene::RtScene* rtScene() const noexcept {
        return rtScene_.get();
    }
    [[nodiscard]] scene::RtScene* rtScene() noexcept {
        return rtScene_.get();
    }

private:
    struct FrameContext; // per-frame recording state (defined in Renderer.cpp)

    // --- Shaders, pipelines and per-slot parameter buffers -------------------------------------
    [[nodiscard]] Result<rhi::ShaderHandle> loadStage(
        std::string key, std::string rel, std::string entry, rhi::ShaderStage stage,
        std::string spv, std::vector<std::string> capabilities = {},
        std::vector<std::string> defines = {}, std::vector<std::filesystem::path> includeDirs = {},
        const std::filesystem::path& spvDir = {}, const std::filesystem::path& sourceRoot = {});
    [[nodiscard]] Result<rhi::ShaderHandle> loadPathTracerStage(
        std::string key, std::string rel, std::string entry, rhi::ShaderStage stage,
        std::string spv, std::vector<std::string> capabilities = {},
        std::vector<std::string> defines = {});
    // Pipelines of the ray-traced techniques in `techniques` (RendererTechnique bits) not tried yet.
    void ensureTechniques(u32 techniques);

    // --- Resource management ---------------------------------------------------------------
    [[nodiscard]] Status ensureTaaHistory(Extent2D viewport);
    [[nodiscard]] Status ensureFinalNoUi(Extent2D extent, rhi::Format format);
    void releaseFinalNoUi() noexcept;
    [[nodiscard]] Status ensurePtAccumResources(Extent2D viewport);
    [[nodiscard]] Status ensureRealtimePtResources(Extent2D viewport, bool restirPt);
    [[nodiscard]] Status ensureRestirPtPairing();
    [[nodiscard]] Status ensureTaskDrawArgs(u32 taskCount);
    [[nodiscard]] Status ensureVsmPool();
    [[nodiscard]] Status createVsmDrawBuffers(u32 maxDraws);
    void growVsmDrawBuffers();
    void releaseRealtimePtResources(bool immediate) noexcept;
    void computeCsmCascades(const scene::GpuScene& scene, const scene::Camera& camera,
                            u32 tileResolution, std::array<cyskalyr::Mat4, 4>& outViewProj,
                            cyskalyr::Vec4& outSplits) const noexcept;
    u32 computeLocalShadowMatrices(const scene::GpuScene& scene, const scene::Camera& camera,
                                   std::array<cyskalyr::Mat4, 4>& outViewProj) const noexcept;

    // --- Frame slots / synchronization -------------------------------------------------------
    [[nodiscard]] Status reclaimFrameSlot(u32 slot);
    [[nodiscard]] Status reclaimSlotsForFrame(u32 configuredFif, u32 slot);
    void buildCrossFrameWaits();
    enum class ReadbackKind : u32 { Vsm, MipFeedback, VisTelemetry, VirtualTextureFeedback };
    [[nodiscard]] i32 latestCompletedReadbackSlot(ReadbackKind kind) const noexcept;
    [[nodiscard]] Status processTextureStreaming();

    // --- Frame recording (renderFrame stages) -------------------------------------------------
    [[nodiscard]] Status recordPathTraceOffline(FrameContext& fc);
    [[nodiscard]] Status recordVisibility(FrameContext& fc);
    void recordMipFeedback(FrameContext& fc);
    void recordVirtualTextureFeedback(FrameContext& fc);
    [[nodiscard]] bool ensureVirtualTextureFeedback();
    void recordDdgi(FrameContext& fc);
    [[nodiscard]] Status recordPathTraceRealtime(FrameContext& fc);
    [[nodiscard]] Status recordHybridLighting(FrameContext& fc);
    void addHybridLightingPass(FrameContext& fc, graph::RgTextureHandle outHdr);
    [[nodiscard]] Status recordRasterLighting(FrameContext& fc);
    [[nodiscard]] bool usesVolumetricFog(const RenderSettings& settings) const noexcept;
    // Sky, motion vectors and black surfaces: replaces the opaque lighting that
    // RenderSettings::enableOpaqueLighting turns off
    void addSkyMotionPass(FrameContext& fc, graph::RgTextureHandle opaqueHdr);
    // RenderStage::OpaqueLighting, with `opaqueHdr` as FrameBlackboard::hdrColorTarget
    [[nodiscard]] Status dispatchOpaqueLighting(FrameContext& fc, graph::RgTextureHandle opaqueHdr);
    [[nodiscard]] u32 forwardMsaaSamples(const RenderSettings& settings) const noexcept;
    [[nodiscard]] u32 forwardMsaaSamples(const RenderSettings& settings,
                                         const std::array<rhi::PipelineHandle, 4>& pipelines)
        const noexcept;
    struct ForwardLightLists; // sorted lights, depth bins and tile masks of a Forward+ frame
    ForwardLightLists recordForwardLightLists(FrameContext& fc, Extent2D viewExtent,
                                              u32 viewCount, f32 nearPlane,
                                              rhi::BufferHandle forwardParams);
    void recordStereoForward(FrameContext& fc, Extent2D eyeExtent, bool foveated, u32 vrsWidth,
                             u32 vrsHeight, const cyskalyr::Vec3& rightShift,
                             graph::RgTextureHandle hdrArray, graph::RgTextureHandle depthArray);
    // The pass that chooses the levels of detail (GpuScene::setMeshDetailPixels), if any
    void recordClusterLods(FrameContext& fc, bool finestLevel);
    void recordShadowCasters(FrameContext& fc);
    void recordShadowAtlases(FrameContext& fc, graph::RgTextureHandle& outCsm,
                             graph::RgTextureHandle& outLocal);
    void recordVirtualShadowMaps(FrameContext& fc, graph::RgTextureHandle& outPool,
                                 graph::RgBufferHandle& outPageTable);
    void addWboitPasses(FrameContext& fc, graph::RgTextureHandle opaqueHdr,
                        graph::RgTextureHandle outHdr, const char* accumName,
                        const char* revealName);
    void recordScreenSpaceEffects(FrameContext& fc);
    [[nodiscard]] Status recordTemporalAndPost(FrameContext& fc);
    void createFrameDataImages(FrameContext& fc);
    void recordFrameGuides(FrameContext& fc);
    void recordDepthOfFieldAndMotionBlur(FrameContext& fc, Extent2D extent);
    void recordToneMapAndLens(FrameContext& fc);
    void recordTelemetryReadback(FrameContext& fc);
    [[nodiscard]] Status submitFrame(FrameContext& fc);
    void commitFrame(FrameContext& fc);
    void discardFrame(FrameContext& fc, bool executionAttempted);

    // --- Extensions ----------------------------------------------------------------------------
    struct RegisteredExtension {
        IRenderExtension* extension = nullptr;
        std::shared_ptr<IRenderExtension> owner{}; // non-null for shared_ptr registrations
        ExtensionStagePriorities stagePriorities{};
        u64 registrationOrder = 0ull;
        bool registeredWithContext = false;
        bool recordedThisFrame = false;
    };
    struct PendingExtensionOp {
        bool isRegister = true;
        RegisteredExtension entry{};
    };

    [[nodiscard]] Status registerExtensionImpl(RegisteredExtension entry);
    [[nodiscard]] Status addExtensionLocked(RegisteredExtension entry);
    bool removeExtensionLocked(IRenderExtension* extension);
    [[nodiscard]] Status applyPendingExtensionOps();
    void rebuildExtensionStageOrder();
    void endFrameInProgress();
    [[nodiscard]] ExtensionContext makeExtensionContext() const;
    [[nodiscard]] Status dispatchExtensions(RenderStage stage, graph::RenderGraph& rg,
                                            const FrameBlackboard& blackboard,
                                            u32& invocationCounter);
    void notifyExtensionsFrameEnd(u32 frameSlot, bool committed) noexcept;

    struct InFlightSlot {
        graph::ExecutionReceipt receipt{};
        bool active = false;
    };

    // Host-visible telemetry produced by one frame slot (read only once that frame completed)
    struct FrameReadbackState {
        u64 frameSerial = 0ull;
        u64 graphicsTimeline = 0ull;
        u64 computeTimeline = 0ull;
        bool vsm = false;
        bool mipFeedback = false;
        bool visTelemetry = false;
        bool virtualTextureFeedback = false;
    };

    // Inputs that, when changed, restart the PathTraceOffline progressive accumulation
    struct PtAccumKey {
        cyskalyr::Mat4 viewProj{};
        cyskalyr::DVec3 cameraPos{0.0, 0.0, 0.0};
        u64 sceneVersion = 0ull;   // GpuScene::contentVersion()
        u64 rtSceneVersion = 0ull; // RtScene::contentVersion()
        u32 maxBounces = 0u;
        u32 flags = 0u;
        f32 cloudCoverage = 0.0f;
        Extent2D extent{0u, 0u};
        bool useHwRt = false;
        bool valid = false;
    };

    rhi::Device* device_ = nullptr;
    shader::ShaderSystem* shaderSys_ = nullptr;
    std::filesystem::path pathTracerSpvDir_; // setPathTracerSpvDir()
    std::string pathTracerHooksModule_;
    // Recycles RenderGraph transient textures/buffers/memory blocks across frames (GPU-safe)
    std::unique_ptr<graph::TransientResourcePool> transientPool_;
    std::filesystem::path shaderSourceRoot_;
    std::filesystem::path precompiledSpvDir_;

    mutable std::recursive_mutex extensionsMutex_;
    std::vector<RegisteredExtension> extensions_;
    std::array<std::vector<u32>, static_cast<usize>(RenderStage::Count)> extensionStageOrder_{};
    std::vector<PendingExtensionOp> pendingExtensionOps_;
    Status deferredExtensionError_ = Status::ok();
    // True from the entry of renderFrame() / renderStereoFrame() to their return (set and
    // cleared under extensionsMutex_): extension (un)registrations are queued meanwhile.
    bool frameInProgress_ = false;
    u64 nextExtensionOrder_ = 1ull;

    VisibilityBufferPipeline visPipeline_{};
    std::unique_ptr<scene::RtScene> rtScene_;
    std::unique_ptr<LightHistory> lightHistory_; // lights of the ReSTIR reservoirs (private header)
    DenoiserHook* denoiserHook_ = nullptr;
    // DenoiserHook that ran in the last committed frame (nullptr: none): its history is only
    // continuous when the same hook runs again on the very next frame.
    DenoiserHook* denoiserHistoryHook_ = nullptr;
    UpscalerHook* upscalerHook_ = nullptr;
    ReconstructionHook* reconstructionHook_ = nullptr;
    // The last frame synchronized RtScene (ray-traced mode or DDGI): its TLAS is current
    bool tlasSyncedLastFrame_ = false;
    u32 maxWavefrontDispatchGroupsX_ = 0u;
    u64 pathHookData_ = 0ull;
    bool pathTracerCoopVec_ = false;

    rhi::PipelineHandle shadowPipeline_{};
    rhi::PipelineHandle shadowTestedPipeline_{}; // optional: materials cut by their texture
    rhi::PipelineHandle clusterLodPipeline_{}; // GpuScene::setMeshDetailPixels
    rhi::PipelineHandle shadowCullPipeline_{};   // optional: lists of clusters per shadow map
    rhi::PipelineHandle massiveShadowPipeline_{}; // optional: shadows of the massive batches
    rhi::PipelineHandle gtaoPipeline_{};
    rhi::PipelineHandle resolvePipeline_{};
    rhi::PipelineHandle ssRefractionPipeline_{};
    rhi::PipelineHandle wboitAccumPipeline_{};
    rhi::PipelineHandle wboitCompositePipeline_{};
    rhi::PipelineHandle hizSsrPipeline_{};
    rhi::PipelineHandle mipFeedbackPipeline_{};
    rhi::PipelineHandle stereoMultiviewPipeline_{};
    rhi::PipelineHandle stereoToneMapPipeline_{};
    rhi::PipelineHandle autoExposureHistPipeline_{};
    rhi::PipelineHandle autoExposureReducePipeline_{};
    rhi::PipelineHandle lightShaftsPipeline_{};
    rhi::PipelineHandle fxaaLensPipeline_{};
    rhi::PipelineHandle volumetricInjectPipeline_{};
    rhi::PipelineHandle volumetricAccumPipeline_{};
    rhi::PipelineHandle volumetricCompositePipeline_{};
    rhi::PipelineHandle iblIrradiancePipeline_{};
    rhi::PipelineHandle iblSpecularPipeline_{};
    rhi::PipelineHandle clusterLightCullPipeline_{};
    // Forward+ (RasterForward): light sort, depth bins, tile bitmasks, motion vectors, and the
    // opaque / sky graphics pipelines per MSAA sample count (index log2(samples): 1, 2, 4, 8)
    rhi::PipelineHandle forwardSortPipeline_{};
    rhi::PipelineHandle forwardBinsPipeline_{};
    rhi::PipelineHandle forwardTilesPipeline_{};
    rhi::PipelineHandle visMotionPipeline_{};
    rhi::PipelineHandle skyMotionPipeline_{}; // optional: missing, opaque lighting always runs
    bool warnedNoSkyMotion_ = false;
    std::array<rhi::PipelineHandle, 4> forwardOpaquePipelines_{};
    std::array<rhi::PipelineHandle, 4> forwardSkyPipelines_{};
    // Stereo Forward+ (renderStereoFrame with RasterForward, VK_KHR_multiview): per-eye tile
    // culling and the multiview opaque / sky pipelines per MSAA sample count
    rhi::PipelineHandle forwardStereoTilesPipeline_{};
    std::array<rhi::PipelineHandle, 4> forwardStereoOpaquePipelines_{};
    std::array<rhi::PipelineHandle, 4> forwardStereoSkyPipelines_{};
    rhi::PipelineHandle dofPipeline_{};
    rhi::PipelineHandle motionBlurPipeline_{};
    rhi::PipelineHandle hybridPipeline_{};
    rhi::PipelineHandle offlinePtPipeline_{};
    rhi::PipelineHandle hwRtPathTracePipeline_{};
    bool hwRtPipelineUsesSer_ = false;
    rhi::PipelineHandle vsmMarkPipeline_{};
    rhi::PipelineHandle vsmAllocPipeline_{};
    rhi::PipelineHandle vsmBuildDrawsPipeline_{};
    rhi::PipelineHandle vsmShadowGfxPipeline_{};
    rhi::PipelineHandle ddgiTracePipeline_{};
    rhi::PipelineHandle ddgiIrrPipeline_{};
    rhi::PipelineHandle ddgiVisPipeline_{};
    rhi::PipelineHandle wfPrimaryPipeline_{};
    rhi::PipelineHandle wfBucketPrefixPipeline_{};
    rhi::PipelineHandle wfBucketScatterPipeline_{};
    rhi::PipelineHandle restirDiInitialPipeline_{};
    rhi::PipelineHandle restirSelectNeighboursPipeline_{};
    rhi::PipelineHandle restirDiReusePipeline_{};
    rhi::PipelineHandle wfTracePipeline_{};
    rhi::PipelineHandle restirGiReusePipeline_{};
    rhi::PipelineHandle restirGiDuplicationPipeline_{};
    rhi::PipelineHandle restirPtInitialPipeline_{};
    rhi::PipelineHandle restirPtShiftPipeline_{};
    rhi::PipelineHandle restirPtResamplePipeline_{};
    rhi::PipelineHandle svgfTemporalPipeline_{};
    rhi::PipelineHandle svgfAtrousPipeline_{};
    rhi::PipelineHandle taaPipeline_{};
    rhi::PipelineHandle frameGuidesPipeline_{};
    rhi::PipelineHandle autoExposurePipeline_{};
    rhi::PipelineHandle bloomPipeline_{};
    rhi::PipelineHandle toneMapPipeline_{};

    rhi::SamplerHandle linearSampler_{};
    u32 techniquesTried_ = 0u; // ensureTechniques(): RendererTechnique bits already attempted
    // Per-frame-slot parameter buffers (safe for up to 3 Frames-in-Flight without CPU/GPU stalls)
    using SlotBuffers = std::array<rhi::BufferHandle, kMaxFramesInFlight>;
    void destroyRing(SlotBuffers& ring);
    [[nodiscard]] Status createRingParamBuf(u64 sz, const char* name, SlotBuffers& ring);
    void disableFeature(const char* feature, const Status& why,
                        std::initializer_list<rhi::PipelineHandle*> pipelines,
                        std::initializer_list<SlotBuffers*> rings);
    SlotBuffers resolveParamsBuf_{};
    SlotBuffers ssRefractionParamsBuf_{};
    SlotBuffers wboitParamsBuf_{};
    SlotBuffers ssrParamsBuf_{};
    SlotBuffers mipFeedbackParamsBuf_{};
    SlotBuffers stereoParamsBuf_{};
    SlotBuffers stereoCamerasBuf_{};
    SlotBuffers volumetricFogParamsBuf_{};
    SlotBuffers clusterLightParamsBuf_{};
    SlotBuffers forwardParamsBuf_{};
    SlotBuffers dofParamsBuf_{};
    SlotBuffers hybridParamsBuf_{};
    SlotBuffers ptParamsBuf_{}; // kMaxPathTraceSamplesPerFrame entries per slot
    SlotBuffers wfPrimaryParamsBuf_{};
    SlotBuffers wfSortParamsBuf_{};
    SlotBuffers restirDiParamsBuf_{};
    SlotBuffers wfTraceParamsBuf_{};
    SlotBuffers restirGiParamsBuf_{};
    SlotBuffers restirPtParamsBuf_{};
    SlotBuffers vsmParamsBuf_{};
    SlotBuffers shadowParamsBuf_{};
    SlotBuffers ddgiParamsBuf_{};
    // Per-slot GPU buffers rewritten every frame (clustered light grid)
    SlotBuffers clusterLightGridBuf_{};
    SlotBuffers clusterLightIndicesBuf_{};
    // GPU-local telemetry targets + per-slot host readback copies
    rhi::BufferHandle mipFeedbackOutBuf_{};
    SlotBuffers mipFeedbackReadbackBuf_{};
    // Virtual texture feedback, created with its first frame.
    rhi::PipelineHandle vtFeedbackPipeline_{};
    SlotBuffers vtFeedbackParamsBuf_{};
    rhi::BufferHandle vtFeedbackOutBuf_{};
    SlotBuffers vtFeedbackReadbackBuf_{};
    bool vtFeedbackUnavailable_ = false;
    rhi::BufferHandle vsmStatsBuf_{};
    SlotBuffers vsmStatsReadbackBuf_{};
    std::array<FrameReadbackState, kMaxFramesInFlight> readbackState_{};
    scene::TextureManager* textureManager_ = nullptr;
    std::vector<u32> mipFeedbackScratch_;
    u64 lastConsumedMipFeedbackSerial_ = 0ull;
    u64 frameSerial_ = 0ull;

    rhi::BufferHandle autoExposureHistBuf_{};
    rhi::BufferHandle vsmPageRequestsBuf_{};
    rhi::BufferHandle vsmPageTableBuf_{};
    rhi::BufferHandle vsmActivePagesBuf_{};
    rhi::BufferHandle vsmDrawItemsBuf_{};
    rhi::BufferHandle vsmDrawArgsBuf_{};
    u32 vsmMaxDraws_ = 0u; // of the two buffers above
    bool vsmOverflowLogged_ = false;
    rhi::BufferHandle vsmDrawCountBuf_{};
    rhi::TextureHandle vsmPhysicalPoolTex_{}; // persistent 2048^2 physical page pool
    rhi::BufferHandle ddgiRayBuf_{};
    rhi::TextureHandle ddgiIrradianceTex_{};
    rhi::TextureHandle ddgiVisibilityTex_{};
    bool ddgiHistoryValid_ = false;
    f32 historyLuminanceUnit_ = 1.0f; // GpuScene::luminanceUnit() of the histories
    // Volume (world origin xyz, probe spacing) the probe atlases were last updated for: the
    // probes of a moved or rescaled volume are restarted
    std::array<f32, 4> ddgiHistoryVolume_{};
    rhi::BufferHandle exposureBuf_{};
    // Immutable draw(124*3, 1, 0, i) argument array for per-cluster indirect draws (stereo)
    rhi::BufferHandle taskDrawArgsBuf_{};
    u32 taskDrawArgsCapacity_ = 0u;

    std::array<InFlightSlot, kMaxFramesInFlight> inFlightSlots_{};
    u64 lastSubmittedGraphicsTimeline_ = 0ull;
    u64 lastSubmittedComputeTimeline_ = 0ull;
    std::vector<rhi::TimelineWait> crossFrameWaits_; // reused every frame

    // Wavefront + ReSTIR DI/GI + SVGF persistent resources (resized on viewport change).
    // Not duplicated per frame slot (pixel-sized: about 456 bytes per pixel of buffers plus 80
    // bytes per pixel of SVGF history textures with ReSTIR DI/GI, i.e. more than 1 GB at 1080p):
    // inter-frame hazards are prevented by the cross-frame timeline waits applied to both queues.
    rhi::BufferHandle wfSurfacesBuf_{};
    rhi::BufferHandle wfRayQueueBuf_{};
    rhi::BufferHandle wfSortedRayQueueBuf_{};
    rhi::BufferHandle wfQueueCounterBuf_{};
    rhi::BufferHandle wfBucketCountsBuf_{};
    rhi::BufferHandle wfBucketOffsetsBuf_{};
    rhi::BufferHandle restirDiCurBuf_{};
    rhi::BufferHandle restirDiHistoryBuf_[2]{};
    rhi::BufferHandle restirGiCurBuf_{};
    rhi::BufferHandle restirGiHistoryBuf_[2]{};
    // Per-pixel identity of the stored GI sample, and the duplication score computed from it
    // (read by the next frame's temporal reuse to lower its confidence cap).
    rhi::BufferHandle restirGiSampleHashBuf_{};
    rhi::BufferHandle restirGiDuplicationBuf_{};
    // Spatial reuse neighbours chosen once per pixel and frame for both DI and GI (uint4)
    rhi::BufferHandle restirSpatialNeighboursBuf_{};
    rhi::TextureHandle svgfColorHistory_[2]{};
    rhi::TextureHandle svgfMomentsHistory_[2]{};
    rhi::TextureHandle svgfNormalDepthHistory_[2]{};
    // ReSTIR PT (RealtimePathTracer::RestirPt): primary vertices (current / previous frame),
    // temporal reuse output, stored history and the 3 shifted contributions of the paired
    // spatial reuse pre-pass. Allocated instead of the wavefront queues and DI/GI reservoirs.
    rhi::BufferHandle ptVertexBuf_[2]{};
    rhi::BufferHandle ptTemporalBuf_{};
    rhi::BufferHandle ptHistoryBuf_{};
    rhi::BufferHandle ptShiftBuf_{};
    // Immutable pairing textures (paired spatial reuse), generated once on first use
    rhi::BufferHandle ptPairingBuf_{};
    std::array<u32, 3> ptPairingSize_{};
    std::array<u32, 3> ptPairingBase_{};
    bool rtPtUsesRestirPt_ = false; // technique the realtime PT resources were allocated for
    Extent2D rtPtExtent_{0u, 0u};
    bool rtPtHistoryValid_ = false;   // normal/depth + ReSTIR reservoir history of prev slot
    // RtScene::instanceIndexVersion() the ReSTIR PT reservoir history was written with
    u64 restirPtInstanceIndexVersion_ = 0ull;
    bool svgfHistoryValid_ = false;   // SVGF color/moments history of prev slot
    u32 rtPtPingPong_ = 0u;

    rhi::TextureHandle taaHistoryTex_{};
    // FrameDataMask::FinalWithoutUi: two persistent display-resolution images (this frame's and
    // the previous frame's final image before UiOverlay); only while the mask asks for them.
    rhi::TextureHandle finalNoUiTex_[2]{};
    Extent2D finalNoUiExtent_{0u, 0u};
    rhi::Format finalNoUiFormat_ = rhi::Format::Undefined;
    u32 finalNoUiCur_ = 0u;        // index written by the next frame
    bool finalNoUiPrevValid_ = false; // finalNoUiTex_[finalNoUiCur_ ^ 1] holds the last frame's
    rhi::PipelineHandle copyTexturePipeline_{};
    Extent2D taaHistoryExtent_{0u, 0u};
    bool taaHistoryValid_ = false;
    RenderMode taaHistoryMode_ = RenderMode::RasterPure;
    bool upscalerHistoryValid_ = false;
    UpscalerHook* upscalerHistoryHook_ = nullptr;
    Extent2D upscalerHistoryRenderExtent_{0u, 0u};
    Extent2D upscalerHistoryDisplayExtent_{0u, 0u};
    RenderMode upscalerHistoryMode_ = RenderMode::RasterPure;
    bool reconHistoryValid_ = false;
    ReconstructionHook* reconHistoryHook_ = nullptr;
    Extent2D reconHistoryRenderExtent_{0u, 0u};
    Extent2D reconHistoryDisplayExtent_{0u, 0u};
    RenderMode reconHistoryMode_ = RenderMode::RasterPure;

    rhi::TextureHandle ptAccumTex_{};
    Extent2D ptAccumExtent_{0u, 0u};
    u32 ptAccumSampleCount_ = 0u;
    PtAccumKey ptAccumKey_{};

    u32 shadowMapResolution_ = 1024u;
    u32 frameCounter_ = 0u;
    PickResult lastPickResult_{};
    FrameGraphStats lastFrameGraphStats_{};
};

} // namespace cyveyl::renderer
