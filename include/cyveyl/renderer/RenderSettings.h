#pragma once

#include "cyveyl/core/Types.h"
#include "cyveyl/debug/DebugViews.h"

namespace cyveyl::renderer {

enum class RenderMode : u32 {
    RasterPure = 0u,
    Hybrid = 1u,
    PathTraceRealtime = 2u,
    PathTraceOffline = 3u,
    // Forward+ raster: the visibility pass serves as depth prepass and culling, lights are culled
    // into depth bins and screen tile bitmasks, and the opaque geometry is shaded while it is
    // rasterized (optionally with MSAA). Same lighting model and features as RasterPure.
    RasterForward = 4u,
};

// Light transport technique of RenderMode::PathTraceRealtime.
enum class RealtimePathTracer : u32 {
    // Separate ReSTIR DI (direct light) and ReSTIR GI (one-bounce reconnection) passes.
    RestirDiGi = 0u,
    // ReSTIR PT Enhanced (Lin, Kettunen, Wyman 2026): whole paths (direct and indirect light in
    // one reservoir) reused with the hybrid shift, paired spatial reuse, footprint-based
    // reconnection, duplication maps, vector-valued weights and dual motion vectors.
    RestirPt = 1u,
};

enum class ToneMapOperator : u32 {
    AgX = 0u,
    ACES = 1u,
    None = 2u,
};

// Frame data produced for the host (cyveyl/renderer/FrameData.h). The renderer produces the union
// of RenderSettings::frameData and ReconstructionHook::requiredFrameData().
enum class FrameDataMask : u32 {
    None = 0u,
    Guides = 1u << 0,          // albedos, normal / roughness, material, position, view depth, emission
    DiffuseSpecular = 1u << 1, // demodulated diffuse and specular radiance (implies Guides)
    ReactiveMask = 1u << 2,    // reactive mask written by the TransparentAndVolumetric extensions
    FinalWithoutUi = 1u << 3,  // this frame's and the previous frame's final image before UiOverlay
};

[[nodiscard]] constexpr FrameDataMask operator|(FrameDataMask a, FrameDataMask b) noexcept {
    return static_cast<FrameDataMask>(static_cast<u32>(a) | static_cast<u32>(b));
}
[[nodiscard]] constexpr FrameDataMask operator&(FrameDataMask a, FrameDataMask b) noexcept {
    return static_cast<FrameDataMask>(static_cast<u32>(a) & static_cast<u32>(b));
}
[[nodiscard]] constexpr bool hasAny(FrameDataMask mask, FrameDataMask bits) noexcept {
    return (static_cast<u32>(mask) & static_cast<u32>(bits)) != 0u;
}

struct RenderSettings {
    RenderMode mode = RenderMode::RasterPure;
    debug::DebugViewMode debugView = debug::DebugViewMode::None;
    ToneMapOperator toneMapper = ToneMapOperator::AgX;

    // Geometry / Visibility Buffer options
    bool enableFrustumCull = true;
    // Only correct when every mesh is closed: back faces are rasterized (CullMode::None), so an
    // open or single-walled mesh seen from behind would lose whole meshlets. Off by default.
    bool enableNormalConeCull = false;
    bool enableHizOcclusionCull = true;
    bool preferMeshShaders = true;

    // Raster modes and Hybrid. false: the opaque surfaces are left black for an extension to light
    // (RenderStage::OpaqueLighting). The sky, the motion vectors and the depth are still written,
    // transparency, fog and post-processing still run. The passes only the opaque lighting needs
    // are not recorded: resolve / Forward+ / Hybrid lighting, GTAO, light lists, local shadows,
    // and the sun's shadow maps unless the volumetric fog reads them. enableDdgi keeps its cost.
    // enableSsr then adds its reflections on top of the extension's image: leave it off when the
    // extension computes its own. The WorldNormal, Albedo and RoughnessMetallic debug views come
    // from the opaque lighting. Ignored by the path-traced modes, by stereo frames, and when
    // VisibilitySkyMotion.cs.spv is missing.
    bool enableOpaqueLighting = true;
    // Synchronizes the ray tracing scene in the raster modes too (ray query required), for the
    // extensions: FrameBlackboard::tlasHandle and rtScene. Hybrid, the path-traced modes and
    // enableDdgi do it already.
    bool enableRayScene = false;

    // Pure Raster / Post-Process options
    bool enableShadows = true;
    bool enableGtao = true;
    bool enableTaa = true;
    bool enableBloom = true;
    bool enableAutoExposure = true;
    f32 exposureBias = 0.0f;
    // Bounds of the auto-exposure, before exposureBias: what the image is multiplied by. A scene
    // with a mean of 0.18 has an exposure of 1. A scene that goes from the sun to a cellar needs
    // more than the default range: see GpuScene::setLuminanceUnit for the unit of the images.
    f32 autoExposureMin = 0.1f;
    f32 autoExposureMax = 16.0f;
    f32 bloomThreshold = 1.2f;
    f32 bloomIntensity = 0.15f;

    // Hybrid & Path Tracing options (Jalons 3 & 4)
    u32 maxBounces = 4u;
    // PathTraceOffline only: progressive samples traced (and accumulated) per renderFrame call,
    // clamped to [1, 16]. pathTraceAccumulatedSamples() advances by this amount per frame.
    u32 samplesPerPixel = 1u;
    bool enableRestirDi = true;
    bool enableRestirGi = true;
    // PathTraceRealtime technique; falls back to RestirDiGi when the ReSTIR PT shaders are missing.
    RealtimePathTracer realtimePathTracer = RealtimePathTracer::RestirDiGi;
    // ReSTIR PT reuse (RestirPt only): temporal and paired spatial resampling. With both off, the
    // output is the unbiased initial path tree estimate (1 path per pixel).
    bool enableRestirPtTemporal = true;
    bool enableRestirPtSpatial = true;
    // ReSTIR PT: light candidates resampled for NEE at the primary vertex (K / i^2 at vertex i,
    // at least 1), clamped to [1, 64].
    u32 restirPtNeeCandidates = 16u;
    // ReSTIR PT: per-channel bound of the path-traced radiance of a pixel (firefly guard, biased);
    // 0 disables it. Directly visible emission, sky and lights are never clamped.
    // The other ray-traced modes have the same bound, fixed at 64.
    f32 restirPtFireflyClamp = 64.0f;
    // ReSTIR PT: caps the temporal confidence of paths duplicated across neighbouring pixels
    // (duplication map, ReSTIR PT Enhanced Section 5) to limit correlation artifacts. The cap
    // depends on the reused path itself, which biases the pairwise MIS slightly (about +1% of
    // brightness in long static sequences); false gives the unbiased estimator.
    bool restirPtDuplicationCap = true;
    bool enableSvgf = true;
    // Forces a PathTraceOffline / temporal history reset this frame (non-blocking). The offline
    // accumulation also resets automatically on camera, scene, bounce count, HW-RT/compute path,
    // mode or resolution changes.
    bool resetAccumulation = false;

    // Multi-Scale LWC atmosphere (Jalon 5)
    bool enableMultiScaleAtmosphere = false;

    // Advanced materials, CSM & Volumetrics (v0.3)
    bool enableScreenSpaceRefraction = true;
    bool enableVolumetricFog = false;
    f32 fogDensity = 0.00025f;     // extinction per centimetre (0.025 per metre)
    f32 fogHeightFalloff = 0.0015f; // per centimetre of height (0.15 per metre)
    f32 fogAnisotropy = 0.65f;
    f32 fogBaseHeight = 0.0f; // World-space height (Z, centimetres) where the height fog density peaks
    bool enableVolumetricClouds = false;
    f32 cloudCoverage = 0.55f;

    // Optional single-pixel GPU VisibilityBuffer picking request (results read via Renderer::lastPickResult()).
    // renderFrame() then waits for the GPU, whatever framesInFlight: the answer is that of the frame.
    bool enablePick = false;
    u32 pickPixelX = 0u; // pixel of the rendered image: scale it too when renderScale < 1
    u32 pickPixelY = 0u;

    // Runtime Async Compute overlap across Graphics & dedicated AsyncCompute queues (v0.4)
    bool enableAsyncCompute = true;

    // CPU/GPU Pipelining: 1 = synchronous per frame (default/readback-safe), 2..3 = Frames-in-Flight (v0.5)
    u32 framesInFlight = 1u;

    // Clustered Light Culling & Local Light Shadows (v0.5)
    bool enableClusteredLights = true;
    bool enableLocalShadows = true;
    // Shadows of the massive instance batches in the raster modes: in this many of the four
    // cascades (or clipmaps of the virtual shadow map), from the finest, and in the maps of the
    // local lights. 0: they cast none.
    u32 massiveShadowCascades = 2u;

    // Forward+ (RenderMode::RasterForward): MSAA samples of the forward pass (1, 2, 4 or 8,
    // lowered to the highest count of DeviceCapabilities::msaaSampleCounts). 1 shades each visible triangle once per
    // pixel against the prepass; above 1 the pass keeps its own multisampled depth.
    u32 forwardMsaaSamples = 1u;

    // Cinematic Post-Processing: Depth of Field, Motion Blur & 3D Color Grading LUT (v0.5)
    bool enableDepthOfField = false;
#if defined(CYVEYL_ENABLE_CYNDOF)
    // Borrowed device address of the validated 8-32-32-3 FP32 model. Zero keeps native DOF.
    u64 cyndofWeights = 0;
#endif
    f32 dofFocusDistance = 400.0f; // centimetres
    f32 dofApertureFStop = 2.8f;
    f32 dofFocalLengthMm = 50.0f;
    f32 dofMaxBlurPixels = 12.0f;

    bool enableMotionBlur = false;
    f32 motionBlurStrength = 1.0f;
    f32 motionBlurMaxPixels = 24.0f;

    u32 colorGradingLutIndex = 0xFFFFFFFFu; // Bindless 2D strip (N*N x N) representing N^3 3D LUT
    u32 colorGradingLutSize = 16u;
    f32 colorGradingLutStrength = 1.0f;

    // Virtual Shadow Maps (VSM), DDGI Probes, Hardware RT+SER & Sub-Native Upscaling (v0.6)
    bool enableVirtualShadowMaps = false; // Paged 8x8x4 VSM replacing CSM 4-cascade in Mode 1
    bool enableDdgi = false;              // Dynamic Diffuse GI ray-traced probe grid (Modes 1 & 2)
    // Lower corner of the 8 x 8 x 4 probe grid (X forward, Y right, Z up), centimetres.
    f32 ddgiOriginX = -700.0f;
    f32 ddgiOriginY = -700.0f;
    f32 ddgiOriginZ = 25.0f;
    f32 ddgiProbeSpacing = 200.0f;
    f32 ddgiIntensity = 1.0f;
    f32 ddgiHysteresis = 0.88f;

    bool preferHardwareRtPipeline = true; // VK_KHR_ray_tracing_pipeline in PathTraceOffline
    bool enableHardwareSer = true;        // VK_NV_ray_tracing_invocation_reorder inside RT pipeline
    // 0.35..1.0 internal render resolution, applied when an UpscalerHook or a ReconstructionHook
    // is set (not in PathTraceOffline). It may change from frame to frame (dynamic resolution).
    f32 renderScale = 1.0f;
    // Frame data images and parameters exposed in FrameBlackboard (cyveyl/renderer/FrameData.h)
    FrameDataMask frameData = FrameDataMask::None;

    // Order-Independent Transparency: McGuire & Bavoil (2013) WBOIT (Modes 1 & 2)
    bool enableWboit = false;             // Multi-layer order-independent transparency (supersedes SSR)
    f32 wboitDepthWeightScale = 1.0f;     // Depth-weight falloff multiplier for WBOIT accumulation

    // Frame time in seconds: passed to external RenderExtensions via
    // FrameBlackboard::cameraUniforms.deltaTime, and drives the auto-exposure adaptation
    // (frame-rate independent; 0 freezes the exposure).
    f32 deltaTime = 1.0f / 60.0f;

    // v0.7 AAA Production Features: Two-Pass Hi-Z, Hi-Z SSR, GPU Mip-Feedback, Histogram AE,
    // Light Shafts, FXAA + Lens FX, and Multi-Threaded CommandList Recording
    bool enableTwoPassHizCulling = false; // Exact intra-frame 2-pass Hi-Z occlusion culling (zero popping)

    bool enableSsr = false;               // Mode 1 Hierarchical Hi-Z Screen-Space Reflections
    f32 ssrIntensity = 0.85f;
    f32 ssrMaxRoughness = 0.45f;
    f32 ssrMaxDistance = 2400.0f; // centimetres
    f32 ssrThickness = 35.0f;     // centimetres

    bool enableTextureMipFeedback = false; // GPU visibility-driven texture mip feedback pass
    // Virtual texture feedback pass (the tiles the visible surfaces want,
    // Renderer::readVirtualTextureFeedback). Needs the visibility buffer: raster (visibility),
    // hybrid and real-time path tracing modes; Forward+ and PathTraceOffline give none.
    bool enableVirtualTextureFeedback = false;

    bool enableHistogramAutoExposure = true; // 256-bin log-luminance trimmed histogram AE (when enableAutoExposure=true)

    bool enableLightShafts = false;       // Screen-space volumetric sun god rays
    f32 lightShaftIntensity = 0.45f;
    f32 lightShaftDecay = 0.94f;
    f32 lightShaftDensity = 0.85f;

    bool enableFxaa = false;              // Morphological FXAA 3.11 (when TAA disabled or extra smoothing)
    f32 chromaticAberration = 0.0f;       // Radial chromatic aberration strength (0 = off)
    f32 vignetteIntensity = 0.0f;         // Optical vignette strength (0 = off)
    f32 filmGrainIntensity = 0.0f;        // Temporal film grain strength (0 = off)

    bool enableParallelCommandRecording = false; // Multi-threaded RenderGraph batch CommandList recording
};

} // namespace cyveyl::renderer
