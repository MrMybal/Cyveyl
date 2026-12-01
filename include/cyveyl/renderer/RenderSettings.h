#pragma once

#include "cyveyl/core/Types.h"
#include "cyveyl/debug/DebugViews.h"

namespace cyveyl::renderer {

enum class RenderMode : u32 {
    RasterPure = 0u,
    Hybrid = 1u,
    PathTraceRealtime = 2u,
    PathTraceOffline = 3u,
};

enum class ToneMapOperator : u32 {
    AgX = 0u,
    ACES = 1u,
    None = 2u,
};

struct RenderSettings {
    RenderMode mode = RenderMode::RasterPure;
    debug::DebugViewMode debugView = debug::DebugViewMode::None;
    ToneMapOperator toneMapper = ToneMapOperator::AgX;

    // Geometry / Visibility Buffer options
    bool enableFrustumCull = true;
    bool enableNormalConeCull = true;
    bool enableHizOcclusionCull = true;
    bool preferMeshShaders = true;

    // Pure Raster / Post-Process options
    bool enableShadows = true;
    bool enableGtao = true;
    bool enableTaa = true;
    bool enableBloom = true;
    bool enableAutoExposure = true;
    f32 exposureBias = 0.0f;
    f32 bloomThreshold = 1.2f;
    f32 bloomIntensity = 0.15f;

    // Hybrid & Path Tracing options (Jalons 3 & 4)
    u32 maxBounces = 4u;
    // PathTraceOffline only: progressive samples traced (and accumulated) per renderFrame call,
    // clamped to [1, 16]. pathTraceAccumulatedSamples() advances by this amount per frame.
    u32 samplesPerPixel = 1u;
    bool enableRestirDi = true;
    bool enableRestirGi = true;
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

    // Optional single-pixel GPU VisibilityBuffer picking request (results read via Renderer::lastPickResult())
    bool enablePick = false;
    u32 pickPixelX = 0u;
    u32 pickPixelY = 0u;

    // Runtime Async Compute overlap across Graphics & dedicated AsyncCompute queues (v0.4)
    bool enableAsyncCompute = true;

    // CPU/GPU Pipelining: 1 = synchronous per frame (default/readback-safe), 2..3 = Frames-in-Flight (v0.5)
    u32 framesInFlight = 1u;

    // Clustered Light Culling & Local Light Shadows (v0.5)
    bool enableClusteredLights = true;
    bool enableLocalShadows = true;

    // Cinematic Post-Processing: Depth of Field, Motion Blur & 3D Color Grading LUT (v0.5)
    bool enableDepthOfField = false;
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
    f32 renderScale = 1.0f;               // 0.35..1.0 internal render resolution (with UpscalerHook)

    // Order-Independent Transparency: McGuire & Bavoil (2013) WBOIT (Modes 1 & 2)
    bool enableWboit = false;             // Multi-layer order-independent transparency (supersedes SSR)
    f32 wboitDepthWeightScale = 1.0f;     // Depth-weight falloff multiplier for WBOIT accumulation

    // Frame timing passed to external RenderExtensions via FrameBlackboard::cameraUniforms.deltaTime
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
