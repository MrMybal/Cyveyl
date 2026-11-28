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
    u32 samplesPerPixel = 1u;
    bool enableRestirDi = true;
    bool enableRestirGi = true;
    bool enableSvgf = true;
    bool resetAccumulation = false;

    // Multi-Scale LWC atmosphere (Jalon 5)
    bool enableMultiScaleAtmosphere = false;

    // Optional single-pixel GPU VisibilityBuffer picking request (results read via Renderer::lastPickResult())
    bool enablePick = false;
    u32 pickPixelX = 0u;
    u32 pickPixelY = 0u;
};

} // namespace cyveyl::renderer
