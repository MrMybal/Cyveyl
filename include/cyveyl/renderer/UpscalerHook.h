#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/graph/RenderGraph.h"

#include <string_view>

namespace cyveyl::renderer {

// Inputs passed by Cyveyl::Renderer to an external upscaler / ray-reconstruction plugin
// (e.g., NVIDIA DLSS-RR, AMD FSR 3, Intel XeSS), with Cyveyl's native TAA as default fallback.
struct UpscalerInputs {
    graph::RgTextureHandle inputHdr{};       // RGBA16_FLOAT render-resolution HDR
    graph::RgTextureHandle motionVectors{};  // RG16_FLOAT screen-space UV motion vectors
    graph::RgTextureHandle linearDepth{};    // R32_FLOAT linear camera-relative depth
    graph::RgTextureHandle outUpscaledHdr{}; // RGBA16_FLOAT display-resolution HDR
    Extent2D renderExtent{0u, 0u};
    Extent2D displayExtent{0u, 0u};
    f32 jitterNdcX = 0.0f;
    f32 jitterNdcY = 0.0f;
    u32 frameIndex = 0u;
    bool resetHistory = false;
};

// Extensible upscaler / temporal reconstruction interface.
class UpscalerHook {
public:
    virtual ~UpscalerHook() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    // Appends the upscaling / temporal reconstruction pass(es) to `rg`.
    [[nodiscard]] virtual Status addUpscalePasses(graph::RenderGraph& rg,
                                                  const UpscalerInputs& inputs) = 0;
};

} // namespace cyveyl::renderer
