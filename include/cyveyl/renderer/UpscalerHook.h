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
    // Render-resolution depth; its convention depends on `depthIsReversedZAttachment`:
    //  - true  (raster modes, Hybrid): the D32_FLOAT reversed-Z depth attachment (larger =
    //    closer, 0 = sky); read it with TextureLayout::DepthStencilReadOnly.
    //  - false (PathTraceRealtime): R32_FLOAT linear distance to the camera in centimetres
    //    (larger = farther, 0 = sky); a regular sampled texture.
    graph::RgTextureHandle linearDepth{};
    graph::RgTextureHandle outUpscaledHdr{}; // RGBA16_FLOAT display-resolution HDR
    Extent2D renderExtent{0u, 0u};
    Extent2D displayExtent{0u, 0u};
    f32 jitterNdcX = 0.0f;
    f32 jitterNdcY = 0.0f;
    u32 frameIndex = 0u;
    bool resetHistory = false;
    bool depthIsReversedZAttachment = true; // convention and layout of `linearDepth` (see above)
};

// Extensible upscaler / temporal reconstruction interface.
class UpscalerHook {
public:
    virtual ~UpscalerHook() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    // Appends the upscaling / temporal reconstruction pass(es) to `rg`. Temporal state must
    // NOT be committed here: the graph has not executed yet.
    [[nodiscard]] virtual Status addUpscalePasses(graph::RenderGraph& rg,
                                                  const UpscalerInputs& inputs) = 0;

    // Called by the Renderer after the frame graph that contains this hook's passes executed
    // successfully: commit pending temporal state here.
    virtual void onFrameCommitted() noexcept {}
    // Called when that frame graph failed to compile/execute: drop pending temporal state.
    virtual void onFrameDiscarded() noexcept {}
};

} // namespace cyveyl::renderer
