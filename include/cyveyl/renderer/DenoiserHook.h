#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/graph/RenderGraph.h"

#include <string_view>

namespace cyveyl::renderer {

// Inputs passed by Cyveyl::Renderer to an external or native spatio-temporal denoiser
// (e.g., NVIDIA NRD, Intel OIDN, or Cyveyl's built-in SVGF denoiser).
struct DenoiserInputs {
    graph::RgTextureHandle noisyHdr{};       // RGBA16_FLOAT noisy 1 spp radiance
    graph::RgTextureHandle albedo{};         // RGBA16_FLOAT surface albedo (for demodulation)
    graph::RgTextureHandle normalRoughness{}; // RGBA16_FLOAT xyz=world normal, w=roughness
    graph::RgTextureHandle linearDepth{};    // R32_FLOAT linear camera-relative depth
    graph::RgTextureHandle motionVectors{};  // RG16_FLOAT screen-space UV motion vectors
    graph::RgTextureHandle emission{};       // RGBA16_FLOAT direct emissive term
    graph::RgTextureHandle outDenoisedHdr{}; // RGBA16_FLOAT destination denoised HDR
    Extent2D extent{0u, 0u};
    u32 frameIndex = 0u;
    bool resetHistory = false;
};

// Extensible denoiser interface allowing host applications to plug in NRD / OIDN
// without modifying Cyveyl's RenderGraph or RHI internals.
class DenoiserHook {
public:
    virtual ~DenoiserHook() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    // Appends the denoiser pass(es) to `rg`, reading `inputs.noisyHdr` + guide buffers
    // and writing `inputs.outDenoisedHdr`. Temporal state (history validity, ping-pong index)
    // must NOT be committed here: the graph has not executed yet.
    [[nodiscard]] virtual Status addDenoisePasses(graph::RenderGraph& rg,
                                                  const DenoiserInputs& inputs) = 0;

    // Called by the Renderer after the frame graph that contains this hook's passes executed
    // successfully: commit pending temporal state here.
    virtual void onFrameCommitted() noexcept {}
    // Called when that frame graph failed to compile/execute: drop the pending temporal state
    // (and invalidate history that may have been partially overwritten).
    virtual void onFrameDiscarded() noexcept {}
};

} // namespace cyveyl::renderer
