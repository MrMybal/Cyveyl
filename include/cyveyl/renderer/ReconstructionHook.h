#pragma once

// Cyngine (neural rendering): a single reconstruction hook that denoises and upscales in one
// step (render resolution -> display resolution), in every visibility-buffer render mode.
//
// When a ReconstructionHook is set (Renderer::setReconstructionHook):
// - RenderSettings::renderScale applies (render extent = display extent x renderScale, rounded,
//   at least 16 pixels), and may change from frame to frame;
// - the camera jitter is on in the raster modes and Hybrid (FrameParameters::jitterNdc;
//   PathTraceRealtime keeps an unjittered camera for its ReSTIR temporal reuse);
// - Cyveyl's own SVGF, DenoiserHook, native TAA and UpscalerHook do not run;
// - the frame data the hook asks for (requiredFrameData) is produced, in addition to
//   RenderSettings::frameData;
// - after the hook, RenderStage::PostReconstruction runs at display resolution, then
//   auto-exposure, bloom, DebugOverlay, tone mapping and UiOverlay.
// In PathTraceOffline (progressive accumulation at display resolution) and in stereo frames the
// hook is not called.

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/graph/RenderGraph.h"
#include "cyveyl/renderer/FrameData.h"

#include <string_view>

namespace cyveyl::renderer {

struct ReconstructionInputs {
    // Render resolution. RGBA16F noisy (PathTraceRealtime: 1 path per pixel, before any
    // denoising) or aliased (raster modes, jittered) HDR radiance, after the
    // TransparentAndVolumetric extensions.
    graph::RgTextureHandle colorHdr{};
    // Render resolution (FrameData.h conventions): RG16F motion vectors, D32 reversed-Z depth.
    graph::RgTextureHandle motionVectors{};
    graph::RgTextureHandle depth{};
    // Images of the frame data mask produced this frame (requiredFrameData | settings.frameData).
    FrameDataImages frameData{};
    FrameParameters params{};
    // Display resolution, RGBA16F (Storage | Sampled | ColorAttachment | TransferDst): the hook
    // writes every pixel of it (linear HDR, same units as colorHdr).
    graph::RgTextureHandle outputHdr{};
    Extent2D renderExtent{0u, 0u};
    Extent2D displayExtent{0u, 0u};
    RenderMode mode = RenderMode::RasterPure;
    u32 frameIndex = 0u;
    u32 frameSlot = 0u; // 0..framesInFlight-1
    bool resetHistory = true;
};

class ReconstructionHook {
public:
    virtual ~ReconstructionHook() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    // The frame data the hook reads (FrameDataMask::Guides is always produced for it).
    [[nodiscard]] virtual FrameDataMask requiredFrameData() const noexcept {
        return FrameDataMask::Guides;
    }

    // Appends the reconstruction pass(es) to `rg`, reading the inputs and writing
    // `inputs.outputHdr`. Temporal state must NOT be committed here: the graph has not executed.
    [[nodiscard]] virtual Status addReconstructionPasses(graph::RenderGraph& rg,
                                                         const ReconstructionInputs& inputs) = 0;

    // Called after the frame graph containing this hook's passes executed successfully.
    virtual void onFrameCommitted() noexcept {}
    // Called when that frame graph failed to compile / execute: drop pending temporal state.
    virtual void onFrameDiscarded() noexcept {}
};

} // namespace cyveyl::renderer
