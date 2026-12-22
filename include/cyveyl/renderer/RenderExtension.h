#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/graph/RenderGraph.h"
#include "cyveyl/renderer/FrameBlackboard.h"
#include "cyveyl/rhi/BindlessHeap.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <filesystem>
#include <string_view>

namespace cyveyl::renderer {

// Ordered injection points inside Cyveyl's RenderGraph frame execution.
// External modules (VFX/Particles/Fluids, Procedural Terrain, In-Game HUD, Cyphys/CyPhonyr Debug
// Draw, CyFold GPU decompression, CyUI/ImGui) inject GPU passes cleanly without modifying Cyveyl
// core or creating a second Vulkan device.
//
// Exact dispatch order inside Renderer::renderFrame() (all modes; stages that do not apply to the
// active mode still run, with the blackboard handles of that stage left invalid). Two exceptions:
//  * with a direct visibility debug view (DebugViewMode::MeshletId, DagLodLevel, NormalCone or
//    DepthLinear) the frame has no HDR image, and OpaqueLighting, TransparentAndVolumetric and
//    PostReconstruction are NOT dispatched (the other stages are);
//  * OpaqueLighting is NOT dispatched in the path-traced modes, which have no opaque image.
//   1. FrameUpload      - first passes of the frame graph.
//   2. PreRayTrace      - dispatched BEFORE RtScene::syncFromScene(): CPU-side scene/BLAS/TLAS
//                         mutations made here (GpuScene instances, RtScene::refitMeshBlas) are part
//                         of this frame's TLAS. `tlasHandle` is the PREVIOUS frame's TLAS (invalid
//                         on the first frame, and whenever the previous frame did not synchronize
//                         RtScene: raster mode without DDGI or RenderSettings::enableRayScene,
//                         stereo frame); GPU passes recorded
//                         here execute early in the graph, before every ray-traced pass. From the
//                         next stage on, `tlasHandle` is this frame's TLAS, valid only in the
//                         ray-traced modes, with DDGI or with enableRayScene (never a stale TLAS of
//                         an earlier frame).
//   3. PreCullCompute   - before cluster culling; `hiZPyramid` = previous frame's pyramid.
//   4. GeometryOpaque   - after the main VisibilityBuffer rasterization and BEFORE the Hi-Z build:
//                         extensions may rasterize opaque geometry into `visibilityBuffer` +
//                         `depthBuffer` (LoadOp::Load, Reversed-Z GreaterOrEqual) so it occludes,
//                         is resolved/lit and participates in the Hi-Z pyramid (next-frame culling
//                         and two-pass re-test). Visibility IDs must reference GpuVisibleCluster
//                         entries appended atomically at `visibleCount[0]` into `visibleClusters`
//                         (capacity `maxVisibleClusters`); depth-only geometry may skip that.
//                         Every appended entry `slot` MUST also get its draw command
//                         `indirectDrawArgs[slot]` = {vertexCount = 3 * triangles of the meshlet,
//                         instanceCount = 1, firstVertex = 0, firstInstance = slot}: the
//                         translucent, WBOIT and Forward+ passes draw
//                         drawIndirectCount(indirectDrawArgs, visibleCount) and would otherwise
//                         replay the stale arguments an earlier frame left in that slot.
//                         `hiZPyramid` is NOT yet rebuilt for the current frame here.
//   5. OpaqueLighting   - raster modes and Hybrid: right after the opaque lighting and before the
//                         transparency (WBOIT, refraction), SSR and fog, so these cover what the
//                         extension writes. `hdrColorTarget` = the opaque image (render resolution;
//                         storage, colour attachment and sampled), sky included. Called whatever
//                         RenderSettings::enableOpaqueLighting says: false leaves the surfaces
//                         black (0, 0, 0, 1) for an extension that replaces the lighting, true
//                         gives the lit image to one that adds to it. `visibilityBuffer`,
//                         `visibleClusters`, `depthBuffer`, `hiZPyramid`, `motionVectors` and the
//                         TLAS are ready. The `frameData` images (normal, albedo... guides) are NOT
//                         written yet: they are recorded after this stage.
//   6. TransparentAndVolumetric (render resolution HDR; the frame data guides are available),
//   7. PostReconstruction (display resolution HDR after TAA / upscaler / reconstruction hook),
//   8. DebugOverlay (pre tone-map HDR), 9. UiOverlay (LDR output).
// renderStereoFrame() dispatches the same stages; the blackboard then exposes 2-layer array
// targets (`isStereo`/`viewCount`), no VisibilityBuffer, no Hi-Z and no TLAS. Stereo surfaces are
// always lit (enableOpaqueLighting is ignored). OpaqueLighting comes right after them: the sky is
// not drawn yet, except in RasterForward.
enum class RenderStage : u32 {
    FrameUpload = 0u,              // GPU compute decompression (e.g. CyFold -> VRAM) & async uploads before rendering
    PreCullCompute = 1u,           // GPU particle/fluid simulation, procedural terrain meshlet generation
    GeometryOpaque = 2u,           // Injection of opaque instances/meshlets into the Visibility Buffer / depth pass
    PreRayTrace = 3u,              // Dynamic BLAS/TLAS registration or refit before RT passes (VFX lit/reflected by PT)
    TransparentAndVolumetric = 4u, // Sprites, ribbons, volumetric smoke/fire rendered into HDR before post-process
    DebugOverlay = 5u,             // Cyphys/CyPhonyr debug shapes & lines (depth-tested or overlay) before ToneMap AgX
    UiOverlay = 6u,                // In-game HUD & CyUI/ImGui viewport overlays after ToneMap AgX on LDR output
    // After the temporal reconstruction (ReconstructionHook, UpscalerHook or native TAA), before
    // auto-exposure and bloom, at display resolution: image enhancement on the reconstructed HDR
    // (hdrColorTarget; FrameBlackboard::renderExtent is the display extent here, depthBuffer and
    // the frame data stay at render resolution). PathTraceOffline: after accumulation.
    PostReconstruction = 7u,
    // After the opaque lighting, before the transparency (raster modes and Hybrid): an extension
    // lights the opaque surfaces itself, see RenderSettings::enableOpaqueLighting
    OpaqueLighting = 8u,
    Count = 9u,
};

enum class RenderStageMask : u32 {
    None = 0u,
    FrameUpload = 1u << 0,
    PreCullCompute = 1u << 1,
    GeometryOpaque = 1u << 2,
    PreRayTrace = 1u << 3,
    TransparentAndVolumetric = 1u << 4,
    DebugOverlay = 1u << 5,
    UiOverlay = 1u << 6,
    PostReconstruction = 1u << 7,
    OpaqueLighting = 1u << 8,
    All = (1u << 9) - 1u,
};

[[nodiscard]] constexpr RenderStageMask operator|(RenderStageMask a, RenderStageMask b) noexcept {
    return static_cast<RenderStageMask>(static_cast<u32>(a) | static_cast<u32>(b));
}
[[nodiscard]] constexpr RenderStageMask operator&(RenderStageMask a, RenderStageMask b) noexcept {
    return static_cast<RenderStageMask>(static_cast<u32>(a) & static_cast<u32>(b));
}
constexpr RenderStageMask& operator|=(RenderStageMask& a, RenderStageMask b) noexcept {
    a = a | b;
    return a;
}

[[nodiscard]] constexpr RenderStageMask stageBit(RenderStage stage) noexcept {
    return static_cast<RenderStageMask>(1u << static_cast<u32>(stage));
}

[[nodiscard]] constexpr bool hasStage(RenderStageMask mask, RenderStage stage) noexcept {
    return (static_cast<u32>(mask) & static_cast<u32>(stageBit(stage))) != 0u;
}

// Persistent context handed to IRenderExtension::onRegister() for one-time GPU resource/pipeline setup.
struct ExtensionContext {
    rhi::Device& device;
    const rhi::BindlessHeap& bindlessHeap;
    shader::ShaderSystem& shaderSystem;
    std::filesystem::path shaderSourceRoot;
    std::filesystem::path precompiledSpvDir;
    u32 maxFramesInFlight = 3u;
};

// Public extension contract for external rendering modules.
// Implementations live outside Cyveyl's core and are registered via Renderer::registerExtension().
class IRenderExtension {
public:
    virtual ~IRenderExtension() = default;

    [[nodiscard]] virtual std::string_view getName() const noexcept = 0;
    [[nodiscard]] virtual RenderStageMask getSupportedStages() const noexcept = 0;

    [[nodiscard]] virtual Status onRegister(ExtensionContext& ctx) {
        (void)ctx;
        return Status::ok();
    }
    // Releases what onRegister() made. Also called after an onRegister() that failed, which may
    // have made only a part of it.
    virtual void onUnregister() {}

    // Invoked once per supported RenderStage during Renderer::renderFrame() in deterministic
    // priority order (lower priority value executes first). Calling registerExtension() /
    // unregisterExtension() from here is allowed: the change is deferred until the current frame
    // has been executed. Temporal state must only be committed in onFrameCommitted().
    [[nodiscard]] virtual Status recordPasses(RenderStage stage, graph::RenderGraph& rg,
                                              const FrameBlackboard& blackboard) = 0;

    // Called once per frame (after a successful execute) for every extension whose
    // recordPasses() was invoked during that frame. `frameSlot` matches FrameBlackboard::frameSlot.
    virtual void onFrameCommitted(u32 frameSlot) noexcept {
        (void)frameSlot;
    }
    // Called instead of onFrameCommitted() when the frame failed to compile/execute.
    virtual void onFrameDiscarded(u32 frameSlot) noexcept {
        (void)frameSlot;
    }
};

} // namespace cyveyl::renderer
