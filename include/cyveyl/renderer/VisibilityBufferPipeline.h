#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/debug/DebugViews.h"
#include "cyveyl/graph/RenderGraph.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/scene/GpuScene.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <array>
#include <filesystem>
#include <vector>

namespace cyveyl::renderer {

struct VisibilityBufferSettings {
    bool enableFrustumCull = true;
    // Removes the meshlets whose triangles all face away from the camera. The rasterizer does NOT
    // cull back faces (every pipeline uses CullMode::None, there is no per-material double-sided
    // flag), so this is only correct when every mesh is closed: an open or single-walled mesh
    // (foliage, cloth, a plane) seen from behind loses whole meshlets. Off by default.
    bool enableNormalConeCull = false;
    bool enableHizOcclusionCull = true;
    bool preferMeshShaders = true; // Automatically falls back to Compute/Indirect if unsupported
    // Capacity of the visible-cluster list (initialize() only), at most
    // VisibilityBufferPipeline::kMaxClusterCapacity. Every cluster task is culled whatever their
    // number; visible clusters beyond the capacity are dropped and counted
    // (ClusterCullStats::droppedClusters).
    u32 maxClusters = 262144u;
    // initialize() only, 0 = device limit. Lower bounds on the group count of one culling dispatch
    // (maxComputeWorkGroupCount[0]) and on the width of the mesh-task dispatch grid
    // (maxMeshWorkGroupCount[0]): they let tests exercise the paths taken on smaller devices.
    u32 maxCullDispatchGroups = 0u;
    u32 maxMeshTaskGroupsX = 0u;
    u32 passMode = 0u; // 0 = all geometry, 1 = opaque only, 2 = translucent/transmissive only
    bool enableAsyncComputeHiz = false; // Set true when executing via RenderGraph::executeMultiQueue
    // Exact intra-frame 2-pass Hi-Z re-test of the occluded cluster tasks and massive instances:
    // what the pyramid of the previous frame hides wrongly is drawn in this frame.
    bool enableTwoPassHizCulling = false;
    graph::RgBufferHandle clusterTasks{}; // the scene's cluster tasks when a pass of the graph writes them
    graph::RgTextureHandle preImportedHiz{}; // Optional pre-imported Hi-Z handle (shared with PreCullCompute extensions)
    // Frame-in-flight slot (0..kMaxFrameSlots-1) selecting the CPU-written per-slot parameter
    // buffers (two-pass culling params) so recording frame N+1 never overwrites frame N's data.
    u32 frameSlot = 0u;
    // When true, the Hi-Z history only becomes valid after commitFrame() is called (the Renderer
    // calls it once the frame graph executed successfully). When false (standalone use), the
    // history is considered valid as soon as the passes are added (legacy behaviour).
    bool deferHistoryCommit = false;
};

struct VisibilityPassOutputs {
    graph::RgTextureHandle visBuffer{};
    graph::RgTextureHandle depthBuffer{};
    graph::RgTextureHandle hizPyramid{};
    graph::RgBufferHandle visibleClusters{};
    graph::RgBufferHandle visibleCount{};
    graph::RgBufferHandle indirectDrawArgs{};
    bool usedMeshShaders = false;

    // Internal handles shared between addCullAndRasterPasses() and addHizBuildPasses()
    graph::RgBufferHandle meshArgs{};
    graph::RgBufferHandle massiveStats{};
    graph::RgBufferHandle occludedTasks{};
    graph::RgBufferHandle occludedCount{};
    graph::RgBufferHandle pass2DrawArgs{};
    graph::RgBufferHandle pass2Stats{};
    graph::RgBufferHandle instances{}; // written by the massive instance culling (else invalid)
    graph::RgBufferHandle hiddenMassive{}; // massive instances to test again (else invalid)
    bool usedTwoPass = false;
    bool usedHizThisFrame = false;
    bool rasterRecorded = false;
};

struct PickResult {
    bool hit = false;
    u32 instanceIndex = 0xFFFFFFFFu;
    u32 meshIndex = 0xFFFFFFFFu;
    u32 meshletIndex = 0xFFFFFFFFu;
    u32 triangleIndex = 0xFFFFFFFFu;
    u32 materialIndex = 0xFFFFFFFFu;
    cyskalyr::Vec3 posCamRel{0.0f, 0.0f, 0.0f};
    cyskalyr::DVec3 worldPos{0.0, 0.0, 0.0};
    f32 linearDepth = 0.0f;
};

struct MassiveInstancingStats {
    u32 processedInstances = 0u;
    u32 visibleInstances = 0u; // drawn, at most GpuScene::maxVisibleMassiveInstances()
    u32 frustumOrDistanceCulled = 0u;
    u32 hizCulled = 0u;
    u32 droppedInstances = 0u; // visible, beyond the limit: not drawn
    u32 shadowInstances = 0u;  // in the shadow maps
    u32 droppedShadowInstances = 0u; // beyond the same limit, or that of the clusters
};

struct ClusterCullStats {
    u32 visibleClusters = 0u; // clusters drawn (never above the maxClusters capacity)
    u32 droppedClusters = 0u; // visible clusters that did not fit in the capacity (not drawn)
};

// Of the cluster tasks: the massive instances are counted by MassiveInstancingStats.
struct TwoPassCullStats {
    u32 pass1Visible = 0u;
    u32 pass1OccludedCandidates = 0u;
    u32 pass2Rescued = 0u; // drawn by the second pass, with the clusters of the massive instances
    u32 pass2TrueOccluded = 0u;
};

class VisibilityBufferPipeline {
public:
    VisibilityBufferPipeline() = default;
    ~VisibilityBufferPipeline();

    VisibilityBufferPipeline(const VisibilityBufferPipeline&) = delete;
    VisibilityBufferPipeline& operator=(const VisibilityBufferPipeline&) = delete;

    [[nodiscard]] Status initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                    const std::filesystem::path& shaderSourceRoot,
                                    const std::filesystem::path& precompiledSpvDir,
                                    const VisibilityBufferSettings& settings = {});
    void shutdown();

    [[nodiscard]] bool supportsMeshShaders() const noexcept {
        return meshPipeline_.valid();
    }
    [[nodiscard]] u32 hizMipCount() const noexcept {
        return hizMipCount_;
    }

    // Ensures the persistent Hi-Z pyramid exists for `viewport` and imports it into `rg` once so
    // PreCullCompute extensions and VisibilityBuffer share the exact same RenderGraph handle.
    [[nodiscard]] Result<graph::RgTextureHandle> prepareHizForGraph(graph::RenderGraph& rg,
                                                                    Extent2D viewport);

    static constexpr u32 kMaxFrameSlots = 3u;
    // The visibility id packs the cluster index on 24 bits (+ 1, 0 being the sky).
    static constexpr u32 kMaxClusterCapacity = (1u << 24u) - 1u;

    // Adds ClusterCull + VisibilityBuffer (Mesh Shader or Indirect fallback) + Hi-Z Build passes
    // into the provided RenderGraph. Equivalent to addCullAndRasterPasses() followed by
    // addHizBuildPasses().
    [[nodiscard]] Status addPasses(graph::RenderGraph& rg, const scene::GpuScene& scene,
                                   Extent2D viewport, const VisibilityBufferSettings& settings,
                                   VisibilityPassOutputs& out);

    // Phase 1: counter clear, cluster culling (+ massive instancing) and the main VisibilityBuffer
    // rasterization. After this call `out.visBuffer` / `out.depthBuffer` hold the opaque scene and
    // additional opaque geometry may be rasterized into them (LoadOp::Load) before phase 2 so it
    // participates in the Hi-Z pyramid (next-frame occlusion + two-pass re-test).
    [[nodiscard]] Status addCullAndRasterPasses(graph::RenderGraph& rg,
                                                const scene::GpuScene& scene, Extent2D viewport,
                                                const VisibilityBufferSettings& settings,
                                                VisibilityPassOutputs& out);

    // Phase 2: Hi-Z pyramid build from the final opaque depth + optional two-pass re-test/raster.
    [[nodiscard]] Status addHizBuildPasses(graph::RenderGraph& rg, const scene::GpuScene& scene,
                                           Extent2D viewport,
                                           const VisibilityBufferSettings& settings,
                                           VisibilityPassOutputs& out);

    // Copies the GPU-side telemetry counters (massive instancing, two-pass and visible-cluster
    // stats) of this frame into the host-visible readback buffer of `frameSlot` (must be added
    // after addPasses()). Logs once when the previous frame of that slot dropped visible clusters.
    void addTelemetryReadbackPass(graph::RenderGraph& rg, const VisibilityPassOutputs& out,
                                  u32 frameSlot);

    // Marks the Hi-Z pyramid written by the last addPasses() as valid history (deferred mode).
    void commitFrame() noexcept {
        hizHistoryValid_ = hizHistoryValid_ || hizPendingValid_;
        hizPendingValid_ = false;
    }
    // Drops the pending (uncommitted) Hi-Z history of a frame that failed to execute.
    void discardFrame() noexcept {
        if (hizPendingValid_) {
            hizHistoryValid_ = false;
        }
        hizPendingValid_ = false;
    }

    // Adds a Debug View compute pass visualizing MeshletId / DagLodLevel / NormalCone / WorldNormal / Depth.
    void addDebugViewPass(graph::RenderGraph& rg, const scene::GpuScene& scene,
                          const VisibilityPassOutputs& visOut, graph::RgTextureHandle outColor,
                          Extent2D viewport, debug::DebugViewMode mode);

    // Adds a 1-thread GPU compute pass that decodes the VisibilityBuffer at (pixelX, pixelY).
    void addPickPass(graph::RenderGraph& rg, const scene::GpuScene& scene,
                     const VisibilityPassOutputs& visOut, Extent2D viewport, u32 pixelX,
                     u32 pixelY);

    // Adds the translucent/transmissive VisibilityBuffer pass for Screen-Space Refraction in Pure
    // Raster mode: it keeps the NEAREST translucent fragment in front of the opaque depth, whatever
    // the drawing order (its own depth buffer; the opaque depth is tested in the fragment shader).
    void addTranslucentPass(graph::RenderGraph& rg, const scene::GpuScene& scene,
                            const VisibilityPassOutputs& opaqueVisOut, Extent2D viewport,
                            graph::RgTextureHandle& outTranslucentVisBuffer);

    // The indirect draws of the translucent/transmissive visible clusters alone, for
    // drawIndirectCount(draws, 0, counts, 0, maxClusters(), 16). Every visible cluster when they
    // cannot be sorted out: the fragment shader still has to reject the others.
    struct ClusterDraws {
        graph::RgBufferHandle draws{};
        graph::RgBufferHandle counts{};
    };
    [[nodiscard]] ClusterDraws addTranslucentDraws(graph::RenderGraph& rg,
                                                   const scene::GpuScene& scene,
                                                   const VisibilityPassOutputs& visOut);

    // Reads back the last GPU pick result after frame submission completes.
    [[nodiscard]] PickResult readPickResult(const cyskalyr::DVec3& cameraWorldPos) const;

    // Reads back GPU Massive Indirect Instancing culling telemetry from the readback slot written
    // by addTelemetryReadbackPass(). The caller must ensure that frame's GPU work has completed
    // (Renderer::readMassiveInstancingStats() picks the latest completed slot automatically).
    [[nodiscard]] MassiveInstancingStats readMassiveInstancingStats(u32 frameSlot) const;
    [[nodiscard]] MassiveInstancingStats readMassiveInstancingStats() const {
        return readMassiveInstancingStats(lastReadbackSlot_);
    }

    // Reads back Two-Pass intra-frame Hi-Z occlusion culling telemetry (same contract as above).
    [[nodiscard]] TwoPassCullStats readTwoPassCullStats(u32 frameSlot) const;
    [[nodiscard]] TwoPassCullStats readTwoPassCullStats() const {
        return readTwoPassCullStats(lastReadbackSlot_);
    }

    // Reads back the visible / dropped cluster counters (same contract as above).
    [[nodiscard]] ClusterCullStats readClusterCullStats(u32 frameSlot) const;
    [[nodiscard]] ClusterCullStats readClusterCullStats() const {
        return readClusterCullStats(lastReadbackSlot_);
    }

    // Exposes persistent buffers for tests/readback (visibleClusterCount, visibleClusters, Hi-Z).
    // visibleCountBuffer(): [0] = visible clusters (at most maxClusters()), [1] = dropped clusters.
    [[nodiscard]] rhi::BufferHandle visibleCountBuffer() const noexcept {
        return visibleCountBuf_;
    }
    [[nodiscard]] rhi::BufferHandle visibleClustersBuffer() const noexcept {
        return visibleClustersBuf_;
    }
    [[nodiscard]] rhi::BufferHandle indirectDrawArgsBuffer() const noexcept {
        return indirectDrawArgsBuf_;
    }
    // Massive batches are drawn (the device has what their culling needs).
    [[nodiscard]] bool drawsMassiveInstances() const noexcept {
        return massiveCullPipeline_.valid();
    }
    // Makes room for `clusters` visible clusters, at most kGrownClusterCapacity (or what the
    // mesh-task grid of the device takes). Between two frames, before anything of the next is recorded.
    // The capacity never goes down; on failure it stays what it was.
    static constexpr u32 kGrownClusterCapacity = 1u << 22u;
    [[nodiscard]] Status reserveClusters(u32 clusters);
    [[nodiscard]] u32 maxClusters() const noexcept {
        return maxClusters_;
    }
    // Width of the mesh-task dispatch grid (maxClusters() when one row is enough).
    [[nodiscard]] u32 meshTaskGridWidth() const noexcept {
        return meshGridWidth_;
    }
    [[nodiscard]] rhi::TextureHandle hizTexture() const noexcept {
        return hizTex_;
    }

    // Resets persistent Hi-Z pyramid (e.g. on camera cut or test restart)
    void invalidateHizHistory() noexcept {
        hizHistoryValid_ = false;
        hizPendingValid_ = false;
    }

private:
    [[nodiscard]] Status ensureHizTexture(Extent2D viewport);
    [[nodiscard]] Status ensureOccludedCapacity(u32 taskCount);
    [[nodiscard]] Status ensureHiddenMassiveCapacity(u32 instanceCount);

    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle cullPipeline_{};
    rhi::PipelineHandle cullPass1Pipeline_{};
    rhi::PipelineHandle cullPass2Pipeline_{};
    rhi::PipelineHandle massiveCullPipeline_{};
    // Second pass of the massive instances (optional: without it they stay hidden for one frame)
    rhi::PipelineHandle massiveRetestPipeline_{};
    rhi::PipelineHandle hizPipeline_{};
    rhi::PipelineHandle indirectVisPipeline_{};
    rhi::PipelineHandle meshVisPipeline_{};
    // Clusters without alpha test (optional: without them every cluster takes the tested ones)
    rhi::PipelineHandle plainIndirectVisPipeline_{};
    rhi::PipelineHandle plainMeshVisPipeline_{};
    rhi::PipelineHandle classDrawsPipeline_{};
    rhi::PipelineHandle translucentIndirectVisPipeline_{};
    rhi::PipelineHandle translucentMeshVisPipeline_{};
    rhi::PipelineHandle debugVisPipeline_{};
    rhi::PipelineHandle pickPipeline_{};
    rhi::PipelineHandle meshPipeline_{}; // alias for meshVisPipeline_

    rhi::SamplerHandle hizSampler_{};
    // Copies the draws of the visible clusters of `class0` and `class1` into two lists of
    // maxClusters_ entries, one after the other, with their two counts. Invalid handles when the
    // pipeline is missing.
    [[nodiscard]] ClusterDraws addClassDrawsPass(graph::RenderGraph& rg,
                                                 const scene::GpuScene& scene,
                                                 const VisibilityPassOutputs& visOut, u32 passMode,
                                                 u32 class0, u32 class1);
    struct VisBufferPushConstants;
    // Draws list `list` of `classDraws` with the bound pipeline, or every visible cluster when
    // there are no lists. Completes and pushes the constants.
    void drawClusters(const graph::RenderGraphContext& ctx, rhi::CommandList& cmd,
                      VisBufferPushConstants& pc, const ClusterDraws& classDraws, u32 list,
                      bool useMesh) const;

    rhi::BufferHandle visibleClustersBuf_{};
    rhi::BufferHandle indirectDrawArgsBuf_{};
    rhi::BufferHandle indirectMeshArgsBuf_{};
    rhi::BufferHandle visibleCountBuf_{};
    rhi::BufferHandle meshCountOneBuf_{};
    rhi::BufferHandle pickResultBuf_{};
    rhi::BufferHandle massiveStatsBuf_{};
    rhi::BufferHandle occludedTasksBuf_{};
    rhi::BufferHandle occludedCountBuf_{};
    rhi::BufferHandle hiddenMassiveBuf_{}; // see MassiveCullPushConstants::hidden
    u32 hiddenMassiveCapacity_ = 0u;       // instances
    rhi::BufferHandle pass2DrawArgsBuf_{};
    rhi::BufferHandle pass2StatsBuf_{};
    std::array<rhi::BufferHandle, kMaxFrameSlots> twoPassParamsPass1Buf_{};
    std::array<rhi::BufferHandle, kMaxFrameSlots> twoPassParamsPass2Buf_{};
    // Host-visible per-slot telemetry readback: [0..3] and [12..15] massive instancing (kMassiveStat
    // of MassiveInstancing.slang, 4 first), [4..7] two-pass stats,
    // [8] visible clusters, [9] dropped clusters
    std::array<rhi::BufferHandle, kMaxFrameSlots> telemetryReadbackBuf_{};
    u32 lastReadbackSlot_ = 0u;
    std::vector<u32> massiveBatchCounts_;

    rhi::TextureHandle hizTex_{};
    Extent2D hizExtent_{0u, 0u};
    u32 hizMipCount_ = 1u;
    bool hizHistoryValid_ = false;
    bool hizPendingValid_ = false;
    u32 meshGroupsX_ = 65535u;     // limits of a mesh-task dispatch, for reserveClusters()
    u32 meshGroupsY_ = 65535u;
    u32 meshGroupsTotal_ = 1u << 22u;
    u32 maxClusters_ = 262144u;
    u32 occludedCapacity_ = 262144u; // entries of occludedTasksBuf_ (grown to the task count)
    u32 maxCullGroups_ = 65535u;     // group count bound of one culling dispatch
    u32 meshGridWidth_ = 262144u;    // columns of the mesh-task dispatch grid
    bool overflowLogged_ = false;
    bool massiveOverflowLogged_ = false;
};

} // namespace cyveyl::renderer
