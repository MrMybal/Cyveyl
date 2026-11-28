#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/debug/DebugViews.h"
#include "cyveyl/graph/RenderGraph.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/scene/GpuScene.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <filesystem>

namespace cyveyl::renderer {

struct VisibilityBufferSettings {
    bool enableFrustumCull = true;
    bool enableNormalConeCull = true;
    bool enableHizOcclusionCull = true;
    bool preferMeshShaders = true; // Automatically falls back to Compute/Indirect if unsupported
    u32 maxClusters = 262144u;
};

struct VisibilityPassOutputs {
    graph::RgTextureHandle visBuffer{};
    graph::RgTextureHandle depthBuffer{};
    graph::RgTextureHandle hizPyramid{};
    graph::RgBufferHandle visibleClusters{};
    graph::RgBufferHandle visibleCount{};
    bool usedMeshShaders = false;
};

struct PickResult {
    bool hit = false;
    u32 instanceIndex = 0xFFFFFFFFu;
    u32 meshIndex = 0xFFFFFFFFu;
    u32 meshletIndex = 0xFFFFFFFFu;
    u32 triangleIndex = 0xFFFFFFFFu;
    u32 materialIndex = 0xFFFFFFFFu;
    cyprisme::Vec3 posCamRel{0.0f, 0.0f, 0.0f};
    cyprisme::WorldPos worldPos{0.0, 0.0, 0.0};
    f32 linearDepth = 0.0f;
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

    // Adds ClusterCull + VisibilityBuffer (Mesh Shader or Indirect fallback) + Hi-Z Build passes
    // into the provided RenderGraph.
    [[nodiscard]] Status addPasses(graph::RenderGraph& rg, const scene::GpuScene& scene,
                                   Extent2D viewport, const VisibilityBufferSettings& settings,
                                   VisibilityPassOutputs& out);

    // Adds a Debug View compute pass visualizing MeshletId / DagLodLevel / NormalCone / WorldNormal / Depth.
    void addDebugViewPass(graph::RenderGraph& rg, const scene::GpuScene& scene,
                          const VisibilityPassOutputs& visOut, graph::RgTextureHandle outColor,
                          Extent2D viewport, debug::DebugViewMode mode);

    // Adds a 1-thread GPU compute pass that decodes the VisibilityBuffer at (pixelX, pixelY).
    void addPickPass(graph::RenderGraph& rg, const scene::GpuScene& scene,
                     const VisibilityPassOutputs& visOut, Extent2D viewport, u32 pixelX,
                     u32 pixelY);

    // Reads back the last GPU pick result after frame submission completes.
    [[nodiscard]] PickResult readPickResult(const cyprisme::WorldPos& cameraWorldPos) const;

    // Exposes persistent buffers for tests/readback (visibleClusterCount, visibleClusters, Hi-Z)
    [[nodiscard]] rhi::BufferHandle visibleCountBuffer() const noexcept {
        return visibleCountBuf_;
    }
    [[nodiscard]] rhi::BufferHandle visibleClustersBuffer() const noexcept {
        return visibleClustersBuf_;
    }
    [[nodiscard]] rhi::TextureHandle hizTexture() const noexcept {
        return hizTex_;
    }

    // Resets persistent Hi-Z pyramid (e.g. on camera cut or test restart)
    void invalidateHizHistory() noexcept {
        hizHistoryValid_ = false;
    }

private:
    [[nodiscard]] Status ensureHizTexture(Extent2D viewport);

    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle cullPipeline_{};
    rhi::PipelineHandle hizPipeline_{};
    rhi::PipelineHandle indirectVisPipeline_{};
    rhi::PipelineHandle meshVisPipeline_{};
    rhi::PipelineHandle debugVisPipeline_{};
    rhi::PipelineHandle pickPipeline_{};
    rhi::PipelineHandle meshPipeline_{}; // alias for meshVisPipeline_

    rhi::SamplerHandle hizSampler_{};
    rhi::BufferHandle visibleClustersBuf_{};
    rhi::BufferHandle indirectDrawArgsBuf_{};
    rhi::BufferHandle indirectMeshArgsBuf_{};
    rhi::BufferHandle visibleCountBuf_{};
    rhi::BufferHandle meshCountOneBuf_{};
    rhi::BufferHandle pickResultBuf_{};

    rhi::TextureHandle hizTex_{};
    Extent2D hizExtent_{0u, 0u};
    u32 hizMipCount_ = 1u;
    bool hizHistoryValid_ = false;
    u32 maxClusters_ = 262144u;
};

} // namespace cyveyl::renderer
