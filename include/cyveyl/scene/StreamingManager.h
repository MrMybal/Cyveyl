#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/scene/Camera.h"
#include "cyveyl/scene/GpuScene.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <cyprisme/runtime/Asset.h>
#include <cyprisme/runtime/DagSelector.h>
#include <cyprisme/runtime/PageStreamer.h>

#include <filesystem>
#include <vector>

namespace cyveyl::scene {

struct StreamingStats {
    u32 totalPages = 0u;
    u32 residentPages = 0u;
    u64 residentBytes = 0ull;
    u64 budgetBytes = 0ull;
    u32 selectedClusters = 0u;
    u32 gpuSelectedGroups = 0u;
    u32 totalLoads = 0u;
    u32 totalEvictions = 0u;
    bool rootPagePinned = true;
};

// Manages virtualized Cyprisme DAG streaming under a strict VRAM byte budget
// (Root Page 0 permanently pinned) with both CPU selectDagCut & GPU DagCutGpu.slang selection.
class StreamingManager {
public:
    StreamingManager() = default;
    ~StreamingManager();

    StreamingManager(const StreamingManager&) = delete;
    StreamingManager& operator=(const StreamingManager&) = delete;

    [[nodiscard]] Status initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                    const std::filesystem::path& shaderSourceRoot,
                                    const std::filesystem::path& precompiledSpvDir);
    void shutdown();

    // Registers a memory-backed `.cyprisme` asset for strict-budget page streaming.
    // `initialAsset` typically starts with `loadRootPageOnly = true`.
    [[nodiscard]] Status registerStreamedMesh(GpuScene& scene, MeshHandle mesh,
                                              cyprisme::CyprismeAsset initialAsset,
                                              std::vector<u8> serializedCyprismeBytes,
                                              const cyprisme::PageStreamerConfig& config);

    // Executes one streaming frame: evaluates crack-free DAG cut (CPU + GPU DagCutGpu.slang),
    // plans LRU load/eviction via cyprisme::PageStreamer, applies page deltas, and updates GpuScene.
    [[nodiscard]] Status updateMeshStreaming(GpuScene& scene, MeshHandle mesh,
                                             const cyprisme::WorldPos& instanceWorldPos,
                                             const Camera& camera, u64 frameIndex,
                                             f32 maxErrorPixels = 1.5f);

    [[nodiscard]] StreamingStats stats(MeshHandle mesh) const noexcept;

private:
    struct StreamedEntry {
        MeshHandle mesh{};
        cyprisme::CyprismeAsset asset;
        std::vector<u8> serializedBytes;
        cyprisme::PageStreamer streamer;
        cyprisme::DagSelectionScratch scratch;
        rhi::BufferHandle dagGroupsBuf{};
        rhi::BufferHandle residentMaskBuf{};
        rhi::BufferHandle outGroupsBuf{};
        rhi::BufferHandle outCountBuf{};
        rhi::BufferHandle outReqFlagsBuf{};
        rhi::BufferHandle paramsBuf{};
        StreamingStats lastStats{};
    };

    StreamedEntry* findEntry(MeshHandle mesh) noexcept;
    const StreamedEntry* findEntry(MeshHandle mesh) const noexcept;

    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle dagCutPipeline_{};
    std::vector<StreamedEntry> entries_;
};

} // namespace cyveyl::scene
