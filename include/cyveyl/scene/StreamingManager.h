#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/scene/Camera.h"
#include "cyveyl/scene/GpuScene.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <cyprisme/runtime/Asset.h>
#include <cyprisme/runtime/AsyncPageLoader.h>
#include <cyprisme/runtime/DagSelector.h>
#include <cyprisme/runtime/PageStreamer.h>

#include <filesystem>
#include <memory>
#include <unordered_map>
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
    u32 asyncWorkerLoads = 0u;
    u32 inFlightDecodeJobs = 0u;
    u32 inFlightGpuTransfers = 0u;
    u64 transferQueueSubmissions = 0ull;
    u64 stagingRingUploadedBytes = 0ull;
    bool rootPagePinned = true;
};

// Manages virtualized Cyprisme DAG streaming under a strict VRAM byte budget
// (Root Page 0 permanently pinned) with CPU selectDagCut, GPU DagCutGpu.slang selection,
// background cyprisme::AsyncPageLoader decoding, and zero-waitIdle Transfer queue ring-buffer uploads.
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

    // Who decodes streamed pages in the background. With an executor (a host engine gives the
    // background threads of its pool), the manager creates no thread: each mesh's
    // cyprisme::AsyncPageLoader hands its work to `executor`. Null (the default): each loader
    // decodes on one thread of its own. Meshes already registered move to the new choice; their
    // pending pages are kept. The executor must outlive the manager (or the next call).
    void setPageExecutor(cyprisme::IPageExecutor* executor);
    [[nodiscard]] cyprisme::IPageExecutor* pageExecutor() const noexcept { return pageExecutor_; }

    // Registers a memory-backed `.cyprisme` asset for strict-budget page streaming.
    // Starts its background cyprisme::AsyncPageLoader decoding (see setPageExecutor).
    [[nodiscard]] Status registerStreamedMesh(GpuScene& scene, MeshHandle mesh,
                                              cyprisme::CyprismeAsset initialAsset,
                                              std::vector<u8> serializedCyprismeBytes,
                                              const cyprisme::PageStreamerConfig& config);

    // Registers a disk-backed `.cyprisme` asset via MappedFilePageIoBackend (or FilePageIoBackend)
    // for zero-copy background streaming via cyprisme::AsyncPageLoader.
    [[nodiscard]] Status registerStreamedMeshFromFile(GpuScene& scene, MeshHandle mesh,
                                                      cyprisme::CyprismeAsset initialAsset,
                                                      const std::filesystem::path& cyprismeFilePath,
                                                      const cyprisme::PageStreamerConfig& config);

    // Frame streaming update with synchronous page I/O (CPU PageStreamer + DAG cut). Pages come from
    // the in-memory bytes, the mapped file, or the registered I/O backend (file-registered meshes).
    // GPU work is never waited on: the DagCutGpu.slang validation dispatch is polled (its
    // gpuSelectedGroups statistic is one dispatch late) and the mesh upload is swapped in by
    // GpuScene::pollAsyncMeshUploads() once the Transfer queue finished it.
    [[nodiscard]] Status updateMeshStreaming(GpuScene& scene, MeshHandle mesh,
                                             const cyskalyr::DVec3& instanceWorldPos,
                                             const Camera& camera, u64 frameIndex,
                                             f32 maxErrorPixels = 1.5f);

    // 100% asynchronous frame streaming (v0.4): polls background cyprisme::AsyncPageLoader worker
    // and dedicated Transfer queue staging ring-buffer uploads with ZERO device waitIdle()!
    [[nodiscard]] Status updateMeshStreamingAsync(GpuScene& scene, MeshHandle mesh,
                                                  const cyskalyr::DVec3& instanceWorldPos,
                                                  const Camera& camera, u64 frameIndex,
                                                  f32 maxErrorPixels = 1.5f);

    // Optional synchronization helper (for tests/loading screens) that drains queued async page
    // decodes and pending Transfer queue uploads without calling vkDeviceWaitIdle().
    [[nodiscard]] Status waitForAsyncStreamingIdle(GpuScene& scene, MeshHandle mesh, u64 frameIndex,
                                                   u32 maxWaitMs = 2000u);

    [[nodiscard]] StreamingStats stats(MeshHandle mesh) const noexcept;

private:
    struct StreamedEntry {
        MeshHandle mesh{};
        cyprisme::CyprismeAsset asset;
        std::vector<u8> serializedBytes;
        std::shared_ptr<const cyprisme::IPageIoBackend> ioBackend;
        cyprisme::AsyncPageLoader asyncLoader;
        cyprisme::PageStreamer streamer;
        cyprisme::DagSelectionScratch scratch;
        rhi::BufferHandle dagGroupsBuf{};
        rhi::BufferHandle residentMaskBuf{};
        rhi::BufferHandle outGroupsBuf{};
        rhi::BufferHandle outCountBuf{};
        rhi::BufferHandle outReqFlagsBuf{};
        rhi::BufferHandle paramsBuf{};
        // Graphics timeline of the last DagCutGpu dispatch whose outputs were not read back yet.
        mutable u64 dagCutPendingTimeline = 0ull;
        mutable StreamingStats lastStats{};
    };

    [[nodiscard]] Status finishRegisterEntry(GpuScene& scene, std::unique_ptr<StreamedEntry> entry,
                                             const cyprisme::PageStreamerConfig& config);
    StreamedEntry* findEntry(MeshHandle mesh) noexcept;
    const StreamedEntry* findEntry(MeshHandle mesh) const noexcept;
    // Reads back the DagCutGpu result once its dispatch completed (non-blocking).
    void pollGpuDagCut(const StreamedEntry& entry) const noexcept;
    // Executes `plan` with synchronous page I/O from whichever page source the entry has.
    [[nodiscard]] Status applyPlanSync(StreamedEntry& entry, const cyprisme::StreamPlan& plan,
                                       u64 frameIndex);

    void startPageDecoding(StreamedEntry& entry);

    rhi::Device* device_ = nullptr;
    cyprisme::IPageExecutor* pageExecutor_ = nullptr;
    rhi::PipelineHandle dagCutPipeline_{};
    std::vector<std::unique_ptr<StreamedEntry>> entries_;
    std::unordered_map<u32, usize> entryByMesh_; // MeshHandle::index -> entries_ index
};

} // namespace cyveyl::scene
