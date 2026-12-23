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
#include <string>
#include <unordered_map>
#include <unordered_set>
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
    u32 inFlightDecodeJobs = 0u; // pages requested and not yet decoded (queued or decoding)
    u32 inFlightGpuTransfers = 0u;
    u64 transferQueueSubmissions = 0ull;
    u64 stagingRingUploadedBytes = 0ull;
    bool rootPagePinned = true;
    // Page loads that failed (I/O or decoding), since the mesh was registered. A failing page is
    // logged once and asked again only after a delay that doubles with every failure.
    u32 failedPageLoads = 0u;
    u32 pagesInBackoff = 0u; // failed pages still waiting for their next attempt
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
    // decodes on one thread of its own, or, in a build with CYVEYL_LIBRARY_THREADS OFF, the
    // updates decode the pages they ask for on the calling thread. Meshes already registered move
    // to the new choice; their
    // pending pages are kept. The executor must outlive the manager (or the next call).
    void setPageExecutor(cyprisme::IPageExecutor* executor);
    [[nodiscard]] cyprisme::IPageExecutor* pageExecutor() const noexcept { return pageExecutor_; }

    // Registers a memory-backed `.cyprisme` asset for strict-budget page streaming.
    // Starts its background cyprisme::AsyncPageLoader decoding (see setPageExecutor).
    // Registering a mesh again replaces its previous registration (which is released).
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

    // Ends the streaming of `mesh`: stops its page decoding and releases its GPU buffers (GPU-safe).
    // The mesh keeps the pages it has. Call it before the mesh leaves the scene
    // (GpuScene::removeMesh / rollbackTo / clear); unknown handles are ignored.
    void unregisterStreamedMesh(MeshHandle mesh);

    // Frame streaming update with synchronous page I/O (CPU PageStreamer + DAG cut). Pages come from
    // the in-memory bytes, the mapped file, or the registered I/O backend (file-registered meshes).
    // GPU work is never waited on: the DagCutGpu.slang validation dispatch is polled (its
    // gpuSelectedGroups statistic is one dispatch late) and the mesh upload is swapped in by
    // GpuScene::pollAsyncMeshUploads() once the Transfer queue finished it.
    // A page that fails to load is reported by the returned status (and StreamingStats), but the
    // pages that did load or were evicted are still uploaded and the cut re-selected.
    // This overload takes an instance that is neither rotated nor scaled.
    [[nodiscard]] Status updateMeshStreaming(GpuScene& scene, MeshHandle mesh,
                                             const cyskalyr::DVec3& instanceWorldPos,
                                             const Camera& camera, u64 frameIndex,
                                             f32 maxErrorPixels = 1.5f);
    // Same with the instance's full transform: the DAG cut is selected from the camera position
    // in the mesh's own space (a non-uniform scale is handled conservatively, towards more detail).
    [[nodiscard]] Status updateMeshStreaming(GpuScene& scene, MeshHandle mesh,
                                             const cyskalyr::DVec3& instanceWorldPos,
                                             const cyskalyr::Quat& instanceRotation,
                                             const cyskalyr::Vec3& instanceScale,
                                             const Camera& camera, u64 frameIndex,
                                             f32 maxErrorPixels = 1.5f);

    // 100% asynchronous frame streaming (v0.4): polls background cyprisme::AsyncPageLoader worker
    // and dedicated Transfer queue staging ring-buffer uploads with ZERO device waitIdle()!
    [[nodiscard]] Status updateMeshStreamingAsync(GpuScene& scene, MeshHandle mesh,
                                                  const cyskalyr::DVec3& instanceWorldPos,
                                                  const Camera& camera, u64 frameIndex,
                                                  f32 maxErrorPixels = 1.5f);
    // Same with the instance's full transform (see updateMeshStreaming).
    [[nodiscard]] Status updateMeshStreamingAsync(GpuScene& scene, MeshHandle mesh,
                                                  const cyskalyr::DVec3& instanceWorldPos,
                                                  const cyskalyr::Quat& instanceRotation,
                                                  const cyskalyr::Vec3& instanceScale,
                                                  const Camera& camera, u64 frameIndex,
                                                  f32 maxErrorPixels = 1.5f);

    // Optional synchronization helper (for tests/loading screens) that drains async page decodes
    // (queued and already decoding) and pending Transfer queue uploads without calling
    // vkDeviceWaitIdle(). StatusCode::Timeout: some are still on their way after `maxWaitMs`.
    [[nodiscard]] Status waitForAsyncStreamingIdle(GpuScene& scene, MeshHandle mesh, u64 frameIndex,
                                                   u32 maxWaitMs = 2000u);

    [[nodiscard]] StreamingStats stats(MeshHandle mesh) const noexcept;

private:
    struct PageFailure {
        u32 failures = 0u;
        u64 retryFrame = 0ull; // first frame the page may be requested again
    };

    struct StreamedEntry {
        MeshHandle mesh{};
        cyprisme::CyprismeAsset asset;
        std::vector<u8> serializedBytes;
        std::shared_ptr<const cyprisme::IPageIoBackend> ioBackend;
        cyprisme::AsyncPageLoader asyncLoader;
        cyprisme::PageStreamer streamer;
        cyprisme::DagSelectionScratch scratch;
        // Pages handed to asyncLoader that neither completed nor were cancelled: queued AND being
        // decoded (AsyncPageLoader::pendingCount() only counts the queue).
        std::unordered_set<u32> pagesInFlight;
        std::unordered_map<u32, PageFailure> failedPages;
        // entry.asset changed and GpuScene has not taken it yet (upload to do or to retry)
        bool gpuUploadPending = false;
        rhi::BufferHandle nodeCreatorsBuf{};   // per DAG node: the group that made it
        rhi::BufferHandle openableGroupsBuf{}; // 1 bit per group, for the residency of the dispatch
        std::vector<u32> openableGroupBits;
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
    // Executes `plan` with synchronous page I/O from whichever page source the entry has. Every
    // page is tried: the status is the first failure, `outLoaded` the pages installed.
    [[nodiscard]] Status applyPlanSync(StreamedEntry& entry, const cyprisme::StreamPlan& plan,
                                       u64 frameIndex, u32& outLoaded);
    // Drains the loader's completions: installs the decoded pages, records the failed ones.
    // Returns the pages installed; `outstanding` (optional) loses every completed page and
    // `firstError` (optional) receives the first failure.
    u32 installCompletions(StreamedEntry& entry, u64 frameIndex,
                           std::unordered_set<u32>* outstanding = nullptr,
                           std::string* firstError = nullptr);
    void notePageFailure(StreamedEntry& entry, u32 pageIndex, const std::string& why,
                         u64 frameIndex);
    // Removes the pages of `pages` that failed and are not due for another attempt yet.
    static void dropPagesInBackoff(const StreamedEntry& entry, std::vector<u32>& pages,
                                   u64 frameIndex);
    // Takes back the queued loads the view no longer needs: their place in the budget is free again.
    static void cancelLoads(StreamedEntry& entry, const cyprisme::StreamPlan& plan);
    void refreshStats(const StreamedEntry& entry, const GpuScene& scene, u64 frameIndex) const;
    // Stops the decoding of `entry` and retires its GPU buffers.
    void releaseEntry(StreamedEntry& entry);
    void removeEntryOfMeshIndex(u32 meshIndex);

    void startPageDecoding(StreamedEntry& entry);
    void decodePagesHere(StreamedEntry& entry); // CYVEYL_LIBRARY_THREADS OFF, no executor

    rhi::Device* device_ = nullptr;
    cyprisme::IPageExecutor* pageExecutor_ = nullptr;
    rhi::PipelineHandle dagCutPipeline_{};
    std::vector<std::unique_ptr<StreamedEntry>> entries_;
    std::unordered_map<u32, usize> entryByMesh_; // MeshHandle::index -> entries_ index
};

} // namespace cyveyl::scene
