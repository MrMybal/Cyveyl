#include "debug/Trace.h"
#include "cyveyl/scene/StreamingManager.h"

#include "cyveyl/core/Log.h"
#include "cyveyl/core/Path.h"
#include "cyveyl/graph/RenderGraph.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <thread>
#include <unordered_set>

#if !defined(CYVEYL_LIBRARY_THREADS)
#define CYVEYL_LIBRARY_THREADS 1
#endif

namespace cyveyl::scene {

namespace {

struct DagCutParamsGpu {
    u64 dagNodesAddr = 0ull;
    u64 nodeCreatedByGroupAddr = 0ull;
    u64 openableGroupBitsAddr = 0ull;
    u64 residentPageMaskAddr = 0ull;
    u64 outSelectedGroupIdsAddr = 0ull;
    u64 outSelectedCountAddr = 0ull;
    u64 outRequestedPageFlagsAddr = 0ull;
    u32 dagGroupCount = 0u;
    u32 reserved = 0u;
    cyskalyr::Vec4 cameraLocalAndScale{};
    f32 maxErrorPixels = 1.5f;
    f32 nearDistance = 5.0f; // cm
    u32 dagNodeCount = 0u;
    u32 pageCount = 0u;
};
static_assert(offsetof(DagCutParamsGpu, cameraLocalAndScale) == 64u && sizeof(DagCutParamsGpu) == 96u,
              "DagCutGpu.slang: DagCutParams");

struct DagCutPushGpu {
    u64 paramsAddr = 0ull;
};

// A page that failed to load is asked again after 30 frames, then 60, 120... up to 1920.
constexpr u64 kFirstRetryDelayFrames = 30ull;
constexpr u32 kMaxRetryDelayShift = 6u;

// The view cyprisme::selectDagCut needs, in the mesh's own space.
struct MeshLocalView {
    cyskalyr::Vec3 cameraLocal{};
    f32 projectionScale = 1.0f;
    f32 nearDistance = 5.0f;
};

MeshLocalView meshLocalView(const Camera& camera, const cyskalyr::DVec3& instanceWorldPos,
                            const cyskalyr::Quat& instanceRotation,
                            const cyskalyr::Vec3& instanceScale) noexcept {
    // Camera position relative to the instance via double-precision LWC subtraction, then
    // through the inverse rotation and scale of the instance.
    const cyskalyr::Vec3 rel = cyskalyr::toCameraRelative(camera.worldPosition(), instanceWorldPos);
    const cyskalyr::Quat q =
        cyskalyr::normalizeOr(instanceRotation, cyskalyr::Quat::identity(), 1e-10f);
    const cyskalyr::Vec3 unrotated = cyskalyr::rotate(cyskalyr::conjugate(q), rel);
    const cyskalyr::Vec3 s{std::max(std::abs(instanceScale.x), 1e-8f),
                           std::max(std::abs(instanceScale.y), 1e-8f),
                           std::max(std::abs(instanceScale.z), 1e-8f)};
    const f32 minScale = std::min({s.x, s.y, s.z});
    const f32 maxScale = std::max({s.x, s.y, s.z});

    MeshLocalView view{};
    view.cameraLocal = {unrotated.x / instanceScale.x, unrotated.y / instanceScale.y,
                        unrotated.z / instanceScale.z};
    if (!(std::abs(instanceScale.x) > 1e-8f) || !(std::abs(instanceScale.y) > 1e-8f) ||
        !(std::abs(instanceScale.z) > 1e-8f)) {
        view.cameraLocal = unrotated; // degenerate scale: nothing sensible to divide by
    }
    // Error and distance scale together under a uniform scale, so the projected error is the one
    // of the unscaled mesh. A non-uniform scale can stretch the error by maxScale while the
    // distance only shrinks by minScale: over-estimate by their ratio (more detail, never less).
    view.projectionScale = camera.projectionScale() * (maxScale / minScale);
    view.nearDistance = camera.nearPlane() / maxScale;
    return view;
}

// The page file mapped in memory, or read through a stream when it cannot be mapped. Null on error.
[[nodiscard]] std::shared_ptr<cyprisme::IPageIoBackend> openPageFile(
    const std::filesystem::path& path, std::string& failure) {
    const auto open = [&](const std::string& name) -> std::shared_ptr<cyprisme::IPageIoBackend> {
        if (auto mapped = cyprisme::MappedFilePageIoBackend::create(name); mapped.isOk()) {
            return mapped.value();
        }
        auto file = cyprisme::FilePageIoBackend::create(name);
        if (!file.isOk()) {
            failure = file.status().message;
            return nullptr;
        }
        return file.value();
    };
    const std::string utf8 = pathToUtf8(path);
    if (auto backend = open(utf8)) {
        return backend;
    }
#if defined(_WIN32)
    // Cyprisme takes UTF-8 since 0.8.1. 0.8.0 reads the name in the code page of the system.
    try {
        if (const std::string native = path.string(); native != utf8) {
            return open(native);
        }
    } catch (const std::exception&) {
        // The path has no name in the code page: keep the first error
    }
#endif
    return nullptr;
}

} // namespace

StreamingManager::~StreamingManager() {
    shutdown();
}

Status StreamingManager::initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                    const std::filesystem::path& shaderSourceRoot,
                                    const std::filesystem::path& precompiledSpvDir) {
    CYVEYL_TRACE_SCOPE("Cyveyl.StreamingManager.initialize");
    shutdown();
    device_ = &device;

    shader::ShaderCompileRequest req{};
    req.sourcePath = shaderSourceRoot / "cyveyl/geometry/DagCutGpu.slang";
    req.entryPoint = "csDagCutSelect";
    req.stage = rhi::ShaderStage::Compute;
    req.precompiledSpirvPath = precompiledSpvDir / "DagCutGpu.cs.spv";

    auto shRes = shaderSys.registerShader("Cyveyl.DagCutGpuCS", req);
    if (!shRes) {
        return shRes.status();
    }
    auto pRes = device_->createComputePipeline({shRes.value(), "Cyveyl.Pipeline.DagCutGpu"});
    if (!pRes) {
        return pRes.status();
    }
    dagCutPipeline_ = pRes.value();
    return Status::ok();
}

void StreamingManager::startPageDecoding(StreamedEntry& entry) {
    if (pageExecutor_ != nullptr) {
        entry.asyncLoader.startWorker(*pageExecutor_); // no thread created
    } else {
#if CYVEYL_LIBRARY_THREADS
        entry.asyncLoader.startWorker(); // standalone: one decode thread of the loader
#endif
        // CYVEYL_LIBRARY_THREADS OFF: nothing decodes in the background; the updates decode
        // what was asked for on the calling thread (decodePagesHere).
    }
}

void StreamingManager::decodePagesHere(StreamedEntry& entry) {
#if !CYVEYL_LIBRARY_THREADS
    if (pageExecutor_ == nullptr) {
        while (entry.asyncLoader.pumpOne()) {
        }
    }
#else
    (void)entry;
#endif
}

void StreamingManager::setPageExecutor(cyprisme::IPageExecutor* executor) {
    if (executor == pageExecutor_) {
        return;
    }
    // Stop every running loader first: they may still hand work to the previous executor.
    // stopWorker() keeps pending requests queued; the restart below serves them.
    for (auto& e : entries_) {
        if (e && e->ioBackend) {
            e->asyncLoader.stopWorker();
        }
    }
    pageExecutor_ = executor;
    for (auto& e : entries_) {
        if (e && e->ioBackend) {
            startPageDecoding(*e);
        }
    }
}

void StreamingManager::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    for (auto& e : entries_) {
        if (!e) continue;
        releaseEntry(*e);
    }
    entries_.clear();
    entryByMesh_.clear();
    device_->retirePipeline(dagCutPipeline_);
    dagCutPipeline_ = {};
    device_ = nullptr;
}

void StreamingManager::releaseEntry(StreamedEntry& entry) {
    entry.asyncLoader.stopWorker();
    // GPU-safe: a DagCutGpu dispatch may still be in flight.
    for (rhi::BufferHandle* h : {&entry.nodeCreatorsBuf, &entry.openableGroupsBuf, &entry.residentMaskBuf,
                                 &entry.outGroupsBuf, &entry.outCountBuf, &entry.outReqFlagsBuf,
                                 &entry.paramsBuf}) {
        if (h->valid()) {
            device_->retireBuffer(*h);
        }
        *h = {};
    }
}

void StreamingManager::removeEntryOfMeshIndex(u32 meshIndex) {
    const auto it = entryByMesh_.find(meshIndex);
    if (it == entryByMesh_.end()) {
        return;
    }
    if (entries_[it->second]) {
        releaseEntry(*entries_[it->second]);
        entries_[it->second].reset(); // the slot stays: the other entries keep their index
    }
    entryByMesh_.erase(it);
}

void StreamingManager::unregisterStreamedMesh(MeshHandle mesh) {
    if (device_ != nullptr && findEntry(mesh) != nullptr) {
        removeEntryOfMeshIndex(mesh.index);
    }
}

void StreamingManager::notePageFailure(StreamedEntry& entry, u32 pageIndex, const std::string& why,
                                       u64 frameIndex) {
    PageFailure& failure = entry.failedPages[pageIndex];
    if (failure.failures == 0u) {
        cyveyl::detail::log(LogLevel::Warning,
                            "Streaming: page %u of mesh %u failed to load (%s); it is asked again "
                            "after a growing delay",
                            pageIndex, entry.mesh.index, why.c_str());
    }
    const u32 shift = std::min(failure.failures, kMaxRetryDelayShift);
    failure.retryFrame = frameIndex + (kFirstRetryDelayFrames << shift);
    ++failure.failures;
    ++entry.lastStats.failedPageLoads;
}

void StreamingManager::dropPagesInBackoff(const StreamedEntry& entry, std::vector<u32>& pages,
                                          u64 frameIndex) {
    if (entry.failedPages.empty()) {
        return;
    }
    // Planning a page that is not going to be loaded would evict others to make room for it.
    std::erase_if(pages, [&](u32 pageIndex) {
        const auto it = entry.failedPages.find(pageIndex);
        return it != entry.failedPages.end() && frameIndex < it->second.retryFrame;
    });
}

void StreamingManager::cancelLoads(StreamedEntry& entry, const cyprisme::StreamPlan& plan) {
    for (const u32 pageIndex : plan.pagesToCancel) {
        if (entry.asyncLoader.cancelPending(pageIndex)) { // false: being decoded, it will complete
            entry.pagesInFlight.erase(pageIndex);
            entry.streamer.markPageLoadCancelled(pageIndex);
        }
    }
}

u32 StreamingManager::installCompletions(StreamedEntry& entry, u64 frameIndex,
                                         std::unordered_set<u32>* outstanding,
                                         std::string* firstError) {
    std::vector<cyprisme::PageLoadCompletion> done;
    entry.asyncLoader.pollCompletions(done);
    u32 installed = 0u;
    for (auto& comp : done) {
        entry.pagesInFlight.erase(comp.pageIndex);
        if (outstanding != nullptr) {
            outstanding->erase(comp.pageIndex);
        }
        if (!comp.status.isOk()) {
            entry.streamer.markPageFailed(comp.pageIndex, comp.status, frameIndex);
            notePageFailure(entry, comp.pageIndex, comp.status.message, frameIndex);
            if (firstError != nullptr && firstError->empty()) {
                *firstError =
                    "page " + std::to_string(comp.pageIndex) + ": " + comp.status.message;
            }
            continue;
        }
        entry.failedPages.erase(comp.pageIndex);
        const cyprisme::StreamingPageDesc* desc = entry.asset.findPageDesc(comp.pageIndex);
        if (entry.asset.findResidentPage(comp.pageIndex) == nullptr) {
            entry.asset.pages.push_back(std::move(comp.page));
        }
        entry.streamer.markPageLoaded(comp.pageIndex, desc != nullptr ? desc->uncompressedSize : 0ull,
                                      frameIndex);
        ++installed;
    }
    return installed;
}

void StreamingManager::refreshStats(const StreamedEntry& entry, const GpuScene& scene,
                                    u64 frameIndex) const {
    const auto ringStats = device_->stagingRingStats();
    StreamingStats& s = entry.lastStats;
    s.totalPages = static_cast<u32>(entry.asset.pageTable.size());
    s.residentPages = static_cast<u32>(entry.asset.pages.size());
    s.residentBytes = entry.streamer.residentBytes();
    s.budgetBytes = entry.streamer.budgetBytes();
    s.inFlightDecodeJobs = static_cast<u32>(entry.pagesInFlight.size());
    s.inFlightGpuTransfers = scene.pendingAsyncUploadCount();
    s.transferQueueSubmissions = ringStats.uploadSubmissions;
    s.stagingRingUploadedBytes = ringStats.totalUploadedBytes;
    s.rootPagePinned = entry.streamer.isPageResident(0u);
    s.pagesInBackoff = 0u;
    for (const auto& [pageIndex, failure] : entry.failedPages) {
        if (frameIndex < failure.retryFrame) {
            ++s.pagesInBackoff;
        }
    }
}

StreamingManager::StreamedEntry* StreamingManager::findEntry(MeshHandle mesh) noexcept {
    const auto it = entryByMesh_.find(mesh.index);
    if (it == entryByMesh_.end() || !entries_[it->second] || !(entries_[it->second]->mesh == mesh)) {
        return nullptr;
    }
    return entries_[it->second].get();
}

const StreamingManager::StreamedEntry* StreamingManager::findEntry(MeshHandle mesh) const noexcept {
    const auto it = entryByMesh_.find(mesh.index);
    if (it == entryByMesh_.end() || !entries_[it->second] || !(entries_[it->second]->mesh == mesh)) {
        return nullptr;
    }
    return entries_[it->second].get();
}

void StreamingManager::pollGpuDagCut(const StreamedEntry& entry) const noexcept {
    if (device_ == nullptr || entry.dagCutPendingTimeline == 0ull ||
        !device_->isTimelineComplete(rhi::QueueType::Graphics, entry.dagCutPendingTimeline)) {
        return;
    }
    u32 gpuSelectedCount = 0u;
    if (device_->readBuffer(entry.outCountBuf, &gpuSelectedCount, sizeof(u32)).isOk()) {
        entry.lastStats.gpuSelectedGroups = gpuSelectedCount;
    }
    entry.dagCutPendingTimeline = 0ull;
}

Status StreamingManager::applyPlanSync(StreamedEntry& entry, const cyprisme::StreamPlan& plan,
                                       u64 frameIndex, u32& outLoaded) {
    outLoaded = 0u;
    // 1. In-memory bytes or memory-mapped file: Cyprisme's synchronous helper.
    cyprisme::ByteSpan fileBytes{entry.serializedBytes.data(), entry.serializedBytes.size()};
    if (fileBytes.size() == 0u) {
        if (const auto mapped =
                std::dynamic_pointer_cast<const cyprisme::MappedFilePageIoBackend>(entry.ioBackend)) {
            fileBytes = mapped->mappedBytes();
        }
    }
    if (fileBytes.size() > 0u) {
        // The evictions, then one page at a time (the order of applyPlanFromMemory): a page that
        // fails is recorded and neither hides the pages after it nor the evictions already done.
        cyprisme::StreamPlan step{};
        step.pagesToEvict = plan.pagesToEvict;
        (void)entry.streamer.applyPlanFromMemory(fileBytes, entry.asset, step, frameIndex);
        step.pagesToEvict.clear();
        std::string firstFailure;
        for (const u32 loadIdx : plan.pagesToLoad) {
            step.pagesToLoad.assign(1u, loadIdx);
            const cyprisme::Status loadSt =
                entry.streamer.applyPlanFromMemory(fileBytes, entry.asset, step, frameIndex);
            if (loadSt.isOk()) {
                entry.failedPages.erase(loadIdx);
                ++outLoaded;
                continue;
            }
            notePageFailure(entry, loadIdx, loadSt.message, frameIndex);
            if (firstFailure.empty()) {
                firstFailure = "page " + std::to_string(loadIdx) + ": " + loadSt.message;
            }
        }
        if (!firstFailure.empty()) {
            return Status::error(StatusCode::IoError,
                                 "PageStreamer::applyPlanFromMemory failed: " + firstFailure);
        }
        return Status::ok();
    }
    if (!entry.ioBackend) {
        return Status::error(StatusCode::InvalidArgument,
                             "Streamed mesh has neither serialized bytes nor an I/O backend");
    }

    // 2. Generic I/O backend (FilePageIoBackend, custom backends): evict, then decode the requested
    //    pages synchronously through the AsyncPageLoader (pumped on this thread).
    for (const u32 evictIdx : plan.pagesToEvict) {
        if (evictIdx == 0u) continue; // Root Page 0 is always pinned
        if (entry.asyncLoader.cancelPending(evictIdx)) {
            entry.pagesInFlight.erase(evictIdx);
        }
        entry.streamer.markPageEvicted(evictIdx);
        entry.asset.pages.erase(std::remove_if(entry.asset.pages.begin(), entry.asset.pages.end(),
                                               [evictIdx](const cyprisme::MeshletPageData& p) {
                                                   return p.pageIndex == evictIdx;
                                               }),
                                entry.asset.pages.end());
    }
    std::unordered_set<u32> outstanding;
    for (const u32 loadIdx : plan.pagesToLoad) {
        if (entry.streamer.isPageResident(loadIdx)) continue;
        cyprisme::PageLoadRequest req{};
        req.pageIndex = loadIdx;
        req.priority = 0xFFFFFFFFu; // synchronous request: ahead of background prefetches
        if (entry.asyncLoader.enqueue(req)) {
            entry.pagesInFlight.insert(loadIdx);
        }
        outstanding.insert(loadIdx);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::string firstError;
    while (!outstanding.empty()) {
        const bool pumped = entry.asyncLoader.pumpOne();
        outLoaded += installCompletions(entry, frameIndex, &outstanding, &firstError);
        if (outstanding.empty()) break;
        if (std::chrono::steady_clock::now() > deadline) {
            // The pages still decoding are installed by a later update (installCompletions).
            return Status::error(StatusCode::IoError,
                                 "Timed out decoding streamed pages through the I/O backend");
        }
        if (!pumped) {
            std::this_thread::yield(); // the background worker owns the remaining jobs
        }
    }
    if (!firstError.empty()) {
        return Status::error(StatusCode::IoError, "Streamed page load failed: " + firstError);
    }
    return Status::ok();
}

Status StreamingManager::finishRegisterEntry(GpuScene& scene, std::unique_ptr<StreamedEntry> entry,
                                             const cyprisme::PageStreamerConfig& config) {
    entry->streamer.configure(entry->asset, config);
    entry->scratch.reserveForAsset(entry->asset);

    if (entry->ioBackend) {
        entry->asyncLoader.initialize(entry->ioBackend, entry->asset);
        startPageDecoding(*entry);
    }

    auto makeBuf = [&](u64 bytes, rhi::MemoryUsage mem, const char* name,
                       rhi::BufferHandle& dst) -> Status {
        rhi::BufferDesc bd{};
        bd.size = alignUp(std::max<u64>(64ull, bytes), 64ull);
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc;
        bd.memory = mem;
        bd.debugName = name;
        auto res = device_->createBuffer(bd);
        if (!res) {
            return res.status();
        }
        dst = res.value();
        return Status::ok();
    };

    const u64 groupCount = std::max<u64>(1ull, entry->asset.dagGroups.size());
    const u64 pageCount = std::max<u64>(1ull, entry->asset.pageTable.size());

    // A failed registration leaves nothing behind: the decoding started above is stopped and the
    // buffers created so far are released.
    auto fail = [&](const Status& why) {
        releaseEntry(*entry);
        return why;
    };

    const std::vector<u32>& creators = entry->asset.dagTraversal.nodeCreatedByGroup;
    Status st = makeBuf(std::max<u64>(1ull, creators.size()) * sizeof(u32), rhi::MemoryUsage::GpuOnly,
                        "Cyveyl.DagNodeCreators", entry->nodeCreatorsBuf);
    if (!st.isOk()) return fail(st);
    if (!creators.empty()) {
        st = device_->uploadBuffer(entry->nodeCreatorsBuf, creators.data(),
                                   creators.size() * sizeof(u32));
        if (!st.isOk()) return fail(st);
    }
    st = makeBuf((groupCount + 31ull) / 32ull * sizeof(u32), rhi::MemoryUsage::CpuToGpu,
                 "Cyveyl.DagOpenableGroups", entry->openableGroupsBuf);
    if (!st.isOk()) return fail(st);

    st = makeBuf(pageCount * sizeof(u32), rhi::MemoryUsage::CpuToGpu, "Cyveyl.ResidentPageMask",
                 entry->residentMaskBuf);
    if (!st.isOk()) return fail(st);
    st = makeBuf(std::max<u64>(64ull, entry->asset.dagNodes.size()) * sizeof(u32),
                 rhi::MemoryUsage::GpuToCpu, "Cyveyl.DagCutOutGroups", entry->outGroupsBuf);
    if (!st.isOk()) return fail(st);
    st = makeBuf(16ull, rhi::MemoryUsage::GpuToCpu, "Cyveyl.DagCutOutCount", entry->outCountBuf);
    if (!st.isOk()) return fail(st);
    st = makeBuf(pageCount * sizeof(u32), rhi::MemoryUsage::GpuToCpu, "Cyveyl.DagCutReqPages",
                 entry->outReqFlagsBuf);
    if (!st.isOk()) return fail(st);
    st = makeBuf(sizeof(DagCutParamsGpu), rhi::MemoryUsage::CpuToGpu, "Cyveyl.DagCutParams",
                 entry->paramsBuf);
    if (!st.isOk()) return fail(st);

    entry->lastStats.totalPages = static_cast<u32>(entry->asset.pageTable.size());
    entry->lastStats.residentPages = static_cast<u32>(entry->asset.pages.size());
    entry->lastStats.residentBytes = entry->streamer.residentBytes();
    entry->lastStats.budgetBytes = entry->streamer.budgetBytes();
    entry->lastStats.rootPagePinned = entry->streamer.isPageResident(0u);

    const MeshHandle mesh = entry->mesh;
    // Registered before (or a previous mesh of this slot): release that entry, its decoding
    // thread and buffers, instead of leaving it unreachable until shutdown().
    removeEntryOfMeshIndex(mesh.index);
    entryByMesh_[mesh.index] = entries_.size();
    entries_.push_back(std::move(entry));
    st = scene.updateStreamedMesh(mesh, entries_.back()->asset, "StreamedRootInit");
    if (!st.isOk()) {
        removeEntryOfMeshIndex(mesh.index);
    }
    return st;
}

Status StreamingManager::registerStreamedMesh(GpuScene& scene, MeshHandle mesh,
                                              cyprisme::CyprismeAsset initialAsset,
                                              std::vector<u8> serializedCyprismeBytes,
                                              const cyprisme::PageStreamerConfig& config) {
    if (device_ == nullptr || !mesh.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "StreamingManager not initialized or invalid MeshHandle");
    }

    auto entry = std::make_unique<StreamedEntry>();
    entry->mesh = mesh;
    entry->asset = std::move(initialAsset);
    entry->serializedBytes = std::move(serializedCyprismeBytes);
    if (!entry->serializedBytes.empty()) {
        cyprisme::ByteSpan span{entry->serializedBytes.data(), entry->serializedBytes.size()};
        auto ioRes = cyprisme::MemoryPageIoBackend::create(span);
        if (!ioRes.isOk()) {
            return Status::error(StatusCode::IoError,
                                 "MemoryPageIoBackend::create failed: " + ioRes.status().message);
        }
        entry->ioBackend = ioRes.value();
    }
    return finishRegisterEntry(scene, std::move(entry), config);
}

Status StreamingManager::registerStreamedMeshFromFile(GpuScene& scene, MeshHandle mesh,
                                                      cyprisme::CyprismeAsset initialAsset,
                                                      const std::filesystem::path& cyprismeFilePath,
                                                      const cyprisme::PageStreamerConfig& config) {
    if (device_ == nullptr || !mesh.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "StreamingManager not initialized or invalid MeshHandle");
    }

    auto entry = std::make_unique<StreamedEntry>();
    entry->mesh = mesh;
    entry->asset = std::move(initialAsset);
    std::string failure;
    entry->ioBackend = openPageFile(cyprismeFilePath, failure);
    if (entry->ioBackend == nullptr) {
        return Status::error(StatusCode::IoError, "FilePageIoBackend::create failed: " + failure);
    }
    return finishRegisterEntry(scene, std::move(entry), config);
}

Status StreamingManager::updateMeshStreaming(GpuScene& scene, MeshHandle mesh,
                                             const cyskalyr::DVec3& instanceWorldPos,
                                             const Camera& camera, u64 frameIndex,
                                             f32 maxErrorPixels) {
    return updateMeshStreaming(scene, mesh, instanceWorldPos, cyskalyr::Quat::identity(),
                               cyskalyr::Vec3{1.0f, 1.0f, 1.0f}, camera, frameIndex,
                               maxErrorPixels);
}

Status StreamingManager::updateMeshStreaming(GpuScene& scene, MeshHandle mesh,
                                             const cyskalyr::DVec3& instanceWorldPos,
                                             const cyskalyr::Quat& instanceRotation,
                                             const cyskalyr::Vec3& instanceScale,
                                             const Camera& camera, u64 frameIndex,
                                             f32 maxErrorPixels) {
    CYVEYL_TRACE_SCOPE("Cyveyl.StreamingManager.updateMeshStreaming");
    auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr) {
        return Status::error(StatusCode::NotFound, "Streamed mesh not registered");
    }

    // Camera position in mesh-local space (double-precision LWC subtraction inside)
    const MeshLocalView localView =
        meshLocalView(camera, instanceWorldPos, instanceRotation, instanceScale);
    const cyskalyr::Vec3 camLocal = localView.cameraLocal;

    // 1. GPU DagCutGpu.slang compute selection (validates the GPU DAG cut + feedback path).
    //    Never waited on: the previous dispatch is polled and a new one is only issued once its
    //    outputs (and the host-written inputs it reads) are no longer in use by the GPU.
    pollGpuDagCut(*entry);
    const u32 pageCount = static_cast<u32>(std::max<usize>(1u, entry->asset.pageTable.size()));
    const auto dagBuf = scene.dagNodesBuffer(mesh);
    // A file without its DagTraversal section has no group per node: the CPU cut alone selects.
    if (dagCutPipeline_.valid() && dagBuf.valid() && !entry->asset.dagNodes.empty() &&
        entry->asset.dagTraversal.nodeCreatedByGroup.size() == entry->asset.dagNodes.size() &&
        entry->dagCutPendingTimeline == 0ull) {
        std::vector<u32> maskU32(pageCount, 0u);
        const auto& maskU8 = entry->streamer.residencyMask();
        for (u32 i = 0u; i < pageCount && i < maskU8.size(); ++i) {
            maskU32[i] = maskU8[i] ? 1u : 0u;
        }
        Status upSt = device_->uploadBuffer(entry->residentMaskBuf, maskU32.data(),
                                            maskU32.size() * sizeof(u32));
        if (!upSt.isOk()) return upSt;
        cyprisme::computeOpenableGroups(entry->asset, maskU8, entry->openableGroupBits);
        if (!entry->openableGroupBits.empty()) {
            upSt = device_->uploadBuffer(entry->openableGroupsBuf, entry->openableGroupBits.data(),
                                         entry->openableGroupBits.size() * sizeof(u32));
            if (!upSt.isOk()) return upSt;
        }

        DagCutParamsGpu dp{};
        dp.dagNodesAddr = device_->getBufferDeviceAddress(dagBuf);
        dp.nodeCreatedByGroupAddr = device_->getBufferDeviceAddress(entry->nodeCreatorsBuf);
        dp.openableGroupBitsAddr = device_->getBufferDeviceAddress(entry->openableGroupsBuf);
        dp.residentPageMaskAddr = device_->getBufferDeviceAddress(entry->residentMaskBuf);
        dp.outSelectedGroupIdsAddr = device_->getBufferDeviceAddress(entry->outGroupsBuf);
        dp.outSelectedCountAddr = device_->getBufferDeviceAddress(entry->outCountBuf);
        dp.outRequestedPageFlagsAddr = device_->getBufferDeviceAddress(entry->outReqFlagsBuf);
        dp.cameraLocalAndScale = {camLocal.x, camLocal.y, camLocal.z, localView.projectionScale};
        dp.maxErrorPixels = maxErrorPixels;
        dp.nearDistance = localView.nearDistance;
        dp.dagNodeCount = static_cast<u32>(entry->asset.dagNodes.size());
        dp.pageCount = pageCount;
        dp.dagGroupCount = static_cast<u32>(entry->asset.dagGroups.size());
        upSt = device_->uploadBuffer(entry->paramsBuf, &dp, sizeof(dp));
        if (!upSt.isOk()) return upSt;

        graph::RenderGraph rg;
        rhi::BufferDesc dummy{};
        const auto rgCnt = rg.importBuffer("DagCutCnt", entry->outCountBuf, dummy);
        const auto rgReq = rg.importBuffer("DagCutReq", entry->outReqFlagsBuf, dummy);
        const auto rgOut = rg.importBuffer("DagCutOut", entry->outGroupsBuf, dummy);

        const rhi::BufferHandle outCountBuf = entry->outCountBuf;
        const rhi::BufferHandle outReqFlagsBuf = entry->outReqFlagsBuf;
        rg.addPass(
            "DagCutClear", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.writeBuffer(rgCnt, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
                b.writeBuffer(rgReq, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
            },
            [outCountBuf, outReqFlagsBuf, pageCount](const graph::RenderGraphContext&,
                                                     rhi::CommandList& cmd) {
                cmd.fillBuffer(outCountBuf, 0ull, 16ull, 0u);
                cmd.fillBuffer(outReqFlagsBuf, 0ull, pageCount * sizeof(u32), 0u);
            });

        const u64 paramsAddr = device_->getBufferDeviceAddress(entry->paramsBuf);
        const u32 dagNodeCount = static_cast<u32>(entry->asset.dagNodes.size());
        rg.addPass(
            "DagCutGpuSelect", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.writeBuffer(rgCnt, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgReq, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgOut, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, paramsAddr, dagNodeCount](const graph::RenderGraphContext&,
                                             rhi::CommandList& cmd) {
                DagCutPushGpu push{paramsAddr};
                cmd.bindComputePipeline(dagCutPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((dagNodeCount + 63u) / 64u, 1u, 1u);
            });

        Status st = rg.compile(device_);
        if (!st.isOk()) return st;
        auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
        if (!cmdRes) return cmdRes.status();
        auto allocs = rg.execute(*device_, *cmdRes.value());
        if (!allocs) return allocs.status();
        const bool hasTransients = !allocs.value().textures.empty() ||
                                   !allocs.value().buffers.empty() ||
                                   !allocs.value().memoryBlocks.empty();
        if (hasTransients) {
            // Not expected (all resources are imported): keep transient lifetimes correct.
            st = device_->submitAndWait(cmdRes.takeValue());
            allocs.value().release(*device_);
            if (!st.isOk()) return st;
            pollGpuDagCut(*entry);
        } else {
            auto tlRes = device_->submit(cmdRes.takeValue());
            if (!tlRes) return tlRes.status();
            entry->dagCutPendingTimeline = tlRes.value();
        }
    }

    // Pages decoded in the background since the last update (asynchronous updates of this mesh,
    // or a synchronous load that timed out): take them before planning.
    const u32 lateInstalled = installCompletions(*entry, frameIndex);
    if (lateInstalled > 0u) {
        entry->lastStats.totalLoads += lateInstalled;
        entry->gpuUploadPending = true;
    }

    // 2. Run zero-allocation cyprisme::selectDagCut + PageStreamer LRU plan under strict VRAM budget
    cyprisme::DagViewParams view{};
    view.cameraLocalPos = camLocal;
    view.projectionScale = localView.projectionScale;
    view.maxErrorPixels = maxErrorPixels;
    view.nearDistance = localView.nearDistance;
    view.residentPageMask = entry->streamer.residencyMask().data();
    view.residentPageMaskSize = static_cast<u32>(entry->streamer.residencyMask().size());

    entry->scratch.clear();
    cyprisme::selectDagCut(entry->asset, view, entry->scratch);

    // The missing pages of the view. Those in memory that it uses go to planFrame() as usedPages.
    std::vector<u32> requestedPages = entry->scratch.requestedPages;

    dropPagesInBackoff(*entry, requestedPages, frameIndex);

    const cyprisme::StreamPlan plan =
        entry->streamer.planFrame(entry->asset, requestedPages, entry->scratch.usedPages, frameIndex,
                                  entry->scratch.pagePriorities);

    Status applySt = Status::ok();
    cancelLoads(*entry, plan);
    if (!plan.pagesToEvict.empty() || !plan.pagesToLoad.empty()) {
        // File-registered meshes have no serialized bytes: go through the mapped file / backend.
        u32 loaded = 0u;
        applySt = applyPlanSync(*entry, plan, frameIndex, loaded);
        entry->lastStats.totalLoads += loaded;
        entry->lastStats.totalEvictions += static_cast<u32>(plan.pagesToEvict.size());
        // Even a plan that failed half-way changed entry.asset and the streamer (evictions, the
        // pages before the failing one): the GPU streams and the cut have to follow them.
        entry->gpuUploadPending = true;
    }

    // One upload of a mesh at a time: each one sends the whole mesh, and one overtaken by the next
    // would be thrown away. The changes made meanwhile go together in the following one.
    (void)scene.pollAsyncMeshUploads();
    if (entry->gpuUploadPending && !scene.hasPendingUpload(mesh)) {
        Status upSt = scene.updateStreamedMesh(mesh, entry->asset, "StreamedMeshUpdated");
        if (!upSt.isOk()) {
            return upSt; // gpuUploadPending stays set: the next update uploads again
        }
        entry->gpuUploadPending = false;

        // Re-select crack-free cut with updated residency mask
        view.residentPageMask = entry->streamer.residencyMask().data();
        view.residentPageMaskSize = static_cast<u32>(entry->streamer.residencyMask().size());
        entry->scratch.clear();
        cyprisme::selectDagCut(entry->asset, view, entry->scratch);
    }

    // While a change waits for the upload in flight, the scene keeps the cut made for that upload: the
    // new one names pages that it does not bring.
    if (!entry->gpuUploadPending) {
        scene.setMeshActiveCut(mesh, entry->scratch.selectedClusters);
    }

    entry->lastStats.selectedClusters = static_cast<u32>(entry->scratch.selectedClusters.size());
    refreshStats(*entry, scene, frameIndex);
    return applySt;
}

Status StreamingManager::updateMeshStreamingAsync(GpuScene& scene, MeshHandle mesh,
                                                  const cyskalyr::DVec3& instanceWorldPos,
                                                  const Camera& camera, u64 frameIndex,
                                                  f32 maxErrorPixels) {
    return updateMeshStreamingAsync(scene, mesh, instanceWorldPos, cyskalyr::Quat::identity(),
                                    cyskalyr::Vec3{1.0f, 1.0f, 1.0f}, camera, frameIndex,
                                    maxErrorPixels);
}

Status StreamingManager::updateMeshStreamingAsync(GpuScene& scene, MeshHandle mesh,
                                                  const cyskalyr::DVec3& instanceWorldPos,
                                                  const cyskalyr::Quat& instanceRotation,
                                                  const cyskalyr::Vec3& instanceScale,
                                                  const Camera& camera, u64 frameIndex,
                                                  f32 maxErrorPixels) {
    CYVEYL_TRACE_SCOPE("Cyveyl.StreamingManager.updateMeshStreamingAsync");
    auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr) {
        return Status::error(StatusCode::NotFound, "Streamed mesh not registered");
    }

    // 1. Non-blocking poll: swap any finished dedicated Transfer queue uploads into GpuScene
    (void)scene.pollAsyncMeshUploads();

    decodePagesHere(*entry); // no executor and no library thread: decode here

    // 2. Non-blocking poll: install pages decoded by cyprisme::AsyncPageLoader background worker
    //    (a page that failed is recorded and held back, see notePageFailure)
    const u32 newlyInstalled = installCompletions(*entry, frameIndex);
    entry->lastStats.asyncWorkerLoads += newlyInstalled;
    entry->lastStats.totalLoads += newlyInstalled;

    // 3. Evaluate crack-free DAG cut in mesh-local space (double-precision LWC subtraction inside)
    const MeshLocalView localView =
        meshLocalView(camera, instanceWorldPos, instanceRotation, instanceScale);

    cyprisme::DagViewParams view{};
    view.cameraLocalPos = localView.cameraLocal;
    view.projectionScale = localView.projectionScale;
    view.maxErrorPixels = maxErrorPixels;
    view.nearDistance = localView.nearDistance;
    view.residentPageMask = entry->streamer.residencyMask().data();
    view.residentPageMaskSize = static_cast<u32>(entry->streamer.residencyMask().size());

    entry->scratch.clear();
    cyprisme::selectDagCut(entry->asset, view, entry->scratch);

    std::vector<u32> requestedPages = entry->scratch.requestedPages;

    dropPagesInBackoff(*entry, requestedPages, frameIndex);

    // 4. Plan LRU evictions & background page loads strictly within VRAM byte budget
    const cyprisme::StreamPlan plan =
        entry->streamer.planFrame(entry->asset, requestedPages, entry->scratch.usedPages, frameIndex,
                                  entry->scratch.pagePriorities);

    cancelLoads(*entry, plan);
    bool residencyChanged = (newlyInstalled > 0u);
    if (!plan.pagesToEvict.empty()) {
        for (const u32 evictIdx : plan.pagesToEvict) {
            if (evictIdx == 0u) continue; // Root Page 0 is always pinned
            if (entry->asyncLoader.cancelPending(evictIdx)) {
                entry->pagesInFlight.erase(evictIdx);
            }
            entry->streamer.markPageEvicted(evictIdx);
            entry->asset.pages.erase(
                std::remove_if(entry->asset.pages.begin(), entry->asset.pages.end(),
                               [evictIdx](const cyprisme::MeshletPageData& p) {
                                   return p.pageIndex == evictIdx;
                               }),
                entry->asset.pages.end());
            ++entry->lastStats.totalEvictions;
            residencyChanged = true;
        }
    }

    // Enqueue requested pages onto background worker (non-blocking, deduplicated)
    for (usize i = 0; i < plan.pagesToLoad.size(); ++i) {
        const u32 loadIdx = plan.pagesToLoad[i];
        cyprisme::PageLoadRequest req{};
        req.pageIndex = loadIdx;
        req.priority = plan.loadPriorities[i];
        req.skipShadingAttributes = false;
        if (entry->asyncLoader.enqueue(req)) {
            entry->pagesInFlight.insert(loadIdx);
        }
    }

    // 5. If resident pages changed, launch a 100% asynchronous Transfer-queue staging ring upload,
    //    once the previous one of this mesh landed (see updateMeshStreaming()).
    entry->gpuUploadPending = entry->gpuUploadPending || residencyChanged;
    if (entry->gpuUploadPending && !scene.hasPendingUpload(mesh)) {
        auto upRes =
            scene.beginAsyncStreamedMeshUpload(mesh, entry->asset, "StreamedMeshAsyncTransfer");
        if (!upRes) {
            return upRes.status(); // gpuUploadPending stays set: the next update uploads again
        }
        entry->gpuUploadPending = false;
        // Re-select crack-free cut matching updated residency mask
        view.residentPageMask = entry->streamer.residencyMask().data();
        view.residentPageMaskSize = static_cast<u32>(entry->streamer.residencyMask().size());
        entry->scratch.clear();
        cyprisme::selectDagCut(entry->asset, view, entry->scratch);
    }

    // While a change waits for the upload in flight, the scene keeps the cut made for that upload: the
    // new one names pages that it does not bring.
    if (!entry->gpuUploadPending) {
        scene.setMeshActiveCut(mesh, entry->scratch.selectedClusters);
    }

    entry->lastStats.selectedClusters = static_cast<u32>(entry->scratch.selectedClusters.size());
    refreshStats(*entry, scene, frameIndex);
    return Status::ok();
}

Status StreamingManager::waitForAsyncStreamingIdle(GpuScene& scene, MeshHandle mesh, u64 frameIndex,
                                                   u32 maxWaitMs) {
    CYVEYL_TRACE_SCOPE("Cyveyl.StreamingManager.waitForAsyncStreamingIdle");
    auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr) {
        return Status::error(StatusCode::NotFound, "Streamed mesh not registered");
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(maxWaitMs);
    for (;;) {
        decodePagesHere(*entry);
        const u32 installed = installCompletions(*entry, frameIndex);
        if (installed > 0u) {
            entry->lastStats.asyncWorkerLoads += installed;
            entry->lastStats.totalLoads += installed;
            entry->gpuUploadPending = true;
        }
        if (entry->gpuUploadPending && !scene.hasPendingUpload(mesh)) {
            auto upRes =
                scene.beginAsyncStreamedMeshUpload(mesh, entry->asset, "StreamedMeshAsyncFlush");
            if (!upRes) {
                return upRes.status();
            }
            entry->gpuUploadPending = false;
        }
        (void)scene.pollAsyncMeshUploads();
        // pagesInFlight, not asyncLoader.pendingCount(): a page being decoded has left the queue
        // and is not idle yet.
        if (entry->pagesInFlight.empty() && !entry->gpuUploadPending &&
            scene.pendingAsyncUploadCount() == 0u) {
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            refreshStats(*entry, scene, frameIndex);
            return Status::error(StatusCode::Timeout,
                                 "waitForAsyncStreamingIdle: pages or uploads still on their way");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    refreshStats(*entry, scene, frameIndex);
    return Status::ok();
}

StreamingStats StreamingManager::stats(MeshHandle mesh) const noexcept {
    if (const auto* e = findEntry(mesh)) {
        pollGpuDagCut(*e);
        return e->lastStats;
    }
    return {};
}

} // namespace cyveyl::scene
