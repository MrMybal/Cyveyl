#include "debug/Trace.h"
#include "cyveyl/scene/StreamingManager.h"

#include "cyveyl/graph/RenderGraph.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>
#include <unordered_set>

namespace cyveyl::scene {

namespace {

struct DagCutParamsGpu {
    u64 dagNodesAddr = 0ull;
    u64 dagGroupsAddr = 0ull;
    u64 residentPageMaskAddr = 0ull;
    u64 outSelectedGroupIdsAddr = 0ull;
    u64 outSelectedCountAddr = 0ull;
    u64 outRequestedPageFlagsAddr = 0ull;
    cyskalyr::Vec4 cameraLocalAndScale{};
    f32 maxErrorPixels = 1.5f;
    f32 nearDistance = 5.0f; // cm
    u32 dagNodeCount = 0u;
    u32 pageCount = 0u;
};

struct DagCutPushGpu {
    u64 paramsAddr = 0ull;
};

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
        entry.asyncLoader.startWorker(); // standalone: one decode thread of the loader
    }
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
        e->asyncLoader.stopWorker();
        // GPU-safe: a DagCutGpu dispatch may still be in flight.
        for (rhi::BufferHandle* h : {&e->dagGroupsBuf, &e->residentMaskBuf, &e->outGroupsBuf,
                                     &e->outCountBuf, &e->outReqFlagsBuf, &e->paramsBuf}) {
            if (h->valid()) {
                device_->retireBuffer(*h);
            }
            *h = {};
        }
    }
    entries_.clear();
    entryByMesh_.clear();
    device_->destroyPipeline(dagCutPipeline_);
    dagCutPipeline_ = {};
    device_ = nullptr;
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
                                       u64 frameIndex) {
    // 1. In-memory bytes or memory-mapped file: Cyprisme's synchronous helper.
    cyprisme::ByteSpan fileBytes{entry.serializedBytes.data(), entry.serializedBytes.size()};
    if (fileBytes.size() == 0u) {
        if (const auto mapped =
                std::dynamic_pointer_cast<const cyprisme::MappedFilePageIoBackend>(entry.ioBackend)) {
            fileBytes = mapped->mappedBytes();
        }
    }
    if (fileBytes.size() > 0u) {
        const cyprisme::Status applySt =
            entry.streamer.applyPlanFromMemory(fileBytes, entry.asset, plan, frameIndex);
        if (!applySt.isOk()) {
            return Status::error(StatusCode::IoError,
                                 "PageStreamer::applyPlanFromMemory failed: " + applySt.message);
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
        entry.asyncLoader.cancelPending(evictIdx);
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
        (void)entry.asyncLoader.enqueue(req);
        outstanding.insert(loadIdx);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::vector<cyprisme::PageLoadCompletion> done;
    std::string firstError;
    while (!outstanding.empty()) {
        const bool pumped = entry.asyncLoader.pumpOne();
        done.clear();
        entry.asyncLoader.pollCompletions(done);
        for (auto& comp : done) {
            outstanding.erase(comp.pageIndex);
            if (!comp.status.isOk()) {
                if (firstError.empty()) {
                    firstError = "page " + std::to_string(comp.pageIndex) + ": " +
                                 comp.status.message;
                }
                continue;
            }
            u64 sz = 0ull;
            for (const auto& pd : entry.asset.pageTable) {
                if (pd.pageIndex == comp.pageIndex) {
                    sz = pd.uncompressedSize;
                    break;
                }
            }
            if (entry.asset.findResidentPage(comp.pageIndex) == nullptr) {
                entry.asset.pages.push_back(std::move(comp.page));
            }
            entry.streamer.markPageLoaded(comp.pageIndex, sz, frameIndex);
        }
        if (outstanding.empty()) break;
        if (std::chrono::steady_clock::now() > deadline) {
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

    Status st = makeBuf(groupCount * sizeof(cyprisme::gpu::GpuClusterGroup),
                        rhi::MemoryUsage::GpuOnly, "Cyveyl.DagGroups", entry->dagGroupsBuf);
    if (!st.isOk()) return st;
    if (!entry->asset.dagGroups.empty()) {
        st = device_->uploadBuffer(entry->dagGroupsBuf, entry->asset.dagGroups.data(),
                                   entry->asset.dagGroups.size() *
                                       sizeof(cyprisme::gpu::GpuClusterGroup));
        if (!st.isOk()) return st;
    }

    st = makeBuf(pageCount * sizeof(u32), rhi::MemoryUsage::CpuToGpu, "Cyveyl.ResidentPageMask",
                 entry->residentMaskBuf);
    if (!st.isOk()) return st;
    st = makeBuf(std::max<u64>(64ull, entry->asset.dagNodes.size()) * sizeof(u32),
                 rhi::MemoryUsage::GpuToCpu, "Cyveyl.DagCutOutGroups", entry->outGroupsBuf);
    if (!st.isOk()) return st;
    st = makeBuf(16ull, rhi::MemoryUsage::GpuToCpu, "Cyveyl.DagCutOutCount", entry->outCountBuf);
    if (!st.isOk()) return st;
    st = makeBuf(pageCount * sizeof(u32), rhi::MemoryUsage::GpuToCpu, "Cyveyl.DagCutReqPages",
                 entry->outReqFlagsBuf);
    if (!st.isOk()) return st;
    st = makeBuf(sizeof(DagCutParamsGpu), rhi::MemoryUsage::CpuToGpu, "Cyveyl.DagCutParams",
                 entry->paramsBuf);
    if (!st.isOk()) return st;

    entry->lastStats.totalPages = static_cast<u32>(entry->asset.pageTable.size());
    entry->lastStats.residentPages = static_cast<u32>(entry->asset.pages.size());
    entry->lastStats.residentBytes = entry->streamer.residentBytes();
    entry->lastStats.budgetBytes = entry->streamer.budgetBytes();
    entry->lastStats.rootPagePinned = entry->streamer.isPageResident(0u);

    const MeshHandle mesh = entry->mesh;
    entryByMesh_[mesh.index] = entries_.size();
    entries_.push_back(std::move(entry));
    return scene.updateStreamedMesh(mesh, entries_.back()->asset, "StreamedRootInit");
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
    const std::string pathStr = cyprismeFilePath.string();
    auto mapRes = cyprisme::MappedFilePageIoBackend::create(pathStr);
    if (mapRes.isOk()) {
        entry->ioBackend = mapRes.value();
    } else {
        auto fileRes = cyprisme::FilePageIoBackend::create(pathStr);
        if (!fileRes.isOk()) {
            return Status::error(StatusCode::IoError,
                                 "FilePageIoBackend::create failed: " + fileRes.status().message);
        }
        entry->ioBackend = fileRes.value();
    }
    return finishRegisterEntry(scene, std::move(entry), config);
}

Status StreamingManager::updateMeshStreaming(GpuScene& scene, MeshHandle mesh,
                                             const cyskalyr::DVec3& instanceWorldPos,
                                             const Camera& camera, u64 frameIndex,
                                             f32 maxErrorPixels) {
    CYVEYL_TRACE_SCOPE("Cyveyl.StreamingManager.updateMeshStreaming");
    auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr) {
        return Status::error(StatusCode::NotFound, "Streamed mesh not registered");
    }

    // Camera position in mesh-local space via double-precision LWC subtraction
    const cyskalyr::Vec3 camLocal =
        cyskalyr::toCameraRelative(camera.worldPosition(), instanceWorldPos);

    // 1. GPU DagCutGpu.slang compute selection (validates the GPU DAG cut + feedback path).
    //    Never waited on: the previous dispatch is polled and a new one is only issued once its
    //    outputs (and the host-written inputs it reads) are no longer in use by the GPU.
    pollGpuDagCut(*entry);
    const u32 pageCount = static_cast<u32>(std::max<usize>(1u, entry->asset.pageTable.size()));
    const auto dagBuf = scene.dagNodesBuffer(mesh);
    if (dagCutPipeline_.valid() && dagBuf.valid() && !entry->asset.dagNodes.empty() &&
        entry->dagCutPendingTimeline == 0ull) {
        std::vector<u32> maskU32(pageCount, 0u);
        const auto& maskU8 = entry->streamer.residencyMask();
        for (u32 i = 0u; i < pageCount && i < maskU8.size(); ++i) {
            maskU32[i] = maskU8[i] ? 1u : 0u;
        }
        Status upSt = device_->uploadBuffer(entry->residentMaskBuf, maskU32.data(),
                                            maskU32.size() * sizeof(u32));
        if (!upSt.isOk()) return upSt;

        DagCutParamsGpu dp{};
        dp.dagNodesAddr = device_->getBufferDeviceAddress(dagBuf);
        dp.dagGroupsAddr = device_->getBufferDeviceAddress(entry->dagGroupsBuf);
        dp.residentPageMaskAddr = device_->getBufferDeviceAddress(entry->residentMaskBuf);
        dp.outSelectedGroupIdsAddr = device_->getBufferDeviceAddress(entry->outGroupsBuf);
        dp.outSelectedCountAddr = device_->getBufferDeviceAddress(entry->outCountBuf);
        dp.outRequestedPageFlagsAddr = device_->getBufferDeviceAddress(entry->outReqFlagsBuf);
        dp.cameraLocalAndScale = {camLocal.x, camLocal.y, camLocal.z, camera.projectionScale()};
        dp.maxErrorPixels = maxErrorPixels;
        dp.nearDistance = camera.nearPlane();
        dp.dagNodeCount = static_cast<u32>(entry->asset.dagNodes.size());
        dp.pageCount = pageCount;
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

    // 2. Run zero-allocation cyprisme::selectDagCut + PageStreamer LRU plan under strict VRAM budget
    cyprisme::DagViewParams view{};
    view.cameraLocalPos = camLocal;
    view.projectionScale = camera.projectionScale();
    view.maxErrorPixels = maxErrorPixels;
    view.nearDistance = camera.nearPlane();
    view.residentPageMask = entry->streamer.residencyMask().data();
    view.residentPageMaskSize = static_cast<u32>(entry->streamer.residencyMask().size());

    entry->scratch.clear();
    cyprisme::selectDagCut(entry->asset, view, entry->scratch);

    // Collect pages needed by current cut + requested non-resident pages
    std::vector<u32> requestedPages = entry->scratch.requestedPages;
    for (const auto& c : entry->scratch.selectedClusters) {
        if (std::find(requestedPages.begin(), requestedPages.end(), c.pageIndex) ==
            requestedPages.end()) {
            requestedPages.push_back(c.pageIndex);
        }
    }

    const cyprisme::StreamPlan plan =
        entry->streamer.planFrame(entry->asset, requestedPages, frameIndex);

    if (!plan.pagesToEvict.empty() || !plan.pagesToLoad.empty()) {
        // File-registered meshes have no serialized bytes: go through the mapped file / backend.
        Status applySt = applyPlanSync(*entry, plan, frameIndex);
        if (!applySt.isOk()) {
            return applySt;
        }
        entry->lastStats.totalLoads += static_cast<u32>(plan.pagesToLoad.size());
        entry->lastStats.totalEvictions += static_cast<u32>(plan.pagesToEvict.size());

        Status upSt = scene.updateStreamedMesh(mesh, entry->asset, "StreamedMeshUpdated");
        if (!upSt.isOk()) {
            return upSt;
        }

        // Re-select crack-free cut with updated residency mask
        view.residentPageMask = entry->streamer.residencyMask().data();
        view.residentPageMaskSize = static_cast<u32>(entry->streamer.residencyMask().size());
        entry->scratch.clear();
        cyprisme::selectDagCut(entry->asset, view, entry->scratch);
    }

    scene.setMeshActiveCut(mesh, entry->scratch.selectedClusters);

    entry->lastStats.totalPages = static_cast<u32>(entry->asset.pageTable.size());
    entry->lastStats.residentPages = static_cast<u32>(entry->asset.pages.size());
    entry->lastStats.residentBytes = entry->streamer.residentBytes();
    entry->lastStats.budgetBytes = entry->streamer.budgetBytes();
    entry->lastStats.selectedClusters = static_cast<u32>(entry->scratch.selectedClusters.size());
    entry->lastStats.inFlightGpuTransfers = scene.pendingAsyncUploadCount();
    entry->lastStats.rootPagePinned = entry->streamer.isPageResident(0u);
    const auto ringStats = device_->stagingRingStats();
    entry->lastStats.transferQueueSubmissions = ringStats.uploadSubmissions;
    entry->lastStats.stagingRingUploadedBytes = ringStats.totalUploadedBytes;
    return Status::ok();
}

Status StreamingManager::updateMeshStreamingAsync(GpuScene& scene, MeshHandle mesh,
                                                  const cyskalyr::DVec3& instanceWorldPos,
                                                  const Camera& camera, u64 frameIndex,
                                                  f32 maxErrorPixels) {
    CYVEYL_TRACE_SCOPE("Cyveyl.StreamingManager.updateMeshStreamingAsync");
    auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr) {
        return Status::error(StatusCode::NotFound, "Streamed mesh not registered");
    }

    // 1. Non-blocking poll: swap any finished dedicated Transfer queue uploads into GpuScene
    (void)scene.pollAsyncMeshUploads();

    // 2. Non-blocking poll: install pages decoded by cyprisme::AsyncPageLoader background worker
    const u32 newlyInstalled =
        entry->asyncLoader.applyCompletions(entry->streamer, entry->asset, frameIndex);
    entry->lastStats.asyncWorkerLoads += newlyInstalled;
    entry->lastStats.totalLoads += newlyInstalled;

    // 3. Evaluate crack-free DAG cut in mesh-local space via double-precision LWC subtraction
    const cyskalyr::Vec3 camLocal =
        cyskalyr::toCameraRelative(camera.worldPosition(), instanceWorldPos);

    cyprisme::DagViewParams view{};
    view.cameraLocalPos = camLocal;
    view.projectionScale = camera.projectionScale();
    view.maxErrorPixels = maxErrorPixels;
    view.nearDistance = camera.nearPlane();
    view.residentPageMask = entry->streamer.residencyMask().data();
    view.residentPageMaskSize = static_cast<u32>(entry->streamer.residencyMask().size());

    entry->scratch.clear();
    cyprisme::selectDagCut(entry->asset, view, entry->scratch);

    std::vector<u32> requestedPages = entry->scratch.requestedPages;
    for (const auto& c : entry->scratch.selectedClusters) {
        if (std::find(requestedPages.begin(), requestedPages.end(), c.pageIndex) ==
            requestedPages.end()) {
            requestedPages.push_back(c.pageIndex);
        }
    }

    // 4. Plan LRU evictions & background page loads strictly within VRAM byte budget
    const cyprisme::StreamPlan plan =
        entry->streamer.planFrame(entry->asset, requestedPages, frameIndex);

    bool residencyChanged = (newlyInstalled > 0u);
    if (!plan.pagesToEvict.empty()) {
        for (const u32 evictIdx : plan.pagesToEvict) {
            if (evictIdx == 0u) continue; // Root Page 0 is always pinned
            entry->asyncLoader.cancelPending(evictIdx);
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
    u32 priority = static_cast<u32>(plan.pagesToLoad.size());
    for (const u32 loadIdx : plan.pagesToLoad) {
        cyprisme::PageLoadRequest req{};
        req.pageIndex = loadIdx;
        req.priority = priority > 0u ? priority-- : 0u;
        req.skipShadingAttributes = false;
        (void)entry->asyncLoader.enqueue(req);
    }

    // 5. If resident pages changed, launch a 100% asynchronous Transfer-queue staging ring upload!
    if (residencyChanged) {
        auto upRes =
            scene.beginAsyncStreamedMeshUpload(mesh, entry->asset, "StreamedMeshAsyncTransfer");
        if (!upRes) {
            return upRes.status();
        }
        // Re-select crack-free cut matching updated residency mask
        view.residentPageMask = entry->streamer.residencyMask().data();
        view.residentPageMaskSize = static_cast<u32>(entry->streamer.residencyMask().size());
        entry->scratch.clear();
        cyprisme::selectDagCut(entry->asset, view, entry->scratch);
    }

    scene.setMeshActiveCut(mesh, entry->scratch.selectedClusters);

    const auto ringStats = device_->stagingRingStats();
    entry->lastStats.totalPages = static_cast<u32>(entry->asset.pageTable.size());
    entry->lastStats.residentPages = static_cast<u32>(entry->asset.pages.size());
    entry->lastStats.residentBytes = entry->streamer.residentBytes();
    entry->lastStats.budgetBytes = entry->streamer.budgetBytes();
    entry->lastStats.selectedClusters = static_cast<u32>(entry->scratch.selectedClusters.size());
    entry->lastStats.inFlightDecodeJobs = static_cast<u32>(entry->asyncLoader.pendingCount());
    entry->lastStats.inFlightGpuTransfers = scene.pendingAsyncUploadCount();
    entry->lastStats.transferQueueSubmissions = ringStats.uploadSubmissions;
    entry->lastStats.stagingRingUploadedBytes = ringStats.totalUploadedBytes;
    entry->lastStats.rootPagePinned = entry->streamer.isPageResident(0u);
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
    while (std::chrono::steady_clock::now() < deadline) {
        const u32 installed =
            entry->asyncLoader.applyCompletions(entry->streamer, entry->asset, frameIndex);
        if (installed > 0u) {
            entry->lastStats.asyncWorkerLoads += installed;
            entry->lastStats.totalLoads += installed;
            auto upRes =
                scene.beginAsyncStreamedMeshUpload(mesh, entry->asset, "StreamedMeshAsyncFlush");
            if (!upRes) {
                return upRes.status();
            }
        }
        (void)scene.pollAsyncMeshUploads();
        if (entry->asyncLoader.pendingCount() == 0u && scene.pendingAsyncUploadCount() == 0u) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto ringStats = device_->stagingRingStats();
    entry->lastStats.residentPages = static_cast<u32>(entry->asset.pages.size());
    entry->lastStats.residentBytes = entry->streamer.residentBytes();
    entry->lastStats.inFlightDecodeJobs = static_cast<u32>(entry->asyncLoader.pendingCount());
    entry->lastStats.inFlightGpuTransfers = scene.pendingAsyncUploadCount();
    entry->lastStats.transferQueueSubmissions = ringStats.uploadSubmissions;
    entry->lastStats.stagingRingUploadedBytes = ringStats.totalUploadedBytes;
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
