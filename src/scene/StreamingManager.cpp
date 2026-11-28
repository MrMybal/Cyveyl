#include "cyveyl/scene/StreamingManager.h"

#include "cyveyl/graph/RenderGraph.h"

#include <algorithm>
#include <cstring>

namespace cyveyl::scene {

namespace {

struct DagCutParamsGpu {
    u64 dagNodesAddr = 0ull;
    u64 dagGroupsAddr = 0ull;
    u64 residentPageMaskAddr = 0ull;
    u64 outSelectedGroupIdsAddr = 0ull;
    u64 outSelectedCountAddr = 0ull;
    u64 outRequestedPageFlagsAddr = 0ull;
    cyprisme::Vec4 cameraLocalAndScale{};
    f32 maxErrorPixels = 1.5f;
    f32 nearDistance = 0.05f;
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

void StreamingManager::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    for (auto& e : entries_) {
        device_->destroyBuffer(e.dagGroupsBuf);
        device_->destroyBuffer(e.residentMaskBuf);
        device_->destroyBuffer(e.outGroupsBuf);
        device_->destroyBuffer(e.outCountBuf);
        device_->destroyBuffer(e.outReqFlagsBuf);
        device_->destroyBuffer(e.paramsBuf);
    }
    entries_.clear();
    device_->destroyPipeline(dagCutPipeline_);
    dagCutPipeline_ = {};
    device_ = nullptr;
}

StreamingManager::StreamedEntry* StreamingManager::findEntry(MeshHandle mesh) noexcept {
    for (auto& e : entries_) {
        if (e.mesh == mesh) {
            return &e;
        }
    }
    return nullptr;
}

const StreamingManager::StreamedEntry* StreamingManager::findEntry(MeshHandle mesh) const noexcept {
    for (const auto& e : entries_) {
        if (e.mesh == mesh) {
            return &e;
        }
    }
    return nullptr;
}

Status StreamingManager::registerStreamedMesh(GpuScene& scene, MeshHandle mesh,
                                              cyprisme::CyprismeAsset initialAsset,
                                              std::vector<u8> serializedCyprismeBytes,
                                              const cyprisme::PageStreamerConfig& config) {
    if (device_ == nullptr || !mesh.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "StreamingManager not initialized or invalid MeshHandle");
    }

    StreamedEntry entry;
    entry.mesh = mesh;
    entry.asset = std::move(initialAsset);
    entry.serializedBytes = std::move(serializedCyprismeBytes);
    entry.streamer.configure(entry.asset, config);
    entry.scratch.reserveForAsset(entry.asset);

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

    const u64 groupCount = std::max<u64>(1ull, entry.asset.dagGroups.size());
    const u64 pageCount = std::max<u64>(1ull, entry.asset.pageTable.size());

    Status st = makeBuf(groupCount * sizeof(cyprisme::gpu::GpuClusterGroup),
                        rhi::MemoryUsage::GpuOnly, "Cyveyl.DagGroups", entry.dagGroupsBuf);
    if (!st.isOk()) return st;
    if (!entry.asset.dagGroups.empty()) {
        st = device_->uploadBuffer(entry.dagGroupsBuf, entry.asset.dagGroups.data(),
                                   entry.asset.dagGroups.size() *
                                       sizeof(cyprisme::gpu::GpuClusterGroup));
        if (!st.isOk()) return st;
    }

    st = makeBuf(pageCount * sizeof(u32), rhi::MemoryUsage::CpuToGpu, "Cyveyl.ResidentPageMask",
                 entry.residentMaskBuf);
    if (!st.isOk()) return st;
    st = makeBuf(std::max<u64>(64ull, entry.asset.dagNodes.size()) * sizeof(u32),
                 rhi::MemoryUsage::GpuToCpu, "Cyveyl.DagCutOutGroups", entry.outGroupsBuf);
    if (!st.isOk()) return st;
    st = makeBuf(16ull, rhi::MemoryUsage::GpuToCpu, "Cyveyl.DagCutOutCount", entry.outCountBuf);
    if (!st.isOk()) return st;
    st = makeBuf(pageCount * sizeof(u32), rhi::MemoryUsage::GpuToCpu, "Cyveyl.DagCutReqPages",
                 entry.outReqFlagsBuf);
    if (!st.isOk()) return st;
    st = makeBuf(sizeof(DagCutParamsGpu), rhi::MemoryUsage::CpuToGpu, "Cyveyl.DagCutParams",
                 entry.paramsBuf);
    if (!st.isOk()) return st;

    entry.lastStats.totalPages = static_cast<u32>(entry.asset.pageTable.size());
    entry.lastStats.residentPages = static_cast<u32>(entry.asset.pages.size());
    entry.lastStats.residentBytes = entry.streamer.residentBytes();
    entry.lastStats.budgetBytes = entry.streamer.budgetBytes();
    entry.lastStats.rootPagePinned = entry.streamer.isPageResident(0u);

    entries_.push_back(std::move(entry));
    return scene.updateStreamedMesh(mesh, entries_.back().asset, "StreamedRootInit");
}

Status StreamingManager::updateMeshStreaming(GpuScene& scene, MeshHandle mesh,
                                             const cyprisme::WorldPos& instanceWorldPos,
                                             const Camera& camera, u64 frameIndex,
                                             f32 maxErrorPixels) {
    auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr) {
        return Status::error(StatusCode::NotFound, "Streamed mesh not registered");
    }

    // Camera position in mesh-local space via double-precision LWC subtraction
    const cyprisme::Vec3 camLocal =
        cyprisme::toCameraRelative(camera.worldPosition(), instanceWorldPos);

    // 1. Run GPU DagCutGpu.slang compute selection (validates GPU DAG cut + feedback path!)
    const u32 pageCount = static_cast<u32>(std::max<usize>(1u, entry->asset.pageTable.size()));
    std::vector<u32> maskU32(pageCount, 0u);
    const auto& maskU8 = entry->streamer.residencyMask();
    for (u32 i = 0u; i < pageCount && i < maskU8.size(); ++i) {
        maskU32[i] = maskU8[i] ? 1u : 0u;
    }
    (void)device_->uploadBuffer(entry->residentMaskBuf, maskU32.data(),
                                maskU32.size() * sizeof(u32));

    u32 gpuSelectedCount = 0u;
    const auto dagBuf = scene.dagNodesBuffer(mesh);
    if (dagCutPipeline_.valid() && dagBuf.valid() && !entry->asset.dagNodes.empty()) {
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
        (void)device_->uploadBuffer(entry->paramsBuf, &dp, sizeof(dp));

        graph::RenderGraph rg;
        rhi::BufferDesc dummy{};
        const auto rgCnt = rg.importBuffer("DagCutCnt", entry->outCountBuf, dummy);
        const auto rgReq = rg.importBuffer("DagCutReq", entry->outReqFlagsBuf, dummy);
        const auto rgOut = rg.importBuffer("DagCutOut", entry->outGroupsBuf, dummy);

        rg.addPass(
            "DagCutClear", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.writeBuffer(rgCnt, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
                b.writeBuffer(rgReq, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
            },
            [entry, pageCount](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                cmd.fillBuffer(entry->outCountBuf, 0ull, 16ull, 0u);
                cmd.fillBuffer(entry->outReqFlagsBuf, 0ull, pageCount * sizeof(u32), 0u);
            });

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
            [this, entry](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                DagCutPushGpu push{device_->getBufferDeviceAddress(entry->paramsBuf)};
                cmd.bindComputePipeline(dagCutPipeline_);
                cmd.pushConstants(push);
                const u32 n = static_cast<u32>(entry->asset.dagNodes.size());
                cmd.dispatch((n + 63u) / 64u, 1u, 1u);
            });

        Status st = rg.compile(device_);
        if (!st.isOk()) return st;
        auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
        if (!cmdRes) return cmdRes.status();
        auto allocs = rg.execute(*device_, *cmdRes.value());
        if (!allocs) return allocs.status();
        st = device_->submitAndWait(cmdRes.takeValue());
        allocs.value().release(*device_);
        if (!st.isOk()) return st;

        if (auto info = device_->bufferInfo(entry->outCountBuf); info && info.value().mappedData) {
            std::memcpy(&gpuSelectedCount, info.value().mappedData, sizeof(u32));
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
        cyprisme::ByteSpan fileBytes{entry->serializedBytes.data(), entry->serializedBytes.size()};
        const cyprisme::Status applySt =
            entry->streamer.applyPlanFromMemory(fileBytes, entry->asset, plan, frameIndex);
        if (!applySt.isOk()) {
            return Status::error(StatusCode::IoError,
                                 "PageStreamer::applyPlanFromMemory failed: " + applySt.message);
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
    entry->lastStats.gpuSelectedGroups = gpuSelectedCount;
    entry->lastStats.rootPagePinned = entry->streamer.isPageResident(0u);
    return Status::ok();
}

StreamingStats StreamingManager::stats(MeshHandle mesh) const noexcept {
    if (const auto* e = findEntry(mesh)) {
        return e->lastStats;
    }
    return {};
}

} // namespace cyveyl::scene
