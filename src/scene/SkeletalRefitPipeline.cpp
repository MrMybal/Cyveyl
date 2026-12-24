#include "debug/Trace.h"
#include "cyveyl/scene/SkeletalRefitPipeline.h"

#include <algorithm>
#include <cstring>

namespace cyveyl::scene {

namespace {

struct SkinningParamsGpu {
    u64 meshHeaderAddr = 0ull;
    u64 skinWeightsAddr = 0ull;
    u64 boneMatricesAddr = 0ull;
    u64 outDeformedPositionsAddr = 0ull;
    u64 outDeformedNormalsAddr = 0ull;
    u64 outDeformedTangentsAddr = 0ull;
    u32 vertexCount = 0u;
    u32 boneCount = 0u;
    u64 skinWeightsMoreAddr = 0ull; // the bones after the fourth; 0: none
};
static_assert(sizeof(SkinningParamsGpu) == 64, "SkinningParams (SkinningAndRefit.slang)");

struct RefitBoundsParamsGpu {
    u64 meshletsAddr = 0ull;
    u64 meshletVerticesAddr = 0ull;
    u64 deformedPositionsAddr = 0ull;
    u64 outBoundsAddr = 0ull;
    u32 meshletCount = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    u32 pad2 = 0u;
};

struct PtrPushGpu {
    u64 paramsAddr = 0ull;
};

} // namespace

SkeletalRefitPipeline::~SkeletalRefitPipeline() {
    shutdown();
}

Status SkeletalRefitPipeline::initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                         const std::filesystem::path& shaderSourceRoot,
                                         const std::filesystem::path& precompiledSpvDir) {
    shutdown();
    device_ = &device;

    auto loadCs = [&](std::string key, std::string entry, std::string spv) {
        shader::ShaderCompileRequest req{};
        req.sourcePath = shaderSourceRoot / "cyveyl/geometry/SkinningAndRefit.slang";
        req.entryPoint = std::move(entry);
        req.stage = rhi::ShaderStage::Compute;
        req.precompiledSpirvPath = precompiledSpvDir / spv;
        return shaderSys.registerShader(std::move(key), req);
    };

    auto shSkin = loadCs("Cyveyl.SkinVerticesCS", "csSkinVertices", "SkinVertices.cs.spv");
    if (!shSkin) return shSkin.status();
    auto shRefit = loadCs("Cyveyl.RefitMeshletBoundsCS", "csRefitMeshletBounds",
                          "RefitMeshletBounds.cs.spv");
    if (!shRefit) return shRefit.status();

    auto pSkin = device_->createComputePipeline({shSkin.value(), "Cyveyl.Pipeline.SkinVertices"});
    if (!pSkin) return pSkin.status();
    auto pRefit =
        device_->createComputePipeline({shRefit.value(), "Cyveyl.Pipeline.RefitMeshletBounds"});
    if (!pRefit) {
        device_->destroyPipeline(pSkin.value());
        return pRefit.status();
    }

    skinPipeline_ = pSkin.value();
    refitBoundsPipeline_ = pRefit.value();
    return Status::ok();
}

void SkeletalRefitPipeline::retireEntryBuffers(SkinnedEntry& e) {
    auto retire = [this](rhi::BufferHandle& h) {
        if (h.valid()) {
            device_->retireBuffer(h);
        }
        h = {};
    };
    retire(e.bindMeshHeaderBuf);
    retire(e.skinWeightsBuf);
    for (auto& s : e.slots) {
        retire(s.boneMatricesBuf);
        retire(s.deformedPositionsBuf);
        retire(s.deformedNormalsBuf);
        retire(s.deformedTangentsBuf);
        retire(s.meshletsBuf);
        retire(s.refittedBoundsBuf);
        retire(s.skinParamsBuf);
        retire(s.refitParamsBuf);
    }
}

void SkeletalRefitPipeline::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    // GPU-safe: frames in flight may still read the deformed streams.
    for (auto& e : entries_) {
        retireEntryBuffers(e);
    }
    entries_.clear();
    entryByMesh_.clear();
    device_->retirePipeline(skinPipeline_);
    device_->retirePipeline(refitBoundsPipeline_);
    skinPipeline_ = {};
    refitBoundsPipeline_ = {};
    device_ = nullptr;
}

SkeletalRefitPipeline::SkinnedEntry* SkeletalRefitPipeline::findEntry(MeshHandle mesh) noexcept {
    const auto it = entryByMesh_.find(mesh.index);
    if (it == entryByMesh_.end() || !(entries_[it->second].mesh == mesh)) {
        return nullptr;
    }
    return &entries_[it->second];
}

const SkeletalRefitPipeline::SkinnedEntry* SkeletalRefitPipeline::findEntry(
    MeshHandle mesh) const noexcept {
    const auto it = entryByMesh_.find(mesh.index);
    if (it == entryByMesh_.end() || !(entries_[it->second].mesh == mesh)) {
        return nullptr;
    }
    return &entries_[it->second];
}

bool SkeletalRefitPipeline::unregisterSkinnedMesh(MeshHandle mesh) {
    if (device_ == nullptr || findEntry(mesh) == nullptr) {
        return false;
    }
    const usize index = entryByMesh_[mesh.index];
    retireEntryBuffers(entries_[index]);
    entryByMesh_.erase(mesh.index);
    if (index + 1u != entries_.size()) {
        entries_[index] = std::move(entries_.back());
        entryByMesh_[entries_[index].mesh.index] = index;
    }
    entries_.pop_back();
    return true;
}

bool SkeletalRefitPipeline::unregisterSkinnedMesh(GpuScene& scene, MeshHandle mesh) {
    if (!unregisterSkinnedMesh(mesh)) {
        return false;
    }
    scene.unbindDeformedPositions(mesh);
    return true;
}

Status SkeletalRefitPipeline::waitSlotWrites(const DeformSlot& slot) const {
    return device_->waitTimeline(rhi::QueueType::Graphics, slot.writeTimeline);
}

Status SkeletalRefitPipeline::registerSkinnedMesh(const GpuScene& scene, MeshHandle mesh) {
    if (device_ == nullptr || !mesh.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "SkeletalRefitPipeline not initialized or invalid MeshHandle");
    }
    if (findEntry(mesh) != nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Skinned mesh already registered");
    }
    SkinnedEntry e{};
    Status st = buildEntry(scene, mesh, e);
    if (!st.isOk()) {
        return st;
    }
    entryByMesh_[mesh.index] = entries_.size();
    entries_.push_back(e);
    return Status::ok();
}

// Everything that depends on the geometry of the mesh. `out` is written on success only.
Status SkeletalRefitPipeline::buildEntry(const GpuScene& scene, MeshHandle mesh,
                                         SkinnedEntry& out) {
    const auto* asset = scene.meshAssetSnapshot(mesh);
    const auto* header = scene.meshHeader(mesh);
    const auto sceneMeshlets = scene.meshletsBuffer(mesh);
    if (asset == nullptr || header == nullptr || asset->pages.empty() || !sceneMeshlets.valid()) {
        return Status::error(StatusCode::NotFound, "Mesh not found in GpuScene");
    }

    // Flatten Cyprisme GpuSkinWeights across resident pages (same page order / vertex order as
    // GpuScene, which is also the order RtScene builds the updatable BLAS from).
    std::vector<cyprisme::gpu::GpuSkinWeights> allWeights;
    for (const auto& page : asset->pages) {
        if (!page.skinWeights.empty()) {
            allWeights.insert(allWeights.end(), page.skinWeights.begin(), page.skinWeights.end());
        } else {
            cyprisme::gpu::GpuSkinWeights id{};
            id.weights01 = 65535u;
            allWeights.resize(allWeights.size() + page.vertexCount, id);
        }
    }
    if (allWeights.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Skinned mesh has zero vertices");
    }
    // The bones after the fourth, for the whole mesh as soon as a page has some; after the
    // others in the same buffer.
    const usize vertices = allWeights.size();
    bool moreBones = false;
    for (const auto& page : asset->pages) {
        moreBones |= !page.skinWeightsMore.empty();
    }
    if (moreBones) {
        allWeights.reserve(vertices * 2u);
        for (const auto& page : asset->pages) {
            if (!page.skinWeightsMore.empty()) {
                allWeights.insert(allWeights.end(), page.skinWeightsMore.begin(), page.skinWeightsMore.end());
            } else {
                allWeights.resize(allWeights.size() + page.vertexCount);
            }
        }
    }

    SkinnedEntry e{};
    e.mesh = mesh;
    e.geometryVersion = scene.meshGeometryVersion(mesh);
    e.vertexCount = static_cast<u32>(vertices);
    e.moreBones = moreBones;
    e.meshletCount = header->meshletCount;
    e.maxBones = static_cast<u32>(std::max<usize>(64u, asset->skeletal.bones.size()));

    auto makeBuf = [&](u64 bytes, rhi::BufferUsage extraUsage, rhi::MemoryUsage mem,
                       const char* name, rhi::BufferHandle& dst) -> Status {
        rhi::BufferDesc bd{};
        bd.size = alignUp(std::max<u64>(64ull, bytes), 64ull);
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc | extraUsage;
        bd.memory = mem;
        bd.debugName = name;
        auto res = device_->createBuffer(bd);
        if (!res) return res.status();
        dst = res.value();
        return Status::ok();
    };

    auto fail = [&](Status st) {
        retireEntryBuffers(e);
        return st;
    };

    Status st = makeBuf(sizeof(GpuMeshHeader), rhi::BufferUsage::None, rhi::MemoryUsage::CpuToGpu,
                        "Cyveyl.SkinBindHeader", e.bindMeshHeaderBuf);
    if (!st.isOk()) return fail(st);
    // The skinning input is the REST pose: csSkinVertices must decode the rest-pose normals and
    // tangents, never deformed streams.
    GpuMeshHeader bindHeader = *header;
    bindHeader.deformedNormalsAddr = 0ull;
    bindHeader.deformedTangentsAddr = 0ull;
    bindHeader.prevPositionsAddr = 0ull;
    st = device_->uploadBuffer(e.bindMeshHeaderBuf, &bindHeader, sizeof(GpuMeshHeader));
    if (!st.isOk()) return fail(st);

    st = makeBuf(allWeights.size() * sizeof(cyprisme::gpu::GpuSkinWeights), rhi::BufferUsage::None,
                 rhi::MemoryUsage::GpuOnly, "Cyveyl.SkinWeights", e.skinWeightsBuf);
    if (!st.isOk()) return fail(st);
    st = device_->uploadBuffer(e.skinWeightsBuf, allWeights.data(),
                               allWeights.size() * sizeof(cyprisme::gpu::GpuSkinWeights));
    if (!st.isOk()) return fail(st);

    const u64 meshletBytes =
        static_cast<u64>(std::max(1u, e.meshletCount)) * sizeof(cyprisme::gpu::GpuMeshlet);
    for (auto& slot : e.slots) {
        st = makeBuf(static_cast<u64>(e.maxBones) * sizeof(cyskalyr::Mat4), rhi::BufferUsage::None,
                     rhi::MemoryUsage::CpuToGpu, "Cyveyl.BoneMatrices", slot.boneMatricesBuf);
        if (!st.isOk()) return fail(st);
        // Deformed positions are a BLAS build input so RtScene::refitMeshBlas reads them directly.
        st = makeBuf(static_cast<u64>(e.vertexCount) * sizeof(cyskalyr::Vec4),
                     rhi::BufferUsage::AccelerationStructureBuildInput, rhi::MemoryUsage::GpuOnly,
                     "Cyveyl.DeformedPositions", slot.deformedPositionsBuf);
        if (!st.isOk()) return fail(st);
        st = makeBuf(static_cast<u64>(e.vertexCount) * sizeof(cyskalyr::Vec4),
                     rhi::BufferUsage::None, rhi::MemoryUsage::GpuOnly, "Cyveyl.DeformedNormals",
                     slot.deformedNormalsBuf);
        if (!st.isOk()) return fail(st);
        st = makeBuf(static_cast<u64>(e.vertexCount) * sizeof(u32), rhi::BufferUsage::None,
                     rhi::MemoryUsage::GpuOnly, "Cyveyl.DeformedTangents",
                     slot.deformedTangentsBuf);
        if (!st.isOk()) return fail(st);
        st = makeBuf(meshletBytes, rhi::BufferUsage::None, rhi::MemoryUsage::GpuOnly,
                     "Cyveyl.SkinnedMeshlets", slot.meshletsBuf);
        if (!st.isOk()) return fail(st);
        st = makeBuf(static_cast<u64>(std::max(1u, e.meshletCount)) *
                         sizeof(cyprisme::gpu::GpuMeshletBounds),
                     rhi::BufferUsage::None, rhi::MemoryUsage::GpuToCpu,
                     "Cyveyl.RefittedMeshletBounds", slot.refittedBoundsBuf);
        if (!st.isOk()) return fail(st);
        st = makeBuf(sizeof(SkinningParamsGpu), rhi::BufferUsage::None, rhi::MemoryUsage::CpuToGpu,
                     "Cyveyl.SkinParams", slot.skinParamsBuf);
        if (!st.isOk()) return fail(st);
        st = makeBuf(sizeof(RefitBoundsParamsGpu), rhi::BufferUsage::None,
                     rhi::MemoryUsage::CpuToGpu, "Cyveyl.RefitBoundsParams", slot.refitParamsBuf);
        if (!st.isOk()) return fail(st);
    }

    // Seed every slot's private meshlet copy from the scene meshlets (bounds are refitted in it,
    // the shared GpuScene meshlet stream is never written).
    if (e.meshletCount > 0u) {
        auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
        if (!cmdRes) return fail(cmdRes.status());
        for (auto& slot : e.slots) {
            cmdRes.value()->copyBuffer(sceneMeshlets, slot.meshletsBuf,
                                       static_cast<u64>(e.meshletCount) *
                                           sizeof(cyprisme::gpu::GpuMeshlet));
        }
        rhi::BarrierBatch toSkinning{};
        toSkinning.memoryBarriers.push_back(rhi::MemoryBarrierDesc{
            rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
            rhi::PipelineStage::AllCommands,
            rhi::AccessFlags::MemoryRead | rhi::AccessFlags::MemoryWrite});
        cmdRes.value()->pipelineBarrier(toSkinning);
        auto submitted = device_->submit(cmdRes.takeValue());
        if (!submitted) return fail(submitted.status());
    }

    out = e;
    return Status::ok();
}

Status SkeletalRefitPipeline::prepareSlot(const GpuScene& scene, SkinnedEntry& entry,
                                          std::span<const cyskalyr::Mat4> boneSkinMatrices) {
    // The mesh was streamed or reloaded since: its vertices, its meshlets and their number are
    // others, and the buffers the entry points to are being freed. Nothing of the old deformation
    // can serve (no previous positions either: one frame without deformation motion).
    if (entry.geometryVersion != scene.meshGeometryVersion(entry.mesh)) {
        SkinnedEntry rebuilt{};
        const Status rebuiltStatus = buildEntry(scene, entry.mesh, rebuilt);
        if (!rebuiltStatus.isOk()) {
            return rebuiltStatus;
        }
        retireEntryBuffers(entry);
        entry = rebuilt;
    }

    // After this evaluation the latest slot becomes the previous deformation (still read by the
    // frames recorded next, as previous positions) and the slot that was the previous one is no
    // longer bound: every frame that read it was submitted at or before the current timeline
    // values.
    if (entry.prevSlot != kInvalidIndex && entry.prevSlot != entry.latestSlot) {
        auto& released = entry.slots[entry.prevSlot];
        released.lastUseGraphicsTimeline = device_->queueTimelineValue(rhi::QueueType::Graphics);
        released.lastUseComputeTimeline =
            device_->queueTimelineValue(rhi::QueueType::AsyncCompute);
    }

    // The ring advances once the work is submitted: a call that fails before leaves the slot free,
    // and a few failures in a row do not bring the ring back to the slots on screen.
    DeformSlot& slot = entry.slots[entry.nextSlot];

    // Host-written parameter buffers of this slot may only be rewritten once the frames that last
    // used the slot completed. The ring never hands out the current or the previous slot (distinct
    // neighbours of nextSlot), and with kDeformSlots = frames-in-flight + 2 the released slot is
    // already complete in the steady state (non-blocking check); it only waits when the caller
    // runs further ahead.
    const std::array<std::pair<rhi::QueueType, u64>, 3> prevUses = {{
        {rhi::QueueType::Graphics, slot.lastUseGraphicsTimeline},
        {rhi::QueueType::AsyncCompute, slot.lastUseComputeTimeline},
        {rhi::QueueType::Graphics, slot.writeTimeline},
    }};
    for (const auto& [queue, value] : prevUses) {
        if (value > 0ull && !device_->isTimelineComplete(queue, value)) {
            Status w = device_->waitTimeline(queue, value);
            if (!w.isOk()) return w;
        }
    }

    const u32 boneCount =
        static_cast<u32>(std::min<usize>(boneSkinMatrices.size(), entry.maxBones));
    if (boneCount > 0u) {
        Status up = device_->uploadBuffer(slot.boneMatricesBuf, boneSkinMatrices.data(),
                                          static_cast<u64>(boneCount) * sizeof(cyskalyr::Mat4));
        if (!up.isOk()) return up;
    }

    SkinningParamsGpu sp{};
    sp.meshHeaderAddr = device_->getBufferDeviceAddress(entry.bindMeshHeaderBuf);
    sp.skinWeightsAddr = device_->getBufferDeviceAddress(entry.skinWeightsBuf);
    sp.boneMatricesAddr = device_->getBufferDeviceAddress(slot.boneMatricesBuf);
    sp.outDeformedPositionsAddr = device_->getBufferDeviceAddress(slot.deformedPositionsBuf);
    sp.outDeformedNormalsAddr = device_->getBufferDeviceAddress(slot.deformedNormalsBuf);
    sp.outDeformedTangentsAddr = device_->getBufferDeviceAddress(slot.deformedTangentsBuf);
    sp.vertexCount = entry.vertexCount;
    sp.boneCount = boneCount;
    if (entry.moreBones) {
        sp.skinWeightsMoreAddr = sp.skinWeightsAddr + static_cast<u64>(entry.vertexCount) * sizeof(cyprisme::gpu::GpuSkinWeights);
    }
    Status pst = device_->uploadBuffer(slot.skinParamsBuf, &sp, sizeof(sp));
    if (!pst.isOk()) return pst;

    RefitBoundsParamsGpu rp{};
    rp.meshletsAddr = device_->getBufferDeviceAddress(slot.meshletsBuf);
    rp.meshletVerticesAddr = device_->getBufferDeviceAddress(scene.meshletVerticesBuffer(entry.mesh));
    rp.deformedPositionsAddr = device_->getBufferDeviceAddress(slot.deformedPositionsBuf);
    rp.outBoundsAddr = device_->getBufferDeviceAddress(slot.refittedBoundsBuf);
    rp.meshletCount = entry.meshletCount;
    pst = device_->uploadBuffer(slot.refitParamsBuf, &rp, sizeof(rp));
    if (!pst.isOk()) return pst;
    return Status::ok();
}

Status SkeletalRefitPipeline::evaluateAndRefit(GpuScene& scene, RtScene* rtScene, MeshHandle mesh,
                                               std::span<const cyskalyr::Mat4> boneSkinMatrices) {
    const SkinnedPose pose{mesh, boneSkinMatrices};
    return evaluateAndRefit(scene, rtScene, std::span(&pose, 1u));
}

Status SkeletalRefitPipeline::evaluateAndRefit(GpuScene& scene, RtScene* rtScene,
                                               std::span<const SkinnedPose> poses) {
    CYVEYL_TRACE_SCOPE("Cyveyl.SkeletalRefitPipeline.evaluateAndRefit");
    std::vector<usize>& order = evaluated_;
    order.clear();
    ++callIndex_;
    for (const SkinnedPose& pose : poses) {
        SkinnedEntry* const entry = findEntry(pose.mesh);
        if (entry == nullptr || device_ == nullptr) {
            return Status::error(StatusCode::NotFound, "Skinned mesh not registered");
        }
        if (entry->lastCall == callIndex_) {
            // It would write the parameters of one slot twice before the GPU reads them.
            return Status::error(StatusCode::InvalidArgument,
                                 "evaluateAndRefit: a mesh is given two poses");
        }
        entry->lastCall = callIndex_;
        order.push_back(static_cast<usize>(entry - entries_.data()));
    }

    Status result = Status::ok();
    const auto keepFirst = [&result](const Status& st) {
        if (result.isOk() && !st.isOk()) {
            result = st;
        }
        return st.isOk();
    };
    usize ready = 0u;
    for (usize i = 0u; i < poses.size(); ++i) {
        if (keepFirst(prepareSlot(scene, entries_[order[i]], poses[i].boneSkinMatrices))) {
            order[ready++] = order[i];
        }
    }
    order.resize(ready);
    if (order.empty()) {
        return result;
    }

    // Graphics queue: the next rendered frame (same queue, later submission) consumes the
    // deformed streams without any cross-queue semaphore the renderer would have to know about.
    auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
    if (!cmdRes) {
        return cmdRes.status();
    }
    auto cmd = cmdRes.takeValue();
    cmd->bindComputePipeline(skinPipeline_);
    for (const usize e : order) {
        const SkinnedEntry& entry = entries_[e];
        cmd->pushConstants(PtrPushGpu{
            device_->getBufferDeviceAddress(entry.slots[entry.nextSlot].skinParamsBuf)});
        cmd->dispatch((entry.vertexCount + 63u) / 64u, 1u, 1u);
    }
    rhi::BarrierBatch toBounds{};
    toBounds.memoryBarriers.push_back(rhi::MemoryBarrierDesc{
        rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderWrite,
        rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderRead});
    cmd->pipelineBarrier(toBounds);
    cmd->bindComputePipeline(refitBoundsPipeline_);
    for (const usize e : order) {
        const SkinnedEntry& entry = entries_[e];
        cmd->pushConstants(PtrPushGpu{
            device_->getBufferDeviceAddress(entry.slots[entry.nextSlot].refitParamsBuf)});
        cmd->dispatch((entry.meshletCount + 63u) / 64u, 1u, 1u);
    }
    // The frames submitted next read what both passes wrote through its device address, in stages
    // of theirs (task, mesh, vertex, compute, acceleration structure builds). The refitted bounds
    // are read by the host.
    rhi::BarrierBatch toReaders{};
    toReaders.memoryBarriers.push_back(rhi::MemoryBarrierDesc{
        rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderWrite,
        rhi::PipelineStage::AllCommands | rhi::PipelineStage::Host,
        rhi::AccessFlags::MemoryRead | rhi::AccessFlags::MemoryWrite |
            rhi::AccessFlags::HostRead});
    cmd->pipelineBarrier(toReaders);
    auto submitted = device_->submit(std::move(cmd));
    if (!submitted) {
        return submitted.status();
    }

    const bool refitBlas = rtScene != nullptr && device_->capabilities().hasRayQuery;
    rhi::UploadBatch batch(*device_); // the BLAS of every mesh in one submission
    for (const usize e : order) {
        SkinnedEntry& entry = entries_[e];
        const u32 slotIdx = entry.nextSlot;
        DeformSlot& slot = entry.slots[slotIdx];
        slot.writeTimeline = submitted.value();
        // The previous evaluation's positions feed the motion vectors of the skeletal deformation
        // (none on the first evaluation: zero deformation motion).
        const rhi::BufferHandle prevPositions =
            entry.latestSlot != kInvalidIndex ? entry.slots[entry.latestSlot].deformedPositionsBuf
                                              : rhi::BufferHandle{};
        entry.prevSlot = entry.latestSlot;
        entry.latestSlot = slotIdx;
        entry.nextSlot = (slotIdx + 1u) % kDeformSlots;

        // Redirect GpuScene mesh to this slot's deformed float4 positions / normals / tangents +
        // refitted meshlets. Mesh headers are per frame slot in GpuScene, so in-flight frames keep
        // their own binding.
        scene.bindDeformedPositions(entry.mesh, slot.deformedPositionsBuf, slot.meshletsBuf,
                                    slot.deformedNormalsBuf, slot.deformedTangentsBuf,
                                    prevPositions);

        // Fast dynamic BLAS refit (VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) on BLASes built
        // with allowUpdate: submitted after the skinning on the same queue, behind its barrier.
        if (refitBlas && rtScene->canRefitMesh(entry.mesh.index, entry.geometryVersion)) {
            (void)keepFirst(rtScene->refitMeshBlas(entry.mesh.index, slot.deformedPositionsBuf,
                                                   entry.vertexCount, sizeof(cyskalyr::Vec4),
                                                   slot.deformedNormalsBuf));
        }
    }
    (void)keepFirst(batch.submit());
    return result;
}

Result<std::vector<cyskalyr::Vec4>> SkeletalRefitPipeline::readbackDeformedPositions(
    MeshHandle mesh) const {
    const auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr || entry->latestSlot == kInvalidIndex) {
        return Result<std::vector<cyskalyr::Vec4>>::error(
            StatusCode::NotFound, "Skinned mesh not registered or never evaluated");
    }
    const auto& slot = entry->slots[entry->latestSlot];
    Status wst = waitSlotWrites(slot);
    if (!wst.isOk()) return wst;

    const u64 bytes = static_cast<u64>(entry->vertexCount) * sizeof(cyskalyr::Vec4);
    rhi::BufferDesc rbDesc{};
    rbDesc.size = alignUp(bytes, 16ull);
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.registerBindless = false;
    auto rbRes = device_->createBuffer(rbDesc);
    if (!rbRes) return rbRes.status();

    auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
    if (!cmdRes) {
        device_->destroyBuffer(rbRes.value());
        return cmdRes.status();
    }
    cmdRes.value()->copyBuffer(slot.deformedPositionsBuf, rbRes.value(), bytes);
    Status st = device_->submitAndWait(cmdRes.takeValue());
    std::vector<cyskalyr::Vec4> out(entry->vertexCount);
    if (st.isOk()) {
        Status rd = device_->readBuffer(rbRes.value(), out.data(), bytes);
        if (!rd.isOk()) {
            st = rd;
        }
    }
    device_->destroyBuffer(rbRes.value());
    if (!st.isOk()) return st;
    return out;
}

Result<std::vector<cyprisme::gpu::GpuMeshletBounds>> SkeletalRefitPipeline::readbackRefittedBounds(
    MeshHandle mesh) const {
    const auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr || entry->latestSlot == kInvalidIndex) {
        return Result<std::vector<cyprisme::gpu::GpuMeshletBounds>>::error(
            StatusCode::NotFound, "Skinned mesh not registered or never evaluated");
    }
    const auto& slot = entry->slots[entry->latestSlot];
    Status wst = waitSlotWrites(slot);
    if (!wst.isOk()) return wst;

    std::vector<cyprisme::gpu::GpuMeshletBounds> out(entry->meshletCount);
    if (!out.empty()) {
        Status rd = device_->readBuffer(slot.refittedBoundsBuf, out.data(),
                                        out.size() * sizeof(cyprisme::gpu::GpuMeshletBounds));
        if (!rd.isOk()) return rd;
    }
    return out;
}

} // namespace cyveyl::scene
