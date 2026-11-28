#include "cyveyl/scene/SkeletalRefitPipeline.h"

#include "cyveyl/graph/RenderGraph.h"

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
    u32 vertexCount = 0u;
    u32 boneCount = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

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

void SkeletalRefitPipeline::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    for (auto& e : entries_) {
        device_->destroyBuffer(e.bindMeshHeaderBuf);
        device_->destroyBuffer(e.skinWeightsBuf);
        device_->destroyBuffer(e.boneMatricesBuf);
        device_->destroyBuffer(e.deformedPositionsBuf);
        device_->destroyBuffer(e.deformedNormalsBuf);
        device_->destroyBuffer(e.refittedBoundsBuf);
        device_->destroyBuffer(e.skinParamsBuf);
        device_->destroyBuffer(e.refitParamsBuf);
    }
    entries_.clear();
    device_->destroyPipeline(skinPipeline_);
    device_->destroyPipeline(refitBoundsPipeline_);
    skinPipeline_ = {};
    refitBoundsPipeline_ = {};
    device_ = nullptr;
}

SkeletalRefitPipeline::SkinnedEntry* SkeletalRefitPipeline::findEntry(MeshHandle mesh) noexcept {
    for (auto& e : entries_) {
        if (e.mesh == mesh) return &e;
    }
    return nullptr;
}

const SkeletalRefitPipeline::SkinnedEntry* SkeletalRefitPipeline::findEntry(
    MeshHandle mesh) const noexcept {
    for (const auto& e : entries_) {
        if (e.mesh == mesh) return &e;
    }
    return nullptr;
}

Status SkeletalRefitPipeline::registerSkinnedMesh(const GpuScene& scene, MeshHandle mesh) {
    if (device_ == nullptr || !mesh.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "SkeletalRefitPipeline not initialized or invalid MeshHandle");
    }
    const auto* asset = scene.meshAssetSnapshot(mesh);
    const auto* header = scene.meshHeader(mesh);
    if (asset == nullptr || header == nullptr || asset->pages.empty()) {
        return Status::error(StatusCode::NotFound, "Mesh not found in GpuScene");
    }

    // Flatten Cyprisme GpuSkinWeights across resident pages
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

    SkinnedEntry e{};
    e.mesh = mesh;
    e.vertexCount = static_cast<u32>(allWeights.size());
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

    Status st = makeBuf(sizeof(GpuMeshHeader), rhi::BufferUsage::None, rhi::MemoryUsage::CpuToGpu,
                        "Cyveyl.SkinBindHeader", e.bindMeshHeaderBuf);
    if (!st.isOk()) return st;
    st = device_->uploadBuffer(e.bindMeshHeaderBuf, header, sizeof(GpuMeshHeader));
    if (!st.isOk()) return st;

    st = makeBuf(allWeights.size() * sizeof(cyprisme::gpu::GpuSkinWeights), rhi::BufferUsage::None,
                 rhi::MemoryUsage::GpuOnly, "Cyveyl.SkinWeights", e.skinWeightsBuf);
    if (!st.isOk()) return st;
    st = device_->uploadBuffer(e.skinWeightsBuf, allWeights.data(),
                               allWeights.size() * sizeof(cyprisme::gpu::GpuSkinWeights));
    if (!st.isOk()) return st;

    st = makeBuf(static_cast<u64>(e.maxBones) * sizeof(cyprisme::Mat4), rhi::BufferUsage::None,
                 rhi::MemoryUsage::CpuToGpu, "Cyveyl.BoneMatrices", e.boneMatricesBuf);
    if (!st.isOk()) return st;

    // Deformed positions buffer has AccelerationStructureBuildInput so RtScene::refitMeshBlas reads it directly!
    st = makeBuf(static_cast<u64>(e.vertexCount) * sizeof(cyprisme::Vec4),
                 rhi::BufferUsage::AccelerationStructureBuildInput, rhi::MemoryUsage::GpuOnly,
                 "Cyveyl.DeformedPositions", e.deformedPositionsBuf);
    if (!st.isOk()) return st;

    st = makeBuf(static_cast<u64>(e.vertexCount) * sizeof(cyprisme::Vec4), rhi::BufferUsage::None,
                 rhi::MemoryUsage::GpuOnly, "Cyveyl.DeformedNormals", e.deformedNormalsBuf);
    if (!st.isOk()) return st;

    st = makeBuf(static_cast<u64>(std::max(1u, e.meshletCount)) *
                     sizeof(cyprisme::gpu::GpuMeshletBounds),
                 rhi::BufferUsage::None, rhi::MemoryUsage::GpuToCpu, "Cyveyl.RefittedMeshletBounds",
                 e.refittedBoundsBuf);
    if (!st.isOk()) return st;

    st = makeBuf(sizeof(SkinningParamsGpu), rhi::BufferUsage::None, rhi::MemoryUsage::CpuToGpu,
                 "Cyveyl.SkinParams", e.skinParamsBuf);
    if (!st.isOk()) return st;

    st = makeBuf(sizeof(RefitBoundsParamsGpu), rhi::BufferUsage::None, rhi::MemoryUsage::CpuToGpu,
                 "Cyveyl.RefitBoundsParams", e.refitParamsBuf);
    if (!st.isOk()) return st;

    entries_.push_back(e);
    return Status::ok();
}

Status SkeletalRefitPipeline::evaluateAndRefit(GpuScene& scene, RtScene* rtScene, MeshHandle mesh,
                                               std::span<const cyprisme::Mat4> boneSkinMatrices) {
    auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr) {
        return Status::error(StatusCode::NotFound, "Skinned mesh not registered");
    }

    const u32 boneCount =
        static_cast<u32>(std::min<usize>(boneSkinMatrices.size(), entry->maxBones));
    if (boneCount > 0u) {
        Status up = device_->uploadBuffer(entry->boneMatricesBuf, boneSkinMatrices.data(),
                                          static_cast<u64>(boneCount) * sizeof(cyprisme::Mat4));
        if (!up.isOk()) return up;
    }

    SkinningParamsGpu sp{};
    sp.meshHeaderAddr = device_->getBufferDeviceAddress(entry->bindMeshHeaderBuf);
    sp.skinWeightsAddr = device_->getBufferDeviceAddress(entry->skinWeightsBuf);
    sp.boneMatricesAddr = device_->getBufferDeviceAddress(entry->boneMatricesBuf);
    sp.outDeformedPositionsAddr = device_->getBufferDeviceAddress(entry->deformedPositionsBuf);
    sp.outDeformedNormalsAddr = device_->getBufferDeviceAddress(entry->deformedNormalsBuf);
    sp.vertexCount = entry->vertexCount;
    sp.boneCount = boneCount;
    (void)device_->uploadBuffer(entry->skinParamsBuf, &sp, sizeof(sp));

    const auto meshletsBuf = scene.meshletsBuffer(mesh);
    const auto meshletVertsBuf = scene.meshletVerticesBuffer(mesh);
    RefitBoundsParamsGpu rp{};
    rp.meshletsAddr = device_->getBufferDeviceAddress(meshletsBuf);
    rp.meshletVerticesAddr = device_->getBufferDeviceAddress(meshletVertsBuf);
    rp.deformedPositionsAddr = device_->getBufferDeviceAddress(entry->deformedPositionsBuf);
    rp.outBoundsAddr = device_->getBufferDeviceAddress(entry->refittedBoundsBuf);
    rp.meshletCount = entry->meshletCount;
    (void)device_->uploadBuffer(entry->refitParamsBuf, &rp, sizeof(rp));

    graph::RenderGraph rg;
    rhi::BufferDesc dummy{};
    const auto rgDefPos = rg.importBuffer("DeformedPos", entry->deformedPositionsBuf, dummy);
    const auto rgDefNorm = rg.importBuffer("DeformedNorm", entry->deformedNormalsBuf, dummy);
    const auto rgMeshlets = rg.importBuffer("SkinnedMeshlets", meshletsBuf, dummy);
    const auto rgBounds = rg.importBuffer("RefittedBounds", entry->refittedBoundsBuf, dummy);

    rg.addPass(
        "ComputeSkinning_LBS", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.writeBuffer(rgDefPos, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            b.writeBuffer(rgDefNorm, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
        },
        [this, entry](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
            PtrPushGpu push{device_->getBufferDeviceAddress(entry->skinParamsBuf)};
            cmd.bindComputePipeline(skinPipeline_);
            cmd.pushConstants(push);
            cmd.dispatch((entry->vertexCount + 63u) / 64u, 1u, 1u);
        });

    rg.addPass(
        "RefitMeshletBounds_GPU", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readBuffer(rgDefPos, rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderRead);
            b.writeBuffer(rgMeshlets, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite);
            b.writeBuffer(rgBounds, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
        },
        [this, entry](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
            PtrPushGpu push{device_->getBufferDeviceAddress(entry->refitParamsBuf)};
            cmd.bindComputePipeline(refitBoundsPipeline_);
            cmd.pushConstants(push);
            cmd.dispatch((entry->meshletCount + 63u) / 64u, 1u, 1u);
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

    // Redirect GpuScene mesh to deformed float4 positions buffer
    scene.bindDeformedPositions(mesh, entry->deformedPositionsBuf);

    // Execute fast dynamic BLAS Refit (VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR)
    if (rtScene != nullptr && device_->capabilities().hasRayQuery) {
        st = rtScene->refitMeshBlas(mesh.index, entry->deformedPositionsBuf, entry->vertexCount,
                                    sizeof(cyprisme::Vec4));
        if (!st.isOk()) {
            return st;
        }
    }
    return Status::ok();
}

Result<std::vector<cyprisme::Vec4>> SkeletalRefitPipeline::readbackDeformedPositions(
    MeshHandle mesh) const {
    const auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr) {
        return Result<std::vector<cyprisme::Vec4>>::error(StatusCode::NotFound,
                                                          "Skinned mesh not registered");
    }
    const u64 bytes = static_cast<u64>(entry->vertexCount) * sizeof(cyprisme::Vec4);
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
    cmdRes.value()->copyBuffer(entry->deformedPositionsBuf, rbRes.value(), bytes);
    Status st = device_->submitAndWait(cmdRes.takeValue());
    std::vector<cyprisme::Vec4> out(entry->vertexCount);
    if (st.isOk()) {
        std::memcpy(out.data(), device_->bufferInfo(rbRes.value()).value().mappedData, bytes);
    }
    device_->destroyBuffer(rbRes.value());
    if (!st.isOk()) return st;
    return out;
}

Result<std::vector<cyprisme::gpu::GpuMeshletBounds>> SkeletalRefitPipeline::readbackRefittedBounds(
    MeshHandle mesh) const {
    const auto* entry = findEntry(mesh);
    if (entry == nullptr || device_ == nullptr) {
        return Result<std::vector<cyprisme::gpu::GpuMeshletBounds>>::error(
            StatusCode::NotFound, "Skinned mesh not registered");
    }
    std::vector<cyprisme::gpu::GpuMeshletBounds> out(entry->meshletCount);
    const auto info = device_->bufferInfo(entry->refittedBoundsBuf);
    if (info && info.value().mappedData && !out.empty()) {
        std::memcpy(out.data(), info.value().mappedData,
                    out.size() * sizeof(cyprisme::gpu::GpuMeshletBounds));
    }
    return out;
}

} // namespace cyveyl::scene
