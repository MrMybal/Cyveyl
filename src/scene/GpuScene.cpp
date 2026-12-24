#include "debug/Trace.h"
#include "cyveyl/scene/GpuScene.h"

#include "MeshletLod.h"
#include "cyveyl/graph/RenderGraph.h" // the host's executor, for the instance table

#include <cyskalyr/extra/Half.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>

namespace cyveyl::scene {

namespace {

// Globally unique (across every GpuScene instance) so RtScene can never confuse two meshes that
// happen to share an index in two different scenes.
u64 nextGlobalGeometryVersion() noexcept {
    static std::atomic<u64> sCounter{1ull};
    return sCounter.fetch_add(1ull, std::memory_order_relaxed);
}

// The former normalizeSafe() / normalizeQuat() fell back below a squared length of 1e-20.
constexpr f32 kMinNormalizeLength = 1e-10f;

cyskalyr::Quat unitRotation(const cyskalyr::Quat& q) noexcept {
    return cyskalyr::normalizeOr(q, cyskalyr::Quat::identity(), kMinNormalizeLength);
}

// Inverse of T * R * S is S^-1 * R^-1 * T^-1. A (near) zero scale axis keeps 1 instead of
// dividing by zero, as before: such an instance is degenerate, its inverse only has to be finite.
cyskalyr::Mat4 invertRigidScaleMat4(const cyskalyr::Vec3& t, const cyskalyr::Quat& q,
                                    const cyskalyr::Vec3& s) noexcept {
    const cyskalyr::Vec3 invS{
        std::abs(s.x) > 1e-8f ? 1.0f / s.x : 1.0f,
        std::abs(s.y) > 1e-8f ? 1.0f / s.y : 1.0f,
        std::abs(s.z) > 1e-8f ? 1.0f / s.z : 1.0f,
    };
    return cyskalyr::Mat4::fromScale(invS) * cyskalyr::Mat4::fromQuat(cyskalyr::conjugate(unitRotation(q))) *
           cyskalyr::Mat4::fromTranslation(-t);
}

// CPU flattening of all resident Cyprisme pages into contiguous GPU streams (shared by the sync
// and async upload paths). Page order == asset.pages order; vertices of page k start right after
// the vertices of pages 0..k-1 (RtScene / SkeletalRefitPipeline rely on this exact ordering).
struct FlattenedMesh {
    std::vector<cyprisme::gpu::GpuMeshlet> meshlets;
    std::vector<u32> meshletLodLevels;
    std::vector<u8> meshletIsRoot;
    std::vector<u32> meshletMaterials; // GpuMeshlet::materialIndex of each, for InstanceDesc::materialSlot
    // What the meshlet buffer holds: `meshlets`, then the indices of those of the finest whole
    // level (lod0MeshletCount) and of the next one (lod1MeshletCount, 0: not resident or none).
    // Then, from clusterLodsOffset (0: none), the GpuClusterLod of each meshlet.
    std::vector<u8> meshletStream;
    u64 clusterLodsOffset = 0ull;
    std::vector<u32> mostClustersBySlot;
    u32 finestLod = 0u;
    u32 lod0MeshletCount = 0u;
    u32 lod1MeshletCount = 0u;
    std::unordered_map<u32, std::pair<u32, u32>> pageMeshlets; // page -> (first, count)
    std::vector<u32> meshletVertices;
    std::vector<u8> meshletTriangles;
    std::vector<cyprisme::gpu::GpuPositionFloat4> posF32;
    std::vector<cyprisme::gpu::GpuPositionQuantized> posQ16;
    std::vector<cyprisme::gpu::GpuPositionQuantized21> posQ21;
    std::vector<cyprisme::gpu::GpuVertexAttribQuantized> attribs;

    const void* posPtr = nullptr;
    u64 posBytes = 0ull;
    u32 vertexCount = 0u;
};

// First Cyprisme format in Cyngine's frame and unit (+X forward, +Z up, left-handed, centimetres).
constexpr u16 kCyngineFrameFormatMajor = 2u;

Status flattenAsset(const cyprisme::CyprismeAsset& asset, FlattenedMesh& out) {
    if (asset.formatMajor < kCyngineFrameFormatMajor) {
        return Status::error(StatusCode::InvalidArgument,
                             "CyprismeAsset of format " + std::to_string(asset.formatMajor) + "." +
                                 std::to_string(asset.formatMinor) +
                                 " (metres, +Y up) is refused: re-cook it with Cyprisme 0.5");
    }
    if (asset.pages.empty()) {
        return Status::error(StatusCode::InvalidArgument,
                             "CyprismeAsset has no resident meshlet pages");
    }
    const auto posMode = asset.quantization.positionMode;
    const auto lods = detail::residentLods(asset);

    for (usize pageSlot = 0u; pageSlot < asset.pages.size(); ++pageSlot) {
        const auto& page = asset.pages[pageSlot];
        out.pageMeshlets[page.pageIndex] = {static_cast<u32>(out.meshlets.size()),
                                            static_cast<u32>(page.meshlets.size())};
        const u32 baseVertex =
            (posMode == cyprisme::PositionQuantizationMode::Float32)
                ? static_cast<u32>(out.posF32.size())
                : (posMode == cyprisme::PositionQuantizationMode::Unorm21
                       ? static_cast<u32>(out.posQ21.size())
                       : static_cast<u32>(out.posQ16.size()));
        const u32 baseMeshletVertex = static_cast<u32>(out.meshletVertices.size());
        const u32 baseMeshletTriangle = static_cast<u32>(out.meshletTriangles.size());

        for (const u32 v : page.meshletVertices) {
            out.meshletVertices.push_back(v + baseVertex);
        }
        out.meshletTriangles.insert(out.meshletTriangles.end(), page.meshletTriangles.begin(),
                                    page.meshletTriangles.end());

        if (posMode == cyprisme::PositionQuantizationMode::Float32) {
            out.posF32.insert(out.posF32.end(), page.positionsFloat.begin(),
                              page.positionsFloat.end());
        } else if (posMode == cyprisme::PositionQuantizationMode::Unorm21) {
            out.posQ21.insert(out.posQ21.end(), page.positionsQ21.begin(), page.positionsQ21.end());
        } else {
            out.posQ16.insert(out.posQ16.end(), page.positionsQ16.begin(), page.positionsQ16.end());
        }

        if (!page.attributes.empty()) {
            out.attribs.insert(out.attribs.end(), page.attributes.begin(), page.attributes.end());
        } else {
            const auto enc = cyprisme::encodeOctahedralNormal(cyskalyr::Vec3::up());
            cyprisme::gpu::GpuVertexAttribQuantized def{};
            def.normalOctPacked = static_cast<u32>(static_cast<u16>(enc.x)) |
                                  (static_cast<u32>(static_cast<u16>(enc.y)) << 16u);
            def.colorAndFlags = 0xFFFFFFFFu;
            out.attribs.resize(out.attribs.size() + page.vertexCount, def);
        }

        for (usize mi = 0u; mi < page.meshlets.size(); ++mi) {
            auto m = page.meshlets[mi];
            m.vertexOffset += baseMeshletVertex;
            m.triangleOffset += baseMeshletTriangle;
            out.meshlets.push_back(m);
            out.meshletLodLevels.push_back(lods.levels[pageSlot][mi]);
            out.meshletIsRoot.push_back(lods.isRoot[pageSlot][mi]);
            out.meshletMaterials.push_back(m.materialIndex); // InstanceDesc::materialSlot
        }
    }

    if (out.meshlets.empty()) {
        return Status::error(StatusCode::InvalidArgument, "CyprismeAsset contains zero meshlets");
    }
    out.finestLod = lods.finest;
    std::vector<u32> lodMeshlets;
    const auto listLevel = [&](u32 lod) {
        const usize first = lodMeshlets.size();
        for (u32 mi = 0u; mi < static_cast<u32>(out.meshlets.size()); ++mi) {
            if (detail::isMeshletAtLod(out.meshletLodLevels[mi], out.meshletIsRoot[mi] != 0u, lod)) {
                lodMeshlets.push_back(mi);
            }
        }
        return static_cast<u32>(lodMeshlets.size() - first);
    };
    out.lod0MeshletCount = listLevel(lods.finest);
    out.lod1MeshletCount = lods.hasNext ? listLevel(lods.finest + 1u) : 0u;
    const usize meshletBytes = out.meshlets.size() * sizeof(cyprisme::gpu::GpuMeshlet);
    const usize listBytes = lodMeshlets.size() * sizeof(u32);
    detail::ClusterLods clusterLods = detail::clusterLods(asset);
    const usize lodBytes = clusterLods.clusters.size() * sizeof(GpuClusterLod);
    const usize lodOffset = alignUp(static_cast<u64>(meshletBytes + listBytes), 16ull);
    out.meshletStream.resize(lodBytes > 0u ? lodOffset + lodBytes : meshletBytes + listBytes);
    std::memcpy(out.meshletStream.data(), out.meshlets.data(), meshletBytes);
    std::memcpy(out.meshletStream.data() + meshletBytes, lodMeshlets.data(), listBytes);
    if (lodBytes > 0u) {
        std::memcpy(out.meshletStream.data() + lodOffset, clusterLods.clusters.data(), lodBytes);
        out.clusterLodsOffset = lodOffset;
        out.mostClustersBySlot = std::move(clusterLods.mostBySlot);
    }

    while ((out.meshletTriangles.size() % 4u) != 0u) {
        out.meshletTriangles.push_back(0u);
    }

    if (posMode == cyprisme::PositionQuantizationMode::Float32) {
        out.posPtr = out.posF32.data();
        out.posBytes = out.posF32.size() * sizeof(cyprisme::gpu::GpuPositionFloat4);
        out.vertexCount = static_cast<u32>(out.posF32.size());
    } else if (posMode == cyprisme::PositionQuantizationMode::Unorm21) {
        out.posPtr = out.posQ21.data();
        out.posBytes = out.posQ21.size() * sizeof(cyprisme::gpu::GpuPositionQuantized21);
        out.vertexCount = static_cast<u32>(out.posQ21.size());
    } else {
        out.posPtr = out.posQ16.data();
        out.posBytes = out.posQ16.size() * sizeof(cyprisme::gpu::GpuPositionQuantized);
        out.vertexCount = static_cast<u32>(out.posQ16.size());
    }
    return Status::ok();
}

} // namespace

GpuScene::GpuScene(rhi::Device& device) : device_(device) {}

GpuScene::~GpuScene() {
    clear();
}

void GpuScene::clear() {
    // GPU-safe teardown: frames may still be in flight, every buffer is retired (never destroyed
    // directly) so the device frees it once all previously submitted work completed.
    for (auto& pending : pendingAsyncUploads_) {
        retireUploadedMesh(pending.stagedMesh);
    }
    pendingAsyncUploads_.clear();
    for (auto& m : meshes_) {
        retireUploadedMesh(m);
    }
    retireMeshSlots(0u);
    meshes_.clear();
    freeMeshSlots_.clear();
    for (u32 slot = 0u; slot < static_cast<u32>(instances_.size()); ++slot) {
        if (instances_[slot].alive) {
            endInstance(slot);
        }
    }
    instances_.clear();
    freeInstanceSlots_.clear();
    clearMassiveInstanceBatches();
    auto retire = [this](rhi::BufferHandle& h) {
        if (h.valid()) {
            device_.retireBuffer(h);
        }
        h = {};
    };
    for (u32 s = 0u; s < kMaxFrameSlots; ++s) {
        retire(cameraBuffer_[s]);
        retire(meshesBuffer_[s]);
        retire(instancesBuffer_[s]);
        retire(clusterTasksBuffer_[s]);
        retire(lodChunksBuffer_[s]);
        retire(materialsBuffer_[s]);
        retire(lightsBuffer_[s]);
        retire(skyBuffer_[s]);
        retire(decalsBuffer_[s]);
        retire(massiveBatchesBuffer_[s]);
        meshesSlotVersion_[s] = 0ull;
        materialsSlotVersion_[s] = 0ull;
        clusterTasksSlotVersion_[s] = 0ull;
    }
    materials_.clear();
    materialSequence_.clear();
    freeMaterialSlots_.clear();
    clearLights();
    decals_.clear();
    retire(lodTasksBuffer_);
    clusterTasksCpu_.clear();
    lodChunksCpu_.clear();
    instanceUploadScratch_ = {};
    activeFrameSlot_ = 0u;
    totalClusterTasks_ = 0u;
    massiveTotalInstances_ = 0u;
    massiveBaseInstanceOffset_ = 0u;
    ++meshesVersion_;
    ++materialsVersion_;
    ++clusterTasksVersion_;
    clusterTasksDirty_ = true;
    ++contentVersion_;
}

void GpuScene::destroyUploadedMesh(UploadedMesh& um) {
    device_.destroyBuffer(um.meshletsBuf);
    device_.destroyBuffer(um.meshletVerticesBuf);
    device_.destroyBuffer(um.meshletTrianglesBuf);
    device_.destroyBuffer(um.positionsBuf);
    device_.destroyBuffer(um.attributesBuf);
    device_.destroyBuffer(um.dagNodesBuf);
    um.meshletsBuf = {};
    um.meshletVerticesBuf = {};
    um.meshletTrianglesBuf = {};
    um.positionsBuf = {};
    um.attributesBuf = {};
    um.dagNodesBuf = {};
}

void GpuScene::retireUploadedMesh(UploadedMesh& um) {
    for (rhi::BufferHandle* h : {&um.meshletsBuf, &um.meshletVerticesBuf, &um.meshletTrianglesBuf,
                                 &um.positionsBuf, &um.attributesBuf, &um.dagNodesBuf}) {
        if (h->valid()) {
            device_.retireBuffer(*h);
        }
        *h = {};
    }
}

Result<GpuScene::UploadedMesh> GpuScene::buildUploadedMesh(const cyprisme::CyprismeAsset& asset,
                                                           std::string_view debugName,
                                                           MeshCpuData cpuData) {
    FlattenedMesh flat{};
    Status flatSt = flattenAsset(asset, flat);
    if (!flatSt.isOk()) {
        return flatSt;
    }

    rhi::UploadBatch batch(device_); // the six buffers in one submission
    auto uploadGpuBuf = [&](const void* src, u64 bytes,
                            std::string suffix) -> Result<rhi::BufferHandle> {
        const u64 allocBytes = std::max<u64>(16ull, bytes);
        rhi::BufferDesc bd{};
        bd.size = allocBytes;
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc;
        bd.memory = rhi::MemoryUsage::GpuOnly;
        bd.debugName = std::string(debugName) + "." + suffix;
        auto hRes = device_.createBuffer(bd);
        if (!hRes) {
            return hRes.status();
        }
        if (bytes > 0ull && src != nullptr) {
            Status upSt = device_.uploadBuffer(hRes.value(), src, bytes);
            if (!upSt.isOk()) {
                device_.destroyBuffer(hRes.value());
                return upSt;
            }
        }
        return hRes.value();
    };

    UploadedMesh um{};
    um.localSphere = asset.boundingSphere;
    um.meshletLodLevels = std::move(flat.meshletLodLevels);
    um.meshletIsRoot = std::move(flat.meshletIsRoot);
    um.meshletMaterials = std::move(flat.meshletMaterials); // InstanceDesc::materialSlot
    for (const auto& [pageIndex, range] : flat.pageMeshlets) {
        um.pageMeshlets[pageIndex] = PageMeshlets{range.first, range.second};
    }
    um.finestLod = flat.finestLod;
    um.lod0MeshletCount = flat.lod0MeshletCount;
    um.lod1MeshletCount = flat.lod1MeshletCount;
    um.mostClustersBySlot = std::move(flat.mostClustersBySlot);
    if (cpuData == MeshCpuData::Copy) {
        um.ownedAsset = std::make_unique<const cyprisme::CyprismeAsset>(asset);
    } else if (cpuData == MeshCpuData::HostKeeps) {
        um.hostAsset = &asset;
    }

    auto cleanup = [&]() { destroyUploadedMesh(um); };

    auto bMeshlets = uploadGpuBuf(
        flat.meshletStream.data(), flat.meshletStream.size(), "Meshlets");
    if (!bMeshlets) return bMeshlets.status();
    um.meshletsBuf = bMeshlets.value();

    auto bMVerts = uploadGpuBuf(flat.meshletVertices.data(),
                                flat.meshletVertices.size() * sizeof(u32), "MeshletVertices");
    if (!bMVerts) {
        cleanup();
        return bMVerts.status();
    }
    um.meshletVerticesBuf = bMVerts.value();

    auto bMTris = uploadGpuBuf(flat.meshletTriangles.data(), flat.meshletTriangles.size(),
                               "MeshletTriangles");
    if (!bMTris) {
        cleanup();
        return bMTris.status();
    }
    um.meshletTrianglesBuf = bMTris.value();

    auto bPos = uploadGpuBuf(flat.posPtr, flat.posBytes, "Positions");
    if (!bPos) {
        cleanup();
        return bPos.status();
    }
    um.positionsBuf = bPos.value();

    auto bAttr = uploadGpuBuf(flat.attribs.data(),
                              flat.attribs.size() * sizeof(cyprisme::gpu::GpuVertexAttribQuantized),
                              "Attributes");
    if (!bAttr) {
        cleanup();
        return bAttr.status();
    }
    um.attributesBuf = bAttr.value();

    auto bDag = uploadGpuBuf(asset.dagNodes.empty() ? nullptr : asset.dagNodes.data(),
                             asset.dagNodes.size() * sizeof(cyprisme::gpu::GpuDagNode), "DagNodes");
    if (!bDag) {
        cleanup();
        return bDag.status();
    }
    um.dagNodesBuf = bDag.value();
    if (Status st = batch.submit(); !st.isOk()) {
        cleanup();
        return st;
    }

    const auto posMode = asset.quantization.positionMode;
    um.header.meshletsAddr = device_.getBufferDeviceAddress(um.meshletsBuf);
    um.header.meshletVerticesAddr = device_.getBufferDeviceAddress(um.meshletVerticesBuf);
    um.header.meshletTrianglesAddr = device_.getBufferDeviceAddress(um.meshletTrianglesBuf);
    um.header.positionsAddr = device_.getBufferDeviceAddress(um.positionsBuf);
    um.header.attributesAddr = device_.getBufferDeviceAddress(um.attributesBuf);
    um.header.dagNodesAddr = device_.getBufferDeviceAddress(um.dagNodesBuf);
    um.header.quantOriginPad = {asset.quantization.origin.x, asset.quantization.origin.y,
                                asset.quantization.origin.z, static_cast<f32>(posMode)};
    um.header.quantScalePad = {asset.quantization.scale.x, asset.quantization.scale.y,
                               asset.quantization.scale.z, asset.boundingSphere.radius};
    um.header.meshletCount = static_cast<u32>(flat.meshlets.size());
    um.header.vertexCount = flat.vertexCount;
    um.header.dagNodeCount = static_cast<u32>(asset.dagNodes.size());
    um.header.maxLodLevel = asset.maxLodLevel;
    um.header.clusterLodsAddr =
        flat.clusterLodsOffset != 0ull ? um.header.meshletsAddr + flat.clusterLodsOffset : 0ull;
    um.bindPoseHeader = um.header;
    um.geometryVersion = nextGlobalGeometryVersion();
    return um;
}

Result<GpuScene::UploadedMesh> GpuScene::buildUploadedMeshAsync(
    const cyprisme::CyprismeAsset& asset, std::string_view debugName, MeshCpuData cpuData,
    u64& outTransferTimeline) {
    outTransferTimeline = 0ull;
    // The flattened CPU streams must stay alive until enqueueAsyncBufferUploads() copied them into
    // the staging ring (it copies synchronously before returning).
    FlattenedMesh flat{};
    Status flatSt = flattenAsset(asset, flat);
    if (!flatSt.isOk()) {
        return flatSt;
    }

    std::vector<rhi::AsyncBufferUpload> batchUploads;
    batchUploads.reserve(6u);

    auto allocGpuBuf = [&](const void* src, u64 bytes,
                           std::string suffix) -> Result<rhi::BufferHandle> {
        const u64 allocBytes = std::max<u64>(16ull, bytes);
        rhi::BufferDesc bd{};
        bd.size = allocBytes;
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc;
        bd.memory = rhi::MemoryUsage::GpuOnly;
        bd.debugName = std::string(debugName) + "." + suffix;
        auto hRes = device_.createBuffer(bd);
        if (!hRes) {
            return hRes.status();
        }
        if (bytes > 0ull && src != nullptr) {
            batchUploads.push_back({hRes.value(), 0ull, src, bytes});
        }
        return hRes.value();
    };

    UploadedMesh um{};
    um.localSphere = asset.boundingSphere;
    um.meshletLodLevels = std::move(flat.meshletLodLevels);
    um.meshletIsRoot = std::move(flat.meshletIsRoot);
    um.meshletMaterials = std::move(flat.meshletMaterials); // InstanceDesc::materialSlot
    for (const auto& [pageIndex, range] : flat.pageMeshlets) {
        um.pageMeshlets[pageIndex] = PageMeshlets{range.first, range.second};
    }
    um.finestLod = flat.finestLod;
    um.lod0MeshletCount = flat.lod0MeshletCount;
    um.lod1MeshletCount = flat.lod1MeshletCount;
    um.mostClustersBySlot = std::move(flat.mostClustersBySlot);
    if (cpuData == MeshCpuData::Copy) {
        um.ownedAsset = std::make_unique<const cyprisme::CyprismeAsset>(asset);
    } else if (cpuData == MeshCpuData::HostKeeps) {
        um.hostAsset = &asset;
    }

    auto cleanup = [&]() { destroyUploadedMesh(um); };

    auto bMeshlets = allocGpuBuf(
        flat.meshletStream.data(), flat.meshletStream.size(), "Meshlets");
    if (!bMeshlets) return bMeshlets.status();
    um.meshletsBuf = bMeshlets.value();

    auto bMVerts = allocGpuBuf(flat.meshletVertices.data(),
                               flat.meshletVertices.size() * sizeof(u32), "MeshletVertices");
    if (!bMVerts) {
        cleanup();
        return bMVerts.status();
    }
    um.meshletVerticesBuf = bMVerts.value();

    auto bMTris = allocGpuBuf(flat.meshletTriangles.data(), flat.meshletTriangles.size(),
                              "MeshletTriangles");
    if (!bMTris) {
        cleanup();
        return bMTris.status();
    }
    um.meshletTrianglesBuf = bMTris.value();

    auto bPos = allocGpuBuf(flat.posPtr, flat.posBytes, "Positions");
    if (!bPos) {
        cleanup();
        return bPos.status();
    }
    um.positionsBuf = bPos.value();

    auto bAttr = allocGpuBuf(flat.attribs.data(),
                             flat.attribs.size() * sizeof(cyprisme::gpu::GpuVertexAttribQuantized),
                             "Attributes");
    if (!bAttr) {
        cleanup();
        return bAttr.status();
    }
    um.attributesBuf = bAttr.value();

    auto bDag = allocGpuBuf(asset.dagNodes.empty() ? nullptr : asset.dagNodes.data(),
                            asset.dagNodes.size() * sizeof(cyprisme::gpu::GpuDagNode), "DagNodes");
    if (!bDag) {
        cleanup();
        return bDag.status();
    }
    um.dagNodesBuf = bDag.value();

    // Enqueue ALL 6 buffers in ONE zero-waitIdle Transfer queue staging ring-buffer submission!
    auto tlRes = device_.enqueueAsyncBufferUploads(batchUploads);
    if (!tlRes) {
        // Part of the batch may already be on the Transfer queue: the buffers cannot be destroyed
        // under it.
        retireUploadedMesh(um);
        return tlRes.status();
    }
    outTransferTimeline = tlRes.value();

    const auto posMode = asset.quantization.positionMode;
    um.header.meshletsAddr = device_.getBufferDeviceAddress(um.meshletsBuf);
    um.header.meshletVerticesAddr = device_.getBufferDeviceAddress(um.meshletVerticesBuf);
    um.header.meshletTrianglesAddr = device_.getBufferDeviceAddress(um.meshletTrianglesBuf);
    um.header.positionsAddr = device_.getBufferDeviceAddress(um.positionsBuf);
    um.header.attributesAddr = device_.getBufferDeviceAddress(um.attributesBuf);
    um.header.dagNodesAddr = device_.getBufferDeviceAddress(um.dagNodesBuf);
    um.header.quantOriginPad = {asset.quantization.origin.x, asset.quantization.origin.y,
                                asset.quantization.origin.z, static_cast<f32>(posMode)};
    um.header.quantScalePad = {asset.quantization.scale.x, asset.quantization.scale.y,
                               asset.quantization.scale.z, asset.boundingSphere.radius};
    um.header.meshletCount = static_cast<u32>(flat.meshlets.size());
    um.header.vertexCount = flat.vertexCount;
    um.header.dagNodeCount = static_cast<u32>(asset.dagNodes.size());
    um.header.maxLodLevel = asset.maxLodLevel;
    um.header.clusterLodsAddr =
        flat.clusterLodsOffset != 0ull ? um.header.meshletsAddr + flat.clusterLodsOffset : 0ull;
    um.bindPoseHeader = um.header;
    um.geometryVersion = nextGlobalGeometryVersion();
    return um;
}

Result<MeshHandle> GpuScene::uploadAsset(const cyprisme::CyprismeAsset& asset,
                                         std::string_view debugName, MeshCpuData cpuData) {
    CYVEYL_TRACE_SCOPE("Cyveyl.GpuScene.uploadAsset");
    auto res = buildUploadedMesh(asset, debugName, cpuData);
    if (!res) {
        return res.status();
    }
    UploadedMesh mesh = res.takeValue();
    mesh.uid = mesh.geometryVersion; // first version: unique, then kept
    mesh.createdSequence = nextSequence_++;
    u32 idx = 0u;
    if (!freeMeshSlots_.empty()) {
        // A removed slot: its generation was moved on when the previous mesh left.
        idx = freeMeshSlots_.back();
        freeMeshSlots_.pop_back();
        meshes_[idx] = std::move(mesh);
    } else {
        idx = static_cast<u32>(meshes_.size());
        meshes_.push_back(std::move(mesh));
    }
    if (idx >= meshGenerations_.size()) {
        meshGenerations_.resize(idx + 1u, 1u);
    }
    ++meshesVersion_;
    clusterTasksDirty_ = true;
    ++contentVersion_;
    return MeshHandle{idx, meshGenerations_[idx]};
}

bool GpuScene::isMeshAlive(MeshHandle handle) const noexcept {
    return handle.valid() && handle.index < meshes_.size() && meshes_[handle.index].alive &&
           meshGenerations_[handle.index] == handle.generation;
}

MeshHandle GpuScene::meshHandleAt(u32 index) const noexcept {
    return (index < meshes_.size() && meshes_[index].alive)
               ? MeshHandle{index, meshGenerations_[index]}
               : MeshHandle{};
}

void GpuScene::freeMeshSlot(u32 index) {
    for (usize i = 0u; i < pendingAsyncUploads_.size();) {
        if (pendingAsyncUploads_[i].mesh.index == index) {
            // Retired, not destroyed: the Transfer queue may still be writing these buffers.
            retireUploadedMesh(pendingAsyncUploads_[i].stagedMesh);
            pendingAsyncUploads_.erase(pendingAsyncUploads_.begin() +
                                       static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
    retireUploadedMesh(meshes_[index]);
    meshes_[index] = UploadedMesh{}; // zero GPU header, CPU data released
    meshes_[index].alive = false;
    if (++meshGenerations_[index] == 0u) {
        meshGenerations_[index] = 1u; // 0 marks an invalid handle
    }
    freeMeshSlots_.push_back(index);
    ++meshesVersion_;
    clusterTasksDirty_ = true;
    ++contentVersion_;
}

bool GpuScene::removeMesh(MeshHandle handle) {
    if (!isMeshAlive(handle)) {
        return false;
    }
    for (const SceneInstance& inst : instances_) {
        if (inst.alive && inst.desc.mesh.index == handle.index) {
            return false;
        }
    }
    for (const MassiveBatch& batch : massiveBatches_) {
        if (batch.desc.mesh.index == handle.index) {
            return false;
        }
    }
    freeMeshSlot(handle.index);
    return true;
}

void GpuScene::retireMeshSlots(u32 firstIndex) noexcept {
    // The next mesh uploaded into one of these slots gets another generation: handles of the
    // removed meshes are refused from now on.
    for (usize i = firstIndex; i < meshes_.size(); ++i) {
        if (++meshGenerations_[i] == 0u) {
            meshGenerations_[i] = 1u; // 0 marks an invalid handle
        }
    }
}

Status GpuScene::updateStreamedMesh(MeshHandle handle, const cyprisme::CyprismeAsset& asset,
                                    std::string_view debugName, MeshCpuData cpuData) {
    if (!isMeshAlive(handle)) {
        return Status::error(StatusCode::NotFound, "Invalid MeshHandle for updateStreamedMesh");
    }
    // No CPU wait on the Transfer timeline: the swap is performed by pollAsyncMeshUploads().
    auto res = beginAsyncStreamedMeshUpload(handle, asset, debugName, cpuData);
    if (!res) {
        return res.status();
    }
    (void)pollAsyncMeshUploads();
    return Status::ok();
}

Result<u64> GpuScene::beginAsyncStreamedMeshUpload(MeshHandle handle,
                                                   const cyprisme::CyprismeAsset& asset,
                                                   std::string_view debugName,
                                                   MeshCpuData cpuData) {
    CYVEYL_TRACE_SCOPE("Cyveyl.GpuScene.beginAsyncStreamedMeshUpload");
    if (!isMeshAlive(handle)) {
        return Result<u64>::error(StatusCode::NotFound,
                                  "Invalid MeshHandle for beginAsyncStreamedMeshUpload");
    }
    u64 transferTimeline = 0ull;
    auto res = buildUploadedMeshAsync(asset, debugName, cpuData, transferTimeline);
    if (!res) {
        return res.status();
    }
    pendingAsyncUploads_.push_back(
        PendingAsyncMeshUpload{handle, res.takeValue(), transferTimeline});
    return transferTimeline;
}

bool GpuScene::resolveCut(const UploadedMesh& mesh,
                          std::span<const cyprisme::SelectedClusterRef> refs,
                          std::vector<u32>& outFlat) {
    outFlat.clear();
    outFlat.reserve(refs.size());
    bool all = true;
    for (const auto& c : refs) {
        const auto it = mesh.pageMeshlets.find(c.pageIndex);
        if (it == mesh.pageMeshlets.end()) {
            all = false;
            continue;
        }
        const u32 flatIdx = it->second.first + c.localMeshletIndex;
        if (flatIdx >= mesh.header.meshletCount || c.localMeshletIndex >= it->second.count) {
            all = false;
            continue;
        }
        outFlat.push_back(flatIdx);
    }
    return all;
}

void GpuScene::reresolveCutAfterSwap(UploadedMesh& mesh) {
    std::vector<u32> flat;
    if (!mesh.requestedCutRefs.empty() && resolveCut(mesh, mesh.requestedCutRefs, flat)) {
        mesh.activeCutMeshlets = std::move(flat);
        mesh.resolvedCutRefs = mesh.requestedCutRefs;
        return;
    }
    if (!mesh.resolvedCutRefs.empty() && resolveCut(mesh, mesh.resolvedCutRefs, flat)) {
        mesh.activeCutMeshlets = std::move(flat);
        return;
    }
    // Neither the requested nor the previous cut is fully resident in the new streams: fall back to
    // the finest whole resident LOD (no holes) until the streaming manager selects a new cut.
    mesh.activeCutMeshlets.clear();
    mesh.resolvedCutRefs.clear();
}

void GpuScene::swapInMesh(u32 meshIndex, UploadedMesh&& newMesh) {
    UploadedMesh& old = meshes_[meshIndex];
    newMesh.requestedCutRefs = std::move(old.requestedCutRefs);
    newMesh.resolvedCutRefs = std::move(old.resolvedCutRefs);
    newMesh.uid = old.uid;
    newMesh.createdSequence = old.createdSequence;
    retireUploadedMesh(old);
    old = std::move(newMesh);
    reresolveCutAfterSwap(old);
    ++meshesVersion_;
    clusterTasksDirty_ = true;
    ++contentVersion_;
}

u32 GpuScene::pollAsyncMeshUploads() {
    CYVEYL_TRACE_SCOPE("Cyveyl.GpuScene.pollAsyncMeshUploads");
    u32 swappedCount = 0u;
    for (usize i = 0u; i < pendingAsyncUploads_.size();) {
        auto& pending = pendingAsyncUploads_[i];
        if (!device_.isTimelineComplete(rhi::QueueType::Transfer, pending.transferTimelineValue)) {
            ++i;
            continue;
        }
        bool supersededByCompletedLater = false;
        for (usize j = i + 1u; j < pendingAsyncUploads_.size(); ++j) {
            if (pendingAsyncUploads_[j].mesh == pending.mesh &&
                device_.isTimelineComplete(rhi::QueueType::Transfer,
                                           pendingAsyncUploads_[j].transferTimelineValue)) {
                supersededByCompletedLater = true;
                break;
            }
        }
        if (!supersededByCompletedLater && isMeshAlive(pending.mesh)) {
            swapInMesh(pending.mesh.index, std::move(pending.stagedMesh));
            ++swappedCount;
        } else {
            retireUploadedMesh(pending.stagedMesh);
        }
        pendingAsyncUploads_.erase(pendingAsyncUploads_.begin() + static_cast<std::ptrdiff_t>(i));
    }
    device_.collectGarbage();
    return swappedCount;
}

void GpuScene::setMeshActiveCut(MeshHandle handle,
                                std::span<const cyprisme::SelectedClusterRef> cut) {
    if (!isMeshAlive(handle)) {
        return;
    }
    auto& mesh = meshes_[handle.index];
    mesh.requestedCutRefs.assign(cut.begin(), cut.end());

    std::vector<u32> flat;
    const bool all = resolveCut(mesh, cut, flat);
    std::vector<u32> newActive;
    if (cut.empty()) {
        mesh.resolvedCutRefs.clear();
    } else if (all) {
        newActive = std::move(flat);
        mesh.resolvedCutRefs = mesh.requestedCutRefs;
    } else if (!mesh.resolvedCutRefs.empty()) {
        // Some referenced pages are not on the GPU yet (upload in flight): keep rendering the
        // previous crack-free cut, the requested one is applied when the upload is swapped in.
        return;
    } else {
        newActive = std::move(flat); // best effort (no previous cut available)
    }
    if (newActive != mesh.activeCutMeshlets) {
        mesh.activeCutMeshlets = std::move(newActive);
        clusterTasksDirty_ = true;
        ++contentVersion_;
    }
}

void GpuScene::bindDeformedPositions(MeshHandle handle,
                                     rhi::BufferHandle deformedPositionsFloat4Buf,
                                     rhi::BufferHandle deformedMeshletsBuf,
                                     rhi::BufferHandle deformedNormalsFloat4Buf,
                                     rhi::BufferHandle deformedTangentsBuf,
                                     rhi::BufferHandle prevPositionsFloat4Buf) {
    if (!isMeshAlive(handle) || !deformedPositionsFloat4Buf.valid()) {
        return;
    }
    auto& mesh = meshes_[handle.index];
    auto addrOrZero = [this](rhi::BufferHandle h) {
        return h.valid() ? device_.getBufferDeviceAddress(h) : 0ull;
    };
    mesh.header.positionsAddr = device_.getBufferDeviceAddress(deformedPositionsFloat4Buf);
    mesh.header.quantOriginPad.w = 0.0f; // Float32 (GpuPositionFloat4)
    mesh.header.meshletsAddr = deformedMeshletsBuf.valid()
                                   ? device_.getBufferDeviceAddress(deformedMeshletsBuf)
                                   : mesh.bindPoseHeader.meshletsAddr;
    mesh.header.deformedNormalsAddr = addrOrZero(deformedNormalsFloat4Buf);
    mesh.header.deformedTangentsAddr = addrOrZero(deformedTangentsBuf);
    // 0 = no previous deformation: zero deformation motion (shaders use the current positions).
    mesh.header.prevPositionsAddr = addrOrZero(prevPositionsFloat4Buf);
    ++meshesVersion_;
    ++contentVersion_; // new skin deformation
}

void GpuScene::unbindDeformedPositions(MeshHandle handle) {
    if (!isMeshAlive(handle)) {
        return;
    }
    UploadedMesh& mesh = meshes_[handle.index];
    mesh.header = mesh.bindPoseHeader;
    ++meshesVersion_;
    ++contentVersion_;
}

Result<InstanceHandle> GpuScene::addInstance(const InstanceDesc& desc) {
    if (!isMeshAlive(desc.mesh)) {
        return Result<InstanceHandle>::error(StatusCode::InvalidArgument, "Invalid MeshHandle");
    }
    SceneInstance inst{};
    inst.desc = desc;
    inst.prevWorldPos = desc.worldPos;
    inst.prevRotation = desc.rotation;
    inst.prevScale = desc.scale;
    inst.hasPrev = false;
    inst.createdSequence = nextSequence_++;
    u32 idx = 0u;
    if (!freeInstanceSlots_.empty()) {
        // A removed slot: its generation was moved on when the instance left. No previous
        // transform: the newcomer has no motion on its first frame.
        idx = freeInstanceSlots_.back();
        freeInstanceSlots_.pop_back();
        instances_[idx] = inst;
    } else {
        idx = static_cast<u32>(instances_.size());
        instances_.push_back(inst);
    }
    if (idx >= instanceGenerations_.size()) {
        instanceGenerations_.resize(idx + 1u, 1u);
    }
    clusterTasksDirty_ = true;
    ++contentVersion_;
    return InstanceHandle{idx, instanceGenerations_[idx]};
}

void GpuScene::endInstance(u32 slot) noexcept {
    SceneInstance& inst = instances_[slot];
    inst.alive = false;
    inst.hasPrev = false;
    inst.firstClusterTask = 0u;
    inst.clusterTaskCount = 0u;
    if (++instanceGenerations_[slot] == 0u) {
        instanceGenerations_[slot] = 1u; // 0 marks an invalid handle
    }
}

GpuScene::SceneInstance* GpuScene::liveInstance(InstanceHandle handle) noexcept {
    if (!handle.valid() || handle.index >= instances_.size()) {
        return nullptr;
    }
    SceneInstance& inst = instances_[handle.index];
    return (inst.alive && instanceGenerations_[handle.index] == handle.generation) ? &inst
                                                                                 : nullptr;
}

bool GpuScene::removeInstance(InstanceHandle handle) {
    if (liveInstance(handle) == nullptr) {
        return false;
    }
    endInstance(handle.index);
    freeInstanceSlots_.push_back(handle.index);
    clusterTasksDirty_ = true;
    ++contentVersion_;
    return true;
}

bool GpuScene::isInstanceAlive(InstanceHandle handle) const noexcept {
    return const_cast<GpuScene*>(this)->liveInstance(handle) != nullptr;
}

void GpuScene::updateInstanceTransform(InstanceHandle handle, const cyskalyr::DVec3& worldPos,
                                       const cyskalyr::Quat& rotation,
                                       const cyskalyr::Vec3& scale) {
    SceneInstance* const live = liveInstance(handle);
    if (live == nullptr) {
        return;
    }
    // The previous-frame transform is refreshed by syncToGpu() (once per frame), not here.
    auto& inst = *live;
    const bool same = inst.desc.worldPos.x == worldPos.x && inst.desc.worldPos.y == worldPos.y &&
                      inst.desc.worldPos.z == worldPos.z &&
                      std::memcmp(&inst.desc.rotation, &rotation, sizeof(rotation)) == 0 &&
                      std::memcmp(&inst.desc.scale, &scale, sizeof(scale)) == 0;
    if (!same) {
        ++contentVersion_;
    }
    inst.desc.worldPos = worldPos;
    inst.desc.rotation = rotation;
    inst.desc.scale = scale;
}

void GpuScene::setInstanceMaterial(InstanceHandle handle, u32 materialIndex) {
    SceneInstance* const live = liveInstance(handle);
    if (live == nullptr) {
        return;
    }
    if (live->desc.materialIndex != materialIndex) {
        ++contentVersion_;
    }
    live->desc.materialIndex = materialIndex;
}

Result<u32> GpuScene::addMassiveInstanceBatch(const MassiveInstanceBatchDesc& desc,
                                              std::span<const CompactInstanceData> instances) {
    if (!isMeshAlive(desc.mesh)) {
        return Result<u32>::error(StatusCode::InvalidArgument,
                                  "Invalid MeshHandle for addMassiveInstanceBatch");
    }
    if (instances.empty()) {
        return Result<u32>::error(StatusCode::InvalidArgument,
                                  "addMassiveInstanceBatch requires at least 1 instance");
    }

    rhi::BufferDesc bd{};
    bd.size = alignUp(static_cast<u64>(instances.size()) * sizeof(CompactInstanceData), 256ull);
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
               rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::GpuOnly;
    bd.debugName = desc.debugName + ".CompactInstances";

    auto bufRes = device_.createBuffer(bd);
    if (!bufRes) {
        return bufRes.status();
    }
    Status upSt = device_.uploadBuffer(
        bufRes.value(), instances.data(),
        static_cast<u64>(instances.size()) * sizeof(CompactInstanceData));
    if (!upSt.isOk()) {
        device_.destroyBuffer(bufRes.value());
        return upSt;
    }

    MassiveBatch batch{};
    batch.desc = desc;
    batch.compactInstancesBuf = bufRes.value();
    batch.instanceCount = static_cast<u32>(instances.size());
    for (const CompactInstanceData& ci : instances) {
        if (ci.materialOverride != 0xFFFFFFFFu) {
            batch.overrideMaterials.push_back(ci.materialOverride);
        }
    }
    std::sort(batch.overrideMaterials.begin(), batch.overrideMaterials.end());
    batch.overrideMaterials.erase(
        std::unique(batch.overrideMaterials.begin(), batch.overrideMaterials.end()),
        batch.overrideMaterials.end());

    const u32 batchIdx = static_cast<u32>(massiveBatches_.size());
    massiveBatches_.push_back(std::move(batch));
    massiveTotalInstances_ += static_cast<u32>(instances.size());
    ++contentVersion_;
    return batchIdx;
}

void GpuScene::setMaxVisibleMassiveInstances(u32 count) {
    if (maxVisibleMassiveInstances_ != count) {
        maxVisibleMassiveInstances_ = count;
        ++contentVersion_;
    }
}

void GpuScene::clearMassiveInstanceBatches() {
    // In-flight frames may still cull/draw these compact instances: retire, never destroy.
    for (auto& b : massiveBatches_) {
        if (b.compactInstancesBuf.valid()) {
            device_.retireBuffer(b.compactInstancesBuf);
        }
        b.compactInstancesBuf = {};
    }
    massiveBatches_.clear();
    massiveTotalInstances_ = 0u;
    ++contentVersion_;
}

u32 GpuScene::addMaterial(const GpuMaterial& mat) {
    u32 idx = 0u;
    if (!freeMaterialSlots_.empty()) {
        idx = freeMaterialSlots_.back();
        freeMaterialSlots_.pop_back();
        materials_[idx] = mat;
        materialSequence_[idx] = nextSequence_++;
    } else {
        idx = static_cast<u32>(materials_.size());
        materials_.push_back(mat);
        materialSequence_.push_back(nextSequence_++);
    }
    ++materialsVersion_;
    ++contentVersion_;
    return idx;
}

bool GpuScene::isMaterialAlive(u32 materialIndex) const noexcept {
    return materialIndex < materialSequence_.size() && materialSequence_[materialIndex] != 0ull;
}

void GpuScene::freeMaterialSlot(u32 index) {
    materials_[index] = GpuMaterial{};
    materialSequence_[index] = 0ull;
    freeMaterialSlots_.push_back(index);
    ++materialsVersion_;
    ++contentVersion_;
}

bool GpuScene::removeMaterial(u32 materialIndex) {
    if (!isMaterialAlive(materialIndex)) {
        return false;
    }
    for (const SceneInstance& inst : instances_) {
        if (inst.alive && inst.desc.materialIndex == materialIndex) {
            return false;
        }
    }
    for (const MassiveBatch& batch : massiveBatches_) {
        if (batch.desc.materialIndex == materialIndex ||
            std::binary_search(batch.overrideMaterials.begin(), batch.overrideMaterials.end(),
                               materialIndex)) {
            return false;
        }
    }
    freeMaterialSlot(materialIndex);
    return true;
}

void GpuScene::updateMaterial(u32 materialIndex, const GpuMaterial& mat) {
    if (isMaterialAlive(materialIndex)) {
        materials_[materialIndex] = mat;
        ++materialsVersion_;
        ++contentVersion_;
    }
}

GpuLight packLight(const LightDesc& l, const cyskalyr::DVec3& cameraWorldPos,
                   u32 shadowSlot) noexcept {
    GpuLight gl{};
    if (l.type == LightType::Directional) {
        const cyskalyr::Vec3 d =
            cyskalyr::normalizeOr(l.direction, cyskalyr::Vec3::up(), kMinNormalizeLength);
        gl.posOrDirAndType = {d.x, d.y, d.z, 0.0f};
    } else {
        const cyskalyr::Vec3 rel = cyskalyr::toCameraRelative(l.worldPos, cameraWorldPos);
        gl.posOrDirAndType = {rel.x, rel.y, rel.z, static_cast<f32>(l.type)};
    }
    gl.colorAndIntensity = {l.color.x, l.color.y, l.color.z, l.intensity};
    if (l.type == LightType::AreaRect) {
        // Lengths in centimetres: at least 5 cm half sizes and a 50 cm range.
        gl.radiusAndRange = {std::max(5.0f, l.rectHalfWidth), std::max(50.0f, l.range),
                             std::max(5.0f, l.rectHalfHeight), l.rectRollRad};
    } else {
        // Clamp the inner cone first so the outer clamp bounds are always ordered
        // (std::clamp with lo > hi is UB): inner <= 1.55 -> inner + 0.01 <= 1.56.
        const f32 innerRad = std::clamp(l.spotInnerConeRad, 0.01f, 1.55f);
        const f32 outerRad = std::clamp(l.spotOuterConeRad, innerRad + 0.01f, 1.56f);
        // A directional light's x is the tangent of its angular radius, not a length.
        const f32 radius = (l.type == LightType::Directional) ? l.angularRadius : l.radius;
        gl.radiusAndRange = {radius, l.range, cyskalyr::cos(innerRad), cyskalyr::cos(outerRad)};
    }
    gl.flags = l.castShadows ? 1u : 0u;
    gl.shadowSlot = shadowSlot;
    const cyskalyr::Vec3 sd =
        cyskalyr::normalizeOr(l.direction, -cyskalyr::Vec3::up(), kMinNormalizeLength);
    gl.spotDirXY = cyskalyr::packHalf2x16(sd.x, sd.y);
    gl.spotDirZ = cyskalyr::packHalf2x16(sd.z, 0.0f);
    return gl;
}

void GpuScene::setLuminanceUnit(f32 nits) noexcept {
    if (!(nits > 0.0f) || !std::isfinite(nits) || nits == luminanceUnit_) {
        return;
    }
    luminanceUnit_ = nits;
    ++materialsVersion_;
    touchLights();
}

void GpuScene::touchLights() noexcept {
    static std::atomic<u64> next{0ull};
    lightsVersion_ = ++next;
    ++contentVersion_;
}

u32 GpuScene::addLight(const LightDesc& light) {
    u32 id = 0u;
    if (!freeLightSlots_.empty()) {
        id = freeLightSlots_.back();
        freeLightSlots_.pop_back();
    } else {
        // Without removal the id is the position. After clearLights() the slots are there already,
        // with their generation.
        id = static_cast<u32>(lights_.size());
        if (id >= lightSlots_.size()) {
            lightSlots_.resize(id + 1u);
        }
    }
    LightSlot& slot = lightSlots_[id];
    slot.index = static_cast<u32>(lights_.size());
    lights_.push_back(light);
    lightKeys_.push_back((static_cast<u64>(slot.generation) << 32u) | id);
    touchLights();
    return id;
}

bool GpuScene::isLightAlive(u32 lightId) const noexcept {
    return lightIndex(lightId) != 0xFFFFFFFFu;
}

u32 GpuScene::lightIndex(u32 lightId) const noexcept {
    return lightId < lightSlots_.size() ? lightSlots_[lightId].index : 0xFFFFFFFFu;
}

bool GpuScene::updateLight(u32 lightId, const LightDesc& light) {
    const u32 index = lightIndex(lightId);
    if (index == 0xFFFFFFFFu) {
        return false;
    }
    lights_[index] = light;
    touchLights();
    return true;
}

bool GpuScene::removeLight(u32 lightId) {
    const u32 index = lightIndex(lightId);
    if (index == 0xFFFFFFFFu) {
        return false;
    }
    lights_.erase(lights_.begin() + index);
    lightKeys_.erase(lightKeys_.begin() + index);
    for (usize i = index; i < lightKeys_.size(); ++i) {
        lightSlots_[static_cast<u32>(lightKeys_[i])].index = static_cast<u32>(i);
    }
    lightSlots_[lightId].index = 0xFFFFFFFFu;
    ++lightSlots_[lightId].generation; // the light that takes this id is another one
    freeLightSlots_.push_back(lightId);
    touchLights();
    return true;
}

void GpuScene::clearLights() {
    for (LightSlot& slot : lightSlots_) {
        slot.index = 0xFFFFFFFFu;
    }
    freeLightSlots_.clear();
    lights_.clear();
    lightKeys_.clear();
    touchLights();
}

u32 GpuScene::addDecal(const DecalDesc& decal) {
    const u32 idx = static_cast<u32>(decals_.size());
    decals_.push_back(decal);
    ++contentVersion_;
    return idx;
}

void GpuScene::clearDecals() {
    decals_.clear();
    ++contentVersion_;
}

Status GpuScene::ensureDynamicBuffer(rhi::BufferHandle& handle, u64 requiredBytes,
                                     std::string_view name, rhi::MemoryUsage memory) {
    const u64 minBytes = std::max<u64>(64ull, requiredBytes);
    if (handle.valid()) {
        auto infoRes = device_.bufferInfo(handle);
        if (infoRes && infoRes.value().size >= minBytes) {
            return Status::ok();
        }
        // Grown: the previous buffer may still be read by in-flight frames on any queue.
        device_.retireBuffer(handle);
        handle = {};
    }

    rhi::BufferDesc bd{};
    // Grow geometrically so steadily increasing scenes do not reallocate every frame.
    bd.size = alignUp(std::max<u64>(minBytes, minBytes + minBytes / 2ull), 256ull);
    // TransferSrc: a host can read back the list of clusterTasksBuffer(), written by the CPU or the GPU.
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
               rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc;
    bd.memory = memory;
    bd.debugName = std::string(name);

    auto res = device_.createBuffer(bd);
    if (!res) {
        return res.status();
    }
    handle = res.value();
    return Status::ok();
}

void GpuScene::rebuildClusterTasks() {
    clusterTasksCpu_.assign(1u, GpuClusterTask{}); // the count, set below
    lodChunksCpu_.clear();
    u32 lodTasks = 0u; // the most the GPU can choose
    for (u32 i = 0u; i < static_cast<u32>(instances_.size()); ++i) {
        auto& inst = instances_[i];
        if (!inst.alive) {
            inst.firstClusterTask = 0u;
            inst.clusterTaskCount = 0u;
            continue; // a removed instance draws nothing
        }
        const auto& mesh = meshes_[inst.desc.mesh.index];
        const u32 firstTask = static_cast<u32>(clusterTasksCpu_.size()) - 1u;
        // An instance of one material slot draws the meshlets of that slot only.
        const u32 slot = inst.desc.materialSlot;
        const u32 slotsFrom = inst.desc.alsoSlotsFrom;
        // The GPU chooses the levels of this one, 64 meshlets at a time (ClusterLod.slang).
        if (meshDetailPixels_ > 0.0f && inst.desc.forcedLodLevel == kInvalidIndex &&
            mesh.activeCutMeshlets.empty() && !mesh.mostClustersBySlot.empty()) {
            const u32 slots = slot == kInvalidIndex ? 0xFFFFFFFFu
                                                    : (std::min(slot, 0xFFFEu) |
                                                       std::min(slotsFrom, 0xFFFFu) << 16u);
            u32 most = 0u;
            for (u32 s = 0u; s < static_cast<u32>(mesh.mostClustersBySlot.size()); ++s) {
                most += slot == kInvalidIndex || s == slot || s >= slotsFrom ? mesh.mostClustersBySlot[s] : 0u;
            }
            for (u32 first = 0u; most > 0u && first < mesh.header.meshletCount; first += 64u) {
                lodChunksCpu_.push_back(
                    GpuClusterChunk{i, first, std::min(64u, mesh.header.meshletCount - first), slots});
            }
            lodTasks += most;
            inst.firstClusterTask = 0u;
            inst.clusterTaskCount = 0u;
            continue;
        }
        const auto otherSlot = [&mesh, slot, slotsFrom](u32 mi) {
            if (slot == kInvalidIndex) {
                return false;
            }
            const u32 own = mi < mesh.meshletMaterials.size() ? mesh.meshletMaterials[mi] : kInvalidIndex;
            return own != slot && (own == kInvalidIndex || slotsFrom == kInvalidIndex || own < slotsFrom);
        };
        if (inst.desc.forcedLodLevel == kInvalidIndex && !mesh.activeCutMeshlets.empty()) {
            for (const u32 mi : mesh.activeCutMeshlets) {
                if (mi < mesh.header.meshletCount && !otherSlot(mi)) {
                    const u32 lod =
                        (mi < mesh.meshletLodLevels.size()) ? mesh.meshletLodLevels[mi] : 0u;
                    clusterTasksCpu_.push_back(GpuClusterTask{i, inst.desc.mesh.index, mi, lod});
                }
            }
        } else {
            const u32 targetLod = (inst.desc.forcedLodLevel != kInvalidIndex)
                                      ? inst.desc.forcedLodLevel
                                      : mesh.finestLod;
            for (u32 mi = 0u; mi < mesh.header.meshletCount; ++mi) {
                const u32 lod = mesh.meshletLodLevels[mi];
                if (!detail::isMeshletAtLod(lod, mesh.meshletIsRoot[mi] != 0u, targetLod) || otherSlot(mi)) {
                    continue;
                }
                clusterTasksCpu_.push_back(GpuClusterTask{i, inst.desc.mesh.index, mi, lod});
            }
        }
        inst.firstClusterTask = firstTask;
        inst.clusterTaskCount = static_cast<u32>(clusterTasksCpu_.size()) - 1u - firstTask;
    }
    const u32 cpuTasks = static_cast<u32>(clusterTasksCpu_.size()) - 1u;
    clusterTasksCpu_[0].instanceIndex = cpuTasks;
    totalClusterTasks_ = cpuTasks + lodTasks;
    if (!lodChunksCpu_.empty()) { // the tasks above go into the list the GPU writes
        for (u32 first = 0u; first < cpuTasks; first += 64u) {
            lodChunksCpu_.push_back(GpuClusterChunk{kInvalidIndex, first, std::min(64u, cpuTasks - first)});
        }
    }
    clusterTasksDirty_ = false;
    ++clusterTasksVersion_;
}

Status GpuScene::syncToGpu(const Camera& camera, u32 hizMipCount, u32 frameSlot) {
    CYVEYL_TRACE_SCOPE("Cyveyl.GpuScene.syncToGpu");
    const u32 slot = frameSlot % kMaxFrameSlots;
    activeFrameSlot_ = slot;

    // 0. Non-blocking poll: atomically swap any completed Transfer-queue streamed meshes
    //    (the DAG cut is re-resolved against each new page layout inside the swap).
    (void)pollAsyncMeshUploads();

    // 1. Camera UBO/BDA (per frame-slot for lock-free Frames-in-Flight pipelining)
    const GpuCameraData camData = camera.buildGpuData(hizMipCount);
    Status st = ensureDynamicBuffer(cameraBuffer_[slot], sizeof(GpuCameraData), "Cyveyl.CameraData");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(cameraBuffer_[slot], &camData, sizeof(GpuCameraData));
    if (!st.isOk()) {
        return st;
    }

    // 2. Mesh headers (per frame slot, re-uploaded only when this slot's copy is stale)
    if (meshesSlotVersion_[slot] != meshesVersion_ || !meshesBuffer_[slot].valid()) {
        std::vector<GpuMeshHeader> headers;
        headers.reserve(std::max<usize>(1u, meshes_.size()));
        for (const auto& m : meshes_) {
            headers.push_back(m.header);
        }
        if (headers.empty()) {
            headers.push_back(GpuMeshHeader{});
        }
        st = ensureDynamicBuffer(meshesBuffer_[slot], headers.size() * sizeof(GpuMeshHeader),
                                 "Cyveyl.MeshHeaders");
        if (!st.isOk()) {
            return st;
        }
        st = device_.uploadBuffer(meshesBuffer_[slot], headers.data(),
                                  headers.size() * sizeof(GpuMeshHeader));
        if (!st.isOk()) {
            return st;
        }
        meshesSlotVersion_[slot] = meshesVersion_;
    }

    // 3. Cluster tasks: rebuilt on the CPU only when instances / residency / DAG cuts changed.
    if (clusterTasksDirty_) {
        rebuildClusterTasks();
    }

    // 3a. Camera-relative instance transforms (double -> float via cyskalyr::toCameraRelative),
    //     written into a table kept between frames (no per-frame allocation).
    std::vector<GpuInstanceData>& gpuInstances = instanceUploadScratch_;
    gpuInstances.resize(instances_.size());
    instanceBoundsCamRel_ = cyskalyr::Aabb{};

    // The transforms are relative to the camera, so every instance is computed again each frame
    // the camera moves: three matrices and an inverse each (about 10 ms for 100 000 instances on
    // one thread). From 2 x kInstancesPerRange instances they go by ranges to the host's
    // executor (graph::setRecordingExecutor), when there is one; without it, the calling thread
    // does them all and no thread is created. Each instance only writes its own entry, and a box
    // is a min and a max: the table and the bounds are the same whoever computes them.
    const auto fillInstances = [&](u32 firstInstance, u32 endInstance, cyskalyr::Aabb& bounds) {
        for (u32 i = firstInstance; i < endInstance; ++i) {
            const auto& inst = instances_[i];
            if (!inst.alive) {
                gpuInstances[i] = GpuInstanceData{}; // free slot: no cluster task points at it
                continue;
            }
            const auto& mesh = meshes_[inst.desc.mesh.index];

            const cyskalyr::Vec3 relPos =
                cyskalyr::toCameraRelative(inst.desc.worldPos, camera.worldPosition());
            const cyskalyr::Vec3 prevRelPos =
                cyskalyr::toCameraRelative(inst.hasPrev ? inst.prevWorldPos : inst.desc.worldPos,
                                           camera.prevWorldPosition());

            const cyskalyr::Quat rotation = unitRotation(inst.desc.rotation);
            const cyskalyr::Mat4 model = cyskalyr::Mat4::fromTRS(relPos, rotation, inst.desc.scale);
            const cyskalyr::Mat4 prevModel = cyskalyr::Mat4::fromTRS(
                prevRelPos, inst.hasPrev ? unitRotation(inst.prevRotation) : rotation,
                inst.hasPrev ? inst.prevScale : inst.desc.scale);
            const cyskalyr::Mat4 invModel =
                invertRigidScaleMat4(relPos, inst.desc.rotation, inst.desc.scale);

            const cyskalyr::Vec3 sphereCenter =
                cyskalyr::transformPoint(model, mesh.localSphere.center);
            const f32 maxScale =
                std::max({std::abs(inst.desc.scale.x), std::abs(inst.desc.scale.y),
                          std::abs(inst.desc.scale.z)});

            GpuInstanceData& gi = gpuInstances[i];
            gi = GpuInstanceData{};
            gi.modelMatrix = model;
            gi.prevModelMatrix = prevModel;
            gi.invModelMatrix = invModel;
            gi.boundingSphere = {sphereCenter.x, sphereCenter.y, sphereCenter.z,
                                 mesh.localSphere.radius * maxScale};
            const f32 worldRadius = mesh.localSphere.radius * maxScale;
            bounds.expand(cyskalyr::Aabb{
                sphereCenter - cyskalyr::Vec3{worldRadius, worldRadius, worldRadius},
                sphereCenter + cyskalyr::Vec3{worldRadius, worldRadius, worldRadius}});
            gi.meshIndex = inst.desc.mesh.index;
            gi.materialIndex = inst.desc.materialIndex;
            gi.flags = inst.desc.flags;
            gi.firstClusterTask = inst.firstClusterTask;
            gi.clusterTaskCount = inst.clusterTaskCount;
        }
    };
    constexpr u32 kInstancesPerRange = 2048u;
    const u32 instanceCount = static_cast<u32>(instances_.size());
    graph::IRecordingExecutor* const executor = graph::recordingExecutor();
    if (executor != nullptr && instanceCount >= 2u * kInstancesPerRange) {
        const u32 ranges = (instanceCount + kInstancesPerRange - 1u) / kInstancesPerRange;
        instanceBoundsScratch_.assign(ranges, cyskalyr::Aabb{});
        executor->parallelFor(ranges, [&](u32 range) {
            const u32 first = range * kInstancesPerRange;
            cyskalyr::Aabb bounds; // on the stack: neighbours in the scratch share cache lines
            fillInstances(first, std::min(instanceCount, first + kInstancesPerRange), bounds);
            instanceBoundsScratch_[range] = bounds;
        });
        for (const cyskalyr::Aabb& bounds : instanceBoundsScratch_) {
            instanceBoundsCamRel_.expand(bounds);
        }
    } else {
        fillInstances(0u, instanceCount, instanceBoundsCamRel_);
    }

    if (gpuInstances.empty()) {
        gpuInstances.push_back(GpuInstanceData{});
    }
    massiveBaseInstanceOffset_ = static_cast<u32>(gpuInstances.size());
    const usize totalInstanceCapacity =
        gpuInstances.size() + std::min(maxVisibleMassiveInstances_, massiveTotalInstances_);
    st = ensureDynamicBuffer(instancesBuffer_[slot],
                             totalInstanceCapacity * sizeof(GpuInstanceData), "Cyveyl.Instances");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(instancesBuffer_[slot], gpuInstances.data(),
                              gpuInstances.size() * sizeof(GpuInstanceData));
    if (!st.isOk()) {
        return st;
    }

    // 3b. Massive GPU Indirect Instance Batch Headers (O(batchCount) CPU work, zero per-instance loop!)
    if (!massiveBatches_.empty()) {
        std::vector<GpuMassiveBatchHeader> batchHeaders;
        batchHeaders.reserve(massiveBatches_.size());
        for (const auto& mb : massiveBatches_) {
            const auto& mesh = meshes_[mb.desc.mesh.index];
            const cyskalyr::Vec3 originCamRel =
                cyskalyr::toCameraRelative(mb.desc.batchOrigin, camera.worldPosition());
            const cyskalyr::Vec3 prevOriginCamRel =
                cyskalyr::toCameraRelative(mb.desc.batchOrigin, camera.prevWorldPosition());
            GpuMassiveBatchHeader hdr{};
            hdr.instancesAddr = device_.getBufferDeviceAddress(mb.compactInstancesBuf);
            hdr.instanceCount = mb.instanceCount;
            hdr.meshIndex = mb.desc.mesh.index;
            // The GPU culling sphere is centred on the instance pivot (it never sees
            // localSphere.center): the radius has to reach the far side of the mesh from there.
            hdr.batchOriginCamRelAndRadius = {
                originCamRel.x, originCamRel.y, originCamRel.z,
                cyskalyr::length(mesh.localSphere.center) + mesh.localSphere.radius};
            hdr.prevBatchOriginCamRelAndLod1 = {prevOriginCamRel.x, prevOriginCamRel.y,
                                                prevOriginCamRel.z, mb.desc.lod1Distance};
            hdr.windAndDist = {mb.desc.maxDrawDistance, mb.desc.windStrength,
                               mb.desc.windFrequency, animationTimeSec_};
            hdr.prevTimeSec = prevAnimationTimeSec_.value_or(animationTimeSec_);
            hdr.defaultMaterialIndex = mb.desc.materialIndex;
            hdr.lod0MeshletCount = mesh.lod0MeshletCount;
            hdr.lod1FirstMeshlet = mesh.lod0MeshletCount;
            hdr.lod1MeshletCount = mesh.lod1MeshletCount;
            hdr.lodMeshletsAddr = device_.getBufferDeviceAddress(mesh.meshletsBuf) +
                                  u64{mesh.header.meshletCount} * sizeof(cyprisme::gpu::GpuMeshlet);
            batchHeaders.push_back(hdr);
        }
        st = ensureDynamicBuffer(massiveBatchesBuffer_[slot],
                                 batchHeaders.size() * sizeof(GpuMassiveBatchHeader),
                                 "Cyveyl.MassiveBatchHeaders");
        if (!st.isOk()) {
            return st;
        }
        st = device_.uploadBuffer(massiveBatchesBuffer_[slot], batchHeaders.data(),
                                  batchHeaders.size() * sizeof(GpuMassiveBatchHeader));
        if (!st.isOk()) {
            return st;
        }
    }

    // 3c. Cluster tasks upload into this slot only when its copy is older than the CPU list.
    if (clusterTasksSlotVersion_[slot] != clusterTasksVersion_ || !clusterTasksBuffer_[slot].valid()) {
        const void* const taskData = clusterTasksCpu_.data(); // never empty: its count comes first
        const u64 taskBytes = clusterTasksCpu_.size() * sizeof(GpuClusterTask);
        st = ensureDynamicBuffer(clusterTasksBuffer_[slot], taskBytes, "Cyveyl.ClusterTasks");
        if (!st.isOk()) {
            return st;
        }
        st = device_.uploadBuffer(clusterTasksBuffer_[slot], taskData, taskBytes);
        if (!st.isOk()) {
            return st;
        }
        if (!lodChunksCpu_.empty()) {
            const u64 chunkBytes = lodChunksCpu_.size() * sizeof(GpuClusterChunk);
            st = ensureDynamicBuffer(lodChunksBuffer_[slot], chunkBytes, "Cyveyl.ClusterLodChunks");
            if (!st.isOk()) {
                return st;
            }
            st = device_.uploadBuffer(lodChunksBuffer_[slot], lodChunksCpu_.data(), chunkBytes);
            if (!st.isOk()) {
                return st;
            }
        }
        clusterTasksSlotVersion_[slot] = clusterTasksVersion_;
    }

    // 3d. Where the GPU writes the clusters it chooses, and what an error weighs on screen.
    if (!lodChunksCpu_.empty()) {
        st = ensureDynamicBuffer(lodTasksBuffer_, (u64{totalClusterTasks_} + 1ull) * sizeof(GpuClusterTask),
                                 "Cyveyl.ClusterLodTasks", rhi::MemoryUsage::GpuOnly);
        if (!st.isOk()) {
            return st;
        }
        lodErrorScale_ = camera.projectionScale() / meshDetailPixels_;
    }

    // 4. OpenPBR Materials buffer (per frame slot, versioned)
    if (materialsSlotVersion_[slot] != materialsVersion_ || !materialsBuffer_[slot].valid()) {
        const GpuMaterial dummyMat{};
        std::vector<GpuMaterial> converted;
        if (luminanceUnit_ != 1.0f) {
            converted = materials_;
            for (GpuMaterial& m : converted) {
                m.emissionAndFuzzRough.x /= luminanceUnit_;
                m.emissionAndFuzzRough.y /= luminanceUnit_;
                m.emissionAndFuzzRough.z /= luminanceUnit_;
            }
        }
        const std::vector<GpuMaterial>& source = converted.empty() ? materials_ : converted;
        const void* matData = source.empty() ? static_cast<const void*>(&dummyMat)
                                             : static_cast<const void*>(source.data());
        const u64 matBytes = std::max<usize>(1u, materials_.size()) * sizeof(GpuMaterial);
        st = ensureDynamicBuffer(materialsBuffer_[slot], matBytes, "Cyveyl.Materials");
        if (!st.isOk()) {
            return st;
        }
        st = device_.uploadBuffer(materialsBuffer_[slot], matData, matBytes);
        if (!st.isOk()) {
            return st;
        }
        materialsSlotVersion_[slot] = materialsVersion_;
    }

    // 5. Camera-relative Lights buffer (including Spot cone & Local Shadow Atlas slot assignment)
    std::vector<GpuLight> gpuLights;
    gpuLights.reserve(std::max<usize>(1u, lights_.size()));
    const ShadowMapLights shadowMaps = selectShadowMapLights(lights_);
    for (const auto& l : lights_) {
        gpuLights.push_back(packLight(l, camera.worldPosition(),
                                      shadowMaps.slotOf(static_cast<u32>(gpuLights.size()))));
        gpuLights.back().colorAndIntensity.w /= luminanceUnit_;
    }
    if (gpuLights.empty()) {
        gpuLights.push_back(GpuLight{});
    }
    st = ensureDynamicBuffer(lightsBuffer_[slot], gpuLights.size() * sizeof(GpuLight),
                             "Cyveyl.Lights");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(lightsBuffer_[slot], gpuLights.data(),
                              gpuLights.size() * sizeof(GpuLight));
    if (!st.isOk()) {
        return st;
    }

    // 6. Camera-relative Projected Decals buffer
    std::vector<GpuDecal> gpuDecals;
    gpuDecals.reserve(std::max<usize>(1u, decals_.size()));
    for (const auto& d : decals_) {
        GpuDecal gd{};
        const cyskalyr::Vec3 relPos =
            cyskalyr::toCameraRelative(d.worldPos, camera.worldPosition());
        gd.invModelMatrix = invertRigidScaleMat4(relPos, d.rotation, d.size);
        gd.baseColorAndOpacity = d.baseColorAndOpacity;
        gd.albedoTexIndex = d.albedoTexIndex;
        gd.samplerIndex = d.samplerIndex;
        gd.roughnessOverride = d.roughnessOverride;
        gd.metallicOverride = d.metallicOverride;
        gpuDecals.push_back(gd);
    }
    if (gpuDecals.empty()) {
        gpuDecals.push_back(GpuDecal{});
    }
    st = ensureDynamicBuffer(decalsBuffer_[slot], gpuDecals.size() * sizeof(GpuDecal),
                             "Cyveyl.Decals");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(decalsBuffer_[slot], gpuDecals.data(),
                              gpuDecals.size() * sizeof(GpuDecal));
    if (!st.isOk()) {
        return st;
    }

    // 7. Sky / HDRI IBL / Multi-Scale LWC Planetary Atmosphere parameters
    GpuSkyParams effectiveSky = skyParams_;
    effectiveSky.sunDirAndIntensity.w /= luminanceUnit_;
    effectiveSky.iblParams.x /= luminanceUnit_;
    // Centre of the planet from the camera, in 64 bits
    cyskalyr::DVec3 center{effectiveSky.planetCenterAndRadius.x,
                           effectiveSky.planetCenterAndRadius.y,
                           effectiveSky.planetCenterAndRadius.z};
    f64 radius = effectiveSky.planetCenterAndRadius.w;
    if (planetaryBody_.enabled) {
        const cyskalyr::DVec3& eye = camera.worldPosition();
        center = {planetaryBody_.worldPos.x - eye.x, planetaryBody_.worldPos.y - eye.y,
                  planetaryBody_.worldPos.z - eye.z};
        radius = planetaryBody_.radius;
        effectiveSky.atmosphereParams = {
            planetaryBody_.atmosphereHeight,
            planetaryBody_.rayleighScaleHeight,
            planetaryBody_.mieScaleHeight,
            planetaryBody_.mieG,
        };
    }
    // Under the surface, where a scene laid on a plane may go, the sky is that of one metre above.
    // One kilometre: the smallest planet of the shader.
    radius = std::max(radius, 100000.0);
    const f64 distance = std::hypot(center.x, center.y, center.z);
    const f64 altitude = std::max(distance - radius, 100.0);
    const f64 scale = distance > 0.0 ? (radius + altitude) / distance : 0.0;
    effectiveSky.planetCenterAndRadius = {
        static_cast<f32>(center.x * scale), static_cast<f32>(center.y * scale),
        static_cast<f32>(distance > 0.0 ? center.z * scale : -(radius + altitude)),
        static_cast<f32>(radius)};
    effectiveSky.iblParams.w = static_cast<f32>(altitude);
    st = ensureDynamicBuffer(skyBuffer_[slot], sizeof(GpuSkyParams), "Cyveyl.SkyParams");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(skyBuffer_[slot], &effectiveSky, sizeof(GpuSkyParams));
    if (!st.isOk()) {
        return st;
    }

    // 8. Everything for this frame is uploaded: the current transforms become the previous-frame
    //    transforms of the next frame (stopped objects -> zero motion; several updates within one
    //    frame keep the true previous-frame transform).
    for (auto& inst : instances_) {
        inst.prevWorldPos = inst.desc.worldPos;
        inst.prevRotation = inst.desc.rotation;
        inst.prevScale = inst.desc.scale;
        inst.hasPrev = true;
    }
    prevAnimationTimeSec_ = animationTimeSec_;
    //    Same for GPU-deformed meshes: the previous deformation was consumed by this frame, the
    //    next one has zero deformation motion unless a new evaluation is bound before it. The
    //    header copy uploaded into this frame slot keeps its own previous positions.
    for (auto& m : meshes_) {
        if (m.header.prevPositionsAddr != 0ull) {
            m.header.prevPositionsAddr = 0ull;
            ++meshesVersion_;
        }
    }
    return Status::ok();
}

GpuSceneBuffers GpuScene::gpuBuffers() const noexcept {
    const u32 slot = activeFrameSlot_;
    GpuSceneBuffers out{};
    out.cameraAddr = device_.getBufferDeviceAddress(cameraBuffer_[slot]);
    out.meshesAddr = device_.getBufferDeviceAddress(meshesBuffer_[slot]);
    out.instancesAddr = device_.getBufferDeviceAddress(instancesBuffer_[slot]);
    // The first entry of either list is its count.
    const u64 cpuTasksAddr =
        device_.getBufferDeviceAddress(clusterTasksBuffer_[slot]) + sizeof(GpuClusterTask);
    out.clusterTasksAddr = cpuTasksAddr;
    if (!lodChunksCpu_.empty()) {
        out.clusterTasksAddr = device_.getBufferDeviceAddress(lodTasksBuffer_) + sizeof(GpuClusterTask);
        out.lodChunksAddr = device_.getBufferDeviceAddress(lodChunksBuffer_[slot]);
        out.lodCpuTasksAddr = cpuTasksAddr;
        out.lodChunkCount = static_cast<u32>(lodChunksCpu_.size());
        out.lodErrorScale = lodErrorScale_;
    }
    out.materialsAddr = device_.getBufferDeviceAddress(materialsBuffer_[slot]);
    out.lightsAddr = device_.getBufferDeviceAddress(lightsBuffer_[slot]);
    out.skyAddr = device_.getBufferDeviceAddress(skyBuffer_[slot]);
    out.decalsAddr = device_.getBufferDeviceAddress(decalsBuffer_[slot]);
    out.meshCount = static_cast<u32>(meshes_.size());
    out.instanceCount = static_cast<u32>(instances_.size());
    out.totalClusterTasks = totalClusterTasks_;
    out.materialCount = static_cast<u32>(materials_.size());
    out.lightCount = static_cast<u32>(lights_.size());
    out.decalCount = static_cast<u32>(decals_.size());
    out.massiveBatchesAddr =
        (!massiveBatches_.empty() && massiveBatchesBuffer_[slot].valid())
            ? device_.getBufferDeviceAddress(massiveBatchesBuffer_[slot])
            : 0ull;
    out.massiveBatchCount = static_cast<u32>(massiveBatches_.size());
    out.massiveTotalInstances = massiveTotalInstances_;
    out.massiveBaseInstanceOffset = massiveBaseInstanceOffset_;
    out.maxMassiveVisibleInstances =
        std::min(maxVisibleMassiveInstances_, massiveTotalInstances_);
    return out;
}

u64 GpuScene::meshGeometryVersion(MeshHandle handle) const noexcept {
    if (!isMeshAlive(handle)) {
        return 0ull;
    }
    return meshes_[handle.index].geometryVersion;
}

u64 GpuScene::meshUid(MeshHandle handle) const noexcept {
    if (!isMeshAlive(handle)) {
        return 0ull;
    }
    return meshes_[handle.index].uid;
}

GpuSceneCheckpoint GpuScene::checkpoint() const noexcept {
    GpuSceneCheckpoint cp{};
    cp.meshCount = static_cast<u32>(meshes_.size());
    cp.instanceCount = static_cast<u32>(instances_.size());
    cp.materialCount = static_cast<u32>(materials_.size());
    cp.sequence = nextSequence_;
    return cp;
}

void GpuScene::rollbackTo(const GpuSceneCheckpoint& cp) {
    ++contentVersion_;
    // Created after the checkpoint: in a slot past its counts, or (any slot) from its sequence on.
    const auto createdAfter = [&](u64 sequence) {
        return cp.sequence != 0ull && sequence >= cp.sequence;
    };
    std::vector<bool> dropMesh(meshes_.size(), false);
    for (u32 i = 0u; i < static_cast<u32>(meshes_.size()); ++i) {
        dropMesh[i] =
            meshes_[i].alive && (i >= cp.meshCount || createdAfter(meshes_[i].createdSequence));
    }
    // Instances created after the checkpoint, and those of a mesh about to be dropped, go.
    for (u32 i = 0u; i < static_cast<u32>(instances_.size()); ++i) {
        const SceneInstance& inst = instances_[i];
        if (!inst.alive) {
            continue;
        }
        const bool meshDropped =
            inst.desc.mesh.index < dropMesh.size() && dropMesh[inst.desc.mesh.index];
        if (i >= cp.instanceCount || createdAfter(inst.createdSequence) || meshDropped) {
            endInstance(i);
            freeInstanceSlots_.push_back(i);
            clusterTasksDirty_ = true;
        }
    }
    if (cp.instanceCount < instances_.size()) {
        // Every slot past the count was created after the checkpoint: all free now.
        instances_.resize(cp.instanceCount);
        std::erase_if(freeInstanceSlots_, [&](u32 slot) { return slot >= cp.instanceCount; });
        clusterTasksDirty_ = true;
    }
    // Batches of a dropped mesh go with it (syncToGpu reads the mesh of every batch).
    for (usize i = 0u; i < massiveBatches_.size();) {
        MassiveBatch& batch = massiveBatches_[i];
        if (batch.desc.mesh.index >= dropMesh.size() || !dropMesh[batch.desc.mesh.index]) {
            ++i;
            continue;
        }
        if (batch.compactInstancesBuf.valid()) {
            device_.retireBuffer(batch.compactInstancesBuf);
        }
        massiveTotalInstances_ -= batch.instanceCount;
        massiveBatches_.erase(massiveBatches_.begin() + static_cast<std::ptrdiff_t>(i));
    }
    // Freed newest first: the free slots the dropped meshes had taken go back on the free list in
    // the order they left it, so the next uploads take the slots they would have taken at the
    // checkpoint.
    std::vector<u32> droppedMeshes;
    for (u32 i = 0u; i < static_cast<u32>(dropMesh.size()); ++i) {
        if (dropMesh[i]) {
            droppedMeshes.push_back(i);
        }
    }
    std::sort(droppedMeshes.begin(), droppedMeshes.end(), [&](u32 a, u32 b) {
        return meshes_[a].createdSequence > meshes_[b].createdSequence;
    });
    for (const u32 i : droppedMeshes) {
        freeMeshSlot(i); // abandons its streamed uploads, next generation
    }
    if (cp.meshCount < meshes_.size()) {
        meshes_.resize(cp.meshCount); // free slots only, their generations keep counting
        std::erase_if(freeMeshSlots_, [&](u32 slot) { return slot >= cp.meshCount; });
        ++meshesVersion_;
        clusterTasksDirty_ = true;
    }
    std::vector<u32> droppedMaterials; // newest first, as the meshes
    for (u32 i = 0u; i < static_cast<u32>(materials_.size()); ++i) {
        if (materialSequence_[i] != 0ull &&
            (i >= cp.materialCount || createdAfter(materialSequence_[i]))) {
            droppedMaterials.push_back(i);
        }
    }
    std::sort(droppedMaterials.begin(), droppedMaterials.end(),
              [&](u32 a, u32 b) { return materialSequence_[a] > materialSequence_[b]; });
    for (const u32 i : droppedMaterials) {
        freeMaterialSlot(i);
    }
    if (cp.materialCount < materials_.size()) {
        materials_.resize(cp.materialCount);
        materialSequence_.resize(cp.materialCount);
        std::erase_if(freeMaterialSlots_, [&](u32 slot) { return slot >= cp.materialCount; });
        ++materialsVersion_;
    }
}

const cyprisme::CyprismeAsset* GpuScene::meshAssetSnapshot(MeshHandle handle) const noexcept {
    if (!isMeshAlive(handle)) {
        return nullptr;
    }
    return meshes_[handle.index].asset();
}

const GpuMeshHeader* GpuScene::meshHeader(MeshHandle handle) const noexcept {
    if (!isMeshAlive(handle)) {
        return nullptr;
    }
    return &meshes_[handle.index].header;
}

rhi::BufferHandle GpuScene::meshletsBuffer(MeshHandle handle) const noexcept {
    if (!isMeshAlive(handle)) {
        return {};
    }
    return meshes_[handle.index].meshletsBuf;
}

rhi::BufferHandle GpuScene::meshletVerticesBuffer(MeshHandle handle) const noexcept {
    if (!isMeshAlive(handle)) {
        return {};
    }
    return meshes_[handle.index].meshletVerticesBuf;
}

rhi::BufferHandle GpuScene::dagNodesBuffer(MeshHandle handle) const noexcept {
    if (!isMeshAlive(handle)) {
        return {};
    }
    return meshes_[handle.index].dagNodesBuf;
}

const InstanceDesc* GpuScene::instanceDesc(InstanceHandle handle) const noexcept {
    const SceneInstance* const inst = const_cast<GpuScene*>(this)->liveInstance(handle);
    return inst != nullptr ? &inst->desc : nullptr;
}

const InstanceDesc* GpuScene::instanceAt(u32 slot) const noexcept {
    return (slot < instances_.size() && instances_[slot].alive) ? &instances_[slot].desc : nullptr;
}

} // namespace cyveyl::scene
