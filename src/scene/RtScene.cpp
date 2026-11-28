#include "cyveyl/scene/RtScene.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cyveyl::scene {

namespace {

std::array<f32, 12> mat4ToRowMajor3x4(const cyprisme::Mat4& m) noexcept {
    // cyprisme::Mat4 is column-major: m.at(col, row)
    return {
        m.at(0, 0), m.at(1, 0), m.at(2, 0), m.at(3, 0),
        m.at(0, 1), m.at(1, 1), m.at(2, 1), m.at(3, 1),
        m.at(0, 2), m.at(1, 2), m.at(2, 2), m.at(3, 2),
    };
}

cyprisme::Mat4 invertRigidScale(const cyprisme::Vec3& t, const cyprisme::Quat& qIn,
                                const cyprisme::Vec3& s) noexcept {
    const cyprisme::Quat q = cyprisme::normalizeQuat(qIn);
    const cyprisme::Quat qInv{-q.x, -q.y, -q.z, q.w};
    const cyprisme::Vec3 invS{
        std::abs(s.x) > 1e-8f ? 1.0f / s.x : 1.0f,
        std::abs(s.y) > 1e-8f ? 1.0f / s.y : 1.0f,
        std::abs(s.z) > 1e-8f ? 1.0f / s.z : 1.0f,
    };
    const cyprisme::Mat4 rotInv =
        cyprisme::mat4FromTrs({0.0f, 0.0f, 0.0f}, qInv, {1.0f, 1.0f, 1.0f});
    return cyprisme::multiply(cyprisme::multiply(cyprisme::Mat4::scale(invS), rotInv),
                              cyprisme::Mat4::translation({-t.x, -t.y, -t.z}));
}

} // namespace

RtScene::RtScene(rhi::Device& device) : device_(device) {}

RtScene::~RtScene() {
    clear();
}

void RtScene::clear() {
    if (tlas_.valid()) {
        device_.destroyAccelerationStructure(tlas_);
        tlas_ = {};
    }
    tlasBindlessIndex_ = kInvalidBindlessIndex;

    for (auto& e : blasEntries_) {
        device_.destroyAccelerationStructure(e.blas);
        device_.destroyBuffer(e.positionsBuf);
        device_.destroyBuffer(e.normalsBuf);
        device_.destroyBuffer(e.uvsBuf);
        device_.destroyBuffer(e.indicesBuf);
    }
    blasEntries_.clear();

    device_.destroyBuffer(rtMeshesBuf_);
    device_.destroyBuffer(rtInstancesBuf_);
    rtMeshesBuf_ = {};
    rtInstancesBuf_ = {};
    lastInstanceCount_ = 0u;
}

Status RtScene::buildBlasForMesh(const cyprisme::CyprismeAsset& asset, u32 meshIndex) {
    // Consume Cyprisme API-agnostic RT descriptors directly (zero format duplication!)
    auto blasDescRes = cyprisme::buildBlasBuildDesc(asset, 0u);
    if (!blasDescRes) {
        return Status::error(StatusCode::InvalidArgument,
                             "cyprisme::buildBlasBuildDesc failed: " +
                                 blasDescRes.status().message);
    }
    const auto& cBlas = blasDescRes.value();
    const auto clusterGroupDescs = cyprisme::buildClusterGroupBlasDescs(asset);
    const auto clasDescs = cyprisme::buildClusterAccelerationDescs(asset);
    const auto refitDesc = cyprisme::buildDynamicBlasRefitDesc(asset);

    if (cBlas.positions.empty() || cBlas.indices.size() < 3u) {
        return Status::error(StatusCode::InvalidArgument,
                             "Cyprisme BlasBuildDesc has empty geometry");
    }

    const usize vCount = cBlas.positions.size();
    const usize triCount = cBlas.indices.size() / 3u;

    // Pack float4 positions, compute smooth vertex normals from triangles (fallback-safe) + UVs
    std::vector<cyprisme::Vec4> pos4(vCount);
    std::vector<cyprisme::Vec3> nAccum(vCount, {0.0f, 0.0f, 0.0f});
    std::vector<cyprisme::Vec2> uvs(vCount, {0.0f, 0.0f});

    for (usize i = 0; i < vCount; ++i) {
        pos4[i] = {cBlas.positions[i].x, cBlas.positions[i].y, cBlas.positions[i].z, 0.0f};
    }

    // If resident page vertex count matches, copy decoded Cyprisme normals & UV0 directly
    bool copiedNormals = false;
    if (!asset.pages.empty() && asset.pages[0].vertexCount == vCount) {
        for (u32 i = 0u; i < static_cast<u32>(vCount); ++i) {
            nAccum[i] = asset.decodeNormal(asset.pages[0], i);
            uvs[i] = asset.decodeUv0(asset.pages[0], i);
        }
        copiedNormals = true;
    }
    if (!copiedNormals) {
        for (usize t = 0; t < triCount; ++t) {
            const u32 i0 = cBlas.indices[t * 3u + 0u];
            const u32 i1 = cBlas.indices[t * 3u + 1u];
            const u32 i2 = cBlas.indices[t * 3u + 2u];
            if (i0 < vCount && i1 < vCount && i2 < vCount) {
                const auto e1 = cBlas.positions[i1] - cBlas.positions[i0];
                const auto e2 = cBlas.positions[i2] - cBlas.positions[i0];
                const auto fn = cyprisme::cross(e1, e2);
                nAccum[i0] += fn;
                nAccum[i1] += fn;
                nAccum[i2] += fn;
            }
        }
    }

    std::vector<cyprisme::Vec4> norm4(vCount);
    for (usize i = 0; i < vCount; ++i) {
        const auto n = cyprisme::normalizeSafe(nAccum[i], {0.0f, 1.0f, 0.0f});
        norm4[i] = {n.x, n.y, n.z, 0.0f};
    }

    auto makeRtBuf = [&](const void* data, u64 bytes, rhi::BufferUsage extraUsage,
                         std::string name) -> Result<rhi::BufferHandle> {
        rhi::BufferDesc bd{};
        bd.size = std::max<u64>(16ull, bytes);
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferDst | extraUsage;
        bd.memory = rhi::MemoryUsage::GpuOnly;
        bd.debugName = std::move(name);
        auto h = device_.createBuffer(bd);
        if (!h) {
            return h.status();
        }
        if (bytes > 0ull && data != nullptr) {
            Status up = device_.uploadBuffer(h.value(), data, bytes);
            if (!up.isOk()) {
                device_.destroyBuffer(h.value());
                return up;
            }
        }
        return h.value();
    };

    MeshBlasEntry entry{};
    entry.refitDesc = refitDesc;
    entry.clusterGroupCount = static_cast<u32>(clusterGroupDescs.size());
    entry.clasClusterCount = static_cast<u32>(clasDescs.size());

    auto cleanup = [&]() {
        device_.destroyAccelerationStructure(entry.blas);
        device_.destroyBuffer(entry.positionsBuf);
        device_.destroyBuffer(entry.normalsBuf);
        device_.destroyBuffer(entry.uvsBuf);
        device_.destroyBuffer(entry.indicesBuf);
    };

    auto bPos = makeRtBuf(pos4.data(), pos4.size() * sizeof(cyprisme::Vec4),
                          rhi::BufferUsage::AccelerationStructureBuildInput,
                          "Cyveyl.RtPos." + std::to_string(meshIndex));
    auto bNorm = makeRtBuf(norm4.data(), norm4.size() * sizeof(cyprisme::Vec4),
                           rhi::BufferUsage::None, "Cyveyl.RtNorm." + std::to_string(meshIndex));
    auto bUv = makeRtBuf(uvs.data(), uvs.size() * sizeof(cyprisme::Vec2), rhi::BufferUsage::None,
                         "Cyveyl.RtUv." + std::to_string(meshIndex));
    auto bIdx = makeRtBuf(cBlas.indices.data(), cBlas.indices.size() * sizeof(u32),
                          rhi::BufferUsage::AccelerationStructureBuildInput,
                          "Cyveyl.RtIdx." + std::to_string(meshIndex));

    if (!bPos || !bNorm || !bUv || !bIdx) {
        if (bPos) device_.destroyBuffer(bPos.value());
        if (bNorm) device_.destroyBuffer(bNorm.value());
        if (bUv) device_.destroyBuffer(bUv.value());
        if (bIdx) device_.destroyBuffer(bIdx.value());
        return Status::error(StatusCode::AllocationFailed, "Failed to upload RT geometry buffers");
    }

    entry.positionsBuf = bPos.value();
    entry.normalsBuf = bNorm.value();
    entry.uvsBuf = bUv.value();
    entry.indicesBuf = bIdx.value();

    cyprisme::SurfaceFlags combinedFlags = cyprisme::SurfaceFlags::DefaultOpaque;
    bool isAllOpaque = true;
    for (const auto& slice : cBlas.geometries) {
        combinedFlags = slice.surfaceFlags;
        if (!slice.isOpaque()) {
            isAllOpaque = false;
        }
    }
    entry.opaque = isAllOpaque;

    rhi::BlasDesc rhiBlas{};
    rhiBlas.allowUpdate = cBlas.allowUpdate || refitDesc.allowUpdate ||
                          !asset.skeletal.bones.empty() ||
                          asset.rtMetadata.allowDynamicUpdate != 0u;
    rhiBlas.preferFastTrace = cBlas.preferFastTrace && !rhiBlas.allowUpdate;
    rhiBlas.debugName = "Cyveyl.BLAS." + std::to_string(meshIndex);

    rhi::BlasGeometryInput geom{};
    geom.vertexBuffer = entry.positionsBuf;
    geom.vertexCount = static_cast<u32>(vCount);
    geom.vertexStride = sizeof(cyprisme::Vec4); // tightly packed float3 at offset 0 of float4
    geom.indexBuffer = entry.indicesBuf;
    geom.triangleCount = static_cast<u32>(triCount);
    geom.opaque = isAllOpaque;
    rhiBlas.geometries.push_back(geom);

    auto blasRes = device_.createBlas(rhiBlas);
    if (!blasRes) {
        cleanup();
        return blasRes.status();
    }
    entry.blas = blasRes.value();

    entry.gpuData.positionsAddr = device_.getBufferDeviceAddress(entry.positionsBuf);
    entry.gpuData.normalsAddr = device_.getBufferDeviceAddress(entry.normalsBuf);
    entry.gpuData.uvsAddr = device_.getBufferDeviceAddress(entry.uvsBuf);
    entry.gpuData.indicesAddr = device_.getBufferDeviceAddress(entry.indicesBuf);
    entry.gpuData.surfaceFlags = static_cast<u32>(combinedFlags);
    entry.gpuData.triangleCount = static_cast<u32>(triCount);
    entry.gpuData.vertexCount = static_cast<u32>(vCount);

    if (meshIndex >= blasEntries_.size()) {
        blasEntries_.resize(meshIndex + 1u);
    }
    blasEntries_[meshIndex] = entry;
    return Status::ok();
}

Status RtScene::syncFromScene(const GpuScene& scene, const Camera& camera) {
    if (!device_.capabilities().hasRayQuery) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "GPU does not support VK_KHR_ray_query");
    }

    // 1. Build missing BLASes for any newly uploaded meshes
    const u32 meshCount = scene.meshCount();
    bool meshesChanged = false;
    for (u32 mi = 0u; mi < meshCount; ++mi) {
        if (mi < blasEntries_.size() && blasEntries_[mi].blas.valid()) {
            continue;
        }
        const auto* asset = scene.meshAssetSnapshot(MeshHandle{mi, 1u});
        if (asset == nullptr) {
            continue;
        }
        Status st = buildBlasForMesh(*asset, mi);
        if (!st.isOk()) {
            return st;
        }
        meshesChanged = true;
    }

    if (meshesChanged || !rtMeshesBuf_.valid()) {
        std::vector<GpuRtMeshData> meshTable;
        meshTable.reserve(std::max<usize>(1u, blasEntries_.size()));
        for (const auto& e : blasEntries_) {
            meshTable.push_back(e.gpuData);
        }
        if (meshTable.empty()) {
            meshTable.push_back(GpuRtMeshData{});
        }
        if (rtMeshesBuf_.valid()) {
            (void)device_.waitIdle();
            device_.destroyBuffer(rtMeshesBuf_);
            rtMeshesBuf_ = {};
        }
        rhi::BufferDesc bd{};
        bd.size = alignUp(meshTable.size() * sizeof(GpuRtMeshData), 256ull);
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferDst;
        bd.memory = rhi::MemoryUsage::CpuToGpu;
        bd.debugName = "Cyveyl.RtMeshTable";
        auto res = device_.createBuffer(bd);
        if (!res) {
            return res.status();
        }
        rtMeshesBuf_ = res.value();
        Status st = device_.uploadBuffer(rtMeshesBuf_, meshTable.data(),
                                         meshTable.size() * sizeof(GpuRtMeshData));
        if (!st.isOk()) {
            return st;
        }
    }

    // 2. Build camera-relative TLAS instances & GPU instance metadata table
    const u32 instCount = scene.instanceCount();
    rhi::TlasDesc tlasDesc{};
    tlasDesc.debugName = "Cyveyl.SceneTLAS";
    std::vector<GpuRtInstanceData> gpuInstances;
    gpuInstances.reserve(std::max<usize>(1u, instCount));

    for (u32 i = 0u; i < instCount; ++i) {
        const auto* desc = scene.instanceDesc(InstanceHandle{i, 1u});
        if (desc == nullptr || !desc->mesh.valid() || desc->mesh.index >= blasEntries_.size()) {
            continue;
        }
        const auto& blasEntry = blasEntries_[desc->mesh.index];
        if (!blasEntry.blas.valid()) {
            continue;
        }

        const cyprisme::Vec3 relPos =
            cyprisme::toCameraRelative(desc->worldPos, camera.worldPosition());
        const cyprisme::Mat4 model = cyprisme::mat4FromTrs(relPos, desc->rotation, desc->scale);
        const cyprisme::Mat4 invModel = invertRigidScale(relPos, desc->rotation, desc->scale);

        const u32 rtIdx = static_cast<u32>(tlasDesc.instances.size());
        rhi::TlasInstanceDesc ti{};
        ti.transformRowMajor = mat4ToRowMajor3x4(model);
        ti.instanceCustomIndex = rtIdx;
        ti.mask = 0xFFu;
        ti.forceOpaque = blasEntry.opaque;
        ti.blas = blasEntry.blas;
        tlasDesc.instances.push_back(ti);

        GpuRtInstanceData gi{};
        gi.modelMatrix = model;
        gi.invModelMatrix = invModel;
        gi.rtMeshIndex = desc->mesh.index;
        gi.materialIndex = desc->materialIndex;
        gi.surfaceFlags = blasEntry.gpuData.surfaceFlags;
        gpuInstances.push_back(gi);
    }

    if (gpuInstances.empty()) {
        gpuInstances.push_back(GpuRtInstanceData{});
    }
    const u64 neededInstBytes = alignUp(gpuInstances.size() * sizeof(GpuRtInstanceData), 256ull);
    bool recreateInstBuf = !rtInstancesBuf_.valid();
    if (!recreateInstBuf) {
        auto info = device_.bufferInfo(rtInstancesBuf_);
        if (!info || info.value().size < neededInstBytes) {
            recreateInstBuf = true;
        }
    }
    if (recreateInstBuf) {
        if (rtInstancesBuf_.valid()) {
            (void)device_.waitIdle();
            device_.destroyBuffer(rtInstancesBuf_);
            rtInstancesBuf_ = {};
        }
        rhi::BufferDesc bd{};
        bd.size = neededInstBytes;
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferDst;
        bd.memory = rhi::MemoryUsage::CpuToGpu;
        bd.debugName = "Cyveyl.RtInstanceTable";
        auto res = device_.createBuffer(bd);
        if (!res) {
            return res.status();
        }
        rtInstancesBuf_ = res.value();
    }
    Status upSt = device_.uploadBuffer(rtInstancesBuf_, gpuInstances.data(),
                                       gpuInstances.size() * sizeof(GpuRtInstanceData));
    if (!upSt.isOk()) {
        return upSt;
    }

    // Rebuild TLAS cleanly (destroy old TLAS after waitIdle)
    if (tlas_.valid()) {
        (void)device_.waitIdle();
        device_.destroyAccelerationStructure(tlas_);
        tlas_ = {};
        tlasBindlessIndex_ = kInvalidBindlessIndex;
    }
    auto tlasRes = device_.createTlas(tlasDesc);
    if (!tlasRes) {
        return tlasRes.status();
    }
    tlas_ = tlasRes.value();
    tlasBindlessIndex_ = device_.getAccelerationStructureBindlessIndex(tlas_);
    lastInstanceCount_ = static_cast<u32>(tlasDesc.instances.size());
    return Status::ok();
}

Status RtScene::refitMeshBlas(u32 meshIndex, rhi::BufferHandle deformedPositionsBuf,
                              u32 vertexCount, u32 vertexStride) {
    if (meshIndex >= blasEntries_.size() || !blasEntries_[meshIndex].blas.valid()) {
        return Status::error(StatusCode::NotFound, "Invalid RT meshIndex for BLAS refit");
    }
    auto& entry = blasEntries_[meshIndex];
    rhi::BlasDesc desc{};
    desc.allowUpdate = true;
    desc.preferFastTrace = false;
    rhi::BlasGeometryInput geom{};
    geom.vertexBuffer = deformedPositionsBuf;
    geom.vertexCount = vertexCount;
    geom.vertexStride = vertexStride;
    geom.indexBuffer = entry.indicesBuf;
    geom.triangleCount = entry.gpuData.triangleCount;
    geom.opaque = entry.opaque;
    desc.geometries.push_back(geom);

    Status st = device_.refitBlas(entry.blas, desc);
    if (st.isOk()) {
        entry.gpuData.positionsAddr = device_.getBufferDeviceAddress(deformedPositionsBuf);
        if (rtMeshesBuf_.valid()) {
            (void)device_.uploadBuffer(rtMeshesBuf_, &entry.gpuData, sizeof(GpuRtMeshData),
                                       static_cast<u64>(meshIndex) * sizeof(GpuRtMeshData));
        }
    }
    return st;
}

RtSceneStats RtScene::stats() const noexcept {
    RtSceneStats s{};
    s.blasCount = static_cast<u32>(blasEntries_.size());
    s.instanceCount = lastInstanceCount_;
    for (const auto& e : blasEntries_) {
        s.clusterGroupCount += e.clusterGroupCount;
        s.clasClusterCount += e.clasClusterCount;
    }
    s.clasHardwareSupported = device_.capabilities().hasClusterAccelerationStructure;
    s.tlasValid = isReady();
    return s;
}

} // namespace cyveyl::scene
