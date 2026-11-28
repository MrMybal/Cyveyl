#include "cyveyl/scene/GpuScene.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cyveyl::scene {

namespace {

cyprisme::Mat4 invertRigidScaleMat4(const cyprisme::Vec3& t, const cyprisme::Quat& qIn,
                                    const cyprisme::Vec3& s) noexcept {
    // Inverse of T * R * S is S^-1 * R^T * T^-1
    const cyprisme::Quat q = cyprisme::normalizeQuat(qIn);
    const cyprisme::Quat qInv{-q.x, -q.y, -q.z, q.w};
    const cyprisme::Vec3 invS{
        std::abs(s.x) > 1e-8f ? 1.0f / s.x : 1.0f,
        std::abs(s.y) > 1e-8f ? 1.0f / s.y : 1.0f,
        std::abs(s.z) > 1e-8f ? 1.0f / s.z : 1.0f,
    };
    const cyprisme::Mat4 rotInv = cyprisme::mat4FromTrs({0.0f, 0.0f, 0.0f}, qInv, {1.0f, 1.0f, 1.0f});
    const cyprisme::Mat4 scaleInv = cyprisme::Mat4::scale(invS);
    const cyprisme::Mat4 transInv = cyprisme::Mat4::translation({-t.x, -t.y, -t.z});
    return cyprisme::multiply(cyprisme::multiply(scaleInv, rotInv), transInv);
}

} // namespace

GpuScene::GpuScene(rhi::Device& device) : device_(device) {}

GpuScene::~GpuScene() {
    clear();
}

void GpuScene::clear() {
    for (auto& m : meshes_) {
        device_.destroyBuffer(m.meshletsBuf);
        device_.destroyBuffer(m.meshletVerticesBuf);
        device_.destroyBuffer(m.meshletTrianglesBuf);
        device_.destroyBuffer(m.positionsBuf);
        device_.destroyBuffer(m.attributesBuf);
        device_.destroyBuffer(m.dagNodesBuf);
    }
    meshes_.clear();
    instances_.clear();
    device_.destroyBuffer(cameraBuffer_);
    device_.destroyBuffer(meshesBuffer_);
    device_.destroyBuffer(instancesBuffer_);
    device_.destroyBuffer(clusterTasksBuffer_);
    device_.destroyBuffer(materialsBuffer_);
    device_.destroyBuffer(lightsBuffer_);
    device_.destroyBuffer(skyBuffer_);
    cameraBuffer_ = {};
    meshesBuffer_ = {};
    instancesBuffer_ = {};
    clusterTasksBuffer_ = {};
    materialsBuffer_ = {};
    lightsBuffer_ = {};
    skyBuffer_ = {};
    materials_.clear();
    lights_.clear();
    totalClusterTasks_ = 0u;
    meshesDirty_ = true;
    materialsDirty_ = true;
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

Result<GpuScene::UploadedMesh> GpuScene::buildUploadedMesh(const cyprisme::CyprismeAsset& asset,
                                                           std::string_view debugName) {
    if (asset.pages.empty()) {
        return Result<UploadedMesh>::error(StatusCode::InvalidArgument,
                                           "CyprismeAsset has no resident meshlet pages");
    }

    // Flatten all resident pages into contiguous GPU streams while preserving exact Cyprisme POD structs.
    std::vector<cyprisme::gpu::GpuMeshlet> allMeshlets;
    std::vector<u32> allMeshletLodLevels;
    std::unordered_map<u32, u32> pageMeshletBase;
    std::vector<u32> allMeshletVertices;
    std::vector<u8> allMeshletTriangles;
    std::vector<cyprisme::gpu::GpuPositionFloat4> allPosF32;
    std::vector<cyprisme::gpu::GpuPositionQuantized> allPosQ16;
    std::vector<cyprisme::gpu::GpuPositionQuantized21> allPosQ21;
    std::vector<cyprisme::gpu::GpuVertexAttribQuantized> allAttribs;

    const auto posMode = asset.quantization.positionMode;
    u32 minResidentLod = 0xFFFFFFFFu;

    for (const auto& page : asset.pages) {
        pageMeshletBase[page.pageIndex] = static_cast<u32>(allMeshlets.size());
        const u32 baseVertex =
            (posMode == cyprisme::PositionQuantizationMode::Float32)
                ? static_cast<u32>(allPosF32.size())
                : (posMode == cyprisme::PositionQuantizationMode::Unorm21
                       ? static_cast<u32>(allPosQ21.size())
                       : static_cast<u32>(allPosQ16.size()));
        const u32 baseMeshletVertex = static_cast<u32>(allMeshletVertices.size());
        const u32 baseMeshletTriangle = static_cast<u32>(allMeshletTriangles.size());

        for (const u32 v : page.meshletVertices) {
            allMeshletVertices.push_back(v + baseVertex);
        }
        allMeshletTriangles.insert(allMeshletTriangles.end(), page.meshletTriangles.begin(),
                                   page.meshletTriangles.end());

        if (posMode == cyprisme::PositionQuantizationMode::Float32) {
            allPosF32.insert(allPosF32.end(), page.positionsFloat.begin(),
                             page.positionsFloat.end());
        } else if (posMode == cyprisme::PositionQuantizationMode::Unorm21) {
            allPosQ21.insert(allPosQ21.end(), page.positionsQ21.begin(), page.positionsQ21.end());
        } else {
            allPosQ16.insert(allPosQ16.end(), page.positionsQ16.begin(), page.positionsQ16.end());
        }

        if (!page.attributes.empty()) {
            allAttribs.insert(allAttribs.end(), page.attributes.begin(), page.attributes.end());
        } else {
            const auto enc = cyprisme::encodeOctahedralNormal({0.0f, 1.0f, 0.0f});
            cyprisme::gpu::GpuVertexAttribQuantized def{};
            def.normalOctPacked = static_cast<u32>(static_cast<u16>(enc.x)) |
                                  (static_cast<u32>(static_cast<u16>(enc.y)) << 16u);
            def.colorAndFlags = 0xFFFFFFFFu;
            allAttribs.resize(allAttribs.size() + page.vertexCount, def);
        }

        for (auto m : page.meshlets) {
            m.vertexOffset += baseMeshletVertex;
            m.triangleOffset += baseMeshletTriangle;
            u32 lod = page.lodMin;
            if (m.groupIndex < asset.dagGroups.size()) {
                lod = asset.dagGroups[m.groupIndex].lodLevel;
            }
            minResidentLod = std::min(minResidentLod, lod);
            allMeshlets.push_back(m);
            allMeshletLodLevels.push_back(lod);
        }
    }

    if (allMeshlets.empty()) {
        return Result<UploadedMesh>::error(StatusCode::InvalidArgument,
                                           "CyprismeAsset contains zero meshlets");
    }
    if (minResidentLod == 0xFFFFFFFFu) {
        minResidentLod = 0u;
    }

    while ((allMeshletTriangles.size() % 4u) != 0u) {
        allMeshletTriangles.push_back(0u);
    }

    auto uploadGpuBuf = [&](const void* src, u64 bytes,
                            std::string suffix) -> Result<rhi::BufferHandle> {
        const u64 allocBytes = std::max<u64>(16ull, bytes);
        rhi::BufferDesc bd{};
        bd.size = allocBytes;
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferDst;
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
    um.meshletLodLevels = std::move(allMeshletLodLevels);
    um.pageMeshletBase = std::move(pageMeshletBase);
    um.minResidentLod = minResidentLod;
    um.assetCopy = asset;

    auto cleanup = [&]() { destroyUploadedMesh(um); };

    auto bMeshlets = uploadGpuBuf(
        allMeshlets.data(), allMeshlets.size() * sizeof(cyprisme::gpu::GpuMeshlet), "Meshlets");
    if (!bMeshlets) return bMeshlets.status();
    um.meshletsBuf = bMeshlets.value();

    auto bMVerts = uploadGpuBuf(allMeshletVertices.data(), allMeshletVertices.size() * sizeof(u32),
                                "MeshletVertices");
    if (!bMVerts) {
        cleanup();
        return bMVerts.status();
    }
    um.meshletVerticesBuf = bMVerts.value();

    auto bMTris =
        uploadGpuBuf(allMeshletTriangles.data(), allMeshletTriangles.size(), "MeshletTriangles");
    if (!bMTris) {
        cleanup();
        return bMTris.status();
    }
    um.meshletTrianglesBuf = bMTris.value();

    const void* posPtr = nullptr;
    u64 posBytes = 0ull;
    u32 vertexCount = 0u;
    if (posMode == cyprisme::PositionQuantizationMode::Float32) {
        posPtr = allPosF32.data();
        posBytes = allPosF32.size() * sizeof(cyprisme::gpu::GpuPositionFloat4);
        vertexCount = static_cast<u32>(allPosF32.size());
    } else if (posMode == cyprisme::PositionQuantizationMode::Unorm21) {
        posPtr = allPosQ21.data();
        posBytes = allPosQ21.size() * sizeof(cyprisme::gpu::GpuPositionQuantized21);
        vertexCount = static_cast<u32>(allPosQ21.size());
    } else {
        posPtr = allPosQ16.data();
        posBytes = allPosQ16.size() * sizeof(cyprisme::gpu::GpuPositionQuantized);
        vertexCount = static_cast<u32>(allPosQ16.size());
    }

    auto bPos = uploadGpuBuf(posPtr, posBytes, "Positions");
    if (!bPos) {
        cleanup();
        return bPos.status();
    }
    um.positionsBuf = bPos.value();

    auto bAttr = uploadGpuBuf(
        allAttribs.data(), allAttribs.size() * sizeof(cyprisme::gpu::GpuVertexAttribQuantized),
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
    um.header.meshletCount = static_cast<u32>(allMeshlets.size());
    um.header.vertexCount = vertexCount;
    um.header.dagNodeCount = static_cast<u32>(asset.dagNodes.size());
    um.header.maxLodLevel = asset.maxLodLevel;
    um.bindPoseHeader = um.header;
    return um;
}

Result<MeshHandle> GpuScene::uploadAsset(const cyprisme::CyprismeAsset& asset,
                                         std::string_view debugName) {
    auto res = buildUploadedMesh(asset, debugName);
    if (!res) {
        return res.status();
    }
    const u32 idx = static_cast<u32>(meshes_.size());
    meshes_.push_back(res.takeValue());
    meshesDirty_ = true;
    return MeshHandle{idx, 1u};
}

Status GpuScene::updateStreamedMesh(MeshHandle handle, const cyprisme::CyprismeAsset& asset,
                                    std::string_view debugName) {
    if (!handle.valid() || handle.index >= meshes_.size()) {
        return Status::error(StatusCode::NotFound, "Invalid MeshHandle for updateStreamedMesh");
    }
    auto res = buildUploadedMesh(asset, debugName);
    if (!res) {
        return res.status();
    }
    (void)device_.waitIdle();
    destroyUploadedMesh(meshes_[handle.index]);
    meshes_[handle.index] = res.takeValue();
    meshesDirty_ = true;
    return Status::ok();
}

void GpuScene::setMeshActiveCut(MeshHandle handle,
                                std::span<const cyprisme::SelectedClusterRef> cut) {
    if (!handle.valid() || handle.index >= meshes_.size()) {
        return;
    }
    auto& mesh = meshes_[handle.index];
    mesh.activeCutMeshlets.clear();
    mesh.activeCutMeshlets.reserve(cut.size());
    for (const auto& c : cut) {
        const auto it = mesh.pageMeshletBase.find(c.pageIndex);
        if (it == mesh.pageMeshletBase.end()) {
            continue;
        }
        const u32 flatIdx = it->second + c.localMeshletIndex;
        if (flatIdx < mesh.header.meshletCount) {
            mesh.activeCutMeshlets.push_back(flatIdx);
        }
    }
}

void GpuScene::bindDeformedPositions(MeshHandle handle,
                                     rhi::BufferHandle deformedPositionsFloat4Buf) {
    if (!handle.valid() || handle.index >= meshes_.size() || !deformedPositionsFloat4Buf.valid()) {
        return;
    }
    auto& mesh = meshes_[handle.index];
    mesh.header.positionsAddr = device_.getBufferDeviceAddress(deformedPositionsFloat4Buf);
    mesh.header.quantOriginPad.w = 0.0f; // Float32 (GpuPositionFloat4)
    meshesDirty_ = true;
}

Result<InstanceHandle> GpuScene::addInstance(const InstanceDesc& desc) {
    if (!desc.mesh.valid() || desc.mesh.index >= meshes_.size()) {
        return Result<InstanceHandle>::error(StatusCode::InvalidArgument, "Invalid MeshHandle");
    }
    const u32 idx = static_cast<u32>(instances_.size());
    SceneInstance inst{};
    inst.desc = desc;
    inst.prevWorldPos = desc.worldPos;
    inst.prevRotation = desc.rotation;
    inst.prevScale = desc.scale;
    inst.hasPrev = false;
    instances_.push_back(inst);
    return InstanceHandle{idx, 1u};
}

void GpuScene::updateInstanceTransform(InstanceHandle handle, const cyprisme::WorldPos& worldPos,
                                       const cyprisme::Quat& rotation,
                                       const cyprisme::Vec3& scale) {
    if (!handle.valid() || handle.index >= instances_.size()) {
        return;
    }
    auto& inst = instances_[handle.index];
    inst.prevWorldPos = inst.desc.worldPos;
    inst.prevRotation = inst.desc.rotation;
    inst.prevScale = inst.desc.scale;
    inst.hasPrev = true;
    inst.desc.worldPos = worldPos;
    inst.desc.rotation = rotation;
    inst.desc.scale = scale;
}

void GpuScene::setInstanceMaterial(InstanceHandle handle, u32 materialIndex) {
    if (!handle.valid() || handle.index >= instances_.size()) {
        return;
    }
    instances_[handle.index].desc.materialIndex = materialIndex;
}

u32 GpuScene::addMaterial(const GpuMaterial& mat) {
    const u32 idx = static_cast<u32>(materials_.size());
    materials_.push_back(mat);
    materialsDirty_ = true;
    return idx;
}

void GpuScene::updateMaterial(u32 materialIndex, const GpuMaterial& mat) {
    if (materialIndex < materials_.size()) {
        materials_[materialIndex] = mat;
        materialsDirty_ = true;
    }
}

u32 GpuScene::addLight(const LightDesc& light) {
    const u32 idx = static_cast<u32>(lights_.size());
    lights_.push_back(light);
    return idx;
}

void GpuScene::clearLights() {
    lights_.clear();
}

Status GpuScene::ensureDynamicBuffer(rhi::BufferHandle& handle, u64 requiredBytes,
                                     std::string_view name) {
    const u64 minBytes = std::max<u64>(64ull, requiredBytes);
    if (handle.valid()) {
        auto infoRes = device_.bufferInfo(handle);
        if (infoRes && infoRes.value().size >= minBytes) {
            return Status::ok();
        }
        (void)device_.waitIdle();
        device_.destroyBuffer(handle);
        handle = {};
    }

    rhi::BufferDesc bd{};
    bd.size = alignUp(minBytes, 256ull);
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
               rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::CpuToGpu;
    bd.debugName = std::string(name);

    auto res = device_.createBuffer(bd);
    if (!res) {
        return res.status();
    }
    handle = res.value();
    return Status::ok();
}

Status GpuScene::syncToGpu(const Camera& camera, u32 hizMipCount) {
    // 1. Camera UBO/BDA
    const GpuCameraData camData = camera.buildGpuData(hizMipCount);
    Status st = ensureDynamicBuffer(cameraBuffer_, sizeof(GpuCameraData), "Cyveyl.CameraData");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(cameraBuffer_, &camData, sizeof(GpuCameraData));
    if (!st.isOk()) {
        return st;
    }

    // 2. Mesh headers
    if (meshesDirty_ || !meshesBuffer_.valid()) {
        std::vector<GpuMeshHeader> headers;
        headers.reserve(std::max<usize>(1u, meshes_.size()));
        for (const auto& m : meshes_) {
            headers.push_back(m.header);
        }
        if (headers.empty()) {
            headers.push_back(GpuMeshHeader{});
        }
        st = ensureDynamicBuffer(meshesBuffer_, headers.size() * sizeof(GpuMeshHeader),
                                 "Cyveyl.MeshHeaders");
        if (!st.isOk()) {
            return st;
        }
        st = device_.uploadBuffer(meshesBuffer_, headers.data(),
                                  headers.size() * sizeof(GpuMeshHeader));
        if (!st.isOk()) {
            return st;
        }
        meshesDirty_ = false;
    }

    // 3. Camera-relative instance transforms (double -> float via cyprisme::toCameraRelative)
    std::vector<GpuInstanceData> gpuInstances;
    std::vector<GpuClusterTask> clusterTasks;
    gpuInstances.reserve(std::max<usize>(1u, instances_.size()));

    for (u32 i = 0u; i < static_cast<u32>(instances_.size()); ++i) {
        auto& inst = instances_[i];
        const auto& mesh = meshes_[inst.desc.mesh.index];

        const cyprisme::Vec3 relPos =
            cyprisme::toCameraRelative(inst.desc.worldPos, camera.worldPosition());
        const cyprisme::Vec3 prevRelPos =
            cyprisme::toCameraRelative(inst.hasPrev ? inst.prevWorldPos : inst.desc.worldPos,
                                       camera.prevWorldPosition());

        const cyprisme::Mat4 model =
            cyprisme::mat4FromTrs(relPos, inst.desc.rotation, inst.desc.scale);
        const cyprisme::Mat4 prevModel =
            cyprisme::mat4FromTrs(prevRelPos, inst.hasPrev ? inst.prevRotation : inst.desc.rotation,
                                  inst.hasPrev ? inst.prevScale : inst.desc.scale);
        const cyprisme::Mat4 invModel =
            invertRigidScaleMat4(relPos, inst.desc.rotation, inst.desc.scale);

        const cyprisme::Vec3 sphereCenter =
            cyprisme::transformPoint(model, mesh.localSphere.center);
        const f32 maxScale =
            std::max({std::abs(inst.desc.scale.x), std::abs(inst.desc.scale.y),
                      std::abs(inst.desc.scale.z)});

        const u32 firstTask = static_cast<u32>(clusterTasks.size());
        if (inst.desc.forcedLodLevel == kInvalidIndex && !mesh.activeCutMeshlets.empty()) {
            for (const u32 mi : mesh.activeCutMeshlets) {
                if (mi < mesh.header.meshletCount) {
                    const u32 lod =
                        (mi < mesh.meshletLodLevels.size()) ? mesh.meshletLodLevels[mi] : 0u;
                    clusterTasks.push_back(GpuClusterTask{i, inst.desc.mesh.index, mi, lod});
                }
            }
        } else {
            const u32 targetLod = (inst.desc.forcedLodLevel != kInvalidIndex)
                                      ? inst.desc.forcedLodLevel
                                      : mesh.minResidentLod;
            for (u32 mi = 0u; mi < mesh.header.meshletCount; ++mi) {
                const u32 lod =
                    (mi < mesh.meshletLodLevels.size()) ? mesh.meshletLodLevels[mi] : 0u;
                if (lod != targetLod) {
                    continue;
                }
                clusterTasks.push_back(GpuClusterTask{i, inst.desc.mesh.index, mi, lod});
            }
        }
        const u32 taskCount = static_cast<u32>(clusterTasks.size()) - firstTask;

        GpuInstanceData gi{};
        gi.modelMatrix = model;
        gi.prevModelMatrix = prevModel;
        gi.invModelMatrix = invModel;
        gi.boundingSphere = {sphereCenter.x, sphereCenter.y, sphereCenter.z,
                             mesh.localSphere.radius * maxScale};
        gi.meshIndex = inst.desc.mesh.index;
        gi.materialIndex = inst.desc.materialIndex;
        gi.flags = inst.desc.flags;
        gi.firstClusterTask = firstTask;
        gi.clusterTaskCount = taskCount;
        gpuInstances.push_back(gi);
    }

    if (gpuInstances.empty()) {
        gpuInstances.push_back(GpuInstanceData{});
    }
    st = ensureDynamicBuffer(instancesBuffer_, gpuInstances.size() * sizeof(GpuInstanceData),
                             "Cyveyl.Instances");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(instancesBuffer_, gpuInstances.data(),
                              gpuInstances.size() * sizeof(GpuInstanceData));
    if (!st.isOk()) {
        return st;
    }

    totalClusterTasks_ = static_cast<u32>(clusterTasks.size());
    if (clusterTasks.empty()) {
        clusterTasks.push_back(GpuClusterTask{});
    }
    st = ensureDynamicBuffer(clusterTasksBuffer_, clusterTasks.size() * sizeof(GpuClusterTask),
                             "Cyveyl.ClusterTasks");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(clusterTasksBuffer_, clusterTasks.data(),
                              clusterTasks.size() * sizeof(GpuClusterTask));
    if (!st.isOk()) {
        return st;
    }

    // 4. OpenPBR Materials buffer
    if (materialsDirty_ || !materialsBuffer_.valid()) {
        std::vector<GpuMaterial> mats = materials_;
        if (mats.empty()) {
            mats.push_back(GpuMaterial{});
        }
        st = ensureDynamicBuffer(materialsBuffer_, mats.size() * sizeof(GpuMaterial),
                                 "Cyveyl.Materials");
        if (!st.isOk()) {
            return st;
        }
        st = device_.uploadBuffer(materialsBuffer_, mats.data(), mats.size() * sizeof(GpuMaterial));
        if (!st.isOk()) {
            return st;
        }
        materialsDirty_ = false;
    }

    // 5. Camera-relative Lights buffer
    std::vector<GpuLight> gpuLights;
    gpuLights.reserve(std::max<usize>(1u, lights_.size()));
    for (const auto& l : lights_) {
        GpuLight gl{};
        if (l.type == LightType::Directional) {
            const cyprisme::Vec3 d = cyprisme::normalizeSafe(l.direction, {0.0f, 1.0f, 0.0f});
            gl.posOrDirAndType = {d.x, d.y, d.z, 0.0f};
        } else {
            const cyprisme::Vec3 rel = cyprisme::toCameraRelative(l.worldPos, camera.worldPosition());
            gl.posOrDirAndType = {rel.x, rel.y, rel.z, static_cast<f32>(l.type)};
        }
        gl.colorAndIntensity = {l.color.x, l.color.y, l.color.z, l.intensity};
        gl.radiusAndRange = {l.radius, l.range, 0.0f, 0.0f};
        gpuLights.push_back(gl);
    }
    if (gpuLights.empty()) {
        gpuLights.push_back(GpuLight{});
    }
    st = ensureDynamicBuffer(lightsBuffer_, gpuLights.size() * sizeof(GpuLight), "Cyveyl.Lights");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(lightsBuffer_, gpuLights.data(), gpuLights.size() * sizeof(GpuLight));
    if (!st.isOk()) {
        return st;
    }

    // 6. Sky / Multi-Scale LWC Planetary Atmosphere parameters (double-precision planet offset)
    GpuSkyParams effectiveSky = skyParams_;
    if (planetaryBody_.enabled) {
        const cyprisme::Vec3 pRel =
            cyprisme::toCameraRelative(planetaryBody_.worldPos, camera.worldPosition());
        effectiveSky.planetCenterAndRadius = {
            pRel.x, pRel.y, pRel.z, static_cast<f32>(planetaryBody_.radiusMeters)};
        effectiveSky.atmosphereParams = {
            planetaryBody_.atmosphereHeightMeters,
            planetaryBody_.rayleighScaleHeight,
            planetaryBody_.mieScaleHeight,
            planetaryBody_.mieG,
        };
    }
    st = ensureDynamicBuffer(skyBuffer_, sizeof(GpuSkyParams), "Cyveyl.SkyParams");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(skyBuffer_, &effectiveSky, sizeof(GpuSkyParams));
    return st;
}

GpuSceneBuffers GpuScene::gpuBuffers() const noexcept {
    GpuSceneBuffers out{};
    out.cameraAddr = device_.getBufferDeviceAddress(cameraBuffer_);
    out.meshesAddr = device_.getBufferDeviceAddress(meshesBuffer_);
    out.instancesAddr = device_.getBufferDeviceAddress(instancesBuffer_);
    out.clusterTasksAddr = device_.getBufferDeviceAddress(clusterTasksBuffer_);
    out.materialsAddr = device_.getBufferDeviceAddress(materialsBuffer_);
    out.lightsAddr = device_.getBufferDeviceAddress(lightsBuffer_);
    out.skyAddr = device_.getBufferDeviceAddress(skyBuffer_);
    out.meshCount = static_cast<u32>(meshes_.size());
    out.instanceCount = static_cast<u32>(instances_.size());
    out.totalClusterTasks = totalClusterTasks_;
    out.materialCount = static_cast<u32>(materials_.size());
    out.lightCount = static_cast<u32>(lights_.size());
    return out;
}

const cyprisme::CyprismeAsset* GpuScene::meshAssetSnapshot(MeshHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= meshes_.size()) {
        return nullptr;
    }
    return &meshes_[handle.index].assetCopy;
}

const GpuMeshHeader* GpuScene::meshHeader(MeshHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= meshes_.size()) {
        return nullptr;
    }
    return &meshes_[handle.index].header;
}

rhi::BufferHandle GpuScene::meshletsBuffer(MeshHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= meshes_.size()) {
        return {};
    }
    return meshes_[handle.index].meshletsBuf;
}

rhi::BufferHandle GpuScene::meshletVerticesBuffer(MeshHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= meshes_.size()) {
        return {};
    }
    return meshes_[handle.index].meshletVerticesBuf;
}

rhi::BufferHandle GpuScene::dagNodesBuffer(MeshHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= meshes_.size()) {
        return {};
    }
    return meshes_[handle.index].dagNodesBuf;
}

const InstanceDesc* GpuScene::instanceDesc(InstanceHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= instances_.size()) {
        return nullptr;
    }
    return &instances_[handle.index].desc;
}

} // namespace cyveyl::scene
