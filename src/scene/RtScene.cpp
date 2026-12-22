#include "debug/Trace.h"
#include "cyveyl/scene/RtScene.h"

#include "cyveyl/core/Log.h"

#include "MeshletLod.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <utility>

namespace cyveyl::scene {

namespace {

// The former normalizeSafe() / normalizeQuat() fell back below a squared length of 1e-20.
constexpr f32 kMinNormalizeLength = 1e-10f;

cyskalyr::Quat unitRotation(const cyskalyr::Quat& q) noexcept {
    return cyskalyr::normalizeOr(q, cyskalyr::Quat::identity(), kMinNormalizeLength);
}

// VkTransformMatrixKHR: the top three rows of the affine matrix, row by row.
std::array<f32, 12> mat4ToRowMajor3x4(const cyskalyr::Mat4& m) noexcept {
    const cyskalyr::Vec4 r0 = m.row(0);
    const cyskalyr::Vec4 r1 = m.row(1);
    const cyskalyr::Vec4 r2 = m.row(2);
    return {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w, r2.x, r2.y, r2.z, r2.w};
}

// Inverse of T * R * S is S^-1 * R^-1 * T^-1; a (near) zero scale axis keeps 1, as before.
cyskalyr::Mat4 invertRigidScale(const cyskalyr::Vec3& t, const cyskalyr::Quat& q,
                                const cyskalyr::Vec3& s) noexcept {
    const cyskalyr::Vec3 invS{
        std::abs(s.x) > 1e-8f ? 1.0f / s.x : 1.0f,
        std::abs(s.y) > 1e-8f ? 1.0f / s.y : 1.0f,
        std::abs(s.z) > 1e-8f ? 1.0f / s.z : 1.0f,
    };
    return cyskalyr::Mat4::fromScale(invS) * cyskalyr::Mat4::fromQuat(cyskalyr::conjugate(unitRotation(q))) *
           cyskalyr::Mat4::fromTranslation(-t);
}

bool sameTlasInstance(const rhi::TlasInstanceDesc& a, const rhi::TlasInstanceDesc& b) noexcept {
    return a.transformRowMajor == b.transformRowMajor &&
           a.instanceCustomIndex == b.instanceCustomIndex && a.mask == b.mask &&
           a.forceOpaque == b.forceOpaque && a.blas == b.blas;
}

// RT normal stream w = bit-cast Cyprisme octahedral SNORM16x2 tangent (RayQueryCommon.slang reads
// asuint(normal.w); 0 = no tangent, 0x7FFF = Cyprisme "source had no tangents" sentinel).
f32 packedTangentAsFloat(const cyprisme::MeshletPageData& page, u32 v) noexcept {
    return (v < page.attributes.size()) ? std::bit_cast<f32>(page.attributes[v].tangentOctPacked)
                                        : std::bit_cast<f32>(0u);
}

// Number of vertices GpuScene uploads for `page` (size of the active position stream).
u32 gpuScenePageVertexCount(const cyprisme::CyprismeAsset& asset,
                            const cyprisme::MeshletPageData& page) noexcept {
    switch (asset.quantization.positionMode) {
    case cyprisme::PositionQuantizationMode::Float32:
        return static_cast<u32>(page.positionsFloat.size());
    case cyprisme::PositionQuantizationMode::Unorm21:
        return static_cast<u32>(page.positionsQ21.size());
    default:
        return static_cast<u32>(page.positionsQ16.size());
    }
}

// BLAS geometry expressed in the exact GpuScene vertex order (resident pages concatenated in
// asset.pages order). Triangles are the ones of `cut` (detail::selectResidentRtCut). For a LOD 0
// cut they are the ones selected by cyprisme::buildBlasBuildDesc(asset, 0) in the SAME order (DAG
// LOD-0 meshlets stable-sorted by (material, surface flags)), so OMM per-triangle indices stay
// valid, but vertices are shared and indexed exactly like the deformed positions written by
// SkeletalRefitPipeline (vertexCount = sum of page vertex counts, whatever the cut).
struct GpuSceneOrderGeometry {
    std::vector<cyskalyr::Vec4> positions;
    std::vector<cyskalyr::Vec4> normals;
    std::vector<cyskalyr::Vec2> uvs;
    std::vector<u32> indices;
};

GpuSceneOrderGeometry buildGpuSceneOrderGeometry(const cyprisme::CyprismeAsset& asset,
                                                 const detail::ResidentRtCut& cut) {
    GpuSceneOrderGeometry g{};
    std::vector<u32> pageBase(asset.pages.size(), 0u);
    std::vector<u8> hasAttribs;
    u32 total = 0u;
    for (usize p = 0u; p < asset.pages.size(); ++p) {
        pageBase[p] = total;
        total += gpuScenePageVertexCount(asset, asset.pages[p]);
    }
    g.positions.resize(total);
    g.normals.resize(total);
    g.uvs.resize(total, {0.0f, 0.0f});
    hasAttribs.resize(total, 0u);
    for (usize p = 0u; p < asset.pages.size(); ++p) {
        const auto& page = asset.pages[p];
        const u32 n = gpuScenePageVertexCount(asset, page);
        for (u32 v = 0u; v < n; ++v) {
            const auto pos = asset.decodePosition(page, v);
            g.positions[pageBase[p] + v] = {pos.x, pos.y, pos.z, 0.0f};
            if (v < page.attributes.size()) {
                const auto nrm = asset.decodeNormal(page, v);
                g.normals[pageBase[p] + v] = {nrm.x, nrm.y, nrm.z, packedTangentAsFloat(page, v)};
                g.uvs[pageBase[p] + v] = asset.decodeUv0(page, v);
                hasAttribs[pageBase[p] + v] = 1u;
            }
        }
    }

    struct MeshletRef {
        usize pageSlot = 0u;
        u32 localMeshletIndex = 0u;
        u32 materialIndex = 0u;
        u32 surfaceFlags = 0u;
    };
    std::vector<MeshletRef> refs;
    refs.reserve(cut.meshlets.size());
    for (const auto& c : cut.meshlets) {
        const auto& m = asset.pages[c.pageSlot].meshlets[c.localMeshletIndex];
        refs.push_back({c.pageSlot, c.localMeshletIndex, static_cast<u32>(m.materialIndex),
                        static_cast<u32>(m.flags)});
    }
    std::stable_sort(refs.begin(), refs.end(), [](const MeshletRef& a, const MeshletRef& b) {
        if (a.materialIndex != b.materialIndex) {
            return a.materialIndex < b.materialIndex;
        }
        return a.surfaceFlags < b.surfaceFlags;
    });

    for (const auto& r : refs) {
        const auto& page = asset.pages[r.pageSlot];
        const auto& m = page.meshlets[r.localMeshletIndex];
        for (u32 t = 0u; t < m.triangleCount * 3u; ++t) {
            const u8 lv = page.meshletTriangles[m.triangleOffset + t];
            const u32 pv = page.meshletVertices[m.vertexOffset + lv];
            g.indices.push_back(pageBase[r.pageSlot] + pv);
        }
    }

    // Vertices without decoded attributes get smooth face normals.
    bool needFaceNormals = false;
    for (const u8 h : hasAttribs) {
        if (h == 0u) {
            needFaceNormals = true;
            break;
        }
    }
    if (needFaceNormals) {
        std::vector<cyskalyr::Vec3> acc(total, {0.0f, 0.0f, 0.0f});
        for (usize t = 0u; t + 2u < g.indices.size(); t += 3u) {
            const u32 i0 = g.indices[t];
            const u32 i1 = g.indices[t + 1u];
            const u32 i2 = g.indices[t + 2u];
            if (i0 >= total || i1 >= total || i2 >= total) {
                continue;
            }
            const cyskalyr::Vec3 p0{g.positions[i0].x, g.positions[i0].y, g.positions[i0].z};
            const cyskalyr::Vec3 p1{g.positions[i1].x, g.positions[i1].y, g.positions[i1].z};
            const cyskalyr::Vec3 p2{g.positions[i2].x, g.positions[i2].y, g.positions[i2].z};
            const auto fn = cyskalyr::cross(p1 - p0, p2 - p0);
            acc[i0] += fn;
            acc[i1] += fn;
            acc[i2] += fn;
        }
        for (u32 v = 0u; v < total; ++v) {
            if (hasAttribs[v] == 0u) {
                const auto n =
                    cyskalyr::normalizeOr(acc[v], cyskalyr::Vec3::up(), kMinNormalizeLength);
                g.normals[v] = {n.x, n.y, n.z, 0.0f};
            }
        }
    }
    return g;
}

} // namespace

RtScene::RtScene(rhi::Device& device) : device_(device) {}

RtScene::~RtScene() {
    clear();
}

void RtScene::retireEntry(MeshBlasEntry& e) {
    if (e.blas.valid()) {
        device_.retireAccelerationStructure(e.blas);
    }
    for (rhi::BufferHandle* h : {&e.positionsBuf, &e.normalsBuf, &e.uvsBuf, &e.indicesBuf,
                                 &e.clusterTriOffsetsBuf}) {
        if (h->valid()) {
            device_.retireBuffer(*h);
        }
        *h = {};
    }
    e = MeshBlasEntry{};
}

void RtScene::clear() {
    // GPU-safe: frames in flight may still trace the TLAS / BLASes and read the tables.
    if (tlas_.valid()) {
        device_.retireAccelerationStructure(tlas_);
        tlas_ = {};
    }
    tlasBindlessIndex_ = kInvalidBindlessIndex;

    for (auto& e : blasEntries_) {
        retireEntry(e);
    }
    blasEntries_.clear();

    for (u32 s = 0u; s < kSlots; ++s) {
        if (rtMeshesBuf_[s].valid()) {
            device_.retireBuffer(rtMeshesBuf_[s]);
        }
        if (rtInstancesBuf_[s].valid()) {
            device_.retireBuffer(rtInstancesBuf_[s]);
        }
        rtMeshesBuf_[s] = {};
        rtInstancesBuf_[s] = {};
        rtMeshesSlotVersion_[s] = 0ull;
    }
    ++rtMeshesVersion_;
    lastTlasInstances_.clear();
    tlasInstancesScratch_ = {};
    rtInstancesScratch_ = {};
    lastCompactInstanceKeys_.clear();
    compactInstanceKeysScratch_ = {};
    ++instanceIndexVersion_;
    tlasDirty_ = true;
    ++contentVersion_;
    lastInstanceCount_ = 0u;
    activeSlot_ = 0u;
}

Status RtScene::ensureSlotBuffer(rhi::BufferHandle& buf, u64 bytes, const char* name) {
    const u64 needed = alignUp(std::max<u64>(256ull, bytes), 256ull);
    if (buf.valid()) {
        auto info = device_.bufferInfo(buf);
        if (info && info.value().size >= needed) {
            return Status::ok();
        }
        device_.retireBuffer(buf);
        buf = {};
    }
    rhi::BufferDesc bd{};
    bd.size = alignUp(needed + needed / 2ull, 256ull);
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
               rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::CpuToGpu;
    bd.debugName = name;
    auto res = device_.createBuffer(bd);
    if (!res) {
        return res.status();
    }
    buf = res.value();
    return Status::ok();
}

Status RtScene::buildBlasForMesh(const cyprisme::CyprismeAsset& asset, u32 meshIndex) {
    CYVEYL_TRACE_SCOPE("Cyveyl.RtScene.buildBlasForMesh");
    // Source surface: LOD 0, or the finest resident cut of a streamed mesh whose LOD 0 pages are
    // not (all) loaded. cyprisme::buildBlasBuildDesc only extracts whole LOD levels and fails
    // (or leaves holes) there.
    const detail::ResidentRtCut cut = detail::selectResidentRtCut(asset);
    if (cut.meshlets.empty()) {
        return Status::error(StatusCode::NotFound,
                             "No resident crack-free cut to build the BLAS from");
    }

    // Cyprisme API-agnostic descriptors: flags / dynamic-update policy / CLAS / OMM metadata.
    cyprisme::BlasBuildDesc cBlas{};
    if (cut.isLod0) {
        auto blasDescRes = cyprisme::buildBlasBuildDesc(asset, 0u);
        if (!blasDescRes) {
            return Status::error(StatusCode::InvalidArgument,
                                 "cyprisme::buildBlasBuildDesc failed: " +
                                     blasDescRes.status().message);
        }
        cBlas = blasDescRes.takeValue();
        if (cBlas.positions.empty() || cBlas.indices.size() < 3u) {
            return Status::error(StatusCode::InvalidArgument,
                                 "Cyprisme BlasBuildDesc has empty geometry");
        }
    } else {
        // Same policy and surface flags as buildBlasBuildDesc, for the meshlets of the cut. No
        // index stream: the OMM per-triangle indices only match the LOD 0 triangle order.
        cBlas.allowUpdate =
            asset.rtMetadata.allowDynamicUpdate != 0u ||
            cyprisme::hasFlag(asset.meshFlags, cyprisme::MeshFlags::DynamicPositions) ||
            cyprisme::hasFlag(asset.meshFlags, cyprisme::MeshFlags::HasSkinning);
        cBlas.preferFastTrace = !cBlas.allowUpdate;
        for (const auto& c : cut.meshlets) {
            const auto& m = asset.pages[c.pageSlot].meshlets[c.localMeshletIndex];
            if (m.triangleCount > 0u) {
                cyprisme::BlasGeometrySlice slice{};
                slice.materialIndex = m.materialIndex;
                slice.surfaceFlags = static_cast<cyprisme::SurfaceFlags>(m.flags);
                cBlas.geometries.push_back(slice);
            }
        }
    }
    const auto clusterGroupDescs = cyprisme::buildClusterGroupBlasDescs(asset);
    const auto clasDescs = cyprisme::buildClusterAccelerationDescs(asset);
    const auto refitDesc = cyprisme::buildDynamicBlasRefitDesc(asset);

    // Geometry in GpuScene vertex order (build and refit MUST share vertex source/order/count).
    GpuSceneOrderGeometry geo = buildGpuSceneOrderGeometry(asset, cut);
    if (geo.positions.empty() || geo.indices.size() < 3u) {
        return Status::error(StatusCode::InvalidArgument, "RT BLAS geometry is empty");
    }
    const usize vCount = geo.positions.size();
    const usize triCount = geo.indices.size() / 3u;

    rhi::UploadBatch batch(device_); // the geometry and the build in one submission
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
        if (entry.blas.valid()) {
            device_.destroyAccelerationStructure(entry.blas);
        }
        device_.destroyBuffer(entry.positionsBuf);
        device_.destroyBuffer(entry.normalsBuf);
        device_.destroyBuffer(entry.uvsBuf);
        device_.destroyBuffer(entry.indicesBuf);
        device_.destroyBuffer(entry.clusterTriOffsetsBuf);
        entry.blas = {};
        entry.positionsBuf = {};
        entry.normalsBuf = {};
        entry.uvsBuf = {};
        entry.indicesBuf = {};
        entry.clusterTriOffsetsBuf = {};
    };

    // OR-combine surface flags of every geometry slice (previously only the last one was kept).
    u32 combinedFlags = 0u;
    bool isAllOpaque = true;
    for (const auto& slice : cBlas.geometries) {
        combinedFlags |= static_cast<u32>(slice.surfaceFlags);
        if (!slice.isOpaque()) {
            isAllOpaque = false;
        }
    }
    if (cBlas.geometries.empty()) {
        combinedFlags = static_cast<u32>(cyprisme::SurfaceFlags::DefaultOpaque);
    }
    entry.opaque = isAllOpaque;

    const bool allowDynamicUpdate = cBlas.allowUpdate || refitDesc.allowUpdate ||
                                    !asset.skeletal.bones.empty() ||
                                    asset.rtMetadata.allowDynamicUpdate != 0u;

    // Optional Cyprisme Opacity Micromap (OMM) payload for hardware VK_EXT_opacity_micromap.
    // Per-triangle OMM indices follow the buildBlasBuildDesc triangle order, which the GpuScene
    // order geometry reproduces exactly (same triangle count is required).
    rhi::OmmInputDesc ommInput{};
    if (!asset.ommData.empty() && device_.capabilities().hasOpacityMicromap &&
        triCount * 3u == cBlas.indices.size()) {
        auto ommRes = cyprisme::buildOmmBuildDesc(asset);
        if (ommRes && ommRes.value().triangleOmmIndices.size() >= triCount) {
            const auto& od = ommRes.value();
            ommInput.enabled = true;
            ommInput.stateMode = od.stateMode;
            if (od.micromapArrayData != nullptr && od.micromapArraySize > 0u) {
                ommInput.micromapArrayData.assign(od.micromapArrayData,
                                                  od.micromapArrayData + od.micromapArraySize);
            }
            const u16 vkFmt = (od.stateMode == 4u) ? 2u : 1u;
            ommInput.entries.reserve(od.entries.size());
            for (const auto& oe : od.entries) {
                ommInput.entries.push_back(
                    {oe.dataOffset, static_cast<u16>(oe.subdivisionLevel), vkFmt});
            }
            ommInput.triangleOmmIndices = od.triangleOmmIndices;
            entry.opaque = false; // OMM evaluates per-microtriangle opacity states
        }
    }

    // Hardware VK_NV_cluster_acceleration_structure (CLAS) path for static LOD-0 cluster meshes
    // (never used for dynamic meshes: CLAS BLASes cannot be refit).
    bool builtWithHardwareClas = false;
    if (cut.isLod0 && !ommInput.enabled && !allowDynamicUpdate &&
        device_.capabilities().hasClusterAccelerationStructure && !clasDescs.empty() &&
        !asset.pages.empty()) {
        std::vector<cyskalyr::Vec4> clasPos4;
        std::vector<cyskalyr::Vec4> clasNorm4;
        std::vector<cyskalyr::Vec2> clasUv2;
        std::vector<u8> clasIdx8;
        std::vector<u32> clasGlobalIdx32;
        std::vector<u32> clusterTriOffsets;
        std::vector<rhi::ClasClusterInput> clasInputs;
        const auto lodLevels = detail::residentLods(asset).levels;

        for (const auto& cd : clasDescs) {
            const auto* page = asset.findResidentPage(cd.pageIndex);
            if (page == nullptr || cd.localMeshletIndex >= page->meshlets.size()) {
                continue;
            }
            const auto& m = page->meshlets[cd.localMeshletIndex];
            const u32 mLod =
                lodLevels[static_cast<usize>(page - asset.pages.data())][cd.localMeshletIndex];
            if (mLod != 0u || m.vertexCount == 0u || m.triangleCount == 0u) {
                continue;
            }
            const u32 vBase = static_cast<u32>(clasPos4.size());
            const u32 idxByteBase = static_cast<u32>(clasIdx8.size());
            const u32 triBase = static_cast<u32>(clasGlobalIdx32.size() / 3u);

            for (u32 lv = 0u; lv < m.vertexCount; ++lv) {
                const u32 gv = page->meshletVertices[m.vertexOffset + lv];
                const auto p = asset.decodePosition(*page, gv);
                const auto n = asset.decodeNormal(*page, gv);
                const auto uv = asset.decodeUv0(*page, gv);
                clasPos4.push_back({p.x, p.y, p.z, 0.0f});
                clasNorm4.push_back({n.x, n.y, n.z, packedTangentAsFloat(*page, gv)});
                clasUv2.push_back(uv);
            }
            for (u32 ti = 0u; ti < m.triangleCount * 3u; ++ti) {
                const u8 lv = page->meshletTriangles[m.triangleOffset + ti];
                clasIdx8.push_back(lv);
                clasGlobalIdx32.push_back(vBase + static_cast<u32>(lv));
            }
            clusterTriOffsets.push_back(triBase);

            rhi::ClasClusterInput ci{};
            ci.clusterId = static_cast<u32>(clasInputs.size());
            ci.vertexOffset = vBase;
            ci.vertexCount = m.vertexCount;
            ci.triangleOffset = idxByteBase;
            ci.triangleCount = m.triangleCount;
            ci.opaque = isAllOpaque;
            clasInputs.push_back(ci);
        }

        if (!clasInputs.empty() &&
            clasInputs.size() - 1u <= device_.capabilities().maxClusterGeometryIndex) {
            auto bPos = makeRtBuf(clasPos4.data(), clasPos4.size() * sizeof(cyskalyr::Vec4),
                                  rhi::BufferUsage::AccelerationStructureBuildInput,
                                  "Cyveyl.ClasPos." + std::to_string(meshIndex));
            auto bNorm = makeRtBuf(clasNorm4.data(), clasNorm4.size() * sizeof(cyskalyr::Vec4),
                                   rhi::BufferUsage::None,
                                   "Cyveyl.ClasNorm." + std::to_string(meshIndex));
            auto bUv = makeRtBuf(clasUv2.data(), clasUv2.size() * sizeof(cyskalyr::Vec2),
                                 rhi::BufferUsage::None,
                                 "Cyveyl.ClasUv." + std::to_string(meshIndex));
            auto bIdx32 =
                makeRtBuf(clasGlobalIdx32.data(), clasGlobalIdx32.size() * sizeof(u32),
                          rhi::BufferUsage::None,
                          "Cyveyl.ClasGlobalIdx." + std::to_string(meshIndex));
            auto bIdx8 = makeRtBuf(clasIdx8.data(), clasIdx8.size(),
                                   rhi::BufferUsage::AccelerationStructureBuildInput,
                                   "Cyveyl.ClasLocalIdx8." + std::to_string(meshIndex));
            auto bTriOff =
                makeRtBuf(clusterTriOffsets.data(), clusterTriOffsets.size() * sizeof(u32),
                          rhi::BufferUsage::None,
                          "Cyveyl.ClasTriOffsets." + std::to_string(meshIndex));

            if (bPos && bNorm && bUv && bIdx32 && bIdx8 && bTriOff) {
                rhi::ClasBlasDesc clasDesc{};
                clasDesc.vertexBuffer = bPos.value();
                clasDesc.vertexStride = sizeof(cyskalyr::Vec4);
                clasDesc.indexBuffer = bIdx8.value();
                clasDesc.indexStrideBytes = 1u;
                clasDesc.clusters = std::move(clasInputs);
                clasDesc.preferFastTrace = cBlas.preferFastTrace;
                clasDesc.debugName = "Cyveyl.CLAS." + std::to_string(meshIndex);

                auto clasRes = device_.createClasBlas(clasDesc);
                // Build input only.
                device_.retireBuffer(bIdx8.value());
                if (clasRes) {
                    entry.blas = clasRes.value();
                    entry.positionsBuf = bPos.value();
                    entry.normalsBuf = bNorm.value();
                    entry.uvsBuf = bUv.value();
                    entry.indicesBuf = bIdx32.value();
                    entry.clusterTriOffsetsBuf = bTriOff.value();
                    entry.usedHardwareClas = true;
                    entry.gpuData.positionsAddr = device_.getBufferDeviceAddress(entry.positionsBuf);
                    entry.gpuData.normalsAddr = device_.getBufferDeviceAddress(entry.normalsBuf);
                    entry.gpuData.uvsAddr = device_.getBufferDeviceAddress(entry.uvsBuf);
                    entry.gpuData.indicesAddr = device_.getBufferDeviceAddress(entry.indicesBuf);
                    entry.gpuData.clusterTriOffsetsAddr =
                        device_.getBufferDeviceAddress(entry.clusterTriOffsetsBuf);
                    entry.gpuData.surfaceFlags = combinedFlags;
                    entry.gpuData.triangleCount = static_cast<u32>(clasGlobalIdx32.size() / 3u);
                    entry.gpuData.vertexCount = static_cast<u32>(clasPos4.size());
                    entry.gpuData.clusterCount = static_cast<u32>(clusterTriOffsets.size());
                    entry.allowUpdate = false;
                    builtWithHardwareClas = true;
                } else {
                    device_.destroyBuffer(bPos.value());
                    device_.destroyBuffer(bNorm.value());
                    device_.destroyBuffer(bUv.value());
                    device_.destroyBuffer(bIdx32.value());
                    device_.destroyBuffer(bTriOff.value());
                }
            } else {
                if (bPos) device_.destroyBuffer(bPos.value());
                if (bNorm) device_.destroyBuffer(bNorm.value());
                if (bUv) device_.destroyBuffer(bUv.value());
                if (bIdx32) device_.destroyBuffer(bIdx32.value());
                if (bIdx8) device_.destroyBuffer(bIdx8.value());
                if (bTriOff) device_.destroyBuffer(bTriOff.value());
            }
        }
    }

    if (!builtWithHardwareClas) {
        auto bPos = makeRtBuf(geo.positions.data(), geo.positions.size() * sizeof(cyskalyr::Vec4),
                              rhi::BufferUsage::AccelerationStructureBuildInput,
                              "Cyveyl.RtPos." + std::to_string(meshIndex));
        auto bNorm = makeRtBuf(geo.normals.data(), geo.normals.size() * sizeof(cyskalyr::Vec4),
                               rhi::BufferUsage::None,
                               "Cyveyl.RtNorm." + std::to_string(meshIndex));
        auto bUv = makeRtBuf(geo.uvs.data(), geo.uvs.size() * sizeof(cyskalyr::Vec2),
                             rhi::BufferUsage::None, "Cyveyl.RtUv." + std::to_string(meshIndex));
        auto bIdx = makeRtBuf(geo.indices.data(), geo.indices.size() * sizeof(u32),
                              rhi::BufferUsage::AccelerationStructureBuildInput,
                              "Cyveyl.RtIdx." + std::to_string(meshIndex));

        if (!bPos || !bNorm || !bUv || !bIdx) {
            if (bPos) device_.destroyBuffer(bPos.value());
            if (bNorm) device_.destroyBuffer(bNorm.value());
            if (bUv) device_.destroyBuffer(bUv.value());
            if (bIdx) device_.destroyBuffer(bIdx.value());
            return Status::error(StatusCode::AllocationFailed,
                                 "Failed to upload RT geometry buffers");
        }

        entry.positionsBuf = bPos.value();
        entry.normalsBuf = bNorm.value();
        entry.uvsBuf = bUv.value();
        entry.indicesBuf = bIdx.value();

        rhi::BlasDesc rhiBlas{};
        rhiBlas.allowUpdate = allowDynamicUpdate;
        rhiBlas.preferFastTrace = cBlas.preferFastTrace && !rhiBlas.allowUpdate;
        rhiBlas.debugName = "Cyveyl.BLAS." + std::to_string(meshIndex);

        rhi::BlasGeometryInput geom{};
        geom.vertexBuffer = entry.positionsBuf;
        geom.vertexCount = static_cast<u32>(vCount);
        geom.vertexStride = sizeof(cyskalyr::Vec4);
        geom.indexBuffer = entry.indicesBuf;
        geom.triangleCount = static_cast<u32>(triCount);
        geom.opaque = entry.opaque;
        if (rhiBlas.allowUpdate) {
            entry.buildOmm = ommInput; // replayed verbatim by refits
        }
        geom.omm = std::move(ommInput);
        rhiBlas.geometries.push_back(std::move(geom));

        auto blasRes = device_.createBlas(rhiBlas);
        if (!blasRes) {
            cleanup();
            return blasRes.status();
        }
        entry.blas = blasRes.value();
        entry.usedHardwareOmm = rhiBlas.geometries[0].omm.enabled;
        entry.allowUpdate = rhiBlas.allowUpdate;
        entry.buildPreferFastTrace = rhiBlas.preferFastTrace;
        entry.buildVertexCount = static_cast<u32>(vCount);
        entry.buildTriangleCount = static_cast<u32>(triCount);

        entry.gpuData.positionsAddr = device_.getBufferDeviceAddress(entry.positionsBuf);
        entry.gpuData.normalsAddr = device_.getBufferDeviceAddress(entry.normalsBuf);
        entry.gpuData.uvsAddr = device_.getBufferDeviceAddress(entry.uvsBuf);
        entry.gpuData.indicesAddr = device_.getBufferDeviceAddress(entry.indicesBuf);
        entry.gpuData.clusterTriOffsetsAddr = 0ull;
        entry.gpuData.surfaceFlags = combinedFlags;
        entry.gpuData.triangleCount = static_cast<u32>(triCount);
        entry.gpuData.vertexCount = static_cast<u32>(vCount);
        entry.gpuData.clusterCount = 0u;
    }

    if (Status st = batch.submit(); !st.isOk()) {
        cleanup();
        return st;
    }

    entry.builtFromResidentCut = !cut.isLod0;
    if (meshIndex >= blasEntries_.size()) {
        blasEntries_.resize(meshIndex + 1u);
    }
    // Only now: a failed build leaves the BLAS it was meant to replace in the TLAS.
    retireEntry(blasEntries_[meshIndex]);
    blasEntries_[meshIndex] = std::move(entry);
    return Status::ok();
}

Status RtScene::syncFromScene(const GpuScene& scene, const Camera& camera) {
    CYVEYL_TRACE_SCOPE("Cyveyl.RtScene.syncFromScene");
    if (!device_.capabilities().hasRayQuery) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "GPU does not support VK_KHR_ray_query");
    }
    activeSlot_ = scene.activeFrameSlot() % kSlots;
    rhi::UploadBatch batch(device_); // every BLAS built here, then the TLAS that holds them

    // 1. Per-mesh invalidation: only meshes whose source geometry changed (streamed swap, new
    //    upload, other scene) get a new BLAS; refit results of untouched meshes are kept.
    const u32 meshCount = scene.meshCount();
    if (meshCount < blasEntries_.size()) {
        for (usize mi = meshCount; mi < blasEntries_.size(); ++mi) {
            retireEntry(blasEntries_[mi]);
        }
        blasEntries_.resize(meshCount);
        ++rtMeshesVersion_;
        ++contentVersion_;
        tlasDirty_ = true;
    }
    for (u32 mi = 0u; mi < meshCount; ++mi) {
        const MeshHandle mh = scene.meshHandleAt(mi);
        const u64 version = scene.meshGeometryVersion(mh);
        const u64 meshUid = scene.meshUid(mh);
        if (mi >= blasEntries_.size()) {
            blasEntries_.resize(mi + 1u);
        }
        if (blasEntries_[mi].meshUid != meshUid) {
            // Another mesh took this index (other scene, rollback then upload): the BLAS found
            // here is not a previous state of this mesh, never keep it as a stand-in.
            if (blasEntries_[mi].blas.valid()) {
                ++rtMeshesVersion_;
                ++contentVersion_;
                tlasDirty_ = true;
            }
            retireEntry(blasEntries_[mi]);
            blasEntries_[mi].meshUid = meshUid;
        }
        if (blasEntries_[mi].blas.valid() && blasEntries_[mi].geometryVersion == version) {
            continue;
        }
        if (blasEntries_[mi].failedGeometryVersion == version) {
            continue; // this geometry already failed: no rebuild (and no log) every frame
        }
        const auto* asset = scene.meshAssetSnapshot(mh);
        if (asset == nullptr) {
            continue;
        }
        Status st = buildBlasForMesh(*asset, mi);
        if (!st.isOk()) {
            // One faulty mesh must not fail the frame: it keeps its previous BLAS (streamed
            // swap) or stays out of the TLAS until its geometry changes.
            blasEntries_[mi].failedGeometryVersion = version;
            if (!blasEntries_[mi].buildFailureLogged) {
                blasEntries_[mi].buildFailureLogged = true; // not again at every streamed swap
                cyveyl::detail::log(LogLevel::Warning, "RtScene: no BLAS for mesh %u (%s), %s", mi,
                                    st.message.c_str(),
                                    blasEntries_[mi].blas.valid() ? "previous BLAS kept"
                                                                  : "mesh left out of ray tracing");
            }
            continue;
        }
        blasEntries_[mi].geometryVersion = version;
        blasEntries_[mi].meshUid = meshUid;
        ++rtMeshesVersion_;
        ++contentVersion_;
        tlasDirty_ = true;
    }

    // 2. RT mesh table of this frame slot (re-uploaded only when stale).
    if (rtMeshesSlotVersion_[activeSlot_] != rtMeshesVersion_ || !rtMeshesBuf_[activeSlot_].valid()) {
        std::vector<GpuRtMeshData> meshTable;
        meshTable.reserve(std::max<usize>(1u, blasEntries_.size()));
        for (const auto& e : blasEntries_) {
            meshTable.push_back(e.gpuData);
        }
        if (meshTable.empty()) {
            meshTable.push_back(GpuRtMeshData{});
        }
        const u64 bytes = meshTable.size() * sizeof(GpuRtMeshData);
        Status st = ensureSlotBuffer(rtMeshesBuf_[activeSlot_], bytes, "Cyveyl.RtMeshTable");
        if (!st.isOk()) {
            return st;
        }
        st = device_.uploadBuffer(rtMeshesBuf_[activeSlot_], meshTable.data(), bytes);
        if (!st.isOk()) {
            return st;
        }
        rtMeshesSlotVersion_[activeSlot_] = rtMeshesVersion_;
    }

    // 3. Camera-relative TLAS instances & GPU instance metadata table (this frame slot).
    const u32 instCount = scene.instanceCount();
    std::vector<rhi::TlasInstanceDesc>& tlasInstances = tlasInstancesScratch_;
    tlasInstances.clear();
    tlasInstances.reserve(instCount);
    std::vector<GpuRtInstanceData>& gpuInstances = rtInstancesScratch_;
    gpuInstances.clear();
    gpuInstances.reserve(std::max<usize>(1u, instCount));
    std::vector<u64>& compactKeys = compactInstanceKeysScratch_;
    compactKeys.clear();

    for (u32 i = 0u; i < instCount; ++i) {
        const auto* desc = scene.instanceAt(i); // nullptr for a removed instance
        if (desc == nullptr || !desc->mesh.valid() || desc->mesh.index >= blasEntries_.size()) {
            continue;
        }
        const auto& blasEntry = blasEntries_[desc->mesh.index];
        if (!blasEntry.blas.valid()) {
            continue;
        }

        const cyskalyr::Vec3 relPos =
            cyskalyr::toCameraRelative(desc->worldPos, camera.worldPosition());
        const cyskalyr::Mat4 model =
            cyskalyr::Mat4::fromTRS(relPos, unitRotation(desc->rotation), desc->scale);
        const cyskalyr::Mat4 invModel = invertRigidScale(relPos, desc->rotation, desc->scale);

        const u32 rtIdx = static_cast<u32>(tlasInstances.size());
        rhi::TlasInstanceDesc ti{};
        ti.transformRowMajor = mat4ToRowMajor3x4(model);
        ti.instanceCustomIndex = rtIdx;
        ti.mask = 0xFFu;
        ti.forceOpaque = blasEntry.opaque;
        ti.blas = blasEntry.blas;
        tlasInstances.push_back(ti);

        GpuRtInstanceData gi{};
        gi.modelMatrix = model;
        gi.invModelMatrix = invModel;
        gi.rtMeshIndex = desc->mesh.index;
        gi.materialIndex = desc->materialIndex;
        gi.surfaceFlags = blasEntry.gpuData.surfaceFlags;
        gpuInstances.push_back(gi);
        compactKeys.push_back((static_cast<u64>(desc->mesh.index) << 32u) | i);
    }

    // instanceCustomIndex is the position in this compact list. An index that now names another
    // instance slot (or mesh) invalidates what earlier frames stored about it; appending or
    // dropping the tail does not (readers bound-check the index).
    const usize keptCount = std::min(compactKeys.size(), lastCompactInstanceKeys_.size());
    if (!std::equal(compactKeys.begin(),
                    compactKeys.begin() + static_cast<std::ptrdiff_t>(keptCount),
                    lastCompactInstanceKeys_.begin())) {
        ++instanceIndexVersion_;
    }
    lastCompactInstanceKeys_.swap(compactKeys);

    if (gpuInstances.empty()) {
        gpuInstances.push_back(GpuRtInstanceData{});
    }
    const u64 instBytes = gpuInstances.size() * sizeof(GpuRtInstanceData);
    Status st = ensureSlotBuffer(rtInstancesBuf_[activeSlot_], instBytes, "Cyveyl.RtInstanceTable");
    if (!st.isOk()) {
        return st;
    }
    st = device_.uploadBuffer(rtInstancesBuf_[activeSlot_], gpuInstances.data(), instBytes);
    if (!st.isOk()) {
        return st;
    }

    // 4. TLAS: rebuilt only when something it references changed. The replaced TLAS is retired
    //    (frames in flight keep tracing it through its own bindless slot), no waitIdle().
    bool tlasChanged = tlasDirty_ || !tlas_.valid() ||
                       tlasInstances.size() != lastTlasInstances_.size();
    for (usize i = 0u; !tlasChanged && i < tlasInstances.size(); ++i) {
        tlasChanged = !sameTlasInstance(tlasInstances[i], lastTlasInstances_[i]);
    }
    if (tlasChanged) {
        rhi::TlasDesc tlasDesc{};
        tlasDesc.debugName = "Cyveyl.SceneTLAS";
        tlasDesc.instances = tlasInstances;
        auto tlasRes = device_.createTlas(tlasDesc);
        if (!tlasRes) {
            return tlasRes.status();
        }
        if (tlas_.valid()) {
            device_.retireAccelerationStructure(tlas_);
        }
        tlas_ = tlasRes.value();
        tlasBindlessIndex_ = device_.getAccelerationStructureBindlessIndex(tlas_);
        lastTlasInstances_.swap(tlasInstances);
        tlasDirty_ = false;
    }
    lastInstanceCount_ = static_cast<u32>(lastTlasInstances_.size());
    return batch.submit();
}

bool RtScene::canRefitMesh(u32 meshIndex) const noexcept {
    return meshIndex < blasEntries_.size() && blasEntries_[meshIndex].blas.valid() &&
           blasEntries_[meshIndex].allowUpdate && !blasEntries_[meshIndex].usedHardwareClas;
}

bool RtScene::canRefitMesh(u32 meshIndex, u64 geometryVersion) const noexcept {
    return canRefitMesh(meshIndex) && blasEntries_[meshIndex].geometryVersion == geometryVersion;
}

Status RtScene::refitMeshBlas(u32 meshIndex, rhi::BufferHandle deformedPositionsBuf,
                              u32 vertexCount, u32 vertexStride,
                              rhi::BufferHandle deformedNormalsBuf) {
    CYVEYL_TRACE_SCOPE("Cyveyl.RtScene.refitMeshBlas");
    if (meshIndex >= blasEntries_.size() || !blasEntries_[meshIndex].blas.valid()) {
        return Status::error(StatusCode::NotFound, "Invalid RT meshIndex for BLAS refit");
    }
    auto& entry = blasEntries_[meshIndex];
    if (entry.usedHardwareClas || !entry.allowUpdate) {
        return Status::error(StatusCode::InvalidArgument,
                             "BLAS of mesh " + std::to_string(meshIndex) +
                                 " was not built with allowUpdate (or is a CLAS): cannot refit");
    }
    if (vertexCount != entry.buildVertexCount) {
        return Status::error(StatusCode::InvalidArgument,
                             "BLAS refit vertexCount (" + std::to_string(vertexCount) +
                                 ") differs from the build vertexCount (" +
                                 std::to_string(entry.buildVertexCount) +
                                 "): deformed positions must follow the GpuScene vertex order");
    }
    if (!deformedPositionsBuf.valid() || vertexStride != sizeof(cyskalyr::Vec4)) {
        // Build layout: float4 positions (stride 16, offset 0); refit must use the same layout.
        return Status::error(StatusCode::InvalidArgument,
                             "Invalid deformed positions buffer (expected float4, stride 16)");
    }

    // Replay the build state: same index buffer, triangle count, maxVertex, opacity, OMM, flags.
    rhi::BlasDesc desc{};
    desc.allowUpdate = true;
    desc.preferFastTrace = entry.buildPreferFastTrace;
    rhi::BlasGeometryInput geom{};
    geom.vertexBuffer = deformedPositionsBuf;
    geom.vertexCount = entry.buildVertexCount;
    geom.vertexStride = vertexStride;
    geom.indexBuffer = entry.indicesBuf;
    geom.triangleCount = entry.buildTriangleCount;
    geom.opaque = entry.opaque;
    geom.omm = entry.buildOmm;
    desc.geometries.push_back(std::move(geom));

    Status st = device_.refitBlas(entry.blas, desc);
    if (st.isOk()) {
        entry.gpuData.positionsAddr = device_.getBufferDeviceAddress(deformedPositionsBuf);
        if (deformedNormalsBuf.valid()) {
            entry.gpuData.normalsAddr = device_.getBufferDeviceAddress(deformedNormalsBuf);
        }
        // Tables are per frame slot: the next syncFromScene() uploads the new addresses into the
        // slot being recorded (never into a table an in-flight frame is reading).
        ++rtMeshesVersion_;
        // The BLAS bounds changed: the TLAS referencing it must be rebuilt.
        tlasDirty_ = true;
        ++contentVersion_;
    }
    return st;
}

RtSceneStats RtScene::stats() const noexcept {
    RtSceneStats s{};
    s.instanceCount = lastInstanceCount_;
    for (const auto& e : blasEntries_) {
        if (!e.blas.valid()) {
            continue; // mesh whose BLAS could not be built
        }
        ++s.blasCount;
        if (e.builtFromResidentCut) {
            ++s.residentCutBlasCount;
        }
        s.clusterGroupCount += e.clusterGroupCount;
        s.clasClusterCount += e.clasClusterCount;
        if (e.usedHardwareClas) {
            ++s.clasHardwareBlasCount;
        }
        if (e.usedHardwareOmm) {
            ++s.ommHardwareBlasCount;
        }
    }
    s.clasHardwareSupported = device_.capabilities().hasClusterAccelerationStructure;
    s.ommHardwareSupported = device_.capabilities().hasOpacityMicromap;
    s.serHardwareSupported = device_.capabilities().hasShaderExecutionReordering;
    s.tlasValid = isReady();
    return s;
}

} // namespace cyveyl::scene
