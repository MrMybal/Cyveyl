#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"
#include "cyveyl/scene/Camera.h"
#include "cyveyl/scene/Lights.h"
#include "cyveyl/scene/Material.h"

#include <cyskalyr/geom/Aabb.h>
#include <cyskalyr/geom/Frustum.h>
#include <cyskalyr/geom/Sphere.h>
#include <cyskalyr/linear/Mat4.h>
#include <cyskalyr/linear/Quat.h>
#include <cyskalyr/linear/Vec2.h>
#include <cyskalyr/linear/Vec3.h>
#include <cyskalyr/linear/Vec4.h>
#include <cyskalyr/lwc/Sectors.h>
#include <cyskalyr/lwc/WorldCoords.h>
#include <cyprisme/runtime/Asset.h>
#include <cyprisme/runtime/DagSelector.h>
#include <cyprisme/shared/GpuMeshlet.h>
#include <cyprisme/shared/GpuVertex.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyveyl::scene {

struct MeshTag {};
struct InstanceTag {};
using MeshHandle = Handle<MeshTag>;
using InstanceHandle = Handle<InstanceTag>;

// GPU descriptor of an uploaded Cyprisme asset (matches shaders/cyveyl/common/SceneData.slang).
struct alignas(16) GpuMeshHeader {
    u64 meshletsAddr = 0ull;         // cyprisme::gpu::GpuMeshlet*
    u64 meshletVerticesAddr = 0ull;  // u32*
    u64 meshletTrianglesAddr = 0ull; // u32* (packed u8 local triangle indices)
    u64 positionsAddr = 0ull;        // Float4 / Q16 / Q21 depending on positionMode
    u64 attributesAddr = 0ull;       // cyprisme::gpu::GpuVertexAttribQuantized*
    u64 dagNodesAddr = 0ull;         // cyprisme::gpu::GpuDagNode*
    cyskalyr::Vec4 quantOriginPad{}; // xyz = quantization origin, w = positionMode (0=F32,1=Q16,2=Q21)
    cyskalyr::Vec4 quantScalePad{};  // xyz = quantization scale, w = boundingSphere.radius
    u32 meshletCount = 0u;
    u32 vertexCount = 0u;
    u32 dagNodeCount = 0u;
    u32 maxLodLevel = 0u;
    // GPU-deformed streams (SkeletalRefitPipeline via bindDeformedPositions); 0 = not deformed.
    u64 deformedNormalsAddr = 0ull;  // float4* (xyz = deformed local normal)
    u64 deformedTangentsAddr = 0ull; // u32* (octahedral SNORM16x2, same encoding as tangentOctPacked)
    u64 prevPositionsAddr = 0ull;    // float4* (deformed local positions of the previous frame)
    // GpuClusterLod[meshletCount], after the meshlets in their buffer; 0: levels not chosen
    // per cluster (ClusterLod.slang).
    u64 clusterLodsAddr = 0ull;
};
static_assert(sizeof(GpuMeshHeader) == 128, "GpuMeshHeader must be 128 bytes (SceneData.slang)");
static_assert(offsetof(GpuMeshHeader, quantOriginPad) == 48, "GpuMeshHeader::quantOriginPad offset");
static_assert(offsetof(GpuMeshHeader, meshletCount) == 80, "GpuMeshHeader::meshletCount offset");
static_assert(offsetof(GpuMeshHeader, deformedNormalsAddr) == 96,
              "GpuMeshHeader::deformedNormalsAddr offset");
static_assert(offsetof(GpuMeshHeader, prevPositionsAddr) == 112,
              "GpuMeshHeader::prevPositionsAddr offset");

// When a cluster is drawn (SceneData.slang, ClusterLod.slang).
struct alignas(16) GpuClusterLod {
    cyskalyr::Vec4 sphere{};
    cyskalyr::Vec4 parentSphere{};
    f32 error = 0.0f;
    f32 parentError = 0.0f;
    u32 lodLevel = 0u;
    u32 pad0 = 0u;
};
static_assert(sizeof(GpuClusterLod) == 48, "GpuClusterLod must be 48 bytes (SceneData.slang)");

// Up to 64 meshlets of an instance for ClusterLod.slang to choose from, or 64 tasks to keep.
struct GpuClusterChunk {
    u32 instanceIndex = kInvalidIndex; // kInvalidIndex: tasks of the CPU's list
    u32 first = 0u;
    u32 count = 0u;
    u32 slots = 0xFFFFFFFFu; // InstanceDesc::materialSlot | alsoSlotsFrom << 16, 0xFFFF: none given
};
static_assert(sizeof(GpuClusterChunk) == 16, "GpuClusterChunk must be 16 bytes (ClusterLod.slang)");

struct alignas(16) GpuInstanceData {
    cyskalyr::Mat4 modelMatrix{};
    cyskalyr::Mat4 prevModelMatrix{};
    cyskalyr::Mat4 invModelMatrix{};
    cyskalyr::Vec4 boundingSphere{}; // camera-relative xyz + world radius
    u32 meshIndex = 0u;
    u32 materialIndex = 0u;
    u32 flags = 0u;
    u32 firstClusterTask = 0u;
    u32 clusterTaskCount = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    u32 pad2 = 0u;
};
static_assert(sizeof(GpuInstanceData) == 240, "GpuInstanceData must be 240 bytes (SceneData.slang)");
static_assert(offsetof(GpuInstanceData, prevModelMatrix) == 64, "GpuInstanceData::prevModelMatrix offset");
static_assert(offsetof(GpuInstanceData, boundingSphere) == 192, "GpuInstanceData::boundingSphere offset");
static_assert(offsetof(GpuInstanceData, meshIndex) == 208, "GpuInstanceData::meshIndex offset");

struct GpuClusterTask {
    u32 instanceIndex = 0u;
    u32 meshIndex = 0u;
    u32 meshletIndex = 0u;
    u32 lodLevel = 0u;
};
static_assert(sizeof(GpuClusterTask) == 16, "GpuClusterTask must be 16 bytes (SceneData.slang)");

struct GpuVisibleCluster {
    u32 instanceIndex = 0u;
    u32 meshIndex = 0u;
    u32 meshletIndex = 0u;
    u32 lodLevel = 0u;
};

// 32-byte compact GPU instance for massive indirect instancing (100k instances = 3.2 MB GPU-only)
struct alignas(16) CompactInstanceData {
    cyskalyr::Vec3 posOffset{0.0f, 0.0f, 0.0f}; // offset relative to batch WorldPos origin
    f32 scale = 1.0f;
    f32 yawRad = 0.0f;
    f32 pitchRad = 0.0f;
    u32 materialOverride = 0xFFFFFFFFu; // 0xFFFFFFFF = use batch default material
    u32 seed = 0u;                      // deterministic phase for GPU wind sway
};
static_assert(sizeof(CompactInstanceData) == 32, "CompactInstanceData must be 32 bytes");

struct MassiveInstanceBatchDesc {
    MeshHandle mesh{};
    cyskalyr::DVec3 batchOrigin{0.0, 0.0, 0.0}; // double-precision LWC origin
    u32 materialIndex = 0u;
    f32 maxDrawDistance = 25000.0f; // centimetres
    f32 lod1Distance = 4500.0f;     // centimetres
    f32 windStrength = 0.0f;
    f32 windFrequency = 2.0f;
    std::string debugName = "MassiveBatch";
};

struct alignas(16) GpuMassiveBatchHeader {
    u64 instancesAddr = 0ull;
    u32 instanceCount = 0u;
    u32 meshIndex = 0u;
    cyskalyr::Vec4 batchOriginCamRelAndRadius{};
    cyskalyr::Vec4 prevBatchOriginCamRelAndLod1{};
    cyskalyr::Vec4 windAndDist{};
    u32 defaultMaterialIndex = 0u;
    u32 lod0FirstMeshlet = 0u;
    u32 lod0MeshletCount = 0u;
    u32 lod1FirstMeshlet = 0u;
    u32 lod1MeshletCount = 0u;
    f32 prevTimeSec = 0.0f; // of the previous frame; windAndDist.w: of this one
    u64 lodMeshletsAddr = 0ull; // meshlet indices: lod0FirstMeshlet and lod1FirstMeshlet are in it
};
static_assert(sizeof(GpuMassiveBatchHeader) == 96 &&
                  offsetof(GpuMassiveBatchHeader, lodMeshletsAddr) == 88,
              "GpuMassiveBatchHeader (MassiveInstancing.slang)");

struct InstanceDesc {
    MeshHandle mesh{};
    cyskalyr::DVec3 worldPos{0.0, 0.0, 0.0};
    cyskalyr::Quat rotation = cyskalyr::Quat::identity();
    cyskalyr::Vec3 scale{1.0f, 1.0f, 1.0f};
    u32 materialIndex = 0u;
    u32 flags = 0u;
    // The whole surface at one level of detail: its clusters, and the parts of the mesh that have no
    // version that coarse, at their coarsest. kInvalidIndex: the active cut of the mesh, without one
    // the level GpuScene::setMeshDetailPixels() asks for, without it the finest level that is entirely
    // resident.
    u32 forcedLodLevel = kInvalidIndex;
    // Optional, the meshlets of one material slot of the mesh only (their
    // GpuMeshlet::materialIndex); kInvalidIndex = every slot. One instance per slot draws a mesh
    // whose slots have materials of their own.
    u32 materialSlot = kInvalidIndex;
    // Optional, with materialSlot: the meshlets of this slot and of every slot after it too.
    // The slots past the last one that can be given a material are drawn with the instance of another.
    u32 alsoSlotsFrom = kInvalidIndex;
};

struct GpuSceneBuffers {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 clusterTasksAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u64 decalsAddr = 0ull;
    u32 meshCount = 0u;
    u32 instanceCount = 0u;
    // The most tasks clusterTasksAddr can hold. The number it does is in the 16 bytes before
    // it (clusterTaskCount() in SceneData.slang).
    u32 totalClusterTasks = 0u;
    // What ClusterLod.slang makes clusterTasksAddr from (Renderer); 0 chunks: the list is the
    // CPU's, there is nothing to do.
    u64 lodChunksAddr = 0ull;
    u64 lodCpuTasksAddr = 0ull;
    u32 lodChunkCount = 0u;
    f32 lodErrorScale = 0.0f;
    u32 materialCount = 0u;
    u32 lightCount = 0u;
    u32 decalCount = 0u;
    u64 massiveBatchesAddr = 0ull;
    u32 massiveBatchCount = 0u;
    u32 massiveTotalInstances = 0u;
    u32 massiveBaseInstanceOffset = 0u;
    u32 maxMassiveVisibleInstances = 0u;
};

// Snapshot of GpuScene used to roll back a partially failed batch load (glTF): the slot counts
// and the creation sequence at the time of checkpoint().
struct GpuSceneCheckpoint {
    u32 meshCount = 0u;
    u32 instanceCount = 0u;
    u32 materialCount = 0u;
    // Meshes, instances and materials created from this sequence on are the ones rollbackTo()
    // removes, whatever slot they took (a free slot below the counts included). 0 (a checkpoint
    // built by hand) removes by slot only: what is at or past the counts.
    u64 sequence = 0ull;
};

// What the scene keeps of a mesh's CyprismeAsset once it is uploaded (uploadAsset() and the
// streamed uploads). The GPU streams are the same in every case.
enum class MeshCpuData : u8 {
    // The scene keeps its own copy (meshAssetSnapshot()): RtScene builds the mesh's BLAS from it
    // and SkeletalRefitPipeline its skin weights.
    Copy,
    // The scene keeps a pointer to the caller's asset, which must stay alive and unchanged until
    // the mesh leaves the scene or a later streamed upload of the mesh is swapped in.
    HostKeeps,
    // Nothing is kept: meshAssetSnapshot() returns nullptr, so the mesh has no BLAS (it is left
    // out of ray tracing) and SkeletalRefitPipeline refuses it.
    None,
};

struct PlanetaryBodyDesc {
    bool enabled = false;
    // Centimetres: a planet whose surface passes through the origin, +Z up.
    cyskalyr::DVec3 worldPos{0.0, 0.0, -637100000.0};
    f64 radius = 637100000.0;
    f32 atmosphereHeight = 10000000.0f;
    f32 rayleighScaleHeight = 800000.0f;
    f32 mieScaleHeight = 120000.0f;
    f32 mieG = 0.76f;
};

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
class GpuScene {
public:
    explicit GpuScene(rhi::Device& device);
    ~GpuScene();

    GpuScene(const GpuScene&) = delete;
    GpuScene& operator=(const GpuScene&) = delete;

    // Upload a CyprismeAsset directly (meshlets, quantized positions, quantized attributes, DAG).
    // The mesh takes the slot last emptied by removeMesh() if there is one, else a new slot. A
    // mesh uploaded into a slot gets another generation than the mesh that left it, so the handles
    // of the removed mesh are refused. `cpuData`: what the scene keeps of `asset` (MeshCpuData).
    [[nodiscard]] Result<MeshHandle> uploadAsset(const cyprisme::CyprismeAsset& asset,
                                                 std::string_view debugName = "CyprismeMesh",
                                                 MeshCpuData cpuData = MeshCpuData::Copy);
    // The mesh leaves the scene: its GPU buffers are retired (freed once the frames already
    // submitted completed), what it kept of its asset is released, and its slot goes to the next
    // uploadAsset() under another generation. A streamed upload to it that is not swapped in yet
    // is abandoned (its buffers retired the same way). RtScene drops the mesh's BLAS at its next
    // syncFromScene(). Refused (false) while a live instance or a massive batch uses the mesh:
    // remove those first. False for a handle that is not (or no longer) a mesh of this scene.
    // Call StreamingManager::unregisterStreamedMesh() first for a streamed mesh.
    bool removeMesh(MeshHandle handle);
    [[nodiscard]] bool isMeshAlive(MeshHandle handle) const noexcept;
    // Handle of the mesh in slot `index` (< meshCount()), invalid otherwise and for a free slot.
    [[nodiscard]] MeshHandle meshHandleAt(u32 index) const noexcept;

    // Re-uploads GPU streams for a mesh after Cyprisme::PageStreamer loads/evicts streaming pages.
    // Non-blocking: the upload goes through the Transfer queue and the new streams are swapped in
    // by the next pollAsyncMeshUploads() / syncToGpu() once the Transfer timeline completed. Until
    // then the previous GPU streams (and the DAG cut resolved against them) keep being rendered.
    [[nodiscard]] Status updateStreamedMesh(MeshHandle handle, const cyprisme::CyprismeAsset& asset,
                                            std::string_view debugName = "StreamedMesh",
                                            MeshCpuData cpuData = MeshCpuData::Copy);

    // 100% asynchronous upload via dedicated Transfer queue staging ring-buffer (zero waitIdle()).
    // Returns the Transfer timeline value; call pollAsyncMeshUploads() each frame to atomically swap.
    // `cpuData` applies to the mesh once this upload is swapped in.
    [[nodiscard]] Result<u64> beginAsyncStreamedMeshUpload(
        MeshHandle handle, const cyprisme::CyprismeAsset& asset,
        std::string_view debugName = "StreamedMeshAsync", MeshCpuData cpuData = MeshCpuData::Copy);

    // Non-blocking poll: swaps any completed Transfer uploads into active mesh slots and retires the
    // old buffers GPU-safely (Device::retireBuffer, zero waitIdle()). The active DAG cut is stored as
    // (pageIndex, localMeshletIndex) and re-resolved against the new page layout on every swap.
    u32 pollAsyncMeshUploads();

    [[nodiscard]] u32 pendingAsyncUploadCount() const noexcept {
        return static_cast<u32>(pendingAsyncUploads_.size());
    }
    // True while new geometry of `handle` is on its way (beginAsyncStreamedMeshUpload()).
    [[nodiscard]] bool hasPendingUpload(MeshHandle handle) const noexcept {
        return std::any_of(pendingAsyncUploads_.begin(), pendingAsyncUploads_.end(),
                           [&](const PendingAsyncMeshUpload& p) { return p.mesh == handle; });
    }

    // Binds an active crack-free DAG cut selected by cyprisme::selectDagCut / DagCutGpu.
    // The cut is kept as (pageIndex, localMeshletIndex) references; refs pointing at pages that are
    // not yet resident on the GPU (upload still in flight) are applied once the upload is swapped in.
    void setMeshActiveCut(MeshHandle handle, std::span<const cyprisme::SelectedClusterRef> cut);

    // Binds a GPU-deformed Float4 position buffer (from SkeletalRefitPipeline) for rendering.
    // `deformedMeshletsBuf` optionally redirects the meshlet stream (per-frame refitted bounds).
    // Optional deformed streams (invalid handle = rest pose / none):
    //  * `deformedNormalsFloat4Buf`  float4 local normals, `deformedTangentsBuf` packed octahedral
    //    tangents: raster shading reads them instead of the rest-pose attributes;
    //  * `prevPositionsFloat4Buf` float4 positions of the previous evaluation (motion vectors).
    //    It is used by the next synced frame only: syncToGpu() then makes the previous positions
    //    equal to the current ones, so a pose that is not re-evaluated has zero deformation motion.
    // Rebinding is cheap: mesh headers are versioned and re-uploaded per frame slot.
    void bindDeformedPositions(MeshHandle handle, rhi::BufferHandle deformedPositionsFloat4Buf,
                               rhi::BufferHandle deformedMeshletsBuf = {},
                               rhi::BufferHandle deformedNormalsFloat4Buf = {},
                               rhi::BufferHandle deformedTangentsBuf = {},
                               rhi::BufferHandle prevPositionsFloat4Buf = {});
    // Back to the mesh's own positions, meshlets and normals (its rest pose).
    void unbindDeformedPositions(MeshHandle handle);

    [[nodiscard]] Result<InstanceHandle> addInstance(const InstanceDesc& desc);
    // Cyngine: removes an instance. Its slot (the index the GPU and the picking results use)
    // is given to a later addInstance(), with a new generation: the handle removed here, and
    // every copy of it, is refused from now on. The other instances keep their slots, so their
    // motion vectors and temporal history are untouched. Returns false for a handle that is not
    // (or no longer) an instance of this scene. Frames already submitted are not affected.
    bool removeInstance(InstanceHandle handle);
    [[nodiscard]] bool isInstanceAlive(InstanceHandle handle) const noexcept;
    // Sets the current transform. The previous-frame transform used for motion vectors is the one
    // uploaded by the last syncToGpu() (refreshed once per frame), so several updates within a
    // frame keep the true previous-frame transform and stopped objects get zero motion.
    // Known limit: "previous" means the previous syncToGpu(), whatever became of that frame. After
    // a frame that failed before being displayed, or with two syncToGpu() per displayed frame
    // (several viewports sharing the scene), one frame of object motion vectors is wrong (zero
    // for the second sync). The scene cannot tell: only its caller knows which frame was shown.
    void updateInstanceTransform(InstanceHandle handle, const cyskalyr::DVec3& worldPos,
                                 const cyskalyr::Quat& rotation, const cyskalyr::Vec3& scale);
    void setInstanceMaterial(InstanceHandle handle, u32 materialIndex);

    // Massive GPU Indirect Instancing (v0.6): uploads up to 100k+ compact instances ONCE to GPU VRAM;
    // culling (Frustum + Distance + Hi-Z), LOD selection & wind animation execute 100% on GPU!
    // They shadow in the raster modes (RenderSettings::massiveShadowCascades). They are NOT in the
    // acceleration structures: no shadow ray, reflection, DDGI or path tracing sees them, and
    // renderStereoFrame() in one multiview pass does not draw them.
    static constexpr u32 kMaxVisibleMassiveInstances = 16384u; // default of the limit below
    // Most massive instances drawn in one view, all batches together, and most of them in the
    // shadow maps of one frame. Beyond it which ones are missing changes from frame to frame: raise
    // it when MassiveInstancingStats::droppedInstances is not 0. It costs 240 bytes per instance
    // and per frame slot, never more than the instances added need. VisibilityBufferSettings::
    // maxClusters bounds their clusters.
    void setMaxVisibleMassiveInstances(u32 count);
    [[nodiscard]] u32 maxVisibleMassiveInstances() const noexcept {
        return maxVisibleMassiveInstances_;
    }
    // The returned index is the batch's position; rollbackTo() removes the batches of the meshes
    // it drops, which shifts the batches added after them.
    [[nodiscard]] Result<u32> addMassiveInstanceBatch(
        const MassiveInstanceBatchDesc& desc, std::span<const CompactInstanceData> instances);
    void clearMassiveInstanceBatches();
    // The time of the wind, in seconds. The motion vectors come from the time of the previous
    // syncToGpu(): stopping the time stops them.
    void setAnimationTime(f32 timeSeconds) noexcept {
        if (animationTimeSec_ != timeSeconds) {
            ++contentVersion_;
        }
        animationTimeSec_ = timeSeconds;
    }
    [[nodiscard]] u32 massiveBatchCount() const noexcept {
        return static_cast<u32>(massiveBatches_.size());
    }
    [[nodiscard]] u32 massiveBatchInstanceCount(u32 batchIdx) const noexcept {
        return (batchIdx < massiveBatches_.size()) ? massiveBatches_[batchIdx].instanceCount : 0u;
    }
    [[nodiscard]] rhi::BufferHandle instancesBuffer() const noexcept {
        return instancesBuffer_[activeFrameSlot_];
    }

    // OpenPBR materials, lights (camera-relative on GPU), and sky/multi-scale planetary parameters.
    // addMaterial() takes the index last emptied by removeMaterial() if there is one, else a new
    // index. updateMaterial() ignores an index that holds no material.
    u32 addMaterial(const GpuMaterial& mat);
    void updateMaterial(u32 materialIndex, const GpuMaterial& mat);
    // The material leaves the scene: its index holds a default GpuMaterial{} until a later
    // addMaterial() takes it. Refused (false) while a live instance uses it, or a massive batch
    // as its default material or in the materialOverride of one of its instances; false for an
    // index that holds no material. Material indices have no generation: an instance given a
    // removed index later (setInstanceMaterial) draws whatever material takes the index.
    bool removeMaterial(u32 materialIndex);
    [[nodiscard]] bool isMaterialAlive(u32 materialIndex) const noexcept;
    // Lights. addLight() returns the id of the light, the one updateLight() and removeLight() take:
    // it is the light's until removeLight() or clearLights(), then a later addLight() may take it.
    // lights() has no hole: removeLight() closes the gap and keeps the order of the others, so a
    // position in the list is not an id once a light was removed (lightIndex() gives it).
    // What a light left in the ReSTIR history of the path tracer follows it when it moves, and
    // goes when it goes. A host that calls clearLights() and adds everything again gets the same:
    // ids start again from 0, and the light that takes an id is the one that had it.
    u32 addLight(const LightDesc& light);
    bool updateLight(u32 lightId, const LightDesc& light); // false: no such light
    bool removeLight(u32 lightId);                         // false: no such light
    void clearLights();
    [[nodiscard]] bool isLightAlive(u32 lightId) const noexcept;
    // Position in lights() (and in the GPU list) of a light, 0xFFFFFFFF: no such light
    [[nodiscard]] u32 lightIndex(u32 lightId) const noexcept;
    u32 addDecal(const DecalDesc& decal);
    void clearDecals();
    void setSkyParams(const GpuSkyParams& sky) noexcept {
        skyParams_ = sky;
        ++contentVersion_;
    }
    // `intensity`: unitless scale of the environment map's luminance (nits).
    void setIblEnvironment(u32 envSampledIndex, u32 irradianceSampledIndex,
                           u32 specularSampledIndex, u32 samplerIndex, f32 intensity = 1.0f,
                           f32 maxSpecularMip = 4.0f, f32 rotationRad = 0.0f) noexcept {
        skyParams_.iblEnvSampledIndex = envSampledIndex;
        skyParams_.iblIrradianceSampledIndex = irradianceSampledIndex;
        skyParams_.iblSpecularSampledIndex = specularSampledIndex;
        skyParams_.iblSamplerIndex = samplerIndex;
        skyParams_.iblParams = {intensity, maxSpecularMip, rotationRad, 0.0f};
        ++contentVersion_;
    }
    void clearIblEnvironment() noexcept {
        skyParams_.iblEnvSampledIndex = kInvalidBindlessIndex;
        skyParams_.iblIrradianceSampledIndex = kInvalidBindlessIndex;
        skyParams_.iblSpecularSampledIndex = kInvalidBindlessIndex;
        skyParams_.iblSamplerIndex = kInvalidBindlessIndex;
        ++contentVersion_;
    }
    // How many nits one unit of the rendered images is worth, 1 by default. The lights, the sky,
    // the environment map and the emission of the materials are given in lux, candelas and nits;
    // they are divided by this unit when they go to the GPU, so every radiance of the renderer
    // (images, extensions, bloomThreshold, exposure) counts in it. The images hold up to 65 000
    // units, the noise guards of the ray-traced modes stop at 64, and the exposure is made for
    // white surfaces near 1: choose a unit that brings the sun around 3. A sun of 100 000 lux:
    // 32 768. The histories of the renderer start again after a change. Ignored: 0, negative, NaN.
    void setLuminanceUnit(f32 nits) noexcept;
    [[nodiscard]] f32 luminanceUnit() const noexcept {
        return luminanceUnit_;
    }
    void setPlanetaryBody(const PlanetaryBodyDesc& planet) noexcept {
        planetaryBody_ = planet;
        ++contentVersion_;
    }
    [[nodiscard]] const GpuSkyParams& skyParams() const noexcept {
        return skyParams_;
    }
    [[nodiscard]] const std::vector<LightDesc>& lights() const noexcept {
        return lights_;
    }
    // Identity of each light of lights(): two lists that give the same key speak of the same light
    [[nodiscard]] std::span<const u64> lightKeys() const noexcept {
        return lightKeys_;
    }
    // Other value after each change of the lights, unique among all the scenes
    [[nodiscard]] u64 lightsVersion() const noexcept {
        return lightsVersion_;
    }
    [[nodiscard]] const std::vector<DecalDesc>& decals() const noexcept {
        return decals_;
    }
    // Every material index, free ones (GpuMaterial{}) included.
    [[nodiscard]] const std::vector<GpuMaterial>& materials() const noexcept {
        return materials_;
    }
    // Material indices, free ones included: the size of the GPU material table.
    [[nodiscard]] u32 materialCount() const noexcept {
        return static_cast<u32>(materials_.size());
    }
    // Materials that are in the scene now.
    [[nodiscard]] u32 liveMaterialCount() const noexcept {
        return static_cast<u32>(materials_.size() - freeMaterialSlots_.size());
    }
    // Materials whose texture cuts their shadow in the shadow maps (alpha test, translucency)
    [[nodiscard]] bool hasTexturedCutouts() const noexcept {
        constexpr u32 kCut = static_cast<u32>(cyprisme::SurfaceFlags::AlphaMasked) |
                             static_cast<u32>(cyprisme::SurfaceFlags::Translucent);
        for (const auto& m : materials_) {
            if ((m.surfaceFlags & kCut) != 0u && m.albedoTexIndex != kInvalidBindlessIndex) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] bool hasTranslucentMaterials() const noexcept {
        for (const auto& m : materials_) {
            if (m.diffuseAndSubsurface.y > 0.01f ||
                (m.surfaceFlags & static_cast<u32>(cyprisme::SurfaceFlags::Translucent)) != 0u) {
                return true;
            }
        }
        return false;
    }

    // A material whose texture cuts holes (alpha test): its pixels cannot be drawn blindly.
    [[nodiscard]] bool hasAlphaTestedMaterials() const noexcept {
        for (const auto& m : materials_) {
            if ((m.surfaceFlags & static_cast<u32>(cyprisme::SurfaceFlags::AlphaMasked)) != 0u &&
                m.albedoTexIndex != kInvalidIndex && m.samplerIndex != kInvalidIndex) {
                return true;
            }
        }
        return false;
    }

    static constexpr u32 kMaxFrameSlots = 3u;

    // Recomputes camera-relative transforms in double precision via cyskalyr::toCameraRelative
    // and uploads GpuCameraData, GpuMeshHeader[], GpuInstanceData[], GpuClusterTask[], Lights & Decals
    // into `frameSlot % kMaxFrameSlots` (safe for 2-3 pipelined Frames-in-Flight).
    [[nodiscard]] Status syncToGpu(const Camera& camera, u32 hizMipCount = 1u, u32 frameSlot = 0u);

    [[nodiscard]] GpuSceneBuffers gpuBuffers() const noexcept;
    [[nodiscard]] rhi::BufferHandle cameraBuffer() const noexcept {
        return cameraBuffer_[activeFrameSlot_];
    }
    // The buffer of GpuSceneBuffers::clusterTasksAddr, 16 bytes before the tasks.
    [[nodiscard]] rhi::BufferHandle clusterTasksBuffer() const noexcept {
        return lodChunksCpu_.empty() ? clusterTasksBuffer_[activeFrameSlot_] : lodTasksBuffer_;
    }
    [[nodiscard]] u32 totalClusterTasks() const noexcept {
        return totalClusterTasks_;
    }
    // The error, in pixels of the rendered image, up to which a coarser cluster is drawn in
    // place of finer ones: the level of detail is chosen per cluster, on the GPU, every frame, for the
    // camera of the frame. Only for frames of the Renderer: it records the pass that writes the list.
    // 0 (the default): every mesh at its finest level. An instance with a forcedLodLevel, a mesh with an
    // active cut (setMeshActiveCut) and a mesh that is not entirely resident are not concerned. In the
    // ray-traced modes the finest level is drawn: it is the one the rays meet.
    void setMeshDetailPixels(f32 pixels) noexcept {
        const f32 valid = pixels > 0.0f ? pixels : 0.0f;
        clusterTasksDirty_ = clusterTasksDirty_ || (valid > 0.0f) != (meshDetailPixels_ > 0.0f);
        contentVersion_ += valid != meshDetailPixels_ ? 1u : 0u;
        meshDetailPixels_ = valid;
    }
    [[nodiscard]] f32 meshDetailPixels() const noexcept {
        return meshDetailPixels_;
    }
    // Instance slots, removed ones included: the size of the GPU instance table.
    [[nodiscard]] u32 instanceCount() const noexcept {
        return static_cast<u32>(instances_.size());
    }
    // Instances that are in the scene now.
    [[nodiscard]] u32 liveInstanceCount() const noexcept {
        return static_cast<u32>(instances_.size() - freeInstanceSlots_.size());
    }
    // Mesh slots, free ones included: the size of the GPU mesh table.
    [[nodiscard]] u32 meshCount() const noexcept {
        return static_cast<u32>(meshes_.size());
    }
    // Meshes that are in the scene now.
    [[nodiscard]] u32 liveMeshCount() const noexcept {
        return static_cast<u32>(meshes_.size() - freeMeshSlots_.size());
    }
    // Monotonic version of everything that affects the rendered image (meshes, streamed swaps,
    // DAG cuts, skin deformation, instances, transforms, materials, lights, decals, sky / IBL /
    // planet, animation time, massive batches). Unchanged value == identical scene content
    // (e.g. used as a path-tracing accumulation key; the camera is not part of it).
    [[nodiscard]] u64 contentVersion() const noexcept {
        return contentVersion_;
    }
    // Box enclosing the bounding spheres of the live instances, camera-relative, in centimetres,
    // as of the last syncToGpu() (massive instance batches are not included); empty without any.
    [[nodiscard]] const cyskalyr::Aabb& instanceBoundsCameraRelative() const noexcept {
        return instanceBoundsCamRel_;
    }
    // Frame slot selected by the last syncToGpu() (RtScene uses it for its per-slot tables).
    [[nodiscard]] u32 activeFrameSlot() const noexcept {
        return activeFrameSlot_;
    }
    // Monotonic version of the mesh source geometry (bumped on upload and on each streamed swap,
    // NOT when deformed positions are bound). Used by RtScene for per-mesh BLAS invalidation.
    [[nodiscard]] u64 meshGeometryVersion(MeshHandle handle) const noexcept;
    // Identity of a mesh, kept across its streamed swaps and unique across every GpuScene
    // instance (0 for an invalid handle): tells "same mesh, new geometry" from "another mesh in
    // this slot".
    [[nodiscard]] u64 meshUid(MeshHandle handle) const noexcept;

    // Batch-load rollback support (GltfSceneLoader): records the counts and the creation sequence /
    // removes every mesh, instance and material created after the checkpoint, in whatever slot,
    // with the instances of those meshes and the massive batches drawing them (GPU buffers are
    // retired GPU-safely). Slots past the checkpoint's counts are dropped; slots below them are
    // freed for later uploads, in the order they had at the checkpoint: the next uploads take
    // the slots they would have taken then. What was removed after the checkpoint stays removed.
    [[nodiscard]] GpuSceneCheckpoint checkpoint() const noexcept;
    void rollbackTo(const GpuSceneCheckpoint& cp);

    // Access uploaded source asset & GPU buffer metadata (RT BLAS, streaming, skeletal refit).
    // meshAssetSnapshot(): the scene's copy (MeshCpuData::Copy), the caller's asset
    // (MeshCpuData::HostKeeps), nullptr for MeshCpuData::None.
    [[nodiscard]] const cyprisme::CyprismeAsset* meshAssetSnapshot(MeshHandle handle) const noexcept;
    [[nodiscard]] const GpuMeshHeader* meshHeader(MeshHandle handle) const noexcept;
    [[nodiscard]] rhi::BufferHandle meshletsBuffer(MeshHandle handle) const noexcept;
    [[nodiscard]] rhi::BufferHandle meshletVerticesBuffer(MeshHandle handle) const noexcept;
    [[nodiscard]] rhi::BufferHandle dagNodesBuffer(MeshHandle handle) const noexcept;
    [[nodiscard]] const InstanceDesc* instanceDesc(InstanceHandle handle) const noexcept;
    // The instance in a slot, whatever its generation; nullptr for a free slot.
    [[nodiscard]] const InstanceDesc* instanceAt(u32 slot) const noexcept;

    void clear();

private:
    struct PageMeshlets {
        u32 first = 0u;
        u32 count = 0u;
    };
    struct UploadedMesh {
        GpuMeshHeader header{};
        GpuMeshHeader bindPoseHeader{};
        cyskalyr::Sphere localSphere{};
        std::vector<u32> meshletLodLevels;
        std::vector<u8> meshletIsRoot; // no coarser cluster replaces it
        // The material slot of each flat meshlet (GpuMeshlet::materialIndex), for
        // InstanceDesc::materialSlot.
        std::vector<u32> meshletMaterials;
        // By material slot, the most clusters a cut can have; empty: the levels are not
        // chosen per cluster (detail::clusterLods).
        std::vector<u32> mostClustersBySlot;
        // Resident page -> (first flat meshlet, meshlet count) in this mesh's GPU streams.
        std::unordered_map<u32, PageMeshlets> pageMeshlets;
        // Flat meshlet indices of the active cut, resolved against THIS mesh's page layout.
        std::vector<u32> activeCutMeshlets;
        // Latest cut requested by setMeshActiveCut() (page-relative, layout independent).
        std::vector<cyprisme::SelectedClusterRef> requestedCutRefs;
        // Page-relative refs that produced activeCutMeshlets.
        std::vector<cyprisme::SelectedClusterRef> resolvedCutRefs;
        u32 finestLod = 0u; // the finest level that is entirely resident
        // The indices of its meshlets, then of those of the next level (0: none), follow the
        // meshlets in meshletsBuf.
        u32 lod0MeshletCount = 0u;
        u32 lod1MeshletCount = 0u;
        u64 geometryVersion = 0ull;
        u64 uid = 0ull; // meshUid()
        u64 createdSequence = 0ull; // rollbackTo()
        bool alive = true;          // false for a free slot (removeMesh, rollbackTo)
        // MeshCpuData::Copy: ownedAsset; HostKeeps: hostAsset; None: neither.
        std::unique_ptr<const cyprisme::CyprismeAsset> ownedAsset;
        const cyprisme::CyprismeAsset* hostAsset = nullptr;
        [[nodiscard]] const cyprisme::CyprismeAsset* asset() const noexcept {
            return ownedAsset ? ownedAsset.get() : hostAsset;
        }

        rhi::BufferHandle meshletsBuf{};
        rhi::BufferHandle meshletVerticesBuf{};
        rhi::BufferHandle meshletTrianglesBuf{};
        rhi::BufferHandle positionsBuf{};
        rhi::BufferHandle attributesBuf{};
        rhi::BufferHandle dagNodesBuf{};
    };

    [[nodiscard]] Result<UploadedMesh> buildUploadedMesh(const cyprisme::CyprismeAsset& asset,
                                                         std::string_view debugName,
                                                         MeshCpuData cpuData);
    [[nodiscard]] Result<UploadedMesh> buildUploadedMeshAsync(const cyprisme::CyprismeAsset& asset,
                                                              std::string_view debugName,
                                                              MeshCpuData cpuData,
                                                              u64& outTransferTimeline);
    // Empties mesh slot `index`: buffers retired, streamed uploads to it abandoned, next
    // generation, slot added to the free list. The caller checked nothing uses the mesh.
    void freeMeshSlot(u32 index);
    void freeMaterialSlot(u32 index);
    void destroyUploadedMesh(UploadedMesh& um);
    void retireUploadedMesh(UploadedMesh& um);
    // Resolves `refs` against mesh's page layout; returns true when every ref resolved.
    [[nodiscard]] static bool resolveCut(const UploadedMesh& mesh,
                                         std::span<const cyprisme::SelectedClusterRef> refs,
                                         std::vector<u32>& outFlat);
    // Re-resolves the stored cut of `mesh` after its GPU streams changed (streamed swap).
    static void reresolveCutAfterSwap(UploadedMesh& mesh);
    void swapInMesh(u32 meshIndex, UploadedMesh&& newMesh);
    void rebuildClusterTasks();
    // Ends the generation of the mesh slots [firstIndex, meshCount()) (before they are removed).
    void retireMeshSlots(u32 firstIndex) noexcept;

    struct PendingAsyncMeshUpload {
        MeshHandle mesh{};
        UploadedMesh stagedMesh{};
        u64 transferTimelineValue = 0ull;
    };

    struct SceneInstance {
        InstanceDesc desc{};
        // Transform uploaded by the previous syncToGpu() (refreshed once per frame).
        cyskalyr::DVec3 prevWorldPos{0.0, 0.0, 0.0};
        cyskalyr::Quat prevRotation = cyskalyr::Quat::identity();
        cyskalyr::Vec3 prevScale{1.0f, 1.0f, 1.0f};
        bool hasPrev = false;
        bool alive = true;
        u64 createdSequence = 0ull; // rollbackTo()
        u32 firstClusterTask = 0u;
        u32 clusterTaskCount = 0u;
    };
    [[nodiscard]] SceneInstance* liveInstance(InstanceHandle handle) noexcept;
    // The instance leaves its slot, and its handles are refused from now on.
    void endInstance(u32 slot) noexcept;

    struct MassiveBatch {
        MassiveInstanceBatchDesc desc{};
        rhi::BufferHandle compactInstancesBuf{};
        u32 instanceCount = 0u;
        std::vector<u32> overrideMaterials; // materialOverride values of its instances, sorted
    };

    [[nodiscard]] Status ensureDynamicBuffer(rhi::BufferHandle& handle, u64 requiredBytes,
                                             std::string_view name,
                                             rhi::MemoryUsage memory = rhi::MemoryUsage::CpuToGpu);

    rhi::Device& device_;
    std::vector<UploadedMesh> meshes_;
    // Generation of every mesh slot ever used (never shrinks: a slot emptied by removeMesh(),
    // rollbackTo() or clear() keeps counting).
    std::vector<u32> meshGenerations_;
    std::vector<SceneInstance> instances_;
    std::vector<u32> freeInstanceSlots_; // removed slots, reused last-freed first
    // Of each instance slot ever used, as meshGenerations_: kept when clear() or rollbackTo()
    // shortens instances_, so that no old handle names a later instance.
    std::vector<u32> instanceGenerations_;
    std::vector<u32> freeMeshSlots_;     // same for meshes
    std::vector<u32> freeMaterialSlots_; // same for materials
    // Creation sequence of each material index (0 = free), parallel to materials_.
    std::vector<u64> materialSequence_;
    u64 nextSequence_ = 1ull; // creation sequence of the next mesh, instance or material
    std::vector<MassiveBatch> massiveBatches_;

    std::array<rhi::BufferHandle, kMaxFrameSlots> cameraBuffer_{};
    // Per frame slot: frames N-1 / N-2 keep reading their own copy while frame N is written.
    std::array<rhi::BufferHandle, kMaxFrameSlots> meshesBuffer_{};
    std::array<rhi::BufferHandle, kMaxFrameSlots> instancesBuffer_{};
    std::array<rhi::BufferHandle, kMaxFrameSlots> clusterTasksBuffer_{};
    std::array<rhi::BufferHandle, kMaxFrameSlots> materialsBuffer_{};
    std::array<rhi::BufferHandle, kMaxFrameSlots> lightsBuffer_{};
    std::array<rhi::BufferHandle, kMaxFrameSlots> skyBuffer_{};
    std::array<rhi::BufferHandle, kMaxFrameSlots> decalsBuffer_{};
    std::array<rhi::BufferHandle, kMaxFrameSlots> massiveBatchesBuffer_{};
    u32 activeFrameSlot_ = 0u;
    u32 totalClusterTasks_ = 0u;
    u32 massiveTotalInstances_ = 0u;
    u32 maxVisibleMassiveInstances_ = kMaxVisibleMassiveInstances;
    u32 massiveBaseInstanceOffset_ = 0u;
    f32 animationTimeSec_ = 0.0f;
    std::optional<f32> prevAnimationTimeSec_; // of the last syncToGpu()
    u64 contentVersion_ = 1ull;

    std::vector<GpuMaterial> materials_;
    std::vector<LightDesc> lights_;
    std::vector<u64> lightKeys_; // of each light: generation << 32 | id
    struct LightSlot {
        u32 index = 0xFFFFFFFFu; // position in lights_, 0xFFFFFFFF: free
        u32 generation = 0u;     // changes with removeLight(), not with clearLights()
    };
    std::vector<LightSlot> lightSlots_; // by id
    std::vector<u32> freeLightSlots_;   // ids given back by removeLight()
    u64 lightsVersion_ = 0ull;
    void touchLights() noexcept;
    std::vector<DecalDesc> decals_;
    GpuSkyParams skyParams_{};
    f32 luminanceUnit_ = 1.0f;
    PlanetaryBodyDesc planetaryBody_{};
    std::vector<PendingAsyncMeshUpload> pendingAsyncUploads_;

    // Version counters: a slot buffer is re-uploaded only when its version is stale.
    u64 meshesVersion_ = 1ull;
    u64 materialsVersion_ = 1ull;
    u64 clusterTasksVersion_ = 1ull;
    std::array<u64, kMaxFrameSlots> meshesSlotVersion_{};
    std::array<u64, kMaxFrameSlots> materialsSlotVersion_{};
    std::array<u64, kMaxFrameSlots> clusterTasksSlotVersion_{};
    // CPU cluster task list, rebuilt only when instances / residency / DAG cuts change.
    // The first entry is the count of those after it (clusterTaskCount() in SceneData.slang).
    std::vector<GpuClusterTask> clusterTasksCpu_;
    // What the GPU chooses the levels of (setMeshDetailPixels); empty: the list above is drawn.
    std::vector<GpuClusterChunk> lodChunksCpu_;
    std::array<rhi::BufferHandle, kMaxFrameSlots> lodChunksBuffer_{};
    rhi::BufferHandle lodTasksBuffer_{}; // written by the GPU: one for all the frames in flight
    f32 meshDetailPixels_ = 0.0f;
    f32 lodErrorScale_ = 0.0f;
    // Per-frame instance table, kept between frames: reallocating 240 bytes x instances every frame
    // (12 MB for 50k instances) cost a third of syncToGpu.
    std::vector<GpuInstanceData> instanceUploadScratch_;
    std::vector<cyskalyr::Aabb> instanceBoundsScratch_; // one box per range computed in parallel
    cyskalyr::Aabb instanceBoundsCamRel_{};
    bool clusterTasksDirty_ = true;
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

} // namespace cyveyl::scene
