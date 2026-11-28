#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"
#include "cyveyl/scene/Camera.h"
#include "cyveyl/scene/Lights.h"
#include "cyveyl/scene/Material.h"

#include <cyprisme/math/Bounds.h>
#include <cyprisme/math/Lwc.h>
#include <cyprisme/math/Vectors.h>
#include <cyprisme/runtime/Asset.h>
#include <cyprisme/runtime/DagSelector.h>
#include <cyprisme/shared/GpuMeshlet.h>
#include <cyprisme/shared/GpuVertex.h>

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
    cyprisme::Vec4 quantOriginPad{}; // xyz = quantization origin, w = positionMode (0=F32,1=Q16,2=Q21)
    cyprisme::Vec4 quantScalePad{};  // xyz = quantization scale, w = boundingSphere.radius
    u32 meshletCount = 0u;
    u32 vertexCount = 0u;
    u32 dagNodeCount = 0u;
    u32 maxLodLevel = 0u;
};

struct alignas(16) GpuInstanceData {
    cyprisme::Mat4 modelMatrix{};
    cyprisme::Mat4 prevModelMatrix{};
    cyprisme::Mat4 invModelMatrix{};
    cyprisme::Vec4 boundingSphere{}; // camera-relative xyz + world radius
    u32 meshIndex = 0u;
    u32 materialIndex = 0u;
    u32 flags = 0u;
    u32 firstClusterTask = 0u;
    u32 clusterTaskCount = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    u32 pad2 = 0u;
};

struct GpuClusterTask {
    u32 instanceIndex = 0u;
    u32 meshIndex = 0u;
    u32 meshletIndex = 0u;
    u32 lodLevel = 0u;
};

struct GpuVisibleCluster {
    u32 instanceIndex = 0u;
    u32 meshIndex = 0u;
    u32 meshletIndex = 0u;
    u32 lodLevel = 0u;
};

struct InstanceDesc {
    MeshHandle mesh{};
    cyprisme::WorldPos worldPos{0.0, 0.0, 0.0};
    cyprisme::Quat rotation = cyprisme::Quat::identity();
    cyprisme::Vec3 scale{1.0f, 1.0f, 1.0f};
    u32 materialIndex = 0u;
    u32 flags = 0u;
    // Optional: filter to a specific LOD level (kInvalidIndex = all resident meshlets or DAG cut)
    u32 forcedLodLevel = kInvalidIndex;
};

struct GpuSceneBuffers {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 clusterTasksAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u32 meshCount = 0u;
    u32 instanceCount = 0u;
    u32 totalClusterTasks = 0u;
    u32 materialCount = 0u;
    u32 lightCount = 0u;
};

struct PlanetaryBodyDesc {
    bool enabled = false;
    cyprisme::WorldPos worldPos{0.0, -6371000.0, 0.0};
    f64 radiusMeters = 6371000.0;
    f32 atmosphereHeightMeters = 100000.0f;
    f32 rayleighScaleHeight = 8000.0f;
    f32 mieScaleHeight = 1200.0f;
    f32 mieG = 0.76f;
};

class GpuScene {
public:
    explicit GpuScene(rhi::Device& device);
    ~GpuScene();

    GpuScene(const GpuScene&) = delete;
    GpuScene& operator=(const GpuScene&) = delete;

    // Upload a CyprismeAsset directly (meshlets, quantized positions, quantized attributes, DAG).
    [[nodiscard]] Result<MeshHandle> uploadAsset(const cyprisme::CyprismeAsset& asset,
                                                 std::string_view debugName = "CyprismeMesh");

    // Re-uploads GPU streams for a mesh after Cyprisme::PageStreamer loads/evicts streaming pages.
    [[nodiscard]] Status updateStreamedMesh(MeshHandle handle, const cyprisme::CyprismeAsset& asset,
                                            std::string_view debugName = "StreamedMesh");

    // Binds an active crack-free DAG cut selected by cyprisme::selectDagCut / DagCutGpu.
    void setMeshActiveCut(MeshHandle handle, std::span<const cyprisme::SelectedClusterRef> cut);

    // Binds a GPU-deformed Float4 position buffer (from SkeletalRefitPipeline) for rendering.
    void bindDeformedPositions(MeshHandle handle, rhi::BufferHandle deformedPositionsFloat4Buf);

    [[nodiscard]] Result<InstanceHandle> addInstance(const InstanceDesc& desc);
    void updateInstanceTransform(InstanceHandle handle, const cyprisme::WorldPos& worldPos,
                                 const cyprisme::Quat& rotation, const cyprisme::Vec3& scale);
    void setInstanceMaterial(InstanceHandle handle, u32 materialIndex);

    // OpenPBR materials, lights (camera-relative on GPU), and sky/multi-scale planetary parameters
    u32 addMaterial(const GpuMaterial& mat);
    void updateMaterial(u32 materialIndex, const GpuMaterial& mat);
    u32 addLight(const LightDesc& light);
    void clearLights();
    void setSkyParams(const GpuSkyParams& sky) noexcept {
        skyParams_ = sky;
    }
    void setPlanetaryBody(const PlanetaryBodyDesc& planet) noexcept {
        planetaryBody_ = planet;
    }
    [[nodiscard]] const GpuSkyParams& skyParams() const noexcept {
        return skyParams_;
    }
    [[nodiscard]] const std::vector<LightDesc>& lights() const noexcept {
        return lights_;
    }
    [[nodiscard]] const std::vector<GpuMaterial>& materials() const noexcept {
        return materials_;
    }

    // Recomputes camera-relative transforms in double precision via cyprisme::toCameraRelative
    // and uploads GpuCameraData, GpuMeshHeader[], GpuInstanceData[], and GpuClusterTask[].
    [[nodiscard]] Status syncToGpu(const Camera& camera, u32 hizMipCount = 1u);

    [[nodiscard]] GpuSceneBuffers gpuBuffers() const noexcept;
    [[nodiscard]] rhi::BufferHandle cameraBuffer() const noexcept {
        return cameraBuffer_;
    }
    [[nodiscard]] rhi::BufferHandle clusterTasksBuffer() const noexcept {
        return clusterTasksBuffer_;
    }
    [[nodiscard]] u32 totalClusterTasks() const noexcept {
        return totalClusterTasks_;
    }
    [[nodiscard]] u32 instanceCount() const noexcept {
        return static_cast<u32>(instances_.size());
    }
    [[nodiscard]] u32 meshCount() const noexcept {
        return static_cast<u32>(meshes_.size());
    }

    // Access uploaded source asset & GPU buffer metadata (RT BLAS, streaming, skeletal refit)
    [[nodiscard]] const cyprisme::CyprismeAsset* meshAssetSnapshot(MeshHandle handle) const noexcept;
    [[nodiscard]] const GpuMeshHeader* meshHeader(MeshHandle handle) const noexcept;
    [[nodiscard]] rhi::BufferHandle meshletsBuffer(MeshHandle handle) const noexcept;
    [[nodiscard]] rhi::BufferHandle meshletVerticesBuffer(MeshHandle handle) const noexcept;
    [[nodiscard]] rhi::BufferHandle dagNodesBuffer(MeshHandle handle) const noexcept;
    [[nodiscard]] const InstanceDesc* instanceDesc(InstanceHandle handle) const noexcept;

    void clear();

private:
    struct UploadedMesh {
        GpuMeshHeader header{};
        GpuMeshHeader bindPoseHeader{};
        cyprisme::BoundingSphere localSphere{};
        std::vector<u32> meshletLodLevels;
        std::unordered_map<u32, u32> pageMeshletBase;
        std::vector<u32> activeCutMeshlets;
        u32 minResidentLod = 0u;
        cyprisme::CyprismeAsset assetCopy;

        rhi::BufferHandle meshletsBuf{};
        rhi::BufferHandle meshletVerticesBuf{};
        rhi::BufferHandle meshletTrianglesBuf{};
        rhi::BufferHandle positionsBuf{};
        rhi::BufferHandle attributesBuf{};
        rhi::BufferHandle dagNodesBuf{};
    };

    [[nodiscard]] Result<UploadedMesh> buildUploadedMesh(const cyprisme::CyprismeAsset& asset,
                                                         std::string_view debugName);
    void destroyUploadedMesh(UploadedMesh& um);

    struct SceneInstance {
        InstanceDesc desc{};
        cyprisme::WorldPos prevWorldPos{0.0, 0.0, 0.0};
        cyprisme::Quat prevRotation = cyprisme::Quat::identity();
        cyprisme::Vec3 prevScale{1.0f, 1.0f, 1.0f};
        bool hasPrev = false;
    };

    [[nodiscard]] Status ensureDynamicBuffer(rhi::BufferHandle& handle, u64 requiredBytes,
                                             std::string_view name);

    rhi::Device& device_;
    std::vector<UploadedMesh> meshes_;
    std::vector<SceneInstance> instances_;

    rhi::BufferHandle cameraBuffer_{};
    rhi::BufferHandle meshesBuffer_{};
    rhi::BufferHandle instancesBuffer_{};
    rhi::BufferHandle clusterTasksBuffer_{};
    rhi::BufferHandle materialsBuffer_{};
    rhi::BufferHandle lightsBuffer_{};
    rhi::BufferHandle skyBuffer_{};

    std::vector<GpuMaterial> materials_;
    std::vector<LightDesc> lights_;
    GpuSkyParams skyParams_{};
    PlanetaryBodyDesc planetaryBody_{};
    u32 totalClusterTasks_ = 0u;
    bool meshesDirty_ = true;
    bool materialsDirty_ = true;
};

} // namespace cyveyl::scene
