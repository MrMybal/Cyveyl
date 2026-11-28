#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"
#include "cyveyl/scene/Camera.h"
#include "cyveyl/scene/GpuScene.h"

#include <cyprisme/rt/AccelerationDesc.h>

#include <vector>

namespace cyveyl::scene {

// GPU RT mesh metadata (48 bytes; matches RayQueryCommon.slang)
struct GpuRtMeshData {
    u64 positionsAddr = 0ull; // float4* (xyz = local position, w = unused)
    u64 normalsAddr = 0ull;   // float4* (xyz = local normal, w = unused)
    u64 uvsAddr = 0ull;       // float2*
    u64 indicesAddr = 0ull;   // u32*
    u32 surfaceFlags = 0u;
    u32 triangleCount = 0u;
    u32 vertexCount = 0u;
    u32 pad0 = 0u;
};

static_assert(sizeof(GpuRtMeshData) == 48, "GpuRtMeshData must be 48 bytes");

// GPU RT instance record indexed by RayQuery CommittedInstanceID() (128 bytes)
struct alignas(16) GpuRtInstanceData {
    cyprisme::Mat4 modelMatrix{};
    cyprisme::Mat4 invModelMatrix{};
    u32 rtMeshIndex = 0u;
    u32 materialIndex = 0u;
    u32 surfaceFlags = 0u;
    u32 pad0 = 0u;
};

struct RtSceneStats {
    u32 blasCount = 0u;
    u32 instanceCount = 0u;
    u32 clusterGroupCount = 0u;
    u32 clasClusterCount = 0u;
    bool clasHardwareSupported = false;
    bool tlasValid = false;
};

class RtScene {
public:
    explicit RtScene(rhi::Device& device);
    ~RtScene();

    RtScene(const RtScene&) = delete;
    RtScene& operator=(const RtScene&) = delete;

    // Synchronizes BLASes (built directly from cyprisme::buildBlasBuildDesc / ClusterGroup / CLAS)
    // and rebuilds camera-relative TLAS for all active instances in `scene`.
    [[nodiscard]] Status syncFromScene(const GpuScene& scene, const Camera& camera);

    // Fast dynamic BLAS refit for a deformed mesh (Jalon 5 skeletal/cloth skinning!)
    [[nodiscard]] Status refitMeshBlas(u32 meshIndex, rhi::BufferHandle deformedPositionsBuf,
                                       u32 vertexCount, u32 vertexStride = 16u);

    [[nodiscard]] bool isReady() const noexcept {
        return tlas_.valid() && tlasBindlessIndex_ != kInvalidBindlessIndex;
    }
    [[nodiscard]] u32 tlasBindlessIndex() const noexcept {
        return tlasBindlessIndex_;
    }
    [[nodiscard]] u64 rtMeshesAddr() const noexcept {
        return device_.getBufferDeviceAddress(rtMeshesBuf_);
    }
    [[nodiscard]] u64 rtInstancesAddr() const noexcept {
        return device_.getBufferDeviceAddress(rtInstancesBuf_);
    }
    [[nodiscard]] RtSceneStats stats() const noexcept;

    void clear();

private:
    struct MeshBlasEntry {
        rhi::AccelerationStructureHandle blas{};
        rhi::BufferHandle positionsBuf{};
        rhi::BufferHandle normalsBuf{};
        rhi::BufferHandle uvsBuf{};
        rhi::BufferHandle indicesBuf{};
        GpuRtMeshData gpuData{};
        cyprisme::DynamicBlasRefitDesc refitDesc{};
        u32 clusterGroupCount = 0u;
        u32 clasClusterCount = 0u;
        bool opaque = true;
    };

    [[nodiscard]] Status buildBlasForMesh(const cyprisme::CyprismeAsset& asset, u32 meshIndex);

    rhi::Device& device_;
    std::vector<MeshBlasEntry> blasEntries_;
    rhi::AccelerationStructureHandle tlas_{};
    u32 tlasBindlessIndex_ = kInvalidBindlessIndex;
    rhi::BufferHandle rtMeshesBuf_{};
    rhi::BufferHandle rtInstancesBuf_{};
    u32 lastInstanceCount_ = 0u;
};

} // namespace cyveyl::scene
