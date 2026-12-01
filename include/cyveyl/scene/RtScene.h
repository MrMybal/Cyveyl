#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"
#include "cyveyl/scene/Camera.h"
#include "cyveyl/scene/GpuScene.h"

#include <cyprisme/rt/AccelerationDesc.h>
#include <cyprisme/rt/OpacityMicromap.h>

#include <array>
#include <cstddef>
#include <vector>

namespace cyveyl::scene {

// GPU RT mesh metadata (64 bytes; matches RayQueryCommon.slang)
struct GpuRtMeshData {
    u64 positionsAddr = 0ull;         // float4* (xyz = local position, w = unused)
    u64 normalsAddr = 0ull;           // float4* (xyz = local normal, w = unused)
    u64 uvsAddr = 0ull;               // float2*
    u64 indicesAddr = 0ull;           // u32*
    u64 clusterTriOffsetsAddr = 0ull; // u32* (for hardware CLAS: maps CommittedGeometryIndex -> base tri)
    u32 surfaceFlags = 0u;
    u32 triangleCount = 0u;
    u32 vertexCount = 0u;
    u32 clusterCount = 0u; // > 0 when built with hardware CLAS
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

static_assert(sizeof(GpuRtMeshData) == 64, "GpuRtMeshData must be 64 bytes");

// GPU RT instance record indexed by RayQuery CommittedInstanceID() (144 bytes; RayQueryCommon.slang)
struct alignas(16) GpuRtInstanceData {
    cyskalyr::Mat4 modelMatrix{};
    cyskalyr::Mat4 invModelMatrix{};
    u32 rtMeshIndex = 0u;
    u32 materialIndex = 0u;
    u32 surfaceFlags = 0u;
    u32 pad0 = 0u;
};
static_assert(sizeof(GpuRtInstanceData) == 144, "GpuRtInstanceData must be 144 bytes");
static_assert(offsetof(GpuRtInstanceData, invModelMatrix) == 64, "GpuRtInstanceData::invModelMatrix");
static_assert(offsetof(GpuRtInstanceData, rtMeshIndex) == 128, "GpuRtInstanceData::rtMeshIndex");
static_assert(offsetof(GpuRtMeshData, surfaceFlags) == 40, "GpuRtMeshData::surfaceFlags offset");

struct RtSceneStats {
    u32 blasCount = 0u;
    u32 instanceCount = 0u;
    u32 clusterGroupCount = 0u;
    u32 clasClusterCount = 0u;
    u32 clasHardwareBlasCount = 0u;
    u32 ommHardwareBlasCount = 0u;
    bool clasHardwareSupported = false;
    bool ommHardwareSupported = false;
    bool serHardwareSupported = false;
    bool tlasValid = false;
};

class RtScene {
public:
    explicit RtScene(rhi::Device& device);
    ~RtScene();

    RtScene(const RtScene&) = delete;
    RtScene& operator=(const RtScene&) = delete;

    // Synchronizes BLASes (built from the GpuScene vertex order, see buildBlasForMesh) and the
    // camera-relative TLAS for all active instances in `scene`. Never waits for the GPU:
    //  - BLASes are invalidated per mesh (GpuScene::meshGeometryVersion) and retired GPU-safely;
    //  - the TLAS is rebuilt only when instances / transforms / BLASes changed, the replaced TLAS
    //    is retired (Device::retireAccelerationStructure);
    //  - the RT mesh / instance tables live in one buffer per frame slot
    //    (GpuScene::activeFrameSlot()), so frames in flight keep reading their own copy.
    [[nodiscard]] Status syncFromScene(const GpuScene& scene, const Camera& camera);

    // Fast dynamic BLAS refit for a deformed mesh (skeletal / cloth skinning). Only BLASes built
    // with allowUpdate (and not as hardware CLAS) can be refit. `deformedPositionsBuf` must follow
    // the GpuScene vertex order (pages concatenated) with exactly the vertex count used at build
    // time (same maxVertex). `deformedNormalsBuf` (float4, same order) optionally redirects the RT
    // normal stream.
    [[nodiscard]] Status refitMeshBlas(u32 meshIndex, rhi::BufferHandle deformedPositionsBuf,
                                       u32 vertexCount, u32 vertexStride = 16u,
                                       rhi::BufferHandle deformedNormalsBuf = {});
    [[nodiscard]] bool canRefitMesh(u32 meshIndex) const noexcept;

    [[nodiscard]] bool isReady() const noexcept {
        return tlas_.valid() && tlasBindlessIndex_ != kInvalidBindlessIndex;
    }
    [[nodiscard]] rhi::AccelerationStructureHandle tlasHandle() const noexcept {
        return tlas_;
    }
    [[nodiscard]] u32 tlasBindlessIndex() const noexcept {
        return tlasBindlessIndex_;
    }
    // Tables of the frame slot selected by the last syncFromScene().
    [[nodiscard]] u64 rtMeshesAddr() const noexcept {
        return device_.getBufferDeviceAddress(rtMeshesBuf_[activeSlot_]);
    }
    [[nodiscard]] u64 rtInstancesAddr() const noexcept {
        return device_.getBufferDeviceAddress(rtInstancesBuf_[activeSlot_]);
    }
    [[nodiscard]] RtSceneStats stats() const noexcept;
    // Bumped whenever RT geometry changes (BLAS built / rebuilt / refit / removed). Instance and
    // transform changes are covered by GpuScene::contentVersion(); camera-relative TLAS rebuilds
    // caused only by camera motion do NOT bump it.
    [[nodiscard]] u64 contentVersion() const noexcept {
        return contentVersion_;
    }

    void clear();

private:
    struct MeshBlasEntry {
        rhi::AccelerationStructureHandle blas{};
        rhi::BufferHandle positionsBuf{};
        rhi::BufferHandle normalsBuf{};
        rhi::BufferHandle uvsBuf{};
        rhi::BufferHandle indicesBuf{};
        rhi::BufferHandle clusterTriOffsetsBuf{};
        GpuRtMeshData gpuData{};
        u64 geometryVersion = 0ull; // GpuScene::meshGeometryVersion() the BLAS was built from
        cyprisme::DynamicBlasRefitDesc refitDesc{};
        // Build state replayed by refits (same geometry, flags and maxVertex as the build).
        rhi::OmmInputDesc buildOmm{};
        u32 buildVertexCount = 0u;
        u32 buildTriangleCount = 0u;
        bool allowUpdate = false;
        bool buildPreferFastTrace = true;
        u32 clusterGroupCount = 0u;
        u32 clasClusterCount = 0u;
        bool usedHardwareClas = false;
        bool usedHardwareOmm = false;
        bool opaque = true;
    };

    static constexpr u32 kSlots = GpuScene::kMaxFrameSlots;

    [[nodiscard]] Status buildBlasForMesh(const cyprisme::CyprismeAsset& asset, u32 meshIndex);
    void retireEntry(MeshBlasEntry& e);
    [[nodiscard]] Status ensureSlotBuffer(rhi::BufferHandle& buf, u64 bytes, const char* name);

    rhi::Device& device_;
    std::vector<MeshBlasEntry> blasEntries_;
    rhi::AccelerationStructureHandle tlas_{};
    u32 tlasBindlessIndex_ = kInvalidBindlessIndex;
    std::array<rhi::BufferHandle, kSlots> rtMeshesBuf_{};
    std::array<rhi::BufferHandle, kSlots> rtInstancesBuf_{};
    std::array<u64, kSlots> rtMeshesSlotVersion_{};
    u64 rtMeshesVersion_ = 1ull;
    u32 activeSlot_ = 0u;
    std::vector<rhi::TlasInstanceDesc> lastTlasInstances_;
    // Per-frame tables kept between frames (no per-frame allocation); the TLAS table is swapped with
    // lastTlasInstances_ when the TLAS is rebuilt.
    std::vector<rhi::TlasInstanceDesc> tlasInstancesScratch_;
    std::vector<GpuRtInstanceData> rtInstancesScratch_;
    bool tlasDirty_ = true;
    u32 lastInstanceCount_ = 0u;
    u64 contentVersion_ = 1ull;
};

} // namespace cyveyl::scene
