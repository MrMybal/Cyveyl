#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/scene/GpuScene.h"
#include "cyveyl/scene/RtScene.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <cyskalyr/linear/Mat4.h>
#include <cyskalyr/linear/Quat.h>
#include <cyskalyr/linear/Vec2.h>
#include <cyskalyr/linear/Vec3.h>
#include <cyskalyr/linear/Vec4.h>
#include <cyprisme/runtime/Asset.h>

#include <array>
#include <filesystem>
#include <span>
#include <unordered_map>
#include <vector>

namespace cyveyl::scene {

// The pose of one skinned mesh for the next frame.
struct SkinnedPose {
    MeshHandle mesh{};
    std::span<const cyskalyr::Mat4> boneSkinMatrices; // read during the call only
};

// GPU Compute Linear-Blend Skinning -> GPU Meshlet Bounds Refit -> Fast Dynamic BLAS Refit.
// Consumes cyprisme::gpu::GpuSkinWeights directly with zero format duplication.
//
// Frame pipelining: every evaluateAndRefit() writes a distinct set of output buffers (deformed
// positions / normals / tangents, refitted meshlets, bounds and the host-written parameters),
// cycling through kDeformSlots sets, so frames still in flight keep reading the outputs bound when
// they were recorded. The slot of the previous evaluation stays bound as the "previous positions"
// of the mesh (motion vectors of the skeletal deformation) until the next evaluation, so a slot is
// read by frames recorded while it is either the current or the previous deformation. The CPU only
// waits when the caller runs more than kDeformSlots evaluations ahead of the GPU.
class SkeletalRefitPipeline {
public:
    // GpuScene::kMaxFrameSlots frames in flight + the one being recorded + the previous
    // deformation (still read as previous positions by the frames recorded after the evaluation).
    static constexpr u32 kDeformSlots = GpuScene::kMaxFrameSlots + 2u;

    SkeletalRefitPipeline() = default;
    ~SkeletalRefitPipeline();

    SkeletalRefitPipeline(const SkeletalRefitPipeline&) = delete;
    SkeletalRefitPipeline& operator=(const SkeletalRefitPipeline&) = delete;

    [[nodiscard]] Status initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                    const std::filesystem::path& shaderSourceRoot,
                                    const std::filesystem::path& precompiledSpvDir);
    // Waits for the skinning still running on the GPU.
    void shutdown();

    // Allocates GPU skinning & deformed vertex/bounds buffers for a skinned Cyprisme mesh.
    [[nodiscard]] Status registerSkinnedMesh(const GpuScene& scene, MeshHandle mesh);
    // The mesh is no longer skinned (its character left): its buffers are freed once the frames in
    // flight have read them, and the scene, if it still holds the mesh, draws its rest pose. An
    // RtScene keeps the BLAS of the last pose until the mesh is rebuilt or removed. Returns false
    // for a mesh that is not registered.
    bool unregisterSkinnedMesh(GpuScene& scene, MeshHandle mesh);
    // The same for a mesh its scene no longer draws (removeMesh(), or right before it): a scene
    // that went on drawing it would read the freed buffers.
    bool unregisterSkinnedMesh(MeshHandle mesh);
    [[nodiscard]] bool isRegistered(MeshHandle mesh) const noexcept {
        return findEntry(mesh) != nullptr;
    }

    // Skins every mesh of `poses` on the GPU and refits the bounds of its meshlets (Graphics queue,
    // before the next rendered frame), binds the result into `scene`, and refits its BLAS in
    // `rtScene` when there is one and it was built with allowUpdate. Whatever the number of meshes:
    // one submission for the skinning, one for the BLAS, no wait. Give it all the characters of the
    // frame at once.
    // Each mesh at most once: InvalidArgument otherwise, NotFound when one is not registered, and
    // then nothing is evaluated. A mesh that fails later keeps its pose; the others get theirs, and
    // the first error is returned.
    [[nodiscard]] Status evaluateAndRefit(GpuScene& scene, RtScene* rtScene,
                                          std::span<const SkinnedPose> poses);
    // The same for one mesh.
    [[nodiscard]] Status evaluateAndRefit(GpuScene& scene, RtScene* rtScene, MeshHandle mesh,
                                          std::span<const cyskalyr::Mat4> boneSkinMatrices);

    // Readback helpers for validation tests (verify GPU skinning vs CPU evaluatePageSkinning).
    // Both wait for the latest evaluation of `mesh` to complete on the GPU.
    [[nodiscard]] Result<std::vector<cyskalyr::Vec4>> readbackDeformedPositions(
        MeshHandle mesh) const;
    [[nodiscard]] Result<std::vector<cyprisme::gpu::GpuMeshletBounds>> readbackRefittedBounds(
        MeshHandle mesh) const;

private:
    struct DeformSlot {
        rhi::BufferHandle boneMatricesBuf{};
        rhi::BufferHandle deformedPositionsBuf{};
        rhi::BufferHandle deformedNormalsBuf{};
        rhi::BufferHandle deformedTangentsBuf{}; // u32 octahedral SNORM16x2 per vertex
        rhi::BufferHandle meshletsBuf{}; // private copy of the mesh meshlets (refitted bounds)
        rhi::BufferHandle refittedBoundsBuf{};
        rhi::BufferHandle skinParamsBuf{};
        rhi::BufferHandle refitParamsBuf{};
        // Graphics timeline value of the work that wrote this slot.
        u64 writeTimeline = 0ull;
        // Last submitted timeline values when this slot stopped being bound (neither the current
        // nor the previous deformation): every frame that read it was submitted at or before
        // these values.
        u64 lastUseGraphicsTimeline = 0ull;
        u64 lastUseComputeTimeline = 0ull;
    };

    struct SkinnedEntry {
        MeshHandle mesh{};
        u32 vertexCount = 0u;
        u32 meshletCount = 0u;
        u32 maxBones = 0u;
        // GpuScene::meshGeometryVersion() the buffers below were made from: they hold addresses of
        // the scene's buffers, which a streamed or reloaded mesh replaces
        u64 geometryVersion = 0ull;
        rhi::BufferHandle bindMeshHeaderBuf{};
        rhi::BufferHandle skinWeightsBuf{};
        std::array<DeformSlot, kDeformSlots> slots{};
        u32 nextSlot = 0u;
        u32 latestSlot = kInvalidIndex;
        u32 prevSlot = kInvalidIndex; // bound as previous positions of latestSlot
        u64 lastCall = 0ull;          // callIndex_ of the last evaluation asked
    };

    SkinnedEntry* findEntry(MeshHandle mesh) noexcept;
    const SkinnedEntry* findEntry(MeshHandle mesh) const noexcept;
    [[nodiscard]] Status buildEntry(const GpuScene& scene, MeshHandle mesh, SkinnedEntry& out);
    void retireEntryBuffers(SkinnedEntry& e);
    // Makes the next slot of `entry` ready to be written: its buffers are free, its parameters and
    // its bones are there.
    [[nodiscard]] Status prepareSlot(const GpuScene& scene, SkinnedEntry& entry,
                                     std::span<const cyskalyr::Mat4> boneSkinMatrices);
    [[nodiscard]] Status waitSlotWrites(const DeformSlot& slot) const;

    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle skinPipeline_{};
    rhi::PipelineHandle refitBoundsPipeline_{};
    std::vector<SkinnedEntry> entries_;
    std::unordered_map<u32, usize> entryByMesh_; // MeshHandle::index -> entries_ index
    // Of the last evaluation of any mesh, unregistered ones included.
    u64 lastTimeline_ = 0ull;
    std::vector<usize> evaluated_; // entries_ indices of the call in progress
    u64 callIndex_ = 0ull;
};

} // namespace cyveyl::scene
