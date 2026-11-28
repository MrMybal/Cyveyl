#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/scene/GpuScene.h"
#include "cyveyl/scene/RtScene.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <cyprisme/math/Vectors.h>
#include <cyprisme/runtime/Asset.h>

#include <filesystem>
#include <span>
#include <vector>

namespace cyveyl::scene {

// GPU Compute Linear-Blend Skinning -> GPU Meshlet Bounds Refit -> Fast Dynamic BLAS Refit.
// Consumes cyprisme::gpu::GpuSkinWeights directly with zero format duplication.
class SkeletalRefitPipeline {
public:
    SkeletalRefitPipeline() = default;
    ~SkeletalRefitPipeline();

    SkeletalRefitPipeline(const SkeletalRefitPipeline&) = delete;
    SkeletalRefitPipeline& operator=(const SkeletalRefitPipeline&) = delete;

    [[nodiscard]] Status initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                    const std::filesystem::path& shaderSourceRoot,
                                    const std::filesystem::path& precompiledSpvDir);
    void shutdown();

    // Allocates GPU skinning & deformed vertex/bounds buffers for a skinned Cyprisme mesh.
    [[nodiscard]] Status registerSkinnedMesh(const GpuScene& scene, MeshHandle mesh);

    // Executes GPU skinning + meshlet bounds refit in RenderGraph, binds deformed positions
    // into `scene`, and optionally executes fast VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
    // BLAS refit on `rtScene` (when non-null and ready).
    [[nodiscard]] Status evaluateAndRefit(GpuScene& scene, RtScene* rtScene, MeshHandle mesh,
                                          std::span<const cyprisme::Mat4> boneSkinMatrices);

    // Readback helpers for validation tests (verify GPU skinning vs CPU evaluatePageSkinning).
    [[nodiscard]] Result<std::vector<cyprisme::Vec4>> readbackDeformedPositions(
        MeshHandle mesh) const;
    [[nodiscard]] Result<std::vector<cyprisme::gpu::GpuMeshletBounds>> readbackRefittedBounds(
        MeshHandle mesh) const;

private:
    struct SkinnedEntry {
        MeshHandle mesh{};
        u32 vertexCount = 0u;
        u32 meshletCount = 0u;
        u32 maxBones = 0u;
        rhi::BufferHandle bindMeshHeaderBuf{};
        rhi::BufferHandle skinWeightsBuf{};
        rhi::BufferHandle boneMatricesBuf{};
        rhi::BufferHandle deformedPositionsBuf{};
        rhi::BufferHandle deformedNormalsBuf{};
        rhi::BufferHandle refittedBoundsBuf{};
        rhi::BufferHandle skinParamsBuf{};
        rhi::BufferHandle refitParamsBuf{};
    };

    SkinnedEntry* findEntry(MeshHandle mesh) noexcept;
    const SkinnedEntry* findEntry(MeshHandle mesh) const noexcept;

    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle skinPipeline_{};
    rhi::PipelineHandle refitBoundsPipeline_{};
    std::vector<SkinnedEntry> entries_;
};

} // namespace cyveyl::scene
