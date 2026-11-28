#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/graph/GpuProfiler.h"
#include "cyveyl/rhi/CommandList.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"

#include <functional>
#include <string>
#include <vector>

namespace cyveyl::graph {

struct RgTextureTag {};
struct RgBufferTag {};

using RgTextureHandle = Handle<RgTextureTag>;
using RgBufferHandle = Handle<RgBufferTag>;

struct AliasedPlacement {
    RgTextureHandle texture{};
    std::string name;
    u32 blockIndex = 0u;
    u64 offsetBytes = 0ull;
    u64 sizeBytes = 0ull;
    u64 alignmentBytes = 1ull;
    u32 firstPassExecIndex = 0u;
    u32 lastPassExecIndex = 0u;
};

struct AliasingBlockPlan {
    u64 sizeBytes = 0ull;
    u64 alignmentBytes = 256ull;
    u32 memoryTypeBits = 0u;
};

struct AliasingPlan {
    u64 unaliasedBytes = 0ull;
    u64 aliasedBytes = 0ull;
    u64 savedBytes = 0ull;
    std::vector<AliasingBlockPlan> blocks;
    std::vector<AliasedPlacement> placements;
};

struct CompiledPassBarrierPlan {
    u32 passIndex = 0u;
    std::string passName;
    rhi::QueueType queue = rhi::QueueType::Graphics;
    rhi::BarrierBatch barriers;
};

struct CompiledGraphReport {
    std::vector<u32> executionOrder;
    std::vector<u32> culledPasses;
    std::vector<CompiledPassBarrierPlan> passBarriers;
    rhi::BarrierBatch epilogueBarriers;
    AliasingPlan aliasing;
};

class RenderGraphContext {
public:
    RenderGraphContext(const std::vector<rhi::TextureHandle>& textures,
                       const std::vector<rhi::BufferHandle>& buffers)
        : textures_(textures), buffers_(buffers) {}

    [[nodiscard]] rhi::TextureHandle texture(RgTextureHandle handle) const noexcept {
        if (!handle.valid() || handle.index >= textures_.size()) {
            return rhi::TextureHandle{};
        }
        return textures_[handle.index];
    }

    [[nodiscard]] rhi::BufferHandle buffer(RgBufferHandle handle) const noexcept {
        if (!handle.valid() || handle.index >= buffers_.size()) {
            return rhi::BufferHandle{};
        }
        return buffers_[handle.index];
    }

private:
    const std::vector<rhi::TextureHandle>& textures_;
    const std::vector<rhi::BufferHandle>& buffers_;
};

class RenderGraph;

class PassBuilder {
public:
    PassBuilder(RenderGraph& graph, u32 passIndex) : graph_(graph), passIndex_(passIndex) {}

    void readTexture(RgTextureHandle texture, rhi::PipelineStage stage, rhi::AccessFlags access,
                     rhi::TextureLayout layout);
    void writeTexture(RgTextureHandle texture, rhi::PipelineStage stage, rhi::AccessFlags access,
                      rhi::TextureLayout layout);

    // High-level convenience helpers
    void readSampledTexture(RgTextureHandle texture,
                            rhi::PipelineStage stage = rhi::PipelineStage::FragmentShader);
    void writeStorageTexture(RgTextureHandle texture,
                             rhi::PipelineStage stage = rhi::PipelineStage::ComputeShader);
    void writeColorAttachment(RgTextureHandle texture);
    void writeDepthAttachment(RgTextureHandle texture);
    void readTransferTexture(RgTextureHandle texture);
    void writeTransferTexture(RgTextureHandle texture);

    void readBuffer(RgBufferHandle buffer, rhi::PipelineStage stage, rhi::AccessFlags access);
    void writeBuffer(RgBufferHandle buffer, rhi::PipelineStage stage, rhi::AccessFlags access);

    void dependsOn(u32 producerPassIndex);
    void setSideEffect(bool enabled = true);

private:
    RenderGraph& graph_;
    u32 passIndex_ = 0u;
};

// Holds transient GPU resources allocated for an executed RenderGraph frame.
// Call release(device) once the submitted CommandList has finished executing on the GPU.
struct TransientAllocationSet {
    std::vector<rhi::TextureHandle> textures;
    std::vector<rhi::BufferHandle> buffers;
    std::vector<rhi::MemoryBlockHandle> memoryBlocks;

    void release(rhi::Device& device);
};

class RenderGraph {
public:
    using SetupFn = std::function<void(PassBuilder&)>;
    using ExecuteFn = std::function<void(const RenderGraphContext&, rhi::CommandList&)>;

    void clear();

    [[nodiscard]] RgTextureHandle createTexture(std::string name, const rhi::TextureDesc& desc);
    [[nodiscard]] RgTextureHandle
    importTexture(std::string name, rhi::TextureHandle handle, const rhi::TextureDesc& desc,
                  rhi::TextureLayout initialLayout = rhi::TextureLayout::Undefined,
                  rhi::TextureLayout finalLayout = rhi::TextureLayout::Undefined);

    [[nodiscard]] RgBufferHandle createBuffer(std::string name, const rhi::BufferDesc& desc);
    [[nodiscard]] RgBufferHandle
    importBuffer(std::string name, rhi::BufferHandle handle, const rhi::BufferDesc& desc,
                 rhi::PipelineStage initialStage = rhi::PipelineStage::None,
                 rhi::AccessFlags initialAccess = rhi::AccessFlags::None);

    u32 addPass(std::string name, rhi::QueueType queue, const SetupFn& setup, ExecuteFn execute);

    // Compile pass DAG, cull dead passes, plan VRAM aliasing, and synthesize Sync2 barriers.
    // Works with device == nullptr (pure CPU contract validation) or a live rhi::Device.
    [[nodiscard]] Status compile(const rhi::Device* device = nullptr);

    [[nodiscard]] bool isCompiled() const noexcept {
        return compiled_;
    }

    [[nodiscard]] const CompiledGraphReport& report() const noexcept {
        return report_;
    }

    // Materialize transient resources, emit Sync2 barriers, record all alive passes & profiler
    // timestamps, and return transient resources to be released after GPU completion.
    [[nodiscard]] Result<TransientAllocationSet>
    execute(rhi::Device& device, rhi::CommandList& cmd, GpuProfiler* profiler = nullptr) const;

private:
    friend class PassBuilder;

    struct TextureNode {
        std::string name;
        rhi::TextureDesc desc{};
        bool imported = false;
        rhi::TextureHandle externalHandle{};
        rhi::TextureLayout initialLayout = rhi::TextureLayout::Undefined;
        rhi::TextureLayout finalLayout = rhi::TextureLayout::Undefined;
    };

    struct BufferNode {
        std::string name;
        rhi::BufferDesc desc{};
        bool imported = false;
        rhi::BufferHandle externalHandle{};
        rhi::PipelineStage initialStage = rhi::PipelineStage::None;
        rhi::AccessFlags initialAccess = rhi::AccessFlags::None;
    };

    struct TextureAccess {
        RgTextureHandle handle{};
        rhi::PipelineStage stage = rhi::PipelineStage::None;
        rhi::AccessFlags access = rhi::AccessFlags::None;
        rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
        bool isWrite = false;
    };

    struct BufferAccess {
        RgBufferHandle handle{};
        rhi::PipelineStage stage = rhi::PipelineStage::None;
        rhi::AccessFlags access = rhi::AccessFlags::None;
        bool isWrite = false;
    };

    struct PassNode {
        std::string name;
        rhi::QueueType queue = rhi::QueueType::Graphics;
        bool sideEffect = false;
        std::vector<TextureAccess> textureAccesses;
        std::vector<BufferAccess> bufferAccesses;
        std::vector<u32> explicitDeps;
        ExecuteFn execute;
    };

    std::vector<TextureNode> textures_;
    std::vector<BufferNode> buffers_;
    std::vector<PassNode> passes_;

    bool compiled_ = false;
    CompiledGraphReport report_{};
    // Maps texture index -> index in report_.aliasing.placements (or kInvalidIndex)
    std::vector<u32> texturePlacementIndex_;
    // Maps buffer index -> alive flag
    std::vector<bool> bufferUsed_;
};

} // namespace cyveyl::graph
