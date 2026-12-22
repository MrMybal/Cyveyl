#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/graph/GpuProfiler.h"
#include "cyveyl/rhi/CommandList.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace cyveyl::graph {

// Parallel command recording on the host's threads. With an executor the library starts no
// thread: it asks the host to run its batches, and the host answers with its own task system.
class IRecordingExecutor {
public:
    virtual ~IRecordingExecutor() = default;
    // Calls fn(i) once for every i in [0, count), on any threads (the calling one included), and
    // returns when every call has returned. fn does not throw.
    virtual void parallelFor(u32 count, const std::function<void(u32)>& fn) = 0;
};

// One executor for the process; nullptr (the default) uses the library's own recording pool,
// created on first use, or, in a build with CYVEYL_LIBRARY_THREADS OFF, the calling thread. Set it
// while no frame is being rendered; it must outlive every frame that uses it. Recording on the
// executor, on the pool or on the calling thread gives the same commands.
void setRecordingExecutor(IRecordingExecutor* executor) noexcept;
[[nodiscard]] IRecordingExecutor* recordingExecutor() noexcept;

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

struct CrossQueueSyncEdge {
    u32 signalBatchIndex = 0u;
    u32 waitBatchIndex = 0u;
    rhi::QueueType signalQueue = rhi::QueueType::Graphics;
    rhi::QueueType waitQueue = rhi::QueueType::AsyncCompute;
    rhi::PipelineStage waitStage = rhi::PipelineStage::AllCommands;
};

struct SubmissionBatch {
    u32 batchIndex = 0u;
    rhi::QueueType queue = rhi::QueueType::Graphics;
    std::vector<u32> execIndices;
    std::vector<rhi::BarrierBatch> passBarriers;
    rhi::BarrierBatch postBatchTransitions;
};

struct CompiledGraphReport {
    std::vector<u32> executionOrder;
    std::vector<u32> culledPasses;
    std::vector<CompiledPassBarrierPlan> passBarriers;
    rhi::BarrierBatch epilogueBarriers;
    AliasingPlan aliasing;
    std::vector<SubmissionBatch> submissionBatches;
    std::vector<CrossQueueSyncEdge> crossQueueSyncs;
    u32 asyncComputePassCount = 0u;
    bool hasAsyncComputeOverlap = false;
};

class RenderGraphContext {
public:
    RenderGraphContext(const std::vector<rhi::TextureHandle>& textures,
                       const std::vector<rhi::BufferHandle>& buffers, u32 frameSlot = 0u)
        : textures_(textures), buffers_(buffers), frameSlot_(frameSlot) {}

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

    // Frame-in-flight slot of the frame being recorded (RenderGraph::setFrameSlot()).
    [[nodiscard]] u32 frameSlot() const noexcept {
        return frameSlot_;
    }

private:
    const std::vector<rhi::TextureHandle>& textures_;
    const std::vector<rhi::BufferHandle>& buffers_;
    u32 frameSlot_ = 0u;
};

// What a native pass's execute callback receives (RenderGraph::addNativePass()).
struct NativePassContext {
    const RenderGraphContext& resources;
    // Record into its VkCommandBuffer: cyveyl::interop::vulkanCommandBuffer(commandList).
    rhi::CommandList& commandList;
    rhi::QueueType queue = rhi::QueueType::Graphics;
    u32 frameSlot = 0u;

    struct TextureState {
        RgTextureHandle texture{};
        rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
    };
    // Every texture the pass declared, with the layout it is in for the whole pass.
    std::span<const TextureState> textures;

    [[nodiscard]] rhi::TextureLayout textureLayout(RgTextureHandle texture) const noexcept {
        for (const TextureState& t : textures) {
            if (t.texture.index == texture.index && t.texture.generation == texture.generation) {
                return t.layout;
            }
        }
        return rhi::TextureLayout::Undefined;
    }
};

class RenderGraph;

class PassBuilder {
public:
    PassBuilder(RenderGraph& graph, u32 passIndex) : graph_(graph), passIndex_(passIndex) {}

    void readTexture(RgTextureHandle texture, rhi::PipelineStage stage, rhi::AccessFlags access,
                     rhi::TextureLayout layout);
    // A pass that writes from a shader (AccessFlags::ShaderWrite) may also read what was there
    // before, here and in writeStorageTexture() and writeBuffer().
    void writeTexture(RgTextureHandle texture, rhi::PipelineStage stage, rhi::AccessFlags access,
                      rhi::TextureLayout layout);

    // High-level convenience helpers
    void readSampledTexture(RgTextureHandle texture,
                            rhi::PipelineStage stage = rhi::PipelineStage::FragmentShader);
    void writeStorageTexture(RgTextureHandle texture,
                             rhi::PipelineStage stage = rhi::PipelineStage::ComputeShader);
    void writeColorAttachment(RgTextureHandle texture);
    void readWriteColorAttachment(RgTextureHandle texture);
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

namespace detail {
struct TransientPoolState;
} // namespace detail

// Holds transient GPU resources allocated for an executed RenderGraph frame.
// Call release(device) once the submitted CommandList has finished executing on the GPU.
// When the resources come from a TransientResourcePool (`pool` non-null), release() hands them
// back to the pool (tagged with the current queue timelines) instead of destroying them.
struct TransientAllocationSet {
    std::vector<rhi::TextureHandle> textures;
    std::vector<rhi::BufferHandle> buffers;
    std::vector<rhi::MemoryBlockHandle> memoryBlocks;
    std::shared_ptr<detail::TransientPoolState> pool;

    void release(rhi::Device& device);
};

struct TransientPoolStats {
    u32 idleMemoryBlocks = 0u;
    u32 inUseMemoryBlocks = 0u;
    u32 pooledAliasedTextures = 0u;
    u32 idleBuffers = 0u;
    u32 inUseBuffers = 0u;
    u64 pooledMemoryBytes = 0ull;
    u64 blockHits = 0ull;
    u64 blockMisses = 0ull;
    u64 textureHits = 0ull;
    u64 textureMisses = 0ull;
    u64 bufferHits = 0ull;
    u64 bufferMisses = 0ull;
};

// Cross-frame cache of transient memory blocks, aliased textures and transient buffers.
// Owned by the application/renderer (a RenderGraph is usually rebuilt every frame) and bound with
// RenderGraph::setTransientResourcePool(). Entries are recycled only through
// TransientAllocationSet::release() and are reused only once every queue timeline value that was
// submitted before that release has completed, so a block can never be shared with a frame still
// in flight. Entries idle for more than `maxIdleFrames` graph executions are destroyed.
// Destroy the pool before the rhi::Device; sets released after the pool is gone are destroyed.
class TransientResourcePool {
public:
    explicit TransientResourcePool(rhi::Device& device, u32 maxIdleFrames = 8u);
    ~TransientResourcePool();

    TransientResourcePool(const TransientResourcePool&) = delete;
    TransientResourcePool& operator=(const TransientResourcePool&) = delete;
    TransientResourcePool(TransientResourcePool&&) = delete;
    TransientResourcePool& operator=(TransientResourcePool&&) = delete;

    // Destroys idle entries not used during the last `maxIdleFrames` executions (0 = all idle
    // entries whose GPU work has completed). In-flight entries are never touched.
    void trim(u32 maxIdleFrames = 0u);
    [[nodiscard]] TransientPoolStats stats() const;
    [[nodiscard]] rhi::Device& device() const noexcept {
        return *device_;
    }

private:
    friend class RenderGraph;
    rhi::Device* device_ = nullptr;
    std::shared_ptr<detail::TransientPoolState> state_;
};

struct ExecutionReceipt {
    TransientAllocationSet transients;
    u64 graphicsTimelineValue = 0ull;
    u64 computeTimelineValue = 0ull;
    u64 transferTimelineValue = 0ull;
    u32 submissionCount = 0u;
    u32 crossQueueSyncCount = 0u;
    u32 parallelRecordedBatches = 0u;

    [[nodiscard]] Status waitAll(rhi::Device& device) const {
        if (graphicsTimelineValue > 0ull) {
            Status st = device.waitTimeline(rhi::QueueType::Graphics, graphicsTimelineValue);
            if (!st.isOk()) return st;
        }
        if (computeTimelineValue > 0ull) {
            Status st = device.waitTimeline(rhi::QueueType::AsyncCompute, computeTimelineValue);
            if (!st.isOk()) return st;
        }
        if (transferTimelineValue > 0ull) {
            Status st = device.waitTimeline(rhi::QueueType::Transfer, transferTimelineValue);
            if (!st.isOk()) return st;
        }
        return Status::ok();
    }
};

class RenderGraph {
public:
    using SetupFn = std::function<void(PassBuilder&)>;
    using ExecuteFn = std::function<void(const RenderGraphContext&, rhi::CommandList&)>;
    using NativeExecuteFn = std::function<void(const NativePassContext&)>;

    void clear();

    [[nodiscard]] RgTextureHandle createTexture(std::string name, const rhi::TextureDesc& desc);
    [[nodiscard]] RgTextureHandle
    importTexture(std::string name, rhi::TextureHandle handle, const rhi::TextureDesc& desc,
                  rhi::TextureLayout initialLayout = rhi::TextureLayout::Undefined,
                  rhi::TextureLayout finalLayout = rhi::TextureLayout::Undefined);

    [[nodiscard]] RgBufferHandle createBuffer(std::string name, const rhi::BufferDesc& desc);
    // Imported resources: an initial stage of None means "unknown prior GPU access" (e.g. a
    // persistent resource written by the previous frame). The first access on each queue then
    // waits on AllCommands/MemoryWrite. Imported textures always use that conservative rule
    // (with `initialLayout` as the old layout of the first transition). An explicit initial stage
    // describes an access on the Graphics queue: a first access on AsyncCompute uses the
    // conservative rule too.
    [[nodiscard]] RgBufferHandle
    importBuffer(std::string name, rhi::BufferHandle handle, const rhi::BufferDesc& desc,
                 rhi::PipelineStage initialStage = rhi::PipelineStage::None,
                 rhi::AccessFlags initialAccess = rhi::AccessFlags::None);

    // Format given to createTexture() / importTexture() (Undefined for an invalid handle): lets a
    // pass choose the layout it reads a texture with (depth formats: DepthStencilReadOnly).
    [[nodiscard]] rhi::Format textureFormat(RgTextureHandle texture) const noexcept {
        return (texture.valid() && texture.index < textures_.size())
                   ? textures_[texture.index].desc.format
                   : rhi::Format::Undefined;
    }

    u32 addPass(std::string name, rhi::QueueType queue, const SetupFn& setup, ExecuteFn execute);

    // Cyngine: a pass that records with raw Vulkan (a library working in the host's command
    // buffer, e.g. CyNNL's record*()). Resources are declared in `setup` as for any pass: the
    // graph places the barriers before the pass, and takes each declared access (stage, access,
    // layout) as the state the pass leaves the resource in. The pass therefore
    //  - finds every declared texture in its declared layout and leaves it there;
    //  - synchronizes its own internal resources itself, not the declared ones;
    //  - may bind anything: what Cyveyl had bound is forgotten after the pass.
    // `queue` may be AsyncCompute. The context gives the frame-in-flight slot.
    u32 addNativePass(std::string name, rhi::QueueType queue, const SetupFn& setup,
                      NativeExecuteFn execute);

    // Frame-in-flight slot given to the passes (RenderGraphContext::frameSlot()); survives clear().
    void setFrameSlot(u32 slot) noexcept {
        frameSlot_ = slot;
    }
    [[nodiscard]] u32 frameSlot() const noexcept {
        return frameSlot_;
    }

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
    // timestamps on a single command list, and return transient resources to release after GPU completion.
    [[nodiscard]] Result<TransientAllocationSet>
    execute(rhi::Device& device, rhi::CommandList& cmd, GpuProfiler* profiler = nullptr) const;

    // Multi-queue execution with Timeline Semaphores: runs independent AsyncCompute passes
    // concurrently with Graphics passes on the dedicated hardware compute queue when available.
    // `externalWaits` are applied to EVERY submission of the graph (e.g. the previous frame's
    // graphics and compute timelines): a semaphore wait only covers the batch it is attached to.
    // Set `enableParallelRecording = true` to record submission batches concurrently on the
    // host's executor (see setRecordingExecutor) or, without one, on the library's own pool; each
    // batch uses its own VkCommandPool. Pass execute
    // callbacks must then be thread-safe with respect to each other. Profiling stays enabled:
    // timestamp scopes are reserved up front on the calling thread.
    // On an error, and when a pass callback throws (the exception is rethrown to the caller, also
    // from execute()), the transient resources are released and the profiler holds no scope of
    // the frame. After an exception from execute(), discard the command list: do not submit it.
    [[nodiscard]] Result<ExecutionReceipt>
    executeMultiQueue(rhi::Device& device, GpuProfiler* profiler = nullptr,
                      std::span<const rhi::TimelineWait> externalWaits = {},
                      bool enableParallelRecording = false) const;

    // Optional cross-frame transient resource cache (not owned; survives clear()). nullptr =
    // allocate and destroy transient memory every execution (previous behaviour).
    void setTransientResourcePool(TransientResourcePool* pool) noexcept {
        transientPool_ = pool;
    }
    [[nodiscard]] TransientResourcePool* transientResourcePool() const noexcept {
        return transientPool_;
    }

private:
    friend class PassBuilder;

    [[nodiscard]] Status materializeResources(rhi::Device& device, TransientAllocationSet& allocs,
                                              std::vector<rhi::TextureHandle>& liveTextures,
                                              std::vector<rhi::BufferHandle>& liveBuffers) const;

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
    TransientResourcePool* transientPool_ = nullptr;
    u32 frameSlot_ = 0u;
};

} // namespace cyveyl::graph
