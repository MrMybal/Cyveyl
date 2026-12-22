#include "debug/Trace.h"
namespace {
CYVEYL_TRACE_VALUE_DEFINE(kTraceGraphPasses, "Cyveyl.RenderGraph.passes", "passes", UInt64);
}
#include "cyveyl/graph/RenderGraph.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <queue>
#include <set>
#if !defined(CYVEYL_LIBRARY_THREADS)
#define CYVEYL_LIBRARY_THREADS 1
#endif
#if CYVEYL_LIBRARY_THREADS
#include <thread>
#endif
#include <unordered_map>
#include <unordered_set>

namespace cyveyl::graph {

namespace {
// Who records command batches in parallel: the host's executor, or nullptr for the library's own
// recording pool (standalone use).
std::atomic<IRecordingExecutor*> gRecordingExecutor{nullptr};
} // namespace

void setRecordingExecutor(IRecordingExecutor* executor) noexcept {
    gRecordingExecutor.store(executor, std::memory_order_release);
}

IRecordingExecutor* recordingExecutor() noexcept {
    return gRecordingExecutor.load(std::memory_order_acquire);
}

namespace {

constexpr usize kQueueCount = 3u;

[[nodiscard]] constexpr usize queueIndex(rhi::QueueType q) noexcept {
    return static_cast<usize>(q);
}

[[nodiscard]] constexpr u64 bitsOf(rhi::PipelineStage s) noexcept {
    return static_cast<u64>(s);
}

[[nodiscard]] constexpr u64 bitsOf(rhi::AccessFlags a) noexcept {
    return static_cast<u64>(a);
}

[[nodiscard]] constexpr bool stagesCover(rhi::PipelineStage have, rhi::PipelineStage need) noexcept {
    if ((bitsOf(have) & bitsOf(rhi::PipelineStage::AllCommands)) != 0ull) {
        return true;
    }
    return (bitsOf(need) & ~bitsOf(have)) == 0ull;
}

[[nodiscard]] constexpr bool accessCovers(rhi::AccessFlags have, rhi::AccessFlags need) noexcept {
    return (bitsOf(need) & ~bitsOf(have)) == 0ull;
}

constexpr rhi::AccessFlags kWriteAccessMask =
    rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ColorAttachmentWrite |
    rhi::AccessFlags::DepthStencilWrite | rhi::AccessFlags::TransferWrite |
    rhi::AccessFlags::HostWrite | rhi::AccessFlags::MemoryWrite |
    rhi::AccessFlags::AccelerationStructureWrite;

[[nodiscard]] rhi::AccessFlags writeBitsOf(rhi::AccessFlags a) noexcept {
    const rhi::AccessFlags w = a & kWriteAccessMask;
    return (w == rhi::AccessFlags::None) ? a : w;
}

[[nodiscard]] rhi::PipelineStage srcStageOrTop(rhi::PipelineStage s) noexcept {
    return (s == rhi::PipelineStage::None) ? rhi::PipelineStage::TopOfPipe : s;
}

u64 estimateTextureBytes(const rhi::TextureDesc& desc) {
    const u64 bpp = std::max<u64>(1ull, rhi::formatBytesPerPixel(desc.format));
    const u64 w = std::max<u64>(1ull, desc.extent.width);
    const u64 h = std::max<u64>(1ull, desc.extent.height);
    const u64 d = std::max<u64>(1ull, desc.extent.depth);
    const u64 layers = std::max<u64>(1ull, desc.arrayLayers);
    u64 total = w * h * d * bpp * layers;
    if (desc.mipLevels > 1u) {
        total = (total * 4ull) / 3ull;
    }
    return alignUp(total, 65536ull);
}

bool rangesOverlap(u64 aBegin, u64 aEnd, u64 bBegin, u64 bEnd) noexcept {
    return aBegin < bEnd && bBegin < aEnd;
}

bool lifetimesOverlap(u32 aFirst, u32 aLast, u32 bFirst, u32 bLast) noexcept {
    return aFirst <= bLast && bFirst <= aLast;
}

bool isGraphicsOnlyLayout(rhi::TextureLayout l) noexcept {
    return l == rhi::TextureLayout::ColorAttachment ||
           l == rhi::TextureLayout::DepthStencilAttachment;
}

// Per-resource, per-queue synchronization state. Tracks the last write (or layout transition /
// unknown prior access), which reader stages it has already been made visible to, and every
// reader stage since that write (for WAR).
struct SyncState {
    rhi::PipelineStage writeStages = rhi::PipelineStage::None;
    rhi::AccessFlags writeAccess = rhi::AccessFlags::None;
    rhi::PipelineStage visibleStages = rhi::PipelineStage::None;
    rhi::AccessFlags visibleAccess = rhi::AccessFlags::None;
    rhi::PipelineStage readStages = rhi::PipelineStage::None;
    bool hasWrite = false;
    // Imported resource with unknown prior GPU access: dependency is merged into a single
    // per-pass global memory barrier (AllCommands / MemoryWrite).
    bool unknownPrior = false;

    static SyncState unknown() noexcept {
        SyncState s{};
        s.hasWrite = true;
        s.writeStages = rhi::PipelineStage::AllCommands;
        s.writeAccess = rhi::AccessFlags::MemoryWrite;
        s.unknownPrior = true;
        return s;
    }
};

struct SyncDep {
    bool needed = false;
    bool fromUnknownPrior = false;
    rhi::PipelineStage srcStage = rhi::PipelineStage::None;
    rhi::AccessFlags srcAccess = rhi::AccessFlags::None;
};

// Records an access (stage/access) on `s` and returns the dependency it requires.
// `writeLike` = real write or layout transition (both are writes for hazard purposes).
SyncDep recordAccess(SyncState& s, rhi::PipelineStage stage, rhi::AccessFlags access,
                     bool isWrite, bool layoutTransition) {
    SyncDep d{};
    d.fromUnknownPrior = s.unknownPrior;
    if (isWrite || layoutTransition) {
        // WAW + WAR: wait on the last write and on every reader since that write.
        rhi::PipelineStage src = s.readStages;
        if (s.hasWrite) {
            src = src | s.writeStages;
            d.srcAccess = s.writeAccess;
        }
        d.srcStage = src;
        d.needed = (src != rhi::PipelineStage::None) || layoutTransition;
        if (isWrite) {
            s.hasWrite = true;
            s.writeStages = stage;
            s.writeAccess = writeBitsOf(access);
            s.visibleStages = rhi::PipelineStage::None;
            s.visibleAccess = rhi::AccessFlags::None;
            s.readStages = rhi::PipelineStage::None;
        } else {
            // Read with layout transition: the transition is a write that is only ordered before
            // `stage`; later readers at other stages must chain through `stage`.
            s.hasWrite = true;
            s.writeStages = stage;
            s.writeAccess = rhi::AccessFlags::None;
            s.visibleStages = stage;
            s.visibleAccess = access;
            s.readStages = stage;
        }
    } else {
        // RAW: emit only if the last write has not yet been made visible to this stage/access.
        if (s.hasWrite &&
            !(stagesCover(s.visibleStages, stage) && accessCovers(s.visibleAccess, access))) {
            d.needed = true;
            d.srcStage = s.writeStages;
            d.srcAccess = s.writeAccess;
            s.visibleStages = s.visibleStages | stage;
            s.visibleAccess = s.visibleAccess | access;
        }
        s.readStages = s.readStages | stage;
    }
    s.unknownPrior = false;
    return d;
}

// Accumulates the per-pass global memory barrier (unknown prior access, explicit dependencies).
struct PassMemoryBarrier {
    bool active = false;
    rhi::MemoryBarrierDesc desc{};

    void add(rhi::PipelineStage srcStage, rhi::AccessFlags srcAccess, rhi::PipelineStage dstStage,
             rhi::AccessFlags dstAccess) {
        if (!active) {
            active = true;
            desc = rhi::MemoryBarrierDesc{};
        }
        desc.srcStage = desc.srcStage | srcStage;
        desc.srcAccess = desc.srcAccess | srcAccess;
        desc.dstStage = desc.dstStage | dstStage;
        desc.dstAccess = desc.dstAccess | dstAccess;
    }

    void flushInto(rhi::BarrierBatch& batch) {
        if (active) {
            desc.srcStage = srcStageOrTop(desc.srcStage);
            if (desc.dstStage == rhi::PipelineStage::None) {
                desc.dstStage = rhi::PipelineStage::AllCommands;
            }
            batch.memoryBarriers.insert(batch.memoryBarriers.begin(), desc);
            active = false;
        }
    }
};

bool sameTextureDesc(const rhi::TextureDesc& a, const rhi::TextureDesc& b) noexcept {
    return a.extent.width == b.extent.width && a.extent.height == b.extent.height &&
           a.extent.depth == b.extent.depth && a.mipLevels == b.mipLevels &&
           a.arrayLayers == b.arrayLayers && a.format == b.format &&
           a.dimension == b.dimension && a.usage == b.usage &&
           a.registerBindless == b.registerBindless && a.sampleCount == b.sampleCount;
}

bool sameBufferDesc(const rhi::BufferDesc& a, const rhi::BufferDesc& b) noexcept {
    return a.size == b.size && a.usage == b.usage && a.memory == b.memory &&
           a.registerBindless == b.registerBindless;
}

template <typename Tag>
[[nodiscard]] u64 handleKey(Handle<Tag> h) noexcept {
    return (static_cast<u64>(h.generation) << 32u) | static_cast<u64>(h.index);
}

// ---------------------------------------------------------------------------------------------
// Persistent worker pool for parallel command recording when the host gives no executor
// (standalone use; created on first use only). Intentionally leaked so no thread is joined during
// static destruction. With setRecordingExecutor() the library never creates it.
// ---------------------------------------------------------------------------------------------
#if CYVEYL_LIBRARY_THREADS // OFF: no pool; without the host's executor, the calling thread records
class RecordingWorkerPool {
public:
    static RecordingWorkerPool& instance() {
        static RecordingWorkerPool* pool = new RecordingWorkerPool();
        return *pool;
    }

    [[nodiscard]] u32 workerCount() const noexcept {
        return static_cast<u32>(threads_.size());
    }

    // Runs fn(i) for every i in [0, count) on the worker threads and the calling thread, and
    // blocks until all invocations returned. The first exception thrown is rethrown here.
    void parallelFor(u32 count, const std::function<void(u32)>& fn) {
        if (count == 0u) {
            return;
        }
        auto job = std::make_shared<Job>();
        job->fn = &fn;
        job->count = count;
        const u32 helpers = std::min<u32>(count - 1u, workerCount());
        if (helpers > 0u) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (u32 i = 0u; i < helpers; ++i) {
                    queue_.push_back(job);
                }
            }
            if (helpers == 1u) {
                cv_.notify_one();
            } else {
                cv_.notify_all();
            }
        }
        runJob(*job);
        {
            std::unique_lock<std::mutex> lock(job->doneMutex);
            job->doneCv.wait(lock, [&] { return job->done.load() == job->count; });
        }
        if (job->error) {
            std::rethrow_exception(job->error);
        }
    }

private:
    struct Job {
        const std::function<void(u32)>* fn = nullptr;
        u32 count = 0u;
        std::atomic<u32> next{0u};
        std::atomic<u32> done{0u};
        std::mutex doneMutex;
        std::condition_variable doneCv;
        std::mutex errorMutex;
        std::exception_ptr error;
    };

    RecordingWorkerPool() {
        const u32 hw = std::max(1u, std::thread::hardware_concurrency());
        const u32 n = std::clamp(hw > 1u ? hw - 1u : 1u, 1u, 8u);
        threads_.reserve(n);
        for (u32 i = 0u; i < n; ++i) {
            threads_.emplace_back([this] { workerLoop(); });
        }
    }

    static void runJob(Job& job) {
        for (;;) {
            const u32 i = job.next.fetch_add(1u);
            if (i >= job.count) {
                return;
            }
            try {
                (*job.fn)(i);
            } catch (...) {
                std::lock_guard<std::mutex> lock(job.errorMutex);
                if (!job.error) {
                    job.error = std::current_exception();
                }
            }
            if (job.done.fetch_add(1u) + 1u == job.count) {
                std::lock_guard<std::mutex> lock(job.doneMutex);
                job.doneCv.notify_all();
            }
        }
    }

    void workerLoop() {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [&] { return !queue_.empty(); });
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            runJob(*job);
        }
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> queue_;
    std::vector<std::thread> threads_;
};
#endif

// Runs fn(i) for every i in [0, count) on the host's executor and returns when all returned. The
// first exception thrown by fn is rethrown here, on the calling thread.
void recordInParallel(IRecordingExecutor& executor, u32 count, const std::function<void(u32)>& fn) {
    std::mutex errorMutex;
    std::exception_ptr error;
    const std::function<void(u32)> guarded = [&](u32 i) {
        try {
            fn(i);
        } catch (...) {
            std::lock_guard<std::mutex> lock(errorMutex);
            if (!error) {
                error = std::current_exception();
            }
        }
    };
    executor.parallelFor(count, guarded);
    if (error) {
        std::rethrow_exception(error);
    }
}

} // namespace

// -------------------------------------------------------------------------------------------------
// Transient resource pool
// -------------------------------------------------------------------------------------------------
namespace detail {

struct TransientPoolState {
    using Fence = std::array<u64, kQueueCount>;

    struct PooledTexture {
        rhi::TextureDesc desc{};
        u64 offset = 0ull;
        rhi::TextureHandle handle{};
        u64 lastUsedEpoch = 0ull;
    };
    struct PooledBlock {
        rhi::MemoryBlockHandle handle{};
        u64 size = 0ull;
        u32 memoryTypeBits = 0u;
        std::vector<PooledTexture> textures;
        Fence fence{};
        u64 lastUsedEpoch = 0ull;
    };
    struct PooledBuffer {
        rhi::BufferHandle handle{};
        rhi::BufferDesc desc{};
        Fence fence{};
        u64 lastUsedEpoch = 0ull;
    };

    mutable std::mutex mutex;
    rhi::Device* device = nullptr; // nullptr once the owning TransientResourcePool is destroyed
    u32 maxIdleEpochs = 8u;
    u64 epoch = 0ull;
    std::vector<PooledBlock> freeBlocks;
    std::unordered_map<u64, PooledBlock> inUseBlocks;
    std::vector<PooledBuffer> freeBuffers;
    std::unordered_map<u64, PooledBuffer> inUseBuffers;
    TransientPoolStats counters{};

    [[nodiscard]] bool fenceComplete(const Fence& f) const {
        for (usize q = 0; q < kQueueCount; ++q) {
            if (f[q] != 0ull && !device->isTimelineComplete(static_cast<rhi::QueueType>(q), f[q])) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] Fence currentFence() const {
        Fence f{};
        for (usize q = 0; q < kQueueCount; ++q) {
            f[q] = device->queueTimelineValue(static_cast<rhi::QueueType>(q));
        }
        return f;
    }

    static void destroyBlock(rhi::Device& dev, PooledBlock& blk) {
        for (auto& t : blk.textures) {
            dev.destroyTexture(t.handle);
        }
        blk.textures.clear();
        dev.freeTransientMemoryBlock(blk.handle);
    }

    // Destroys idle entries older than `maxIdle` epochs whose GPU work is complete (lock held).
    void trimLocked(u32 maxIdle) {
        for (usize i = 0; i < freeBlocks.size();) {
            auto& blk = freeBlocks[i];
            if (!fenceComplete(blk.fence)) {
                ++i;
                continue;
            }
            if (blk.lastUsedEpoch + maxIdle < epoch || maxIdle == 0u) {
                destroyBlock(*device, blk);
                freeBlocks.erase(freeBlocks.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
            // Drop aliased textures of this block that were not used recently.
            for (usize t = 0; t < blk.textures.size();) {
                if (blk.textures[t].lastUsedEpoch + maxIdle < epoch) {
                    device->destroyTexture(blk.textures[t].handle);
                    blk.textures.erase(blk.textures.begin() + static_cast<std::ptrdiff_t>(t));
                } else {
                    ++t;
                }
            }
            ++i;
        }
        for (usize i = 0; i < freeBuffers.size();) {
            auto& b = freeBuffers[i];
            if (fenceComplete(b.fence) && (b.lastUsedEpoch + maxIdle < epoch || maxIdle == 0u)) {
                device->destroyBuffer(b.handle);
                freeBuffers.erase(freeBuffers.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }

    Result<rhi::MemoryBlockHandle> acquireBlock(const AliasingBlockPlan& plan, std::string name) {
        // Smallest idle, GPU-complete block that fits (<= 25 % waste) with compatible memory types.
        usize best = freeBlocks.size();
        for (usize i = 0; i < freeBlocks.size(); ++i) {
            const auto& blk = freeBlocks[i];
            if (blk.size < plan.sizeBytes || blk.size > plan.sizeBytes + plan.sizeBytes / 4ull) {
                continue;
            }
            if ((blk.memoryTypeBits & ~plan.memoryTypeBits) != 0u) {
                continue;
            }
            if (best != freeBlocks.size() && freeBlocks[best].size <= blk.size) {
                continue;
            }
            if (!fenceComplete(blk.fence)) {
                continue;
            }
            best = i;
        }
        if (best != freeBlocks.size()) {
            PooledBlock blk = std::move(freeBlocks[best]);
            freeBlocks.erase(freeBlocks.begin() + static_cast<std::ptrdiff_t>(best));
            blk.lastUsedEpoch = epoch;
            blk.fence = Fence{};
            const rhi::MemoryBlockHandle h = blk.handle;
            inUseBlocks.emplace(handleKey(h), std::move(blk));
            ++counters.blockHits;
            return h;
        }

        rhi::TransientMemoryBlockDesc desc{};
        desc.size = plan.sizeBytes;
        desc.alignment = plan.alignmentBytes;
        desc.memoryTypeBits = plan.memoryTypeBits;
        desc.debugName = std::move(name);
        auto res = device->allocateTransientMemoryBlock(desc);
        if (!res) {
            return res.status();
        }
        PooledBlock blk{};
        blk.handle = res.value();
        blk.size = plan.sizeBytes;
        blk.memoryTypeBits = (plan.memoryTypeBits != 0u) ? plan.memoryTypeBits : ~0u;
        blk.lastUsedEpoch = epoch;
        inUseBlocks.emplace(handleKey(blk.handle), std::move(blk));
        ++counters.blockMisses;
        return res.value();
    }

    Result<rhi::TextureHandle> acquireAliasedTexture(rhi::MemoryBlockHandle block,
                                                     const rhi::TextureDesc& desc, u64 offset) {
        auto it = inUseBlocks.find(handleKey(block));
        if (it == inUseBlocks.end()) {
            return Result<rhi::TextureHandle>::error(StatusCode::NotFound,
                                                     "Transient pool block not in use");
        }
        auto& blk = it->second;
        for (auto& t : blk.textures) {
            // A texture is handed out at most once per execution (lastUsedEpoch == epoch).
            if (t.offset == offset && t.lastUsedEpoch != epoch && sameTextureDesc(t.desc, desc)) {
                t.lastUsedEpoch = epoch;
                ++counters.textureHits;
                return t.handle;
            }
        }
        auto res = device->createAliasedTexture(desc, block, offset);
        if (!res) {
            return res.status();
        }
        PooledTexture pt{};
        pt.desc = desc;
        pt.offset = offset;
        pt.handle = res.value();
        pt.lastUsedEpoch = epoch;
        blk.textures.push_back(std::move(pt));
        ++counters.textureMisses;
        return res.value();
    }

    Result<rhi::BufferHandle> acquireBuffer(const rhi::BufferDesc& desc) {
        for (usize i = 0; i < freeBuffers.size(); ++i) {
            if (sameBufferDesc(freeBuffers[i].desc, desc) && fenceComplete(freeBuffers[i].fence)) {
                PooledBuffer b = std::move(freeBuffers[i]);
                freeBuffers.erase(freeBuffers.begin() + static_cast<std::ptrdiff_t>(i));
                b.lastUsedEpoch = epoch;
                b.fence = Fence{};
                const rhi::BufferHandle h = b.handle;
                inUseBuffers.emplace(handleKey(h), std::move(b));
                ++counters.bufferHits;
                return h;
            }
        }
        auto res = device->createBuffer(desc);
        if (!res) {
            return res.status();
        }
        PooledBuffer b{};
        b.handle = res.value();
        b.desc = desc;
        b.lastUsedEpoch = epoch;
        inUseBuffers.emplace(handleKey(b.handle), std::move(b));
        ++counters.bufferMisses;
        return res.value();
    }

    [[nodiscard]] static bool fenceTagged(const Fence& f) noexcept {
        return f[0] != 0ull || f[1] != 0ull || f[2] != 0ull;
    }

    // Tags the in-use entries of `set` with the exact timeline values of the submissions that use
    // them (executeMultiQueue). Untagged entries fall back to "everything submitted before
    // release()" at recycle time (execute(): the caller submits the command list itself).
    void tagFence(const TransientAllocationSet& set, const Fence& fence) {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto mb : set.memoryBlocks) {
            auto it = inUseBlocks.find(handleKey(mb));
            if (it != inUseBlocks.end()) {
                it->second.fence = fence;
            }
        }
        for (const auto bh : set.buffers) {
            auto it = inUseBuffers.find(handleKey(bh));
            if (it != inUseBuffers.end()) {
                it->second.fence = fence;
            }
        }
    }

    void recycle(rhi::Device& callerDevice, TransientAllocationSet& set) {
        std::lock_guard<std::mutex> lock(mutex);
        rhi::Device* dev = device;
        const Fence fallback = (dev != nullptr) ? currentFence() : Fence{};
        for (const auto mb : set.memoryBlocks) {
            auto it = inUseBlocks.find(handleKey(mb));
            if (it == inUseBlocks.end()) {
                continue;
            }
            PooledBlock blk = std::move(it->second);
            inUseBlocks.erase(it);
            if (dev == nullptr) {
                destroyBlock(callerDevice, blk);
            } else {
                if (!fenceTagged(blk.fence)) {
                    blk.fence = fallback;
                }
                freeBlocks.push_back(std::move(blk));
            }
        }
        for (const auto bh : set.buffers) {
            auto it = inUseBuffers.find(handleKey(bh));
            if (it == inUseBuffers.end()) {
                continue;
            }
            PooledBuffer b = std::move(it->second);
            inUseBuffers.erase(it);
            if (dev == nullptr) {
                callerDevice.destroyBuffer(b.handle);
            } else {
                if (!fenceTagged(b.fence)) {
                    b.fence = fallback;
                }
                freeBuffers.push_back(std::move(b));
            }
        }
        set.memoryBlocks.clear();
        set.textures.clear();
        set.buffers.clear();
    }
};

} // namespace detail

TransientResourcePool::TransientResourcePool(rhi::Device& device, u32 maxIdleFrames)
    : device_(&device), state_(std::make_shared<detail::TransientPoolState>()) {
    state_->device = &device;
    state_->maxIdleEpochs = std::max(1u, maxIdleFrames);
}

TransientResourcePool::~TransientResourcePool() {
    if (!state_) {
        return;
    }
    std::lock_guard<std::mutex> lock(state_->mutex);
    rhi::Device& dev = *state_->device;
    // Idle entries were released after their frame completed; wait defensively on their fences
    // (cheap: normally already signaled) before destroying the memory immediately.
    auto waitFence = [&](const detail::TransientPoolState::Fence& f) {
        for (usize q = 0; q < kQueueCount; ++q) {
            if (f[q] != 0ull) {
                (void)dev.waitTimeline(static_cast<rhi::QueueType>(q), f[q]);
            }
        }
    };
    for (auto& blk : state_->freeBlocks) {
        if (!dev.isDeviceLost()) {
            waitFence(blk.fence);
        }
        detail::TransientPoolState::destroyBlock(dev, blk);
    }
    state_->freeBlocks.clear();
    for (auto& b : state_->freeBuffers) {
        if (!dev.isDeviceLost()) {
            waitFence(b.fence);
        }
        dev.destroyBuffer(b.handle);
    }
    state_->freeBuffers.clear();
    // In-use entries stay owned by their TransientAllocationSet; its release() destroys them.
    state_->device = nullptr;
}

void TransientResourcePool::trim(u32 maxIdleFrames) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->device != nullptr) {
        state_->trimLocked(maxIdleFrames);
    }
}

TransientPoolStats TransientResourcePool::stats() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    TransientPoolStats s = state_->counters;
    s.idleMemoryBlocks = static_cast<u32>(state_->freeBlocks.size());
    s.inUseMemoryBlocks = static_cast<u32>(state_->inUseBlocks.size());
    s.idleBuffers = static_cast<u32>(state_->freeBuffers.size());
    s.inUseBuffers = static_cast<u32>(state_->inUseBuffers.size());
    s.pooledAliasedTextures = 0u;
    s.pooledMemoryBytes = 0ull;
    for (const auto& b : state_->freeBlocks) {
        s.pooledAliasedTextures += static_cast<u32>(b.textures.size());
        s.pooledMemoryBytes += b.size;
    }
    for (const auto& [key, b] : state_->inUseBlocks) {
        (void)key;
        s.pooledAliasedTextures += static_cast<u32>(b.textures.size());
        s.pooledMemoryBytes += b.size;
    }
    return s;
}

void TransientAllocationSet::release(rhi::Device& device) {
    if (pool) {
        pool->recycle(device, *this);
        pool.reset();
        return;
    }
    for (const auto t : textures) {
        device.destroyTexture(t);
    }
    textures.clear();
    for (const auto b : buffers) {
        device.destroyBuffer(b);
    }
    buffers.clear();
    for (const auto mb : memoryBlocks) {
        device.freeTransientMemoryBlock(mb);
    }
    memoryBlocks.clear();
}

// -------------------------------------------------------------------------------------------------
// PassBuilder
// -------------------------------------------------------------------------------------------------
void PassBuilder::readTexture(RgTextureHandle texture, rhi::PipelineStage stage,
                              rhi::AccessFlags access, rhi::TextureLayout layout) {
    graph_.passes_[passIndex_].textureAccesses.push_back(
        RenderGraph::TextureAccess{texture, stage, access, layout, false});
}

// A shader that writes a resource may read it as well: an image blended with its history, a counter
// it increments. Declared as a write alone, the barrier before it left what it reads unseen. Asking
// for the reads too costs nothing: same stages, same wait.
static rhi::AccessFlags withShaderReads(rhi::AccessFlags access) noexcept {
    return rhi::hasAnyFlag(access, rhi::AccessFlags::ShaderWrite)
               ? access | rhi::AccessFlags::ShaderRead
               : access;
}

void PassBuilder::writeTexture(RgTextureHandle texture, rhi::PipelineStage stage,
                               rhi::AccessFlags access, rhi::TextureLayout layout) {
    graph_.passes_[passIndex_].textureAccesses.push_back(
        RenderGraph::TextureAccess{texture, stage, withShaderReads(access), layout, true});
}

void PassBuilder::readSampledTexture(RgTextureHandle texture, rhi::PipelineStage stage) {
    readTexture(texture, stage, rhi::AccessFlags::ShaderRead, rhi::TextureLayout::ShaderReadOnly);
}

void PassBuilder::writeStorageTexture(RgTextureHandle texture, rhi::PipelineStage stage) {
    writeTexture(texture, stage, rhi::AccessFlags::ShaderWrite, rhi::TextureLayout::General);
}

void PassBuilder::writeColorAttachment(RgTextureHandle texture) {
    writeTexture(texture, rhi::PipelineStage::ColorAttachmentOutput,
                 rhi::AccessFlags::ColorAttachmentWrite, rhi::TextureLayout::ColorAttachment);
}

void PassBuilder::readWriteColorAttachment(RgTextureHandle texture) {
    writeTexture(texture, rhi::PipelineStage::ColorAttachmentOutput,
                 rhi::AccessFlags::ColorAttachmentRead | rhi::AccessFlags::ColorAttachmentWrite,
                 rhi::TextureLayout::ColorAttachment);
}

void PassBuilder::writeDepthAttachment(RgTextureHandle texture) {
    writeTexture(texture,
                 rhi::PipelineStage::EarlyFragmentTests | rhi::PipelineStage::LateFragmentTests,
                 rhi::AccessFlags::DepthStencilWrite | rhi::AccessFlags::DepthStencilRead,
                 rhi::TextureLayout::DepthStencilAttachment);
}

void PassBuilder::readTransferTexture(RgTextureHandle texture) {
    readTexture(texture, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead,
                rhi::TextureLayout::TransferSrc);
}

void PassBuilder::writeTransferTexture(RgTextureHandle texture) {
    writeTexture(texture, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
                 rhi::TextureLayout::TransferDst);
}

void PassBuilder::readBuffer(RgBufferHandle buffer, rhi::PipelineStage stage,
                             rhi::AccessFlags access) {
    graph_.passes_[passIndex_].bufferAccesses.push_back(
        RenderGraph::BufferAccess{buffer, stage, access, false});
}

void PassBuilder::writeBuffer(RgBufferHandle buffer, rhi::PipelineStage stage,
                              rhi::AccessFlags access) {
    graph_.passes_[passIndex_].bufferAccesses.push_back(
        RenderGraph::BufferAccess{buffer, stage, withShaderReads(access), true});
}

void PassBuilder::dependsOn(u32 producerPassIndex) {
    graph_.passes_[passIndex_].explicitDeps.push_back(producerPassIndex);
}

void PassBuilder::setSideEffect(bool enabled) {
    graph_.passes_[passIndex_].sideEffect = enabled;
}

// -------------------------------------------------------------------------------------------------
// RenderGraph declaration
// -------------------------------------------------------------------------------------------------
void RenderGraph::clear() {
    textures_.clear();
    buffers_.clear();
    passes_.clear();
    compiled_ = false;
    report_ = CompiledGraphReport{};
    texturePlacementIndex_.clear();
    bufferUsed_.clear();
}

RgTextureHandle RenderGraph::createTexture(std::string name, const rhi::TextureDesc& desc) {
    compiled_ = false;
    const u32 idx = static_cast<u32>(textures_.size());
    TextureNode node{};
    node.name = std::move(name);
    node.desc = desc;
    if (node.desc.debugName.empty()) {
        node.desc.debugName = node.name;
    }
    node.imported = false;
    textures_.push_back(std::move(node));
    return RgTextureHandle{idx, 1u};
}

RgTextureHandle RenderGraph::importTexture(std::string name, rhi::TextureHandle handle,
                                           const rhi::TextureDesc& desc,
                                           rhi::TextureLayout initialLayout,
                                           rhi::TextureLayout finalLayout) {
    compiled_ = false;
    const u32 idx = static_cast<u32>(textures_.size());
    TextureNode node{};
    node.name = std::move(name);
    node.desc = desc;
    node.imported = true;
    node.externalHandle = handle;
    node.initialLayout = initialLayout;
    node.finalLayout = finalLayout;
    textures_.push_back(std::move(node));
    return RgTextureHandle{idx, 1u};
}

RgBufferHandle RenderGraph::createBuffer(std::string name, const rhi::BufferDesc& desc) {
    compiled_ = false;
    const u32 idx = static_cast<u32>(buffers_.size());
    BufferNode node{};
    node.name = std::move(name);
    node.desc = desc;
    if (node.desc.debugName.empty()) {
        node.desc.debugName = node.name;
    }
    node.imported = false;
    buffers_.push_back(std::move(node));
    return RgBufferHandle{idx, 1u};
}

RgBufferHandle RenderGraph::importBuffer(std::string name, rhi::BufferHandle handle,
                                         const rhi::BufferDesc& desc,
                                         rhi::PipelineStage initialStage,
                                         rhi::AccessFlags initialAccess) {
    compiled_ = false;
    const u32 idx = static_cast<u32>(buffers_.size());
    BufferNode node{};
    node.name = std::move(name);
    node.desc = desc;
    node.imported = true;
    node.externalHandle = handle;
    node.initialStage = initialStage;
    node.initialAccess = initialAccess;
    buffers_.push_back(std::move(node));
    return RgBufferHandle{idx, 1u};
}

u32 RenderGraph::addPass(std::string name, rhi::QueueType queue, const SetupFn& setup,
                         ExecuteFn execute) {
    compiled_ = false;
    const u32 idx = static_cast<u32>(passes_.size());
    PassNode node{};
    node.name = std::move(name);
    node.queue = queue;
    node.execute = std::move(execute);
    passes_.push_back(std::move(node));
    if (setup) {
        PassBuilder builder(*this, idx);
        setup(builder);
    }
    return idx;
}

u32 RenderGraph::addNativePass(std::string name, rhi::QueueType queue, const SetupFn& setup,
                               NativeExecuteFn execute) {
    // The declared layouts are known once `setup` ran: the callback reads them from this list.
    auto textures = std::make_shared<std::vector<NativePassContext::TextureState>>();
    const u32 idx = addPass(
        std::move(name), queue, setup,
        [textures, queue, fn = std::move(execute)](const RenderGraphContext& ctx,
                                                   rhi::CommandList& cmd) {
            if (fn) {
                NativePassContext native{ctx, cmd, queue, ctx.frameSlot(),
                                         std::span<const NativePassContext::TextureState>(
                                             textures->data(), textures->size())};
                fn(native);
            }
            cmd.invalidateBoundState();
        });
    for (const TextureAccess& a : passes_[idx].textureAccesses) {
        textures->push_back({a.handle, a.layout});
    }
    return idx;
}

// -------------------------------------------------------------------------------------------------
// Compilation
// -------------------------------------------------------------------------------------------------
Status RenderGraph::compile(const rhi::Device* device) {
    CYVEYL_TRACE_SCOPE("Cyveyl.RenderGraph.compile");
    compiled_ = false;
    report_ = CompiledGraphReport{};
    const u32 passCount = static_cast<u32>(passes_.size());
    const u32 texCount = static_cast<u32>(textures_.size());
    const u32 bufCount = static_cast<u32>(buffers_.size());

    texturePlacementIndex_.assign(texCount, kInvalidIndex);
    bufferUsed_.assign(bufCount, false);

    if (passCount == 0u) {
        compiled_ = true;
        return Status::ok();
    }

    // 0. Validate handles and coalesce the accesses of each pass per resource, so a pass never
    //    produces two conflicting barriers for the same resource.
    std::vector<std::vector<TextureAccess>> passTex(passCount);
    std::vector<std::vector<BufferAccess>> passBuf(passCount);
    for (u32 p = 0u; p < passCount; ++p) {
        for (const auto& ta : passes_[p].textureAccesses) {
            if (!ta.handle.valid() || ta.handle.index >= texCount) {
                return Status::error(StatusCode::OutOfBounds, "Invalid RgTextureHandle in pass");
            }
            auto it = std::find_if(passTex[p].begin(), passTex[p].end(), [&](const auto& m) {
                return m.handle.index == ta.handle.index;
            });
            if (it == passTex[p].end()) {
                passTex[p].push_back(ta);
            } else {
                it->stage = it->stage | ta.stage;
                it->access = it->access | ta.access;
                if (ta.isWrite || !it->isWrite) {
                    it->layout = ta.layout; // a write's layout wins over a read's
                }
                it->isWrite = it->isWrite || ta.isWrite;
            }
        }
        for (const auto& ba : passes_[p].bufferAccesses) {
            if (!ba.handle.valid() || ba.handle.index >= bufCount) {
                return Status::error(StatusCode::OutOfBounds, "Invalid RgBufferHandle in pass");
            }
            auto it = std::find_if(passBuf[p].begin(), passBuf[p].end(), [&](const auto& m) {
                return m.handle.index == ba.handle.index;
            });
            if (it == passBuf[p].end()) {
                passBuf[p].push_back(ba);
            } else {
                it->stage = it->stage | ba.stage;
                it->access = it->access | ba.access;
                it->isWrite = it->isWrite || ba.isWrite;
            }
        }
    }

    // 1. Build dependency DAG edges: u -> v means pass u must execute before pass v.
    // Filled by buildDag(): first over every pass, then again over the passes kept by culling.
    std::vector<std::vector<u32>> adj;
    std::vector<std::vector<u32>> revAdj;
    std::vector<u32> inDegree;
    std::vector<std::unordered_set<u32>> edgeSet;

    auto addEdge = [&](u32 from, u32 to) -> Status {
        if (from >= passCount || to >= passCount) {
            return Status::error(StatusCode::OutOfBounds, "Pass dependency index out of bounds");
        }
        if (from == to) {
            return Status::error(StatusCode::GraphCycle,
                                 "Self-dependency cycle in pass: " + passes_[from].name);
        }
        if (edgeSet[from].insert(to).second) {
            adj[from].push_back(to);
            revAdj[to].push_back(from);
            ++inDegree[to];
        }
        return Status::ok();
    };

    // Builds the ordering DAG over every pass (`only` == nullptr) or over the passes of `only`.
    // Track last writer and readers-since-last-writer for each resource. A texture access whose
    // layout differs from the current one is a layout transition, i.e. a write: it gets WAR
    // edges from every reader of the old layout (even on other queues) and later accesses get
    // RAW/WAW edges from it.
    auto buildDag = [&](const std::vector<bool>* only) -> Status {
        adj.assign(passCount, std::vector<u32>{});
        revAdj.assign(passCount, std::vector<u32>{});
        inDegree.assign(passCount, 0u);
        edgeSet.assign(passCount, std::unordered_set<u32>{});

        std::vector<u32> texLastWriter(texCount, kInvalidIndex);
        std::vector<std::vector<u32>> texReadersSinceWrite(texCount);
        std::vector<rhi::TextureLayout> texDeclLayout(texCount, rhi::TextureLayout::Undefined);
        for (u32 tid = 0u; tid < texCount; ++tid) {
            if (textures_[tid].imported) {
                texDeclLayout[tid] = textures_[tid].initialLayout;
            }
        }
        std::vector<u32> bufLastWriter(bufCount, kInvalidIndex);
        std::vector<std::vector<u32>> bufReadersSinceWrite(bufCount);

        auto addWriteEdges = [&](u32 p, u32& lastWriter, std::vector<u32>& readers) -> Status {
            if (lastWriter != kInvalidIndex && lastWriter != p) {
                Status st = addEdge(lastWriter, p); // WAW
                if (!st.isOk()) {
                    return st;
                }
            }
            for (const u32 r : readers) {
                if (r != p) {
                    Status st = addEdge(r, p); // WAR
                    if (!st.isOk()) {
                        return st;
                    }
                }
            }
            lastWriter = p;
            readers.clear();
            return Status::ok();
        };
        auto addReadEdges = [&](u32 p, u32 lastWriter, std::vector<u32>& readers) -> Status {
            if (lastWriter != kInvalidIndex && lastWriter != p) {
                Status st = addEdge(lastWriter, p); // RAW
                if (!st.isOk()) {
                    return st;
                }
            }
            readers.push_back(p);
            return Status::ok();
        };

        for (u32 p = 0u; p < passCount; ++p) {
            if (only != nullptr && !(*only)[p]) {
                continue;
            }
            for (const u32 dep : passes_[p].explicitDeps) {
                Status st = addEdge(dep, p);
                if (!st.isOk()) {
                    return st;
                }
            }
            for (const auto& ta : passTex[p]) {
                const u32 tid = ta.handle.index;
                const bool layoutChange = (ta.layout != texDeclLayout[tid]);
                texDeclLayout[tid] = ta.layout;
                Status st = (ta.isWrite || layoutChange)
                                ? addWriteEdges(p, texLastWriter[tid], texReadersSinceWrite[tid])
                                : addReadEdges(p, texLastWriter[tid], texReadersSinceWrite[tid]);
                if (!st.isOk()) {
                    return st;
                }
            }
            for (const auto& ba : passBuf[p]) {
                const u32 bid = ba.handle.index;
                Status st = ba.isWrite
                                ? addWriteEdges(p, bufLastWriter[bid], bufReadersSinceWrite[bid])
                                : addReadEdges(p, bufLastWriter[bid], bufReadersSinceWrite[bid]);
                if (!st.isOk()) {
                    return st;
                }
            }
        }
        return Status::ok();
    };

    // 2. Topological sort with deterministic min-heap (Kahn's algorithm) + cycle detection
    auto topoSort = [&](const std::vector<bool>* only, std::vector<u32>& order) {
        std::priority_queue<u32, std::vector<u32>, std::greater<u32>> ready;
        for (u32 p = 0u; p < passCount; ++p) {
            if ((only == nullptr || (*only)[p]) && inDegree[p] == 0u) {
                ready.push(p);
            }
        }
        order.clear();
        while (!ready.empty()) {
            const u32 u = ready.top();
            ready.pop();
            order.push_back(u);
            for (const u32 v : adj[u]) {
                if (--inDegree[v] == 0u) {
                    ready.push(v);
                }
            }
        }
    };

    if (Status st = buildDag(nullptr); !st.isOk()) {
        return st;
    }
    std::vector<u32> topoOrder;
    topoOrder.reserve(passCount);
    topoSort(nullptr, topoOrder);

    if (topoOrder.size() != passCount) {
        return Status::error(StatusCode::GraphCycle,
                             "RenderGraph contains a cyclic pass dependency");
    }

    // 3. Dead-pass culling: mark root passes (side effects or writes to imported resources),
    // then keep everything they are produced from. Liveness follows PRODUCTION edges only: the
    // explicit dependencies of a pass, the last writer of every resource it reads and the
    // previous writer of every resource it writes (a write may be partial or read-modify-write).
    // The other edges of the DAG only order passes (a reader before the next writer, a reader
    // that changes a layout): through them a dead pass reading a resource that a live pass
    // overwrites later was kept alive, with everything it depends on.
    std::vector<std::vector<u32>> producers(passCount);
    {
        std::vector<u32> texContentWriter(texCount, kInvalidIndex);
        std::vector<u32> bufContentWriter(bufCount, kInvalidIndex);
        for (u32 p = 0u; p < passCount; ++p) {
            producers[p] = passes_[p].explicitDeps;
            for (const auto& ta : passTex[p]) {
                u32& writer = texContentWriter[ta.handle.index];
                if (writer != kInvalidIndex) {
                    producers[p].push_back(writer);
                }
                if (ta.isWrite) {
                    writer = p;
                }
            }
            for (const auto& ba : passBuf[p]) {
                u32& writer = bufContentWriter[ba.handle.index];
                if (writer != kInvalidIndex) {
                    producers[p].push_back(writer);
                }
                if (ba.isWrite) {
                    writer = p;
                }
            }
        }
    }

    std::vector<bool> alive(passCount, false);
    std::queue<u32> work;
    for (u32 p = 0u; p < passCount; ++p) {
        bool isRoot = passes_[p].sideEffect;
        if (!isRoot) {
            for (const auto& ta : passTex[p]) {
                if (ta.isWrite && textures_[ta.handle.index].imported) {
                    isRoot = true;
                    break;
                }
            }
        }
        if (!isRoot) {
            for (const auto& ba : passBuf[p]) {
                if (ba.isWrite && buffers_[ba.handle.index].imported) {
                    isRoot = true;
                    break;
                }
            }
        }
        if (isRoot) {
            alive[p] = true;
            work.push(p);
        }
    }

    while (!work.empty()) {
        const u32 cur = work.front();
        work.pop();
        for (const u32 dep : producers[cur]) {
            if (!alive[dep]) {
                alive[dep] = true;
                work.push(dep);
            }
        }
    }

    for (const u32 p : topoOrder) {
        if (!alive[p]) {
            report_.culledPasses.push_back(p);
        }
    }
    if (report_.culledPasses.empty()) {
        report_.executionOrder = std::move(topoOrder);
    } else {
        // A culled pass may have carried ordering between live passes (a layout transition, the
        // readers it stood between): order the passes that execute among themselves, with the
        // accesses and layouts they will really see. When no edge left a culled pass towards a
        // live one, this is the order of the full sort.
        if (Status st = buildDag(&alive); !st.isOk()) {
            return st;
        }
        topoSort(&alive, report_.executionOrder);
        if (report_.executionOrder.size() + report_.culledPasses.size() != passCount) {
            return Status::error(StatusCode::GraphCycle,
                                 "RenderGraph contains a cyclic pass dependency");
        }
    }

    // 4. Compute transitive DAG ancestry & transient resource lifetimes over executed passes
    const u32 execCount = static_cast<u32>(report_.executionOrder.size());
    std::vector<u32> passToExec(passCount, kInvalidIndex);
    for (u32 execIdx = 0u; execIdx < execCount; ++execIdx) {
        passToExec[report_.executionOrder[execIdx]] = execIdx;
    }

    // Effective queue per alive pass: AsyncCompute falls back to Graphics if the GPU has no
    // dedicated compute queue; Transfer passes are recorded on the Graphics queue.
    const bool allowAsyncCompute =
        (device == nullptr) || device->capabilities().hasDedicatedComputeQueue;
    std::vector<rhi::QueueType> execQueue(execCount, rhi::QueueType::Graphics);
    u32 asyncPassCount = 0u;
    for (u32 execIdx = 0u; execIdx < execCount; ++execIdx) {
        rhi::QueueType q = passes_[report_.executionOrder[execIdx]].queue;
        if ((q == rhi::QueueType::AsyncCompute && !allowAsyncCompute) ||
            q == rhi::QueueType::Transfer) {
            q = rhi::QueueType::Graphics;
        }
        execQueue[execIdx] = q;
        if (q == rhi::QueueType::AsyncCompute) {
            ++asyncPassCount;
        }
    }
    report_.asyncComputePassCount = asyncPassCount;

    // Alive predecessors / successors in exec indices.
    std::vector<std::vector<u32>> execPred(execCount);
    std::vector<std::vector<u32>> execSucc(execCount);
    for (u32 execIdx = 0u; execIdx < execCount; ++execIdx) {
        for (const u32 dep : revAdj[report_.executionOrder[execIdx]]) {
            const u32 depExec = passToExec[dep];
            if (depExec != kInvalidIndex) {
                execPred[execIdx].push_back(depExec);
                execSucc[depExec].push_back(execIdx);
            }
        }
    }

    // Bitset transitive predecessors over alive execIndices (for concurrency-safe VRAM aliasing)
    const u32 wordCount = (execCount + 63u) / 64u;
    std::vector<std::vector<u64>> ancestors;
    if (asyncPassCount > 0u) {
        ancestors.assign(execCount, std::vector<u64>(wordCount, 0ull));
        for (u32 execIdx = 0u; execIdx < execCount; ++execIdx) {
            for (const u32 depExec : execPred[execIdx]) {
                ancestors[execIdx][depExec >> 6u] |= (1ull << (depExec & 63u));
                for (u32 w = 0u; w < wordCount; ++w) {
                    ancestors[execIdx][w] |= ancestors[depExec][w];
                }
            }
        }
    }
    auto isStrictAncestor = [&](u32 a, u32 b) noexcept -> bool {
        return (ancestors[b][a >> 6u] & (1ull << (a & 63u))) != 0ull;
    };

    std::vector<u32> texFirstExec(texCount, kInvalidIndex);
    std::vector<u32> texLastExec(texCount, 0u);
    std::vector<std::vector<u32>> texUsers(texCount);
    std::vector<rhi::PipelineStage> texAllStages(texCount, rhi::PipelineStage::None);
    std::vector<u32> texQueueMask(texCount, 0u);
    for (u32 execIdx = 0u; execIdx < execCount; ++execIdx) {
        const u32 p = report_.executionOrder[execIdx];
        for (const auto& ta : passTex[p]) {
            const u32 tid = ta.handle.index;
            if (texFirstExec[tid] == kInvalidIndex) {
                texFirstExec[tid] = execIdx;
            }
            texLastExec[tid] = execIdx;
            texUsers[tid].push_back(execIdx);
            texAllStages[tid] = texAllStages[tid] | ta.stage;
            texQueueMask[tid] |= (1u << queueIndex(execQueue[execIdx]));
        }
        for (const auto& ba : passBuf[p]) {
            bufferUsed_[ba.handle.index] = true;
        }
    }

    auto texturesCanOverlap = [&](u32 tidA, u32 aFirst, u32 aLast, u32 tidB, u32 bFirst,
                                  u32 bLast) noexcept -> bool {
        if (lifetimesOverlap(aFirst, aLast, bFirst, bLast)) {
            return true;
        }
        if (asyncPassCount == 0u) {
            return false;
        }
        // Under multi-queue execution, only alias textures whose users all run on one queue (the
        // aliasing barrier is queue-local) AND where every pass using the earlier texture
        // strictly precedes every pass using the later one in the DAG (wait-free batches may
        // reorder independent passes of the same queue).
        const u32 mask = texQueueMask[tidA] | texQueueMask[tidB];
        if ((mask & (mask - 1u)) != 0u) {
            return true;
        }
        const u32 earlier = (aLast < bFirst) ? tidA : tidB;
        const u32 later = (aLast < bFirst) ? tidB : tidA;
        for (const u32 u : texUsers[earlier]) {
            for (const u32 v : texUsers[later]) {
                if (!isStrictAncestor(u, v)) {
                    return true;
                }
            }
        }
        return false;
    };

    // 5. Transient VRAM aliasing planner (first-fit decreasing interval packing per memoryTypeBits)
    struct TransientTexReq {
        u32 texIndex = 0u;
        u64 size = 0ull;
        u64 alignment = 256ull;
        u32 memoryTypeBits = 0u;
        u32 firstExec = 0u;
        u32 lastExec = 0u;
    };
    std::vector<TransientTexReq> transientReqs;
    for (u32 tid = 0u; tid < texCount; ++tid) {
        if (textures_[tid].imported || texFirstExec[tid] == kInvalidIndex) {
            continue;
        }
        TransientTexReq req{};
        req.texIndex = tid;
        req.firstExec = texFirstExec[tid];
        req.lastExec = texLastExec[tid];
        if (device != nullptr) {
            auto memRes = device->queryTextureMemoryRequirements(textures_[tid].desc);
            if (!memRes) {
                return memRes.status();
            }
            req.size = memRes.value().size;
            req.alignment = std::max<u64>(256ull, memRes.value().alignment);
            req.memoryTypeBits = memRes.value().memoryTypeBits;
        } else {
            req.size = estimateTextureBytes(textures_[tid].desc);
            req.alignment = 65536ull;
            req.memoryTypeBits = 0xFFFFFFFFu;
        }
        report_.aliasing.unaliasedBytes += req.size;
        transientReqs.push_back(req);
    }

    std::sort(transientReqs.begin(), transientReqs.end(),
              [](const TransientTexReq& a, const TransientTexReq& b) {
                  if (a.size != b.size) {
                      return a.size > b.size;
                  }
                  return a.texIndex < b.texIndex;
              });

    struct PlacedSpan {
        u32 texIndex = 0u;
        u64 begin = 0ull;
        u64 end = 0ull;
        u32 firstExec = 0u;
        u32 lastExec = 0u;
    };
    std::vector<std::vector<PlacedSpan>> blockSpans;

    for (const auto& req : transientReqs) {
        u32 chosenBlock = kInvalidIndex;
        u64 chosenOffset = 0ull;

        for (u32 bi = 0u; bi < static_cast<u32>(report_.aliasing.blocks.size()); ++bi) {
            auto& blk = report_.aliasing.blocks[bi];
            const u32 commonMask = blk.memoryTypeBits & req.memoryTypeBits;
            if (commonMask == 0u) {
                continue;
            }

            // Collect forbidden offset intervals from placements whose lifetimes overlap req
            std::vector<std::pair<u64, u64>> forbidden;
            for (const auto& span : blockSpans[bi]) {
                if (texturesCanOverlap(span.texIndex, span.firstExec, span.lastExec, req.texIndex,
                                       req.firstExec, req.lastExec)) {
                    forbidden.emplace_back(span.begin, span.end);
                }
            }
            std::sort(forbidden.begin(), forbidden.end());

            u64 candidate = 0ull;
            for (const auto& [fbBegin, fbEnd] : forbidden) {
                candidate = alignUp(candidate, req.alignment);
                if (candidate + req.size <= fbBegin) {
                    break;
                }
                if (rangesOverlap(candidate, candidate + req.size, fbBegin, fbEnd)) {
                    candidate = fbEnd;
                }
            }
            candidate = alignUp(candidate, req.alignment);

            chosenBlock = bi;
            chosenOffset = candidate;
            blk.memoryTypeBits = commonMask;
            blk.alignmentBytes = std::max(blk.alignmentBytes, req.alignment);
            blk.sizeBytes = std::max(blk.sizeBytes, candidate + req.size);
            break;
        }

        if (chosenBlock == kInvalidIndex) {
            chosenBlock = static_cast<u32>(report_.aliasing.blocks.size());
            chosenOffset = 0ull;
            AliasingBlockPlan blk{};
            blk.sizeBytes = req.size;
            blk.alignmentBytes = req.alignment;
            blk.memoryTypeBits = req.memoryTypeBits;
            report_.aliasing.blocks.push_back(blk);
            blockSpans.emplace_back();
        }

        blockSpans[chosenBlock].push_back(PlacedSpan{
            req.texIndex,
            chosenOffset,
            chosenOffset + req.size,
            req.firstExec,
            req.lastExec,
        });

        const u32 placementIdx = static_cast<u32>(report_.aliasing.placements.size());
        texturePlacementIndex_[req.texIndex] = placementIdx;
        report_.aliasing.placements.push_back(AliasedPlacement{
            RgTextureHandle{req.texIndex, 1u},
            textures_[req.texIndex].name,
            chosenBlock,
            chosenOffset,
            req.size,
            req.alignment,
            req.firstExec,
            req.lastExec,
        });
    }

    for (const auto& blk : report_.aliasing.blocks) {
        report_.aliasing.aliasedBytes += blk.sizeBytes;
    }
    report_.aliasing.savedBytes =
        (report_.aliasing.unaliasedBytes >= report_.aliasing.aliasedBytes)
            ? (report_.aliasing.unaliasedBytes - report_.aliasing.aliasedBytes)
            : 0ull;

    // Aliasing barriers, decided in EXECUTION order (not placement order): for every pair of
    // placements sharing memory, the texture that is used later must wait on every stage that
    // used the earlier one before its first use (folded into its initial layout transition).
    std::vector<bool> texNeedsAliasBarrier(texCount, false);
    std::vector<rhi::PipelineStage> texAliasSrcStages(texCount, rhi::PipelineStage::None);
    for (const auto& spans : blockSpans) {
        for (usize i = 0; i < spans.size(); ++i) {
            for (usize j = i + 1u; j < spans.size(); ++j) {
                const auto& a = spans[i];
                const auto& b = spans[j];
                if (!rangesOverlap(a.begin, a.end, b.begin, b.end)) {
                    continue;
                }
                const bool aFirst = a.lastExec < b.firstExec;
                const auto& earlier = aFirst ? a : b;
                const auto& later = aFirst ? b : a;
                texNeedsAliasBarrier[later.texIndex] = true;
                texAliasSrcStages[later.texIndex] =
                    texAliasSrcStages[later.texIndex] | texAllStages[earlier.texIndex];
            }
        }
    }

    auto makeTextureBarrier = [&](u32 tid, rhi::PipelineStage srcStage,
                                  rhi::AccessFlags srcAccess, rhi::PipelineStage dstStage,
                                  rhi::AccessFlags dstAccess, rhi::TextureLayout oldLayout,
                                  rhi::TextureLayout newLayout) {
        rhi::TextureBarrierDesc tb{};
        // Temporarily store RgTextureHandle index/gen; resolved to live rhi::TextureHandle on execute()
        tb.texture = rhi::TextureHandle{tid, 1u};
        tb.srcStage = srcStageOrTop(srcStage);
        tb.srcAccess = srcAccess;
        tb.dstStage = dstStage;
        tb.dstAccess = dstAccess;
        tb.oldLayout = oldLayout;
        tb.newLayout = newLayout;
        tb.baseMipLevel = 0u;
        tb.mipLevelCount = std::max(1u, textures_[tid].desc.mipLevels);
        tb.baseArrayLayer = 0u;
        tb.arrayLayerCount = std::max(1u, textures_[tid].desc.arrayLayers);
        return tb;
    };
    auto makeBufferBarrier = [&](u32 bid, const SyncDep& d, rhi::PipelineStage dstStage,
                                 rhi::AccessFlags dstAccess) {
        rhi::BufferBarrierDesc bb{};
        bb.buffer = rhi::BufferHandle{bid, 1u};
        bb.srcStage = srcStageOrTop(d.srcStage);
        bb.srcAccess = d.srcAccess;
        bb.dstStage = dstStage;
        bb.dstAccess = dstAccess;
        bb.offset = 0ull;
        bb.size = ~0ull;
        return bb;
    };

    // Initial synchronization state of a texture / buffer (before the first access in the frame).
    auto initialTexState = [&](u32 tid) -> SyncState {
        if (textures_[tid].imported) {
            return SyncState::unknown();
        }
        SyncState s{};
        if (texNeedsAliasBarrier[tid]) {
            s.hasWrite = true;
            s.writeStages = srcStageOrTop(texAliasSrcStages[tid]);
            s.writeAccess = rhi::AccessFlags::MemoryWrite;
        }
        return s;
    };
    auto initialBufState = [&](u32 bid) -> SyncState {
        SyncState s{};
        if (!buffers_[bid].imported) {
            return s;
        }
        if (buffers_[bid].initialStage == rhi::PipelineStage::None) {
            return SyncState::unknown();
        }
        if (hasAnyFlag(buffers_[bid].initialAccess, kWriteAccessMask)) {
            s.hasWrite = true;
            s.writeStages = buffers_[bid].initialStage;
            s.writeAccess = writeBitsOf(buffers_[bid].initialAccess);
        } else {
            s.readStages = buffers_[bid].initialStage;
        }
        return s;
    };

    // Emits the barriers of one texture access given the dependency computed on its state.
    auto emitTextureAccess = [&](rhi::BarrierBatch& out, PassMemoryBarrier& passMem, u32 tid,
                                 const TextureAccess& ta, const SyncDep& d,
                                 rhi::TextureLayout oldLayout, bool layoutTransition) {
        if (layoutTransition) {
            out.textureBarriers.push_back(makeTextureBarrier(tid, d.srcStage, d.srcAccess, ta.stage,
                                                             ta.access, oldLayout, ta.layout));
        } else if (d.needed) {
            if (d.fromUnknownPrior) {
                passMem.add(rhi::PipelineStage::AllCommands, rhi::AccessFlags::MemoryWrite,
                            ta.stage, ta.access);
            } else {
                out.textureBarriers.push_back(makeTextureBarrier(
                    tid, d.srcStage, d.srcAccess, ta.stage, ta.access, ta.layout, ta.layout));
            }
        }
    };
    auto emitBufferAccess = [&](rhi::BarrierBatch& out, PassMemoryBarrier& passMem, u32 bid,
                                const BufferAccess& ba, const SyncDep& d) {
        if (!d.needed) {
            return;
        }
        if (d.fromUnknownPrior) {
            passMem.add(rhi::PipelineStage::AllCommands, rhi::AccessFlags::MemoryWrite, ba.stage,
                        ba.access);
        } else {
            out.bufferBarriers.push_back(makeBufferBarrier(bid, d, ba.stage, ba.access));
        }
    };
    // Explicit dependencies carry no resource: order them with a global memory barrier when
    // producer and consumer run on the same queue (cross-queue ones get a semaphore).
    auto addExplicitDepBarrier = [&](PassMemoryBarrier& passMem, u32 execIdx) {
        const u32 p = report_.executionOrder[execIdx];
        for (const u32 dep : passes_[p].explicitDeps) {
            const u32 depExec = (dep < passCount) ? passToExec[dep] : kInvalidIndex;
            if (depExec != kInvalidIndex && execQueue[depExec] == execQueue[execIdx]) {
                passMem.add(rhi::PipelineStage::AllCommands, rhi::AccessFlags::MemoryWrite,
                            rhi::PipelineStage::AllCommands,
                            rhi::AccessFlags::MemoryRead | rhi::AccessFlags::MemoryWrite);
                return;
            }
        }
    };

    // 6. Single-queue Synchronization2 barriers across execution order (used by execute()).
    struct TexTrack {
        SyncState sync{};
        rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
    };
    std::vector<TexTrack> texStates(texCount);
    for (u32 tid = 0u; tid < texCount; ++tid) {
        texStates[tid].sync = initialTexState(tid);
        texStates[tid].layout =
            textures_[tid].imported ? textures_[tid].initialLayout : rhi::TextureLayout::Undefined;
    }
    std::vector<SyncState> bufStates(bufCount);
    for (u32 bid = 0u; bid < bufCount; ++bid) {
        bufStates[bid] = initialBufState(bid);
    }

    report_.passBarriers.reserve(execCount);
    for (u32 execIdx = 0u; execIdx < execCount; ++execIdx) {
        const u32 p = report_.executionOrder[execIdx];
        CompiledPassBarrierPlan plan{};
        plan.passIndex = p;
        plan.passName = passes_[p].name;
        plan.queue = execQueue[execIdx];
        PassMemoryBarrier passMem{};
        addExplicitDepBarrier(passMem, execIdx);

        for (const auto& ta : passTex[p]) {
            const u32 tid = ta.handle.index;
            auto& st = texStates[tid];
            const bool layoutTransition = (st.layout != ta.layout);
            const SyncDep d = recordAccess(st.sync, ta.stage, ta.access, ta.isWrite, layoutTransition);
            emitTextureAccess(plan.barriers, passMem, tid, ta, d, st.layout, layoutTransition);
            st.layout = ta.layout;
        }
        for (const auto& ba : passBuf[p]) {
            const u32 bid = ba.handle.index;
            const SyncDep d = recordAccess(bufStates[bid], ba.stage, ba.access, ba.isWrite, false);
            emitBufferAccess(plan.barriers, passMem, bid, ba, d);
        }
        passMem.flushInto(plan.barriers);
        report_.passBarriers.push_back(std::move(plan));
    }

    // Epilogue barriers for imported textures requesting a specific final layout
    for (u32 tid = 0u; tid < texCount; ++tid) {
        if (!textures_[tid].imported ||
            textures_[tid].finalLayout == rhi::TextureLayout::Undefined) {
            continue;
        }
        auto& st = texStates[tid];
        if (st.layout != textures_[tid].finalLayout) {
            const SyncDep d = recordAccess(st.sync, rhi::PipelineStage::BottomOfPipe,
                                           rhi::AccessFlags::None, false, true);
            report_.epilogueBarriers.textureBarriers.push_back(makeTextureBarrier(
                tid, d.srcStage, d.srcAccess, rhi::PipelineStage::BottomOfPipe,
                rhi::AccessFlags::None, st.layout, textures_[tid].finalLayout));
        }
    }

    // 7. Build Multi-Queue Submission Batches & Timeline Semaphore Sync Plan
    if (asyncPassCount == 0u) {
        SubmissionBatch single{};
        single.batchIndex = 0u;
        single.queue = rhi::QueueType::Graphics;
        single.execIndices.reserve(execCount);
        single.passBarriers.reserve(execCount);
        for (u32 i = 0u; i < execCount; ++i) {
            single.execIndices.push_back(i);
            single.passBarriers.push_back(report_.passBarriers[i].barriers);
        }
        single.postBatchTransitions = report_.epilogueBarriers;
        report_.submissionBatches.push_back(std::move(single));
        report_.hasAsyncComputeOverlap = false;
        compiled_ = true;
        return Status::ok();
    }

    // Greedy queue-coalescing scheduler that splits Graphics batches as soon as they unlock
    // ready AsyncCompute passes so AsyncCompute & independent Graphics passes overlap on GPU.
    // Ready sets are maintained incrementally (O((n + e) log n) plus re-examination of deferred
    // passes), instead of rescanning every pass for every added pass.
    std::vector<u32> execBatch(execCount, kInvalidIndex);
    std::vector<u32> pendingDeps(execCount, 0u);
    std::array<std::set<u32>, kQueueCount> readySet;
    for (u32 ei = 0u; ei < execCount; ++ei) {
        pendingDeps[ei] = static_cast<u32>(execPred[ei].size());
        if (pendingDeps[ei] == 0u) {
            readySet[queueIndex(execQueue[ei])].insert(ei);
        }
    }
    const usize gfxQ = queueIndex(rhi::QueueType::Graphics);
    const usize asyncQ = queueIndex(rhi::QueueType::AsyncCompute);
    u32 remaining = execCount;

    while (remaining > 0u) {
        const bool hasReadyAsync = !readySet[asyncQ].empty();
        const bool hasReadyGfx = !readySet[gfxQ].empty();
        rhi::QueueType chosenQueue = rhi::QueueType::Graphics;
        if (report_.submissionBatches.empty()) {
            chosenQueue = hasReadyGfx ? rhi::QueueType::Graphics : rhi::QueueType::AsyncCompute;
        } else {
            chosenQueue = hasReadyAsync ? rhi::QueueType::AsyncCompute : rhi::QueueType::Graphics;
        }
        const usize cq = queueIndex(chosenQueue);
        if (readySet[cq].empty()) {
            return Status::error(StatusCode::GraphInvalidState,
                                 "RenderGraph scheduler found no ready pass");
        }

        SubmissionBatch batch{};
        batch.batchIndex = static_cast<u32>(report_.submissionBatches.size());
        batch.queue = chosenQueue;

        auto needsForeignQueueWait = [&](u32 ei) -> bool {
            for (const u32 depExec : execPred[ei]) {
                const u32 depBatch = execBatch[depExec];
                if (depBatch != kInvalidIndex && depBatch != batch.batchIndex &&
                    report_.submissionBatches[depBatch].queue != chosenQueue) {
                    return true;
                }
            }
            return false;
        };

        // If any ready pass on `chosenQueue` can run WITHOUT waiting on a foreign queue, keep this
        // batch wait-free so it executes concurrently on hardware with the in-flight foreign batch.
        bool preferWaitFreeBatch = false;
        for (const u32 ei : readySet[cq]) {
            if (!needsForeignQueueWait(ei)) {
                preferWaitFreeBatch = true;
                break;
            }
        }

        std::vector<u32> deferred;
        while (!readySet[cq].empty()) {
            const u32 ei = *readySet[cq].begin();
            readySet[cq].erase(readySet[cq].begin());
            if (preferWaitFreeBatch && needsForeignQueueWait(ei)) {
                deferred.push_back(ei);
                continue;
            }
            execBatch[ei] = batch.batchIndex;
            batch.execIndices.push_back(ei);
            --remaining;
            for (const u32 succ : execSucc[ei]) {
                if (--pendingDeps[succ] == 0u) {
                    readySet[queueIndex(execQueue[succ])].insert(succ);
                }
            }
            // A Graphics batch stops as soon as AsyncCompute work is ready so it can kick off
            // immediately in parallel with the remaining Graphics work.
            if (chosenQueue == rhi::QueueType::Graphics && !readySet[asyncQ].empty()) {
                break;
            }
        }
        for (const u32 ei : deferred) {
            readySet[cq].insert(ei);
        }
        report_.submissionBatches.push_back(std::move(batch));
    }

    // Synthesize minimal Cross-Queue Timeline Semaphore sync edges
    u32 batchCount = static_cast<u32>(report_.submissionBatches.size());
    std::vector<std::vector<bool>> batchWaitMat(batchCount, std::vector<bool>(batchCount, false));
    // Highest batch index of each queue waited on (directly) by each batch.
    std::vector<std::array<u32, kQueueCount>> batchWaitsOn(batchCount);
    for (u32 bIdx = 0u; bIdx < batchCount; ++bIdx) {
        const auto& batch = report_.submissionBatches[bIdx];
        std::array<u32, kQueueCount> maxForeignBatch = {kInvalidIndex, kInvalidIndex, kInvalidIndex};
        for (const u32 ei : batch.execIndices) {
            for (const u32 depExec : execPred[ei]) {
                const u32 depBatch = execBatch[depExec];
                if (depBatch == bIdx || depBatch == kInvalidIndex) continue;
                const rhi::QueueType depQ = report_.submissionBatches[depBatch].queue;
                if (depQ != batch.queue) {
                    const usize qi = queueIndex(depQ);
                    if (maxForeignBatch[qi] == kInvalidIndex || depBatch > maxForeignBatch[qi]) {
                        maxForeignBatch[qi] = depBatch;
                    }
                }
            }
        }
        batchWaitsOn[bIdx] = maxForeignBatch;
        for (usize qi = 0; qi < kQueueCount; ++qi) {
            if (maxForeignBatch[qi] != kInvalidIndex) {
                const u32 sigB = maxForeignBatch[qi];
                batchWaitMat[bIdx][sigB] = true;
                CrossQueueSyncEdge edge{};
                edge.signalBatchIndex = sigB;
                edge.waitBatchIndex = bIdx;
                edge.signalQueue = report_.submissionBatches[sigB].queue;
                edge.waitQueue = batch.queue;
                // AllCommands on both queues: compute passes also read indirect arguments
                // (DrawIndirect stage) and run transfers, not only ComputeShader.
                edge.waitStage = rhi::PipelineStage::AllCommands;
                report_.crossQueueSyncs.push_back(edge);
            }
        }
    }

    // Detect true Async Compute overlap: an AsyncCompute batch and a Graphics batch where the
    // later one does not start after the earlier one. "After" is transitive: through the waits of
    // the batches it waits on, and through the previous batch of its own queue (submission order).
    std::vector<std::vector<bool>> batchAfter(batchCount, std::vector<bool>(batchCount, false));
    std::array<u32, kQueueCount> prevBatchOfQueue = {kInvalidIndex, kInvalidIndex, kInvalidIndex};
    for (u32 j = 0u; j < batchCount; ++j) {
        auto& after = batchAfter[j];
        auto startsAfter = [&](u32 k) {
            after[k] = true;
            for (u32 i = 0u; i < k; ++i) {
                if (batchAfter[k][i]) {
                    after[i] = true;
                }
            }
        };
        for (u32 k = 0u; k < j; ++k) {
            if (batchWaitMat[j][k]) {
                startsAfter(k);
            }
        }
        u32& prev = prevBatchOfQueue[queueIndex(report_.submissionBatches[j].queue)];
        if (prev != kInvalidIndex) {
            startsAfter(prev);
        }
        prev = j;
    }
    for (u32 i = 0u; i < batchCount; ++i) {
        for (u32 j = i + 1u; j < batchCount; ++j) {
            if (report_.submissionBatches[i].queue != report_.submissionBatches[j].queue &&
                !batchAfter[j][i]) {
                report_.hasAsyncComputeOverlap = true;
            }
        }
    }

    // Queue-aware Sync2 barriers per batch. State is tracked per resource AND per queue:
    // same-queue hazards always get a pipeline barrier (even if another queue touched the
    // resource in between); foreign-queue hazards are covered by the timeline semaphores derived
    // from the direct DAG edges (all with AllCommands wait stage).
    struct MqTexTrack {
        std::array<SyncState, kQueueCount> sync{};
        std::array<u32, kQueueCount> lastBatch{kInvalidIndex, kInvalidIndex, kInvalidIndex};
        rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
    };
    struct MqBufTrack {
        std::array<SyncState, kQueueCount> sync{};
    };
    std::vector<MqTexTrack> mqTex(texCount);
    for (u32 tid = 0u; tid < texCount; ++tid) {
        auto& t = mqTex[tid];
        if (textures_[tid].imported) {
            t.layout = textures_[tid].initialLayout;
            t.sync.fill(SyncState::unknown());
        } else if (texFirstExec[tid] != kInvalidIndex) {
            // Aliasing source stages only exist on the (single) queue using this texture.
            t.sync[queueIndex(execQueue[texFirstExec[tid]])] = initialTexState(tid);
        }
    }
    std::vector<MqBufTrack> mqBuf(bufCount);
    for (u32 bid = 0u; bid < bufCount; ++bid) {
        mqBuf[bid].sync.fill(initialBufState(bid));
        // An explicit initial stage (importBuffer) describes an access on the Graphics queue; as
        // the source stage of a barrier on another queue it may not exist in that queue family
        // (FragmentShader on a compute queue). There the prior access is treated as unknown.
        if (buffers_[bid].imported && buffers_[bid].initialStage != rhi::PipelineStage::None) {
            for (usize q = 0; q < kQueueCount; ++q) {
                if (q != gfxQ) {
                    mqBuf[bid].sync[q] = SyncState::unknown();
                }
            }
        }
    }
    auto resetForeignQueues = [](std::array<SyncState, kQueueCount>& sync, usize ownQueue) {
        for (usize q = 0; q < kQueueCount; ++q) {
            if (q != ownQueue) {
                sync[q] = SyncState{};
            }
        }
    };

    for (u32 bIdx = 0u; bIdx < batchCount; ++bIdx) {
        auto& batch = report_.submissionBatches[bIdx];
        batch.passBarriers.resize(batch.execIndices.size());
        const usize qi = queueIndex(batch.queue);
        const usize otherQ = (qi == gfxQ) ? asyncQ : gfxQ;

        for (usize localIdx = 0; localIdx < batch.execIndices.size(); ++localIdx) {
            const u32 ei = batch.execIndices[localIdx];
            const u32 p = report_.executionOrder[ei];
            auto& dstBatch = batch.passBarriers[localIdx];
            PassMemoryBarrier passMem{};
            addExplicitDepBarrier(passMem, ei);

            for (const auto& ta : passTex[p]) {
                const u32 tid = ta.handle.index;
                auto& t = mqTex[tid];
                const bool layoutChanged = (t.layout != ta.layout);
                const u32 gfxBatch = t.lastBatch[gfxQ];

                if (layoutChanged && batch.queue == rhi::QueueType::AsyncCompute &&
                    isGraphicsOnlyLayout(t.layout) && gfxBatch != kInvalidIndex) {
                    // Attachment-layout transitions stay on the Graphics queue: emit it at the end
                    // of the last Graphics batch that used the texture, before it signals the
                    // timeline semaphore this batch waits on (direct DAG edge).
                    const SyncDep gd = recordAccess(t.sync[gfxQ], rhi::PipelineStage::BottomOfPipe,
                                                    rhi::AccessFlags::None, false, true);
                    report_.submissionBatches[gfxBatch].postBatchTransitions.textureBarriers.push_back(
                        makeTextureBarrier(tid, gd.srcStage, gd.srcAccess,
                                           rhi::PipelineStage::BottomOfPipe, rhi::AccessFlags::None,
                                           t.layout, ta.layout));
                    t.layout = ta.layout;
                    const SyncDep d =
                        recordAccess(t.sync[qi], ta.stage, ta.access, ta.isWrite, false);
                    emitTextureAccess(dstBatch, passMem, tid, ta, d, ta.layout, false);
                } else {
                    SyncDep d =
                        recordAccess(t.sync[qi], ta.stage, ta.access, ta.isWrite, layoutChanged);
                    if (layoutChanged && d.srcStage == rhi::PipelineStage::None &&
                        t.lastBatch[otherQ] != kInvalidIndex) {
                        // The other queue used it last: only the semaphore orders this transition.
                        // The barrier starts from the stages of its wait; from no stage at all
                        // (TopOfPipe), it would not be linked to it.
                        d.srcStage = rhi::PipelineStage::AllCommands;
                    }
                    emitTextureAccess(dstBatch, passMem, tid, ta, d, t.layout, layoutChanged);
                    t.layout = ta.layout;
                }
                if (ta.isWrite || layoutChanged) {
                    // Later accesses on other queues depend on this one through a semaphore.
                    resetForeignQueues(t.sync, qi);
                }
                t.lastBatch[qi] = bIdx;
            }

            for (const auto& ba : passBuf[p]) {
                const u32 bid = ba.handle.index;
                auto& b = mqBuf[bid];
                const SyncDep d = recordAccess(b.sync[qi], ba.stage, ba.access, ba.isWrite, false);
                emitBufferAccess(dstBatch, passMem, bid, ba, d);
                if (ba.isWrite) {
                    resetForeignQueues(b.sync, qi);
                }
            }
            passMem.flushInto(dstBatch);
        }
    }

    // Epilogue layout transitions (e.g. PresentSrc) are always recorded on the Graphics queue,
    // after every access of the texture: in the last Graphics batch when it already waits
    // (directly or through an earlier Graphics batch) on the last compute batch that used the
    // texture, otherwise in an extra Graphics epilogue batch waiting on that compute batch.
    u32 lastGfxBatch = kInvalidIndex;
    for (u32 bIdx = 0u; bIdx < batchCount; ++bIdx) {
        if (report_.submissionBatches[bIdx].queue == rhi::QueueType::Graphics) {
            lastGfxBatch = bIdx;
        }
    }
    u32 coveredComputeBatch = kInvalidIndex; // highest compute batch waited on by gfx batches <= last
    if (lastGfxBatch != kInvalidIndex) {
        for (u32 bIdx = 0u; bIdx <= lastGfxBatch; ++bIdx) {
            if (report_.submissionBatches[bIdx].queue != rhi::QueueType::Graphics) {
                continue;
            }
            const u32 w = batchWaitsOn[bIdx][asyncQ];
            if (w != kInvalidIndex && (coveredComputeBatch == kInvalidIndex || w > coveredComputeBatch)) {
                coveredComputeBatch = w;
            }
        }
    }
    rhi::BarrierBatch inLastGfx{};
    rhi::BarrierBatch inEpilogueBatch{};
    u32 epilogueWaitCompute = kInvalidIndex;
    for (u32 tid = 0u; tid < texCount; ++tid) {
        if (!textures_[tid].imported ||
            textures_[tid].finalLayout == rhi::TextureLayout::Undefined) {
            continue;
        }
        auto& t = mqTex[tid];
        if (t.layout == textures_[tid].finalLayout) {
            continue;
        }
        const SyncDep d = recordAccess(t.sync[gfxQ], rhi::PipelineStage::BottomOfPipe,
                                       rhi::AccessFlags::None, false, true);
        const u32 computeLast = t.lastBatch[asyncQ];
        // When compute used the texture, the semaphore wait may sit in an EARLIER Graphics batch:
        // AllCommands as source chains the transition after every command of that batch.
        const rhi::PipelineStage src = (computeLast != kInvalidIndex)
                                           ? (d.srcStage | rhi::PipelineStage::AllCommands)
                                           : d.srcStage;
        const auto tb = makeTextureBarrier(tid, src, d.srcAccess, rhi::PipelineStage::BottomOfPipe,
                                           rhi::AccessFlags::None, t.layout,
                                           textures_[tid].finalLayout);
        const bool computeCovered =
            (computeLast == kInvalidIndex) ||
            (coveredComputeBatch != kInvalidIndex && computeLast <= coveredComputeBatch);
        if (lastGfxBatch != kInvalidIndex && computeCovered) {
            inLastGfx.textureBarriers.push_back(tb);
        } else {
            inEpilogueBatch.textureBarriers.push_back(tb);
            if (computeLast != kInvalidIndex &&
                (epilogueWaitCompute == kInvalidIndex || computeLast > epilogueWaitCompute)) {
                epilogueWaitCompute = computeLast;
            }
        }
    }
    if (!inLastGfx.empty()) {
        auto& dst = report_.submissionBatches[lastGfxBatch].postBatchTransitions;
        dst.textureBarriers.insert(dst.textureBarriers.end(), inLastGfx.textureBarriers.begin(),
                                   inLastGfx.textureBarriers.end());
    }
    if (!inEpilogueBatch.empty()) {
        SubmissionBatch epi{};
        epi.batchIndex = batchCount;
        epi.queue = rhi::QueueType::Graphics;
        epi.postBatchTransitions = std::move(inEpilogueBatch);
        report_.submissionBatches.push_back(std::move(epi));
        if (epilogueWaitCompute != kInvalidIndex) {
            CrossQueueSyncEdge edge{};
            edge.signalBatchIndex = epilogueWaitCompute;
            edge.waitBatchIndex = batchCount;
            edge.signalQueue = rhi::QueueType::AsyncCompute;
            edge.waitQueue = rhi::QueueType::Graphics;
            edge.waitStage = rhi::PipelineStage::AllCommands;
            report_.crossQueueSyncs.push_back(edge);
        }
    }

    compiled_ = true;
    return Status::ok();
}

// -------------------------------------------------------------------------------------------------
// Execution
// -------------------------------------------------------------------------------------------------
Status RenderGraph::materializeResources(rhi::Device& device, TransientAllocationSet& allocs,
                                         std::vector<rhi::TextureHandle>& liveTextures,
                                         std::vector<rhi::BufferHandle>& liveBuffers) const {
    CYVEYL_TRACE_SCOPE("Cyveyl.RenderGraph.materializeResources");
    liveTextures.assign(textures_.size(), rhi::TextureHandle{});
    liveBuffers.assign(buffers_.size(), rhi::BufferHandle{});

    detail::TransientPoolState* pool = nullptr;
    std::unique_lock<std::mutex> poolLock;
    if (transientPool_ != nullptr && transientPool_->state_ &&
        transientPool_->device_ == &device) {
        pool = transientPool_->state_.get();
        poolLock = std::unique_lock<std::mutex>(pool->mutex);
        if (pool->device == nullptr) {
            pool = nullptr;
            poolLock.unlock();
        } else {
            allocs.pool = transientPool_->state_;
            ++pool->epoch;
            pool->trimLocked(pool->maxIdleEpochs);
        }
    }

    // 1. Transient memory blocks for aliased textures
    allocs.memoryBlocks.reserve(report_.aliasing.blocks.size());
    for (u32 bi = 0u; bi < static_cast<u32>(report_.aliasing.blocks.size()); ++bi) {
        const auto& plan = report_.aliasing.blocks[bi];
        std::string name = "Cyveyl.RgTransientBlock." + std::to_string(bi);
        Result<rhi::MemoryBlockHandle> mbRes = rhi::MemoryBlockHandle{};
        if (pool != nullptr) {
            mbRes = pool->acquireBlock(plan, std::move(name));
        } else {
            rhi::TransientMemoryBlockDesc blockDesc{};
            blockDesc.size = plan.sizeBytes;
            blockDesc.alignment = plan.alignmentBytes;
            blockDesc.memoryTypeBits = plan.memoryTypeBits;
            blockDesc.debugName = std::move(name);
            mbRes = device.allocateTransientMemoryBlock(blockDesc);
        }
        if (!mbRes) {
            return mbRes.status();
        }
        allocs.memoryBlocks.push_back(mbRes.value());
    }

    // 2. Imported textures and aliased transient textures
    for (u32 tid = 0u; tid < static_cast<u32>(textures_.size()); ++tid) {
        if (textures_[tid].imported) {
            liveTextures[tid] = textures_[tid].externalHandle;
        } else if (texturePlacementIndex_[tid] != kInvalidIndex) {
            const auto& placement = report_.aliasing.placements[texturePlacementIndex_[tid]];
            const auto block = allocs.memoryBlocks[placement.blockIndex];
            auto texRes = (pool != nullptr)
                              ? pool->acquireAliasedTexture(block, textures_[tid].desc,
                                                            placement.offsetBytes)
                              : device.createAliasedTexture(textures_[tid].desc, block,
                                                            placement.offsetBytes);
            if (!texRes) {
                return texRes.status();
            }
            liveTextures[tid] = texRes.value();
            allocs.textures.push_back(texRes.value());
        }
    }

    // 3. Imported buffers and transient buffers
    for (u32 bid = 0u; bid < static_cast<u32>(buffers_.size()); ++bid) {
        if (buffers_[bid].imported) {
            liveBuffers[bid] = buffers_[bid].externalHandle;
        } else if (bufferUsed_[bid]) {
            auto bufRes = (pool != nullptr) ? pool->acquireBuffer(buffers_[bid].desc)
                                            : device.createBuffer(buffers_[bid].desc);
            if (!bufRes) {
                return bufRes.status();
            }
            liveBuffers[bid] = bufRes.value();
            allocs.buffers.push_back(bufRes.value());
        }
    }
    return Status::ok();
}

namespace {

rhi::BarrierBatch resolveBarrierBatch(const rhi::BarrierBatch& compiledBatch,
                                      const std::vector<rhi::TextureHandle>& liveTextures,
                                      const std::vector<rhi::BufferHandle>& liveBuffers) {
    rhi::BarrierBatch resolved{};
    resolved.memoryBarriers = compiledBatch.memoryBarriers;
    resolved.bufferBarriers.reserve(compiledBatch.bufferBarriers.size());
    for (auto bb : compiledBatch.bufferBarriers) {
        bb.buffer = liveBuffers[bb.buffer.index];
        resolved.bufferBarriers.push_back(bb);
    }
    resolved.textureBarriers.reserve(compiledBatch.textureBarriers.size());
    for (auto tb : compiledBatch.textureBarriers) {
        tb.texture = liveTextures[tb.texture.index];
        resolved.textureBarriers.push_back(tb);
    }
    return resolved;
}

// Runs `fn` when the scope is left without dismiss(): on an error return and when an exception
// thrown by a pass callback unwinds through execute() / executeMultiQueue().
template <typename Fn>
class AbortGuard {
public:
    explicit AbortGuard(Fn fn) : fn_(std::move(fn)) {}
    ~AbortGuard() {
        if (armed_) {
            fn_();
        }
    }
    AbortGuard(const AbortGuard&) = delete;
    AbortGuard& operator=(const AbortGuard&) = delete;

    void dismiss() noexcept {
        armed_ = false;
    }

private:
    Fn fn_;
    bool armed_ = true;
};

} // namespace

Result<TransientAllocationSet> RenderGraph::execute(rhi::Device& device, rhi::CommandList& cmd,
                                                    GpuProfiler* profiler) const {
    CYVEYL_TRACE_SCOPE("Cyveyl.RenderGraph.execute");
    CYVEYL_TRACE_VALUE(kTraceGraphPasses, report_.executionOrder.size());
    if (!compiled_) {
        return Result<TransientAllocationSet>::error(
            StatusCode::GraphInvalidState, "RenderGraph::compile() must be called before execute()");
    }

    TransientAllocationSet allocs{};
    std::vector<rhi::TextureHandle> liveTextures;
    std::vector<rhi::BufferHandle> liveBuffers;
    Status matSt = materializeResources(device, allocs, liveTextures, liveBuffers);
    if (!matSt.isOk()) {
        allocs.release(device);
        return matSt;
    }

    RenderGraphContext ctx(liveTextures, liveBuffers, frameSlot_);

    // A pass callback may throw. The exception goes on to the caller, but the transients are
    // given back first (they stayed "in use" in the pool forever, or leaked without a pool) and
    // the profiler forgets the scopes of this frame. `cmd` then references released resources:
    // the caller must discard it, not submit it.
    AbortGuard abortGuard([&]() noexcept {
        allocs.release(device);
        if (profiler != nullptr) {
            profiler->beginFrameDeferredReset();
        }
    });

    if (profiler != nullptr) {
        profiler->beginFrame(cmd);
    }

    // Emit barriers & execute alive passes in compiled order
    for (usize i = 0; i < report_.executionOrder.size(); ++i) {
        const u32 p = report_.executionOrder[i];
        const auto& pass = passes_[p];
        const auto& barrierPlan = report_.passBarriers[i];

        if (!barrierPlan.barriers.empty()) {
            cmd.pipelineBarrier(resolveBarrierBatch(barrierPlan.barriers, liveTextures, liveBuffers));
        }

        if (profiler != nullptr) {
            profiler->beginPass(cmd, pass.name, pass.queue);
        }
        if (pass.execute) {
            CYVEYL_TRACE_SCOPE("Cyveyl.RenderGraph.recordPass");
            CYVEYL_TRACE_LOG(Trace, "Cyveyl.RenderGraph.Pass", pass.name.c_str());
            pass.execute(ctx, cmd);
        }
        if (profiler != nullptr) {
            profiler->endPass(cmd);
        }
    }

    if (!report_.epilogueBarriers.empty()) {
        cmd.pipelineBarrier(resolveBarrierBatch(report_.epilogueBarriers, liveTextures, liveBuffers));
    }

    abortGuard.dismiss();
    return allocs;
}

Result<ExecutionReceipt> RenderGraph::executeMultiQueue(
    rhi::Device& device, GpuProfiler* profiler,
    std::span<const rhi::TimelineWait> externalWaits, bool enableParallelRecording) const {
    CYVEYL_TRACE_SCOPE("Cyveyl.RenderGraph.executeMultiQueue");
    CYVEYL_TRACE_VALUE(kTraceGraphPasses, report_.executionOrder.size());
    if (!compiled_) {
        return Result<ExecutionReceipt>::error(
            StatusCode::GraphInvalidState,
            "RenderGraph::compile() must be called before executeMultiQueue()");
    }

    ExecutionReceipt receipt{};
    std::vector<rhi::TextureHandle> liveTextures;
    std::vector<rhi::BufferHandle> liveBuffers;
    Status matSt = materializeResources(device, receipt.transients, liveTextures, liveBuffers);
    if (!matSt.isOk()) {
        receipt.transients.release(device);
        return matSt;
    }

    // Every abnormal exit waits for what was already submitted, gives the transients back and
    // makes the profiler forget the scopes reserved below: not all of their queries were written,
    // so resolve() must not read them. failWith() does it for an error Status, the guard for an
    // exception thrown by a pass callback (the transients stayed "in use" in the pool forever).
    const auto abortExecution = [&]() noexcept {
        (void)receipt.waitAll(device);
        receipt.transients.release(device);
        if (profiler != nullptr) {
            profiler->beginFrameDeferredReset();
        }
    };
    AbortGuard abortGuard(abortExecution);

    RenderGraphContext ctx(liveTextures, liveBuffers, frameSlot_);
    const u32 batchCount = static_cast<u32>(report_.submissionBatches.size());
    std::vector<u64> batchSignalValues(batchCount, 0ull);
    const bool computeCanTimestamp = device.capabilities().computeQueueSupportsTimestamps;

    // Register GPU crash breadcrumb labels for all alive passes
    for (usize ei = 0; ei < report_.executionOrder.size(); ++ei) {
        const u32 p = report_.executionOrder[ei];
        device.registerBreadcrumbLabel(static_cast<u32>(ei + 1u), passes_[p].name);
    }

    // First batch of each queue (used for the inline profiler reset).
    std::array<u32, kQueueCount> firstBatchOfQueue{kInvalidIndex, kInvalidIndex, kInvalidIndex};
    for (u32 bIdx = 0u; bIdx < batchCount; ++bIdx) {
        auto& f = firstBatchOfQueue[queueIndex(report_.submissionBatches[bIdx].queue)];
        if (f == kInvalidIndex) {
            f = bIdx;
        }
    }

    // Profiler: scopes are reserved on this thread up front (thread-safe recording); the query
    // pool reset is recorded before ANY timestamp of the frame on ANY queue.
    const bool profilerActive = (profiler != nullptr) && profiler->isActive();
    std::vector<bool> batchProfiled(batchCount, false);
    std::vector<std::vector<u32>> batchScopes(batchCount);
    bool anyComputeProfiled = false;
    if (profiler != nullptr) {
        // Without a query pool reserveScope() returns kInvalidIndex: only debug labels remain.
        profiler->beginFrameDeferredReset();
        for (u32 bIdx = 0u; bIdx < batchCount; ++bIdx) {
            const auto& batch = report_.submissionBatches[bIdx];
            batchProfiled[bIdx] =
                batch.queue == rhi::QueueType::Graphics ||
                (batch.queue == rhi::QueueType::AsyncCompute && computeCanTimestamp);
            batchScopes[bIdx].assign(batch.execIndices.size(), kInvalidIndex);
            if (!batchProfiled[bIdx]) {
                continue;
            }
            if (profilerActive && batch.queue != rhi::QueueType::Graphics &&
                !batch.execIndices.empty()) {
                anyComputeProfiled = true;
            }
            for (usize localIdx = 0; localIdx < batch.execIndices.size(); ++localIdx) {
                const u32 p = report_.executionOrder[batch.execIndices[localIdx]];
                batchScopes[bIdx][localIdx] = profiler->reserveScope(passes_[p].name, batch.queue);
            }
        }
    }
    // When another queue writes timestamps, the reset goes into its own Graphics submission that
    // every profiled foreign-queue batch waits on; otherwise it is recorded at the start of the
    // first Graphics batch (same-queue submission order orders reset before the timestamps).
    const bool separateProfilerReset = profilerActive && anyComputeProfiled;
    const u32 inlineResetBatch = (profilerActive && !separateProfilerReset)
                                     ? firstBatchOfQueue[queueIndex(rhi::QueueType::Graphics)]
                                     : kInvalidIndex;
    u64 profilerResetValue = 0ull;

    auto recordBatch = [&](u32 bIdx) -> Result<std::unique_ptr<rhi::CommandList>> {
        const auto& batch = report_.submissionBatches[bIdx];
        auto cmdRes = device.beginCommandList(batch.queue);
        if (!cmdRes) {
            return cmdRes.status();
        }
        auto cmd = cmdRes.takeValue();

        if (bIdx == inlineResetBatch) {
            profiler->recordReset(*cmd);
        }
        const bool profiled = (profiler != nullptr) && batchProfiled[bIdx];

        for (usize localIdx = 0; localIdx < batch.execIndices.size(); ++localIdx) {
            const u32 ei = batch.execIndices[localIdx];
            const u32 p = report_.executionOrder[ei];
            const auto& pass = passes_[p];
            const auto& barriers = batch.passBarriers[localIdx];

            if (!barriers.empty()) {
                cmd->pipelineBarrier(resolveBarrierBatch(barriers, liveTextures, liveBuffers));
            }
            cmd->writeBreadcrumb(ei + 1u);
            if (profiled) {
                profiler->beginReservedScope(*cmd, batchScopes[bIdx][localIdx], pass.name);
            }
            if (pass.execute) {
                CYVEYL_TRACE_SCOPE("Cyveyl.RenderGraph.recordPass");
                CYVEYL_TRACE_LOG(Trace, "Cyveyl.RenderGraph.Pass", pass.name.c_str());
                pass.execute(ctx, *cmd);
            }
            if (profiled) {
                profiler->endReservedScope(*cmd, batchScopes[bIdx][localIdx]);
            }
        }

        if (!batch.postBatchTransitions.empty()) {
            cmd->pipelineBarrier(
                resolveBarrierBatch(batch.postBatchTransitions, liveTextures, liveBuffers));
        }
        return cmd;
    };

    auto failWith = [&](const Status& st) -> Result<ExecutionReceipt> {
        abortExecution();
        abortGuard.dismiss();
        return st;
    };

    // Record batches (optionally in parallel on the persistent worker pool)
    std::vector<std::unique_ptr<rhi::CommandList>> recordedCmds(batchCount);
    IRecordingExecutor* const host = recordingExecutor();
    // Without the host's executor: the library's pool, or (CYVEYL_LIBRARY_THREADS OFF) the
    // calling thread.
    const bool runParallel = enableParallelRecording && (batchCount > 1u) &&
                             (host != nullptr || CYVEYL_LIBRARY_THREADS != 0);
    if (runParallel) {
        std::vector<Status> recordStatus(batchCount, Status::ok());
        const std::function<void(u32)> job = [&](u32 bIdx) {
            auto r = recordBatch(bIdx);
            if (!r) {
                recordStatus[bIdx] = r.status();
            } else {
                recordedCmds[bIdx] = r.takeValue();
            }
        };
        if (host != nullptr) {
            recordInParallel(*host, batchCount, job); // no thread of the library
        } else {
#if CYVEYL_LIBRARY_THREADS
            RecordingWorkerPool::instance().parallelFor(batchCount, job);
#endif
        }
        for (u32 bIdx = 0u; bIdx < batchCount; ++bIdx) {
            if (!recordStatus[bIdx].isOk()) {
                return failWith(recordStatus[bIdx]);
            }
        }
        receipt.parallelRecordedBatches = batchCount;
    } else {
        for (u32 bIdx = 0u; bIdx < batchCount; ++bIdx) {
            auto r = recordBatch(bIdx);
            if (!r) {
                return failWith(r.status());
            }
            recordedCmds[bIdx] = r.takeValue();
        }
    }

    auto appendExternalWaits = [&](rhi::SubmitInfo& info) {
        info.waits.insert(info.waits.end(), externalWaits.begin(), externalWaits.end());
    };

    if (separateProfilerReset) {
        auto cmdRes = device.beginCommandList(rhi::QueueType::Graphics);
        if (!cmdRes) {
            return failWith(cmdRes.status());
        }
        auto resetCmd = cmdRes.takeValue();
        profiler->recordReset(*resetCmd);
        rhi::SubmitInfo resetInfo{};
        appendExternalWaits(resetInfo);
        auto sigRes = device.submit(std::move(resetCmd), resetInfo);
        if (!sigRes) {
            return failWith(sigRes.status());
        }
        profilerResetValue = sigRes.value();
        receipt.graphicsTimelineValue = sigRes.value();
        ++receipt.submissionCount;
    }

    // Submit each recorded batch in exact topological order with Timeline Semaphores
    for (u32 bIdx = 0u; bIdx < batchCount; ++bIdx) {
        const auto& batch = report_.submissionBatches[bIdx];
        rhi::SubmitInfo submitInfo{};
        // A semaphore wait only covers the batch it is attached to, so every batch receives the
        // external waits (timeline waits on already-reached values are essentially free).
        appendExternalWaits(submitInfo);
        if (separateProfilerReset && batchProfiled[bIdx] &&
            batch.queue != rhi::QueueType::Graphics && profilerResetValue > 0ull) {
            rhi::TimelineWait w{};
            w.queue = rhi::QueueType::Graphics;
            w.value = profilerResetValue;
            w.stage = rhi::PipelineStage::AllCommands;
            submitInfo.waits.push_back(w);
        }
        for (const auto& edge : report_.crossQueueSyncs) {
            if (edge.waitBatchIndex == bIdx && batchSignalValues[edge.signalBatchIndex] > 0ull) {
                rhi::TimelineWait w{};
                w.queue = edge.signalQueue;
                w.value = batchSignalValues[edge.signalBatchIndex];
                w.stage = edge.waitStage;
                submitInfo.waits.push_back(w);
                ++receipt.crossQueueSyncCount;
            }
        }

        auto sigRes = device.submit(std::move(recordedCmds[bIdx]), submitInfo);
        if (!sigRes) {
            return failWith(sigRes.status());
        }
        batchSignalValues[bIdx] = sigRes.value();
        ++receipt.submissionCount;
        if (batch.queue == rhi::QueueType::Graphics) {
            receipt.graphicsTimelineValue = sigRes.value();
        } else if (batch.queue == rhi::QueueType::AsyncCompute) {
            receipt.computeTimelineValue = sigRes.value();
        } else {
            receipt.transferTimelineValue = sigRes.value();
        }
    }

    if (receipt.transients.pool) {
        detail::TransientPoolState::Fence fence{};
        fence[queueIndex(rhi::QueueType::Graphics)] = receipt.graphicsTimelineValue;
        fence[queueIndex(rhi::QueueType::AsyncCompute)] = receipt.computeTimelineValue;
        fence[queueIndex(rhi::QueueType::Transfer)] = receipt.transferTimelineValue;
        receipt.transients.pool->tagFence(receipt.transients, fence);
    }

    abortGuard.dismiss();
    return receipt;
}

} // namespace cyveyl::graph
