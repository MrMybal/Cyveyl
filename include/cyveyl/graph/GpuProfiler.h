#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/CommandList.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"

#include <string>
#include <string_view>
#include <vector>

namespace cyveyl::graph {

struct GpuPassTiming {
    std::string name;
    rhi::QueueType queue = rhi::QueueType::Graphics;
    u64 startTicks = 0ull;
    u64 endTicks = 0ull;
    f64 startNs = 0.0;
    f64 endNs = 0.0;
    f64 durationMs = 0.0;
};

class GpuProfiler {
public:
    GpuProfiler() = default;
    ~GpuProfiler();

    GpuProfiler(const GpuProfiler&) = delete;
    GpuProfiler& operator=(const GpuProfiler&) = delete;

    [[nodiscard]] Status initialize(rhi::Device& device, u32 maxPasses = 128u);
    void shutdown();

    // Clears the CPU-side scopes and records the query-pool reset into `cmd`.
    void beginFrame(rhi::CommandList& cmd);
    void beginPass(rhi::CommandList& cmd, std::string_view passName,
                   rhi::QueueType queue = rhi::QueueType::Graphics);
    void endPass(rhi::CommandList& cmd);

    // Multi-queue / multi-threaded protocol:
    //  1. beginFrameDeferredReset() on the host thread (clears CPU-side scopes only);
    //  2. recordReset(cmd) into a command list that is submitted (and, for other queues, waited
    //     on through a semaphore) before any command list writing this frame's timestamps;
    //  3. reserveScope() for every pass on the host thread, BEFORE recording starts;
    //  4. beginReservedScope()/endReservedScope() from any recording thread (distinct scopes
    //     never touch shared state).
    void beginFrameDeferredReset();
    void recordReset(rhi::CommandList& cmd);
    // Returns kInvalidIndex when the query pool is exhausted (debug labels are still emitted).
    [[nodiscard]] u32 reserveScope(std::string_view passName, rhi::QueueType queue);
    void beginReservedScope(rhi::CommandList& cmd, u32 scope, std::string_view passName);
    void endReservedScope(rhi::CommandList& cmd, u32 scope);
    [[nodiscard]] bool isActive() const noexcept {
        return queryPool_.valid() && maxQueries_ > 0u;
    }

    // Call after the submitted CommandList has completed execution on the GPU. Never waits: a
    // pass whose timestamps have no result (its command list was not submitted, or has not
    // completed) is left out.
    [[nodiscard]] Result<std::vector<GpuPassTiming>> resolve();

    [[nodiscard]] const std::vector<GpuPassTiming>& lastTimings() const noexcept {
        return lastTimings_;
    }

    // Export timings as Chrome Trace JSON compatible with CyInsights / CyGPUInspector / Perfetto.
    [[nodiscard]] std::string exportChromeTraceJson() const;

private:
    struct RecordedScope {
        std::string name;
        rhi::QueueType queue = rhi::QueueType::Graphics;
        u32 startQuery = 0u;
        u32 endQuery = 0u;
        bool closed = false;
    };

    rhi::Device* device_ = nullptr;
    rhi::QueryPoolHandle queryPool_{};
    u32 maxQueries_ = 0u;
    u32 nextQuery_ = 0u;
    std::vector<RecordedScope> scopes_;
    std::vector<GpuPassTiming> lastTimings_;
};

} // namespace cyveyl::graph
