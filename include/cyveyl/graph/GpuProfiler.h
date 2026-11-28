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

    void beginFrame(rhi::CommandList& cmd);
    void beginPass(rhi::CommandList& cmd, std::string_view passName,
                   rhi::QueueType queue = rhi::QueueType::Graphics);
    void endPass(rhi::CommandList& cmd);

    // Call after the submitted CommandList has completed execution on the GPU.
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
