#include "cyveyl/graph/GpuProfiler.h"

#include <sstream>

namespace cyveyl::graph {

GpuProfiler::~GpuProfiler() {
    shutdown();
}

Status GpuProfiler::initialize(rhi::Device& device, u32 maxPasses) {
    shutdown();
    if (maxPasses == 0u) {
        return Status::error(StatusCode::InvalidArgument, "maxPasses must be > 0");
    }
    device_ = &device;
    maxQueries_ = maxPasses * 2u;
    auto poolRes = device_->createTimestampQueryPool(maxQueries_);
    if (!poolRes) {
        device_ = nullptr;
        maxQueries_ = 0u;
        return poolRes.status();
    }
    queryPool_ = poolRes.value();
    return Status::ok();
}

void GpuProfiler::shutdown() {
    if (device_ != nullptr && queryPool_.valid()) {
        device_->destroyQueryPool(queryPool_);
    }
    queryPool_ = rhi::QueryPoolHandle{};
    device_ = nullptr;
    maxQueries_ = 0u;
    nextQuery_ = 0u;
    scopes_.clear();
    lastTimings_.clear();
}

void GpuProfiler::beginFrame(rhi::CommandList& cmd) {
    scopes_.clear();
    nextQuery_ = 0u;
    if (queryPool_.valid() && maxQueries_ > 0u) {
        cmd.resetQueryPool(queryPool_, 0u, maxQueries_);
    }
}

void GpuProfiler::beginPass(rhi::CommandList& cmd, std::string_view passName,
                            rhi::QueueType queue) {
    cmd.beginDebugLabel(passName);
    if (!queryPool_.valid() || nextQuery_ + 2u > maxQueries_) {
        return;
    }
    RecordedScope scope{};
    scope.name = std::string(passName);
    scope.queue = queue;
    scope.startQuery = nextQuery_++;
    scope.endQuery = nextQuery_++;
    scope.closed = false;
    cmd.writeTimestamp(queryPool_, rhi::PipelineStage::TopOfPipe, scope.startQuery);
    scopes_.push_back(std::move(scope));
}

void GpuProfiler::endPass(rhi::CommandList& cmd) {
    if (queryPool_.valid() && !scopes_.empty() && !scopes_.back().closed) {
        auto& scope = scopes_.back();
        cmd.writeTimestamp(queryPool_, rhi::PipelineStage::BottomOfPipe, scope.endQuery);
        scope.closed = true;
    }
    cmd.endDebugLabel();
}

Result<std::vector<GpuPassTiming>> GpuProfiler::resolve() {
    lastTimings_.clear();
    if (device_ == nullptr || !queryPool_.valid() || nextQuery_ == 0u) {
        return lastTimings_;
    }

    auto rawRes = device_->resolveTimestampQueries(queryPool_, 0u, nextQuery_);
    if (!rawRes) {
        return rawRes.status();
    }
    const auto& raw = rawRes.value();
    const f64 periodNs = static_cast<f64>(device_->capabilities().timestampPeriodNs);

    u64 minTick = ~0ull;
    for (const auto& s : scopes_) {
        if (s.closed && s.startQuery < raw.size()) {
            if (raw[s.startQuery] < minTick) {
                minTick = raw[s.startQuery];
            }
        }
    }
    if (minTick == ~0ull) {
        minTick = 0ull;
    }

    lastTimings_.reserve(scopes_.size());
    for (const auto& s : scopes_) {
        if (!s.closed || s.endQuery >= raw.size()) {
            continue;
        }
        GpuPassTiming t{};
        t.name = s.name;
        t.queue = s.queue;
        t.startTicks = raw[s.startQuery];
        t.endTicks = raw[s.endQuery];
        t.startNs = static_cast<f64>(t.startTicks >= minTick ? (t.startTicks - minTick) : 0ull) *
                    periodNs;
        t.endNs =
            static_cast<f64>(t.endTicks >= minTick ? (t.endTicks - minTick) : 0ull) * periodNs;
        const u64 deltaTicks = (t.endTicks >= t.startTicks) ? (t.endTicks - t.startTicks) : 0ull;
        t.durationMs = (static_cast<f64>(deltaTicks) * periodNs) * 1e-6;
        lastTimings_.push_back(std::move(t));
    }

    return lastTimings_;
}

std::string GpuProfiler::exportChromeTraceJson() const {
    std::ostringstream oss;
    oss << "{\"traceEvents\":[";
    for (usize i = 0; i < lastTimings_.size(); ++i) {
        const auto& t = lastTimings_[i];
        if (i > 0) {
            oss << ",";
        }
        const f64 tsUs = t.startNs * 1e-3;
        const f64 durUs = t.durationMs * 1e3;
        oss << "{\"name\":\"" << t.name << "\",\"cat\":\"gpu\",\"ph\":\"X\",\"pid\":1,\"tid\":"
            << static_cast<u32>(t.queue) << ",\"ts\":" << tsUs << ",\"dur\":" << durUs << "}";
    }
    oss << "]}";
    return oss.str();
}

} // namespace cyveyl::graph
