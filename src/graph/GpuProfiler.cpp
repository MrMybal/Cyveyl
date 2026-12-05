#include "debug/Trace.h"
#if CYVEYL_TRACE_ENABLED
#include <map>
#include <memory>
#include <mutex>
#include <limits>
#endif
#include "cyveyl/graph/GpuProfiler.h"

#include <iomanip>
#include <locale>
#include <sstream>

namespace cyveyl::graph {

#if CYVEYL_TRACE_ENABLED
namespace {
struct TraceGpuSite {
    const std::string name;
    const cyi::Site site;
    explicit TraceGpuSite(const std::string& value)
        : name(value), site{name.c_str(), __FILE__, __LINE__} {}
};

const cyi::Site* traceGpuSite(const std::string& name) {
    // CyInsight metadata must outlive the session, including when a profiler is destroyed.
    // Keep immutable sites until module unload (the host must stop its session first).
    static std::mutex mutex;
    static std::map<std::string, std::unique_ptr<TraceGpuSite>> sites;
    std::lock_guard<std::mutex> lock(mutex);
    auto& site = sites[name];
    if (!site) site = std::make_unique<TraceGpuSite>(name);
    return &site->site;
}

void traceGpuTiming(const GpuPassTiming& timing, double periodNs) {
    static constexpr cyi::GpuQueue queues[] = {
        {"Cyveyl.Graphics", false}, {"Cyveyl.AsyncCompute", false}, {"Cyveyl.Transfer", false}};
    const auto queue = static_cast<unsigned>(timing.queue);
    if (queue >= 3 || timing.endTicks < timing.startTicks || periodNs <= 0.0) return;
    const long double begin = static_cast<long double>(timing.startTicks) * periodNs;
    const long double end = static_cast<long double>(timing.endTicks) * periodNs;
    if (end >= static_cast<long double>(std::numeric_limits<std::uint64_t>::max())) return;
    // Vulkan timestamps are not CPU calibrated here. Do not invent CPU alignment or a frame ID.
    cyi::GpuZone(traceGpuSite(timing.name), &queues[queue], cyi::NoFrame,
                 static_cast<std::uint64_t>(begin), static_cast<std::uint64_t>(end));
}
} // namespace
#endif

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
    beginFrameDeferredReset();
    recordReset(cmd);
}

void GpuProfiler::beginFrameDeferredReset() {
    scopes_.clear();
    nextQuery_ = 0u;
}

void GpuProfiler::recordReset(rhi::CommandList& cmd) {
    if (queryPool_.valid() && maxQueries_ > 0u) {
        cmd.resetQueryPool(queryPool_, 0u, maxQueries_);
    }
}

u32 GpuProfiler::reserveScope(std::string_view passName, rhi::QueueType queue) {
    if (!queryPool_.valid() || nextQuery_ + 2u > maxQueries_) {
        return kInvalidIndex;
    }
    RecordedScope scope{};
    scope.name = std::string(passName);
    scope.queue = queue;
    scope.startQuery = nextQuery_++;
    scope.endQuery = nextQuery_++;
    scope.closed = false;
    const u32 idx = static_cast<u32>(scopes_.size());
    scopes_.push_back(std::move(scope));
    return idx;
}

void GpuProfiler::beginReservedScope(rhi::CommandList& cmd, u32 scope, std::string_view passName) {
    cmd.beginDebugLabel(passName);
    if (scope < scopes_.size() && queryPool_.valid()) {
        cmd.writeTimestamp(queryPool_, rhi::PipelineStage::TopOfPipe, scopes_[scope].startQuery);
    }
}

void GpuProfiler::endReservedScope(rhi::CommandList& cmd, u32 scope) {
    if (scope < scopes_.size() && queryPool_.valid()) {
        cmd.writeTimestamp(queryPool_, rhi::PipelineStage::BottomOfPipe, scopes_[scope].endQuery);
        scopes_[scope].closed = true;
    }
    cmd.endDebugLabel();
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
    CYVEYL_TRACE_SCOPE("Cyveyl.GpuProfiler.resolve");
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
            // kUnavailableTimestamp (~0) is never the minimum.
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
        // Recorded into a command list that was not submitted or has not completed (a frame that
        // failed): no timing rather than a made-up one.
        if (raw[s.startQuery] == rhi::kUnavailableTimestamp ||
            raw[s.endQuery] == rhi::kUnavailableTimestamp) {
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
#if CYVEYL_TRACE_ENABLED
        traceGpuTiming(t, periodNs);
#endif
        lastTimings_.push_back(std::move(t));
    }

    return lastTimings_;
}

namespace {

void appendJsonEscaped(std::ostringstream& oss, std::string_view text) {
    static constexpr char kHex[] = "0123456789abcdef";
    for (const char ch : text) {
        const auto uc = static_cast<unsigned char>(ch);
        if (ch == '"') {
            oss << "\\\"";
        } else if (ch == '\\') {
            oss << "\\\\";
        } else if (ch == '\n') {
            oss << "\\n";
        } else if (ch == '\r') {
            oss << "\\r";
        } else if (ch == '\t') {
            oss << "\\t";
        } else if (uc < 0x20u) {
            oss << "\\u00" << kHex[(uc >> 4u) & 0xFu] << kHex[uc & 0xFu];
        } else {
            oss << ch; // UTF-8 bytes >= 0x80 are valid JSON string content as-is
        }
    }
}

} // namespace

std::string GpuProfiler::exportChromeTraceJson() const {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(3);
    oss << "{\"traceEvents\":[";
    for (usize i = 0; i < lastTimings_.size(); ++i) {
        const auto& t = lastTimings_[i];
        if (i > 0) {
            oss << ",";
        }
        const f64 tsUs = t.startNs * 1e-3;
        const f64 durUs = t.durationMs * 1e3;
        oss << "{\"name\":\"";
        appendJsonEscaped(oss, t.name);
        oss << "\",\"cat\":\"gpu\",\"ph\":\"X\",\"pid\":1,\"tid\":"
            << static_cast<u32>(t.queue) << ",\"ts\":" << tsUs << ",\"dur\":" << durUs << "}";
    }
    oss << "]}";
    return oss.str();
}

} // namespace cyveyl::graph
