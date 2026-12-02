#include "cyveyl/Cyveyl.h"
#include "debug/ApplicationTrace.h"
#include <CyInsightLib/Trace.hpp>
#include <filesystem>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>

namespace {
struct Visitor : cyi::TraceVisitor {
    std::set<std::string> scopes;
    unsigned begins = 0, ends = 0, frames = 0, completedFrames = 0, gpu = 0;
    bool dependencySite = false;
    void Site(const cyi::SiteInfo& site) override {
        scopes.insert(site.name);
        std::string file = site.file;
        std::replace(file.begin(), file.end(), '\\', '/');
        if (file.find("/Cyprism/") != std::string::npos ||
            file.find("/CySkalyr/") != std::string::npos ||
            file.find("/CySokl/") != std::string::npos)
            dependencySite = true;
    }
    void Event(const cyi::TraceEvent& event) override {
        if (event.kind == cyi::Kind::FrameBegin && event.frame == 42) ++begins;
        if (event.kind == cyi::Kind::FrameEnd && event.frame == 42) ++ends;
        if (event.kind == cyi::Kind::FrameBegin) ++frames;
        if (event.kind == cyi::Kind::FrameEnd) ++completedFrames;
        if (event.kind == cyi::Kind::GpuZone) {
            ++gpu;
            if (event.frame != cyi::NoFrame || !(event.flags & cyi::UnalignedGpu))
                dependencySite = true; // Also reject falsely calibrated/associated GPU events.
        }
    }
};
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--inspect") == 0) {
        Visitor visitor;
        cyi::TraceSummary summary;
        std::string error;
        if (!cyi::ReadTrace(argv[2], visitor, summary, error, false)) return 8;
        std::printf("Application capture: events=%llu frames=%u completed=%u GPU=%u dropped=%llu\n",
                    static_cast<unsigned long long>(summary.events), visitor.frames,
                    visitor.completedFrames, visitor.gpu,
                    static_cast<unsigned long long>(summary.dropped));
        return summary.complete && summary.dropped == 0 && visitor.frames != 0 &&
                       visitor.frames == visitor.completedFrames && visitor.gpu != 0 &&
                       !visitor.dependencySite &&
                       visitor.scopes.count("Cyveyl.Renderer.renderFrame") != 0 &&
                       visitor.scopes.count("Cyveyl.Frame.width") != 0 &&
                       visitor.scopes.count("Cyveyl.RenderGraph.passes") != 0
                   ? 0 : 9;
    }
    const std::string path = "cyveyl_trace_integration.cytrace";
    cyi::Session session; // The consumer owns the one session shared by all Cyveyl modules.
    cyi::Config config;
    config.file = path;
    config.background_thread = false;
    config.events_per_thread = 8192;
    std::string error;
    if (!session.Start(config, error)) return 1;
    {
        cyveyl::debug::ApplicationTraceFrame frame(42);
        // Actual entry points in RHI, RenderGraph and Core, including error-return paths.
        if (cyveyl::shader::ShaderSystem::inspectSpirv({})) return 2;
        if (cyveyl::scene::TextureManager::parseKtx2({})) return 3;
        cyveyl::graph::RenderGraph graph;
        if (!graph.compile().isOk()) return 4;
    }
    session.Pump();
    session.Stop();
    Visitor visitor;
    cyi::TraceSummary summary;
    if (!cyi::ReadTrace(path, visitor, summary, error, false)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 5;
    }
    for (const char* name : {"Cyveyl.ShaderSystem.inspectSpirv", "Cyveyl.TextureManager.parseKtx2",
                             "Cyveyl.RenderGraph.compile"}) {
        if (!visitor.scopes.count(name)) {
            std::fprintf(stderr, "Missing cross-module scope: %s\n", name);
            return 6;
        }
    }
    if (!summary.complete || summary.dropped != 0 || visitor.begins != 1 || visitor.ends != 1)
        return 7;
    std::printf("Cross-module capture complete: %llu events, balanced frame, no drops\n",
                static_cast<unsigned long long>(summary.events));
    return 0;
}
