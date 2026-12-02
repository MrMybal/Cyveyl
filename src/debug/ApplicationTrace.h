#pragma once

#include "debug/Trace.h"
#include <cstdio>
#include <cstring>
#if CYVEYL_TRACE_ENABLED
#include <CyInsightLib/CyInsight.hpp>
#endif

namespace cyveyl::debug {

// Used only by Cyveyl's executable entry points. Library code never owns a session.
// Declare before the application objects so their producers stop before this session does.
class ApplicationTrace {
public:
    ApplicationTrace(int argc, char** argv) {
        const char* file = nullptr;
        bool live = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--trace") == 0) {
                if (i + 1 == argc || argv[i + 1][0] == '-') {
                    std::fprintf(stderr, "[Cyveyl trace] --trace requires a .cytrace output path\n");
                    return;
                }
                file = argv[++i];
            } else if (std::strcmp(argv[i], "--trace-live") == 0) {
                live = true;
            }
        }
        if (file == nullptr && !live) return;
#if CYVEYL_TRACE_ENABLED
        cyi::Config config;
        config.file = file != nullptr ? file : "";
        config.events_per_thread = 8192;
        config.live_event_capacity = 262144;
        std::string error;
        started_ = session_.Start(config, error);
        if (!started_) {
            std::fprintf(stderr, "[Cyveyl trace] %s (application continues)\n", error.c_str());
            return;
        }
        CYI_THREAD_NAME("Cyveyl.Main");
        std::printf("[Cyveyl trace] %s\n", file != nullptr ? file : "live collection");
#else
        std::fprintf(stderr, "[Cyveyl trace] Rebuild with -DCYVEYL_TRACE=ON to capture; application continues\n");
#endif
    }

    ~ApplicationTrace() {
#if CYVEYL_TRACE_ENABLED
        if (started_) {
            // Stop drains the collectors. Reading/printing is outside measured frame work.
            session_.Stop();
            try {
                const auto snapshot = session_.Read();
                std::printf("[Cyveyl trace] events=%llu dropped=%llu\n",
                            static_cast<unsigned long long>(snapshot.events),
                            static_cast<unsigned long long>(snapshot.dropped));
                if (!snapshot.error.empty())
                    std::fprintf(stderr, "[Cyveyl trace] %s\n", snapshot.error.c_str());
            } catch (...) {
                std::fprintf(stderr, "[Cyveyl trace] Could not read the final live snapshot\n");
            }
        }
#endif
    }
    ApplicationTrace(const ApplicationTrace&) = delete;
    ApplicationTrace& operator=(const ApplicationTrace&) = delete;

private:
#if CYVEYL_TRACE_ENABLED
    cyi::Session session_;
    bool started_ = false;
#endif
};

// Closes frame markers on early returns as well as normal loop completion.
class ApplicationTraceFrame {
public:
    explicit ApplicationTraceFrame(unsigned long long frame) {
#if CYVEYL_TRACE_ENABLED
        CYI_FRAME_BEGIN(frame);
#else
        (void)frame;
#endif
    }
    ~ApplicationTraceFrame() {
#if CYVEYL_TRACE_ENABLED
        CYI_FRAME_END();
#endif
    }
    ApplicationTraceFrame(const ApplicationTraceFrame&) = delete;
    ApplicationTraceFrame& operator=(const ApplicationTraceFrame&) = delete;
};

} // namespace cyveyl::debug
