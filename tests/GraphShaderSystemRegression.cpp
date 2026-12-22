// RenderGraph and ShaderSystem regressions (audit 2026-12-05).
//
// CPU (RenderGraph::compile(nullptr) + report(), ShaderSystem without a device):
//   - dead-pass culling follows production edges only: a dead pass that reads a resource a live
//     pass overwrites later stays dead, the real producers stay alive, and the ordering between
//     the remaining passes survives (layout transition taken over, cross-queue wait kept);
//   - an imported buffer with an explicit initial stage gets no Graphics-only source stage on the
//     AsyncCompute queue;
//   - hasAsyncComputeOverlap is false for a strictly sequential Graphics / AsyncCompute chain;
//   - slangc receives its arguments unchanged (include directory ending with a separator, spaces,
//     %NAME%, quotes in a define) and its temporary files are private to the process.
// GPU:
//   - the culled pass is not executed;
//   - a pass callback that throws leaves no transient resource in use in the pool and no reserved
//     profiler scope (execute() and executeMultiQueue(), sequential and parallel recording);
//   - the AsyncCompute import above runs without a validation error;
//   - hot-reload callbacks may register / unregister shaders, and see every reloaded handle.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] GraphShaderSystemRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

using namespace cyveyl;
using namespace cyveyl::graph;
namespace fs = std::filesystem;
using PS = rhi::PipelineStage;
using AF = rhi::AccessFlags;
using TL = rhi::TextureLayout;
using QT = rhi::QueueType;

rhi::BufferDesc smallBuffer() {
    rhi::BufferDesc bd{};
    bd.size = 256ull;
    bd.usage = rhi::BufferUsage::Storage;
    bd.registerBindless = false;
    return bd;
}

rhi::TextureDesc smallTexture() {
    rhi::TextureDesc td{};
    td.extent = {64u, 64u, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
               rhi::TextureUsage::ColorAttachment;
    td.registerBindless = false;
    return td;
}

u32 batchOfPass(const CompiledGraphReport& rep, u32 passIndex) {
    for (const auto& batch : rep.submissionBatches) {
        for (const u32 ei : batch.execIndices) {
            if (rep.executionOrder[ei] == passIndex) {
                return batch.batchIndex;
            }
        }
    }
    return kInvalidIndex;
}

// ---------------------------------------------------------------------------------------------
// Culling
// ---------------------------------------------------------------------------------------------
struct CullGraph {
    RenderGraph rg;
    u32 pWrite = 0u;
    u32 pDead = 0u;
    u32 pRewrite = 0u;
    u32 pConsume = 0u;
    bool ranWrite = false;
    bool ranDead = false;
    bool ranRewrite = false;
    bool ranConsume = false;
};

// WriteX -> DeadReaderOfX (its output is never used) -> RewriteX -> Consume (root). The only edge
// leaving the dead reader is reader -> next writer: it orders the passes, it produces nothing.
void buildCullGraph(CullGraph& g, rhi::BufferHandle outBuffer) {
    const rhi::BufferDesc bd = smallBuffer();
    const auto x = g.rg.createBuffer("X", bd);
    const auto y = g.rg.createBuffer("DeadOutput", bd);
    const auto out = g.rg.importBuffer("Out", outBuffer, bd);
    g.pWrite = g.rg.addPass(
        "WriteX", QT::Graphics,
        [&](PassBuilder& b) { b.writeBuffer(x, PS::ComputeShader, AF::ShaderWrite); },
        [&g](const RenderGraphContext&, rhi::CommandList&) { g.ranWrite = true; });
    g.pDead = g.rg.addPass(
        "DeadReaderOfX", QT::Graphics,
        [&](PassBuilder& b) {
            b.readBuffer(x, PS::ComputeShader, AF::ShaderRead);
            b.writeBuffer(y, PS::ComputeShader, AF::ShaderWrite);
        },
        [&g](const RenderGraphContext&, rhi::CommandList&) { g.ranDead = true; });
    g.pRewrite = g.rg.addPass(
        "RewriteX", QT::Graphics,
        [&](PassBuilder& b) {
            b.writeBuffer(x, PS::ComputeShader, AF::ShaderRead | AF::ShaderWrite);
        },
        [&g](const RenderGraphContext&, rhi::CommandList&) { g.ranRewrite = true; });
    g.pConsume = g.rg.addPass(
        "Consume", QT::Graphics,
        [&](PassBuilder& b) {
            b.readBuffer(x, PS::ComputeShader, AF::ShaderRead);
            b.writeBuffer(out, PS::ComputeShader, AF::ShaderWrite);
        },
        [&g](const RenderGraphContext&, rhi::CommandList&) { g.ranConsume = true; });
}

void testCullingIgnoresOrderingEdges() {
    CullGraph g;
    buildCullGraph(g, rhi::BufferHandle{1u, 1u});
    CYVEYL_CHECK(g.rg.compile(nullptr).isOk());
    const auto& rep = g.rg.report();
    CYVEYL_CHECK(rep.culledPasses.size() == 1u && rep.culledPasses[0] == g.pDead);
    // The partial rewrite needs the first write: both producers stay, in declaration order.
    CYVEYL_CHECK(rep.executionOrder.size() == 3u);
    if (rep.executionOrder.size() == 3u) {
        CYVEYL_CHECK(rep.executionOrder[0] == g.pWrite);
        CYVEYL_CHECK(rep.executionOrder[1] == g.pRewrite);
        CYVEYL_CHECK(rep.executionOrder[2] == g.pConsume);
    }
}

// A dead pass that only changed the layout of a texture is culled; the live reader after it then
// makes the transition itself and still depends on the real writer.
void testCulledTransitionReader() {
    RenderGraph rg;
    const auto t = rg.createTexture("T", smallTexture());
    const auto u = rg.createTexture("DeadOutput", smallTexture());
    const auto out = rg.importBuffer("Out", rhi::BufferHandle{1u, 1u}, smallBuffer());
    const u32 pWrite = rg.addPass(
        "WriteT", QT::Graphics, [&](PassBuilder& b) { b.writeColorAttachment(t); }, nullptr);
    const u32 pDead = rg.addPass(
        "DeadSampler", QT::Graphics,
        [&](PassBuilder& b) {
            b.readSampledTexture(t);
            b.writeColorAttachment(u);
        },
        nullptr);
    const u32 pLive = rg.addPass(
        "LiveSampler", QT::Graphics,
        [&](PassBuilder& b) {
            b.readSampledTexture(t);
            b.writeBuffer(out, PS::FragmentShader, AF::ShaderWrite);
        },
        nullptr);
    CYVEYL_CHECK(rg.compile(nullptr).isOk());
    const auto& rep = rg.report();
    CYVEYL_CHECK(rep.culledPasses.size() == 1u && rep.culledPasses[0] == pDead);
    CYVEYL_CHECK(rep.executionOrder.size() == 2u);
    if (rep.executionOrder.size() == 2u) {
        CYVEYL_CHECK(rep.executionOrder[0] == pWrite && rep.executionOrder[1] == pLive);
    }
    bool transitionByLiveReader = false;
    for (const auto& plan : rep.passBarriers) {
        if (plan.passIndex != pLive) {
            continue;
        }
        for (const auto& tb : plan.barriers.textureBarriers) {
            if (tb.texture.index == t.index && tb.oldLayout == TL::ColorAttachment &&
                tb.newLayout == TL::ShaderReadOnly) {
                transitionByLiveReader = true;
            }
        }
    }
    CYVEYL_CHECK(transitionByLiveReader);
}

// Culling the transition reader must not lose the ordering it carried: the AsyncCompute reader
// now changes the layout itself, so it still waits for the Graphics reader of the old layout.
void testCulledReaderKeepsCrossQueueOrder() {
    RenderGraph rg;
    const auto t = rg.createTexture("T", smallTexture());
    const auto u = rg.createTexture("DeadOutput", smallTexture());
    rg.addPass(
        "WriteT", QT::Graphics, [&](PassBuilder& b) { b.writeStorageTexture(t); }, nullptr);
    const u32 pOldLayoutReader = rg.addPass(
        "ReadGeneral", QT::Graphics,
        [&](PassBuilder& b) {
            b.readTexture(t, PS::ComputeShader, AF::ShaderRead, TL::General);
            b.setSideEffect();
        },
        nullptr);
    const u32 pDead = rg.addPass(
        "DeadSampler", QT::Graphics,
        [&](PassBuilder& b) {
            b.readSampledTexture(t, PS::ComputeShader);
            b.writeStorageTexture(u);
        },
        nullptr);
    const u32 pAsync = rg.addPass(
        "AsyncSampler", QT::AsyncCompute,
        [&](PassBuilder& b) {
            b.readSampledTexture(t, PS::ComputeShader);
            b.setSideEffect();
        },
        nullptr);
    CYVEYL_CHECK(rg.compile(nullptr).isOk());
    const auto& rep = rg.report();
    CYVEYL_CHECK(rep.culledPasses.size() == 1u && rep.culledPasses[0] == pDead);
    const u32 bOld = batchOfPass(rep, pOldLayoutReader);
    const u32 bAsync = batchOfPass(rep, pAsync);
    CYVEYL_CHECK(bOld != kInvalidIndex && bAsync != kInvalidIndex && bOld < bAsync);
    bool waits = false;
    for (const auto& edge : rep.crossQueueSyncs) {
        if (edge.signalBatchIndex == bOld && edge.waitBatchIndex == bAsync) {
            waits = true;
        }
    }
    CYVEYL_CHECK(waits);
}

// ---------------------------------------------------------------------------------------------
// RHI B6: a layout transition right after the other queue used the texture is ordered by the wait of
// the semaphore: its barrier starts from the stages of that wait, not from no stage at all.
// ---------------------------------------------------------------------------------------------
void testTransitionAfterOtherQueue() {
    for (const bool asyncFirst : {true, false}) {
        RenderGraph rg;
        const auto t = rg.createTexture("T", smallTexture());
        rg.addPass(
            "Write", asyncFirst ? QT::AsyncCompute : QT::Graphics,
            [&](PassBuilder& b) { b.writeStorageTexture(t, PS::ComputeShader); }, nullptr);
        const u32 pRead = rg.addPass(
            "Sample", asyncFirst ? QT::Graphics : QT::AsyncCompute,
            [&](PassBuilder& b) {
                b.readSampledTexture(t, PS::ComputeShader);
                b.setSideEffect();
            },
            nullptr);
        CYVEYL_CHECK(rg.compile(nullptr).isOk());
        const auto& rep = rg.report();
        const u32 waitingBatch = batchOfPass(rep, pRead);
        CYVEYL_CHECK(waitingBatch != kInvalidIndex && rep.crossQueueSyncs.size() == 1u);
        u32 transitions = 0u;
        for (const auto& batch : rep.submissionBatches) {
            for (const auto& pass : batch.passBarriers) {
                for (const auto& b : pass.textureBarriers) {
                    if (b.oldLayout != TL::General || b.newLayout != TL::ShaderReadOnly) {
                        continue;
                    }
                    ++transitions;
                    // On the queue that wrote, from the write; on the other one, from its wait
                    const bool linked = batch.batchIndex == waitingBatch
                                            ? b.srcStage == PS::AllCommands
                                            : b.srcStage == PS::ComputeShader;
                    CYVEYL_CHECK(linked);
                }
            }
        }
        CYVEYL_CHECK(transitions == 1u);
    }
}

// ---------------------------------------------------------------------------------------------
// Rendu B10: what a shader writes, it may read as well (an image blended with its history, a
// counter): the barrier makes the previous content visible to its reads too
// ---------------------------------------------------------------------------------------------
void testShaderWriteSeesThePreviousContent() {
    RenderGraph rg;
    const auto t = rg.createTexture("History", smallTexture());
    const auto b = rg.createBuffer("Counter", smallBuffer());
    rg.addPass(
        "Clear", QT::Graphics,
        [&](PassBuilder& p) {
            p.writeTexture(t, PS::Transfer, AF::TransferWrite, TL::General);
            p.writeBuffer(b, PS::Transfer, AF::TransferWrite);
        },
        nullptr);
    const u32 blend = rg.addPass(
        "Blend", QT::Graphics,
        [&](PassBuilder& p) {
            p.writeStorageTexture(t, PS::ComputeShader);
            p.writeBuffer(b, PS::ComputeShader, AF::ShaderWrite);
            p.setSideEffect();
        },
        nullptr);
    CYVEYL_CHECK(rg.compile(nullptr).isOk());
    u32 seen = 0u;
    const auto readable = [&](AF access) {
        ++seen;
        CYVEYL_CHECK(rhi::hasAnyFlag(access, AF::ShaderRead));
        CYVEYL_CHECK(rhi::hasAnyFlag(access, AF::ShaderWrite));
    };
    for (const auto& batch : rg.report().submissionBatches) {
        for (usize i = 0u; i < batch.execIndices.size(); ++i) {
            if (rg.report().executionOrder[batch.execIndices[i]] != blend) {
                continue;
            }
            const auto& pass = batch.passBarriers[i];
            for (const auto& x : pass.textureBarriers) {
                readable(x.dstAccess);
            }
            for (const auto& x : pass.bufferBarriers) {
                readable(x.dstAccess);
            }
        }
    }
    CYVEYL_CHECK(seen == 2u);
}

// ---------------------------------------------------------------------------------------------
// Imported buffer with an explicit initial state, first used on AsyncCompute
// ---------------------------------------------------------------------------------------------
void addAsyncImportPass(RenderGraph& rg, rhi::BufferHandle buffer) {
    const auto ib = rg.importBuffer("PreviousFrame", buffer, smallBuffer(), PS::FragmentShader,
                                    AF::ShaderWrite);
    rg.addPass(
        "AsyncRead", QT::AsyncCompute,
        [&](PassBuilder& b) {
            b.readBuffer(ib, PS::ComputeShader, AF::ShaderRead);
            b.setSideEffect();
        },
        [](const RenderGraphContext&, rhi::CommandList&) {});
}

void testImportedBufferOnAsyncCompute() {
    {
        RenderGraph rg;
        addAsyncImportPass(rg, rhi::BufferHandle{3u, 1u});
        CYVEYL_CHECK(rg.compile(nullptr).isOk());
        bool sawAsyncBatch = false;
        bool conservative = false;
        for (const auto& batch : rg.report().submissionBatches) {
            if (batch.queue != QT::AsyncCompute) {
                continue;
            }
            sawAsyncBatch = true;
            for (const auto& barriers : batch.passBarriers) {
                // FragmentShader is not a stage of a compute queue family.
                for (const auto& bb : barriers.bufferBarriers) {
                    CYVEYL_CHECK(!hasAnyFlag(bb.srcStage, PS::FragmentShader));
                }
                for (const auto& mb : barriers.memoryBarriers) {
                    CYVEYL_CHECK(!hasAnyFlag(mb.srcStage, PS::FragmentShader));
                    if (mb.srcStage == PS::AllCommands && mb.srcAccess == AF::MemoryWrite) {
                        conservative = true;
                    }
                }
            }
        }
        CYVEYL_CHECK(sawAsyncBatch);
        CYVEYL_CHECK(conservative);
    }
    {
        // On the Graphics queue the declared state is still used as is.
        RenderGraph rg;
        const auto ib = rg.importBuffer("PreviousFrame", rhi::BufferHandle{3u, 1u}, smallBuffer(),
                                        PS::FragmentShader, AF::ShaderWrite);
        const auto other = rg.importBuffer("Other", rhi::BufferHandle{4u, 1u}, smallBuffer());
        const u32 pGfx = rg.addPass(
            "GraphicsRead", QT::Graphics,
            [&](PassBuilder& b) {
                b.readBuffer(ib, PS::ComputeShader, AF::ShaderRead);
                b.setSideEffect();
            },
            nullptr);
        rg.addPass(
            "AsyncOther", QT::AsyncCompute,
            [&](PassBuilder& b) { b.writeBuffer(other, PS::ComputeShader, AF::ShaderWrite); },
            nullptr);
        CYVEYL_CHECK(rg.compile(nullptr).isOk());
        const auto& rep = rg.report();
        bool precise = false;
        for (const auto& batch : rep.submissionBatches) {
            for (usize i = 0; i < batch.execIndices.size(); ++i) {
                if (rep.executionOrder[batch.execIndices[i]] != pGfx) {
                    continue;
                }
                for (const auto& bb : batch.passBarriers[i].bufferBarriers) {
                    if (bb.buffer.index == ib.index && bb.srcStage == PS::FragmentShader &&
                        bb.srcAccess == AF::ShaderWrite) {
                        precise = true;
                    }
                }
            }
        }
        CYVEYL_CHECK(precise);
    }
}

// ---------------------------------------------------------------------------------------------
// hasAsyncComputeOverlap
// ---------------------------------------------------------------------------------------------
void testAsyncOverlapIsTransitive() {
    {
        // Graphics -> AsyncCompute -> Graphics -> AsyncCompute, each waiting for the previous one:
        // the last compute batch waits for the first Graphics batch through the two others.
        RenderGraph rg;
        const rhi::BufferDesc bd = smallBuffer();
        const auto b0 = rg.createBuffer("B0", bd);
        const auto b1 = rg.createBuffer("B1", bd);
        const auto b2 = rg.createBuffer("B2", bd);
        rg.addPass(
            "G0", QT::Graphics,
            [&](PassBuilder& b) { b.writeBuffer(b0, PS::ComputeShader, AF::ShaderWrite); },
            nullptr);
        rg.addPass(
            "C1", QT::AsyncCompute,
            [&](PassBuilder& b) {
                b.readBuffer(b0, PS::ComputeShader, AF::ShaderRead);
                b.writeBuffer(b1, PS::ComputeShader, AF::ShaderWrite);
            },
            nullptr);
        rg.addPass(
            "G2", QT::Graphics,
            [&](PassBuilder& b) {
                b.readBuffer(b1, PS::ComputeShader, AF::ShaderRead);
                b.writeBuffer(b2, PS::ComputeShader, AF::ShaderWrite);
            },
            nullptr);
        rg.addPass(
            "C3", QT::AsyncCompute,
            [&](PassBuilder& b) {
                b.readBuffer(b2, PS::ComputeShader, AF::ShaderRead);
                b.setSideEffect();
            },
            nullptr);
        CYVEYL_CHECK(rg.compile(nullptr).isOk());
        CYVEYL_CHECK(rg.report().submissionBatches.size() == 4u);
        CYVEYL_CHECK(rg.report().asyncComputePassCount == 2u);
        CYVEYL_CHECK(!rg.report().hasAsyncComputeOverlap);
    }
    {
        // Two independent passes do overlap.
        RenderGraph rg;
        rg.addPass(
            "G", QT::Graphics, [&](PassBuilder& b) { b.setSideEffect(); }, nullptr);
        rg.addPass(
            "C", QT::AsyncCompute, [&](PassBuilder& b) { b.setSideEffect(); }, nullptr);
        CYVEYL_CHECK(rg.compile(nullptr).isOk());
        CYVEYL_CHECK(rg.report().hasAsyncComputeOverlap);
    }
}

// ---------------------------------------------------------------------------------------------
// slangc command line and temporary files
// ---------------------------------------------------------------------------------------------
std::string readEnv(const char* name, bool& isSet) {
#if defined(_MSC_VER)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        std::string val(buf);
        std::free(buf);
        isSet = true;
        return val;
    }
    isSet = false;
    return {};
#else
    const char* v = std::getenv(name);
    isSet = (v != nullptr);
    return isSet ? std::string(v) : std::string{};
#endif
}

void writeEnv(const char* name, const std::string& value, bool set) {
#if defined(_WIN32)
    _putenv_s(name, set ? value.c_str() : ""); // an empty value removes the variable
#else
    if (set) {
        setenv(name, value.c_str(), 1);
    } else {
        unsetenv(name);
    }
#endif
}

// Points the temporary directory of this process at `dir` for its lifetime.
class ScopedTempDir {
public:
    explicit ScopedTempDir(const fs::path& dir) {
        for (usize i = 0; i < kCount; ++i) {
            saved_[i] = readEnv(kNames[i], wasSet_[i]);
            writeEnv(kNames[i], dir.string(), true);
        }
    }
    ~ScopedTempDir() {
        for (usize i = 0; i < kCount; ++i) {
            writeEnv(kNames[i], saved_[i], wasSet_[i]);
        }
    }
    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;

private:
#if defined(_WIN32)
    static constexpr usize kCount = 2u;
    static constexpr const char* kNames[kCount] = {"TMP", "TEMP"};
#else
    static constexpr usize kCount = 1u;
    static constexpr const char* kNames[kCount] = {"TMPDIR"};
#endif
    std::string saved_[kCount];
    bool wasSet_[kCount] = {};
};

void writeText(const fs::path& path, const std::string& text) {
    std::ofstream ofs(path, std::ios::binary);
    ofs << text;
}

std::string readText(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

usize countEntries(const fs::path& dir) {
    usize n = 0u;
    std::error_code ec;
    for (auto it = fs::directory_iterator(dir, ec); !ec && it != fs::directory_iterator();
         it.increment(ec)) {
        ++n;
    }
    return n;
}

void testSlangcArgumentsAndTempFiles(const fs::path& work) {
    shader::ShaderSystem shaderSys(nullptr);
    if (!shaderSys.hasSlangCompiler() && !shaderSys.hasInProcessSlangRuntime()) {
        std::printf("[INFO] No Slang compiler: command line and temp file checks not run\n");
        return;
    }

    // What another Cyveyl process could have in the shared temporary directory: the names the
    // first compiles of a process used when the name only held a per-process counter.
    const fs::path tmp = work / "tmp";
    const std::string foreign = "owned by another process";
    constexpr u32 kForeignCount = 8u;
    std::error_code ec;
    fs::create_directories(tmp, ec);
    for (u32 i = 0u; i < kForeignCount; ++i) {
        writeText(tmp / ("cyveyl_slang_" + std::to_string(i) + ".spv"), foreign);
        writeText(tmp / ("cyveyl_slang_" + std::to_string(i) + ".log"), foreign);
    }

    // Source and include directories with spaces; one include directory is given with a trailing
    // separator, the other is literally named like an environment variable reference.
    const fs::path srcDir = work / "src dir";
    const fs::path incTrailing = work / "inc one";
    const fs::path incPercent = work / "%TEMP%";
    fs::create_directories(srcDir, ec);
    fs::create_directories(incTrailing, ec);
    fs::create_directories(incPercent, ec);
    writeText(incTrailing / "IncA.slang", "static const int kIncA = 1;\n");
    writeText(incPercent / "IncB.slang", "static const int kIncB = 2;\n");
    writeText(srcDir / "Main.slang",
              "#include \"IncA.slang\"\n"
              "#include \"IncB.slang\"\n"
              "[shader(\"compute\")]\n"
              "[numthreads(1, 1, 1)]\n"
              "void csMain(uint3 id : SV_DispatchThreadID)\n"
              "{\n"
              "    int sum = kIncA + kIncB + CYVEYL_T_VALUE;\n"
              "}\n");
    writeText(srcDir / "Broken.slang",
              "[shader(\"compute\")]\n"
              "[numthreads(1, 1, 1)]\n"
              "void csMain() { this is not slang }\n");

    fs::path::string_type trailing = incTrailing.native();
    trailing.push_back(fs::path::preferred_separator);

    shader::ShaderCompileRequest req{};
    req.sourcePath = srcDir / "Main.slang";
    req.entryPoint = "csMain";
    req.stage = rhi::ShaderStage::Compute;
    req.includeDirs = {fs::path(trailing), incPercent};
    req.defines = {"CYVEYL_T_VALUE=(1 + 2)", "CYVEYL_T_TEXT=\"a b\""};

    {
        const ScopedTempDir scopedTemp(tmp);
        for (u32 i = 0u; i < 3u; ++i) {
            auto compiled = shaderSys.compileSlangFile(req);
            CYVEYL_CHECK(compiled.hasValue());
            if (!compiled) {
                std::fprintf(stderr, "[FAIL] compileSlangFile: %s\n",
                             compiled.status().message.c_str());
                continue;
            }
            bool hasEntry = false;
            for (const auto& ep : compiled.value().reflection.entryPoints) {
                hasEntry = hasEntry ||
                           (ep.name == "csMain" && ep.stage == rhi::ShaderStage::Compute);
            }
            CYVEYL_CHECK(hasEntry);
        }

        // A failing compile reports the compiler's diagnostics and cleans up as well.
        shader::ShaderCompileRequest broken = req;
        broken.sourcePath = srcDir / "Broken.slang";
        auto failed = shaderSys.compileSlangFile(broken);
        CYVEYL_CHECK(!failed.hasValue());
        CYVEYL_CHECK(failed.code() == StatusCode::ShaderCompileFailed);
        CYVEYL_CHECK(failed.status().message.find("Broken.slang") != std::string::npos);
        // The start of the message names the compiler that ran (slangc or libslang).
        const std::string& message = failed.status().message;
        std::printf("[INFO] Broken shader rejected: %.*s\n",
                    static_cast<int>(std::min<usize>(message.find(" for "), 60u)),
                    message.c_str());
    }

    // The other process's files are untouched and this process left nothing behind.
    for (u32 i = 0u; i < kForeignCount; ++i) {
        CYVEYL_CHECK(readText(tmp / ("cyveyl_slang_" + std::to_string(i) + ".spv")) == foreign);
        CYVEYL_CHECK(readText(tmp / ("cyveyl_slang_" + std::to_string(i) + ".log")) == foreign);
    }
    CYVEYL_CHECK(countEntries(tmp) == 2u * kForeignCount);
}

// ---------------------------------------------------------------------------------------------
// GPU
// ---------------------------------------------------------------------------------------------
struct ThrowGraph {
    RenderGraph rg;
    bool throwInConsume = true;
    u32 ran = 0u;
};

// Produce (transient texture + buffer) -> Consume (root, throws on demand) and, optionally, an
// independent AsyncCompute pass so the graph has more than one submission batch.
void buildThrowGraph(ThrowGraph& g, TransientResourcePool* pool, bool withAsyncPass) {
    g.rg.setTransientResourcePool(pool);
    const auto t = g.rg.createTexture("T", smallTexture());
    const auto x = g.rg.createBuffer("X", smallBuffer());
    g.rg.addPass(
        "Produce", QT::Graphics,
        [&](PassBuilder& b) {
            b.writeStorageTexture(t);
            b.writeBuffer(x, PS::ComputeShader, AF::ShaderWrite);
        },
        [&g](const RenderGraphContext&, rhi::CommandList&) { ++g.ran; });
    g.rg.addPass(
        "Consume", QT::Graphics,
        [&](PassBuilder& b) {
            b.readSampledTexture(t, PS::ComputeShader);
            b.readBuffer(x, PS::ComputeShader, AF::ShaderRead);
            b.setSideEffect();
        },
        [&g](const RenderGraphContext&, rhi::CommandList&) {
            ++g.ran;
            if (g.throwInConsume) {
                throw std::runtime_error("pass callback failure");
            }
        });
    if (withAsyncPass) {
        const auto z = g.rg.createBuffer("Z", smallBuffer());
        g.rg.addPass(
            "AsyncSide", QT::AsyncCompute,
            [&](PassBuilder& b) {
                b.writeBuffer(z, PS::ComputeShader, AF::ShaderWrite);
                b.setSideEffect();
            },
            [](const RenderGraphContext&, rhi::CommandList&) {});
    }
}

bool poolIsIdle(const TransientResourcePool& pool) {
    const TransientPoolStats s = pool.stats();
    return s.inUseMemoryBlocks == 0u && s.inUseBuffers == 0u;
}

void testCulledPassNotExecuted(rhi::Device& device, rhi::BufferHandle outBuffer) {
    CullGraph g;
    buildCullGraph(g, outBuffer);
    CYVEYL_CHECK(g.rg.compile(&device).isOk());
    auto cmdRes = device.beginCommandList(QT::Graphics);
    CYVEYL_CHECK(cmdRes.hasValue());
    if (!cmdRes) {
        return;
    }
    auto execRes = g.rg.execute(device, *cmdRes.value());
    CYVEYL_CHECK(execRes.hasValue());
    CYVEYL_CHECK(device.submitAndWait(cmdRes.takeValue()).isOk());
    if (execRes) {
        execRes.value().release(device);
    }
    CYVEYL_CHECK(g.ranWrite && g.ranRewrite && g.ranConsume);
    CYVEYL_CHECK(!g.ranDead);
}

void testThrowingPassCallback(rhi::Device& device) {
    TransientResourcePool pool(device);
    GpuProfiler profiler;
    CYVEYL_CHECK(profiler.initialize(device, 16u).isOk());

    // execute(): the caller drops the command list, the graph gives the transients back.
    {
        ThrowGraph g;
        buildThrowGraph(g, &pool, false);
        CYVEYL_CHECK(g.rg.compile(&device).isOk());
        bool caught = false;
        {
            auto cmdRes = device.beginCommandList(QT::Graphics);
            CYVEYL_CHECK(cmdRes.hasValue());
            if (cmdRes) {
                try {
                    auto execRes = g.rg.execute(device, *cmdRes.value(), &profiler);
                    CYVEYL_CHECK(!execRes.hasValue());
                    if (execRes) {
                        execRes.value().release(device);
                    }
                } catch (const std::runtime_error&) {
                    caught = true;
                }
            }
        }
        CYVEYL_CHECK(caught);
        CYVEYL_CHECK(g.ran == 2u);
        CYVEYL_CHECK(poolIsIdle(pool));
    }

    // executeMultiQueue(), sequential recording: a good frame, then the same graph throwing.
    {
        ThrowGraph g;
        buildThrowGraph(g, &pool, false);
        CYVEYL_CHECK(g.rg.compile(&device).isOk());

        g.throwInConsume = false;
        auto okRes = g.rg.executeMultiQueue(device, &profiler);
        CYVEYL_CHECK(okRes.hasValue());
        if (okRes) {
            CYVEYL_CHECK(okRes.value().waitAll(device).isOk());
            okRes.value().transients.release(device);
        }
        auto timings = profiler.resolve();
        CYVEYL_CHECK(timings.hasValue() && timings.value().size() == 2u);
        CYVEYL_CHECK(poolIsIdle(pool));

        g.throwInConsume = true;
        bool caught = false;
        try {
            auto badRes = g.rg.executeMultiQueue(device, &profiler);
            CYVEYL_CHECK(!badRes.hasValue());
            if (badRes) {
                (void)badRes.value().waitAll(device);
                badRes.value().transients.release(device);
            }
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CYVEYL_CHECK(caught);
        CYVEYL_CHECK(poolIsIdle(pool));
        // No scope of the aborted frame is left: its queries were never written by the GPU.
        auto afterFailure = profiler.resolve();
        CYVEYL_CHECK(afterFailure.hasValue() && afterFailure.value().empty());
    }

    // executeMultiQueue(), parallel recording (several batches with a dedicated compute queue).
    {
        ThrowGraph g;
        buildThrowGraph(g, &pool, true);
        CYVEYL_CHECK(g.rg.compile(&device).isOk());
        bool caught = false;
        try {
            auto badRes = g.rg.executeMultiQueue(device, &profiler, {}, true);
            CYVEYL_CHECK(!badRes.hasValue());
            if (badRes) {
                (void)badRes.value().waitAll(device);
                badRes.value().transients.release(device);
            }
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CYVEYL_CHECK(caught);
        CYVEYL_CHECK(poolIsIdle(pool));
        auto afterFailure = profiler.resolve();
        CYVEYL_CHECK(afterFailure.hasValue() && afterFailure.value().empty());
    }

    CYVEYL_CHECK(device.waitIdle().isOk());
    profiler.shutdown();
}

void testAsyncImportOnDevice(rhi::Device& device, rhi::BufferHandle buffer) {
    if (!device.capabilities().hasDedicatedComputeQueue) {
        std::printf("[INFO] No dedicated compute queue: AsyncCompute import not run on the GPU\n");
        return;
    }
    const u64 errorsBefore = device.validationErrorCount();
    RenderGraph rg;
    addAsyncImportPass(rg, buffer);
    CYVEYL_CHECK(rg.compile(&device).isOk());
    auto res = rg.executeMultiQueue(device);
    CYVEYL_CHECK(res.hasValue());
    if (res) {
        CYVEYL_CHECK(res.value().waitAll(device).isOk());
        res.value().transients.release(device);
    }
    CYVEYL_CHECK(device.validationErrorCount() == errorsBefore);
}

void touchLater(const fs::path& file, const std::string& text) {
    // Rewrite, then move the write time two seconds past the previous one (a short sleep alone can
    // leave the same time stamp).
    std::error_code ec;
    const auto before = fs::last_write_time(file, ec);
    writeText(file, text);
    if (!ec) {
        fs::last_write_time(file, before + std::chrono::seconds(2), ec);
    }
    CYVEYL_CHECK(!ec);
}

void testHotReloadCallbacks(rhi::Device& device, const fs::path& work) {
    shader::ShaderSystem shaderSys(&device);
    if (!shaderSys.hasSlangCompiler() && !shaderSys.hasInProcessSlangRuntime()) {
        std::printf("[INFO] No Slang compiler: hot-reload checks not run\n");
        return;
    }
    const std::string v1 = "[shader(\"compute\")][numthreads(1,1,1)] void csHot() {}\n";
    const std::string v2 =
        "[shader(\"compute\")][numthreads(4,1,1)] void csHot(uint3 id : SV_DispatchThreadID) {}\n";
    const fs::path fileA = work / "HotA.slang";
    const fs::path fileB = work / "HotB.slang";
    const fs::path fileNew = work / "HotNew.slang";
    writeText(fileA, v1);
    writeText(fileB, v1);
    writeText(fileNew, v1);

    auto request = [](const fs::path& file) {
        shader::ShaderCompileRequest req{};
        req.sourcePath = file;
        req.entryPoint = "csHot";
        req.stage = rhi::ShaderStage::Compute;
        return req;
    };

    rhi::ShaderHandle initialA{};
    rhi::ShaderHandle initialB{};
    u32 callsA = 0u;
    u32 callsB = 0u;
    bool aSawReloadedB = false;
    bool bSawReloadedA = false;
    bool registeredFromCallback = true;

    // A's callback changes the registry while the poll is running: it removes its own entry and
    // adds new ones.
    auto resA = shaderSys.registerShader(
        "HotA", request(fileA), [&](std::string_view, rhi::ShaderHandle h) {
            ++callsA;
            CYVEYL_CHECK(h.valid());
            aSawReloadedB = shaderSys.getShader("HotB") != initialB;
            shaderSys.unregisterShader("HotA");
            for (u32 i = 0u; i < 3u; ++i) {
                auto added =
                    shaderSys.registerShader("HotNew" + std::to_string(i), request(fileNew));
                registeredFromCallback = registeredFromCallback && added.hasValue();
            }
        });
    auto resB = shaderSys.registerShader(
        "HotB", request(fileB), [&](std::string_view, rhi::ShaderHandle h) {
            ++callsB;
            CYVEYL_CHECK(h.valid());
            bSawReloadedA = shaderSys.getShader("HotA") != initialA;
        });
    CYVEYL_CHECK(resA.hasValue() && resB.hasValue());
    if (!resA || !resB) {
        return;
    }
    initialA = resA.value();
    initialB = resB.value();

    touchLater(fileA, v2);
    touchLater(fileB, v2);
    auto pollRes = shaderSys.pollHotReload();
    CYVEYL_CHECK(pollRes.hasValue() && pollRes.value() == 2u);
    CYVEYL_CHECK(callsA == 1u && callsB == 1u);
    // Every modified shader is replaced before the first callback runs: a callback that rebuilds a
    // pipeline from several shaders never mixes old and new modules.
    CYVEYL_CHECK(aSawReloadedB);
    CYVEYL_CHECK(bSawReloadedA);
    CYVEYL_CHECK(registeredFromCallback);
    CYVEYL_CHECK(!shaderSys.getShader("HotA").valid());
    CYVEYL_CHECK(shaderSys.getShader("HotB").valid() && shaderSys.getShader("HotB") != initialB);
    CYVEYL_CHECK(shaderSys.getShader("HotNew0").valid() && shaderSys.getShader("HotNew2").valid());

    auto again = shaderSys.pollHotReload();
    CYVEYL_CHECK(again.hasValue() && again.value() == 0u);
    CYVEYL_CHECK(callsA == 1u && callsB == 1u);
    shaderSys.clear();
}

int runGpu(const fs::path& work) {
    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylGraphShaderSystemRegression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    devDesc.preferDiscreteGpu = true;
    cyveyl::test::applyValidationPolicy(devDesc);

    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[FAIL] createVulkanDevice failed: %s (%s)\n",
                     statusCodeName(devRes.code()), devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();
    std::printf("[INFO] GPU: %s (AsyncCompute=%d)\n", device->capabilities().deviceName.c_str(),
                static_cast<int>(device->capabilities().hasDedicatedComputeQueue));

    rhi::BufferDesc bd = smallBuffer();
    bd.debugName = "Cyveyl.GraphRegressionBuffer";
    auto bufRes = device->createBuffer(bd);
    CYVEYL_CHECK(bufRes.hasValue());
    if (bufRes) {
        testCulledPassNotExecuted(*device, bufRes.value());
        testThrowingPassCallback(*device);
        testAsyncImportOnDevice(*device, bufRes.value());
        testHotReloadCallbacks(*device, work);
        device->destroyBuffer(bufRes.value());
    }
    CYVEYL_CHECK(device->waitIdle().isOk());

    const u64 valErrors = device->validationErrorCount();
    const u64 valWarnings = device->validationWarningCount();
    std::printf("[INFO] Vulkan Validation summary: enabled=%d errors=%llu warnings=%llu\n",
                static_cast<int>(device->validationEnabled()),
                static_cast<unsigned long long>(valErrors),
                static_cast<unsigned long long>(valWarnings));
    CYVEYL_CHECK(valErrors == 0ull);
    CYVEYL_CHECK(valWarnings == 0ull);
    device.reset();
    return 0;
}

} // namespace

int main() {
    // Private work directory: nothing here is shared with another test process.
    const auto uniqueTag = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path work =
        fs::temp_directory_path() / ("cyveyl_graph_shader_regression_" + std::to_string(uniqueTag));
    std::error_code ec;
    fs::create_directories(work, ec);

    testCullingIgnoresOrderingEdges();
    testCulledTransitionReader();
    testCulledReaderKeepsCrossQueueOrder();
    testTransitionAfterOtherQueue();
    testShaderWriteSeesThePreviousContent();
    testImportedBufferOnAsyncCompute();
    testAsyncOverlapIsTransitive();
    testSlangcArgumentsAndTempFiles(work);

    // The CPU contracts are reported even when the GPU part is skipped.
    const int gpuResult = runGpu(work);
    fs::remove_all(work, ec);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl GraphShaderSystemRegression FAILED (%d failures)\n",
                     gFailures);
        return 1;
    }
    if (gpuResult != 0) {
        return gpuResult;
    }
    std::printf("Cyveyl GraphShaderSystemRegression PASSED\n");
    return 0;
}
