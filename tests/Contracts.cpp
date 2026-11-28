#include "cyveyl/Cyveyl.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] Contracts.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

void testCoreVersionTypesAndStatus() {
    const auto v = cyveyl::libraryVersion();
    CYVEYL_CHECK(v.major == CYVEYL_VERSION_MAJOR);
    CYVEYL_CHECK(v.minor == CYVEYL_VERSION_MINOR);
    CYVEYL_CHECK(v.patch == CYVEYL_VERSION_PATCH);
    CYVEYL_CHECK(std::strcmp(cyveyl::versionString(), "0.1.0") == 0);

    CYVEYL_CHECK(cyveyl::isPowerOfTwo(256ull));
    CYVEYL_CHECK(!cyveyl::isPowerOfTwo(300ull));
    CYVEYL_CHECK(cyveyl::alignUp(17ull, 16ull) == 32ull);
    CYVEYL_CHECK(cyveyl::alignUp(64ull, 64ull) == 64ull);

    cyveyl::rhi::BufferHandle invalid{};
    CYVEYL_CHECK(!invalid.valid());
    CYVEYL_CHECK(!static_cast<bool>(invalid));
    cyveyl::rhi::BufferHandle valid{3u, 1u};
    CYVEYL_CHECK(valid.valid());
    CYVEYL_CHECK(static_cast<bool>(valid));

    auto usage = cyveyl::rhi::BufferUsage::Storage | cyveyl::rhi::BufferUsage::ShaderDeviceAddress;
    CYVEYL_CHECK(cyveyl::hasAllFlags(usage, cyveyl::rhi::BufferUsage::Storage));
    CYVEYL_CHECK(cyveyl::hasAnyFlag(usage, cyveyl::rhi::BufferUsage::ShaderDeviceAddress));
    CYVEYL_CHECK(!cyveyl::hasAnyFlag(usage, cyveyl::rhi::BufferUsage::Indirect));

    const auto ok = cyveyl::Status::ok();
    CYVEYL_CHECK(ok.isOk());
    const auto err = cyveyl::Status::error(cyveyl::StatusCode::GraphCycle, "cycle");
    CYVEYL_CHECK(!err.isOk());
    CYVEYL_CHECK(err.code == cyveyl::StatusCode::GraphCycle);
    CYVEYL_CHECK(std::strcmp(cyveyl::statusCodeName(err.code), "GraphCycle") == 0);

    cyveyl::Result<int> rVal(42);
    CYVEYL_CHECK(rVal.hasValue() && rVal.value() == 42);
    auto rErr = cyveyl::Result<int>::error(cyveyl::StatusCode::InvalidSpirv, "bad magic");
    CYVEYL_CHECK(!rErr.hasValue() && rErr.code() == cyveyl::StatusCode::InvalidSpirv);
}

void testSpirvReflectionContract() {
    // Reject bad magic
    const std::vector<cyveyl::u32> badSpirv = {0xDEADBEEFu, 0x00010600u, 0u, 1u, 0u};
    auto badRes = cyveyl::shader::ShaderSystem::inspectSpirv(badSpirv);
    CYVEYL_CHECK(!badRes.hasValue());
    CYVEYL_CHECK(badRes.code() == cyveyl::StatusCode::InvalidSpirv);

    // Minimal synthetic valid SPIR-V 1.6 module with PhysicalStorageBufferAddresses + Compute entry "csMain"
    std::vector<cyveyl::u32> validSpirv = {
        0x07230203u, // Magic
        0x00010600u, // SPIR-V 1.6
        0u,          // Generator
        16u,         // Bound
        0u,          // Schema
        // OpCapability PhysicalStorageBufferAddresses (opcode 17, wordCount 2)
        (2u << 16u) | 17u,
        5347u,
        // OpEntryPoint GLCompute(5) %1 "csMain\0\0" (opcode 15, wordCount 5)
        (5u << 16u) | 15u,
        5u,
        1u,
        static_cast<cyveyl::u32>('c') | (static_cast<cyveyl::u32>('s') << 8u) |
            (static_cast<cyveyl::u32>('M') << 16u) | (static_cast<cyveyl::u32>('a') << 24u),
        static_cast<cyveyl::u32>('i') | (static_cast<cyveyl::u32>('n') << 8u),
        // OpVariable %2 %3 PushConstant(9) (opcode 59, wordCount 4)
        (4u << 16u) | 59u,
        2u,
        3u,
        9u,
    };

    auto reflRes = cyveyl::shader::ShaderSystem::inspectSpirv(validSpirv);
    CYVEYL_CHECK(reflRes.hasValue());
    if (reflRes) {
        const auto& r = reflRes.value();
        CYVEYL_CHECK(r.versionMajor == 1u && r.versionMinor == 6u);
        CYVEYL_CHECK(r.usesBufferDeviceAddress);
        CYVEYL_CHECK(r.usesPushConstants);
        CYVEYL_CHECK(r.entryPoints.size() == 1u);
        if (!r.entryPoints.empty()) {
            CYVEYL_CHECK(r.entryPoints[0].stage == cyveyl::rhi::ShaderStage::Compute);
            CYVEYL_CHECK(r.entryPoints[0].name == "csMain");
        }
    }
}

void testRenderGraphCullingBarriersAndAliasing() {
    cyveyl::graph::RenderGraph rg;

    cyveyl::rhi::TextureDesc td{};
    td.extent = {1024u, 1024u, 1u};
    td.format = cyveyl::rhi::Format::RGBA16_FLOAT; // 8 MiB per texture
    td.usage = cyveyl::rhi::TextureUsage::Storage | cyveyl::rhi::TextureUsage::Sampled |
               cyveyl::rhi::TextureUsage::ColorAttachment;

    const auto texA = rg.createTexture("StageA", td);
    const auto texB = rg.createTexture("StageB", td);
    const auto texC = rg.createTexture("StageC", td);
    const auto texUnused = rg.createTexture("UnusedRtReservoir", td);
    const auto texOut = rg.importTexture(
        "Backbuffer", cyveyl::rhi::TextureHandle{99u, 1u}, td,
        cyveyl::rhi::TextureLayout::Undefined, cyveyl::rhi::TextureLayout::PresentSrc);

    // Dead pass (e.g. RT pass disabled in pure raster mode) -> must be culled!
    const auto pDead = rg.addPass(
        "DeadRayTracePass", cyveyl::rhi::QueueType::AsyncCompute,
        [&](cyveyl::graph::PassBuilder& b) { b.writeStorageTexture(texUnused); }, nullptr);

    // Pass 0: Compute writes StageA
    const auto p0 = rg.addPass(
        "ComputeStageA", cyveyl::rhi::QueueType::Graphics,
        [&](cyveyl::graph::PassBuilder& b) { b.writeStorageTexture(texA); }, nullptr);

    // Pass 1: Graphics reads StageA, writes StageB (StageA dies at Pass 1)
    const auto p1 = rg.addPass(
        "GraphicsStageB", cyveyl::rhi::QueueType::Graphics,
        [&](cyveyl::graph::PassBuilder& b) {
            b.readSampledTexture(texA);
            b.writeColorAttachment(texB);
        },
        nullptr);

    // Pass 2: Graphics reads StageB, writes StageC (StageC can alias StageA's VRAM!)
    const auto p2 = rg.addPass(
        "GraphicsStageC", cyveyl::rhi::QueueType::Graphics,
        [&](cyveyl::graph::PassBuilder& b) {
            b.readSampledTexture(texB);
            b.writeColorAttachment(texC);
        },
        nullptr);

    // Pass 3: Final composite reads StageC, writes imported Backbuffer
    const auto p3 = rg.addPass(
        "CompositeOut", cyveyl::rhi::QueueType::Graphics,
        [&](cyveyl::graph::PassBuilder& b) {
            b.readSampledTexture(texC);
            b.writeColorAttachment(texOut);
        },
        nullptr);

    const auto st = rg.compile(nullptr);
    CYVEYL_CHECK(st.isOk());
    const auto& rep = rg.report();

    // Dead pass must be culled, and 4 live passes must execute in exact dependency order
    CYVEYL_CHECK(rep.culledPasses.size() == 1u && rep.culledPasses[0] == pDead);
    CYVEYL_CHECK(rep.executionOrder.size() == 4u);
    if (rep.executionOrder.size() == 4u) {
        CYVEYL_CHECK(rep.executionOrder[0] == p0);
        CYVEYL_CHECK(rep.executionOrder[1] == p1);
        CYVEYL_CHECK(rep.executionOrder[2] == p2);
        CYVEYL_CHECK(rep.executionOrder[3] == p3);
    }

    // Verify Sync2 barriers synthesized:
    // - Pass 1 must transition StageA from General -> ShaderReadOnly
    CYVEYL_CHECK(rep.passBarriers.size() == 4u);
    if (rep.passBarriers.size() == 4u) {
        bool foundStageATransition = false;
        for (const auto& tb : rep.passBarriers[1].barriers.textureBarriers) {
            if (tb.texture.index == texA.index &&
                tb.oldLayout == cyveyl::rhi::TextureLayout::General &&
                tb.newLayout == cyveyl::rhi::TextureLayout::ShaderReadOnly) {
                foundStageATransition = true;
            }
        }
        CYVEYL_CHECK(foundStageATransition);
    }

    // Epilogue must transition Backbuffer to PresentSrc
    CYVEYL_CHECK(rep.epilogueBarriers.textureBarriers.size() == 1u);
    if (rep.epilogueBarriers.textureBarriers.size() == 1u) {
        CYVEYL_CHECK(rep.epilogueBarriers.textureBarriers[0].newLayout ==
                     cyveyl::rhi::TextureLayout::PresentSrc);
    }

    // Verify VRAM Aliasing:
    // 3 live transient 8 MiB textures (24 MiB unaliased) must alias into <= 16 MiB (saving >= 8 MiB!)
    // and texUnused must NOT be allocated at all!
    CYVEYL_CHECK(rep.aliasing.placements.size() == 3u);
    CYVEYL_CHECK(rep.aliasing.unaliasedBytes == 3ull * 8ull * 1024ull * 1024ull);
    CYVEYL_CHECK(rep.aliasing.aliasedBytes <= 2ull * 8ull * 1024ull * 1024ull);
    CYVEYL_CHECK(rep.aliasing.savedBytes >= 8ull * 1024ull * 1024ull);

    // Verify NO two placements with overlapping lifetimes overlap in memory
    for (cyveyl::usize i = 0; i < rep.aliasing.placements.size(); ++i) {
        for (cyveyl::usize j = i + 1; j < rep.aliasing.placements.size(); ++j) {
            const auto& a = rep.aliasing.placements[i];
            const auto& b = rep.aliasing.placements[j];
            if (a.blockIndex != b.blockIndex) {
                continue;
            }
            const bool timeOverlap =
                a.firstPassExecIndex <= b.lastPassExecIndex &&
                b.firstPassExecIndex <= a.lastPassExecIndex;
            const bool memOverlap =
                a.offsetBytes < (b.offsetBytes + b.sizeBytes) &&
                b.offsetBytes < (a.offsetBytes + a.sizeBytes);
            CYVEYL_CHECK(!(timeOverlap && memOverlap));
        }
    }
}

void testRenderGraphCycleDetection() {
    cyveyl::graph::RenderGraph rg;
    const auto p0 = rg.addPass(
        "PassA", cyveyl::rhi::QueueType::Graphics,
        [](cyveyl::graph::PassBuilder& b) { b.setSideEffect(); }, nullptr);
    const auto p1 = rg.addPass(
        "PassB", cyveyl::rhi::QueueType::Graphics,
        [&](cyveyl::graph::PassBuilder& b) {
            b.dependsOn(p0);
            b.setSideEffect();
        },
        nullptr);
    // Add back-edge p1 -> p0 via a third pass creating a cycle p1 -> p2 -> p1? Better: self-cycle check
    cyveyl::graph::RenderGraph rgCycle;
    const auto c0 = rgCycle.addPass(
        "Cycle0", cyveyl::rhi::QueueType::Graphics,
        [](cyveyl::graph::PassBuilder& b) {
            b.dependsOn(1u);
            b.setSideEffect();
        },
        nullptr);
    (void)c0;
    const auto c1 = rgCycle.addPass(
        "Cycle1", cyveyl::rhi::QueueType::Graphics,
        [](cyveyl::graph::PassBuilder& b) {
            b.dependsOn(0u);
            b.setSideEffect();
        },
        nullptr);
    (void)c1;
    (void)p1;

    const auto st = rgCycle.compile(nullptr);
    CYVEYL_CHECK(!st.isOk());
    CYVEYL_CHECK(st.code == cyveyl::StatusCode::GraphCycle);
}

} // namespace

int main() {
    testCoreVersionTypesAndStatus();
    testSpirvReflectionContract();
    testRenderGraphCullingBarriersAndAliasing();
    testRenderGraphCycleDetection();

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl Contracts FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl Contracts PASSED\n");
    return 0;
}
