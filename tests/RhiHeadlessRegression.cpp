#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] RhiHeadlessRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

struct ComputeFillPushConstants {
    cyveyl::u64 bdaOutBuffer = 0ull;
    cyveyl::u32 outStorageTexIndex = 0u;
    cyveyl::u32 width = 0u;
    cyveyl::u32 height = 0u;
    cyveyl::u32 seed = 0u;
};

struct FullscreenPushConstants {
    cyveyl::u32 sampledTexIndex = 0u;
    cyveyl::u32 samplerIndex = 0u;
    cyveyl::u32 pad0 = 0u;
    cyveyl::u32 pad1 = 0u;
    cyveyl::f32 tint[4] = {1.0f, 1.0f, 1.0f, 1.0f};
};

} // namespace

int main() {
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylRhiHeadlessRegression";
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

    const auto& caps = device->capabilities();
    std::printf("[INFO] GPU: %s (Vulkan %u.%u.%u, discrete=%d)\n", caps.deviceName.c_str(),
                caps.apiVersionMajor, caps.apiVersionMinor, caps.apiVersionPatch,
                static_cast<int>(caps.isDiscreteGpu));
    std::printf(
        "[INFO] Capabilities: RayQuery=%d RT=%d MeshShaders=%d CLAS=%d SER=%d DescBuf=%d "
        "AsyncCompute=%d Transfer=%d Validation=%d\n",
        static_cast<int>(caps.hasRayQuery), static_cast<int>(caps.hasRayTracingPipeline),
        static_cast<int>(caps.hasMeshShaders),
        static_cast<int>(caps.hasClusterAccelerationStructure),
        static_cast<int>(caps.hasShaderExecutionReordering),
        static_cast<int>(caps.hasDescriptorBuffer),
        static_cast<int>(caps.hasDedicatedComputeQueue),
        static_cast<int>(caps.hasDedicatedTransferQueue),
        static_cast<int>(device->validationEnabled()));

    CYVEYL_CHECK(caps.apiVersionMajor > 1u ||
                 (caps.apiVersionMajor == 1u && caps.apiVersionMinor >= 3u));
    CYVEYL_CHECK(caps.hasDynamicRendering);
    CYVEYL_CHECK(caps.hasSynchronization2);
    CYVEYL_CHECK(caps.hasTimelineSemaphore);
    CYVEYL_CHECK(caps.hasBufferDeviceAddress);
    CYVEYL_CHECK(caps.hasDescriptorIndexing);
    CYVEYL_CHECK(caps.hasScalarBlockLayout);

    // 1. Setup ShaderSystem (loads precompiled SPIR-V or compiles Slang on the fly)
    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");

    shader::ShaderCompileRequest csReq{};
    csReq.sourcePath = srcRoot / "tests/shaders/cyveyl/tests/ComputeFill.slang";
    csReq.entryPoint = "csMain";
    csReq.stage = rhi::ShaderStage::Compute;
    csReq.precompiledSpirvPath = spvRoot / "ComputeFill.cs.spv";

    shader::ShaderCompileRequest vsReq{};
    vsReq.sourcePath = srcRoot / "tests/shaders/cyveyl/tests/FullscreenTriangle.slang";
    vsReq.entryPoint = "vsMain";
    vsReq.stage = rhi::ShaderStage::Vertex;
    vsReq.precompiledSpirvPath = spvRoot / "FullscreenTriangle.vs.spv";

    shader::ShaderCompileRequest fsReq{};
    fsReq.sourcePath = srcRoot / "tests/shaders/cyveyl/tests/FullscreenTriangle.slang";
    fsReq.entryPoint = "fsMain";
    fsReq.stage = rhi::ShaderStage::Fragment;
    fsReq.precompiledSpirvPath = spvRoot / "FullscreenTriangle.fs.spv";

    auto csHandleRes = shaderSys.registerShader("ComputeFill", csReq);
    auto vsHandleRes = shaderSys.registerShader("FullscreenVS", vsReq);
    auto fsHandleRes = shaderSys.registerShader("FullscreenFS", fsReq);
    CYVEYL_CHECK(csHandleRes.hasValue());
    CYVEYL_CHECK(vsHandleRes.hasValue());
    CYVEYL_CHECK(fsHandleRes.hasValue());
    if (!csHandleRes || !vsHandleRes || !fsHandleRes) {
        std::fprintf(stderr, "[FAIL] Shader registration failed: cs=%s vs=%s fs=%s\n",
                     csHandleRes.status().message.c_str(), vsHandleRes.status().message.c_str(),
                     fsHandleRes.status().message.c_str());
        return 1;
    }

    // 2. Create Compute & Graphics (Dynamic Rendering) pipelines
    auto computePipeRes = device->createComputePipeline(rhi::ComputePipelineDesc{
        .computeShader = csHandleRes.value(), .debugName = "Cyveyl.TestComputeFill"});
    CYVEYL_CHECK(computePipeRes.hasValue());

    rhi::GraphicsPipelineDesc gfxDesc{};
    gfxDesc.vertexShader = vsHandleRes.value();
    gfxDesc.fragmentShader = fsHandleRes.value();
    gfxDesc.colorFormats = {rhi::Format::RGBA8_UNORM};
    gfxDesc.debugName = "Cyveyl.TestFullscreenTriangle";
    auto gfxPipeRes = device->createGraphicsPipeline(gfxDesc);
    CYVEYL_CHECK(gfxPipeRes.hasValue());

    // 3. Create Sampler, BDA GPU buffer, and Host Readback buffers
    constexpr u32 kWidth = 64u;
    constexpr u32 kHeight = 64u;
    constexpr u32 kSeed = 0x13572469u; // odd -> blue channel = 0.75

    rhi::SamplerDesc sampDesc{};
    sampDesc.minFilter = rhi::FilterMode::Nearest;
    sampDesc.magFilter = rhi::FilterMode::Nearest;
    sampDesc.debugName = "Cyveyl.NearestSampler";
    auto samplerRes = device->createSampler(sampDesc);
    CYVEYL_CHECK(samplerRes.hasValue());
    const u32 samplerIdx = device->getSamplerBindlessIndex(samplerRes.value());
    CYVEYL_CHECK(samplerIdx != kInvalidBindlessIndex);

    rhi::BufferDesc bdaBufDesc{};
    bdaBufDesc.size = static_cast<u64>(kWidth) * kHeight * sizeof(u32);
    bdaBufDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                       rhi::BufferUsage::TransferSrc;
    bdaBufDesc.memory = rhi::MemoryUsage::GpuOnly;
    bdaBufDesc.debugName = "Cyveyl.BdaOutput";
    auto bdaBufRes = device->createBuffer(bdaBufDesc);
    CYVEYL_CHECK(bdaBufRes.hasValue());
    const u64 bdaAddr = device->getBufferDeviceAddress(bdaBufRes.value());
    CYVEYL_CHECK(bdaAddr != kInvalidDeviceAddress);

    rhi::BufferDesc readbackBdaDesc{};
    readbackBdaDesc.size = bdaBufDesc.size;
    readbackBdaDesc.usage = rhi::BufferUsage::TransferDst;
    readbackBdaDesc.memory = rhi::MemoryUsage::GpuToCpu;
    readbackBdaDesc.registerBindless = false;
    readbackBdaDesc.debugName = "Cyveyl.BdaReadback";
    auto bdaReadbackRes = device->createBuffer(readbackBdaDesc);
    CYVEYL_CHECK(bdaReadbackRes.hasValue());

    rhi::BufferDesc readbackImgDesc{};
    readbackImgDesc.size = static_cast<u64>(kWidth) * kHeight * 4ull;
    readbackImgDesc.usage = rhi::BufferUsage::TransferDst;
    readbackImgDesc.memory = rhi::MemoryUsage::GpuToCpu;
    readbackImgDesc.registerBindless = false;
    readbackImgDesc.debugName = "Cyveyl.ImageReadback";
    auto imgReadbackRes = device->createBuffer(readbackImgDesc);
    CYVEYL_CHECK(imgReadbackRes.hasValue());

    // Final offscreen color target (imported into RenderGraph)
    rhi::TextureDesc finalTexDesc{};
    finalTexDesc.extent = {kWidth, kHeight, 1u};
    finalTexDesc.format = rhi::Format::RGBA8_UNORM;
    finalTexDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::TransferSrc;
    finalTexDesc.debugName = "Cyveyl.FinalOffscreenColor";
    auto finalTexRes = device->createTexture(finalTexDesc);
    CYVEYL_CHECK(finalTexRes.hasValue());

    // 4. Build multi-pass RenderGraph with:
    //    - A culled dead pass (verifies culling)
    //    - Transient texture A (ComputeFill via Bindless Storage Image + BDA Buffer)
    //    - Transient texture B (Graphics Dynamic Rendering pass 1 sampling A)
    //    - Transient texture C (Graphics Dynamic Rendering pass 2 sampling B -> aliases A's VRAM!)
    //    - Final copy to imported offscreen target & host readback buffers
    graph::RenderGraph rg;

    rhi::TextureDesc transientDesc{};
    transientDesc.extent = {kWidth, kHeight, 1u};
    transientDesc.format = rhi::Format::RGBA8_UNORM;
    transientDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                          rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::TransferSrc;

    const auto rgUnused = rg.createTexture("UnusedTransient", transientDesc);
    const auto rgTexA = rg.createTexture("ComputeStageA", transientDesc);
    const auto rgTexB = rg.createTexture("GfxStageB", transientDesc);
    const auto rgTexC = rg.createTexture("GfxStageC_AliasedWithA", transientDesc);
    const auto rgFinal = rg.importTexture("FinalOffscreen", finalTexRes.value(), finalTexDesc,
                                          rhi::TextureLayout::Undefined,
                                          rhi::TextureLayout::TransferSrc);
    const auto rgBdaBuf = rg.importBuffer("BdaBuffer", bdaBufRes.value(), bdaBufDesc);
    const auto rgBdaReadback =
        rg.importBuffer("BdaReadback", bdaReadbackRes.value(), readbackBdaDesc);
    const auto rgImgReadback =
        rg.importBuffer("ImgReadback", imgReadbackRes.value(), readbackImgDesc);

    bool deadPassExecuted = false;
    rg.addPass(
        "CulledDeadPass", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) { b.writeStorageTexture(rgUnused); },
        [&](const graph::RenderGraphContext&, rhi::CommandList&) { deadPassExecuted = true; });

    rg.addPass(
        "ComputeFill_BDA_Bindless", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.writeStorageTexture(rgTexA);
            b.writeBuffer(rgBdaBuf, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
        },
        [&](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            const auto info = device->textureInfo(ctx.texture(rgTexA)).value();
            ComputeFillPushConstants pc{};
            pc.bdaOutBuffer = bdaAddr;
            pc.outStorageTexIndex = info.bindlessStorageIndex;
            pc.width = kWidth;
            pc.height = kHeight;
            pc.seed = kSeed;
            cmd.bindComputePipeline(computePipeRes.value());
            cmd.pushConstants(pc);
            cmd.dispatch((kWidth + 7u) / 8u, (kHeight + 7u) / 8u, 1u);
        });

    auto recordFullscreenPass = [&](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd,
                                    graph::RgTextureHandle srcTex, graph::RgTextureHandle dstTex,
                                    const std::array<f32, 4>& tint) {
        const auto srcInfo = device->textureInfo(ctx.texture(srcTex)).value();

        rhi::RenderingAttachment colorAtt{};
        colorAtt.texture = ctx.texture(dstTex);
        colorAtt.layout = rhi::TextureLayout::ColorAttachment;
        colorAtt.loadOp = rhi::LoadOp::Clear;
        colorAtt.storeOp = rhi::StoreOp::Store;

        rhi::RenderingInfo ri{};
        ri.renderArea = {{0, 0}, {kWidth, kHeight}};
        ri.colorAttachments = {colorAtt};

        cmd.beginRendering(ri);
        cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(kWidth), static_cast<f32>(kHeight),
                                 0.0f, 1.0f});
        cmd.setScissor(Rect2D{{0, 0}, {kWidth, kHeight}});
        cmd.bindGraphicsPipeline(gfxPipeRes.value());

        FullscreenPushConstants pc{};
        pc.sampledTexIndex = srcInfo.bindlessSampledIndex;
        pc.samplerIndex = samplerIdx;
        pc.tint[0] = tint[0];
        pc.tint[1] = tint[1];
        pc.tint[2] = tint[2];
        pc.tint[3] = tint[3];
        cmd.pushConstants(pc);
        cmd.draw(3u, 1u, 0u, 0u);
        cmd.endRendering();
    };

    rg.addPass(
        "GfxDynamicRender_StageB", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(rgTexA);
            b.writeColorAttachment(rgTexB);
        },
        [&](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            recordFullscreenPass(ctx, cmd, rgTexA, rgTexB, {1.0f, 1.0f, 1.0f, 1.0f});
        });

    rg.addPass(
        "GfxDynamicRender_StageC_Aliased", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(rgTexB);
            b.writeColorAttachment(rgTexC);
        },
        [&](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            recordFullscreenPass(ctx, cmd, rgTexB, rgTexC, {1.0f, 1.0f, 1.0f, 1.0f});
        });

    rg.addPass(
        "GfxDynamicRender_FinalTint", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(rgTexC);
            b.writeColorAttachment(rgFinal);
        },
        [&](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            recordFullscreenPass(ctx, cmd, rgTexC, rgFinal, {1.0f, 0.5f, 1.0f, 1.0f});
        });

    rg.addPass(
        "ReadbackTransfer", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readTransferTexture(rgFinal);
            b.readBuffer(rgBdaBuf, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead);
            b.writeBuffer(rgBdaReadback, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
            b.writeBuffer(rgImgReadback, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
        },
        [&](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            cmd.copyBuffer(ctx.buffer(rgBdaBuf), ctx.buffer(rgBdaReadback), bdaBufDesc.size);
            rhi::BufferTextureCopyRegion region{};
            region.textureExtent = {kWidth, kHeight, 1u};
            cmd.copyTextureToBuffer(ctx.texture(rgFinal), rhi::TextureLayout::TransferSrc,
                                    ctx.buffer(rgImgReadback), region);
        });

    Status compileSt = rg.compile(device.get());
    CYVEYL_CHECK(compileSt.isOk());
    if (!compileSt.isOk()) {
        std::fprintf(stderr, "[FAIL] RenderGraph compile error: %s\n", compileSt.message.c_str());
        return 1;
    }

    const auto& rep = rg.report();
    CYVEYL_CHECK(rep.culledPasses.size() == 1u);
    CYVEYL_CHECK(rep.executionOrder.size() == 5u);
    CYVEYL_CHECK(rep.aliasing.savedBytes > 0ull);
    std::printf("[INFO] RenderGraph VRAM Aliasing: unaliased=%llu B, aliased=%llu B, saved=%llu B "
                "(blocks=%zu)\n",
                static_cast<unsigned long long>(rep.aliasing.unaliasedBytes),
                static_cast<unsigned long long>(rep.aliasing.aliasedBytes),
                static_cast<unsigned long long>(rep.aliasing.savedBytes),
                rep.aliasing.blocks.size());

    // 5. Execute graph with GpuProfiler enabled
    graph::GpuProfiler profiler;
    CYVEYL_CHECK(profiler.initialize(*device, 32u).isOk());

    auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
    CYVEYL_CHECK(cmdRes.hasValue());

    auto execRes = rg.execute(*device, *cmdRes.value(), &profiler);
    CYVEYL_CHECK(execRes.hasValue());
    if (!execRes) {
        std::fprintf(stderr, "[FAIL] RenderGraph execute error: %s\n",
                     execRes.status().message.c_str());
    }
    CYVEYL_CHECK(!deadPassExecuted);

    Status submitSt = device->submitAndWait(cmdRes.takeValue());
    CYVEYL_CHECK(submitSt.isOk());

    // Resolve GPU profiler timestamps & verify trace JSON
    auto timingsRes = profiler.resolve();
    CYVEYL_CHECK(timingsRes.hasValue());
    if (timingsRes) {
        CYVEYL_CHECK(timingsRes.value().size() == 5u);
        double totalMs = 0.0;
        for (const auto& t : timingsRes.value()) {
            std::printf("[INFO] GPU Pass %-32s : %.4f ms\n", t.name.c_str(), t.durationMs);
            // Real timestamps: finite, plausible for these tiny passes, and not all zero
            CYVEYL_CHECK(std::isfinite(t.durationMs) && t.durationMs < 1000.0);
            CYVEYL_CHECK(!t.name.empty());
            totalMs += t.durationMs;
        }
        CYVEYL_CHECK(totalMs > 0.0);
        const std::string traceJson = profiler.exportChromeTraceJson();
        CYVEYL_CHECK(traceJson.find("ComputeFill_BDA_Bindless") != std::string::npos);
    }

    // 6. Verify GPU BDA buffer output on CPU
    const auto bdaInfo = device->bufferInfo(bdaReadbackRes.value()).value();
    std::vector<u32> readbackWords(static_cast<usize>(bdaInfo.size / sizeof(u32)));
    CYVEYL_CHECK(device->readBuffer(bdaReadbackRes.value(), readbackWords.data(),
                                    bdaInfo.size).isOk());
    u32 offsetWord = 0u;
    CYVEYL_CHECK(device->readBuffer(bdaReadbackRes.value(), &offsetWord, sizeof(offsetWord),
                                    sizeof(u32)).isOk());
    CYVEYL_CHECK(offsetWord == (1u ^ kSeed));
    CYVEYL_CHECK(device->readBuffer(bdaReadbackRes.value(), &offsetWord, sizeof(offsetWord),
                                    bdaInfo.size).code == StatusCode::OutOfBounds);
    CYVEYL_CHECK(device->readBuffer(bdaReadbackRes.value(), &offsetWord, sizeof(offsetWord),
                                    ~0ull).code == StatusCode::OutOfBounds);
    CYVEYL_CHECK(device->readBuffer(bdaReadbackRes.value(), nullptr, sizeof(offsetWord)).code ==
                 StatusCode::InvalidArgument);
    CYVEYL_CHECK(device->readBuffer({}, &offsetWord, sizeof(offsetWord)).code ==
                 StatusCode::NotFound);
    const auto* bdaWords = readbackWords.data();
    CYVEYL_CHECK(bdaWords != nullptr);
    if (bdaWords != nullptr) {
        u32 mismatches = 0u;
        for (u32 y = 0u; y < kHeight; ++y) {
            for (u32 x = 0u; x < kWidth; ++x) {
                const u32 expected = ((x & 0xFFFFu) | ((y & 0xFFFFu) << 16u)) ^ kSeed;
                if (bdaWords[y * kWidth + x] != expected) {
                    ++mismatches;
                }
            }
        }
        CYVEYL_CHECK(mismatches == 0u);
    }

    // 7. Verify offscreen Dynamic Rendering pixels on CPU
    // Expected at pixel (x, y):
    //   R = (x + 0.5) / W * 1.0
    //   G = (y + 0.5) / H * 0.5  (final pass tint G = 0.5)
    //   B = 0.75 * 1.0
    //   A = 1.0
    const auto imgInfo = device->bufferInfo(imgReadbackRes.value()).value();
    const auto* pixels = static_cast<const u8*>(imgInfo.mappedData);
    CYVEYL_CHECK(pixels != nullptr);
    if (pixels != nullptr) {
        u32 pixelErrors = 0u;
        for (u32 y = 0u; y < kHeight; ++y) {
            for (u32 x = 0u; x < kWidth; ++x) {
                const usize idx = (static_cast<usize>(y) * kWidth + x) * 4u;
                const f32 expR = (static_cast<f32>(x) + 0.5f) / static_cast<f32>(kWidth);
                const f32 expG =
                    ((static_cast<f32>(y) + 0.5f) / static_cast<f32>(kHeight)) * 0.5f;
                const f32 expB = 0.75f;
                const int gotR = static_cast<int>(pixels[idx + 0u]);
                const int gotG = static_cast<int>(pixels[idx + 1u]);
                const int gotB = static_cast<int>(pixels[idx + 2u]);
                const int gotA = static_cast<int>(pixels[idx + 3u]);

                if (std::abs(gotR - static_cast<int>(std::round(expR * 255.0f))) > 2 ||
                    std::abs(gotG - static_cast<int>(std::round(expG * 255.0f))) > 2 ||
                    std::abs(gotB - static_cast<int>(std::round(expB * 255.0f))) > 2 ||
                    gotA != 255) {
                    ++pixelErrors;
                }
            }
        }
        CYVEYL_CHECK(pixelErrors == 0u);
    }

    // Release transient RenderGraph resources cleanly after GPU finished
    if (execRes) {
        execRes.value().release(*device);
    }

    // 8. Test Slang Hot-Reload when a Slang compiler is available
    if (shaderSys.hasSlangCompiler() || shaderSys.hasInProcessSlangRuntime()) {
        // Unique per process: concurrent ctest runs (several build trees) must not share the file.
        const auto uniqueTag = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const auto tmpShader = std::filesystem::temp_directory_path() /
                               ("cyveyl_hotreload_test_" + std::to_string(uniqueTag) + ".slang");
        {
            std::ofstream ofs(tmpShader, std::ios::binary);
            ofs << "[shader(\"compute\")][numthreads(1,1,1)] void csHot() {}\n";
        }
        shader::ShaderCompileRequest hotReq{};
        hotReq.sourcePath = tmpShader;
        hotReq.entryPoint = "csHot";
        hotReq.stage = rhi::ShaderStage::Compute;

        bool reloadCallbackFired = false;
        rhi::ShaderHandle reloadedHandle{};
        auto initHot = shaderSys.registerShader(
            "HotReloadTest", hotReq, [&](std::string_view, rhi::ShaderHandle h) {
                reloadCallbackFired = true;
                reloadedHandle = h;
            });
        CYVEYL_CHECK(initHot.hasValue());
        if (!initHot) {
            std::fprintf(stderr, "[FAIL] hot-reload registerShader: %s\n",
                         initHot.status().message.c_str());
        }

        // Modify the shader source, then move its write time two seconds past the registered one:
        // a short sleep alone left the same time stamp now and then (1 failure in 61 Linux runs).
        std::error_code timeEc;
        const auto registeredTime = std::filesystem::last_write_time(tmpShader, timeEc);
        {
            std::ofstream ofs(tmpShader, std::ios::binary);
            ofs << "[shader(\"compute\")][numthreads(4,1,1)] void csHot(uint3 id : "
                   "SV_DispatchThreadID) {}\n";
        }
        if (!timeEc) {
            std::filesystem::last_write_time(tmpShader, registeredTime + std::chrono::seconds(2),
                                             timeEc);
        }
        CYVEYL_CHECK(!timeEc);
        auto pollRes = shaderSys.pollHotReload();
        CYVEYL_CHECK(pollRes.hasValue() && pollRes.value() == 1u);
        CYVEYL_CHECK(reloadCallbackFired && reloadedHandle.valid());
        shaderSys.unregisterShader("HotReloadTest");
        std::error_code ec;
        std::filesystem::remove(tmpShader, ec);
    }

    // Cleanup all device resources before checking final validation error counts
    profiler.shutdown();
    shaderSys.clear();
    device->destroyPipeline(computePipeRes.value());
    device->destroyPipeline(gfxPipeRes.value());
    device->destroySampler(samplerRes.value());
    device->destroyTexture(finalTexRes.value());
    device->destroyBuffer(bdaBufRes.value());
    device->destroyBuffer(bdaReadbackRes.value());
    device->destroyBuffer(imgReadbackRes.value());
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

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl RhiHeadlessRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl RhiHeadlessRegression PASSED\n");
    return 0;
}
