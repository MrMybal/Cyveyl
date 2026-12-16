#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>
#include <cyprisme/cook/Writer.h>
#include <cyprisme/runtime/Reader.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] RuntimePerformanceAndAsyncRegression.cpp:%d: %s\n", line,
                     expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

// A host's executor, as Cyngine gives one: work runs later, on a thread the host owns. Counts what
// it is handed.
class TestPageExecutor final : public cyprisme::IPageExecutor {
public:
    TestPageExecutor() : thread_([this] { run(); }) {}
    ~TestPageExecutor() override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    void post(std::function<void()> work) override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.push_back(std::move(work));
            ++posted_;
        }
        cv_.notify_one();
    }
    [[nodiscard]] std::uint32_t posted() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return posted_;
    }

private:
    void run() {
        for (;;) {
            std::function<void()> work;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return quit_ || !queue_.empty(); });
                if (queue_.empty()) {
                    return;
                }
                work = std::move(queue_.front());
                queue_.pop_front();
            }
            work();
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
    std::uint32_t posted_ = 0u;
    bool quit_ = false;
    std::thread thread_;
};

cyprisme::RawMesh makeHiResSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            // Poles along +Z; theta = 90 deg faces -X (towards a camera looking down +X).
            const float nx = -cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float ny = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float nz = cyskalyr::cos(phi);
            m.positions.push_back({nx * radius, ny * radius, nz * radius});
            m.normals.push_back({nx, ny, nz});
            m.uv0.push_back({u, v});
        }
    }
    const int ring = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            const cyprisme::u32 a = static_cast<cyprisme::u32>(i * ring + j);
            const cyprisme::u32 b = static_cast<cyprisme::u32>((i + 1) * ring + j);
            const cyprisme::u32 c = static_cast<cyprisme::u32>((i + 1) * ring + j + 1);
            const cyprisme::u32 d = static_cast<cyprisme::u32>(i * ring + j + 1);
            // Clockwise seen from outside: cross(b - a, c - a) points outward.
            m.indices.push_back(a);
            m.indices.push_back(b);
            m.indices.push_back(c);
            m.indices.push_back(a);
            m.indices.push_back(c);
            m.indices.push_back(d);
        }
    }
    m.materials.push_back({"SphereMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// Horizontal floor (z = 0) facing +Z.
cyprisme::RawMesh makeFloor(float halfSize) {
    cyprisme::RawMesh m;
    m.positions = {{-halfSize, -halfSize, 0.0f},
                   {halfSize, -halfSize, 0.0f},
                   {halfSize, halfSize, 0.0f},
                   {-halfSize, halfSize, 0.0f}};
    m.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    m.uv0 = {{0, 0}, {4, 0}, {4, 4}, {0, 4}};
    m.indices = {0, 1, 2, 0, 2, 3}; // clockwise seen from above: cross(b - a, c - a) = +Z
    m.materials.push_back({"FloorMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

double computePsnr(const std::vector<cyveyl::u8>& a, const std::vector<cyveyl::u8>& b) {
    double mse = 0.0;
    const std::size_t pxCount = a.size() / 4u;
    for (std::size_t i = 0; i < pxCount; ++i) {
        for (int c = 0; c < 3; ++c) {
            const double diff =
                (static_cast<double>(a[i * 4u + c]) - static_cast<double>(b[i * 4u + c])) / 255.0;
            mse += diff * diff;
        }
    }
    mse /= static_cast<double>(pxCount * 3u);
    return (mse <= 1e-12) ? 99.0 : (10.0 * cyskalyr::log10(1.0 / mse));
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    const std::filesystem::path tempDir = std::filesystem::temp_directory_path();
    const std::filesystem::path cachePath = tempDir / "cyveyl_v04_pipeline_cache.bin";
    const std::filesystem::path streamedDiskPath = tempDir / "cyveyl_v04_streamed_sphere.cyprisme";
    {
        std::error_code ec;
        std::filesystem::remove(cachePath, ec);
        std::filesystem::remove(streamedDiskPath, ec);
    }

    constexpr u32 kW = 256u;
    constexpr u32 kH = 256u;

    // =========================================================================
    // TEST 1: Cold PipelineCache creation -> Async Streaming (cyprisme::AsyncPageLoader
    //         + dedicated Transfer ring-buffer, zero waitIdle()) -> Multi-Queue
    //         Async Compute Overlap (RenderGraph Timeline Semaphores + Chrome Trace)
    // =========================================================================
    u64 coldCacheBytes = 0ull;
    double coldInitMs = 0.0;
    {
        rhi::DeviceDesc devDesc{};
        devDesc.applicationName = "CyveylRuntimeAsyncV04_Cold";
        devDesc.enableValidation = true;
        devDesc.headless = true;
        devDesc.pipelineCachePath = cachePath.string();
        devDesc.stagingRingSizeBytes = 8ull * 1024ull * 1024ull;

        cyveyl::test::applyValidationPolicy(devDesc);

        auto devRes = rhi::createVulkanDevice(devDesc);

        if (cyveyl::test::isMissingMandatoryValidation(devRes)) {

            return cyveyl::test::kSkipExitCode;

        }
        CYVEYL_CHECK(devRes.hasValue());
        if (!devRes) return 1;
        auto device = devRes.takeValue();
        const auto& caps = device->capabilities();
        CYVEYL_CHECK(!device->pipelineCacheLoadedFromDisk());

        std::printf("[V04] GPU: %s | DedicatedCompute=%d (TS=%d) | DedicatedTransfer=%d | "
                    "StagingRing=%llu MiB\n",
                    caps.deviceName.c_str(), static_cast<int>(caps.hasDedicatedComputeQueue),
                    static_cast<int>(caps.computeQueueSupportsTimestamps),
                    static_cast<int>(caps.hasDedicatedTransferQueue),
                    static_cast<unsigned long long>(device->stagingRingStats().capacityBytes /
                                                    (1024ull * 1024ull)));

        shader::ShaderSystem shaderSys(device.get());
        shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
        shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
        shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

        const auto tCold0 = std::chrono::steady_clock::now();
        renderer::Renderer renderer;
        CYVEYL_CHECK(
            renderer.initialize(*device, shaderSys, {srcRoot / "shaders", spvRoot, 512u}).isOk());
        const auto tCold1 = std::chrono::steady_clock::now();
        coldInitMs =
            std::chrono::duration<double, std::milli>(tCold1 - tCold0).count();
        coldCacheBytes = device->pipelineCacheSizeBytes();
        CYVEYL_CHECK(coldCacheBytes > 0ull);

        scene::StreamingManager streamer;
        CYVEYL_CHECK(streamer.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot).isOk());

        rhi::TextureDesc outDesc{};
        outDesc.extent = {kW, kH, 1u};
        outDesc.format = rhi::Format::RGBA8_UNORM;
        outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
        auto outTex = device->createTexture(outDesc).takeValue();

        rhi::BufferDesc rbDesc{};
        rbDesc.size = static_cast<u64>(kW) * kH * 4ull;
        rbDesc.usage = rhi::BufferUsage::TransferDst;
        rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
        rbDesc.registerBindless = false;
        auto rbBuf = device->createBuffer(rbDesc).takeValue();

        renderer::RenderTargetDesc rt{};
        rt.colorTarget = outTex;
        rt.extent = {kW, kH};
        rt.format = rhi::Format::RGBA8_UNORM;
        rt.finalLayout = rhi::TextureLayout::TransferSrc;

        auto readback = [&]() -> std::vector<u8> {
            auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
            rhi::BufferTextureCopyRegion reg{};
            reg.textureExtent = {kW, kH, 1u};
            cmdRes.value()->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, rbBuf,
                                                reg);
            CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
            std::vector<u8> out(static_cast<usize>(rbDesc.size));
            std::memcpy(out.data(), device->bufferInfo(rbBuf).value().mappedData, out.size());
            return out;
        };

        // ---------------------------------------------------------------------
        // Subtest 1A: 100% Async Streaming (cyprisme::AsyncPageLoader + Transfer Ring,
        //             ZERO waitIdle(), both Memory & MappedFile disk backends)
        // ---------------------------------------------------------------------
        {
            cyprisme::CookSettings cookCfg{};
            cookCfg.buildClusterDag = true;
            cookCfg.targetPageSizeBytes = 12u * 1024u;
            cookCfg.buildRtMetadata = true;

            auto cooked = cyprisme::cookMesh(makeHiResSphere(120.0f, 40, 64), cookCfg);
            CYVEYL_CHECK(cooked.hasValue());
            auto bytesRes = cyprisme::writeCyprismeToMemory(cooked.value().asset);
            CYVEYL_CHECK(bytesRes.hasValue());
            const auto serialized = bytesRes.takeValue();

            // Write to disk to also validate MappedFilePageIoBackend!
            {
                std::ofstream ofs(streamedDiskPath, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(serialized.data()),
                          static_cast<std::streamsize>(serialized.size()));
            }

            cyprisme::ReadOptions rootOnlyOpts{};
            rootOnlyOpts.loadAllPages = false;
            rootOnlyOpts.loadRootPageOnly = true;
            auto rootAssetRes = cyprisme::readCyprismeFromMemory(
                cyprisme::ByteSpan{serialized.data(), serialized.size()}, rootOnlyOpts);
            CYVEYL_CHECK(rootAssetRes.hasValue());
            auto rootAssetA = rootAssetRes.takeValue();
            auto rootAssetB = rootAssetA;

            u64 totalPageBytes = 0ull;
            for (const auto& p : rootAssetA.pageTable) {
                totalPageBytes += p.uncompressedSize;
            }
            const u64 rootBytes =
                rootAssetA.pageTable.empty() ? 16384ull : rootAssetA.pageTable[0].uncompressedSize;
            const u64 tightBudget = std::max(rootBytes + 24576ull, totalPageBytes / 2ull);

            scene::GpuScene scene(*device);
            const u32 matGold = scene.addMaterial(scene::MaterialBuilder{}
                                                      .baseColor(0.95f, 0.72f, 0.30f)
                                                      .metallic(0.85f)
                                                      .roughness(0.28f)
                                                      .build());
            const u32 matFloor = scene.addMaterial(
                scene::MaterialBuilder{}.baseColor(0.55f, 0.56f, 0.58f).roughness(0.75f).build());

            auto floorCook = cyprisme::cookMesh(makeFloor(800.0f), cookCfg);
            CYVEYL_CHECK(floorCook.hasValue());
            auto floorMesh = scene.uploadAsset(floorCook.value().asset, "Floor").takeValue();
            auto meshMem = scene.uploadAsset(rootAssetA, "AsyncStreamMem").takeValue();
            auto meshDisk = scene.uploadAsset(rootAssetB, "AsyncStreamDisk").takeValue();

            (void)scene.addInstance({floorMesh, {0.0, 0.0, -150.0}, {}, {1, 1, 1}, matFloor});
            (void)scene.addInstance({meshMem, {0.0, -140.0, 0.0}, {}, {1, 1, 1}, matGold});
            (void)scene.addInstance({meshDisk, {0.0, +140.0, 0.0}, {}, {1, 1, 1}, matGold});

            scene::LightDesc sun{};
            sun.type = scene::LightType::Directional;
            sun.direction = {-0.35f, 0.45f, 0.82f};
            sun.color = {1.0f, 0.96f, 0.90f};
            sun.intensity = 3.2f;
            scene.addLight(sun);

            cyprisme::PageStreamerConfig sCfg{};
            sCfg.budgetBytes = tightBudget;
            sCfg.maxLoadsPerFrame = 4u;

            CYVEYL_CHECK(streamer.registerStreamedMesh(scene, meshMem, std::move(rootAssetA),
                                                       serialized, sCfg)
                             .isOk());
            CYVEYL_CHECK(streamer
                             .registerStreamedMeshFromFile(scene, meshDisk, std::move(rootAssetB),
                                                           streamedDiskPath, sCfg)
                             .isOk());

            scene::Camera cam;
            cam.setPerspective(1.04719755f, kW, kH, 10.0f);
            renderer::RenderSettings rs{};
            rs.mode = renderer::RenderMode::RasterPure;
            rs.enableTaa = false;
            rs.enableAsyncCompute = true;

            // Run 10 streaming + rendering frames with ZERO device->waitIdle()!
            for (u64 f = 1ull; f <= 10ull; ++f) {
                const f64 dist = (f <= 6ull) ? (550.0 - static_cast<f64>(f) * 45.0) : 1200.0;
                cam.lookAt({-dist, 0.0, 80.0}, {0.0, 0.0, 0.0});
                CYVEYL_CHECK(
                    streamer.updateMeshStreamingAsync(scene, meshMem, {0.0, -140.0, 0.0}, cam, f,
                                                      1.2f)
                        .isOk());
                CYVEYL_CHECK(
                    streamer.updateMeshStreamingAsync(scene, meshDisk, {0.0, +140.0, 0.0}, cam, f,
                                                      1.2f)
                        .isOk());
                CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            CYVEYL_CHECK(streamer.waitForAsyncStreamingIdle(scene, meshMem, 11ull).isOk());
            CYVEYL_CHECK(streamer.waitForAsyncStreamingIdle(scene, meshDisk, 11ull).isOk());

            const auto stMem = streamer.stats(meshMem);
            const auto stDisk = streamer.stats(meshDisk);
            const auto ring = device->stagingRingStats();
            std::printf("[V04] AsyncStreaming: Mem(pages=%u/%u workerLoads=%u bytes=%llu/%llu) | "
                        "Disk(pages=%u/%u workerLoads=%u bytes=%llu/%llu) | "
                        "TransferRing(submits=%llu uploaded=%llu B)\n",
                        stMem.residentPages, stMem.totalPages, stMem.asyncWorkerLoads,
                        static_cast<unsigned long long>(stMem.residentBytes),
                        static_cast<unsigned long long>(stMem.budgetBytes), stDisk.residentPages,
                        stDisk.totalPages, stDisk.asyncWorkerLoads,
                        static_cast<unsigned long long>(stDisk.residentBytes),
                        static_cast<unsigned long long>(stDisk.budgetBytes),
                        static_cast<unsigned long long>(ring.uploadSubmissions),
                        static_cast<unsigned long long>(ring.totalUploadedBytes));

            CYVEYL_CHECK(stMem.rootPagePinned);
            CYVEYL_CHECK(stDisk.rootPagePinned);
            CYVEYL_CHECK(stMem.residentBytes <= stMem.budgetBytes);
            CYVEYL_CHECK(stDisk.residentBytes <= stDisk.budgetBytes);
            CYVEYL_CHECK(stMem.totalPages <= 1u || stMem.asyncWorkerLoads > 0u);
            CYVEYL_CHECK(stDisk.totalPages <= 1u || stDisk.asyncWorkerLoads > 0u);
            CYVEYL_CHECK(ring.uploadSubmissions > 0ull);
            CYVEYL_CHECK(ring.totalUploadedBytes > 0ull);

            // -----------------------------------------------------------------
            // Subtest 1B: Multi-Queue Async Compute Overlap vs Single-Queue Parity
            //             (RasterPure + PathTraceRealtime + Multi-Track Chrome Trace)
            // -----------------------------------------------------------------
            cam.lookAt({-420.0, 0.0, 120.0}, {0.0, 0.0, 0.0});
            renderer.resetTemporalHistory();

            // Render RasterPure single-queue reference (enableAsyncCompute = false)
            rs.mode = renderer::RenderMode::RasterPure;
            rs.enableShadows = true;
            rs.enableGtao = true;
            rs.enableTaa = false;
            rs.enableAutoExposure = false;
            rs.enableAsyncCompute = false;
            CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
            const auto imgSingleQ = readback();
            const auto statsSingleQ = renderer.lastFrameGraphStats();

            // Render RasterPure with Multi-Queue Async Compute + GpuProfiler
            graph::GpuProfiler profiler;
            CYVEYL_CHECK(profiler.initialize(*device, 64u).isOk());
            renderer.resetTemporalHistory();
            rs.enableAsyncCompute = true;
            CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs, &profiler).isOk());
            const auto imgAsyncQ = readback();
            const auto statsAsyncQ = renderer.lastFrameGraphStats();
            const auto timingsRes = profiler.resolve();
            CYVEYL_CHECK(timingsRes.hasValue());
            const std::string traceJson = profiler.exportChromeTraceJson();

            const double rasterPsnr = computePsnr(imgSingleQ, imgAsyncQ);
            const bool traceHasGfx = traceJson.find("\"tid\":0") != std::string::npos;
            const bool traceHasAsync = traceJson.find("\"tid\":1") != std::string::npos;
            std::printf("[V04] AsyncCompute RasterPure: parity=%.2f dB | asyncPasses=%u | "
                        "submits=%u | crossQueueSyncs=%u | overlap=%d | trace(tid0=%d,tid1=%d)\n",
                        rasterPsnr, statsAsyncQ.asyncComputePasses, statsAsyncQ.submissionCount,
                        statsAsyncQ.crossQueueSyncCount,
                        static_cast<int>(statsAsyncQ.hasAsyncComputeOverlap),
                        static_cast<int>(traceHasGfx), static_cast<int>(traceHasAsync));

            CYVEYL_CHECK(statsSingleQ.asyncComputePasses == 0u);
            CYVEYL_CHECK(rasterPsnr > 55.0);
            if (caps.hasDedicatedComputeQueue) {
                CYVEYL_CHECK(statsAsyncQ.asyncComputePasses >= 2u);
                CYVEYL_CHECK(statsAsyncQ.submissionCount >= 3u);
                CYVEYL_CHECK(statsAsyncQ.crossQueueSyncCount >= 2u);
                CYVEYL_CHECK(statsAsyncQ.hasAsyncComputeOverlap);
                CYVEYL_CHECK(traceHasGfx);
                if (caps.computeQueueSupportsTimestamps) {
                    CYVEYL_CHECK(traceHasAsync);
                }
            }

            // Render Mode 3 (PathTraceRealtime: Wavefront + ReSTIR DI/GI + SVGF) with AsyncCompute
            if (caps.hasRayQuery) {
                renderer.resetTemporalHistory();
                rs.mode = renderer::RenderMode::PathTraceRealtime;
                rs.enableAsyncCompute = true;
                CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
                const auto statsRtPt = renderer.lastFrameGraphStats();
                std::printf("[V04] AsyncCompute PathTraceRealtime: asyncPasses=%u | submits=%u | "
                            "crossQueueSyncs=%u | overlap=%d\n",
                            statsRtPt.asyncComputePasses, statsRtPt.submissionCount,
                            statsRtPt.crossQueueSyncCount,
                            static_cast<int>(statsRtPt.hasAsyncComputeOverlap));
                if (caps.hasDedicatedComputeQueue) {
                    CYVEYL_CHECK(statsRtPt.asyncComputePasses >= 5u);
                    CYVEYL_CHECK(statsRtPt.crossQueueSyncCount >= 3u);
                    CYVEYL_CHECK(statsRtPt.hasAsyncComputeOverlap);
                }
            }

            profiler.shutdown();
            (void)device->waitIdle();
            scene.clear();
        }

        // ---------------------------------------------------------------------
        // Subtest 1C: page decoding on the host's executor (StreamingManager::setPageExecutor):
        //             pages are decoded through the executor, and moving a registered mesh to
        //             another executor in the middle of streaming keeps its pending requests.
        // ---------------------------------------------------------------------
        {
            cyprisme::CookSettings cookCfg{};
            cookCfg.buildClusterDag = true;
            cookCfg.targetPageSizeBytes = 12u * 1024u;
            cookCfg.buildRtMetadata = true;
            auto cooked = cyprisme::cookMesh(makeHiResSphere(120.0f, 40, 64), cookCfg);
            CYVEYL_CHECK(cooked.hasValue());
            auto bytesRes = cyprisme::writeCyprismeToMemory(cooked.value().asset);
            CYVEYL_CHECK(bytesRes.hasValue());
            const auto serialized = bytesRes.takeValue();
            cyprisme::ReadOptions rootOnlyOpts{};
            rootOnlyOpts.loadAllPages = false;
            rootOnlyOpts.loadRootPageOnly = true;
            auto rootRes = cyprisme::readCyprismeFromMemory(
                cyprisme::ByteSpan{serialized.data(), serialized.size()}, rootOnlyOpts);
            CYVEYL_CHECK(rootRes.hasValue());
            auto rootAsset = rootRes.takeValue();
            u64 totalPageBytes = 0ull;
            for (const auto& p : rootAsset.pageTable) {
                totalPageBytes += p.uncompressedSize;
            }

            // Declared first: it outlives the manager, as setPageExecutor requires.
            TestPageExecutor executorA;
            TestPageExecutor executorB;
            scene::StreamingManager hostStreamer;
            CYVEYL_CHECK(
                hostStreamer.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot).isOk());
            hostStreamer.setPageExecutor(&executorA);
            CYVEYL_CHECK(hostStreamer.pageExecutor() == &executorA);

            scene::GpuScene scene(*device);
            const u32 mat = scene.addMaterial(scene::MaterialBuilder{}.baseColor(0.8f, 0.8f, 0.8f).build());
            auto mesh = scene.uploadAsset(rootAsset, "ExecutorStream").takeValue();
            (void)scene.addInstance({mesh, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, mat});

            cyprisme::PageStreamerConfig sCfg{};
            sCfg.budgetBytes = totalPageBytes * 2ull; // everything fits
            sCfg.maxLoadsPerFrame = 4u;
            CYVEYL_CHECK(hostStreamer
                             .registerStreamedMesh(scene, mesh, std::move(rootAsset), serialized,
                                                   sCfg)
                             .isOk());

            scene::Camera cam;
            cam.setPerspective(1.04719755f, kW, kH, 10.0f);
            u64 f = 1ull;
            for (; f <= 4ull; ++f) {
                cam.lookAt({-300.0, 0.0, 60.0}, {0.0, 0.0, 0.0});
                CYVEYL_CHECK(hostStreamer
                                 .updateMeshStreamingAsync(scene, mesh, {0.0, 0.0, 0.0}, cam, f, 1.2f)
                                 .isOk());
            }
            // Move to another executor in the middle of streaming: pending pages stay queued.
            hostStreamer.setPageExecutor(&executorB);
            for (; f <= 10ull; ++f) {
                CYVEYL_CHECK(hostStreamer
                                 .updateMeshStreamingAsync(scene, mesh, {0.0, 0.0, 0.0}, cam, f, 1.2f)
                                 .isOk());
            }
            CYVEYL_CHECK(hostStreamer.waitForAsyncStreamingIdle(scene, mesh, f).isOk());

            const auto st = hostStreamer.stats(mesh);
            std::printf("[V04] HostExecutor: pages=%u/%u workerLoads=%u posted(A=%u B=%u)\n",
                        st.residentPages, st.totalPages, st.asyncWorkerLoads, executorA.posted(),
                        executorB.posted());
            CYVEYL_CHECK(st.totalPages > 1u);
            CYVEYL_CHECK(st.asyncWorkerLoads > 0u);
            CYVEYL_CHECK(executorA.posted() + executorB.posted() > 0u);
            CYVEYL_CHECK(st.residentBytes <= st.budgetBytes);

            hostStreamer.shutdown();
            (void)device->waitIdle();
            scene.clear();
        }

        device->destroyTexture(outTex);
        device->destroyBuffer(rbBuf);
        streamer.shutdown();
        renderer.shutdown();
        shaderSys.clear();
        CYVEYL_CHECK(device->validationErrorCount() == 0ull);
        CYVEYL_CHECK(device->validationWarningCount() == 0ull);
    }

    // Verify pipeline cache file was automatically written on Device A shutdown
    CYVEYL_CHECK(std::filesystem::exists(cachePath));
    const u64 diskCacheFileSize =
        std::filesystem::exists(cachePath) ? std::filesystem::file_size(cachePath) : 0ull;
    CYVEYL_CHECK(diskCacheFileSize > 32ull);

    // =========================================================================
    // TEST 2: Warm PipelineCache Reload from Disk + VK_ERROR_DEVICE_LOST Recovery
    // =========================================================================
    {
        bool lostCallbackFired = false;
        rhi::DeviceLostInfo capturedLostInfo{};

        rhi::DeviceDesc warmDesc{};
        warmDesc.applicationName = "CyveylRuntimeAsyncV04_Warm";
        warmDesc.enableValidation = true;
        warmDesc.headless = true;
        warmDesc.pipelineCachePath = cachePath.string();
        warmDesc.deviceLostCallback = [&](const rhi::DeviceLostInfo& info) {
            lostCallbackFired = true;
            capturedLostInfo = info;
        };

        cyveyl::test::applyValidationPolicy(warmDesc);

        auto devRes = rhi::createVulkanDevice(warmDesc);

        if (cyveyl::test::isMissingMandatoryValidation(devRes)) {

            return cyveyl::test::kSkipExitCode;

        }
        CYVEYL_CHECK(devRes.hasValue());
        if (!devRes) return 1;
        auto device = devRes.takeValue();
        CYVEYL_CHECK(device->pipelineCacheLoadedFromDisk());

        shader::ShaderSystem shaderSys(device.get());
        shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
        shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
        shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

        const auto tWarm0 = std::chrono::steady_clock::now();
        renderer::Renderer renderer;
        CYVEYL_CHECK(
            renderer.initialize(*device, shaderSys, {srcRoot / "shaders", spvRoot, 512u}).isOk());
        const auto tWarm1 = std::chrono::steady_clock::now();
        const double warmInitMs =
            std::chrono::duration<double, std::milli>(tWarm1 - tWarm0).count();

        std::printf("[V04] PipelineCache: loadedFromDisk=%d | fileSize=%llu B | "
                    "coldInit=%.2f ms -> warmInit=%.2f ms\n",
                    static_cast<int>(device->pipelineCacheLoadedFromDisk()),
                    static_cast<unsigned long long>(diskCacheFileSize), coldInitMs, warmInitMs);

        // The cache is written beside the file, then renamed over it: when the write cannot be
        // finished the previous cache stays whole (a cut file is refused at the next start, and
        // every pipeline compiled again), and no temporary file is left behind.
        {
            const std::filesystem::path tmpPath = cachePath.string() + ".tmp";
            auto readAll = [](const std::filesystem::path& p) {
                std::ifstream f(p, std::ios::binary);
                return std::vector<char>((std::istreambuf_iterator<char>(f)),
                                         std::istreambuf_iterator<char>());
            };
            CYVEYL_CHECK(!std::filesystem::exists(tmpPath));
            const std::vector<char> before = readAll(cachePath);
            std::error_code ec;
            std::filesystem::create_directory(tmpPath, ec); // the temporary file cannot be opened
            CYVEYL_CHECK(!ec);
            CYVEYL_CHECK(!device->savePipelineCache(cachePath.string()).isOk());
            CYVEYL_CHECK(readAll(cachePath) == before);
            std::filesystem::remove(tmpPath, ec);
            CYVEYL_CHECK(device->savePipelineCache(cachePath.string()).isOk());
            CYVEYL_CHECK(!std::filesystem::exists(tmpPath));
            CYVEYL_CHECK(std::filesystem::file_size(cachePath, ec) > 32ull);
            std::printf("[V04] PipelineCache save: refused write keeps the previous %zu bytes, "
                        "no temporary file left\n", before.size());
        }

        // Simulate VK_ERROR_DEVICE_LOST and verify clean detection, callback, error propagation & shutdown
        CYVEYL_CHECK(!device->isDeviceLost());
        device->simulateDeviceLostForTesting("SimulatedGpuTdrTimeout");
        CYVEYL_CHECK(device->isDeviceLost());
        CYVEYL_CHECK(lostCallbackFired);
        CYVEYL_CHECK(capturedLostInfo.context == "SimulatedGpuTdrTimeout");

        auto lostCmd = device->beginCommandList(rhi::QueueType::Graphics);
        CYVEYL_CHECK(!lostCmd.hasValue() && lostCmd.status().code == StatusCode::DeviceLost);
        auto lostIdle = device->waitIdle();
        CYVEYL_CHECK(!lostIdle.isOk() && lostIdle.code == StatusCode::DeviceLost);

        scene::GpuScene dummyScene(*device);
        scene::Camera dummyCam;
        rhi::TextureDesc td{};
        td.extent = {64u, 64u, 1u};
        td.format = rhi::Format::RGBA8_UNORM;
        td.usage = rhi::TextureUsage::Storage;
        auto dummyTex = device->createTexture(td).takeValue();
        renderer::RenderTargetDesc dummyRt{};
        dummyRt.colorTarget = dummyTex;
        dummyRt.extent = {64u, 64u};
        renderer::RenderSettings dummyRs{};
        auto lostRender = renderer.renderFrame(dummyScene, dummyCam, dummyRt, dummyRs);
        CYVEYL_CHECK(!lostRender.isOk() && lostRender.code == StatusCode::DeviceLost);

        device->destroyTexture(dummyTex);
        renderer.shutdown();
        shaderSys.clear();
        CYVEYL_CHECK(device->validationErrorCount() == 0ull);
        CYVEYL_CHECK(device->validationWarningCount() == 0ull);
    }

    // Verify fresh Device recreation succeeds cleanly after a DeviceLost shutdown
    {
        rhi::DeviceDesc recDesc{};
        recDesc.applicationName = "CyveylRuntimeAsyncV04_Recovered";
        recDesc.enableValidation = true;
        recDesc.headless = true;
        recDesc.pipelineCachePath = cachePath.string();
        cyveyl::test::applyValidationPolicy(recDesc);
        auto recRes = rhi::createVulkanDevice(recDesc);
        if (cyveyl::test::isMissingMandatoryValidation(recRes)) {
            return cyveyl::test::kSkipExitCode;
        }
        CYVEYL_CHECK(recRes.hasValue());
        if (recRes) {
            auto recDev = recRes.takeValue();
            CYVEYL_CHECK(!recDev->isDeviceLost());
            CYVEYL_CHECK(recDev->pipelineCacheLoadedFromDisk());
            CYVEYL_CHECK(recDev->validationErrorCount() == 0ull);
        }
        std::printf("[V04] DeviceLost Recovery: callback=1 | propagation=DeviceLost | "
                    "recreate=OK\n");
    }

    // Clean up temporary files
    {
        std::error_code ec;
        std::filesystem::remove(cachePath, ec);
        std::filesystem::remove(streamedDiskPath, ec);
    }

    if (gFailures == 0) {
        std::printf(
            "Cyveyl Runtime Performance & Async v0.4 Regression PASSED (0 validation errors, 0 "
            "warnings)\n");
        return 0;
    }
    std::fprintf(stderr, "Cyveyl Runtime Performance & Async v0.4 Regression FAILED (%d checks)\n",
                 gFailures);
    return 1;
}
