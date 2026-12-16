// B8 (Cyngine neural rendering): the path tracers' shader hooks (shaders/cyveyl/hooks/PathHooks.slang).
//
// The hooked programs are built with the test's hooks module (tests/shaders/pathhooks) into
// build/shaders-pathhooks-test (plain and VK_NV_cooperative_vector variants). The module counts
// its calls in a host buffer reached through Renderer::setPathHookData() and, by a mode word,
// terminates paths, samples directions through the CyveylBsdf adapter, or rewrites a host
// material. Checked, for PathTraceOffline (ray query and ray tracing pipeline) and
// PathTraceRealtime (WavefrontTrace):
//   - with hostData = 0 (hooks inert), and with hostData set but no effect requested, the image
//     is exactly the image of Cyveyl's own SPIR-V;
//   - every hook is called, with a consistent context (pixel, index, seed, program) and vertex;
//   - one EndPath per offline path, recordedVertices = the RecordVertex calls;
//   - sampling through the adapter with Cyveyl's random numbers gives exactly the same image;
//   - terminating paths early darkens the image; the host material changes its colour;
//   - the cooperative-vector variant is loaded exactly when the device enabled the extension
//     (run twice: extension requested, then refused with DeviceDesc::disableCooperativeVector).

#include <vulkan/vulkan_core.h>

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] PathHooksRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

using namespace cyveyl;

constexpr u32 kW = 96u;
constexpr u32 kH = 64u;
constexpr u32 kSpp = 2u;
constexpr u32 kOfflineFrames = 2u;
constexpr u16 kHostMaterialId = 7u;

// Mirrors PathHookTestData of tests/shaders/pathhooks/cyveyl/hooks/PathHooks.slang
struct PathHookTestData {
    u32 mode;
    u32 resolveCalls;
    u32 hostMaterialMask;
    u32 terminateCalls;
    u32 terminated;
    u32 sampleCalls;
    u32 recordCalls;
    u32 endPathCalls;
    u32 recordedVertices;
    u32 programMask;
    u32 badContext;
    u32 badVertex;
    u32 maxBounce;
    u32 badContextBits;
    u32 badVertexBits;
    u32 pad;
    u32 maxVertexRadiance; // float bits
    u32 maxPathRadiance;   // float bits
    u32 badRadiance;
    u32 pad3;
};
static_assert(sizeof(PathHookTestData) == 80);

float floatFromBits(u32 bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

constexpr u32 kModeTerminate = 1u;
constexpr u32 kModeGuideThroughAdapter = 2u;
constexpr u32 kModeHostMaterial = 4u;
constexpr u32 kProgramWavefront = 1u << 0u;
constexpr u32 kProgramOfflineQuery = 1u << 2u;
constexpr u32 kProgramOfflineRtPipe = 1u << 3u;
constexpr u32 kProgramCoopVec = 0x100u;

cyprisme::RawMesh makeBox(float hx, float hy, float hz) {
    cyprisme::RawMesh m;
    const cyskalyr::Vec3 verts[8] = {
        {-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz},
        {-hx, -hy, hz},  {hx, -hy, hz},  {hx, hy, hz},  {-hx, hy, hz},
    };
    const int faces[6][4] = {
        {1, 2, 6, 5}, {3, 0, 4, 7}, {0, 1, 5, 4}, {2, 3, 7, 6}, {5, 6, 7, 4}, {0, 3, 2, 1},
    };
    const cyskalyr::Vec3 norms[6] = {
        {1, 0, 0}, {-1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, -1},
    };
    for (int f = 0; f < 6; ++f) {
        const cyprisme::u32 base = static_cast<cyprisme::u32>(m.positions.size());
        for (int k = 0; k < 4; ++k) {
            m.positions.push_back(verts[faces[f][k]]);
            m.normals.push_back(norms[f]);
            m.uv0.push_back({(k == 1 || k == 2) ? 1.0f : 0.0f, (k >= 2) ? 1.0f : 0.0f});
        }
        for (cyprisme::u32 i : {0u, 1u, 2u, 0u, 2u, 3u}) {
            m.indices.push_back(base + i);
        }
    }
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float phi = static_cast<float>(i) / static_cast<float>(stacks) * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            const float sx = -cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float sy = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float sz = cyskalyr::cos(phi);
            m.positions.push_back({sx * radius, sy * radius, sz * radius});
            m.normals.push_back({sx, sy, sz});
            m.uv0.push_back({u, static_cast<float>(i) / static_cast<float>(stacks)});
        }
    }
    const int ring = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            const cyprisme::u32 a = static_cast<cyprisme::u32>(i * ring + j);
            const cyprisme::u32 b = static_cast<cyprisme::u32>((i + 1) * ring + j);
            const cyprisme::u32 c = static_cast<cyprisme::u32>((i + 1) * ring + j + 1);
            const cyprisme::u32 d = static_cast<cyprisme::u32>(i * ring + j + 1);
            for (cyprisme::u32 v : {a, b, c, a, c, d}) {
                m.indices.push_back(v);
            }
        }
    }
    m.materials.push_back({"SphereMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

using Image = std::vector<u8>;

struct ImageStats {
    double luminance = 0.0;
    double blueMinusRed = 0.0;
};

ImageStats stats(const Image& img) {
    ImageStats s{};
    for (u32 i = 0u; i < kW * kH; ++i) {
        const double r = img[i * 4u + 0u];
        const double g = img[i * 4u + 1u];
        const double b = img[i * 4u + 2u];
        s.luminance += 0.2126 * r + 0.7152 * g + 0.0722 * b;
        s.blueMinusRed += b - r;
    }
    s.luminance /= double(kW * kH);
    s.blueMinusRed /= double(kW * kH);
    return s;
}

// Directory of the run: the test's hooked programs, completed with Cyveyl's other SPIR-V.
std::filesystem::path prepareHookedSpvDir() {
    namespace fs = std::filesystem;
    const fs::path hooked(CYVEYL_PATH_HOOKS_TEST_SPV_DIR);
    const fs::path main(CYVEYL_SHADER_BINARY_DIR);
    const fs::path run = hooked.parent_path() / "shaders-pathhooks-test-run";
    std::error_code ec;
    fs::remove_all(run, ec);
    fs::create_directories(run, ec);
    for (const auto& e : fs::directory_iterator(hooked)) {
        if (e.path().extension() == ".spv") {
            fs::copy_file(e.path(), run / e.path().filename(), fs::copy_options::overwrite_existing, ec);
        }
    }
    for (const auto& e : fs::directory_iterator(main)) {
        if (e.path().extension() == ".spv" && !fs::exists(run / e.path().filename())) {
            fs::copy_file(e.path(), run / e.path().filename(), ec);
        }
    }
    return run;
}

int runDevice(bool requestCoopVec, const std::filesystem::path& hookedSpvDir, bool& ranOffline) {
    VkPhysicalDeviceCooperativeVectorFeaturesNV coopVec{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
    coopVec.cooperativeVector = VK_TRUE;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylPathHooksRegression";
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    devDesc.disableCooperativeVector = !requestCoopVec;
    devDesc.hostDeviceRequest = [&](const rhi::HostDeviceQuery&) {
        rhi::HostDeviceRequest req;
        req.extensions.emplace_back(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
        req.featureChain = &coopVec;
        return req;
    };
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) return 1;
    auto device = devRes.takeValue();
    const rhi::DeviceCapabilities caps = device->capabilities();
    if (!caps.hasRayQuery) {
        std::printf("[SKIP] ray query unavailable: the path tracers are not built\n");
        return cyveyl::test::kSkipExitCode;
    }
    if (!requestCoopVec) {
        CYVEYL_CHECK(!caps.hasCooperativeVectorNv);
    }
    std::printf("[INFO] device: cooperative vector %s, ray tracing pipeline %s\n",
                caps.hasCooperativeVectorNv ? "on" : "off",
                caps.hasRayTracingPipeline ? "on" : "off");

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    // Scene: a wide floor, a wide back wall, a host-material sphere (id 7) and a chrome sphere, 4 lights.
    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;
    auto slab = cyprisme::cookMesh(makeBox(700.0f, 700.0f, 10.0f), cookCfg).takeValue().asset;
    auto back = cyprisme::cookMesh(makeBox(10.0f, 700.0f, 500.0f), cookCfg).takeValue().asset;
    auto ball = cyprisme::cookMesh(makeSphere(75.0f, 16, 24), cookCfg).takeValue().asset;

    scene::GpuScene gpuScene(*device);
    auto mSlab = gpuScene.uploadAsset(slab, "Slab").takeValue();
    auto mBack = gpuScene.uploadAsset(back, "Back").takeValue();
    auto mBall = gpuScene.uploadAsset(ball, "Ball").takeValue();
    const u32 matWhite = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.76f, 0.76f, 0.76f).roughness(0.85f).build());
    scene::MaterialBuilder hostMatBuilder{};
    hostMatBuilder.baseColor(0.80f, 0.20f, 0.10f).roughness(0.6f).hostMaterial(kHostMaterialId);
    hostMatBuilder.flags(cyprisme::SurfaceFlags::DefaultOpaque); // keeps the host id
    CYVEYL_CHECK((hostMatBuilder.mat.surfaceFlags >> 16u) == kHostMaterialId);
    const u32 matHost = gpuScene.addMaterial(hostMatBuilder.build());
    const u32 matChrome = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.95f, 0.80f, 0.40f).metallic(1.0f).roughness(0.22f).build());
    (void)gpuScene.addInstance({mSlab, {0.0, 0.0, -200.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mBack, {250.0, 0.0, 290.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mBall, {35.0, -85.0, -115.0}, {}, {1, 1, 1}, matHost});
    (void)gpuScene.addInstance({mBall, {-25.0, +90.0, -115.0}, {}, {1, 1, 1}, matChrome});
    for (int i = 0; i < 4; ++i) {
        scene::LightDesc l{};
        l.type = scene::LightType::Point;
        l.worldPos = {-60.0 + (i / 2) * 120.0, -150.0 + (i % 2) * 300.0, 160.0};
        l.color = {1.0f, 0.95f, 0.9f};
        l.intensity = 1.2f;
        l.range = 1400.0f;
        gpuScene.addLight(l);
    }

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-450.0, 0.0, -20.0}, {0.0, 0.0, -110.0}); // surfaces fill the view

    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto outTex = device->createTexture(outDesc).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    rhi::BufferDesc ldrDesc{};
    ldrDesc.size = u64(kW) * kH * 4ull;
    ldrDesc.usage = rhi::BufferUsage::TransferDst;
    ldrDesc.memory = rhi::MemoryUsage::GpuToCpu;
    ldrDesc.registerBindless = false;
    auto ldrBuf = device->createBuffer(ldrDesc).takeValue();

    rhi::BufferDesc dataDesc{};
    dataDesc.size = sizeof(PathHookTestData);
    dataDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                     rhi::BufferUsage::TransferDst;
    dataDesc.memory = rhi::MemoryUsage::CpuToGpu;
    dataDesc.debugName = "TestPathHookData";
    auto dataBuf = device->createBuffer(dataDesc).takeValue();
    const u64 dataAddr = device->getBufferDeviceAddress(dataBuf);

    auto resetData = [&](u32 mode) {
        PathHookTestData d{};
        d.mode = mode;
        CYVEYL_CHECK(device->uploadBuffer(dataBuf, &d, sizeof(d)).isOk());
    };
    auto readData = [&]() {
        PathHookTestData d{};
        std::memcpy(&d, device->bufferInfo(dataBuf).value().mappedData, sizeof(d));
        return d;
    };
    auto readImage = [&]() {
        auto cmd = device->beginCommandList(rhi::QueueType::Graphics);
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmd.value()->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, ldrBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(cmd.takeValue()).isOk());
        const u8* px = static_cast<const u8*>(device->bufferInfo(ldrBuf).value().mappedData);
        return Image(px, px + kW * kH * 4u);
    };

    renderer::RenderSettings base{};
    base.enableAutoExposure = false;
    base.enableBloom = false;
    base.enableGtao = false;
    base.enableTaa = false;
    base.enableAsyncCompute = false;
    base.framesInFlight = 1u;
    base.maxBounces = 4u;
    base.samplesPerPixel = kSpp;

    // Offline: kOfflineFrames frames from a reset accumulation
    auto renderOffline = [&](renderer::Renderer& r, bool hwRt) {
        renderer::RenderSettings s = base;
        s.mode = renderer::RenderMode::PathTraceOffline;
        s.preferHardwareRtPipeline = hwRt;
        for (u32 f = 0u; f < kOfflineFrames; ++f) {
            s.resetAccumulation = (f == 0u);
            CYVEYL_CHECK(r.renderFrame(gpuScene, cam, rt, s).isOk());
            CYVEYL_CHECK(device->waitIdle().isOk());
        }
        return readImage();
    };
    auto renderRealtime = [&](renderer::Renderer& r, u32 frames) {
        renderer::RenderSettings s = base;
        s.mode = renderer::RenderMode::PathTraceRealtime;
        s.realtimePathTracer = renderer::RealtimePathTracer::RestirDiGi;
        for (u32 f = 0u; f < frames; ++f) {
            s.resetAccumulation = (f == 0u);
            CYVEYL_CHECK(r.renderFrame(gpuScene, cam, rt, s).isOk());
            CYVEYL_CHECK(device->waitIdle().isOk());
        }
        return readImage();
    };

    const bool hwRtAvailable = caps.hasRayTracingPipeline;
    std::vector<bool> offlinePaths{false};
    if (hwRtAvailable) {
        offlinePaths.push_back(true);
    }

    // ---- Reference images: Cyveyl's own SPIR-V
    std::vector<Image> reference;
    {
        renderer::Renderer ref;
        renderer::RendererDesc rDesc{};
        rDesc.shaderSourceRoot = srcRoot / "shaders";
        rDesc.precompiledSpvDir = spvRoot;
        CYVEYL_CHECK(ref.initialize(*device, shaderSys, rDesc).isOk());
        CYVEYL_CHECK(!ref.pathTracerCoopVec()); // the default build has no .coopvec.spv
        for (bool hw : offlinePaths) {
            reference.push_back(renderOffline(ref, hw));
        }
        ref.shutdown();
    }

    // ---- The hooked programs (sources unreachable: the precompiled SPIR-V is always used)
    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = hookedSpvDir / "no-sources";
    rDesc.precompiledSpvDir = hookedSpvDir;
    CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());
    // The tracers are loaded with their technique (first frame, or prepareTechniques()).
    CYVEYL_CHECK(!renderer.pathTracerCoopVec());
    CYVEYL_CHECK(renderer.prepareTechniques(renderer::RendererTechnique::All).isOk());
    CYVEYL_CHECK(renderer.pathTracerCoopVec() == caps.hasCooperativeVectorNv);
    const u32 variantBit = caps.hasCooperativeVectorNv ? kProgramCoopVec : 0u;

    for (size_t k = 0; k < offlinePaths.size(); ++k) {
        const bool hw = offlinePaths[k];
        const u32 programBit = hw ? kProgramOfflineRtPipe : kProgramOfflineQuery;
        const char* label = hw ? "offline RT pipeline" : "offline ray query";
        const ImageStats refStats = stats(reference[k]);

        // 1. hostData = 0: the hooks do nothing
        renderer.setPathHookData(0ull);
        resetData(0u);
        Image img = renderOffline(renderer, hw);
        CYVEYL_CHECK(img == reference[k]);
        PathHookTestData d = readData();
        CYVEYL_CHECK(d.resolveCalls == 0u && d.terminateCalls == 0u && d.endPathCalls == 0u);

        // 2. Counting only: same image, every hook called, consistent context and vertices
        renderer.setPathHookData(dataAddr);
        CYVEYL_CHECK(renderer.pathHookData() == dataAddr);
        resetData(0u);
        img = renderOffline(renderer, hw);
        CYVEYL_CHECK(img == reference[k]);
        d = readData();
        const u32 paths = kW * kH * kSpp * kOfflineFrames;
        std::printf("[INFO] %s: resolve %u terminate %u sample %u record %u endPath %u (paths %u) "
                    "programs 0x%x maxBounce %u bad %u/0x%x %u/0x%x\n",
                    label, d.resolveCalls, d.terminateCalls, d.sampleCalls, d.recordCalls,
                    d.endPathCalls, paths, d.programMask, d.maxBounce, d.badContext,
                    d.badContextBits, d.badVertex, d.badVertexBits);
        CYVEYL_CHECK(d.resolveCalls > 0u);
        CYVEYL_CHECK(d.hostMaterialMask == (1u << kHostMaterialId));
        CYVEYL_CHECK(d.terminateCalls >= paths / 2u);
        CYVEYL_CHECK(d.sampleCalls > 0u && d.recordCalls > 0u);
        CYVEYL_CHECK(d.endPathCalls == paths);
        CYVEYL_CHECK(d.recordedVertices == d.recordCalls);
        CYVEYL_CHECK(d.programMask == (programBit | variantBit));
        CYVEYL_CHECK(d.badContext == 0u);
        CYVEYL_CHECK(d.badVertex == 0u);
        CYVEYL_CHECK(d.maxBounce >= 2u && d.maxBounce < base.maxBounces + 1u);
        // PathVertex::radiance: what the path gathered up to a vertex, never more than it ends with.
        std::printf("[INFO] %s: largest vertex radiance %.4f, largest path radiance %.4f, bad %u\n",
                    label, floatFromBits(d.maxVertexRadiance), floatFromBits(d.maxPathRadiance),
                    d.badRadiance);
        CYVEYL_CHECK(d.badRadiance == 0u);
        CYVEYL_CHECK(floatFromBits(d.maxVertexRadiance) > 0.0f);
        CYVEYL_CHECK(floatFromBits(d.maxVertexRadiance) <= floatFromBits(d.maxPathRadiance));

        // 3. Direction sampled by the host through the adapter, with Cyveyl's random numbers
        resetData(kModeGuideThroughAdapter);
        img = renderOffline(renderer, hw);
        CYVEYL_CHECK(img == reference[k]);
        CYVEYL_CHECK(readData().sampleCalls > 0u);

        // 4. Early termination (cached radiance 0 from the third vertex): darker
        resetData(kModeTerminate);
        img = renderOffline(renderer, hw);
        d = readData();
        const ImageStats termStats = stats(img);
        std::printf("[INFO] %s: luminance %.2f -> %.2f with termination (%u paths cut)\n", label,
                    refStats.luminance, termStats.luminance, d.terminated);
        CYVEYL_CHECK(d.terminated > 0u);
        CYVEYL_CHECK(termStats.luminance < refStats.luminance - 0.05);

        // 5. Host material: the red sphere becomes blue
        resetData(kModeHostMaterial);
        img = renderOffline(renderer, hw);
        const ImageStats matStats = stats(img);
        std::printf("[INFO] %s: blue - red %.2f -> %.2f with the host material\n", label,
                    refStats.blueMinusRed, matStats.blueMinusRed);
        CYVEYL_CHECK(matStats.blueMinusRed > refStats.blueMinusRed + 2.0);
        ranOffline = true;
    }

    // ---- PathTraceRealtime (ReSTIR DI/GI): WavefrontTrace secondary paths
    {
        renderer.setPathHookData(dataAddr);
        resetData(0u);
        const Image img = renderRealtime(renderer, 3u);
        PathHookTestData d = readData();
        std::printf("[INFO] realtime: resolve %u terminate %u sample %u record %u endPath %u "
                    "programs 0x%x maxBounce %u bad %u/0x%x %u/0x%x\n",
                    d.resolveCalls, d.terminateCalls, d.sampleCalls, d.recordCalls,
                    d.endPathCalls, d.programMask, d.maxBounce, d.badContext, d.badContextBits,
                    d.badVertex, d.badVertexBits);
        CYVEYL_CHECK(d.terminateCalls > 0u && d.sampleCalls > 0u && d.endPathCalls > 0u);
        CYVEYL_CHECK(d.resolveCalls > 0u && d.hostMaterialMask == (1u << kHostMaterialId));
        CYVEYL_CHECK(d.recordedVertices == d.recordCalls);
        CYVEYL_CHECK(d.programMask == (kProgramWavefront | variantBit));
        CYVEYL_CHECK(d.badContext == 0u && d.badVertex == 0u);
        CYVEYL_CHECK(d.maxBounce >= 1u);
        CYVEYL_CHECK(stats(img).luminance > 1.0);
        CYVEYL_CHECK(d.badRadiance == 0u);
        CYVEYL_CHECK(floatFromBits(d.maxVertexRadiance) > 0.0f);
        CYVEYL_CHECK(floatFromBits(d.maxVertexRadiance) <= floatFromBits(d.maxPathRadiance));

        resetData(kModeTerminate);
        (void)renderRealtime(renderer, 2u);
        CYVEYL_CHECK(readData().terminated > 0u);

        renderer.setPathHookData(0ull);
        resetData(0u);
        (void)renderRealtime(renderer, 1u);
        CYVEYL_CHECK(readData().terminateCalls == 0u);
    }

    renderer.shutdown();

    // ---- The host's tracers from their own directory, their hooks module chosen by name
    // (Renderer::setPathTracerSpvDir; built with CYVEYL_PATH_HOOKS_MODULE=PathHooks and Cyveyl's
    // shader folder first): every other program from Cyveyl's SPIR-V, same image, same calls.
    {
        renderer::Renderer named;
        renderer::RendererDesc nDesc{};
        nDesc.shaderSourceRoot = srcRoot / "shaders";
        nDesc.precompiledSpvDir = spvRoot;
        named.setPathTracerSpvDir(CYVEYL_PATH_HOOKS_NAMED_SPV_DIR, "PathHooks");
        CYVEYL_CHECK(named.initialize(*device, shaderSys, nDesc).isOk());
        CYVEYL_CHECK(!named.pathTracerCoopVec()); // no .coopvec.spv in that directory
        named.setPathHookData(dataAddr);
        resetData(0u);
        const Image img = renderOffline(named, false);
        CYVEYL_CHECK(img == reference[0]);
        const PathHookTestData d = readData();
        std::printf("[INFO] named hooks module: endPath %u, programs 0x%x\n", d.endPathCalls,
                    d.programMask);
        CYVEYL_CHECK(d.endPathCalls == kW * kH * kSpp * kOfflineFrames);
        CYVEYL_CHECK(d.programMask == kProgramOfflineQuery);
        CYVEYL_CHECK(d.badRadiance == 0u && d.badVertex == 0u);
        named.shutdown();
        // Back to Cyveyl's own tracers with the next initialize().
        named.setPathTracerSpvDir({});
        CYVEYL_CHECK(named.initialize(*device, shaderSys, nDesc).isOk());
        named.setPathHookData(dataAddr);
        resetData(0u);
        CYVEYL_CHECK(renderOffline(named, false) == reference[0]);
        CYVEYL_CHECK(readData().endPathCalls == 0u);
        named.shutdown();
    }

    device->destroyBuffer(dataBuf);
    device->destroyBuffer(ldrBuf);
    device->destroyTexture(outTex);
    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());
    const u64 valErr = device->validationErrorCount();
    const u64 valWarn = device->validationWarningCount();
    std::printf("[INFO] Vulkan Validation summary: enabled=%d errors=%llu warnings=%llu\n",
                static_cast<int>(device->validationEnabled()),
                static_cast<unsigned long long>(valErr), static_cast<unsigned long long>(valWarn));
    CYVEYL_CHECK(valErr == 0ull);
    CYVEYL_CHECK(valWarn == 0ull);
    return 0;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::filesystem::path hookedDir = prepareHookedSpvDir();
    bool ranOffline = false;
    for (bool coop : {true, false}) {
        std::printf("[INFO] run with VK_NV_cooperative_vector %s\n", coop ? "requested" : "refused");
        const int rc = runDevice(coop, hookedDir, ranOffline);
        if (rc != 0) {
            return rc;
        }
    }
    if (gFailures != 0) {
        std::printf("[FAIL] PathHooksRegression: %d check(s) failed\n", gFailures);
        return 1;
    }
    std::printf("[PASS] PathHooksRegression (offline %s)\n", ranOffline ? "checked" : "skipped");
    return 0;
}
