#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] RasterVsPathTraceRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

// Axis-aligned box centred on the origin, half extents in centimetres along X (forward),
// Y (right) and Z (up).
cyprisme::RawMesh makeBox(float hx, float hy, float hz,
                          cyprisme::SurfaceFlags flags = cyprisme::SurfaceFlags::DefaultOpaque) {
    cyprisme::RawMesh m;
    const cyskalyr::Vec3 verts[8] = {
        {-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz},
        {-hx, -hy, hz},  {hx, -hy, hz},  {hx, hy, hz},  {-hx, hy, hz},
    };
    // Face corners k = 0..3 get uv (0,0), (1,0), (1,1), (0,1); the triangles (0, 1, 2) and
    // (0, 2, 3) have cross(b - a, c - a) along the outward normal.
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
        m.indices.push_back(base + 0);
        m.indices.push_back(base + 1);
        m.indices.push_back(base + 2);
        m.indices.push_back(base + 0);
        m.indices.push_back(base + 2);
        m.indices.push_back(base + 3);
    }
    m.materials.push_back({"BoxMat", flags, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            // Poles along +Z (v = 0 at the top pole).
            const float sx = -cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float sy = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float sz = cyskalyr::cos(phi);
            m.positions.push_back({sx * radius, sy * radius, sz * radius});
            m.normals.push_back({sx, sy, sz});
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
    if (mse <= 1e-12) {
        return 99.0;
    }
    return 10.0 * cyskalyr::log10(1.0 / mse);
}

double computeMeanLum(const std::vector<cyveyl::u8>& img) {
    double sum = 0.0;
    const std::size_t pxCount = img.size() / 4u;
    for (std::size_t i = 0; i < pxCount; ++i) {
        const double r = img[i * 4u + 0u] / 255.0;
        const double g = img[i * 4u + 1u] / 255.0;
        const double b = img[i * 4u + 2u] / 255.0;
        sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    return sum / static_cast<double>(pxCount);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylRasterVsPathTraceRegression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) {
        return 1;
    }
    auto device = devRes.takeValue();
    // Without ray query the renderer falls back to raster: the comparison would be raster vs
    // raster and pass for the wrong reason -> skip instead.
    if (cyveyl::test::skipWithoutRayQuery(*device, "RasterVsPathTraceRegression")) {
        return cyveyl::test::kSkipExitCode;
    }

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcRoot / "shaders";
    rDesc.precompiledSpvDir = spvRoot;
    CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());

    // Build a Cornell-Box-style PBR room cooked with Cyprisme::Cook (with RT metadata & DAG)
    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;

    auto slabWallAsset = cyprisme::cookMesh(makeBox(250.0f, 250.0f, 10.0f), cookCfg).takeValue().asset;
    auto sideWallAsset = cyprisme::cookMesh(makeBox(250.0f, 10.0f, 250.0f), cookCfg).takeValue().asset;
    auto backWallAsset = cyprisme::cookMesh(makeBox(10.0f, 250.0f, 250.0f), cookCfg).takeValue().asset;
    auto lightBoxAsset = cyprisme::cookMesh(makeBox(80.0f, 80.0f, 5.0f), cookCfg).takeValue().asset;
    auto sphereAsset = cyprisme::cookMesh(makeSphere(75.0f, 16, 24), cookCfg).takeValue().asset;

    scene::GpuScene gpuScene(*device);
    auto mSlab = gpuScene.uploadAsset(slabWallAsset, "CornellFloorCeil").takeValue();
    auto mSide = gpuScene.uploadAsset(sideWallAsset, "CornellSideWall").takeValue();
    auto mBack = gpuScene.uploadAsset(backWallAsset, "CornellBackWall").takeValue();
    auto mLight = gpuScene.uploadAsset(lightBoxAsset, "CornellCeilingLight").takeValue();
    auto mSphere = gpuScene.uploadAsset(sphereAsset, "CornellSphere").takeValue();

    const u32 matWhite = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.75f, 0.75f, 0.75f).roughness(0.85f).build());
    const u32 matRed = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.78f, 0.12f, 0.10f).roughness(0.85f).build());
    const u32 matGreen = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.12f, 0.72f, 0.14f).roughness(0.85f).build());
    const u32 matGold = gpuScene.addMaterial(scene::MaterialBuilder{}
                                                 .baseColor(0.98f, 0.78f, 0.32f)
                                                 .metallic(1.0f)
                                                 .roughness(0.18f)
                                                 .build());
    const u32 matEmissive = gpuScene.addMaterial(scene::MaterialBuilder{}
                                                     .baseColor(0.1f, 0.1f, 0.1f)
                                                     .emission(10.0f, 9.5f, 8.5f)
                                                     .build());

    // Cornell Box walls + spheres
    (void)gpuScene.addInstance({mSlab, {0.0, 0.0, -200.0}, {}, {1, 1, 1}, matWhite});   // Floor
    (void)gpuScene.addInstance({mSlab, {0.0, 0.0, +200.0}, {}, {1, 1, 1}, matWhite});   // Ceiling
    (void)gpuScene.addInstance({mBack, {250.0, 0.0, 0.0}, {}, {1, 1, 1}, matWhite});   // Back
    (void)gpuScene.addInstance({mSide, {0.0, -250.0, 0.0}, {}, {1, 1, 1}, matRed});     // Left Red
    (void)gpuScene.addInstance({mSide, {0.0, +250.0, 0.0}, {}, {1, 1, 1}, matGreen});   // Right Green
    (void)gpuScene.addInstance({mLight, {0.0, 0.0, +188.0}, {}, {1, 1, 1}, matEmissive});
    (void)gpuScene.addInstance({mSphere, {35.0, -85.0, -115.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mSphere, {-25.0, +90.0, -115.0}, {}, {1, 1, 1}, matGold});

    // Ceiling point light matching emissive panel position
    scene::LightDesc ceilingLight{};
    ceilingLight.type = scene::LightType::Point;
    ceilingLight.worldPos = {0.0, 0.0, 165.0};
    ceilingLight.color = {1.0f, 0.96f, 0.88f};
    ceilingLight.intensity = 14.0f;
    ceilingLight.range = 1600.0f;
    gpuScene.addLight(ceilingLight);

    constexpr u32 kW = 192u;
    constexpr u32 kH = 192u;
    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-460.0, 0.0, 0.0}, {0.0, 0.0, -10.0});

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

    auto readbackImage = [&]() -> std::vector<u8> {
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmdRes.value()->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, rbBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
        std::vector<u8> out(static_cast<usize>(rbDesc.size));
        std::memcpy(out.data(), device->bufferInfo(rbBuf).value().mappedData, out.size());
        return out;
    };

    // Common exposure & AgX tonemapper across all 3 modes for apples-to-apples comparison
    renderer::RenderSettings baseSettings{};
    baseSettings.toneMapper = renderer::ToneMapOperator::AgX;
    baseSettings.enableAutoExposure = false;
    baseSettings.enableBloom = false;
    baseSettings.enableTaa = false;
    baseSettings.exposureBias = -0.3f;

    // 1. Mode 1 — Pure Raster
    renderer.resetTemporalHistory();
    auto sRaster = baseSettings;
    sRaster.mode = renderer::RenderMode::RasterPure;
    CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sRaster).isOk());
    const auto imgRaster = readbackImage();

    // 2. Mode 2 — Hybrid (Visibility Buffer + VK_KHR_ray_query soft shadows & 1-bounce reflections/GI)
    // Run 8 temporal frames with TAA enabled (standard real-time Hybrid usage) to converge stochastic GI
    renderer.resetTemporalHistory();
    auto sHybrid = baseSettings;
    sHybrid.mode = renderer::RenderMode::Hybrid;
    sHybrid.enableTaa = true;
    for (u32 f = 0u; f < 8u; ++f) {
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sHybrid).isOk());
    }
    const auto imgHybrid = readbackImage();

    // Verify RT scene acceleration structures built from Cyprisme descriptors
    if (device->capabilities().hasRayQuery) {
        CYVEYL_CHECK(renderer.rtScene() != nullptr && renderer.rtScene()->isReady());
        const auto rtStats = renderer.rtScene()->stats();
        std::printf("[INFO] RtScene: BLAS=%u instances=%u clusterGroups=%u clasClusters=%u "
                    "hwCLAS=%d\n",
                    rtStats.blasCount, rtStats.instanceCount, rtStats.clusterGroupCount,
                    rtStats.clasClusterCount, static_cast<int>(rtStats.clasHardwareSupported));
        CYVEYL_CHECK(rtStats.blasCount == 5u);
        CYVEYL_CHECK(rtStats.instanceCount == 8u);
        CYVEYL_CHECK(rtStats.clasClusterCount > 0u);
    }

    // 3. Mode 3 — Progressive Unbiased Ground-Truth Path Tracer (32 accumulated frames)
    renderer.resetTemporalHistory();
    auto sPt = baseSettings;
    sPt.mode = renderer::RenderMode::PathTraceOffline;
    sPt.maxBounces = 4u;
    constexpr u32 kPtSamples = 32u;
    for (u32 s = 0u; s < kPtSamples; ++s) {
        sPt.resetAccumulation = (s == 0u);
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sPt).isOk());
    }
    {
        bool modeKnown = false;
        CYVEYL_CHECK(cyveyl::test::reportedModeMatches(renderer.lastFrameGraphStats(), sPt.mode, modeKnown));
        if (!modeKnown) {
            std::printf("[INFO] effective render mode not reported by FrameGraphStats (check skipped)\n");
        }
    }
    const auto imgPt = readbackImage();
    CYVEYL_CHECK(renderer.pathTraceAccumulatedSamples() == kPtSamples);

    const double lumRaster = computeMeanLum(imgRaster);
    const double lumHybrid = computeMeanLum(imgHybrid);
    const double lumPt = computeMeanLum(imgPt);
    const double psnrRasterVsPt = computePsnr(imgRaster, imgPt);
    const double psnrHybridVsPt = computePsnr(imgHybrid, imgPt);

    std::printf(
        "[INFO] Cornell Box meanLum: Raster=%.3f Hybrid=%.3f GroundTruthPT(32spp)=%.3f\n",
        lumRaster, lumHybrid, lumPt);
    std::printf("[INFO] PSNR vs Ground Truth PT: Raster=%.2f dB | Hybrid=%.2f dB\n",
                psnrRasterVsPt, psnrHybridVsPt);

    CYVEYL_CHECK(lumRaster > 0.08 && lumRaster < 0.90);
    CYVEYL_CHECK(lumHybrid > 0.08 && lumHybrid < 0.90);
    CYVEYL_CHECK(lumPt > 0.08 && lumPt < 0.90);
    // Hybrid (with ray-traced shadows + 1-bounce GI/reflections) must closely track Ground-Truth PT
    // and clearly outperform Pure Raster!
    // Measured after the audit fixes (shared light model, AgX, BSDF): Raster 15.2 dB, Hybrid
    // 16.5 dB (Hybrid = 1 traced bounce vs 4-bounce reference in a high-albedo box).
    CYVEYL_CHECK(psnrRasterVsPt > 13.5);
    CYVEYL_CHECK(psnrHybridVsPt > 16.0);
    CYVEYL_CHECK(psnrHybridVsPt > psnrRasterVsPt);

    // Cleanup & assert 0 Validation Layer errors/warnings
    device->destroyBuffer(rbBuf);
    device->destroyTexture(outTex);
    renderer.shutdown();
    gpuScene.clear();
    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());

    const u64 valErr = device->validationErrorCount();
    const u64 valWarn = device->validationWarningCount();
    std::printf("[INFO] Vulkan Validation summary: enabled=%d errors=%llu warnings=%llu\n",
                static_cast<int>(device->validationEnabled()),
                static_cast<unsigned long long>(valErr), static_cast<unsigned long long>(valWarn));
    CYVEYL_CHECK(valErr == 0ull);
    CYVEYL_CHECK(valWarn == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl RasterVsPathTraceRegression FAILED (%d failures)\n",
                     gFailures);
        return 1;
    }
    std::printf("Cyveyl RasterVsPathTraceRegression PASSED\n");
    return 0;
}
