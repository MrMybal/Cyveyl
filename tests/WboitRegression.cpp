#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

using namespace cyveyl;

namespace {

// Quad in the YZ plane facing -X (towards a camera looking down +X): halfW along Y (right),
// halfH along Z (up).
cyprisme::RawMesh makeQuad(float halfW, float halfH) {
    cyprisme::RawMesh m;
    m.positions = {
        {0.0f, -halfW, -halfH},
        {0.0f, halfW, -halfH},
        {0.0f, halfW, halfH},
        {0.0f, -halfW, halfH},
    };
    m.normals = {
        {-1.0f, 0.0f, 0.0f},
        {-1.0f, 0.0f, 0.0f},
        {-1.0f, 0.0f, 0.0f},
        {-1.0f, 0.0f, 0.0f},
    };
    m.uv0 = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    m.indices = {0u, 2u, 1u, 0u, 3u, 2u}; // clockwise seen from -X: cross(b - a, c - a) = -X
    m.materials.push_back({"QuadMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

double computePsnr(const std::vector<u8>& a, const std::vector<u8>& b) {
    if (a.size() != b.size() || a.empty()) {
        return 0.0;
    }
    double mse = 0.0;
    const usize pixelCount = a.size() / 4u;
    for (usize i = 0u; i < pixelCount; ++i) {
        for (usize c = 0u; c < 3u; ++c) {
            const double d =
                static_cast<double>(a[i * 4u + c]) - static_cast<double>(b[i * 4u + c]);
            mse += d * d;
        }
    }
    mse /= static_cast<double>(pixelCount * 3u);
    if (mse < 1e-9) {
        return 99.0;
    }
    return 10.0 * cyskalyr::log10((255.0 * 255.0) / mse);
}

std::vector<u8> readbackTarget(rhi::Device& device, rhi::TextureHandle tex, u32 w, u32 h) {
    const u64 bytes = static_cast<u64>(w) * h * 4ull;
    rhi::BufferDesc rbDesc{};
    rbDesc.size = bytes;
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.registerBindless = false;
    rbDesc.debugName = "WboitTest.Readback";
    auto rb = device.createBuffer(rbDesc).takeValue();

    auto cmd = device.beginCommandList().takeValue();
    rhi::BufferTextureCopyRegion reg{};
    reg.textureExtent = {w, h, 1u};
    cmd->copyTextureToBuffer(tex, rhi::TextureLayout::TransferSrc, rb, reg);
    (void)device.submitAndWait(std::move(cmd));

    std::vector<u8> out(static_cast<usize>(bytes));
    (void)device.readBuffer(rb, out.data(), bytes);
    device.destroyBuffer(rb);
    return out;
}

struct MeanRgb {
    double r = 0.0;
    double g = 0.0;
    double b = 0.0;
};

MeanRgb sampleCenterPatch(const std::vector<u8>& img, u32 w, u32 h, u32 halfPatch = 24u) {
    MeanRgb m{};
    u64 cnt = 0u;
    const u32 cx = w / 2u;
    const u32 cy = h / 2u;
    for (u32 y = cy - halfPatch; y < cy + halfPatch; ++y) {
        for (u32 x = cx - halfPatch; x < cx + halfPatch; ++x) {
            const usize idx = (static_cast<usize>(y) * w + x) * 4u;
            m.r += img[idx + 0u];
            m.g += img[idx + 1u];
            m.b += img[idx + 2u];
            ++cnt;
        }
    }
    if (cnt > 0u) {
        m.r /= static_cast<double>(cnt);
        m.g /= static_cast<double>(cnt);
        m.b /= static_cast<double>(cnt);
    }
    return m;
}

} // namespace

int main() {
    rhi::DeviceDesc devDesc{};
    devDesc.enableValidation = true;
    devDesc.headless = true;
    devDesc.applicationName = "CyveylWboitRegression";
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[WBOIT] createVulkanDevice failed: %s\n",
                     devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();

    const std::filesystem::path srcShaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
    const std::filesystem::path spvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);

    shader::ShaderSystem shaderSys(device.get());
    shaderSys.addDefaultIncludeDir(srcShaders);
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcShaders;
    rDesc.precompiledSpvDir = spvDir;
    rDesc.shadowMapResolution = 512u;
    if (!renderer.initialize(*device, shaderSys, rDesc).isOk()) {
        std::fprintf(stderr, "[WBOIT] Renderer init failed\n");
        return 1;
    }

    constexpr u32 kW = 320u;
    constexpr u32 kH = 240u;

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    td.debugName = "WboitTest.ColorTarget";
    auto targetTex = device->createTexture(td).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = targetTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    // Cook shared quad geometry once
    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    auto wallAsset = cyprisme::cookMesh(makeQuad(300.0f, 300.0f), cookCfg).takeValue().asset;
    auto paneAsset = cyprisme::cookMesh(makeQuad(135.0f, 135.0f), cookCfg).takeValue().asset;

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-100.0, 0.0, 0.0}, {400.0, 0.0, 0.0});

    renderer::RenderSettings baseSettings{};
    baseSettings.mode = renderer::RenderMode::RasterPure;
    baseSettings.enableWboit = true;
    baseSettings.enableTaa = false;
    baseSettings.enableBloom = false;
    baseSettings.enableAutoExposure = false;
    baseSettings.enableGtao = false;
    baseSettings.enableShadows = false;
    baseSettings.enableHizOcclusionCull = false;
    baseSettings.enableNormalConeCull = false;

    auto renderPaneScene = [&](const std::vector<int>& paneOrder, bool addHiddenBehindWall,
                               bool useTransmissiveGlass,
                               renderer::RenderMode mode) -> std::vector<u8> {
        scene::GpuScene scene(*device);

        const auto wallMesh = scene.uploadAsset(wallAsset, "OpaqueWall").takeValue();
        const auto paneMesh = scene.uploadAsset(paneAsset, "TranslucentPane").takeValue();

        const u32 matWall = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.14f, 0.15f, 0.18f).roughness(0.85f).build());
        const u32 matRed =
            useTransmissiveGlass
                ? scene.addMaterial(scene::MaterialBuilder{}
                                        .baseColor(0.95f, 0.06f, 0.06f)
                                        .roughness(0.45f)
                                        .transmission(0.48f, 0.95f, 0.08f, 0.08f)
                                        .build())
                : scene.addMaterial(scene::MaterialBuilder{}
                                        .baseColor(0.95f, 0.06f, 0.06f)
                                        .roughness(0.55f)
                                        .opacity(0.50f)
                                        .build());
        const u32 matGreen =
            useTransmissiveGlass
                ? scene.addMaterial(scene::MaterialBuilder{}
                                        .baseColor(0.06f, 0.95f, 0.10f)
                                        .roughness(0.45f)
                                        .transmission(0.48f, 0.08f, 0.95f, 0.12f)
                                        .build())
                : scene.addMaterial(scene::MaterialBuilder{}
                                        .baseColor(0.06f, 0.95f, 0.10f)
                                        .roughness(0.55f)
                                        .opacity(0.50f)
                                        .build());
        const u32 matBlue =
            useTransmissiveGlass
                ? scene.addMaterial(scene::MaterialBuilder{}
                                        .baseColor(0.08f, 0.18f, 0.98f)
                                        .roughness(0.45f)
                                        .transmission(0.48f, 0.10f, 0.22f, 0.98f)
                                        .build())
                : scene.addMaterial(scene::MaterialBuilder{}
                                        .baseColor(0.08f, 0.18f, 0.98f)
                                        .roughness(0.55f)
                                        .opacity(0.50f)
                                        .build());
        const u32 matHiddenYellow = scene.addMaterial(scene::MaterialBuilder{}
                                                          .baseColor(1.0f, 1.0f, 0.05f)
                                                          .emission(8.0f, 8.0f, 0.2f)
                                                          .opacity(0.85f)
                                                          .build());

        // Opaque backdrop wall at x = 500
        (void)scene.addInstance({wallMesh, {500.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matWall});

        // 3 overlapping translucent panes at distinct depths in front of the wall:
        //   0 = Red   at x = 160 (closest to camera, y offset -22)
        //   1 = Green at x = 280 (middle, y offset   0)
        //   2 = Blue  at x = 400 (farthest, y offset +22)
        const double paneX[3] = {160.0, 280.0, 400.0};
        const double paneY[3] = {-22.0, 0.0, 22.0};
        const u32 paneMat[3] = {matRed, matGreen, matBlue};

        for (int id : paneOrder) {
            (void)scene.addInstance(
                {paneMesh, {paneX[id], paneY[id], 0.0}, {}, {1.0f, 1.0f, 1.0f}, paneMat[id]});
        }

        if (addHiddenBehindWall) {
            // Bright emissive translucent pane placed BEHIND the opaque wall (must be 100% occluded!)
            (void)scene.addInstance(
                {paneMesh, {620.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matHiddenYellow});
        }

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.48f, 0.55f, 0.68f};
        sun.color = {1.0f, 1.0f, 1.0f};
        sun.intensity = 2.0f;
        scene.addLight(sun);

        renderer.resetTemporalHistory();
        renderer::RenderSettings s = baseSettings;
        s.mode = mode;

        Status st = renderer.renderFrame(scene, cam, rt, s);
        if (!st.isOk()) {
            std::fprintf(stderr, "[WBOIT] renderFrame failed: %s\n", st.message.c_str());
            return {};
        }

        if (!paneOrder.empty() && !renderer.lastFrameGraphStats().usedWboit) {
            std::fprintf(stderr, "[WBOIT] Expected usedWboit=true but got false!\n");
            return {};
        }

        auto pixels = readbackTarget(*device, targetTex, kW, kH);
        scene.clear();
        return pixels;
    };

    // 1) Order-Independence Proof: Forward (R,G,B) vs Reversed (B,G,R) vs Permuted (G,B,R)
    const auto imgRGB = renderPaneScene({0, 1, 2}, false, false, renderer::RenderMode::RasterPure);
    const auto imgBGR = renderPaneScene({2, 1, 0}, false, false, renderer::RenderMode::RasterPure);
    const auto imgGBR = renderPaneScene({1, 2, 0}, false, false, renderer::RenderMode::RasterPure);
    const auto imgOpaqueOnly =
        renderPaneScene({}, false, false, renderer::RenderMode::RasterPure);
    const auto imgRedOnly = renderPaneScene({0}, false, false, renderer::RenderMode::RasterPure);
    const auto imgWithHidden =
        renderPaneScene({0, 1, 2}, true, false, renderer::RenderMode::RasterPure);

    if (imgRGB.empty() || imgBGR.empty() || imgGBR.empty() || imgOpaqueOnly.empty() ||
        imgRedOnly.empty() || imgWithHidden.empty()) {
        return 1;
    }

    const double psnrFwdVsRev = computePsnr(imgRGB, imgBGR);
    const double psnrFwdVsPerm = computePsnr(imgRGB, imgGBR);
    const double psnrVsOpaque = computePsnr(imgRGB, imgOpaqueOnly);
    const double psnrMultiVsSingle = computePsnr(imgRGB, imgRedOnly);
    const double psnrHiddenOcc = computePsnr(imgRGB, imgWithHidden);
    const MeanRgb centerRgb = sampleCenterPatch(imgRGB, kW, kH);

    std::printf("[WBOIT] Order-Independence PSNR(R,G,B vs B,G,R) = %.2f dB\n", psnrFwdVsRev);
    std::printf("[WBOIT] Order-Independence PSNR(R,G,B vs G,B,R) = %.2f dB\n", psnrFwdVsPerm);
    std::printf("[WBOIT] 3-Layer WBOIT vs Opaque-Only PSNR       = %.2f dB\n", psnrVsOpaque);
    std::printf("[WBOIT] 3-Layer WBOIT vs 1-Layer Red PSNR       = %.2f dB\n", psnrMultiVsSingle);
    std::printf("[WBOIT] Opaque Depth Occlusion PSNR (hidden)    = %.2f dB\n", psnrHiddenOcc);
    std::printf("[WBOIT] Center 3-Layer Mean RGB                 = (%.1f, %.1f, %.1f)\n",
                centerRgb.r, centerRgb.g, centerRgb.b);

    bool ok = true;
    if (psnrFwdVsRev < 48.0 || psnrFwdVsPerm < 48.0) {
        std::fprintf(stderr, "[WBOIT] FAIL: Draw order affected WBOIT output!\n");
        ok = false;
    }
    if (psnrVsOpaque > 24.0) {
        std::fprintf(stderr, "[WBOIT] FAIL: Translucent layers did not visibly blend over opaque!\n");
        ok = false;
    }
    if (psnrMultiVsSingle > 35.0) {
        std::fprintf(stderr, "[WBOIT] FAIL: Deeper translucent layers did not contribute!\n");
        ok = false;
    }
    if (centerRgb.r <= centerRgb.b) {
        std::fprintf(stderr,
                     "[WBOIT] FAIL: Closer Red pane should have stronger depth weight than farther Blue pane!\n");
        ok = false;
    }
    if (psnrHiddenOcc < 55.0) {
        std::fprintf(stderr,
                     "[WBOIT] FAIL: Translucent pane behind opaque wall leaked through depth test!\n");
        ok = false;
    }

    // 2) Hybrid Mode (Mode 2) + Transmissive Beer-Lambert Glass WBOIT Order-Independence
    if (device->capabilities().hasRayQuery) {
        const auto imgHybFwd =
            renderPaneScene({0, 1, 2}, false, true, renderer::RenderMode::Hybrid);
        const auto imgHybRev =
            renderPaneScene({2, 1, 0}, false, true, renderer::RenderMode::Hybrid);
        if (imgHybFwd.empty() || imgHybRev.empty()) {
            ok = false;
        } else {
            // Hybrid Mode traces 4-spp stochastic RayQuery 1-bounce GI seeded per frameIndex;
            // verify both high PSNR (>30 dB) and negligible mean color drift (<3.0/255) across draw orders.
            const double psnrHyb = computePsnr(imgHybFwd, imgHybRev);
            const MeanRgb hybFwdMean = sampleCenterPatch(imgHybFwd, kW, kH);
            const MeanRgb hybRevMean = sampleCenterPatch(imgHybRev, kW, kH);
            const double maxMeanDrift =
                std::max({std::abs(hybFwdMean.r - hybRevMean.r),
                          std::abs(hybFwdMean.g - hybRevMean.g),
                          std::abs(hybFwdMean.b - hybRevMean.b)});
            std::printf("[WBOIT] Hybrid Mode + Glass PSNR = %.2f dB, maxMeanDrift = %.2f/255\n",
                        psnrHyb, maxMeanDrift);
            if (psnrHyb < 30.0 || maxMeanDrift > 3.0) {
                std::fprintf(stderr, "[WBOIT] FAIL: Hybrid WBOIT was order-dependent!\n");
                ok = false;
            }
        }
    }

    device->destroyTexture(targetTex);
    renderer.shutdown();
    shaderSys.clear();
    (void)device->waitIdle();

    const u64 valErrors = device->validationErrorCount();
    const u64 valWarns = device->validationWarningCount();
    std::printf("[WBOIT] Validation errors=%llu warnings=%llu -> %s\n",
                static_cast<unsigned long long>(valErrors),
                static_cast<unsigned long long>(valWarns),
                (ok && valErrors == 0ull && valWarns == 0ull) ? "PASSED" : "FAILED");

    return (ok && valErrors == 0ull && valWarns == 0ull) ? 0 : 1;
}
