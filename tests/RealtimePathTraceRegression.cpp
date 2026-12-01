#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] RealtimePathTraceRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

// Axis-aligned box centred on the origin, half extents in centimetres along X (forward),
// Y (right) and Z (up).
cyprisme::RawMesh makeBox(float hx, float hy, float hz) {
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
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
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
    return (mse <= 1e-12) ? 99.0 : (10.0 * cyskalyr::log10(1.0 / mse));
}

// Measures high-frequency spatial noise (average absolute neighbor luminance gradient)
double computeSpatialNoise(const std::vector<cyveyl::u8>& img, cyveyl::u32 w, cyveyl::u32 h) {
    auto lum = [&](cyveyl::u32 x, cyveyl::u32 y) {
        const std::size_t o = (static_cast<std::size_t>(y) * w + x) * 4u;
        return (0.2126 * img[o] + 0.7152 * img[o + 1] + 0.0722 * img[o + 2]) / 255.0;
    };
    double acc = 0.0;
    std::size_t cnt = 0;
    for (cyveyl::u32 y = 1; y + 1 < h; ++y) {
        for (cyveyl::u32 x = 1; x + 1 < w; ++x) {
            const double c = lum(x, y);
            const double avgNb = 0.25 * (lum(x - 1, y) + lum(x + 1, y) + lum(x, y - 1) + lum(x, y + 1));
            acc += std::abs(c - avgNb);
            ++cnt;
        }
    }
    return acc / static_cast<double>(cnt);
}

// Minimal pass-through external hooks to validate DenoiserHook & UpscalerHook extensibility
class PassThroughDenoiserHook final : public cyveyl::renderer::DenoiserHook {
public:
    cyveyl::u32 callCount = 0u;
    std::string_view name() const noexcept override { return "TestPassThroughDenoiser"; }
    cyveyl::Status addDenoisePasses(cyveyl::graph::RenderGraph& rg,
                                    const cyveyl::renderer::DenoiserInputs& in) override {
        ++callCount;
        rg.addPass(
            "CustomDenoiserHook_Test", cyveyl::rhi::QueueType::Graphics,
            [&](cyveyl::graph::PassBuilder& b) {
                b.readSampledTexture(in.noisyHdr, cyveyl::rhi::PipelineStage::ComputeShader);
                b.writeTexture(in.outDenoisedHdr, cyveyl::rhi::PipelineStage::Transfer,
                               cyveyl::rhi::AccessFlags::TransferWrite,
                               cyveyl::rhi::TextureLayout::TransferDst);
            },
            [dst = in.outDenoisedHdr](const cyveyl::graph::RenderGraphContext& ctx,
                                      cyveyl::rhi::CommandList& cmd) {
                cmd.clearColorTexture(ctx.texture(dst), cyveyl::rhi::TextureLayout::TransferDst,
                                      {0.5f, 0.5f, 0.5f, 1.0f});
            });
        return cyveyl::Status::ok();
    }
};

class PassThroughUpscalerHook final : public cyveyl::renderer::UpscalerHook {
public:
    cyveyl::u32 callCount = 0u;
    std::string_view name() const noexcept override { return "TestPassThroughUpscaler"; }
    cyveyl::Status addUpscalePasses(cyveyl::graph::RenderGraph& rg,
                                    const cyveyl::renderer::UpscalerInputs& in) override {
        ++callCount;
        rg.addPass(
            "CustomUpscalerHook_Test", cyveyl::rhi::QueueType::Graphics,
            [&](cyveyl::graph::PassBuilder& b) {
                b.readSampledTexture(in.inputHdr, cyveyl::rhi::PipelineStage::ComputeShader);
                b.writeTexture(in.outUpscaledHdr, cyveyl::rhi::PipelineStage::Transfer,
                               cyveyl::rhi::AccessFlags::TransferWrite,
                               cyveyl::rhi::TextureLayout::TransferDst);
            },
            [dst = in.outUpscaledHdr](const cyveyl::graph::RenderGraphContext& ctx,
                                      cyveyl::rhi::CommandList& cmd) {
                cmd.clearColorTexture(ctx.texture(dst), cyveyl::rhi::TextureLayout::TransferDst,
                                      {0.4f, 0.6f, 0.8f, 1.0f});
            });
        return cyveyl::Status::ok();
    }
};

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylRealtimePathTraceRegression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) return 1;
    auto device = devRes.takeValue();
    // Without ray query the renderer falls back to raster: the comparison would be raster vs
    // raster and pass for the wrong reason -> skip instead.
    if (cyveyl::test::skipWithoutRayQuery(*device, "RealtimePathTraceRegression")) {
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

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;

    auto slabWallAsset = cyprisme::cookMesh(makeBox(250.0f, 250.0f, 10.0f), cookCfg).takeValue().asset;
    auto sideWallAsset = cyprisme::cookMesh(makeBox(250.0f, 10.0f, 250.0f), cookCfg).takeValue().asset;
    auto backWallAsset = cyprisme::cookMesh(makeBox(10.0f, 250.0f, 250.0f), cookCfg).takeValue().asset;
    auto sphereAsset = cyprisme::cookMesh(makeSphere(75.0f, 16, 24), cookCfg).takeValue().asset;

    scene::GpuScene gpuScene(*device);
    auto mSlab = gpuScene.uploadAsset(slabWallAsset, "RoomSlab").takeValue();
    auto mSide = gpuScene.uploadAsset(sideWallAsset, "RoomSide").takeValue();
    auto mBack = gpuScene.uploadAsset(backWallAsset, "RoomBack").takeValue();
    auto mSphere = gpuScene.uploadAsset(sphereAsset, "RoomSphere").takeValue();

    const u32 matWhite = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.76f, 0.76f, 0.76f).roughness(0.85f).build());
    const u32 matRed = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.80f, 0.14f, 0.12f).roughness(0.85f).build());
    const u32 matGreen = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.14f, 0.74f, 0.16f).roughness(0.85f).build());
    const u32 matChrome = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.95f, 0.80f, 0.40f).metallic(1.0f).roughness(0.22f).build());

    (void)gpuScene.addInstance({mSlab, {0.0, 0.0, -200.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mSlab, {0.0, 0.0, +200.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mBack, {250.0, 0.0, 0.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mSide, {0.0, -250.0, 0.0}, {}, {1, 1, 1}, matRed});
    (void)gpuScene.addInstance({mSide, {0.0, +250.0, 0.0}, {}, {1, 1, 1}, matGreen});
    (void)gpuScene.addInstance({mSphere, {35.0, -85.0, -115.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mSphere, {-25.0, +90.0, -115.0}, {}, {1, 1, 1}, matChrome});

    // Populate a 4x8 = 32 dynamic point-light ceiling grid to exercise ReSTIR DI many-light sampling!
    for (int gy = 0; gy < 4; ++gy) {
        for (int gx = 0; gx < 8; ++gx) {
            scene::LightDesc l{};
            l.type = scene::LightType::Point;
            l.worldPos = {140.0 - gy * (280.0 / 3.0), -160.0 + gx * (320.0 / 7.0), 165.0};
            l.color = {1.0f, 0.94f - 0.03f * gy, 0.84f + 0.02f * gx};
            l.intensity = 0.65f;
            l.range = 1400.0f;
            gpuScene.addLight(l);
        }
    }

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

    auto readback = [&]() -> std::vector<u8> {
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmdRes.value()->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, rbBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
        std::vector<u8> out(static_cast<usize>(rbDesc.size));
        std::memcpy(out.data(), device->bufferInfo(rbBuf).value().mappedData, out.size());
        return out;
    };

    renderer::RenderSettings base{};
    base.toneMapper = renderer::ToneMapOperator::AgX;
    base.enableAutoExposure = false;
    base.enableBloom = false;
    base.enableTaa = false;
    base.exposureBias = -0.2f;

    // 1. Raw 1 spp Real-Time PT without SVGF (measure baseline spatial noise)
    renderer.resetTemporalHistory();
    auto sRaw = base;
    sRaw.mode = renderer::RenderMode::PathTraceRealtime;
    sRaw.enableRestirDi = true;
    sRaw.enableRestirGi = true;
    sRaw.enableSvgf = false;
    CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sRaw).isOk());
    const auto imgRaw1spp = readback();
    const double noiseRaw = computeSpatialNoise(imgRaw1spp, kW, kH);

    // 2. Full Real-Time Wavefront PT + ReSTIR DI (32 lights) + ReSTIR GI + SVGF across 12 frames
    renderer.resetTemporalHistory();
    auto sRtPt = base;
    sRtPt.mode = renderer::RenderMode::PathTraceRealtime;
    sRtPt.enableRestirDi = true;
    sRtPt.enableRestirGi = true;
    sRtPt.enableSvgf = true;
    std::vector<u8> imgFrame11;
    std::vector<u8> imgFrame12;
    for (u32 f = 0u; f < 12u; ++f) {
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sRtPt).isOk());
        if (f == 10u) imgFrame11 = readback();
        if (f == 11u) imgFrame12 = readback();
    }
    {
        bool modeKnown = false;
        CYVEYL_CHECK(cyveyl::test::reportedModeMatches(renderer.lastFrameGraphStats(), sRtPt.mode, modeKnown));
        if (!modeKnown) {
            std::printf("[INFO] effective render mode not reported by FrameGraphStats (check skipped)\n");
        }
    }
    const double noiseSvgf = computeSpatialNoise(imgFrame12, kW, kH);
    const double temporalPsnr = computePsnr(imgFrame11, imgFrame12);

    // 3. Variance Debug View check (must render without validation errors)
    auto sVar = sRtPt;
    sVar.debugView = debug::DebugViewMode::Variance;
    CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sVar).isOk());

    // 4. Custom DenoiserHook + UpscalerHook extensibility check
    PassThroughDenoiserHook customDenoiser;
    PassThroughUpscalerHook customUpscaler;
    renderer.setDenoiserHook(&customDenoiser);
    renderer.setUpscalerHook(&customUpscaler);
    CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sRtPt).isOk());
    renderer.setDenoiserHook(nullptr);
    renderer.setUpscalerHook(nullptr);
    CYVEYL_CHECK(customDenoiser.callCount == 1u);
    CYVEYL_CHECK(customUpscaler.callCount == 1u);

    // 5. Compare converged Real-Time PT + ReSTIR + SVGF against 48 spp Offline Ground-Truth PT
    renderer.resetTemporalHistory();
    auto sGt = base;
    sGt.mode = renderer::RenderMode::PathTraceOffline;
    sGt.maxBounces = 4u;
    for (u32 s = 0u; s < 48u; ++s) {
        sGt.resetAccumulation = (s == 0u);
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sGt).isOk());
    }
    {
        bool modeKnown = false;
        CYVEYL_CHECK(cyveyl::test::reportedModeMatches(renderer.lastFrameGraphStats(), sGt.mode, modeKnown));
        if (!modeKnown) {
            std::printf("[INFO] effective render mode not reported by FrameGraphStats (check skipped)\n");
        }
    }
    const auto imgGt = readback();
    const double psnrVsGt = computePsnr(imgFrame12, imgGt);

    std::printf("[INFO] 32-light RealtimePT(1spp): rawNoise=%.4f -> svgfNoise=%.4f (%.2fx cleaner)\n",
                noiseRaw, noiseSvgf, noiseRaw / std::max(noiseSvgf, 1e-6));
    std::printf("[INFO] Temporal stability (frame 11 vs 12): PSNR=%.2f dB | vs GroundTruth(48spp): "
                "PSNR=%.2f dB\n",
                temporalPsnr, psnrVsGt);

    CYVEYL_CHECK(noiseSvgf < noiseRaw * 0.70);
    // Measured after the audit fixes: temporal 47.8 dB, vs 48 spp ground truth 24.4 dB
    CYVEYL_CHECK(temporalPsnr > 40.0);
    CYVEYL_CHECK(psnrVsGt > 21.0);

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
        std::fprintf(stderr, "Cyveyl RealtimePathTraceRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl RealtimePathTraceRegression PASSED\n");
    return 0;
}
