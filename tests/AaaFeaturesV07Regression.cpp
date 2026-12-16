#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <thread>
#include <vector>

using namespace cyveyl;

namespace {

// Every renderFrame()/submit/readback status is checked: a failed frame would otherwise leave
// the previous image in the target and pass the PSNR comparisons (99 dB).
int gStatusFailures = 0;

void checkStatus(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[V07] FAIL AaaFeaturesV07Regression.cpp:%d: %s\n", line, expr);
        ++gStatusFailures;
    }
}

#define CYVEYL_CHECK(expr) checkStatus((expr), #expr, __LINE__)

// Axis-aligned box centred on the origin, half extents in centimetres along X (forward),
// Y (right) and Z (up). Each face's quad (p0..p3) has u along p0->p1 and v along p1->p2; the
// triangles (0, 2, 1) and (0, 3, 2) have cross(b - a, c - a) along the outward normal.
cyprisme::RawMesh makeBox(float hx, float hy, float hz) {
    cyprisme::RawMesh m;
    struct Face {
        cyskalyr::Vec3 n;
        cyskalyr::Vec3 p[4];
    };
    const Face faces[6] = {
        {{-1, 0, 0}, {{-hx, -hy, -hz}, {-hx, hy, -hz}, {-hx, hy, hz}, {-hx, -hy, hz}}},
        {{1, 0, 0}, {{hx, hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {hx, hy, hz}}},
        {{0, 1, 0}, {{-hx, hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}, {-hx, hy, hz}}},
        {{0, -1, 0}, {{hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, -hy, hz}, {hx, -hy, hz}}},
        {{0, 0, 1}, {{-hx, -hy, hz}, {-hx, hy, hz}, {hx, hy, hz}, {hx, -hy, hz}}},
        {{0, 0, -1}, {{hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz}, {-hx, -hy, -hz}}},
    };
    for (const auto& f : faces) {
        const u32 base = static_cast<u32>(m.positions.size());
        const cyskalyr::Vec2 uvs[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int i = 0; i < 4; ++i) {
            m.positions.push_back(f.p[i]);
            m.normals.push_back(f.n);
            m.uv0.push_back(uvs[i]);
        }
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 2u);
        m.indices.push_back(base + 1u);
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 3u);
        m.indices.push_back(base + 2u);
    }
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<u32>(m.indices.size())});
    return m;
}

double computePsnr(const std::vector<u8>& a, const std::vector<u8>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double mse = 0.0;
    const usize n = a.size() / 4u;
    for (usize i = 0u; i < n; ++i) {
        for (usize c = 0u; c < 3u; ++c) {
            const double d = static_cast<double>(a[i * 4u + c]) - static_cast<double>(b[i * 4u + c]);
            mse += d * d;
        }
    }
    mse /= static_cast<double>(n * 3u);
    if (mse <= 1e-9) return 99.0;
    return 10.0 * cyskalyr::log10((255.0 * 255.0) / mse);
}

double computeStdDev(const std::vector<u8>& img) {
    if (img.empty()) return 0.0;
    const double n = static_cast<double>(img.size() / 4u);
    double sum = 0.0;
    double sumSq = 0.0;
    for (usize i = 0u; i < img.size(); i += 4u) {
        const double l = 0.2126 * img[i] + 0.7152 * img[i + 1u] + 0.0722 * img[i + 2u];
        sum += l;
        sumSq += l * l;
    }
    const double mean = sum / n;
    return cyskalyr::sqrt(std::max(0.0, sumSq / n - mean * mean));
}

std::vector<u8> readbackLayer(rhi::Device& device, rhi::TextureHandle tex, u32 w, u32 h,
                              u32 layer = 0u) {
    const u64 bytes = static_cast<u64>(w) * h * 4ull;
    rhi::BufferDesc bd{};
    bd.size = bytes;
    bd.usage = rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::GpuToCpu;
    bd.registerBindless = false;
    bd.debugName = "AaaV07.Readback";
    auto rb = device.createBuffer(bd).takeValue();

    auto cmd = device.beginCommandList().takeValue();
    rhi::BufferTextureCopyRegion reg{};
    reg.baseArrayLayer = layer;
    reg.layerCount = 1u;
    reg.textureExtent = {w, h, 1u};
    cmd->copyTextureToBuffer(tex, rhi::TextureLayout::TransferSrc, rb, reg);
    CYVEYL_CHECK(device.submitAndWait(std::move(cmd)).isOk());

    std::vector<u8> out(static_cast<usize>(bytes));
    CYVEYL_CHECK(device.readBuffer(rb, out.data(), bytes).isOk());
    device.destroyBuffer(rb);
    return out;
}

// A host's recording executor: runs the batches on threads the host owns (here three short-lived
// ones per call) and counts the calls.
class HostRecorder final : public graph::IRecordingExecutor {
public:
    void parallelFor(u32 count, const std::function<void(u32)>& fn) override {
        calls_.fetch_add(1u);
        std::atomic<u32> next{0u};
        auto work = [&] {
            for (u32 i = next.fetch_add(1u); i < count; i = next.fetch_add(1u)) {
                fn(i);
            }
        };
        std::thread a(work);
        std::thread b(work);
        work();
        a.join();
        b.join();
    }
    [[nodiscard]] u32 calls() const noexcept { return calls_.load(); }

private:
    std::atomic<u32> calls_{0u};
};

} // namespace

int main() {
    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylAaaFeaturesV07Regression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[V07] createVulkanDevice failed: %s\n",
                     devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();
    const auto& caps = device->capabilities();
    std::printf("[V07] GPU=%s | Multiview=%d(max=%u) VRS=%d Checkpoints=%d DescBuf=%d\n",
                caps.deviceName.c_str(), static_cast<int>(caps.hasMultiview),
                caps.maxMultiviewViewCount, static_cast<int>(caps.hasFragmentShadingRate),
                static_cast<int>(caps.hasDiagnosticCheckpoints),
                static_cast<int>(caps.descriptorBufferEnabled));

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
        std::fprintf(stderr, "[V07] Renderer::initialize failed\n");
        return 1;
    }

    scene::TextureManager texMgr(*device);
    if (!texMgr.initialize().isOk()) {
        std::fprintf(stderr, "[V07] TextureManager::initialize failed\n");
        return 1;
    }

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = false;
    auto boxAsset = cyprisme::cookMesh(makeBox(75.0f, 75.0f, 75.0f), cookCfg).takeValue().asset;
    auto floorAsset = cyprisme::cookMesh(makeBox(600.0f, 600.0f, 10.0f), cookCfg).takeValue().asset;
    auto pillarAsset = cyprisme::cookMesh(makeBox(45.0f, 55.0f, 250.0f), cookCfg).takeValue().asset;
    auto wallAsset = cyprisme::cookMesh(makeBox(25.0f, 800.0f, 800.0f), cookCfg).takeValue().asset;
    auto smallBoxAsset = cyprisme::cookMesh(makeBox(35.0f, 35.0f, 35.0f), cookCfg).takeValue().asset;

    constexpr u32 kW = 320u;
    constexpr u32 kH = 240u;
    bool ok = true;

    // =========================================================================
    // PART 1: Stereo VR Multiview (VK_KHR_multiview + optional VRS foveation)
    // =========================================================================
    if (caps.hasMultiview && caps.maxMultiviewViewCount >= 2u) {
        rhi::TextureDesc arrDesc{};
        arrDesc.extent = {kW, kH, 1u};
        arrDesc.arrayLayers = 2u;
        arrDesc.dimension = rhi::TextureDimension::Tex2D;
        arrDesc.format = rhi::Format::RGBA8_UNORM;
        arrDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
        arrDesc.debugName = "V07.StereoOutArray";
        auto stereoTex = device->createTexture(arrDesc).takeValue();

        scene::GpuScene stereoScene(*device);
        const auto mBox = stereoScene.uploadAsset(boxAsset, "StereoBox").takeValue();
        const u32 matRed = stereoScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.92f, 0.18f, 0.15f).roughness(0.35f).build());
        CYVEYL_CHECK(stereoScene.addInstance({mBox, {250.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matRed}).hasValue());
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.55f, 0.4f, 0.75f};
        sun.color = {1.0f, 0.98f, 0.94f};
        sun.intensity = 3.2f;
        stereoScene.addLight(sun);

        scene::Camera leftEye, rightEye;
        leftEye.setPerspective(1.04719755f, kW, kH, 10.0f);
        rightEye.setPerspective(1.04719755f, kW, kH, 10.0f);
        leftEye.lookAt({-150.0, -40.0, 10.0}, {250.0, 0.0, 0.0});
        rightEye.lookAt({-150.0, +40.0, 10.0}, {250.0, 0.0, 0.0});

        renderer::StereoRenderTargetDesc srt{};
        srt.colorTargetArray = stereoTex;
        srt.eyeExtent = {kW, kH};
        srt.format = rhi::Format::RGBA8_UNORM;
        srt.finalLayout = rhi::TextureLayout::TransferSrc;
        srt.enableFoveatedVrs = caps.hasFragmentShadingRate;
        srt.vrsFragmentWidth = 2u;
        srt.vrsFragmentHeight = 2u;

        renderer::RenderSettings stSettings{};
        if (!renderer.renderStereoFrame(stereoScene, leftEye, rightEye, srt, stSettings).isOk()) {
            std::fprintf(stderr, "[V07] FAIL: renderStereoFrame failed\n");
            ok = false;
        } else {
            const auto leftImg = readbackLayer(*device, stereoTex, kW, kH, 0u);
            const auto rightImg = readbackLayer(*device, stereoTex, kW, kH, 1u);
            const double leftStd = computeStdDev(leftImg);
            const double rightStd = computeStdDev(rightImg);
            const double stereoPsnr = computePsnr(leftImg, rightImg);
            std::printf("[V07] PART 1 Stereo Multiview+VRS: leftStd=%.1f rightStd=%.1f "
                        "PSNR(L,R)=%.2f dB\n",
                        leftStd, rightStd, stereoPsnr);
            // Parallax check. The stereo pass now uses the SAME AgX display transform as the
            // mono pass (shared ToneMapping module, instead of an ACES-like curve), whose
            // stronger highlight compression raised L/R PSNR from ~31 to ~32.1 dB with identical
            // geometry: bound moved to 34 dB (identical eyes give 99 dB).
            if (leftStd < 5.0 || rightStd < 5.0 || stereoPsnr > 34.0) {
                std::fprintf(stderr, "[V07] FAIL: Stereo eyes missing content or parallax\n");
                ok = false;
            }
        }
        stereoScene.clear();
        device->destroyTexture(stereoTex);
    }

    // Shared offscreen target for Parts 2, 3, 4
    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    td.debugName = "V07.Target";
    auto targetTex = device->createTexture(td).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = targetTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    // =========================================================================
    // PART 2: Hi-Z Screen-Space Reflections (SSR) + GPU Texture Mip-Feedback
    // =========================================================================
    {
        auto checkerTex = texMgr.createCheckerboardAlbedo(256u, 8u).takeValue();
        const u32 initialTopMip = texMgr.currentTopMip(checkerTex);

        scene::GpuScene ssrScene(*device);
        const auto mFloor = ssrScene.uploadAsset(floorAsset, "MirrorFloor").takeValue();
        const auto mBox = ssrScene.uploadAsset(boxAsset, "EmissiveBeacon").takeValue();

        const u32 matMirror = ssrScene.addMaterial(scene::MaterialBuilder{}
                                                       .baseColor(0.85f, 0.88f, 0.92f)
                                                       .metallic(0.92f)
                                                       .roughness(0.06f)
                                                       .build());
        const u32 matBeacon = ssrScene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(1.0f, 0.25f, 0.10f)
                .emission(6.0f, 1.2f, 0.3f)
                .roughness(0.35f)
                .albedoTexture(texMgr.bindlessIndex(checkerTex), texMgr.defaultPbrSamplerIndex())
                .build());

        CYVEYL_CHECK(ssrScene.addInstance({mFloor, {350.0, 0.0, -85.0}, {}, {1.0f, 1.0f, 1.0f}, matMirror}).hasValue());
        CYVEYL_CHECK(ssrScene.addInstance({mBox, {300.0, 0.0, 25.0}, {}, {1.0f, 1.0f, 1.0f}, matBeacon}).hasValue());

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.55f, 0.35f, 0.75f};
        sun.color = {1.0f, 0.98f, 0.94f};
        sun.intensity = 2.4f;
        ssrScene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-180.0, 0.0, 85.0}, {300.0, 0.0, -35.0});

        renderer::RenderSettings sBase{};
        sBase.mode = renderer::RenderMode::RasterPure;
        sBase.enableTaa = false;
        sBase.enableBloom = false;
        sBase.enableAutoExposure = false;
        sBase.enableGtao = false;
        sBase.enableShadows = false;
        sBase.enableHizOcclusionCull = false;

        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(ssrScene, cam, rt, sBase).isOk());
        const auto noSsrImg = readbackLayer(*device, targetTex, kW, kH);

        renderer::RenderSettings sSsr = sBase;
        sSsr.enableSsr = true;
        sSsr.ssrIntensity = 1.0f;
        sSsr.enableTextureMipFeedback = true;
        CYVEYL_CHECK(renderer.renderFrame(ssrScene, cam, rt, sSsr).isOk());
        const auto ssrImg = readbackLayer(*device, targetTex, kW, kH);
        const auto& ssrStats = renderer.lastFrameGraphStats();

        const double ssrDiffPsnr = computePsnr(noSsrImg, ssrImg);
        const auto fbSlots = renderer.readTextureMipFeedback();
        const u32 touchedTextures = texMgr.applyGpuMipFeedback(fbSlots, 1ull);
        const u32 streamedUpdates = texMgr.updateMipStreaming(1ull).value();
        const u32 promotedTopMip = texMgr.currentTopMip(checkerTex);

        std::printf("[V07] PART 2 Hi-Z SSR PSNR=%.2f dB (usedSsr=%d) | MipFeedback touched=%u "
                    "topMip %u->%u (updates=%u)\n",
                    ssrDiffPsnr, static_cast<int>(ssrStats.usedSsr), touchedTextures,
                    initialTopMip, promotedTopMip, streamedUpdates);

        if (!ssrStats.usedSsr || ssrDiffPsnr > 40.0) {
            std::fprintf(stderr, "[V07] FAIL: Hi-Z SSR did not visibly reflect onto mirror floor\n");
            ok = false;
        }
        if (!ssrStats.usedMipFeedback || touchedTextures == 0u || promotedTopMip >= initialTopMip) {
            std::fprintf(stderr, "[V07] FAIL: GPU Texture Mip-Feedback did not promote texture\n");
            ok = false;
        }
        ssrScene.clear();
    }

    // =========================================================================
    // PART 3: 256-Bin Histogram Auto-Exposure + Light Shafts + FXAA & Lens FX
    // =========================================================================
    {
        scene::GpuScene postScene(*device);
        const auto mPillar = postScene.uploadAsset(pillarAsset, "SunPillar").takeValue();
        const u32 matDark = postScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.18f, 0.20f, 0.24f).roughness(0.75f).build());
        CYVEYL_CHECK(postScene.addInstance({mPillar, {300.0, -60.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matDark}).hasValue());
        CYVEYL_CHECK(postScene.addInstance({mPillar, {320.0, +90.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matDark}).hasValue());

        // Sun directly in front of camera so light shafts stream past the pillars!
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {0.97f, 0.08f, 0.22f};
        sun.color = {1.0f, 0.92f, 0.78f};
        sun.intensity = 4.0f;
        postScene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-200.0, 0.0, 20.0}, {400.0, 0.0, 20.0});

        renderer::RenderSettings sClean{};
        sClean.mode = renderer::RenderMode::RasterPure;
        sClean.enableTaa = false;
        sClean.enableBloom = false;
        sClean.enableAutoExposure = true;
        sClean.enableHistogramAutoExposure = true;
        sClean.enableGtao = false;
        sClean.enableShadows = false;
        sClean.enableHizOcclusionCull = false;

        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(postScene, cam, rt, sClean).isOk());
        const auto cleanImg = readbackLayer(*device, targetTex, kW, kH);
        const bool usedHist = renderer.lastFrameGraphStats().usedHistogramAutoExposure;

        renderer::RenderSettings sShafts = sClean;
        sShafts.enableLightShafts = true;
        sShafts.lightShaftIntensity = 0.85f;
        CYVEYL_CHECK(renderer.renderFrame(postScene, cam, rt, sShafts).isOk());
        const auto shaftsImg = readbackLayer(*device, targetTex, kW, kH);
        const bool usedShafts = renderer.lastFrameGraphStats().usedLightShafts;

        renderer::RenderSettings sFxaa = sClean;
        sFxaa.enableFxaa = true;
        sFxaa.chromaticAberration = 0.025f;
        sFxaa.vignetteIntensity = 0.75f;
        sFxaa.filmGrainIntensity = 0.04f;
        CYVEYL_CHECK(renderer.renderFrame(postScene, cam, rt, sFxaa).isOk());
        const auto fxaaImg = readbackLayer(*device, targetTex, kW, kH);
        const bool usedFxaa = renderer.lastFrameGraphStats().usedFxaaLensFx;

        const double shaftsPsnr = computePsnr(cleanImg, shaftsImg);
        const double fxaaPsnr = computePsnr(cleanImg, fxaaImg);
        std::printf("[V07] PART 3 HistogramAE=%d | LightShafts=%d (PSNR=%.2f dB) | "
                    "FXAA+LensFX=%d (PSNR=%.2f dB)\n",
                    static_cast<int>(usedHist), static_cast<int>(usedShafts), shaftsPsnr,
                    static_cast<int>(usedFxaa), fxaaPsnr);

        if (!usedHist || !usedShafts || shaftsPsnr > 38.0 || !usedFxaa || fxaaPsnr > 34.0) {
            std::fprintf(stderr, "[V07] FAIL: Cinematic post-processing checks failed\n");
            ok = false;
        }
        postScene.clear();
    }

    // =========================================================================
    // PART 4: Two-Pass Hi-Z Occlusion Culling + Parallel CommandList Recording + Breadcrumbs
    // =========================================================================
    {
        scene::GpuScene cullScene(*device);
        const auto mWall = cullScene.uploadAsset(wallAsset, "OccluderWall").takeValue();
        const auto mBox = cullScene.uploadAsset(smallBoxAsset, "HiddenBox").takeValue();
        const u32 matWall = cullScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.30f, 0.32f, 0.35f).roughness(0.8f).build());
        const u32 matReveal = cullScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.15f, 0.95f, 0.25f).emission(3.0f, 6.0f, 1.0f).build());

        const auto wallInst =
            cullScene.addInstance({mWall, {250.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matWall})
                .takeValue();
        CYVEYL_CHECK(cullScene.addInstance({mBox, {550.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matReveal}).hasValue());

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.6f, 0.3f, 0.7f};
        sun.color = {1.0f, 1.0f, 1.0f};
        sun.intensity = 2.5f;
        cullScene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-150.0, 0.0, 0.0}, {550.0, 0.0, 0.0});

        renderer::RenderSettings sTwoPass{};
        sTwoPass.mode = renderer::RenderMode::RasterPure;
        sTwoPass.enableTaa = false;
        sTwoPass.enableBloom = false;
        sTwoPass.enableAutoExposure = false;
        sTwoPass.enableGtao = false;
        sTwoPass.enableShadows = false;
        sTwoPass.enableHizOcclusionCull = true;
        sTwoPass.enableTwoPassHizCulling = true;

        // Frame 1: Box is strictly occluded behind the wall at screen center (populates Hi-Z N-1)
        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(cullScene, cam, rt, sTwoPass).isOk());

        // Frame 2: Occluder wall slides away while box stays at the exact screen position where
        // Hi-Z(N-1) had depth -> Pass 1 culls box, Pass 2 re-tests against fresh Hi-Z(N) & RESCUES it!
        cullScene.updateInstanceTransform(wallInst, {250.0, 2500.0, 0.0}, {}, {1.0f, 1.0f, 1.0f});
        CYVEYL_CHECK(renderer.renderFrame(cullScene, cam, rt, sTwoPass).isOk());
        const auto twoPassImg = readbackLayer(*device, targetTex, kW, kH);
        const auto tpStats = renderer.readTwoPassCullStats();
        const u32 breadcrumb = renderer.lastFrameGraphStats().lastGpuBreadcrumb;
        const std::string bcLabel = device->breadcrumbLabel(breadcrumb);

        // Reference frame without Hi-Z culling at the exact same revealed state
        renderer::RenderSettings sNoCull = sTwoPass;
        sNoCull.enableHizOcclusionCull = false;
        sNoCull.enableTwoPassHizCulling = false;
        CYVEYL_CHECK(renderer.renderFrame(cullScene, cam, rt, sNoCull).isOk());
        const auto refImg = readbackLayer(*device, targetTex, kW, kH);
        const double twoPassVsRefPsnr = computePsnr(twoPassImg, refImg);

        // Parallel CommandList Recording across Graphics + AsyncCompute batches
        renderer::RenderSettings sPar{};
        sPar.mode = renderer::RenderMode::RasterPure;
        sPar.enableTaa = false;
        sPar.enableBloom = false;
        sPar.enableAutoExposure = false;
        sPar.enableGtao = true;
        sPar.enableClusteredLights = true;
        sPar.enableAsyncCompute = true;
        sPar.enableHizOcclusionCull = false;
        sPar.enableParallelCommandRecording = false;
        CYVEYL_CHECK(renderer.renderFrame(cullScene, cam, rt, sPar).isOk());
        const auto serialImg = readbackLayer(*device, targetTex, kW, kH);

        sPar.enableParallelCommandRecording = true;
        CYVEYL_CHECK(renderer.renderFrame(cullScene, cam, rt, sPar).isOk());
        const auto parallelImg = readbackLayer(*device, targetTex, kW, kH);
        const u32 parBatches = renderer.lastFrameGraphStats().parallelRecordedBatches;
        const double parVsSerPsnr = computePsnr(serialImg, parallelImg);

        // The same frame recorded on the host's executor (graph::setRecordingExecutor): the
        // library starts no thread, and the commands, hence the image, are the same.
        HostRecorder hostRecorder;
        graph::setRecordingExecutor(&hostRecorder);
        CYVEYL_CHECK(renderer.renderFrame(cullScene, cam, rt, sPar).isOk());
        const auto hostImg = readbackLayer(*device, targetTex, kW, kH);
        graph::setRecordingExecutor(nullptr);
        const bool hostSameAsPool = hostImg == parallelImg;
        std::printf("[V07] PART 4 HostRecorder: calls=%u identicalToPool=%d\n",
                    hostRecorder.calls(), hostSameAsPool ? 1 : 0);
        if (!hostSameAsPool || (parBatches >= 2u && hostRecorder.calls() == 0u)) {
            std::fprintf(stderr,
                         "[V07] FAIL: recording on the host's executor changed the frame\n");
            ok = false;
        }

        std::printf("[V07] PART 4 TwoPassHiZ: p1Vis=%u p1Occ=%u p2Rescued=%u p2TrueOcc=%u "
                    "PSNR_vs_NoCull=%.2f dB\n",
                    tpStats.pass1Visible, tpStats.pass1OccludedCandidates, tpStats.pass2Rescued,
                    tpStats.pass2TrueOccluded, twoPassVsRefPsnr);
        std::printf("[V07] PART 4 ParallelRecord: batches=%u PSNR(par,ser)=%.2f dB | "
                    "Breadcrumb=#%u (%s)\n",
                    parBatches, parVsSerPsnr, breadcrumb, bcLabel.c_str());

        if (tpStats.pass1OccludedCandidates == 0u || tpStats.pass2Rescued == 0u ||
            twoPassVsRefPsnr < 55.0) {
            std::fprintf(stderr, "[V07] FAIL: Two-Pass Hi-Z did not rescue disoccluded cluster\n");
            ok = false;
        }
        if (parVsSerPsnr < 55.0 || (caps.hasDedicatedComputeQueue && parBatches < 2u)) {
            std::fprintf(stderr, "[V07] FAIL: Parallel CommandList recording mismatch\n");
            ok = false;
        }
        if (breadcrumb == 0u || bcLabel.empty()) {
            std::fprintf(stderr, "[V07] FAIL: GPU Crash Breadcrumb marker not recorded\n");
            ok = false;
        }
        cullScene.clear();
    }

    // ---- PART 5: the camera-relative instance table of a large scene, computed by ranges on the
    // host's executor (from 4096 instances) or on the calling thread: same bytes, same bounds.
    {
        constexpr u32 kGrid = 80u; // 6400 instances: four ranges of 2048 at least
        scene::Camera cam;
        cam.setPerspective(1.0471976f, kW, kH, 10.0f);
        cam.lookAt({-900.0, 40.0, 300.0}, {0.0, 0.0, 0.0});
        auto buildScene = [&](scene::GpuScene& sc) {
            auto mesh = sc.uploadAsset(smallBoxAsset, "TableBox").takeValue();
            const u32 mat = sc.addMaterial(scene::MaterialBuilder{}.baseColor(0.5f, 0.5f, 0.5f).build());
            for (u32 i = 0u; i < kGrid * kGrid; ++i) {
                const double x = static_cast<double>(i % kGrid) * 120.0 - 4800.0;
                const double y = static_cast<double>(i / kGrid) * 120.0 - 4800.0;
                const f32 angle = static_cast<f32>(i % 17u) * 0.37f;
                const f32 scale = 0.5f + static_cast<f32>(i % 5u) * 0.25f;
                (void)sc.addInstance({mesh, {x, y, static_cast<double>(i % 7u) * 30.0},
                                      cyskalyr::Quat::fromAxisAngle({0.0f, 0.0f, 1.0f}, angle),
                                      {scale, scale, scale}, mat});
            }
        };
        auto tableBytes = [&](const scene::GpuScene& sc) {
            const u64 bytes = static_cast<u64>(sc.instanceCount()) * sizeof(scene::GpuInstanceData);
            const auto* p = static_cast<const u8*>(device->bufferInfo(sc.instancesBuffer()).value().mappedData);
            return std::vector<u8>(p, p + bytes);
        };
        scene::GpuScene serialScene(*device);
        scene::GpuScene hostScene(*device);
        buildScene(serialScene);
        buildScene(hostScene);
        CYVEYL_CHECK(serialScene.syncToGpu(cam).isOk());
        HostRecorder tableRecorder;
        graph::setRecordingExecutor(&tableRecorder);
        CYVEYL_CHECK(hostScene.syncToGpu(cam).isOk());
        graph::setRecordingExecutor(nullptr);
        const bool sameTable = tableBytes(serialScene) == tableBytes(hostScene);
        const cyskalyr::Aabb& a = serialScene.instanceBoundsCameraRelative();
        const cyskalyr::Aabb& b = hostScene.instanceBoundsCameraRelative();
        const bool sameBounds = a.lower.x == b.lower.x && a.lower.y == b.lower.y && a.lower.z == b.lower.z &&
                                a.upper.x == b.upper.x && a.upper.y == b.upper.y && a.upper.z == b.upper.z;
        std::printf("[V07] PART 5 InstanceTable: instances=%u executorCalls=%u sameTable=%d "
                    "sameBounds=%d\n", hostScene.instanceCount(), tableRecorder.calls(),
                    sameTable ? 1 : 0, sameBounds ? 1 : 0);
        CYVEYL_CHECK(tableRecorder.calls() == 1u);
        CYVEYL_CHECK(sameTable);
        CYVEYL_CHECK(sameBounds);
        CYVEYL_CHECK(device->waitIdle().isOk());
        serialScene.clear();
        hostScene.clear();
    }

    device->destroyTexture(targetTex);
    renderer.shutdown();
    texMgr.shutdown();
    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());

    const u64 valErrors = device->validationErrorCount();
    const u64 valWarns = device->validationWarningCount();
    std::printf("[V07] Validation errors=%llu warnings=%llu -> %s\n",
                static_cast<unsigned long long>(valErrors),
                static_cast<unsigned long long>(valWarns),
                (ok && gStatusFailures == 0 && valErrors == 0ull && valWarns == 0ull) ? "PASSED"
                                                                                       : "FAILED");

    return (ok && gStatusFailures == 0 && valErrors == 0ull && valWarns == 0ull) ? 0 : 1;
}
