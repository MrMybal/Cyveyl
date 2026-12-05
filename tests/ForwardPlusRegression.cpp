// Forward+ (RenderMode::RasterForward) against the visibility-buffer resolve (RasterPure):
//   * same lighting model, shadows, GTAO, sky and materials: the images match within float
//     reordering (light sum order, hardware interpolation instead of analytic barycentrics);
//   * depth bins + tile bitmasks keep every light that reaches a pixel: a scene with 300 local
//     lights matches the full light loop of the resolve;
//   * MSAA 2x/4x/8x (as far as the device goes) stays close to the single-sampled image and
//     changes only the silhouettes;
//   * the translucent passes (WBOIT, screen-space refraction) run on top of the forward pass;
//   * no light, sun only, and the fallback when the mode is unavailable.

#include "TestSupport.h"
#include "cyveyl/Cyveyl.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace cyveyl;

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] ForwardPlusRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

constexpr u32 kW = 384u;
constexpr u32 kH = 224u;

// Axis-aligned box centred on the origin (half extents in cm along X forward, Y right, Z up);
// triangles have cross(b - a, c - a) along the outward normal.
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
        for (u32 idx : {0u, 2u, 1u, 0u, 3u, 2u}) {
            m.indices.push_back(base + idx);
        }
    }
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<u32>(m.indices.size())});
    return m;
}

struct ImageDiff {
    double psnr = 0.0;
    u32 maxAbs = 0u;
    u32 differing = 0u;
};

ImageDiff compareImages(const std::vector<u8>& a, const std::vector<u8>& b) {
    ImageDiff d{};
    if (a.size() != b.size() || a.empty()) {
        return d;
    }
    double se = 0.0;
    for (usize i = 0u; i < a.size(); i += 4u) {
        bool differs = false;
        for (usize c = 0u; c < 3u; ++c) {
            const int delta = static_cast<int>(a[i + c]) - static_cast<int>(b[i + c]);
            se += static_cast<double>(delta) * delta;
            const u32 ad = static_cast<u32>(delta < 0 ? -delta : delta);
            d.maxAbs = ad > d.maxAbs ? ad : d.maxAbs;
            differs = differs || ad != 0u;
        }
        d.differing += differs ? 1u : 0u;
    }
    const double mse = se / static_cast<double>((a.size() / 4u) * 3u);
    d.psnr = mse <= 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
    return d;
}

std::string envString(const char* name) {
#ifdef _MSC_VER
    char* buf = nullptr;
    size_t len = 0u;
    std::string value;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        value = buf;
    }
    std::free(buf);
    return value;
#else
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string();
#endif
}

// CYVEYL_FORWARD_DUMP=<dir>: raw RGBA8 dumps for inspection
void dumpImage(const char* name, const std::vector<u8>& img) {
    const std::string dir = envString("CYVEYL_FORWARD_DUMP");
    if (dir.empty() || img.empty()) {
        return;
    }
    std::ofstream f(dir + "/" + name + ".rgba", std::ios::binary);
    f.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
}

std::vector<u8> readbackLayer(rhi::Device& device, rhi::TextureHandle tex, u32 w, u32 h,
                              u32 layer) {
    const u64 bytes = static_cast<u64>(w) * h * 4ull;
    rhi::BufferDesc bd{};
    bd.size = bytes;
    bd.usage = rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::GpuToCpu;
    bd.registerBindless = false;
    bd.debugName = "ForwardTest.Readback";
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

double meanLuma(const std::vector<u8>& img) {
    double sum = 0.0;
    for (usize i = 0u; i < img.size(); i += 4u) {
        sum += 0.2126 * img[i] + 0.7152 * img[i + 1u] + 0.0722 * img[i + 2u];
    }
    return img.empty() ? 0.0 : sum / static_cast<double>(img.size() / 4u);
}

} // namespace

int main() {
    rhi::DeviceDesc devDesc{};
    devDesc.headless = true;
    devDesc.applicationName = "CyveylForwardPlusRegression";
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[Forward+] createVulkanDevice failed: %s\n",
                     devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();
    const rhi::DeviceCapabilities& caps = device->capabilities();
    std::printf("[Forward+] maxMsaaSamples=%u sampleCounts=0x%x fragmentSubgroupOps=%d\n",
                caps.maxMsaaSamples, caps.msaaSampleCounts, caps.hasFragmentSubgroupOps ? 1 : 0);

    const std::filesystem::path srcShaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
    shader::ShaderSystem shaderSys(device.get());
    shaderSys.addDefaultIncludeDir(srcShaders);
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcShaders;
    rDesc.precompiledSpvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
    rDesc.shadowMapResolution = 512u;
    if (!renderer.initialize(*device, shaderSys, rDesc).isOk()) {
        std::fprintf(stderr, "[Forward+] Renderer init failed\n");
        return 1;
    }

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    td.debugName = "ForwardTest.Color";
    auto target = device->createTexture(td).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = target;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    renderer::RenderSettings base{};
    base.enableTaa = false;
    base.enableBloom = false;
    base.enableAutoExposure = false;
    base.enableHizOcclusionCull = false;
    base.enableShadows = true;
    // GTAO draws its noise from the frame index: two frames never match exactly. The strict
    // comparisons run without it, one comparison below runs with it.
    base.enableGtao = false;

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-250.0, 0.0, 260.0}, {500.0, 0.0, 0.0});

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    const auto boxAsset =
        cyprisme::cookMesh(makeBox(40.0f, 40.0f, 40.0f), cookCfg).takeValue().asset;
    const auto groundAsset =
        cyprisme::cookMesh(makeBox(1500.0f, 1500.0f, 5.0f), cookCfg).takeValue().asset;

    struct SceneSpec {
        u32 localLights = 0u;
        bool sun = true;
        bool glass = false;
    };
    auto build = [&](scene::GpuScene& s, const SceneSpec& spec) {
        const auto box = s.uploadAsset(boxAsset, "ForwardTest.Box").takeValue();
        const auto ground = s.uploadAsset(groundAsset, "ForwardTest.Ground").takeValue();
        const u32 matA = s.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.85f, 0.55f, 0.25f).roughness(0.55f).build());
        const u32 matB = s.addMaterial(scene::MaterialBuilder{}
                                           .baseColor(0.9f, 0.9f, 0.9f)
                                           .metallic(1.0f)
                                           .roughness(0.3f)
                                           .build());
        const u32 matGround = s.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.5f, 0.5f, 0.5f).roughness(0.8f).build());
        (void)s.addInstance({ground, {600.0, 0.0, -45.0}, {}, {1, 1, 1}, matGround});
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 5; ++j) {
                const u32 mat = ((i + j) & 1) != 0 ? matB : matA;
                (void)s.addInstance(
                    {box, {200.0 + 140.0 * i, -360.0 + 180.0 * j, 0.0}, {}, {1, 1, 1}, mat});
            }
        }
        if (spec.glass) {
            const u32 glass = s.addMaterial(scene::MaterialBuilder{}
                                                .baseColor(1.0f, 1.0f, 1.0f)
                                                .roughness(0.05f)
                                                .transmission(0.9f, 0.6f, 0.85f, 1.0f)
                                                .build());
            (void)s.addInstance({box, {300.0, 90.0, 60.0}, {}, {1.5f, 1.5f, 1.5f}, glass});
        }
        if (spec.sun) {
            scene::LightDesc sun{};
            sun.type = scene::LightType::Directional;
            sun.direction = {-0.4f, 0.3f, 0.85f};
            sun.intensity = 2.5f;
            sun.castShadows = true;
            s.addLight(sun);
        }
        // Local lights on a jittered grid above the boxes, ranges overlapping a few neighbours
        for (u32 k = 0u; k < spec.localLights; ++k) {
            scene::LightDesc l{};
            const u32 gx = k % 20u;
            const u32 gy = (k / 20u) % 15u;
            const double h = 30.0 + 25.0 * static_cast<double>((k * 7u) % 5u);
            l.worldPos = {120.0 + 50.0 * gx, -420.0 + 60.0 * gy, h};
            l.color = {0.4f + 0.6f * static_cast<f32>((k * 3u) % 7u) / 6.0f,
                       0.4f + 0.6f * static_cast<f32>((k * 5u) % 7u) / 6.0f,
                       0.4f + 0.6f * static_cast<f32>((k * 11u) % 7u) / 6.0f};
            l.range = 120.0f + 40.0f * static_cast<f32>(k % 4u);
            l.radius = 4.0f;
            if (k % 9u == 4u) {
                l.type = scene::LightType::Spot;
                l.direction = {0.2f, 0.0f, -1.0f};
                l.intensity = 900.0f;
            } else if (k % 13u == 6u) {
                l.type = scene::LightType::AreaSphere;
                l.radius = 10.0f;
                l.intensity = 300.0f;
            } else {
                l.type = scene::LightType::Point;
                l.intensity = 400.0f;
            }
            s.addLight(l);
        }
    };

    auto shootFrom = [&](scene::GpuScene& s, scene::Camera& from,
                         const renderer::RenderSettings& settings) {
        std::vector<u8> pixels;
        CYVEYL_CHECK(renderer.renderFrame(s, from, rt, settings).isOk());
        CYVEYL_CHECK(renderer
                         .captureLdrTexture(target, {kW, kH}, rhi::TextureLayout::TransferSrc,
                                            pixels, rhi::TextureLayout::TransferSrc)
                         .isOk());
        return pixels;
    };
    auto shoot = [&](scene::GpuScene& s, const renderer::RenderSettings& settings) {
        std::vector<u8> pixels;
        CYVEYL_CHECK(renderer.renderFrame(s, cam, rt, settings).isOk());
        CYVEYL_CHECK(renderer
                         .captureLdrTexture(target, {kW, kH}, rhi::TextureLayout::TransferSrc,
                                            pixels, rhi::TextureLayout::TransferSrc)
                         .isOk());
        return pixels;
    };
    auto withMode = [&](renderer::RenderMode mode, u32 msaa = 1u) {
        renderer::RenderSettings rs = base;
        rs.mode = mode;
        rs.forwardMsaaSamples = msaa;
        return rs;
    };

    // --- 1. Sun + 40 local lights: Forward+ 1x against the resolve ---------------------------
    {
        scene::GpuScene gpu(*device);
        build(gpu, {40u, true, false});
        const auto pure = shoot(gpu, withMode(renderer::RenderMode::RasterPure));
        const auto fwd = shoot(gpu, withMode(renderer::RenderMode::RasterForward));
        const auto stats = renderer.lastFrameGraphStats();
        CYVEYL_CHECK(stats.effectiveMode == renderer::RenderMode::RasterForward);
        CYVEYL_CHECK(stats.forwardMsaaSamples == 1u);
        CYVEYL_CHECK(stats.forwardLightWords == 2u); // 40 local lights -> 2 words
        CYVEYL_CHECK(!stats.usedClusteredLights);
        dumpImage("s1_pure", pure);
        dumpImage("s1_fwd", fwd);
        const ImageDiff d = compareImages(pure, fwd);
        std::printf("[Forward+] 1x vs resolve: PSNR=%.2f dB maxAbs=%u differing=%u meanLuma=%.2f\n",
                    d.psnr, d.maxAbs, d.differing, meanLuma(fwd));
        // Float reordering only: a few shadow-edge pixels move by a PCF step
        CYVEYL_CHECK(d.psnr >= 60.0);
        CYVEYL_CHECK(d.differing < (kW * kH) / 200u);
        CYVEYL_CHECK(meanLuma(fwd) > 10.0);

        // A second frame gives the same image (no stale state)
        CYVEYL_CHECK(shoot(gpu, withMode(renderer::RenderMode::RasterForward)) == fwd);

        // GTAO (frame-indexed noise, so not bit-comparable across frames)
        {
            renderer::RenderSettings pureAo = withMode(renderer::RenderMode::RasterPure);
            renderer::RenderSettings fwdAo = withMode(renderer::RenderMode::RasterForward);
            pureAo.enableGtao = true;
            fwdAo.enableGtao = true;
            const ImageDiff da = compareImages(shoot(gpu, pureAo), shoot(gpu, fwdAo));
            std::printf("[Forward+] 1x vs resolve with GTAO: PSNR=%.2f dB\n", da.psnr);
            CYVEYL_CHECK(da.psnr >= 40.0);
        }

        // MSAA: same image away from the silhouettes, smoother edges
        for (const u32 samples : {2u, 4u, 8u}) {
            if (samples > caps.maxMsaaSamples) {
                continue;
            }
            if ((caps.msaaSampleCounts & samples) == 0u) {
                // A count the device lacks below its maximum is lowered (llvmpipe: no 2x)
                (void)shoot(gpu, withMode(renderer::RenderMode::RasterForward, samples));
                CYVEYL_CHECK(renderer.lastFrameGraphStats().forwardMsaaSamples < samples);
                continue;
            }
            const auto ms = shoot(gpu, withMode(renderer::RenderMode::RasterForward, samples));
            CYVEYL_CHECK(renderer.lastFrameGraphStats().forwardMsaaSamples == samples);
            const ImageDiff dm = compareImages(fwd, ms);
            std::printf("[Forward+] MSAA %ux vs 1x: PSNR=%.2f dB differing=%u\n", samples, dm.psnr,
                        dm.differing);
            CYVEYL_CHECK(dm.psnr >= 30.0);
            CYVEYL_CHECK(dm.differing > 0u);
            CYVEYL_CHECK(dm.differing < (kW * kH) / 5u); // edges only
        }
        // A request above the device limit is lowered, never refused
        const auto over = shoot(gpu, withMode(renderer::RenderMode::RasterForward, 64u));
        CYVEYL_CHECK(renderer.lastFrameGraphStats().forwardMsaaSamples ==
                     (caps.maxMsaaSamples >= 8u ? 8u : caps.maxMsaaSamples));
        CYVEYL_CHECK(!over.empty());
        CYVEYL_CHECK(device->waitIdle().isOk());
        gpu.clear();
    }

    // --- 2. 300 local lights: the culled lists keep every contributing light ------------------
    {
        scene::GpuScene gpu(*device);
        build(gpu, {300u, true, false});
        renderer::RenderSettings fullLoop = withMode(renderer::RenderMode::RasterPure);
        fullLoop.enableClusteredLights = false; // reference: every light at every pixel
        const auto pure = shoot(gpu, fullLoop);
        const auto fwd = shoot(gpu, withMode(renderer::RenderMode::RasterForward));
        CYVEYL_CHECK(renderer.lastFrameGraphStats().forwardLightWords == 10u);
        const ImageDiff d = compareImages(pure, fwd);
        std::printf("[Forward+] 300 lights vs full loop: PSNR=%.2f dB maxAbs=%u differing=%u\n",
                    d.psnr, d.maxAbs, d.differing);
        CYVEYL_CHECK(d.psnr >= 50.0);
        CYVEYL_CHECK(d.maxAbs <= 4u);
        CYVEYL_CHECK(device->waitIdle().isOk());
        gpu.clear();
    }

    // --- 3. Sun only, then no light at all ----------------------------------------------------
    {
        scene::GpuScene gpu(*device);
        build(gpu, {0u, true, false});
        const ImageDiff d =
            compareImages(shoot(gpu, withMode(renderer::RenderMode::RasterPure)),
                          shoot(gpu, withMode(renderer::RenderMode::RasterForward)));
        std::printf("[Forward+] sun only: PSNR=%.2f dB\n", d.psnr);
        CYVEYL_CHECK(d.psnr >= 50.0);
        CYVEYL_CHECK(renderer.lastFrameGraphStats().forwardLightWords == 0u);
        CYVEYL_CHECK(device->waitIdle().isOk());
        gpu.clear();
    }
    {
        scene::GpuScene gpu(*device);
        build(gpu, {0u, false, false});
        const ImageDiff d =
            compareImages(shoot(gpu, withMode(renderer::RenderMode::RasterPure)),
                          shoot(gpu, withMode(renderer::RenderMode::RasterForward)));
        std::printf("[Forward+] no light: PSNR=%.2f dB\n", d.psnr);
        CYVEYL_CHECK(d.psnr >= 50.0);
        CYVEYL_CHECK(device->waitIdle().isOk());
        gpu.clear();
    }

    // --- 4. Translucent passes on top of the forward pass -------------------------------------
    {
        scene::GpuScene gpu(*device);
        build(gpu, {24u, true, true});
        for (const bool wboit : {true, false}) {
            renderer::RenderSettings pureRs = withMode(renderer::RenderMode::RasterPure);
            pureRs.enableWboit = wboit;
            renderer::RenderSettings fwdRs = withMode(renderer::RenderMode::RasterForward);
            fwdRs.enableWboit = wboit;
            const ImageDiff d = compareImages(shoot(gpu, pureRs), shoot(gpu, fwdRs));
            std::printf("[Forward+] glass (%s): PSNR=%.2f dB maxAbs=%u\n",
                        wboit ? "WBOIT" : "refraction", d.psnr, d.maxAbs);
            CYVEYL_CHECK(d.psnr >= 45.0);
            CYVEYL_CHECK(renderer.lastFrameGraphStats().usedWboit == wboit);
            if ((caps.msaaSampleCounts & 4u) != 0u) {
                fwdRs.forwardMsaaSamples = 4u;
                const ImageDiff dm = compareImages(shoot(gpu, pureRs), shoot(gpu, fwdRs));
                std::printf("[Forward+] glass (%s) MSAA 4x: PSNR=%.2f dB\n",
                            wboit ? "WBOIT" : "refraction", dm.psnr);
                CYVEYL_CHECK(dm.psnr >= 28.0);
            }
        }
        CYVEYL_CHECK(device->waitIdle().isOk());
        gpu.clear();
    }

    // --- 5. Stereo (VK_KHR_multiview): Forward+ for both eyes in one pass ----------------------
    if (caps.hasMultiview && caps.maxMultiviewViewCount >= 2u) {
        rhi::TextureDesc arrDesc{};
        arrDesc.extent = {kW, kH, 1u};
        arrDesc.arrayLayers = 2u;
        arrDesc.dimension = rhi::TextureDimension::Tex2D;
        arrDesc.format = rhi::Format::RGBA8_UNORM;
        arrDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
        arrDesc.debugName = "ForwardTest.StereoArray";
        auto stereoTex = device->createTexture(arrDesc).takeValue();
        renderer::StereoRenderTargetDesc srt{};
        srt.colorTargetArray = stereoTex;
        srt.eyeExtent = {kW, kH};
        srt.format = rhi::Format::RGBA8_UNORM;
        srt.finalLayout = rhi::TextureLayout::TransferSrc;

        scene::GpuScene gpu(*device);
        build(gpu, {40u, true, false});
        // 6.4 cm interpupillary distance, parallel eyes
        scene::Camera leftEye;
        scene::Camera rightEye;
        leftEye.setPerspective(1.04719755f, kW, kH, 10.0f);
        rightEye.setPerspective(1.04719755f, kW, kH, 10.0f);
        leftEye.lookAt({-250.0, -3.2, 260.0}, {500.0, -3.2, 0.0});
        rightEye.lookAt({-250.0, 3.2, 260.0}, {500.0, 3.2, 0.0});
        auto shootStereo = [&](scene::Camera& l, scene::Camera& r,
                               const renderer::RenderSettings& settings, bool foveated = false) {
            srt.enableFoveatedVrs = foveated;
            CYVEYL_CHECK(renderer.renderStereoFrame(gpu, l, r, srt, settings).isOk());
            return std::make_pair(readbackLayer(*device, stereoTex, kW, kH, 0u),
                                  readbackLayer(*device, stereoTex, kW, kH, 1u));
        };

        const auto st =
            shootStereo(leftEye, rightEye, withMode(renderer::RenderMode::RasterForward));
        const auto stats = renderer.lastFrameGraphStats();
        CYVEYL_CHECK(stats.effectiveMode == renderer::RenderMode::RasterForward);
        CYVEYL_CHECK(stats.forwardMsaaSamples == 1u);
        CYVEYL_CHECK(stats.forwardLightWords == 2u);
        dumpImage("s5_left", st.first);
        dumpImage("s5_right", st.second);

        // Each eye against a mono Forward+ frame from the same camera (same shading; the stereo
        // shadows are those of the left eye, so the right eye's cascades sit 6.4 cm apart)
        const auto monoLeft =
            shootFrom(gpu, leftEye, withMode(renderer::RenderMode::RasterForward));
        const auto monoRight =
            shootFrom(gpu, rightEye, withMode(renderer::RenderMode::RasterForward));
        dumpImage("s5_mono_left", monoLeft);
        const ImageDiff dl = compareImages(st.first, monoLeft);
        const ImageDiff dr = compareImages(st.second, monoRight);
        const ImageDiff dlr = compareImages(st.first, st.second);
        std::printf("[Forward+] stereo: left vs mono PSNR=%.2f dB maxAbs=%u | right vs mono "
                    "PSNR=%.2f dB maxAbs=%u | L vs R PSNR=%.2f dB\n",
                    dl.psnr, dl.maxAbs, dr.psnr, dr.maxAbs, dlr.psnr);
        // Left = reference eye: the mono frame exactly (99 dB here); right: shadow edges only
        CYVEYL_CHECK(dl.psnr >= 60.0);
        CYVEYL_CHECK(dr.psnr >= 40.0);
        CYVEYL_CHECK(dlr.psnr < 40.0); // parallax
        CYVEYL_CHECK(meanLuma(st.first) > 10.0);

        // Same camera for both eyes: identical layers (eye indexing of tiles and offsets)
        {
            scene::Camera same = leftEye;
            const auto twin =
                shootStereo(leftEye, same, withMode(renderer::RenderMode::RasterForward));
            CYVEYL_CHECK(twin.first == twin.second);
            CYVEYL_CHECK(twin.first == st.first);
        }

        // 300 lights: the per-eye tile masks keep every contributing light
        {
            scene::GpuScene many(*device);
            build(many, {300u, true, false});
            CYVEYL_CHECK(renderer
                             .renderStereoFrame(many, leftEye, rightEye, srt,
                                                withMode(renderer::RenderMode::RasterForward))
                             .isOk());
            CYVEYL_CHECK(renderer.lastFrameGraphStats().forwardLightWords == 10u);
            const auto right = readbackLayer(*device, stereoTex, kW, kH, 1u);
            renderer::RenderSettings fullLoop = withMode(renderer::RenderMode::RasterPure);
            fullLoop.enableClusteredLights = false;
            const ImageDiff dm = compareImages(right, shootFrom(many, rightEye, fullLoop));
            std::printf("[Forward+] stereo 300 lights, right eye vs mono full loop: PSNR=%.2f dB\n",
                        dm.psnr);
            CYVEYL_CHECK(dm.psnr >= 40.0);
            CYVEYL_CHECK(device->waitIdle().isOk());
            many.clear();
        }

        // MSAA (color averaged, depth sample 0) and foveated VRS
        for (const u32 samples : {2u, 4u, 8u}) {
            if (samples > caps.maxMsaaSamples) {
                continue;
            }
            if ((caps.msaaSampleCounts & samples) == 0u) {
                (void)shootStereo(leftEye, rightEye,
                                  withMode(renderer::RenderMode::RasterForward, samples));
                CYVEYL_CHECK(renderer.lastFrameGraphStats().forwardMsaaSamples < samples);
                continue;
            }
            const auto ms = shootStereo(leftEye, rightEye,
                                        withMode(renderer::RenderMode::RasterForward, samples));
            CYVEYL_CHECK(renderer.lastFrameGraphStats().forwardMsaaSamples == samples);
            const ImageDiff dm = compareImages(st.first, ms.first);
            const ImageDiff dmr = compareImages(st.second, ms.second);
            std::printf("[Forward+] stereo MSAA %ux vs 1x: left PSNR=%.2f dB right PSNR=%.2f dB\n",
                        samples, dm.psnr, dmr.psnr);
            CYVEYL_CHECK(dm.psnr >= 30.0 && dmr.psnr >= 30.0);
            CYVEYL_CHECK(dm.differing > 0u && dm.differing < (kW * kH) / 5u);
        }
        if (caps.hasFragmentShadingRate) {
            const auto fov = shootStereo(leftEye, rightEye,
                                         withMode(renderer::RenderMode::RasterForward, 4u), true);
            const ImageDiff dv = compareImages(st.first, fov.first);
            std::printf("[Forward+] stereo VRS 2x2 + MSAA: left PSNR=%.2f dB\n", dv.psnr);
            CYVEYL_CHECK(dv.psnr >= 26.0);
        }

        // Any other mode keeps the multiview OpenPBR path
        (void)shootStereo(leftEye, rightEye, withMode(renderer::RenderMode::RasterPure));
        CYVEYL_CHECK(renderer.lastFrameGraphStats().effectiveMode ==
                     renderer::RenderMode::RasterPure);
        CYVEYL_CHECK(renderer.lastFrameGraphStats().forwardMsaaSamples == 0u);

        CYVEYL_CHECK(device->waitIdle().isOk());
        gpu.clear();
        device->destroyTexture(stereoTex);
    } else {
        std::printf("[Forward+] stereo: VK_KHR_multiview unavailable, skipped\n");
    }

    device->destroyTexture(target);
    renderer.shutdown();
    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());
    const u64 valErrors = device->validationErrorCount();
    const u64 valWarnings = device->validationWarningCount();
    CYVEYL_CHECK(valErrors == 0ull);
    CYVEYL_CHECK(valWarnings == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl Forward+ Regression FAILED (%d checks)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl Forward+ Regression PASSED (0 validation errors, 0 warnings)\n");
    return 0;
}
