// Position of the reflection of a rectangular area light on a glossy floor: raster (analytic
// LTC, lighting/LtcAreaLight.slang) against the offline path tracer.
//
// A rough metal floor (no diffuse lobe) is lit by one vertical rect light; the camera looks down
// at the point where the light is mirrored and sees the floor only, so the image is the specular
// highlight alone and its luminance centroid is the place of the reflection. The analytic LTC
// fit used to lean its lobe TOWARD the viewer instead of the mirror direction: the highlight then
// sat under the light, out of the frame, instead of in front of the camera.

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
        std::fprintf(stderr, "[FAIL] LtcReflectionRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

// Axis-aligned box centred on the origin (half extents in centimetres).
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

float halfToFloat(cyveyl::u16 h) {
    const cyveyl::u32 sign = static_cast<cyveyl::u32>(h >> 15u) << 31u;
    cyveyl::u32 exp = (h >> 10u) & 0x1Fu;
    cyveyl::u32 mant = h & 0x3FFu;
    cyveyl::u32 bits = 0u;
    if (exp == 0u) {
        if (mant != 0u) {
            exp = 113u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1u;
                --exp;
            }
            bits = sign | (exp << 23u) | ((mant & 0x3FFu) << 13u);
        } else {
            bits = sign;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float srgbToLinear(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    return (c <= 0.04045f) ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

// Luminance sum and luminance-weighted centroid (pixels) of a linear RGB image
struct Highlight {
    double sum = 0.0;
    double x = 0.0;
    double y = 0.0;
    float peak = 0.0f;
};

Highlight measureHighlight(const std::vector<float>& img, cyveyl::u32 w, cyveyl::u32 h) {
    Highlight r;
    for (cyveyl::u32 y = 0u; y < h; ++y) {
        for (cyveyl::u32 x = 0u; x < w; ++x) {
            const float* c = &img[(static_cast<size_t>(y) * w + x) * 3u];
            const double lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            r.sum += lum;
            r.x += lum * (x + 0.5);
            r.y += lum * (y + 0.5);
            r.peak = std::max({r.peak, c[0], c[1], c[2]});
        }
    }
    if (r.sum > 0.0) {
        r.x /= r.sum;
        r.y /= r.sum;
    }
    return r;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylLtcReflectionRegression";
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
    if (cyveyl::test::skipWithoutRayQuery(*device, "LtcReflectionRegression")) {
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
    auto cook = [&](const cyprisme::RawMesh& m) { return cyprisme::cookMesh(m, cookCfg).takeValue().asset; };

    scene::GpuScene gpuScene(*device);
    auto mFloor = gpuScene.uploadAsset(cook(makeBox(600.0f, 600.0f, 10.0f)), "Floor").takeValue();
    // Rough metal: specular lobe only, wide enough for the analytic fit (roughness 0.3)
    const u32 matFloor = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.9f, 0.9f, 0.9f).metallic(1.0f).roughness(0.3f).build());
    (void)gpuScene.addInstance({mFloor, {0.0, 0.0, -10.0}, {}, {1, 1, 1}, matFloor}); // top at z = 0

    {
        scene::GpuSkyParams sky = gpuScene.skyParams();
        sky.sunDirAndIntensity.w = 0.0f;
        sky.zenithColorAndScale.w = 0.0f;
        gpuScene.setSkyParams(sky);
    }

    // Vertical 60 x 60 cm panel at the camera's height, 3 m in front of it: its mirror image on
    // the floor is seen at the origin, 37 degrees from the floor normal.
    {
        scene::LightDesc l{};
        l.type = scene::LightType::AreaRect;
        l.worldPos = {150.0, 0.0, 200.0};
        l.direction = {-1.0f, 0.0f, 0.0f};
        l.rectHalfWidth = 30.0f;
        l.rectHalfHeight = 30.0f;
        l.color = {1.0f, 1.0f, 1.0f};
        l.intensity = 40.0f;
        l.range = 3000.0f;
        gpuScene.addLight(l);
    }

    constexpr u32 kW = 128u;
    constexpr u32 kH = 128u;
    scene::Camera cam;
    // 34 degree field of view aimed at the origin: the panel itself (at eye level) is out of frame
    cam.setPerspective(0.6f, kW, kH, 10.0f);
    cam.lookAt({-150.0, 0.0, 200.0}, {0.0, 0.0, 0.0});

    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA16_FLOAT;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto outTex = device->createTexture(outDesc).takeValue();

    rhi::BufferDesc rbDesc{};
    rbDesc.size = static_cast<u64>(kW) * kH * 8ull;
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.registerBindless = false;
    auto rbBuf = device->createBuffer(rbDesc).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA16_FLOAT;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    // Linear RGB (the output is sRGB-encoded by the "None" tone mapper)
    auto readback = [&]() -> std::vector<float> {
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmdRes.value()->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, rbBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
        std::vector<u16> half(static_cast<usize>(kW) * kH * 4u);
        std::memcpy(half.data(), device->bufferInfo(rbBuf).value().mappedData, half.size() * 2u);
        std::vector<float> out(static_cast<usize>(kW) * kH * 3u);
        for (usize p = 0; p < static_cast<usize>(kW) * kH; ++p) {
            for (usize c = 0; c < 3u; ++c) {
                out[p * 3u + c] = srgbToLinear(halfToFloat(half[p * 4u + c]));
            }
        }
        return out;
    };

    renderer::RenderSettings base{};
    base.toneMapper = renderer::ToneMapOperator::None;
    base.enableAutoExposure = false;
    base.enableBloom = false;
    base.enableTaa = false;
    base.enableSvgf = false;
    base.enableGtao = false;
    base.enableShadows = false;
    base.enableLocalShadows = false;
    base.enableScreenSpaceRefraction = false;
    base.exposureBias = -8.0f;

    // Reference: offline path tracer, 256 spp (the light is sampled by NEE and MIS)
    auto sGt = base;
    sGt.mode = renderer::RenderMode::PathTraceOffline;
    sGt.maxBounces = 2u;
    sGt.samplesPerPixel = 16u;
    renderer.resetTemporalHistory();
    for (u32 f = 0u; f < 16u; ++f) {
        sGt.resetAccumulation = (f == 0u);
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sGt).isOk());
    }
    const Highlight gt = measureHighlight(readback(), kW, kH);

    auto sRaster = base;
    sRaster.mode = renderer::RenderMode::RasterPure;
    renderer.resetTemporalHistory();
    for (u32 f = 0u; f < 3u; ++f) {
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sRaster).isOk());
    }
    CYVEYL_CHECK(renderer.lastFrameGraphStats().effectiveMode == renderer::RenderMode::RasterPure);
    const Highlight ltc = measureHighlight(readback(), kW, kH);

    std::printf("[INFO] path tracer: highlight at (%.1f, %.1f) px, luminance sum %.4f, peak %.4f\n", gt.x,
                gt.y, gt.sum, static_cast<double>(gt.peak));
    std::printf("[INFO] raster LTC : highlight at (%.1f, %.1f) px, luminance sum %.4f, peak %.4f\n", ltc.x,
                ltc.y, ltc.sum, static_cast<double>(ltc.peak));

    CYVEYL_CHECK(gt.sum > 0.05 && gt.peak < 0.9f); // a visible highlight that does not clip
    // The mirror image of the panel is at the image centre
    CYVEYL_CHECK(std::abs(gt.x - 64.0) < 6.0 && std::abs(gt.y - 64.0) < 6.0);
    // One pixel is 0.27 degree: the reflections must coincide within 1 degree (measured: 1.1 px).
    // With the lobe leaning toward the viewer only its tail was in the frame: 22 px away, with
    // 3 % of the reference energy.
    CYVEYL_CHECK(std::abs(ltc.x - gt.x) < 4.0);
    CYVEYL_CHECK(std::abs(ltc.y - gt.y) < 4.0);
    // Same energy in the frame (measured: 1.01 x the reference; the fit has no amplitude table)
    CYVEYL_CHECK(ltc.sum > 0.7 * gt.sum && ltc.sum < 1.4 * gt.sum);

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
        std::fprintf(stderr, "Cyveyl LtcReflectionRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl LtcReflectionRegression PASSED\n");
    return 0;
}
