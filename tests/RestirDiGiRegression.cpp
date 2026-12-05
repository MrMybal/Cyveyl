// ReSTIR DI / ReSTIR GI energy regression (RenderMode::PathTraceRealtime,
// RealtimePathTracer::RestirDiGi) against the offline path tracer.
//
// View A - many range-limited lights (ReSTIR DI). 63 point lights (range 80 cm) hang 40 cm above
//   a floor on a 100 cm grid, plus the spot of view B: 64 lights, so the initial pass draws 16
//   uniform candidates and most pixels (one or two lights in range) get NO candidate that reaches
//   them. Such a reservoir is an estimate of zero and must count with its M when reservoirs are
//   combined: dropping it averages the non-zero reservoirs only, i.e. divides the image by the
//   probability that a reservoir is non-zero (measured before the fix: 3.5 x too bright).
// View B - two facing planes 50 cm apart (ReSTIR GI). A spot lights the floor only; the ceiling
//   is lit by the floor's bounce alone. The final visibility ray of ReSTIR GI used to start at the
//   ceiling and stop 0.1 % short of the sample: with the origin offset it reached the sample's own
//   surface first, so every sample closer than 1 m was "occluded" (ceiling exactly black).
// Images are read back linearly (tone mapping off, no clipping); the denoiser is off.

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
        std::fprintf(stderr, "[FAIL] RestirDiGiRegression.cpp:%d: %s\n", line, expr);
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

double meanLuminance(const std::vector<float>& img) {
    double sum = 0.0;
    for (size_t i = 0; i < img.size(); i += 3u) {
        sum += 0.2126 * img[i] + 0.7152 * img[i + 1u] + 0.0722 * img[i + 2u];
    }
    return sum / static_cast<double>(img.size() / 3u);
}

float maxValue(const std::vector<float>& img) {
    return img.empty() ? 0.0f : *std::max_element(img.begin(), img.end());
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylRestirDiGiRegression";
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
    if (cyveyl::test::skipWithoutRayQuery(*device, "RestirDiGiRegression")) {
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
    auto mFloorA = gpuScene.uploadAsset(cook(makeBox(700.0f, 600.0f, 10.0f)), "FloorA").takeValue();
    auto mPlate = gpuScene.uploadAsset(cook(makeBox(300.0f, 300.0f, 10.0f)), "Plate").takeValue();

    const u32 matFloor = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).roughness(0.9f).build());
    const u32 matCeiling = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.4f, 0.4f, 0.4f).roughness(0.9f).build());

    // View A: one floor, top face at z = 0
    (void)gpuScene.addInstance({mFloorA, {100.0, 0.0, -10.0}, {}, {1, 1, 1}, matFloor});
    // View B, 30 m away: floor (top at z = 0) and ceiling (underside at z = 50)
    constexpr double kBx = 3000.0;
    (void)gpuScene.addInstance({mPlate, {kBx, 0.0, -10.0}, {}, {1, 1, 1}, matFloor});
    (void)gpuScene.addInstance({mPlate, {kBx, 0.0, 60.0}, {}, {1, 1, 1}, matCeiling});

    // No sky light: only the lights below reach the surfaces
    {
        scene::GpuSkyParams sky = gpuScene.skyParams();
        sky.sunDirAndIntensity.w = 0.0f;
        sky.zenithColorAndScale.w = 0.0f;
        gpuScene.setSkyParams(sky);
    }

    // 7 x 9 point lights 40 cm above the floor of view A, each reaching 80 cm. Their intensity
    // keeps a one-candidate estimate (64 x the light's contribution) under the real-time firefly
    // guard (64, RestirGi.slang), which would otherwise clip the estimate without reuse.
    for (int ix = 0; ix < 7; ++ix) {
        for (int iy = 0; iy < 9; ++iy) {
            scene::LightDesc l{};
            l.type = scene::LightType::Point;
            l.worldPos = {-200.0 + 100.0 * ix, -400.0 + 100.0 * iy, 40.0};
            l.color = {1.0f, 0.95f, 0.9f};
            l.intensity = 0.5f;
            l.range = 80.0f;
            gpuScene.addLight(l);
        }
    }
    // View B: a spot under the ceiling, pointing down (it cannot light the ceiling)
    {
        scene::LightDesc l{};
        l.type = scene::LightType::Spot;
        l.worldPos = {kBx, 0.0, 40.0};
        l.direction = {0.0f, 0.0f, -1.0f};
        l.color = {1.0f, 1.0f, 1.0f};
        l.intensity = 6.0f;
        l.range = 300.0f;
        l.spotInnerConeRad = 0.6f;
        l.spotOuterConeRad = 0.9f;
        // 64 lights in all: more than the 16 candidates of the initial pass (no enumeration), and
        // not more than the exact light selection of the reference tracer handles (64)
        CYVEYL_CHECK(gpuScene.addLight(l) == 63u);
    }

    constexpr u32 kW = 128u;
    constexpr u32 kH = 128u;
    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 5.0f);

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
    base.exposureBias = -6.0f;

    // Offline reference, 512 spp. Its maxBounces counts scattering vertices from the visible
    // point, the real-time tracer's counts bounces after it: offline 4 == real-time 3.
    auto reference = [&]() {
        renderer.resetTemporalHistory();
        auto s = base;
        s.mode = renderer::RenderMode::PathTraceOffline;
        s.maxBounces = 4u;
        s.samplesPerPixel = 16u;
        for (u32 f = 0u; f < 32u; ++f) {
            s.resetAccumulation = (f == 0u);
            CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, s).isOk());
        }
        return readback();
    };
    // Mean luminance of `frames` real-time frames after `warmup` frames of history
    auto realtime = [&](bool restirDi, bool restirGi, u32 warmup, u32 frames, bool& finite) {
        renderer.resetTemporalHistory();
        auto s = base;
        s.mode = renderer::RenderMode::PathTraceRealtime;
        s.realtimePathTracer = renderer::RealtimePathTracer::RestirDiGi;
        s.maxBounces = 3u;
        s.enableRestirDi = restirDi;
        s.enableRestirGi = restirGi;
        double sum = 0.0;
        for (u32 f = 0u; f < warmup + frames; ++f) {
            CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, s).isOk());
            if (f < warmup) {
                continue;
            }
            const auto img = readback();
            finite = finite && std::all_of(img.begin(), img.end(), [](float v) { return std::isfinite(v); });
            sum += meanLuminance(img);
        }
        return sum / static_cast<double>(frames);
    };

    // ---- View A: ReSTIR DI with many range-limited lights -------------------------------------
    cam.lookAt({-150.0, 0.0, 300.0}, {0.0, 0.0, 0.0});
    const auto refA = reference();
    const double refMeanA = meanLuminance(refA);
    std::printf("[INFO] view A reference (512 spp): mean luminance %.6f, max %.4f\n", refMeanA,
                static_cast<double>(maxValue(refA)));
    CYVEYL_CHECK(refMeanA > 1e-4);
    CYVEYL_CHECK(maxValue(refA) < 0.9f); // nothing clips

    bool finite = true;
    // One uniformly chosen light per pixel, no reuse: unbiased whatever the reservoir handling
    const double plainA = realtime(false, false, 0u, 64u, finite) / refMeanA;
    // 16 candidates + temporal and spatial reuse
    const double restirA = realtime(true, true, 12u, 32u, finite) / refMeanA;
    std::printf("[INFO] view A real-time / reference: no reuse %.4f, ReSTIR DI %.4f\n", plainA, restirA);
    CYVEYL_CHECK(finite);
    CYVEYL_CHECK(std::abs(plainA - 1.0) < 0.05);
    // Measured 0.98 (3.54 when zero-weight reservoirs were dropped with their M)
    CYVEYL_CHECK(std::abs(restirA - 1.0) < 0.08);

    // ---- View B: ReSTIR GI between two facing planes ------------------------------------------
    // The camera sits between the plates and looks up: it only sees the ceiling (and, past its
    // edge, the black sky), which no light reaches directly.
    cam.lookAt({kBx, -60.0, 10.0}, {kBx, 0.0, 50.0});
    const auto refB = reference();
    const double refMeanB = meanLuminance(refB);
    std::printf("[INFO] view B reference (512 spp): mean luminance %.6f, max %.4f\n", refMeanB,
                static_cast<double>(maxValue(refB)));
    CYVEYL_CHECK(refMeanB > 1e-5);
    CYVEYL_CHECK(maxValue(refB) < 0.9f);

    const double plainB = realtime(true, false, 0u, 64u, finite) / refMeanB;
    const double restirB = realtime(true, true, 12u, 32u, finite) / refMeanB;
    std::printf("[INFO] view B real-time / reference: initial GI sample only %.4f, ReSTIR GI %.4f\n",
                plainB, restirB);
    CYVEYL_CHECK(finite);
    // Both were exactly 0 when the visibility ray hit the sample's own surface. Measured 1.00
    // and 1.04 (ReSTIR GI is the biased 1 / M variant: a wider band).
    CYVEYL_CHECK(std::abs(plainB - 1.0) < 0.08);
    CYVEYL_CHECK(std::abs(restirB - 1.0) < 0.15);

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
        std::fprintf(stderr, "Cyveyl RestirDiGiRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl RestirDiGiRegression PASSED\n");
    return 0;
}
