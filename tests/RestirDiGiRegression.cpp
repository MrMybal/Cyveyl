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
// View C - smooth spheres in a closed room lit by a spot on its ceiling (ReSTIR GI): steel, clear
//   coat over a dark base, dark and grey glossy dielectrics. No light reaches them directly. The
//   sample of a neighbour, or of the previous frame once the camera moves, falls outside the narrow
//   reflection of this pixel: counting its M with a zero weight (1 / M reuse) divided the
//   reflection by up to five. Each sphere is compared on its own pixels, with a camera at rest
//   then moving sideways.
// Images are read back linearly (tone mapping off, no clipping); the denoiser is off.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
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

// UV sphere with smooth normals (radius in centimetres).
cyprisme::RawMesh makeSphere(float radius, cyprisme::u32 stacks, cyprisme::u32 slices) {
    cyprisme::RawMesh m;
    constexpr float kPi = 3.14159265358979f;
    for (cyprisme::u32 i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        for (cyprisme::u32 j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float sinT = std::sin(v * kPi);
            const cyskalyr::Vec3 n{sinT * std::cos(u * 2.0f * kPi), sinT * std::sin(u * 2.0f * kPi),
                                   std::cos(v * kPi)};
            m.positions.push_back(n * radius);
            m.normals.push_back(n);
            m.uv0.push_back({u, v});
        }
    }
    // Front faces: cross(b - a, c - a) along the outward normal
    const auto push = [&](cyprisme::u32 a, cyprisme::u32 b, cyprisme::u32 c) {
        m.indices.push_back(a);
        m.indices.push_back(b);
        m.indices.push_back(c);
    };
    const cyprisme::u32 row = slices + 1u;
    for (cyprisme::u32 i = 0; i < stacks; ++i) {
        for (cyprisme::u32 j = 0; j < slices; ++j) {
            const cyprisme::u32 a = i * row + j;
            const cyprisme::u32 b = a + row;
            if (i + 1u < stacks) {
                push(a, b, b + 1u);
            }
            if (i > 0u) {
                push(a, b + 1u, a + 1u);
            }
        }
    }
    m.materials.push_back({"SphereMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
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

    scene::GpuScene* current = &gpuScene; // scene rendered by the two functions below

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
            CYVEYL_CHECK(renderer.renderFrame(*current, cam, rt, s).isOk());
        }
        return readback();
    };
    // Mean of `frames` real-time images after `warmup` frames of history. `beforeFrame(f)` runs
    // before each frame, warm-up included.
    std::function<void(u32)> beforeFrame;
    auto realtimeImage = [&](bool restirDi, bool restirGi, u32 warmup, u32 frames, bool& finite) {
        renderer.resetTemporalHistory();
        auto s = base;
        s.mode = renderer::RenderMode::PathTraceRealtime;
        s.realtimePathTracer = renderer::RealtimePathTracer::RestirDiGi;
        s.maxBounces = 3u;
        s.enableRestirDi = restirDi;
        s.enableRestirGi = restirGi;
        std::vector<float> mean(static_cast<usize>(kW) * kH * 3u, 0.0f);
        for (u32 f = 0u; f < warmup + frames; ++f) {
            if (beforeFrame) {
                beforeFrame(f);
            }
            CYVEYL_CHECK(renderer.renderFrame(*current, cam, rt, s).isOk());
            if (f < warmup) {
                continue;
            }
            const auto img = readback();
            finite = finite && std::all_of(img.begin(), img.end(), [](float v) { return std::isfinite(v); });
            for (usize i = 0; i < mean.size(); ++i) {
                mean[i] += img[i] / static_cast<float>(frames);
            }
        }
        return mean;
    };
    auto realtime = [&](bool restirDi, bool restirGi, u32 warmup, u32 frames, bool& finite) {
        return meanLuminance(realtimeImage(restirDi, restirGi, warmup, frames, finite));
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

    // ---- View C: ReSTIR GI on smooth surfaces ---------------------------------------------------
    // A closed room of 5 x 5 x 3 m. The spot points at the ceiling: the spheres only receive light
    // that bounced, and what they reflect ranges from the bright ceiling to the dark floor.
    scene::GpuScene roomScene(*device);
    {
        auto mSlab =
            roomScene.uploadAsset(cook(makeBox(280.0f, 280.0f, 10.0f)), "RoomSlab").takeValue();
        auto mWallX =
            roomScene.uploadAsset(cook(makeBox(10.0f, 280.0f, 170.0f)), "RoomWallX").takeValue();
        auto mWallY =
            roomScene.uploadAsset(cook(makeBox(280.0f, 10.0f, 170.0f)), "RoomWallY").takeValue();
        const u32 matWhite = roomScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.75f, 0.75f, 0.75f).roughness(0.9f).build());
        const u32 matWarm = roomScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.60f, 0.35f, 0.20f).roughness(0.9f).build());
        const u32 matDark = roomScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.15f, 0.15f, 0.18f).roughness(0.9f).build());
        (void)roomScene.addInstance({mSlab, {0.0, 0.0, -10.0}, {}, {1, 1, 1}, matDark});
        (void)roomScene.addInstance({mSlab, {0.0, 0.0, 310.0}, {}, {1, 1, 1}, matWhite});
        (void)roomScene.addInstance({mWallX, {260.0, 0.0, 150.0}, {}, {1, 1, 1}, matWhite});
        (void)roomScene.addInstance({mWallX, {-260.0, 0.0, 150.0}, {}, {1, 1, 1}, matWarm});
        (void)roomScene.addInstance({mWallY, {0.0, 260.0, 150.0}, {}, {1, 1, 1}, matWhite});
        (void)roomScene.addInstance({mWallY, {0.0, -260.0, 150.0}, {}, {1, 1, 1}, matWarm});
        scene::GpuSkyParams sky = roomScene.skyParams();
        sky.sunDirAndIntensity.w = 0.0f;
        sky.zenithColorAndScale.w = 0.0f;
        roomScene.setSkyParams(sky);
        scene::LightDesc l{};
        l.type = scene::LightType::Spot;
        l.worldPos = {-60.0, 0.0, 200.0};
        l.direction = {0.0f, 0.0f, 1.0f};
        l.color = {1.0f, 1.0f, 1.0f};
        l.intensity = 12.0f;
        l.range = 600.0f;
        l.spotInnerConeRad = 0.7f;
        l.spotOuterConeRad = 1.0f;
        (void)roomScene.addLight(l);
    }
    struct SmoothSphere {
        const char* name;
        double y;
        scene::GpuMaterial material;
    };
    constexpr double kSphereX = 80.0;
    constexpr double kSphereZ = 110.0;
    constexpr double kSphereR = 36.0;
    const SmoothSphere spheres[] = {
        {"steel .08", -126.0,
         scene::MaterialBuilder{}
             .baseColor(0.56f, 0.57f, 0.58f)
             .metallic(1.0f)
             .roughness(0.08f)
             .build()},
        {"clear coat .05", -42.0,
         scene::MaterialBuilder{}
             .baseColor(0.02f, 0.02f, 0.02f)
             .roughness(0.8f)
             .coat(1.0f, 0.05f)
             .build()},
        {"black gloss .08", 42.0,
         scene::MaterialBuilder{}.baseColor(0.01f, 0.01f, 0.01f).roughness(0.08f).build()},
        {"grey gloss .08", 126.0,
         scene::MaterialBuilder{}.baseColor(0.5f, 0.5f, 0.5f).roughness(0.08f).build()},
    };
    {
        auto mSphere = roomScene
                           .uploadAsset(cook(makeSphere(static_cast<float>(kSphereR), 64u, 128u)),
                                        "SmoothSphere")
                           .takeValue();
        for (const SmoothSphere& s : spheres) {
            (void)roomScene.addInstance({mSphere,
                                         {kSphereX, s.y, kSphereZ},
                                         {},
                                         {1, 1, 1},
                                         roomScene.addMaterial(s.material)});
        }
    }
    current = &roomScene;
    const cyskalyr::DVec3 eyeC{-220.0, 0.0, 110.0};
    cam.lookAt(eyeC, {kSphereX, 0.0, kSphereZ});
    // Mean luminance over the pixels whose centre sees the sphere (camera level, looking along +X:
    // image right = +Y). Which way is up does not matter: the mask is symmetric.
    const auto sphereMean = [&](const std::vector<float>& img, double sphereY, u32& pixels) {
        const double tanHalf = std::tan(0.5 * 1.04719755);
        double sum = 0.0;
        pixels = 0u;
        for (u32 y = 0u; y < kH; ++y) {
            for (u32 x = 0u; x < kW; ++x) {
                const double dy = ((x + 0.5) / kW * 2.0 - 1.0) * tanHalf;
                const double dz = ((y + 0.5) / kH * 2.0 - 1.0) * tanHalf;
                const double len = std::sqrt(1.0 + dy * dy + dz * dz);
                const double along = ((kSphereX - eyeC.x) + sphereY * dy) / len;
                const double dist2 =
                    (kSphereX - eyeC.x) * (kSphereX - eyeC.x) + sphereY * sphereY - along * along;
                if (dist2 < (0.97 * kSphereR) * (0.97 * kSphereR)) {
                    const usize i = (static_cast<usize>(y) * kW + x) * 3u;
                    sum += 0.2126 * img[i] + 0.7152 * img[i + 1u] + 0.0722 * img[i + 2u];
                    ++pixels;
                }
            }
        }
        return sum / std::max(pixels, 1u);
    };
    const auto refC = reference();
    std::printf("[INFO] view C reference (512 spp): mean luminance %.6f, max %.4f\n",
                meanLuminance(refC), static_cast<double>(maxValue(refC)));
    CYVEYL_CHECK(maxValue(refC) < 0.9f);
    const auto plainC = realtimeImage(true, false, 0u, 64u, finite);
    const auto restirC = realtimeImage(true, true, 16u, 128u, finite);
    // Same view, the camera going 2 cm to the left and to the right of it, 0.5 cm per frame: the
    // spheres move by half a pixel, the reflections by more than their width in a few frames.
    beforeFrame = [&](u32 f) {
        const int phase = static_cast<int>(f % 16u); // 0 1 2 3 4 3 .. 0 -1 .. -4 .. -1
        const int offset = phase < 4 ? phase : (phase < 12 ? 8 - phase : phase - 16);
        cam.lookAt({eyeC.x, eyeC.y + 0.5 * offset, eyeC.z}, {kSphereX, 0.5 * offset, kSphereZ});
    };
    const auto movingC = realtimeImage(true, true, 16u, 128u, finite);
    beforeFrame = nullptr;
    CYVEYL_CHECK(finite);
    for (const SmoothSphere& s : spheres) {
        u32 pixels = 0u;
        const double ref = sphereMean(refC, s.y, pixels);
        const double plain = sphereMean(plainC, s.y, pixels) / ref;
        const double restir = sphereMean(restirC, s.y, pixels) / ref;
        const double moving = sphereMean(movingC, s.y, pixels) / ref;
        std::printf("[INFO] view C %-15s (%u pixels, reference %.6f): initial GI sample only %.4f, "
                    "ReSTIR GI %.4f, moving camera %.4f\n",
                    s.name, pixels, ref, plain, restir, moving);
        CYVEYL_CHECK(pixels > 300u);
        CYVEYL_CHECK(ref > 1e-5);
        CYVEYL_CHECK(std::abs(plain - 1.0) < 0.10);
        CYVEYL_CHECK(std::abs(restir - 1.0) < 0.10);
        CYVEYL_CHECK(std::abs(moving - 1.0) < 0.10);
    }

    device->destroyBuffer(rbBuf);
    device->destroyTexture(outTex);
    renderer.shutdown();
    roomScene.clear();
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
