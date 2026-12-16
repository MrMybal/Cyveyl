// ReSTIR PT Enhanced regression (RenderMode::PathTraceRealtime, RealtimePathTracer::RestirPt).
//
// The scene mixes every light path type the shift mapping handles: a sun (NEE light 0, sky
// without the sun disk), point / sphere / rectangle lights (forced light reconnections, area
// Jacobians), an emissive panel (BSDF-sampled light vertices), rough diffuse walls, a glossy
// metal sphere (roughness 0.22: footprint criteria) and a smooth mirror sphere (delta lobes,
// random replay). Checks, against the offline path tracer (512 spp):
//   1. initial path trees only (no reuse): unbiased (RIS NEE, Russian roulette, path tree
//      resampling, lights seen by the camera);
//   2. paired spatial reuse only, then temporal + spatial reuse under a sub-pixel camera orbit:
//      unbiased too (hybrid shift Jacobians, invertible shifts, pairwise MIS) and less noisy;
//   3. default settings (duplication-map confidence cap, slightly biased by design): close;
//   4. camera motion (temporal reprojection, dual motion vectors) and technique switches render
//      without validation errors.
// The estimates are heavy-tailed (caustics through the mirror, roulette): every statistic comes
// from independent sequences (standard errors), tiles are judged in standard errors, and noise
// is the single-frame mean absolute error. Images are read back linearly (tone mapping off, an
// exposure low enough that nothing clips); the firefly guard is off.
// CYVEYL_RESTIR_PT_DUMP=<dir> writes the reference and the average images (PFM).

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] RestirPtRegression.cpp:%d: %s\n", line, expr);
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

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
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

double luminance(const float* c) {
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}

double meanLuminance(const std::vector<float>& img) {
    double sum = 0.0;
    for (size_t i = 0; i < img.size(); i += 3u) {
        sum += luminance(&img[i]);
    }
    return sum / static_cast<double>(img.size() / 3u);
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

// Debug aid: CYVEYL_RESTIR_PT_DUMP=<dir> writes the linear images as PFM files. Read through
// _dupenv_s and std::ofstream: clang-cl refuses std::getenv and std::fopen under /W4 /WX.
void dumpImage(const char* name, const std::vector<float>& img, cyveyl::u32 w, cyveyl::u32 h) {
    const std::string dir = envString("CYVEYL_RESTIR_PT_DUMP");
    if (dir.empty() || img.empty()) {
        return;
    }
    const std::filesystem::path path = std::filesystem::path(dir) / (std::string(name) + ".pfm");
    std::ofstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return;
    }
    const std::string header = "PF\n" + std::to_string(w) + " " + std::to_string(h) + "\n-1.0\n";
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (cyveyl::u32 y = h; y-- > 0u;) { // PFM rows are bottom-to-top
        f.write(reinterpret_cast<const char*>(&img[static_cast<size_t>(y) * w * 3u]),
                static_cast<std::streamsize>(static_cast<size_t>(w) * 3u * sizeof(float)));
    }
}

bool allFinite(const std::vector<float>& img) {
    return std::all_of(img.begin(), img.end(), [](float v) { return std::isfinite(v); });
}

// Luminance sums over 16x16 tiles of the unmasked pixels. A tile is valid when at least half of
// its pixels are unmasked and it is not much darker than the image (relative errors of dark tiles
// are noise-dominated): the validity comes from the reference.
struct BlockStats {
    std::vector<double> sums;
    std::vector<bool> valid;
};

constexpr cyveyl::u32 kBlock = 16u;

BlockStats blockSums(const std::vector<float>& img, const std::vector<cyveyl::u8>& mask, cyveyl::u32 w,
                     cyveyl::u32 h) {
    const double imgMean = meanLuminance(img);
    BlockStats b;
    for (cyveyl::u32 by = 0u; by + kBlock <= h; by += kBlock) {
        for (cyveyl::u32 bx = 0u; bx + kBlock <= w; bx += kBlock) {
            double s = 0.0;
            cyveyl::u32 n = 0u;
            for (cyveyl::u32 y = by; y < by + kBlock; ++y) {
                for (cyveyl::u32 x = bx; x < bx + kBlock; ++x) {
                    const size_t p = static_cast<size_t>(y) * w + x;
                    if (mask[p] != 0u) {
                        s += luminance(&img[p * 3u]);
                        ++n;
                    }
                }
            }
            b.sums.push_back(s);
            b.valid.push_back(n >= kBlock * kBlock / 2u && s >= 0.1 * imgMean * n);
        }
    }
    return b;
}

// Mean absolute luminance error of the unmasked pixels, relative to the reference mean (noise).
double relativeMae(const std::vector<float>& a, const std::vector<float>& ref,
                   const std::vector<cyveyl::u8>& mask) {
    double err = 0.0;
    double sum = 0.0;
    for (size_t p = 0; p < mask.size(); ++p) {
        if (mask[p] != 0u) {
            err += std::abs(luminance(&a[p * 3u]) - luminance(&ref[p * 3u]));
            sum += luminance(&ref[p * 3u]);
        }
    }
    return err / std::max(sum, 1e-30);
}

void meanAndStdError(const std::vector<double>& v, double& mean, double& se) {
    mean = 0.0;
    for (double x : v) {
        mean += x;
    }
    mean /= static_cast<double>(v.size());
    double var = 0.0;
    for (double x : v) {
        var += (x - mean) * (x - mean);
    }
    var /= static_cast<double>(std::max<size_t>(v.size(), 2u) - 1u);
    se = std::sqrt(var / static_cast<double>(v.size()));
}

struct Measurement {
    std::vector<float> mean;  // average image
    double globalRatio = 0.0; // image mean luminance / reference
    double globalSe = 0.0;
    double worstExcess = 0.0; // worst tile deviation / its tolerance (<= 1 passes)
    double worstBlockRatio = 1.0;
    double worstBlockSe = 0.0;
    cyveyl::u32 worstBlock = 0u;
    double mae = 0.0;         // average single-frame relative MAE
    bool finite = true;
};

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylRestirPtRegression";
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
    if (cyveyl::test::skipWithoutRayQuery(*device, "RestirPtRegression")) {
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
    auto mSlab = gpuScene.uploadAsset(cook(makeBox(250.0f, 250.0f, 10.0f)), "Slab").takeValue();
    auto mSide = gpuScene.uploadAsset(cook(makeBox(250.0f, 10.0f, 250.0f)), "Side").takeValue();
    auto mBack = gpuScene.uploadAsset(cook(makeBox(10.0f, 250.0f, 250.0f)), "Back").takeValue();
    auto mSphere = gpuScene.uploadAsset(cook(makeSphere(60.0f, 16, 24)), "Sphere").takeValue();
    auto mPanel = gpuScene.uploadAsset(cook(makeBox(40.0f, 40.0f, 2.0f)), "Panel").takeValue();

    const u32 matWhite = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.76f, 0.76f, 0.76f).roughness(0.85f).build());
    const u32 matRed = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.80f, 0.14f, 0.12f).roughness(0.85f).build());
    const u32 matGreen = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.14f, 0.74f, 0.16f).roughness(0.85f).build());
    const u32 matGlossy = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.95f, 0.80f, 0.40f).metallic(1.0f).roughness(0.22f).build());
    const u32 matMirror = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.92f, 0.92f, 0.95f).metallic(1.0f).roughness(0.0f).build());
    const u32 matEmissive = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.1f, 0.1f, 0.1f).roughness(0.9f).emission(6.0f, 5.0f, 3.5f).build());

    (void)gpuScene.addInstance({mSlab, {0.0, 0.0, -200.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mSlab, {0.0, 0.0, +200.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mBack, {250.0, 0.0, 0.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mSide, {0.0, -250.0, 0.0}, {}, {1, 1, 1}, matRed});
    (void)gpuScene.addInstance({mSide, {0.0, +250.0, 0.0}, {}, {1, 1, 1}, matGreen});
    (void)gpuScene.addInstance({mSphere, {60.0, -110.0, -130.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mSphere, {20.0, +100.0, -130.0}, {}, {1, 1, 1}, matGlossy});
    (void)gpuScene.addInstance({mSphere, {150.0, 0.0, -40.0}, {}, {0.6f, 0.6f, 0.6f}, matMirror});
    (void)gpuScene.addInstance({mPanel, {120.0, 120.0, 187.0}, {}, {1, 1, 1}, matEmissive});

    // Light 0 = sun (entering through the open front of the room)
    {
        scene::LightDesc l{};
        l.type = scene::LightType::Directional;
        l.direction = {-0.70f, 0.25f, 0.67f};
        l.intensity = 3.0f;
        gpuScene.addLight(l);
    }
    for (int i = 0; i < 4; ++i) {
        scene::LightDesc l{};
        l.type = scene::LightType::Point;
        l.worldPos = {120.0 - i * 80.0, -120.0 + i * 60.0, 160.0};
        l.color = {1.0f, 0.9f, 0.8f};
        l.intensity = 0.5f;
        l.range = 1400.0f;
        gpuScene.addLight(l);
    }
    {
        scene::LightDesc l{};
        l.type = scene::LightType::AreaSphere;
        l.worldPos = {-60.0, 150.0, 120.0};
        l.radius = 18.0f;
        l.color = {0.7f, 0.8f, 1.0f};
        l.intensity = 1.5f;
        l.range = 1400.0f;
        gpuScene.addLight(l);
    }
    {
        scene::LightDesc l{};
        l.type = scene::LightType::AreaRect;
        l.worldPos = {200.0, -150.0, 150.0};
        l.direction = {-1.0f, 0.0f, 0.0f};
        l.rectHalfWidth = 30.0f;
        l.rectHalfHeight = 20.0f;
        l.color = {1.0f, 0.85f, 0.7f};
        l.intensity = 40.0f;
        l.range = 1400.0f;
        gpuScene.addLight(l);
    }

    constexpr u32 kW = 128u;
    constexpr u32 kH = 128u;
    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-460.0, 0.0, 0.0}, {0.0, 0.0, -10.0});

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
    auto accumulate = [](std::vector<float>& acc, const std::vector<float>& img) {
        if (acc.empty()) {
            acc.assign(img.size(), 0.0f);
        }
        for (usize i = 0; i < img.size(); ++i) {
            acc[i] += img[i];
        }
    };
    auto scaled = [](std::vector<float> v, float s) {
        for (float& x : v) {
            x *= s;
        }
        return v;
    };

    renderer::RenderSettings base{};
    base.toneMapper = renderer::ToneMapOperator::None;
    base.enableAutoExposure = false;
    base.enableBloom = false;
    base.enableTaa = false;
    base.enableSvgf = false;
    base.exposureBias = -12.0f;
    base.restirPtFireflyClamp = 0.0f;       // unbiased estimates: no firefly guard
    base.restirPtDuplicationCap = false;    // and no path-dependent confidence cap

    // Reference: offline path tracer, 512 spp. Its maxBounces counts scattering vertices from
    // x1, the real-time tracers' counts bounces after x1: offline 4 == real-time 3.
    renderer.resetTemporalHistory();
    auto sGt = base;
    sGt.mode = renderer::RenderMode::PathTraceOffline;
    sGt.maxBounces = 4u;
    sGt.samplesPerPixel = 16u;
    for (u32 f = 0u; f < 32u; ++f) {
        sGt.resetAccumulation = (f == 0u);
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sGt).isOk());
    }
    const auto imgGt = readback();
    const double gtMean = meanLuminance(imgGt);
    std::printf("[INFO] offline reference (512 spp): mean luminance %.5f\n", gtMean);
    CYVEYL_CHECK(gtMean > 1e-4 && gtMean < 0.01); // exposure leaves headroom (no clipping)

    // Pixels showing a light source directly (and their neighbours) are left out of the tile
    // statistics: the reference jitters its camera rays inside the pixel, the real-time tracers
    // shoot through the pixel centre, so the antialiased edges of these very bright pixels differ.
    // They still count in the image means.
    std::vector<u8> mask(static_cast<usize>(kW) * kH, 1u);
    for (u32 y = 0u; y < kH; ++y) {
        for (u32 x = 0u; x < kW; ++x) {
            if (luminance(&imgGt[(static_cast<usize>(y) * kW + x) * 3u]) <= 8.0 * gtMean) {
                continue;
            }
            for (u32 yy = (y > 0u ? y - 1u : 0u); yy <= std::min(y + 1u, kH - 1u); ++yy) {
                for (u32 xx = (x > 0u ? x - 1u : 0u); xx <= std::min(x + 1u, kW - 1u); ++xx) {
                    mask[static_cast<usize>(yy) * kW + xx] = 0u;
                }
            }
        }
    }
    const BlockStats gtBlocks = blockSums(imgGt, mask, kW, kH);

    auto sPt = base;
    sPt.mode = renderer::RenderMode::PathTraceRealtime;
    sPt.realtimePathTracer = renderer::RealtimePathTracer::RestirPt;
    sPt.maxBounces = 3u;

    // Independent sequences (history reset between them): their spread gives the standard error
    // of every statistic, so the bias tests hold for heavy-tailed (caustic, roulette) estimates.
    // orbit: the camera circles 1.5 cm around its position (sub-pixel), so the temporal pass
    // shifts paths between different primary vertices every frame.
    const cyskalyr::DVec3 camPos{-460.0, 0.0, 0.0};
    const cyskalyr::DVec3 camTarget{0.0, 0.0, -10.0};
    auto measure = [&](const char* name, const renderer::RenderSettings& s, u32 sequences, u32 frames,
                       u32 warmup, bool orbit) {
        Measurement m;
        std::vector<double> seqGlobal;
        std::vector<std::vector<double>> seqBlocks;
        double maeSum = 0.0;
        u32 maeCount = 0u;
        u32 frameCounter = 0u;
        for (u32 q = 0u; q < sequences; ++q) {
            renderer.resetTemporalHistory();
            std::vector<float> acc;
            for (u32 f = 0u; f < warmup + frames; ++f, ++frameCounter) {
                if (orbit) {
                    const double a = 0.785398163 * static_cast<double>(frameCounter);
                    cam.lookAt({camPos.x, camPos.y + 1.5 * std::cos(a), camPos.z + 1.5 * std::sin(a)},
                               camTarget);
                }
                CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, s).isOk());
                if (f < warmup) {
                    continue;
                }
                auto img = readback();
                if (!allFinite(img)) {
                    m.finite = false;
                }
                maeSum += relativeMae(img, imgGt, mask);
                ++maeCount;
                accumulate(acc, img);
                accumulate(m.mean, img);
            }
            acc = scaled(acc, 1.0f / static_cast<float>(frames));
            seqGlobal.push_back(meanLuminance(acc) / gtMean);
            const BlockStats b = blockSums(acc, mask, kW, kH);
            std::vector<double> ratios(b.sums.size());
            for (usize i = 0; i < ratios.size(); ++i) {
                ratios[i] = gtBlocks.valid[i] ? b.sums[i] / gtBlocks.sums[i] : 1.0;
            }
            seqBlocks.push_back(ratios);
        }
        cam.lookAt(camPos, camTarget);
        m.mean = scaled(m.mean, 1.0f / static_cast<float>(sequences * frames));
        meanAndStdError(seqGlobal, m.globalRatio, m.globalSe);
        m.mae = maeSum / std::max(maeCount, 1u);
        for (usize i = 0; i < gtBlocks.sums.size(); ++i) {
            if (!gtBlocks.valid[i]) {
                continue;
            }
            std::vector<double> v;
            for (const auto& sb : seqBlocks) {
                v.push_back(sb[i]);
            }
            double mean = 0.0;
            double se = 0.0;
            meanAndStdError(v, mean, se);
            // Tolerance: 4.5 standard errors (64 tiles) + 3% (sub-pixel camera orbit, half floats)
            const double excess = std::abs(mean - 1.0) / (4.5 * se + 0.03);
            if (excess > m.worstExcess) {
                m.worstExcess = excess;
                m.worstBlockRatio = mean;
                m.worstBlockSe = se;
                m.worstBlock = static_cast<u32>(i);
            }
        }
        std::printf("[INFO] %-24s %u x %u frames: mean %.4f +- %.4f, worst tile %u: %.3f +- %.3f "
                    "(%.2f of tolerance), frame MAE %.3f\n",
                    name, sequences, frames, m.globalRatio, m.globalSe, m.worstBlock, m.worstBlockRatio,
                    m.worstBlockSe, m.worstExcess, m.mae);
        dumpImage(name, m.mean, kW, kH);
        return m;
    };

    // 1. Initial path trees only: unbiased 1-path-per-pixel estimate
    auto sInit = sPt;
    sInit.enableRestirPtTemporal = false;
    sInit.enableRestirPtSpatial = false;
    CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sInit).isOk());
    CYVEYL_CHECK(renderer.lastFrameGraphStats().effectiveMode == renderer::RenderMode::PathTraceRealtime);
    CYVEYL_CHECK(renderer.lastFrameGraphStats().usedRestirPt);
    const Measurement mInit = measure("initial", sInit, 16u, 16u, 0u, false);

    // 2. Paired spatial reuse only (hybrid shift between primary vertices, pairwise MIS)
    auto sSpatial = sPt;
    sSpatial.enableRestirPtTemporal = false;
    const Measurement mSpatial = measure("spatial", sSpatial, 16u, 16u, 0u, false);

    // 3. Temporal + spatial reuse with a moving camera (longer sequences: a shift that is not
    //    exactly invertible shows up as a drift growing with the reuse chains)
    const Measurement mReuse = measure("temporal+spatial", sPt, 8u, 40u, 8u, true);

    // 4. Default settings: the duplication map caps the temporal confidence (slightly biased)
    auto sDefault = sPt;
    sDefault.restirPtDuplicationCap = true;
    const Measurement mDefault = measure("default (duplication cap)", sDefault, 8u, 40u, 8u, true);

    dumpImage("gt", imgGt, kW, kH);
    for (const Measurement* m : {&mInit, &mSpatial, &mReuse}) {
        CYVEYL_CHECK(m->finite);
        CYVEYL_CHECK(std::abs(m->globalRatio - 1.0) < 3.0 * m->globalSe + 0.015);
        CYVEYL_CHECK(m->worstExcess <= 1.0);
    }
    CYVEYL_CHECK(mDefault.finite);
    CYVEYL_CHECK(std::abs(mDefault.globalRatio - 1.0) < 3.0 * mDefault.globalSe + 0.03);
    // Noise (single-frame MAE). Measured: spatial 0.89x, temporal + spatial 0.6x of the initial
    // estimate at 128x128, where the pairing textures (sigma 16 px) reach far across the image.
    CYVEYL_CHECK(mSpatial.mae < 0.95 * mInit.mae);
    CYVEYL_CHECK(mReuse.mae < 0.75 * mInit.mae);
    CYVEYL_CHECK(mDefault.mae < 0.75 * mInit.mae);

    // 5. Camera motion (temporal reprojection + dual motion vectors), then technique switches
    for (u32 f = 0u; f < 8u; ++f) {
        cam.lookAt({-460.0 + 12.0 * f, 6.0 * f, 0.0}, {0.0, 0.0, -10.0});
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sPt).isOk());
    }
    CYVEYL_CHECK(allFinite(readback()));
    auto sDiGi = sPt;
    sDiGi.realtimePathTracer = renderer::RealtimePathTracer::RestirDiGi;
    CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sDiGi).isOk());
    CYVEYL_CHECK(!renderer.lastFrameGraphStats().usedRestirPt);
    CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sPt).isOk());
    CYVEYL_CHECK(renderer.lastFrameGraphStats().usedRestirPt);
    auto sSvgf = sPt;
    sSvgf.enableSvgf = true;
    CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sSvgf).isOk());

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
        std::fprintf(stderr, "Cyveyl RestirPtRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl RestirPtRegression PASSED\n");
    return 0;
}
