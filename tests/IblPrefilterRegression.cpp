// IBL prefiltering of an HDR environment holding a small, very bright sun, against brute-force
// CPU integrals of the same image:
//  * diffuse irradiance map  = (1 / pi) * integral of L * cos;
//  * GGX specular mip        = integral of L * D(h) * cos / integral of D(h) * cos (N = V).
// With a few dozen samples reading mip 0 the sun is either missed or counted hundreds of times
// too bright (blotches). The wide lobes (irradiance, roughness >= 0.5) are a quadrature over a
// coarse mip, the narrow ones read the mip matching each sample's solid angle: both need the
// environment to own a mip chain.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

using namespace cyveyl;

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] IblPrefilterRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

constexpr double kPi = 3.14159265358979323846;

float halfToFloat(u16 h) {
    const u32 sign = (h >> 15u) & 1u;
    const u32 exp = (h >> 10u) & 0x1Fu;
    const u32 man = h & 0x3FFu;
    float v = 0.0f;
    if (exp == 0u) {
        v = std::ldexp(static_cast<float>(man), -24);
    } else if (exp == 31u) {
        v = (man == 0u) ? INFINITY : NAN;
    } else {
        v = std::ldexp(static_cast<float>(man | 0x400u), static_cast<int>(exp) - 25);
    }
    return sign != 0u ? -v : v;
}

// Luminance of one mip of an RGBA16F texture left in ShaderReadOnly by the renderer
std::vector<double> readbackLuminance(rhi::Device& device, rhi::TextureHandle tex, u32 mip, u32 w,
                                      u32 h) {
    const u64 bytes = static_cast<u64>(w) * h * 8ull;
    rhi::BufferDesc rbDesc{};
    rbDesc.size = bytes;
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.debugName = "IblReadback";
    auto rb = device.createBuffer(rbDesc).takeValue();

    auto cmd = device.beginCommandList(rhi::QueueType::Graphics).takeValue();
    rhi::TextureBarrierDesc tb{};
    tb.texture = tex;
    tb.srcStage = rhi::PipelineStage::AllCommands;
    tb.srcAccess = rhi::AccessFlags::ShaderRead;
    tb.dstStage = rhi::PipelineStage::Transfer;
    tb.dstAccess = rhi::AccessFlags::TransferRead;
    tb.oldLayout = rhi::TextureLayout::ShaderReadOnly;
    tb.newLayout = rhi::TextureLayout::TransferSrc;
    tb.baseMipLevel = mip;
    tb.mipLevelCount = 1u;
    rhi::BarrierBatch toSrc{};
    toSrc.textureBarriers.push_back(tb);
    cmd->pipelineBarrier(toSrc);
    rhi::BufferTextureCopyRegion region{};
    region.mipLevel = mip;
    region.textureExtent = {w, h, 1u};
    cmd->copyTextureToBuffer(tex, rhi::TextureLayout::TransferSrc, rb, region);
    std::swap(tb.srcStage, tb.dstStage);
    std::swap(tb.srcAccess, tb.dstAccess);
    std::swap(tb.oldLayout, tb.newLayout);
    rhi::BarrierBatch back{};
    back.textureBarriers.push_back(tb);
    cmd->pipelineBarrier(back);
    CYVEYL_CHECK(device.submitAndWait(std::move(cmd)).isOk());

    std::vector<u8> raw(static_cast<usize>(bytes));
    CYVEYL_CHECK(device.readBuffer(rb, raw.data(), raw.size()).isOk());
    device.destroyBuffer(rb);

    std::vector<double> lum(static_cast<usize>(w) * h);
    for (usize i = 0; i < lum.size(); ++i) {
        u16 rgb[3];
        std::memcpy(rgb, raw.data() + i * 8u, sizeof(rgb));
        lum[i] = 0.2126 * halfToFloat(rgb[0]) + 0.7152 * halfToFloat(rgb[1]) +
                 0.0722 * halfToFloat(rgb[2]);
    }
    return lum;
}

struct Vec3d {
    double x, y, z;
};

// Direction of a lat-long texel centre, in the image's own frame (both maps share it)
Vec3d equirectDir(double u, double v) {
    const double phi = (u - 0.5) * 2.0 * kPi;
    const double theta = v * kPi;
    return {std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi)};
}

struct EnvTexel {
    Vec3d dir;
    double lumTimesSolidAngle;
    double solidAngle;
};

// roughness < 0: cosine-weighted irradiance / pi; otherwise the GGX prefilter with N = V
std::vector<double> referenceMap(const std::vector<EnvTexel>& env, u32 w, u32 h, double roughness) {
    std::vector<double> out(static_cast<usize>(w) * h);
    const double a = std::max(roughness * roughness, 0.001);
    const double a2 = a * a;
    for (u32 y = 0u; y < h; ++y) {
        for (u32 x = 0u; x < w; ++x) {
            const Vec3d n = equirectDir((x + 0.5) / w, (y + 0.5) / h);
            double num = 0.0;
            double den = 0.0;
            for (const EnvTexel& t : env) {
                const double nl = n.x * t.dir.x + n.y * t.dir.y + n.z * t.dir.z;
                if (nl <= 0.0) {
                    continue;
                }
                double weight = nl;
                if (roughness >= 0.0) {
                    // h = normalize(n + l): n.h = sqrt((1 + n.l) / 2)
                    const double nh2 = 0.5 * (1.0 + nl);
                    const double d = nh2 * (a2 - 1.0) + 1.0;
                    weight = nl * a2 / (d * d);
                }
                num += t.lumTimesSolidAngle * weight;
                den += t.solidAngle * weight;
            }
            out[static_cast<usize>(y) * w + x] = (roughness >= 0.0) ? num / den : num / kPi;
        }
    }
    return out;
}

struct MapError {
    double mean = 0.0;
    double max = 0.0;
    usize maxIndex = 0u;
};

MapError relativeError(const std::vector<double>& gpu, const std::vector<double>& ref) {
    MapError e{};
    for (usize i = 0; i < ref.size(); ++i) {
        const double r = std::abs(gpu[i] - ref[i]) / std::max(ref[i], 1e-3);
        e.mean += r;
        if (r > e.max) {
            e.max = r;
            e.maxIndex = i;
        }
    }
    e.mean /= static_cast<double>(ref.size());
    return e;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylIblPrefilterRegression";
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

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    CYVEYL_CHECK(renderer
                     .initialize(*device, shaderSys,
                                 {srcRoot / "shaders",
                                  std::filesystem::path(CYVEYL_SHADER_BINARY_DIR), 512u})
                     .isOk());

    {
        scene::TextureManager texMgr(*device);
        CYVEYL_CHECK(texMgr.initialize().isOk());
        scene::GpuScene scene(*device);

        // Dim sky and ground, plus a 2 x 2 texel sun 20000 times brighter, 45 degrees up
        constexpr u32 kEnvW = 512u;
        constexpr u32 kEnvH = 256u;
        scene::HdrImageData img{};
        img.width = kEnvW;
        img.height = kEnvH;
        img.rgba32f.resize(static_cast<usize>(kEnvW) * kEnvH * 4u, 1.0f);
        for (u32 y = 0u; y < kEnvH; ++y) {
            for (u32 x = 0u; x < kEnvW; ++x) {
                const bool sun = (x == 300u || x == 301u) && (y == 64u || y == 65u);
                const f32 v = sun ? 20000.0f : ((y < kEnvH / 2u) ? 1.0f : 0.25f);
                const usize o = (static_cast<usize>(y) * kEnvW + x) * 4u;
                img.rgba32f[o + 0u] = v;
                img.rgba32f[o + 1u] = v;
                img.rgba32f[o + 2u] = v;
            }
        }
        auto hdrBytes = scene::TextureManager::writeRadianceHdrToMemory(img);
        CYVEYL_CHECK(hdrBytes.hasValue());
        // The reference integrates what the loader decodes (RGBE round trip)
        auto decoded = scene::TextureManager::parseRadianceHdr(hdrBytes.value());
        CYVEYL_CHECK(decoded.hasValue());
        std::vector<EnvTexel> env(static_cast<usize>(kEnvW) * kEnvH);
        for (u32 y = 0u; y < kEnvH; ++y) {
            const double sa = (std::cos(kPi * y / kEnvH) - std::cos(kPi * (y + 1.0) / kEnvH)) *
                              (2.0 * kPi / kEnvW);
            for (u32 x = 0u; x < kEnvW; ++x) {
                const usize o = (static_cast<usize>(y) * kEnvW + x) * 4u;
                const auto& px = decoded.value().rgba32f;
                const double lum = 0.2126 * px[o] + 0.7152 * px[o + 1u] + 0.0722 * px[o + 2u];
                env[static_cast<usize>(y) * kEnvW + x] = {
                    equirectDir((x + 0.5) / kEnvW, (y + 0.5) / kEnvH), lum * sa, sa};
            }
        }

        auto envTex = texMgr.loadHdrEnvironmentFromMemory(hdrBytes.value(), "SunEnvironment");
        CYVEYL_CHECK(envTex.hasValue());
        auto iblRes = renderer.buildAndBindIblEnvironment(
            scene, texMgr.bindlessIndex(envTex.value()), texMgr.defaultPbrSamplerIndex(), 1.0f,
            0.0f);
        CYVEYL_CHECK(iblRes.hasValue() && iblRes.value().valid());
        if (iblRes && iblRes.value().valid()) {
            auto ibl = iblRes.takeValue();

            constexpr u32 kIrrW = 128u;
            constexpr u32 kIrrH = 64u;
            const auto irrGpu = readbackLuminance(*device, ibl.irradianceTex, 0u, kIrrW, kIrrH);
            const MapError irrErr =
                relativeError(irrGpu, referenceMap(env, kIrrW, kIrrH, -1.0));
            const auto irrRef = referenceMap(env, kIrrW, kIrrH, -1.0);
            std::printf("[IBL] irradiance vs reference: mean error=%.3f max error=%.3f "
                        "(texel %zu,%zu: %.3f vs %.3f)\n",
                        irrErr.mean, irrErr.max, irrErr.maxIndex % kIrrW, irrErr.maxIndex / kIrrW,
                        irrGpu[irrErr.maxIndex], irrRef[irrErr.maxIndex]);
            CYVEYL_CHECK(irrErr.mean < 0.06);
            CYVEYL_CHECK(irrErr.max < 0.30);

            // Specular mips of 5: 1 (roughness 0.25, filtered importance sampling: the sun is
            // spread over the footprint of each sample, hence the looser bounds) and 3
            // (roughness 0.75, quadrature)
            struct SpecCheck {
                u32 mip;
                double roughness;
                double maxMean;
                double maxMax;
            };
            const SpecCheck kSpecChecks[] = {{1u, 0.25, 0.15, 1.0}, {3u, 0.75, 0.06, 0.30}};
            for (const SpecCheck& c : kSpecChecks) {
                const u32 mw = 256u >> c.mip;
                const u32 mh = 128u >> c.mip;
                const auto specGpu = readbackLuminance(*device, ibl.specularTex, c.mip, mw, mh);
                const auto specRef = referenceMap(env, mw, mh, c.roughness);
                const MapError specErr = relativeError(specGpu, specRef);
                std::printf("[IBL] specular mip %u vs reference: mean error=%.3f max error=%.3f "
                            "(texel %zu,%zu: %.3f vs %.3f)\n",
                            c.mip, specErr.mean, specErr.max, specErr.maxIndex % mw,
                            specErr.maxIndex / mw, specGpu[specErr.maxIndex],
                            specRef[specErr.maxIndex]);
                CYVEYL_CHECK(specErr.mean < c.maxMean);
                CYVEYL_CHECK(specErr.max < c.maxMax);
            }

            scene.clearIblEnvironment();
            renderer.destroyIblEnvironment(ibl);
        }
        scene.clear();
        texMgr.shutdown();
    }

    renderer.shutdown();
    shaderSys.clear();
    (void)device->waitIdle();

    CYVEYL_CHECK(device->validationErrorCount() == 0ull);
    CYVEYL_CHECK(device->validationWarningCount() == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl IBL Prefilter Regression FAILED (%d failures, valErrors=%llu, "
                             "valWarnings=%llu)\n",
                     gFailures, static_cast<unsigned long long>(device->validationErrorCount()),
                     static_cast<unsigned long long>(device->validationWarningCount()));
        return 1;
    }
    std::printf("Cyveyl IBL Prefilter Regression PASSED (0 validation errors, 0 warnings)\n");
    return 0;
}
