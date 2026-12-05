// Regression tests of the frame logic of Renderer::renderFrame() / renderStereoFrame() and of the
// built-in upscaler hook:
//  A. SpatialTemporalUpscalerHook with the linear depth of PathTraceRealtime (closest-depth
//     motion-vector dilation must pick the SMALLEST distance and ignore the sky = 0).
//  B. Zero render extent: InvalidArgument before any side effect (mono and stereo).
//  C. PathTraceRealtime: wavefront 1D dispatches folded into several rows, DenoiserHook
//     resetHistory after a skipped / replaced hook, frame-end notifications of a hook replaced
//     during the frame, mono histories invalidated by a stereo frame.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace {

using namespace cyveyl;

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] FrameLogicRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

// IEEE 754 binary16 conversions (positive normal values and zero are all this test needs).
u16 floatToHalf(f32 v) {
    u32 bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    const u32 sign = (bits >> 16u) & 0x8000u;
    const i32 exponent = static_cast<i32>((bits >> 23u) & 0xFFu) - 127 + 15;
    const u32 mantissa = bits & 0x7FFFFFu;
    if (exponent <= 0) {
        return static_cast<u16>(sign); // zero or too small
    }
    if (exponent >= 31) {
        return static_cast<u16>(sign | 0x7C00u);
    }
    return static_cast<u16>(sign | (static_cast<u32>(exponent) << 10u) | (mantissa >> 13u));
}

f32 halfToFloat(u16 h) {
    const u32 exponent = (h >> 10u) & 0x1Fu;
    const u32 mantissa = h & 0x3FFu;
    f32 value = 0.0f;
    if (exponent == 0u) {
        value = std::ldexp(static_cast<f32>(mantissa), -24);
    } else if (exponent == 31u) {
        value = 3.0e38f;
    } else {
        value = std::ldexp(1.0f + static_cast<f32>(mantissa) / 1024.0f,
                           static_cast<int>(exponent) - 15);
    }
    return (h & 0x8000u) != 0u ? -value : value;
}

// ---------------------------------------------------------------------------------------------
// A. Built-in upscaler, linear depth convention
// ---------------------------------------------------------------------------------------------
//
// 64x64, render = display, no jitter, sharpening off (the output is the temporal result).
//   frame 1: flat 0.6 image, history reset           -> history = 0.6 everywhere
//   frame 2: 0.2 / 1.0 checkerboard (so the variance clipping box contains the history)
//     rows [0, 8)              : sky (linear depth 0), motion 0
//     columns [0, 32), rows 8+ : foreground at 100 cm, motion (+2, 0) UV = history off screen
//     columns [32, 64), rows 8+: background at 1000 cm, motion 0     = history blended
// With the dilation of the closest surface, the pixels on both sides of the 31|32 silhouette
// take the FOREGROUND motion (history rejected, output = current colour). Treating the linear
// depth as reversed-Z picks the background instead: its motion 0 blends the 0.6 history in.
void checkUpscalerLinearDepth(rhi::Device& device, shader::ShaderSystem& shaderSys,
                              const std::filesystem::path& shaderRoot,
                              const std::filesystem::path& spvDir) {
    renderer::SpatialTemporalUpscalerHook hook;
    const Status init = hook.initialize(device, shaderSys, shaderRoot, spvDir);
    CYVEYL_CHECK(init.isOk());
    if (!init.isOk()) {
        std::fprintf(stderr, "[FAIL] SpatialTemporalUpscalerHook: %s\n", init.message.c_str());
        return;
    }
    hook.setSharpness(0.0f);

    constexpr u32 kN = 64u;
    constexpr usize kPixels = static_cast<usize>(kN) * kN;
    constexpr u32 kSkyRows = 8u;
    constexpr u32 kSplit = 32u;
    const auto checker = [](u32 x, u32 y) { return ((x + y) & 1u) != 0u ? 1.0f : 0.2f; };

    std::vector<u16> flat(kPixels * 4u);
    std::vector<u16> pattern(kPixels * 4u);
    std::vector<u16> motion(kPixels * 2u);
    std::vector<f32> depth(kPixels);
    for (u32 y = 0u; y < kN; ++y) {
        for (u32 x = 0u; x < kN; ++x) {
            const usize i = static_cast<usize>(y) * kN + x;
            const bool sky = y < kSkyRows;
            const bool foreground = !sky && x < kSplit;
            for (usize c = 0u; c < 3u; ++c) {
                flat[i * 4u + c] = floatToHalf(0.6f);
                pattern[i * 4u + c] = floatToHalf(checker(x, y));
            }
            flat[i * 4u + 3u] = floatToHalf(1.0f);
            pattern[i * 4u + 3u] = floatToHalf(1.0f);
            motion[i * 2u + 0u] = floatToHalf(foreground ? 2.0f : 0.0f);
            motion[i * 2u + 1u] = floatToHalf(0.0f);
            depth[i] = sky ? 0.0f : (foreground ? 100.0f : 1000.0f);
        }
    }

    rhi::TextureDesc hdrDesc{};
    hdrDesc.extent = {kN, kN, 1u};
    hdrDesc.format = rhi::Format::RGBA16_FLOAT;
    hdrDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
    hdrDesc.debugName = "FrameLogic.UpscaleInput";
    rhi::TextureDesc mvDesc = hdrDesc;
    mvDesc.format = rhi::Format::RG16_FLOAT;
    mvDesc.debugName = "FrameLogic.UpscaleMotion";
    rhi::TextureDesc depthDesc = hdrDesc;
    depthDesc.format = rhi::Format::R32_FLOAT;
    depthDesc.debugName = "FrameLogic.UpscaleLinearDepth";
    rhi::TextureDesc outDesc = hdrDesc;
    outDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage |
                    rhi::TextureUsage::TransferSrc;
    outDesc.debugName = "FrameLogic.UpscaleOutput";
    rhi::BufferDesc rbDesc{};
    rbDesc.size = kPixels * 4u * sizeof(u16);
    rbDesc.usage = rhi::BufferUsage::TransferDst | rhi::BufferUsage::Storage;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.debugName = "FrameLogic.UpscaleReadback";

    auto flatTex = device.createTexture(hdrDesc);
    auto patternTex = device.createTexture(hdrDesc);
    auto mvTex = device.createTexture(mvDesc);
    auto depthTex = device.createTexture(depthDesc);
    auto outTex = device.createTexture(outDesc);
    auto readback = device.createBuffer(rbDesc);
    CYVEYL_CHECK(flatTex.isOk() && patternTex.isOk() && mvTex.isOk() && depthTex.isOk() &&
                 outTex.isOk() && readback.isOk());
    if (!flatTex || !patternTex || !mvTex || !depthTex || !outTex || !readback) {
        return;
    }

    const auto upload = [&](rhi::TextureHandle tex, const void* data, usize bytes) {
        const rhi::TextureMipUpload mip{
            0u, 0u, std::span<const u8>(static_cast<const u8*>(data), bytes)};
        return device.uploadTextureMips(tex, std::span(&mip, 1u)).isOk();
    };
    CYVEYL_CHECK(upload(flatTex.value(), flat.data(), flat.size() * sizeof(u16)));
    CYVEYL_CHECK(upload(patternTex.value(), pattern.data(), pattern.size() * sizeof(u16)));
    CYVEYL_CHECK(upload(mvTex.value(), motion.data(), motion.size() * sizeof(u16)));
    CYVEYL_CHECK(upload(depthTex.value(), depth.data(), depth.size() * sizeof(f32)));

    // Runs the hook's passes on `input` and returns the red channel of the upscaled image
    const auto runFrame = [&](rhi::TextureHandle input, bool resetHistory,
                              std::vector<f32>& outRed) -> bool {
        graph::RenderGraph rg;
        const auto gIn = rg.importTexture("Input", input, hdrDesc,
                                          rhi::TextureLayout::ShaderReadOnly,
                                          rhi::TextureLayout::ShaderReadOnly);
        const auto gMv = rg.importTexture("Motion", mvTex.value(), mvDesc,
                                          rhi::TextureLayout::ShaderReadOnly,
                                          rhi::TextureLayout::ShaderReadOnly);
        const auto gDepth = rg.importTexture("LinearDepth", depthTex.value(), depthDesc,
                                             rhi::TextureLayout::ShaderReadOnly,
                                             rhi::TextureLayout::ShaderReadOnly);
        const auto gOut = rg.importTexture("Output", outTex.value(), outDesc,
                                           rhi::TextureLayout::Undefined,
                                           rhi::TextureLayout::TransferSrc);
        const auto gReadback = rg.importBuffer("Readback", readback.value(), rbDesc);

        renderer::UpscalerInputs in{};
        in.inputHdr = gIn;
        in.motionVectors = gMv;
        in.linearDepth = gDepth;
        in.outUpscaledHdr = gOut;
        in.renderExtent = {kN, kN};
        in.displayExtent = {kN, kN};
        in.resetHistory = resetHistory;
        in.depthIsReversedZAttachment = false; // what PathTraceRealtime hands to the hook
        if (!hook.addUpscalePasses(rg, in).isOk()) {
            return false;
        }
        rg.addPass(
            "FrameLogic.UpscaleReadback", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readTransferTexture(gOut);
                b.writeBuffer(gReadback, rhi::PipelineStage::Transfer,
                              rhi::AccessFlags::TransferWrite);
                b.setSideEffect();
            },
            [gOut, gReadback](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                rhi::BufferTextureCopyRegion region{};
                region.textureExtent = {kN, kN, 1u};
                cmd.copyTextureToBuffer(ctx.texture(gOut), rhi::TextureLayout::TransferSrc,
                                        ctx.buffer(gReadback), region);
            });
        if (!rg.compile(&device).isOk()) {
            hook.onFrameDiscarded();
            return false;
        }
        auto receipt = rg.executeMultiQueue(device);
        if (!receipt) {
            std::fprintf(stderr, "[FAIL] upscaler graph: %s\n", receipt.status().message.c_str());
            hook.onFrameDiscarded();
            return false;
        }
        bool ok = receipt.value().waitAll(device).isOk();
        receipt.value().transients.release(device);
        hook.onFrameCommitted();
        std::vector<u16> raw(kPixels * 4u);
        ok = ok && device.readBuffer(readback.value(), raw.data(), rbDesc.size).isOk();
        outRed.resize(kPixels);
        for (usize i = 0u; i < kPixels; ++i) {
            outRed[i] = halfToFloat(raw[i * 4u]);
        }
        return ok;
    };

    std::vector<f32> first;
    std::vector<f32> second;
    const bool ran = runFrame(flatTex.value(), true, first) &&
                     runFrame(patternTex.value(), false, second);
    CYVEYL_CHECK(ran);
    if (ran) {
        const auto at = [&](const std::vector<f32>& img, u32 x, u32 y) {
            return img[static_cast<usize>(y) * kN + x];
        };
        constexpr f32 kTol = 0.02f;
        u32 badFirst = 0u;      // frame 1 is the flat input
        u32 badInterior = 0u;   // deep foreground: history rejected
        u32 badBackground = 0u; // deep background: history blended (premise of the test)
        u32 badSilhouette = 0u; // columns 31 and 32: foreground motion wins
        u32 badSkyEdge = 0u;    // foreground row under the sky: the sky (0) is not "closest"
        for (u32 y = 12u; y < 60u; ++y) {
            const f32 cur20 = checker(20u, y);
            const f32 cur44 = checker(44u, y);
            badFirst += std::abs(at(first, 20u, y) - 0.6f) > kTol ? 1u : 0u;
            badInterior += std::abs(at(second, 20u, y) - cur20) > kTol ? 1u : 0u;
            const f32 blended = 0.6f + (cur44 - 0.6f) * 0.10f;
            badBackground += std::abs(at(second, 44u, y) - blended) > kTol ? 1u : 0u;
            for (u32 x = kSplit - 1u; x <= kSplit; ++x) {
                badSilhouette += std::abs(at(second, x, y) - checker(x, y)) > kTol ? 1u : 0u;
            }
        }
        for (u32 x = 4u; x < 28u; ++x) {
            badSkyEdge += std::abs(at(second, x, kSkyRows) - checker(x, kSkyRows)) > kTol ? 1u : 0u;
        }
        std::printf("[INFO] upscaler linear depth: bad pixels first=%u interior=%u background=%u "
                    "silhouette=%u skyEdge=%u (silhouette sample: %.3f / %.3f, expected %.1f / "
                    "%.1f)\n",
                    badFirst, badInterior, badBackground, badSilhouette, badSkyEdge,
                    at(second, kSplit - 1u, 20u), at(second, kSplit, 20u),
                    checker(kSplit - 1u, 20u), checker(kSplit, 20u));
        CYVEYL_CHECK(badFirst == 0u);
        CYVEYL_CHECK(badInterior == 0u);
        CYVEYL_CHECK(badBackground == 0u);
        CYVEYL_CHECK(badSilhouette == 0u);
        CYVEYL_CHECK(badSkyEdge == 0u);
    }

    hook.shutdown();
    device.destroyBuffer(readback.value());
    device.destroyTexture(outTex.value());
    device.destroyTexture(depthTex.value());
    device.destroyTexture(mvTex.value());
    device.destroyTexture(patternTex.value());
    device.destroyTexture(flatTex.value());
}

// ---------------------------------------------------------------------------------------------
// Scene and hooks of parts B and C
// ---------------------------------------------------------------------------------------------

// Axis-aligned box centred on the origin, half extents in centimetres along X (forward),
// Y (right) and Z (up).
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

double computePsnr(const std::vector<u8>& a, const std::vector<u8>& b) {
    if (a.size() != b.size() || a.empty()) {
        return 0.0;
    }
    double mse = 0.0;
    const usize pxCount = a.size() / 4u;
    for (usize i = 0; i < pxCount; ++i) {
        for (usize c = 0; c < 3u; ++c) {
            const double diff =
                (static_cast<double>(a[i * 4u + c]) - static_cast<double>(b[i * 4u + c])) / 255.0;
            mse += diff * diff;
        }
    }
    mse /= static_cast<double>(pxCount * 3u);
    return (mse <= 1e-12) ? 99.0 : (10.0 * cyskalyr::log10(1.0 / mse));
}

// Denoiser hook that fills the output with a flat colour and records what the Renderer told it
class RecordingDenoiserHook final : public renderer::DenoiserHook {
public:
    u32 callCount = 0u;
    u32 commitCount = 0u;
    u32 discardCount = 0u;
    bool lastResetHistory = false;

    std::string_view name() const noexcept override {
        return "FrameLogic.RecordingDenoiser";
    }
    Status addDenoisePasses(graph::RenderGraph& rg, const renderer::DenoiserInputs& in) override {
        ++callCount;
        lastResetHistory = in.resetHistory;
        rg.addPass(
            "FrameLogic.RecordingDenoiser", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(in.noisyHdr, rhi::PipelineStage::ComputeShader);
                b.writeTexture(in.outDenoisedHdr, rhi::PipelineStage::Transfer,
                               rhi::AccessFlags::TransferWrite, rhi::TextureLayout::TransferDst);
            },
            [dst = in.outDenoisedHdr](const graph::RenderGraphContext& ctx,
                                      rhi::CommandList& cmd) {
                cmd.clearColorTexture(ctx.texture(dst), rhi::TextureLayout::TransferDst,
                                      {0.5f, 0.5f, 0.5f, 1.0f});
            });
        return Status::ok();
    }
    void onFrameCommitted() noexcept override {
        ++commitCount;
    }
    void onFrameDiscarded() noexcept override {
        ++discardCount;
    }
};

// Counts its stage invocations; optionally replaces the Renderer's denoiser hook once, from the
// last stage of the frame (after the previous hook recorded its passes).
class FrameProbeExtension final : public renderer::IRenderExtension {
public:
    u32 invocations = 0u;
    renderer::Renderer* owner = nullptr;
    renderer::DenoiserHook* swapDenoiserTo = nullptr;

    [[nodiscard]] std::string_view getName() const noexcept override {
        return "FrameLogic.FrameProbe";
    }
    [[nodiscard]] renderer::RenderStageMask getSupportedStages() const noexcept override {
        return renderer::RenderStageMask::FrameUpload | renderer::RenderStageMask::UiOverlay;
    }
    [[nodiscard]] Status recordPasses(renderer::RenderStage stage, graph::RenderGraph&,
                                      const renderer::FrameBlackboard&) override {
        ++invocations;
        if (stage == renderer::RenderStage::UiOverlay && owner != nullptr &&
            swapDenoiserTo != nullptr) {
            owner->setDenoiserHook(swapDenoiserTo);
            swapDenoiserTo = nullptr;
        }
        return Status::ok();
    }
};

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylFrameLogicRegression";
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
    const auto caps = device->capabilities();

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    // ---- A. Built-in upscaler with linear depth ------------------------------------------------
    checkUpscalerLinearDepth(*device, shaderSys, srcRoot / "shaders", spvRoot);

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcRoot / "shaders";
    rDesc.precompiledSpvDir = spvRoot;
    rDesc.shadowMapResolution = 512u;
    CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    auto floorAsset = cyprisme::cookMesh(makeBox(400.0f, 400.0f, 10.0f), cookCfg).takeValue().asset;
    auto wallAsset = cyprisme::cookMesh(makeBox(10.0f, 400.0f, 250.0f), cookCfg).takeValue().asset;
    auto boxAsset = cyprisme::cookMesh(makeBox(60.0f, 60.0f, 60.0f), cookCfg).takeValue().asset;

    scene::GpuScene gpuScene(*device);
    const auto mFloor = gpuScene.uploadAsset(floorAsset, "Floor").takeValue();
    const auto mWall = gpuScene.uploadAsset(wallAsset, "Wall").takeValue();
    const auto mBox = gpuScene.uploadAsset(boxAsset, "Box").takeValue();
    const u32 matWhite = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.76f, 0.76f, 0.76f).roughness(0.85f).build());
    const u32 matRed = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.80f, 0.14f, 0.12f).roughness(0.6f).build());
    (void)gpuScene.addInstance({mFloor, {0.0, 0.0, -200.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mWall, {300.0, 0.0, 0.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mBox, {60.0, -70.0, -130.0}, {}, {1, 1, 1}, matRed});
    (void)gpuScene.addInstance({mBox, {20.0, 90.0, -130.0}, {}, {1, 1, 1}, matWhite});
    // Point lights first: the directional light is NOT lights[0]
    for (int i = 0; i < 4; ++i) {
        scene::LightDesc l{};
        l.type = scene::LightType::Point;
        l.worldPos = {40.0, -150.0 + 100.0 * i, 120.0};
        l.color = {1.0f, 0.92f, 0.84f};
        l.intensity = 0.8f;
        l.range = 1200.0f;
        gpuScene.addLight(l);
    }
    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.5f, 0.3f, 0.8f};
    sun.color = {1.0f, 0.97f, 0.92f};
    sun.intensity = 2.0f;
    gpuScene.addLight(sun);

    constexpr u32 kW = 192u;
    constexpr u32 kH = 192u;
    const auto makeCamera = [&]() {
        scene::Camera c;
        c.setPerspective(1.04719755f, kW, kH, 10.0f);
        c.lookAt({-460.0, 0.0, 0.0}, {0.0, 0.0, -40.0});
        return c;
    };

    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    outDesc.debugName = "FrameLogic.Target";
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

    const auto readback = [&]() -> std::vector<u8> {
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmdRes.value()->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, rbBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
        std::vector<u8> out(static_cast<usize>(rbDesc.size));
        CYVEYL_CHECK(device->readBuffer(rbBuf, out.data(), rbDesc.size).isOk());
        return out;
    };

    renderer::RenderSettings base{};
    base.enableAutoExposure = false;
    base.enableBloom = false;
    base.enableTaa = false;
    base.enableShadows = false;
    base.deltaTime = 1.0f / 60.0f;

    const bool hasStereo = caps.hasMultiview && caps.maxMultiviewViewCount >= 2u;
    rhi::TextureHandle stereoTex{};
    renderer::StereoRenderTargetDesc srt{};
    if (hasStereo) {
        rhi::TextureDesc arrDesc{};
        arrDesc.extent = {kW, kH, 1u};
        arrDesc.arrayLayers = 2u;
        arrDesc.dimension = rhi::TextureDimension::Tex2D;
        arrDesc.format = rhi::Format::RGBA8_UNORM;
        arrDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
        arrDesc.debugName = "FrameLogic.StereoTarget";
        stereoTex = device->createTexture(arrDesc).takeValue();
        srt.colorTargetArray = stereoTex;
        srt.eyeExtent = {kW, kH};
        srt.format = rhi::Format::RGBA8_UNORM;
        srt.finalLayout = rhi::TextureLayout::TransferSrc;
    }
    scene::Camera leftEye = makeCamera();
    scene::Camera rightEye = makeCamera();
    leftEye.lookAt({-460.0, -3.2, 0.0}, {0.0, -3.2, -40.0});
    rightEye.lookAt({-460.0, 3.2, 0.0}, {0.0, 3.2, -40.0});

    const bool hasRayQuery = caps.hasRayQuery;
    constexpr u32 kFoldFrames = 3u;
    auto sRaw = base;
    sRaw.mode = renderer::RenderMode::PathTraceRealtime;
    sRaw.enableSvgf = false; // raw 1 spp: every mis-indexed ray shows

    // ---- C1 (first half). Reference of the folded-dispatch comparison: the first frames of a
    // fresh Renderer with the device's dispatch limit (576 groups in a single row) ---------------
    std::vector<u8> imgSingleRow;
    if (hasRayQuery) {
        scene::Camera camA = makeCamera();
        for (u32 f = 0u; f < kFoldFrames; ++f) {
            CYVEYL_CHECK(renderer.renderFrame(gpuScene, camA, rt, sRaw).isOk());
        }
        CYVEYL_CHECK(renderer.lastFrameGraphStats().effectiveMode ==
                     renderer::RenderMode::PathTraceRealtime);
        imgSingleRow = readback();
    }

    scene::Camera cam = makeCamera();

    // ---- B. Zero extent: rejected before any side effect ---------------------------------------
    {
        FrameProbeExtension probe;
        CYVEYL_CHECK(renderer.registerExtension(&probe, 0).isOk());
        auto sRaster = base;
        sRaster.mode = renderer::RenderMode::RasterPure;
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sRaster).isOk());
        const u32 invocationsBefore = probe.invocations;
        CYVEYL_CHECK(invocationsBefore == 2u);

        auto rtZero = rt;
        rtZero.extent = {0u, kH};
        Status st = renderer.renderFrame(gpuScene, cam, rtZero, sRaster);
        CYVEYL_CHECK(st.code == StatusCode::InvalidArgument);
        rtZero.extent = {kW, 0u};
        st = renderer.renderFrame(gpuScene, cam, rtZero, sRaster);
        CYVEYL_CHECK(st.code == StatusCode::InvalidArgument);
        CYVEYL_CHECK(probe.invocations == invocationsBefore);

        if (hasStereo) {
            auto srtZero = srt;
            srtZero.eyeExtent = {kW, 0u};
            st = renderer.renderStereoFrame(gpuScene, leftEye, rightEye, srtZero, sRaster);
            CYVEYL_CHECK(st.code == StatusCode::InvalidArgument);
            CYVEYL_CHECK(probe.invocations == invocationsBefore);
        }

        // The Renderer is untouched: the next frame renders normally
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, sRaster).isOk());
        CYVEYL_CHECK(probe.invocations == invocationsBefore + 2u);
        CYVEYL_CHECK(renderer.unregisterExtension(&probe));
    }

    // ---- C2..C4. DenoiserHook history, hook replaced during a frame, stereo frame --------------
    if (hasRayQuery) {
        auto sPt = base;
        sPt.mode = renderer::RenderMode::PathTraceRealtime;
        sPt.enableSvgf = true;
        auto sPtNoDenoise = sPt;
        sPtNoDenoise.enableSvgf = false;

        RecordingDenoiserHook hookA;
        RecordingDenoiserHook hookB;
        const auto frame = [&](const renderer::RenderSettings& s) {
            CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, s).isOk());
        };

        renderer.resetTemporalHistory();
        renderer.setDenoiserHook(&hookA);
        frame(sPt);
        CYVEYL_CHECK(hookA.callCount == 1u && hookA.lastResetHistory); // no history at all
        frame(sPt);
        CYVEYL_CHECK(hookA.callCount == 2u && !hookA.lastResetHistory); // consecutive frames
        CYVEYL_CHECK(hookA.commitCount == 2u);

        // C2a. The hook is skipped for one frame (denoising off): its history is one frame old
        frame(sPtNoDenoise);
        CYVEYL_CHECK(hookA.callCount == 2u);
        frame(sPt);
        CYVEYL_CHECK(hookA.callCount == 3u && hookA.lastResetHistory);
        frame(sPt);
        CYVEYL_CHECK(hookA.callCount == 4u && !hookA.lastResetHistory);

        // C2b. The hook is removed for one frame (native SVGF runs), then set again
        renderer.setDenoiserHook(nullptr);
        frame(sPt);
        renderer.setDenoiserHook(&hookA);
        frame(sPt);
        CYVEYL_CHECK(hookA.callCount == 5u && hookA.lastResetHistory);
        frame(sPt);
        CYVEYL_CHECK(hookA.callCount == 6u && !hookA.lastResetHistory);

        // C3. The hook is replaced during a frame, after it recorded its passes: the new hook
        // recorded nothing and must not be told that "its" frame was committed; its first
        // frame starts from a reset history.
        {
            FrameProbeExtension swapper;
            swapper.owner = &renderer;
            swapper.swapDenoiserTo = &hookB;
            CYVEYL_CHECK(renderer.registerExtension(&swapper, 0).isOk());
            const u32 commitsA = hookA.commitCount;
            frame(sPt);
            CYVEYL_CHECK(hookA.callCount == 7u);
            CYVEYL_CHECK(hookB.callCount == 0u);
            CYVEYL_CHECK(hookB.commitCount == 0u && hookB.discardCount == 0u);
            CYVEYL_CHECK(hookA.commitCount == commitsA); // no longer set: not called back
            CYVEYL_CHECK(renderer.unregisterExtension(&swapper));
            frame(sPt);
            CYVEYL_CHECK(hookB.callCount == 1u && hookB.lastResetHistory);
            CYVEYL_CHECK(hookB.commitCount == 1u);
            frame(sPt);
            CYVEYL_CHECK(hookB.callCount == 2u && !hookB.lastResetHistory);
        }

        // C4. A stereo frame advances the scene and the frame counter without writing any mono
        // history: the mono frame that follows must restart from scratch.
        if (hasStereo) {
            renderer::RenderSettings sStereo = base;
            const Status stSt =
                renderer.renderStereoFrame(gpuScene, leftEye, rightEye, srt, sStereo);
            CYVEYL_CHECK(stSt.isOk());
            if (!stSt.isOk()) {
                std::fprintf(stderr, "[FAIL] renderStereoFrame: %s\n", stSt.message.c_str());
            }
            frame(sPt);
            CYVEYL_CHECK(hookB.callCount == 3u && hookB.lastResetHistory);
            frame(sPt);
            CYVEYL_CHECK(hookB.callCount == 4u && !hookB.lastResetHistory);
        } else {
            std::printf("[INFO] stereo checks skipped (no multiview)\n");
        }
        renderer.setDenoiserHook(nullptr);
    } else {
        std::printf("[INFO] path-traced checks skipped (no VK_KHR_ray_query)\n");
    }

    renderer.shutdown();

    // ---- C1 (second half). Same frames with the wavefront dispatches folded into rows of 16
    // groups (576 groups -> 16 x 36): the image must be the same ---------------------------------
    if (hasRayQuery) {
        renderer::Renderer folded;
        renderer::RendererDesc foldedDesc = rDesc;
        foldedDesc.maxWavefrontDispatchGroupsX = 16u;
        CYVEYL_CHECK(folded.initialize(*device, shaderSys, foldedDesc).isOk());
        scene::Camera camB = makeCamera();
        for (u32 f = 0u; f < kFoldFrames; ++f) {
            CYVEYL_CHECK(folded.renderFrame(gpuScene, camB, rt, sRaw).isOk());
        }
        CYVEYL_CHECK(folded.lastFrameGraphStats().effectiveMode ==
                     renderer::RenderMode::PathTraceRealtime);
        const auto imgFolded = readback();
        const double psnr = computePsnr(imgSingleRow, imgFolded);
        std::printf("[INFO] wavefront dispatch 576x1 vs 16x36 groups: PSNR=%.2f dB\n", psnr);
        CYVEYL_CHECK(psnr > 45.0);
        folded.shutdown();
    }

    if (stereoTex.valid()) {
        device->destroyTexture(stereoTex);
    }
    device->destroyBuffer(rbBuf);
    device->destroyTexture(outTex);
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
        std::fprintf(stderr, "Cyveyl FrameLogicRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl FrameLogicRegression PASSED\n");
    return 0;
}
