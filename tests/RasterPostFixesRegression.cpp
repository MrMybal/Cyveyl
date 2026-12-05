// Regression tests of the raster / post-process fixes of the 2026-12-05 audit:
//   A. legacy stereo multiview: lights evaluated in the reference camera's frame,
//   B. auto-exposure: adaptation independent of the frame rate (RenderSettings::deltaTime),
//   C. depth of field: blur radius = half the circle of confusion,
//   D. FXAA with chromatic aberration: red and blue anti-aliased too,
//   E. Hi-Z SSR: removes exactly the IBL specular of the opaque shading (GTAO, clouds),
//   F. Hi-Z SSR: thin objects in front of the sky are reflected,
//   G. sky motion vectors under a camera rotation (RasterPure, RasterForward, Hybrid),
//   H. clustered lights: the last depth slice is open (lights beyond 200 m),
//   I. GTAO: the world radius is converted to pixels with the real field of view.
#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string_view>
#include <utility>
#include <vector>

using namespace cyveyl;

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FIXES] FAIL RasterPostFixesRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

constexpr u32 kW = 320u;
constexpr u32 kH = 240u;
constexpr f32 kFovY = 1.04719755f; // 60 degrees

using Image = std::vector<u8>;

// Axis-aligned box centred on the origin, half extents in centimetres along X (forward),
// Y (right) and Z (up). Front faces: cross(b - a, c - a) points out of the box.
cyprisme::RawMesh makeBox(float hx, float hy, float hz) {
    cyprisme::RawMesh m;
    const float v[8][3] = {
        {hx, -hy, -hz},  {hx, hy, -hz},  {hx, hy, hz},  {hx, -hy, hz},
        {-hx, -hy, -hz}, {-hx, hy, -hz}, {-hx, hy, hz}, {-hx, -hy, hz},
    };
    const int faces[6][4] = {
        {0, 1, 2, 3}, {5, 4, 7, 6}, {4, 0, 3, 7}, {1, 5, 6, 2}, {3, 2, 6, 7}, {4, 5, 1, 0},
    };
    const float normals[6][3] = {
        {1, 0, 0}, {-1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, -1},
    };
    for (int f = 0; f < 6; ++f) {
        const cyprisme::u32 base = static_cast<cyprisme::u32>(m.positions.size());
        for (int k = 0; k < 4; ++k) {
            const int vi = faces[f][k];
            m.positions.push_back({v[vi][0], v[vi][1], v[vi][2]});
            m.normals.push_back({normals[f][0], normals[f][1], normals[f][2]});
            m.uv0.push_back({(k == 1 || k == 2) ? 1.0f : 0.0f, (k >= 2) ? 1.0f : 0.0f});
        }
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 1u);
        m.indices.push_back(base + 2u);
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 2u);
        m.indices.push_back(base + 3u);
    }
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

double computePsnr(const Image& a, const Image& b) {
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
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

double luma(const Image& img, u32 x, u32 y) {
    const usize i = (static_cast<usize>(y) * kW + x) * 4u;
    return 0.2126 * img[i] + 0.7152 * img[i + 1u] + 0.0722 * img[i + 2u];
}

double meanLuma(const Image& img) {
    double sum = 0.0;
    for (u32 y = 0u; y < kH; ++y) {
        for (u32 x = 0u; x < kW; ++x) {
            sum += luma(img, x, y);
        }
    }
    return sum / static_cast<double>(kW * kH);
}

double stdDevLuma(const Image& img) {
    const double mean = meanLuma(img);
    double sumSq = 0.0;
    for (u32 y = 0u; y < kH; ++y) {
        for (u32 x = 0u; x < kW; ++x) {
            const double d = luma(img, x, y) - mean;
            sumSq += d * d;
        }
    }
    return std::sqrt(sumSq / static_cast<double>(kW * kH));
}

// Largest per-channel difference of a pixel between two images
int pixelMaxDiff(const Image& a, const Image& b, usize pixel) {
    int m = 0;
    for (usize c = 0u; c < 3u; ++c) {
        m = std::max(m, std::abs(static_cast<int>(a[pixel * 4u + c]) -
                                 static_cast<int>(b[pixel * 4u + c])));
    }
    return m;
}

double srgbToLinear(double v) {
    return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
}

Image readbackLayer(rhi::Device& device, rhi::TextureHandle tex, u32 layer = 0u) {
    const u64 bytes = static_cast<u64>(kW) * kH * 4ull;
    rhi::BufferDesc bd{};
    bd.size = bytes;
    bd.usage = rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::GpuToCpu;
    bd.registerBindless = false;
    bd.debugName = "Fixes.Readback";
    auto rb = device.createBuffer(bd).takeValue();

    auto cmd = device.beginCommandList().takeValue();
    rhi::BufferTextureCopyRegion reg{};
    reg.baseArrayLayer = layer;
    reg.layerCount = 1u;
    reg.textureExtent = {kW, kH, 1u};
    cmd->copyTextureToBuffer(tex, rhi::TextureLayout::TransferSrc, rb, reg);
    CYVEYL_CHECK(device.submitAndWait(std::move(cmd)).isOk());

    Image out(static_cast<usize>(bytes));
    CYVEYL_CHECK(device.readBuffer(rb, out.data(), bytes).isOk());
    device.destroyBuffer(rb);
    return out;
}

struct MotionProbePushGpu {
    u64 outMotionAddr = 0ull;
    u32 motionSampledIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 pad0 = 0u;
};

// Copies the frame's motion vectors into a host-visible buffer. The image is only sampled and
// storage (no transfer usage), so a small compute pass reads it (tests/shaders MotionProbe.slang).
class MotionProbe final : public renderer::IRenderExtension {
  public:
    bool sawMotion = false;

    // Motion vector (uv units) of pixel (x, y) of the last frame
    [[nodiscard]] cyskalyr::Vec2 motionAt(u32 x, u32 y) const {
        const float* px = static_cast<const float*>(device_->bufferInfo(buffer_).value().mappedData);
        const usize i = (static_cast<usize>(y) * kW + x) * 2u;
        return {px[i], px[i + 1u]};
    }

    [[nodiscard]] std::string_view getName() const noexcept override {
        return "MotionProbe";
    }
    [[nodiscard]] renderer::RenderStageMask getSupportedStages() const noexcept override {
        return renderer::RenderStageMask::DebugOverlay;
    }
    [[nodiscard]] Status onRegister(renderer::ExtensionContext& ctx) override {
        device_ = &ctx.device;
        shader::ShaderCompileRequest req{};
        req.sourcePath = std::filesystem::path(CYVEYL_SOURCE_DIR) /
                         "tests/shaders/cyveyl/tests/MotionProbe.slang";
        req.entryPoint = "csMotionProbe";
        req.stage = rhi::ShaderStage::Compute;
        req.precompiledSpirvPath = ctx.precompiledSpvDir / "MotionProbe.cs.spv";
        auto cs = ctx.shaderSystem.registerShader("Fixes.MotionProbeCS", req);
        if (!cs) return cs.status();
        auto pipe = device_->createComputePipeline({cs.value(), "Fixes.Pipeline.MotionProbe"});
        if (!pipe) return pipe.status();
        pipeline_ = pipe.value();

        rhi::BufferDesc bd{};
        bd.size = u64(kW) * kH * 2ull * sizeof(float);
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferSrc;
        bd.memory = rhi::MemoryUsage::GpuToCpu;
        bd.debugName = "Fixes.MotionReadback";
        auto buf = device_->createBuffer(bd);
        if (!buf) return buf.status();
        buffer_ = buf.value();
        return Status::ok();
    }
    void onUnregister() override {
        if (device_ != nullptr) {
            device_->destroyPipeline(pipeline_);
            device_->destroyBuffer(buffer_);
            pipeline_ = {};
            buffer_ = {};
            device_ = nullptr;
        }
    }
    [[nodiscard]] Status recordPasses(renderer::RenderStage stage, graph::RenderGraph& rg,
                                      const renderer::FrameBlackboard& bb) override {
        if (stage != renderer::RenderStage::DebugOverlay) {
            return Status::ok();
        }
        sawMotion = bb.motionVectors.valid();
        if (!sawMotion) {
            return Status::ok();
        }
        rhi::BufferDesc dummy{};
        const auto tex = bb.motionVectors;
        const auto rgBuf = rg.importBuffer("ProbeMotionReadback", buffer_, dummy);
        rg.addPass(
            "ProbeReadMotion", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(tex, rhi::PipelineStage::ComputeShader);
                b.writeBuffer(rgBuf, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.setSideEffect();
            },
            [this, tex](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                MotionProbePushGpu pc{};
                pc.outMotionAddr = device_->getBufferDeviceAddress(buffer_);
                pc.motionSampledIndex =
                    device_->textureInfo(ctx.texture(tex)).value().bindlessSampledIndex;
                pc.width = kW;
                pc.height = kH;
                cmd.bindComputePipeline(pipeline_);
                cmd.pushConstants(pc);
                cmd.dispatch((kW + 7u) / 8u, (kH + 7u) / 8u, 1u);
            });
        return Status::ok();
    }

  private:
    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle pipeline_{};
    rhi::BufferHandle buffer_{};
};

// Motion vector (prevUv - curUv) of the point at infinity seen through pixel (x, y) of the
// current camera, from the jitter-free view-projections of the two frames.
cyskalyr::Vec2 expectedSkyMotion(const cyskalyr::Mat4& prevViewProj,
                                 const cyskalyr::Mat4& curViewProj, u32 x, u32 y) {
    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kW);
    const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kH);
    const cyskalyr::Mat4 inv = cyskalyr::tryInverse(curViewProj).value();
    const cyskalyr::Vec4 far4 = inv * cyskalyr::Vec4{u * 2.0f - 1.0f, v * 2.0f - 1.0f, 1e-4f, 1.0f};
    // Direction of the pixel: a point at infinity has w = 0
    const cyskalyr::Vec4 dir{far4.x / far4.w, far4.y / far4.w, far4.z / far4.w, 0.0f};
    const cyskalyr::Vec4 cur = curViewProj * dir;
    const cyskalyr::Vec4 prev = prevViewProj * dir;
    return {(prev.x / prev.w - cur.x / cur.w) * 0.5f, (prev.y / prev.w - cur.y / cur.w) * 0.5f};
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylRasterPostFixesRegression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[FIXES] createVulkanDevice failed: %s\n",
                     devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();
    const auto& caps = device->capabilities();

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
        std::fprintf(stderr, "[FIXES] Renderer::initialize failed\n");
        return 1;
    }

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true; // part G renders in Hybrid when ray query is available
    auto cook = [&](float hx, float hy, float hz) {
        return cyprisme::cookMesh(makeBox(hx, hy, hz), cookCfg).takeValue().asset;
    };
    auto boxAsset = cook(75.0f, 75.0f, 75.0f);
    auto floorAsset = cook(600.0f, 600.0f, 10.0f);
    auto wallAsset = cook(25.0f, 800.0f, 800.0f);
    auto pillarAsset = cook(45.0f, 55.0f, 250.0f);
    auto slabAsset = cook(100.0f, 200.0f, 300.0f);
    auto poleAsset = cook(2.5f, 2.5f, 150.0f);
    auto farWallAsset = cook(100.0f, 6000.0f, 6000.0f);

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    td.debugName = "Fixes.Target";
    auto targetTex = device->createTexture(td).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = targetTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    // Raster frame without any temporal or exposure state
    renderer::RenderSettings plain{};
    plain.mode = renderer::RenderMode::RasterPure;
    plain.enableTaa = false;
    plain.enableBloom = false;
    plain.enableAutoExposure = false;
    plain.enableGtao = false;
    plain.enableShadows = false;
    plain.enableHizOcclusionCull = false;

    auto render = [&](scene::GpuScene& scene, scene::Camera& cam,
                      const renderer::RenderSettings& rs) {
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        return readbackLayer(*device, targetTex);
    };

    // =========================================================================
    // A. Legacy stereo multiview: an eye sees the same lighting as reference or as second eye
    // =========================================================================
    if (caps.hasMultiview && caps.maxMultiviewViewCount >= 2u) {
        rhi::TextureDesc arrDesc{};
        arrDesc.extent = {kW, kH, 1u};
        arrDesc.arrayLayers = 2u;
        arrDesc.dimension = rhi::TextureDimension::Tex2D;
        arrDesc.format = rhi::Format::RGBA8_UNORM;
        arrDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
        arrDesc.debugName = "Fixes.StereoOutArray";
        auto stereoTex = device->createTexture(arrDesc).takeValue();

        scene::GpuScene stereoScene(*device);
        const auto mWall = stereoScene.uploadAsset(wallAsset, "StereoWall").takeValue();
        const u32 matWall = stereoScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.80f, 0.78f, 0.74f).roughness(0.6f).build());
        CYVEYL_CHECK(stereoScene.addInstance({mWall, {425.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matWall}).hasValue());
        // Local light 70 cm in front of the wall: its pool of light is a few decimetres wide,
        // an 80 cm error on the lit position moves it clearly
        scene::LightDesc lamp{};
        lamp.type = scene::LightType::Point;
        lamp.worldPos = {330.0, 30.0, 20.0};
        lamp.color = {1.0f, 0.95f, 0.85f};
        lamp.intensity = 3.0f;
        lamp.range = 600.0f;
        stereoScene.addLight(lamp);

        renderer::StereoRenderTargetDesc srt{};
        srt.colorTargetArray = stereoTex;
        srt.eyeExtent = {kW, kH};
        srt.format = rhi::Format::RGBA8_UNORM;
        srt.finalLayout = rhi::TextureLayout::TransferSrc;
        srt.enableFoveatedVrs = false;

        const cyskalyr::DVec3 eyeP{-150.0, -40.0, 10.0};
        const cyskalyr::DVec3 eyeQ{-150.0, +40.0, 10.0};
        const cyskalyr::DVec3 target{400.0, 0.0, 0.0};
        auto renderStereo = [&](const cyskalyr::DVec3& left, const cyskalyr::DVec3& right,
                                Image& outLeft, Image& outRight) {
            scene::Camera leftEye;
            scene::Camera rightEye;
            leftEye.setPerspective(kFovY, kW, kH, 10.0f);
            rightEye.setPerspective(kFovY, kW, kH, 10.0f);
            leftEye.lookAt(left, target);
            rightEye.lookAt(right, target);
            renderer::RenderSettings stSettings{}; // RasterPure: the legacy multiview pass
            CYVEYL_CHECK(
                renderer.renderStereoFrame(stereoScene, leftEye, rightEye, srt, stSettings).isOk());
            outLeft = readbackLayer(*device, stereoTex, 0u);
            outRight = readbackLayer(*device, stereoTex, 1u);
        };

        Image pqLeft, pqRight, qpLeft, qpRight;
        renderStereo(eyeP, eyeQ, pqLeft, pqRight); // Q is the second eye
        renderStereo(eyeQ, eyeP, qpLeft, qpRight); // Q is the reference eye
        const double qPsnr = computePsnr(pqRight, qpLeft);
        const double pPsnr = computePsnr(pqLeft, qpRight);
        const double contrast = stdDevLuma(qpLeft);
        std::printf("[FIXES] A stereo light frame: eye Q second vs reference PSNR=%.2f dB | "
                    "eye P reference vs second PSNR=%.2f dB | stdDev=%.1f\n",
                    qPsnr, pPsnr, contrast);
        CYVEYL_CHECK(contrast > 8.0); // the pool of light is in the image
        CYVEYL_CHECK(qPsnr > 45.0);
        CYVEYL_CHECK(pPsnr > 45.0);

        stereoScene.clear();
        device->destroyTexture(stereoTex);
    } else {
        std::printf("[FIXES] A stereo light frame: skipped (no multiview)\n");
    }

    // =========================================================================
    // B. Auto-exposure: the same time gives the same adaptation at 60 and at 120 frames/s
    // =========================================================================
    {
        scene::GpuScene aeScene(*device);
        const auto mFloor = aeScene.uploadAsset(floorAsset, "AeFloor").takeValue();
        const auto mBox = aeScene.uploadAsset(boxAsset, "AeBox").takeValue();
        const u32 matGrey = aeScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.55f, 0.55f, 0.55f).roughness(0.7f).build());
        const u32 matRed = aeScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.85f, 0.2f, 0.15f).roughness(0.4f).build());
        CYVEYL_CHECK(aeScene.addInstance({mFloor, {350.0, 0.0, -85.0}, {}, {1.0f, 1.0f, 1.0f}, matGrey}).hasValue());
        CYVEYL_CHECK(aeScene.addInstance({mBox, {300.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matRed}).hasValue());
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.55f, 0.35f, 0.75f};
        sun.intensity = 2.4f;
        aeScene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(kFovY, kW, kH, 10.0f);
        cam.lookAt({-180.0, 0.0, 85.0}, {300.0, 0.0, -35.0});

        for (int variant = 0; variant < 2; ++variant) {
            renderer::RenderSettings rs = plain;
            rs.enableAutoExposure = true;
            rs.enableHistogramAutoExposure = (variant == 0);

            // A very long frame: the exposure reaches its target (blend = 1)
            auto settle = [&] {
                rs.exposureBias = 0.0f;
                rs.deltaTime = 100.0f;
                return render(aeScene, cam, rs);
            };
            // `frames` frames of `dt` seconds towards a target two stops brighter
            auto adapt = [&](u32 frames, f32 dt) {
                rs.exposureBias = 2.0f;
                rs.deltaTime = dt;
                Image img;
                for (u32 f = 0u; f < frames; ++f) {
                    img = render(aeScene, cam, rs);
                }
                return img;
            };

            const Image settled = settle();
            const Image at60 = adapt(2u, 1.0f / 60.0f);
            (void)settle();
            const Image at120 = adapt(4u, 1.0f / 120.0f);
            (void)settle();
            const Image frozen = adapt(1u, 0.0f);
            (void)settle();
            const Image full = adapt(1u, 100.0f);

            const double ratePsnr = computePsnr(at60, at120);
            const double frozenPsnr = computePsnr(settled, frozen);
            std::printf("[FIXES] B auto-exposure (%s): mean luma settled=%.1f, 2 frames at 60 "
                        "fps=%.1f, 4 frames at 120 fps=%.1f, target=%.1f | PSNR(60, 120)=%.2f dB "
                        "| PSNR(settled, dt=0)=%.2f dB\n",
                        variant == 0 ? "histogram" : "8x8", meanLuma(settled), meanLuma(at60),
                        meanLuma(at120), meanLuma(full), ratePsnr, frozenPsnr);
            // The adaptation is under way (neither at its start nor at its target)
            CYVEYL_CHECK(meanLuma(at60) > meanLuma(settled) + 8.0);
            CYVEYL_CHECK(meanLuma(at60) < meanLuma(full) - 8.0);
            CYVEYL_CHECK(ratePsnr > 45.0);
            CYVEYL_CHECK(frozenPsnr > 45.0); // no time elapsed: the exposure did not move
            CYVEYL_CHECK(renderer.lastFrameGraphStats().usedHistogramAutoExposure ==
                         (variant == 0));
        }
        aeScene.clear();
    }

    // =========================================================================
    // C. Depth of field: a defocused edge spreads over the radius, not the diameter
    // =========================================================================
    {
        scene::GpuScene dofScene(*device);
        const auto mSlab = dofScene.uploadAsset(slabAsset, "DofSlab").takeValue();
        const u32 matBright = dofScene.addMaterial(scene::MaterialBuilder{}
                                                       .baseColor(0.0f, 0.0f, 0.0f)
                                                       .emission(0.8f, 0.8f, 0.8f)
                                                       .roughness(0.9f)
                                                       .build());
        const u32 matDark = dofScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.0f, 0.0f, 0.0f).roughness(0.9f).build());
        // Two slabs side by side, their front faces in the plane X = 600 cm: the edge between
        // the bright and the dark one is at the centre of the image, at a single depth
        constexpr float kPlaneDepth = 600.0f;
        CYVEYL_CHECK(dofScene.addInstance({mSlab, {kPlaneDepth + 100.0, -200.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matBright}).hasValue());
        CYVEYL_CHECK(dofScene.addInstance({mSlab, {kPlaneDepth + 100.0, +200.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matDark}).hasValue());

        scene::Camera cam;
        cam.setPerspective(kFovY, kW, kH, 10.0f);
        cam.lookAt({0.0, 0.0, 0.0}, {600.0, 0.0, 0.0});

        renderer::RenderSettings rs = plain;
        rs.toneMapper = renderer::ToneMapOperator::None; // linear: the profile is measured
        const Image sharp = render(dofScene, cam, rs);
        rs.enableDepthOfField = true;
        rs.dofFocusDistance = 150.0f;
        rs.dofApertureFStop = 2.8f;
        rs.dofFocalLengthMm = 85.0f;
        rs.dofMaxBlurPixels = 40.0f; // no cap
        const Image blurred = render(dofScene, cam, rs);

        // Thin lens: diameter of the circle of confusion on a 24 mm high sensor, in pixels
        const double f = 8.5;
        const double aperture = f / 2.8;
        const double cocCm = std::abs(kPlaneDepth - 150.0) * f * aperture /
                             (kPlaneDepth * (150.0 - f));
        const double cocDiameterPx = cocCm / 2.4 * static_cast<double>(kH);
        const double radiusPx = 0.5 * cocDiameterPx;
        // The 16 taps of the gather reach from -0.765 to +0.897 radius across a vertical edge
        const double expectedWidth = (0.765 + 0.897) * radiusPx;

        const u32 row = kH / 2u;
        auto linearLuma = [&](const Image& img, u32 x) {
            return srgbToLinear(luma(img, x, row) / 255.0);
        };
        auto transitionWidth = [&](const Image& img) {
            const double bright = linearLuma(img, 60u);
            const double dark = linearLuma(img, 260u);
            const double range = bright - dark;
            u32 width = 0u;
            for (u32 x = 100u; x < 220u; ++x) {
                const double l = linearLuma(img, x);
                if (l > dark + 0.03 * range && l < bright - 0.03 * range) {
                    ++width;
                }
            }
            return width;
        };
        const u32 sharpWidth = transitionWidth(sharp);
        const u32 blurWidth = transitionWidth(blurred);
        std::printf("[FIXES] C depth of field: circle of confusion=%.2f px (radius %.2f) | edge "
                    "transition sharp=%u px, blurred=%u px (expected %.1f)\n",
                    cocDiameterPx, radiusPx, sharpWidth, blurWidth, expectedWidth);
        CYVEYL_CHECK(linearLuma(sharp, 60u) - linearLuma(sharp, 260u) > 0.4);
        CYVEYL_CHECK(sharpWidth <= 2u);
        CYVEYL_CHECK(std::abs(static_cast<double>(blurWidth) - expectedWidth) <= 3.5);
        dofScene.clear();
    }

    // =========================================================================
    // D. FXAA with chromatic aberration: the three channels are anti-aliased
    // =========================================================================
    {
        scene::GpuScene fxScene(*device);
        const auto mPillar = fxScene.uploadAsset(pillarAsset, "FxPillar").takeValue();
        const u32 matDark = fxScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.18f, 0.20f, 0.24f).roughness(0.75f).build());
        // Rotated pillars: slanted silhouettes against the sky (aliased edges)
        const cyskalyr::Quat tilt =
            cyskalyr::Quat::fromAxisAngle(cyskalyr::Vec3{1.0f, 0.0f, 0.0f}, 0.35f);
        CYVEYL_CHECK(fxScene.addInstance({mPillar, {300.0, -90.0, 0.0}, tilt, {1.0f, 1.0f, 1.0f}, matDark}).hasValue());
        CYVEYL_CHECK(fxScene.addInstance({mPillar, {320.0, +110.0, 0.0}, tilt, {1.0f, 1.0f, 1.0f}, matDark}).hasValue());
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.5f, 0.3f, 0.8f};
        sun.intensity = 3.0f;
        fxScene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(kFovY, kW, kH, 10.0f);
        cam.lookAt({-200.0, 0.0, 20.0}, {400.0, 0.0, 20.0});

        renderer::RenderSettings rs = plain;
        rs.chromaticAberration = 0.025f;
        const Image aberration = render(fxScene, cam, rs);
        rs.enableFxaa = true;
        const Image aberrationFxaa = render(fxScene, cam, rs);
        CYVEYL_CHECK(renderer.lastFrameGraphStats().usedFxaaLensFx);

        // Pixels the FXAA changed, per channel
        u32 changed[3] = {0u, 0u, 0u};
        for (usize i = 0u; i < static_cast<usize>(kW) * kH; ++i) {
            for (usize c = 0u; c < 3u; ++c) {
                if (std::abs(static_cast<int>(aberration[i * 4u + c]) -
                             static_cast<int>(aberrationFxaa[i * 4u + c])) > 2) {
                    ++changed[c];
                }
            }
        }
        std::printf("[FIXES] D FXAA after chromatic aberration: pixels changed by the FXAA "
                    "R=%u G=%u B=%u\n",
                    changed[0], changed[1], changed[2]);
        CYVEYL_CHECK(changed[1] > 40u);
        CYVEYL_CHECK(changed[0] * 2u > changed[1]);
        CYVEYL_CHECK(changed[2] * 2u > changed[1]);
        fxScene.clear();
    }

    // =========================================================================
    // E. Hi-Z SSR removes exactly the IBL specular the opaque shading added (GTAO, clouds)
    // =========================================================================
    {
        scene::GpuScene ssrScene(*device);
        const auto mFloor = ssrScene.uploadAsset(floorAsset, "MirrorFloor").takeValue();
        const auto mBox = ssrScene.uploadAsset(boxAsset, "Beacon").takeValue();
        const u32 matMirror = ssrScene.addMaterial(scene::MaterialBuilder{}
                                                       .baseColor(0.9f, 0.9f, 0.9f)
                                                       .metallic(1.0f)
                                                       .roughness(0.04f)
                                                       .build());
        // Emission only: the reflected colour depends neither on the AO nor on the sky
        const u32 matBeacon = ssrScene.addMaterial(scene::MaterialBuilder{}
                                                       .baseColor(0.0f, 0.0f, 0.0f)
                                                       .emission(0.9f, 0.35f, 0.1f)
                                                       .roughness(0.9f)
                                                       .build());
        // The box stands on the floor (top of the floor at Z = -75)
        CYVEYL_CHECK(ssrScene.addInstance({mFloor, {350.0, 0.0, -85.0}, {}, {1.0f, 1.0f, 1.0f}, matMirror}).hasValue());
        CYVEYL_CHECK(ssrScene.addInstance({mBox, {300.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matBeacon}).hasValue());

        scene::Camera cam;
        cam.setPerspective(kFovY, kW, kH, 10.0f);
        cam.lookAt({-180.0, 0.0, 85.0}, {300.0, 0.0, -35.0});

        renderer::RenderSettings sNo = plain;
        renderer::RenderSettings sSsr = plain;
        sSsr.enableSsr = true;
        sSsr.ssrIntensity = 2.0f;     // full confidence wherever a hit is found
        sSsr.ssrMaxRoughness = 1.0f;
        auto withAo = [](renderer::RenderSettings s) {
            s.enableGtao = true;
            return s;
        };
        auto withClouds = [](renderer::RenderSettings s) {
            s.enableVolumetricClouds = true;
            s.cloudCoverage = 0.9f;
            return s;
        };

        const Image noSsr = render(ssrScene, cam, sNo);
        const Image ssr = render(ssrScene, cam, sSsr);
        CYVEYL_CHECK(renderer.lastFrameGraphStats().usedSsr);
        const Image noSsrAo = render(ssrScene, cam, withAo(sNo));
        const Image ssrAo = render(ssrScene, cam, withAo(sSsr));
        const Image noSsrClouds = render(ssrScene, cam, withClouds(sNo));
        const Image ssrClouds = render(ssrScene, cam, withClouds(sSsr));

        // Mean difference of `a` and `b` over the pixels where the SSR replaced the IBL by the
        // reflection of the box and where `effectOff` / `effectOn` (no SSR) show the effect
        struct Residual {
            u32 pixels = 0u;
            double effect = 0.0;   // what the effect changes without SSR
            double residual = 0.0; // what it still changes under the reflection
        };
        auto measure = [&](const Image& effectOn, const Image& ssrEffectOn) {
            Residual r{};
            for (usize i = 0u; i < static_cast<usize>(kW) * kH; ++i) {
                const bool reflected = pixelMaxDiff(noSsr, ssr, i) > 40;
                const int effect = pixelMaxDiff(noSsr, effectOn, i);
                if (reflected && effect > 4) {
                    ++r.pixels;
                    r.effect += effect;
                    r.residual += pixelMaxDiff(ssr, ssrEffectOn, i);
                }
            }
            if (r.pixels > 0u) {
                r.effect /= r.pixels;
                r.residual /= r.pixels;
            }
            return r;
        };
        const Residual ao = measure(noSsrAo, ssrAo);
        const Residual clouds = measure(noSsrClouds, ssrClouds);
        std::printf("[FIXES] E SSR vs IBL specular: GTAO %u px, effect=%.2f residual=%.2f | "
                    "clouds %u px, effect=%.2f residual=%.2f (8-bit levels)\n",
                    ao.pixels, ao.effect, ao.residual, clouds.pixels, clouds.effect,
                    clouds.residual);
        CYVEYL_CHECK(ao.pixels > 60u);
        CYVEYL_CHECK(ao.residual < 0.1 * ao.effect);
        CYVEYL_CHECK(clouds.pixels > 60u);
        CYVEYL_CHECK(clouds.residual < 0.1 * clouds.effect);
        ssrScene.clear();
    }

    // =========================================================================
    // F. Hi-Z SSR: a thin object in front of the sky is reflected
    // =========================================================================
    {
        scene::GpuScene poleScene(*device);
        const auto mFloor = poleScene.uploadAsset(floorAsset, "MirrorFloor").takeValue();
        const auto mPole = poleScene.uploadAsset(poleAsset, "ThinPole").takeValue();
        const u32 matMirror = poleScene.addMaterial(scene::MaterialBuilder{}
                                                        .baseColor(0.9f, 0.9f, 0.9f)
                                                        .metallic(1.0f)
                                                        .roughness(0.04f)
                                                        .build());
        const u32 matPole = poleScene.addMaterial(scene::MaterialBuilder{}
                                                      .baseColor(0.0f, 0.0f, 0.0f)
                                                      .emission(4.0f, 0.2f, 0.1f)
                                                      .roughness(0.9f)
                                                      .build());
        // A 5 cm wide pole (2 to 3 pixels) standing on the floor, the sky behind it
        CYVEYL_CHECK(poleScene.addInstance({mFloor, {350.0, 0.0, -85.0}, {}, {1.0f, 1.0f, 1.0f}, matMirror}).hasValue());
        CYVEYL_CHECK(poleScene.addInstance({mPole, {300.0, 0.0, 75.0}, {}, {1.0f, 1.0f, 1.0f}, matPole}).hasValue());

        scene::Camera cam;
        cam.setPerspective(kFovY, kW, kH, 10.0f);
        cam.lookAt({-180.0, 0.0, 60.0}, {300.0, 0.0, 0.0});

        renderer::RenderSettings sSsr = plain;
        sSsr.enableSsr = true;
        sSsr.ssrIntensity = 2.0f;
        sSsr.ssrMaxRoughness = 1.0f;
        const Image noSsr = render(poleScene, cam, plain);
        const Image ssr = render(poleScene, cam, sSsr);

        // Floor pixels that turned red: the reflection of the pole
        u32 reflected = 0u;
        for (usize i = 0u; i < static_cast<usize>(kW) * kH; ++i) {
            const int dr = static_cast<int>(ssr[i * 4u]) - static_cast<int>(noSsr[i * 4u]);
            const int db = static_cast<int>(ssr[i * 4u + 2u]) - static_cast<int>(noSsr[i * 4u + 2u]);
            if (dr - db > 40) {
                ++reflected;
            }
        }
        std::printf("[FIXES] F SSR thin object: %u reflected pixels\n", reflected);
        CYVEYL_CHECK(reflected > 40u);
        poleScene.clear();
    }

    // =========================================================================
    // G. Sky motion vectors when the camera turns
    // =========================================================================
    {
        scene::GpuScene mvScene(*device);
        const auto mBox = mvScene.uploadAsset(boxAsset, "MvBox").takeValue();
        const u32 matRed = mvScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.85f, 0.2f, 0.15f).roughness(0.4f).build());
        CYVEYL_CHECK(mvScene.addInstance({mBox, {400.0, 0.0, -150.0}, {}, {1.0f, 1.0f, 1.0f}, matRed}).hasValue());
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.55f, 0.35f, 0.75f};
        sun.intensity = 2.4f;
        mvScene.addLight(sun);

        MotionProbe probe;
        CYVEYL_CHECK(renderer.registerExtension(&probe).isOk());

        const cyskalyr::DVec3 eye{0.0, 0.0, 0.0};
        const cyskalyr::DVec3 targetA{500.0, 0.0, 60.0};
        const cyskalyr::DVec3 targetB{500.0, 40.0, 85.0}; // yaw and pitch
        scene::Camera refA;
        scene::Camera refB;
        refA.setPerspective(kFovY, kW, kH, 10.0f);
        refB.setPerspective(kFovY, kW, kH, 10.0f);
        refA.lookAt(eye, targetA);
        refB.lookAt(eye, targetB);
        const cyskalyr::Mat4 vpA = refA.viewProjectionMatrix(false);
        const cyskalyr::Mat4 vpB = refB.viewProjectionMatrix(false);

        struct ModeCase {
            renderer::RenderMode mode;
            const char* name;
        };
        const ModeCase modes[3] = {{renderer::RenderMode::RasterPure, "RasterPure"},
                                   {renderer::RenderMode::RasterForward, "RasterForward"},
                                   {renderer::RenderMode::Hybrid, "Hybrid"}};
        const u32 skyPixels[3][2] = {{40u, 30u}, {160u, 60u}, {280u, 100u}};
        for (const ModeCase& mc : modes) {
            if (mc.mode == renderer::RenderMode::Hybrid && !caps.hasRayQuery) {
                std::printf("[FIXES] G sky motion %s: skipped (no ray query)\n", mc.name);
                continue;
            }
            renderer::RenderSettings rs = plain;
            rs.mode = mc.mode;
            scene::Camera cam;
            cam.setPerspective(kFovY, kW, kH, 10.0f);
            cam.lookAt(eye, targetA);
            renderer.resetTemporalHistory();
            CYVEYL_CHECK(renderer.renderFrame(mvScene, cam, rt, rs).isOk());
            cam.lookAt(eye, targetB);
            CYVEYL_CHECK(renderer.renderFrame(mvScene, cam, rt, rs).isOk());
            CYVEYL_CHECK(renderer.lastFrameGraphStats().effectiveMode == mc.mode);
            CYVEYL_CHECK(probe.sawMotion);
            CYVEYL_CHECK(device->waitIdle().isOk()); // the probe buffer is read on the host

            double worst = 0.0;
            double smallest = 1.0;
            for (const auto& px : skyPixels) {
                const cyskalyr::Vec2 expected = expectedSkyMotion(vpA, vpB, px[0], px[1]);
                const cyskalyr::Vec2 got = probe.motionAt(px[0], px[1]);
                worst = std::max(worst, static_cast<double>(std::max(
                                            std::abs(got.x - expected.x), std::abs(got.y - expected.y))));
                smallest = std::min(smallest, static_cast<double>(std::hypot(expected.x, expected.y)));
            }
            std::printf("[FIXES] G sky motion %s: smallest expected |mv|=%.4f uv, worst error=%.5f uv\n",
                        mc.name, smallest, worst);
            CYVEYL_CHECK(smallest > 0.02); // several pixels of motion
            CYVEYL_CHECK(worst < 1.5e-3);  // under half a pixel
        }

        CYVEYL_CHECK(device->waitIdle().isOk());
        CYVEYL_CHECK(renderer.unregisterExtension(&probe));
        mvScene.clear();
    }

    // =========================================================================
    // H. Clustered lights: a light beyond the last depth slice (200 m) still lights
    // =========================================================================
    {
        scene::GpuScene farScene(*device);
        const auto mWall = farScene.uploadAsset(farWallAsset, "FarWall").takeValue();
        const u32 matWall = farScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.8f, 0.8f, 0.8f).roughness(0.8f).build());
        // Front face of the wall 260 m away; the light 20 m in front of it, its whole range
        // (35 m) beyond the 200 m where the logarithmic slices end
        CYVEYL_CHECK(farScene.addInstance({mWall, {26100.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matWall}).hasValue());
        scene::LightDesc lamp{};
        lamp.type = scene::LightType::Point;
        lamp.worldPos = {24000.0, 0.0, 0.0};
        lamp.color = {1.0f, 0.9f, 0.7f};
        lamp.intensity = 6000.0f;
        lamp.range = 3500.0f;

        scene::Camera cam;
        cam.setPerspective(kFovY, kW, kH, 10.0f);
        cam.lookAt({0.0, 0.0, 0.0}, {1000.0, 0.0, 0.0});

        renderer::RenderSettings rs = plain;
        rs.enableClusteredLights = false;
        const Image unlit = render(farScene, cam, rs);
        farScene.addLight(lamp);
        const Image fullLoop = render(farScene, cam, rs);
        rs.enableClusteredLights = true;
        const Image clustered = render(farScene, cam, rs);
        CYVEYL_CHECK(renderer.lastFrameGraphStats().usedClusteredLights);

        const double lightPsnr = computePsnr(unlit, fullLoop);
        const double clusterPsnr = computePsnr(fullLoop, clustered);
        std::printf("[FIXES] H clustered far light: light vs none PSNR=%.2f dB | clustered vs "
                    "full loop PSNR=%.2f dB\n",
                    lightPsnr, clusterPsnr);
        CYVEYL_CHECK(lightPsnr < 30.0); // the light is clearly visible on the far wall
        CYVEYL_CHECK(clusterPsnr > 50.0);
        farScene.clear();
    }

    // =========================================================================
    // I. GTAO: the 120 cm world radius reaches as far at 30 degrees as at any field of view
    // =========================================================================
    {
        scene::GpuScene aoScene(*device);
        const auto mWall = aoScene.uploadAsset(farWallAsset, "AoWall").takeValue();
        const auto mBox = aoScene.uploadAsset(boxAsset, "AoStep").takeValue();
        const u32 matGrey = aoScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.8f, 0.8f, 0.8f).roughness(0.9f).build());
        // A wall facing the camera 23 m away and a 150 x 150 cm step standing 37.5 cm out of it
        constexpr double kWallDepth = 2300.0;
        CYVEYL_CHECK(aoScene.addInstance({mWall, {kWallDepth + 100.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matGrey}).hasValue());
        CYVEYL_CHECK(aoScene.addInstance({mBox, {kWallDepth - 18.75, 0.0, 0.0}, {}, {0.25f, 1.0f, 1.0f}, matGrey}).hasValue());

        constexpr f32 kNarrowFovY = 0.52359878f; // 30 degrees
        scene::Camera cam;
        cam.setPerspective(kNarrowFovY, kW, kH, 10.0f);
        cam.lookAt({0.0, 0.0, 0.0}, {1000.0, 0.0, 0.0});

        renderer::RenderSettings rs = plain;
        rs.toneMapper = renderer::ToneMapOperator::None; // linear: ratios are measured
        const Image aoOff = render(aoScene, cam, rs);
        rs.enableGtao = true;
        const Image aoOn = render(aoScene, cam, rs);

        // One pixel of the wall is 2300 * tan(15 deg) / 120 = 5.14 cm: the edges of the step are
        // 14.6 pixels from the centre column. 120 cm are 23.4 pixels here (steps of 7.8); the
        // old constant 0.4 * height (right at 103 degrees only) gave 5 pixels = 26 cm.
        const double cmPerPixel = kWallDepth * std::tan(0.5 * kNarrowFovY) / (0.5 * kH);
        auto bandRatio = [&](u32 firstOffset, u32 lastOffset) {
            double on = 0.0;
            double off = 0.0;
            for (u32 y = kH / 2u - 9u; y < kH / 2u + 9u; ++y) {
                for (u32 o = firstOffset; o <= lastOffset; ++o) {
                    for (const u32 x : {kW / 2u + o, kW / 2u - 1u - o}) {
                        on += srgbToLinear(luma(aoOn, x, y) / 255.0);
                        off += srgbToLinear(luma(aoOff, x, y) / 255.0);
                    }
                }
            }
            return std::pair<double, double>{on / off, off / (18.0 * 2.0 * (lastOffset - firstOffset + 1u))};
        };
        // Wall 30 to 41 cm from the step: beyond the old reach, well inside the radius
        const auto nearBand = bandRatio(20u, 22u);
        // Wall 138 to 149 cm from the step: beyond the radius
        const auto farBand = bandRatio(41u, 43u);
        std::printf("[FIXES] I GTAO radius at 30 degrees (%.2f cm per pixel): AO on / off = %.3f "
                    "at 30-41 cm of the step, %.3f at 138-149 cm (wall luma %.3f)\n",
                    cmPerPixel, nearBand.first, farBand.first, nearBand.second);
        CYVEYL_CHECK(nearBand.second > 0.05); // the ambient light is measurable in 8 bits
        CYVEYL_CHECK(nearBand.first < 0.98);
        CYVEYL_CHECK(farBand.first > 0.995);
        aoScene.clear();
    }

    device->destroyTexture(targetTex);
    renderer.shutdown();
    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());

    const u64 valErrors = device->validationErrorCount();
    const u64 valWarns = device->validationWarningCount();
    CYVEYL_CHECK(valErrors == 0ull);
    CYVEYL_CHECK(valWarns == 0ull);
    std::printf("[FIXES] Validation errors=%llu warnings=%llu -> %s\n",
                static_cast<unsigned long long>(valErrors),
                static_cast<unsigned long long>(valWarns), gFailures == 0 ? "PASSED" : "FAILED");
    return gFailures == 0 ? 0 : 1;
}
