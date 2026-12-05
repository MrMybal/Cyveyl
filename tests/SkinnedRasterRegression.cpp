// Regression test of audit finding P8: GPU-skinned meshes rendered in raster.
//   A. the raster shading uses the skinned normals (not the rest-pose attributes): after a 90 degree
//      bone rotation a skinned plane is lit like the same plane cooked already rotated
//      (RasterPure visibility resolve and RasterForward),
//   B. the motion vectors include the skeletal deformation between two evaluations, and fall back
//      to zero on the next frame when the pose is not evaluated again.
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
        std::fprintf(stderr, "[SKINNED] FAIL SkinnedRasterRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

constexpr u32 kW = 320u;
constexpr u32 kH = 240u;
constexpr f32 kFovY = 1.04719755f; // 60 degrees
constexpr f32 kHalfSize = 60.0f;   // plane half extent (cm)
constexpr f64 kPlaneDistance = 300.0;

using Image = std::vector<u8>;

// Plane of the rest pose: z = 0, normal +Z, x / y in [-kHalfSize, kHalfSize], every vertex bound to
// bone 1. `xf` transforms positions and normals (reference meshes cooked already posed);
// `transformNormals` = false keeps the rest normal (the stale shading the bug produced).
cyprisme::RawMesh makePlane(const cyskalyr::Mat4& xf, bool transformNormals, bool skinned) {
    cyprisme::RawMesh m;
    if (skinned) {
        cyprisme::SkeletonBone b0{};
        b0.name = "Root";
        b0.parentIndex = -1;
        cyprisme::SkeletonBone b1{};
        b1.name = "Plane";
        b1.parentIndex = 0;
        m.skeleton = {b0, b1};
    }
    constexpr int kCells = 6;
    const cyskalyr::Vec3 restNormal{0.0f, 0.0f, 1.0f};
    const cyskalyr::Vec3 n = transformNormals ? cyskalyr::transformVector(xf, restNormal) : restNormal;
    for (int j = 0; j <= kCells; ++j) {
        for (int i = 0; i <= kCells; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(kCells);
            const float v = static_cast<float>(j) / static_cast<float>(kCells);
            const cyskalyr::Vec3 p{-kHalfSize + 2.0f * kHalfSize * u, -kHalfSize + 2.0f * kHalfSize * v,
                                   0.0f};
            const cyskalyr::Vec3 q = cyskalyr::transformPoint(xf, p);
            m.positions.push_back({q.x, q.y, q.z});
            m.normals.push_back({n.x, n.y, n.z});
            m.uv0.push_back({u, v});
            if (skinned) {
                m.skinBoneIndices.push_back({1u, 0u, 0u, 0u});
                m.skinBoneWeights.push_back({1.0f, 0.0f, 0.0f, 0.0f});
            }
        }
    }
    const int ring = kCells + 1;
    for (int j = 0; j < kCells; ++j) {
        for (int i = 0; i < kCells; ++i) {
            const cyprisme::u32 a = static_cast<cyprisme::u32>(j * ring + i);
            const cyprisme::u32 b = a + 1u;
            const cyprisme::u32 c = a + 1u + static_cast<cyprisme::u32>(ring);
            const cyprisme::u32 d = a + static_cast<cyprisme::u32>(ring);
            // cross(b - a, c - a) = +Z in the rest pose: the front face.
            m.indices.push_back(a);
            m.indices.push_back(b);
            m.indices.push_back(c);
            m.indices.push_back(a);
            m.indices.push_back(c);
            m.indices.push_back(d);
        }
    }
    m.materials.push_back({"PlaneMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

double luma(const Image& img, u32 x, u32 y) {
    const usize i = (static_cast<usize>(y) * kW + x) * 4u;
    return 0.2126 * img[i] + 0.7152 * img[i + 1u] + 0.0722 * img[i + 2u];
}

// Mean luma of a centred window (inside the plane in every pose of the test)
double centreLuma(const Image& img) {
    double sum = 0.0;
    u32 count = 0u;
    for (u32 y = kH / 2u - 15u; y < kH / 2u + 15u; ++y) {
        for (u32 x = kW / 2u - 15u; x < kW / 2u + 15u; ++x) {
            sum += luma(img, x, y);
            ++count;
        }
    }
    return sum / static_cast<double>(count);
}

Image readback(rhi::Device& device, rhi::TextureHandle tex) {
    const u64 bytes = static_cast<u64>(kW) * kH * 4ull;
    rhi::BufferDesc bd{};
    bd.size = bytes;
    bd.usage = rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::GpuToCpu;
    bd.registerBindless = false;
    bd.debugName = "Skinned.Readback";
    auto rb = device.createBuffer(bd).takeValue();

    auto cmd = device.beginCommandList().takeValue();
    rhi::BufferTextureCopyRegion reg{};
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
        return "SkinnedMotionProbe";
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
        auto cs = ctx.shaderSystem.registerShader("Skinned.MotionProbeCS", req);
        if (!cs) return cs.status();
        auto pipe = device_->createComputePipeline({cs.value(), "Skinned.Pipeline.MotionProbe"});
        if (!pipe) return pipe.status();
        pipeline_ = pipe.value();

        rhi::BufferDesc bd{};
        bd.size = u64(kW) * kH * 2ull * sizeof(float);
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferSrc;
        bd.memory = rhi::MemoryUsage::GpuToCpu;
        bd.debugName = "Skinned.MotionReadback";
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
        const auto rgBuf = rg.importBuffer("SkinnedProbeMotionReadback", buffer_, dummy);
        rg.addPass(
            "SkinnedProbeReadMotion", rhi::QueueType::Graphics,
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

// Screen uv of a camera-relative point (camera at the world origin: world = camera-relative)
cyskalyr::Vec2 projectUv(const cyskalyr::Mat4& viewProj, const cyskalyr::Vec3& p) {
    const cyskalyr::Vec4 c = viewProj * cyskalyr::Vec4{p.x, p.y, p.z, 1.0f};
    return {(c.x / c.w) * 0.5f + 0.5f, (c.y / c.w) * 0.5f + 0.5f};
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylSkinnedRasterRegression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[SKINNED] createVulkanDevice failed: %s\n",
                     devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();

    const std::filesystem::path srcShaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
    const std::filesystem::path spvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);

    shader::ShaderSystem shaderSys(device.get());
    shaderSys.addDefaultIncludeDir(srcShaders);
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    {
        renderer::Renderer renderer;
        renderer::RendererDesc rDesc{};
        rDesc.shaderSourceRoot = srcShaders;
        rDesc.precompiledSpvDir = spvDir;
        rDesc.shadowMapResolution = 512u;
        CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());

        scene::SkeletalRefitPipeline skinRefit;
        CYVEYL_CHECK(skinRefit.initialize(*device, shaderSys, srcShaders, spvDir).isOk());

        MotionProbe probe;
        CYVEYL_CHECK(renderer.registerExtension(&probe).isOk());

        rhi::TextureDesc td{};
        td.extent = {kW, kH, 1u};
        td.format = rhi::Format::RGBA8_UNORM;
        td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
        td.debugName = "Skinned.Target";
        auto targetTex = device->createTexture(td).takeValue();

        renderer::RenderTargetDesc rt{};
        rt.colorTarget = targetTex;
        rt.extent = {kW, kH};
        rt.format = rhi::Format::RGBA8_UNORM;
        rt.finalLayout = rhi::TextureLayout::TransferSrc;

        renderer::RenderSettings plain{};
        plain.mode = renderer::RenderMode::RasterPure;
        plain.enableTaa = false;
        plain.enableBloom = false;
        plain.enableAutoExposure = false;
        plain.enableGtao = false;
        plain.enableShadows = false;
        plain.enableHizOcclusionCull = false;

        // Bone 1 turns the rest plane (normal +Z) by 90 degrees about Y so that it faces the
        // camera (normal -X); pose B also slides it 20 cm along +Y.
        const cyskalyr::Quat qTurn = cyskalyr::Quat::fromAxisAngle(
            cyskalyr::Vec3{0.0f, 1.0f, 0.0f}, -1.57079632679f);
        const cyskalyr::Mat4 poseA = cyskalyr::Mat4::fromTRS({0.0f, 0.0f, 0.0f}, qTurn, {1.0f, 1.0f, 1.0f});
        const cyskalyr::Mat4 poseB = cyskalyr::Mat4::fromTRS({0.0f, 20.0f, 0.0f}, qTurn, {1.0f, 1.0f, 1.0f});
        const cyskalyr::Vec3 turnedNormal = cyskalyr::transformVector(poseA, cyskalyr::Vec3{0.0f, 0.0f, 1.0f});
        std::printf("[SKINNED] posed normal = (%.3f, %.3f, %.3f)\n", turnedNormal.x, turnedNormal.y,
                    turnedNormal.z);
        CYVEYL_CHECK(turnedNormal.x < -0.99f); // faces the camera (which looks down +X)

        cyprisme::CookSettings rigidCook{};
        rigidCook.buildClusterDag = false;
        cyprisme::CookSettings skinCook{};
        skinCook.dynamicPositions = true;
        skinCook.buildClusterDag = false;
        auto refAsset = cyprisme::cookMesh(makePlane(poseA, true, false), rigidCook);
        auto staleAsset = cyprisme::cookMesh(makePlane(poseA, false, false), rigidCook);
        auto skinAsset = cyprisme::cookMesh(makePlane(cyskalyr::Mat4::identity(), true, true), skinCook);
        CYVEYL_CHECK(refAsset.hasValue() && staleAsset.hasValue() && skinAsset.hasValue());
        if (!refAsset || !staleAsset || !skinAsset) {
            return 1;
        }

        // The sun comes from the camera side, slightly above: a plane facing the camera is lit
        // almost head-on, the rest-pose normal (+Z) only grazingly.
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.970f, 0.0f, 0.2425f};
        sun.intensity = 3.0f;

        const cyskalyr::DVec3 planePos{kPlaneDistance, 0.0, 0.0};
        auto makeScene = [&](scene::GpuScene& s, const cyprisme::CyprismeAsset& asset,
                             const char* name) {
            const auto mesh = s.uploadAsset(asset, name).takeValue();
            const u32 mat = s.addMaterial(
                scene::MaterialBuilder{}.baseColor(0.7f, 0.7f, 0.7f).roughness(0.6f).build());
            CYVEYL_CHECK(s.addInstance({mesh, planePos, {}, {1.0f, 1.0f, 1.0f}, mat}).hasValue());
            s.addLight(sun);
            return mesh;
        };
        scene::GpuScene refScene(*device);
        scene::GpuScene staleScene(*device);
        scene::GpuScene skinScene(*device);
        (void)makeScene(refScene, refAsset.value().asset, "PosedPlane");
        (void)makeScene(staleScene, staleAsset.value().asset, "PosedPlaneRestNormals");
        const auto skinMesh = makeScene(skinScene, skinAsset.value().asset, "SkinnedPlane");
        CYVEYL_CHECK(skinRefit.registerSkinnedMesh(skinScene, skinMesh).isOk());

        scene::Camera cam;
        cam.setPerspective(kFovY, kW, kH, 10.0f);
        cam.lookAt({0.0, 0.0, 0.0}, {kPlaneDistance, 0.0, 0.0});

        auto render = [&](scene::GpuScene& s, const renderer::RenderSettings& rs) {
            CYVEYL_CHECK(renderer.renderFrame(s, cam, rt, rs).isOk());
            return readback(*device, targetTex);
        };

        const cyskalyr::Mat4 bonesA[2] = {cyskalyr::Mat4::identity(), poseA};
        const cyskalyr::Mat4 bonesB[2] = {cyskalyr::Mat4::identity(), poseB};

        // =====================================================================
        // A. Raster lighting follows the skinned normal
        // =====================================================================
        CYVEYL_CHECK(skinRefit.evaluateAndRefit(skinScene, nullptr, skinMesh, bonesA).isOk());
        const renderer::RenderMode modes[2] = {renderer::RenderMode::RasterPure,
                                               renderer::RenderMode::RasterForward};
        const char* modeNames[2] = {"RasterPure", "RasterForward"};
        for (int mi = 0; mi < 2; ++mi) {
            renderer::RenderSettings rs = plain;
            rs.mode = modes[mi];
            renderer.resetTemporalHistory();
            const double ref = centreLuma(render(refScene, rs));
            renderer.resetTemporalHistory();
            const double stale = centreLuma(render(staleScene, rs));
            renderer.resetTemporalHistory();
            const double skinned = centreLuma(render(skinScene, rs));
            std::printf("[SKINNED] A %s: centre luma posed reference=%.2f rest-normal=%.2f "
                        "skinned=%.2f\n",
                        modeNames[mi], ref, stale, skinned);
            // The test discriminates: the rest normal is lit very differently
            CYVEYL_CHECK(std::abs(ref - stale) > 30.0);
            // The skinned plane is shaded with the posed normal
            CYVEYL_CHECK(std::abs(skinned - ref) < 0.04 * ref + 3.0);
        }

        // =====================================================================
        // B. Motion vectors of the skeletal deformation
        // =====================================================================
        {
            renderer::RenderSettings rs = plain;
            const cyskalyr::Mat4 vp = cam.viewProjectionMatrix(false);
            // The plane slides parallel to the image plane at a constant depth: the motion is the
            // same at every pixel of the plane. prevUv - curUv of a point of the plane:
            const cyskalyr::Vec3 pCur{static_cast<f32>(kPlaneDistance), 20.0f, 0.0f};
            const cyskalyr::Vec3 pPrev{static_cast<f32>(kPlaneDistance), 0.0f, 0.0f};
            const cyskalyr::Vec2 uvCur = projectUv(vp, pCur);
            const cyskalyr::Vec2 uvPrev = projectUv(vp, pPrev);
            const cyskalyr::Vec2 expected{uvPrev.x - uvCur.x, uvPrev.y - uvCur.y};
            const double expectedLen = std::hypot(expected.x, expected.y);

            const u32 pixels[3][2] = {{kW / 2u, kH / 2u}, {kW / 2u - 8u, kH / 2u + 6u},
                                      {kW / 2u + 8u, kH / 2u - 6u}};

            renderer.resetTemporalHistory();
            CYVEYL_CHECK(skinRefit.evaluateAndRefit(skinScene, nullptr, skinMesh, bonesA).isOk());
            CYVEYL_CHECK(renderer.renderFrame(skinScene, cam, rt, rs).isOk());

            // Pose A -> pose B
            CYVEYL_CHECK(skinRefit.evaluateAndRefit(skinScene, nullptr, skinMesh, bonesB).isOk());
            CYVEYL_CHECK(renderer.renderFrame(skinScene, cam, rt, rs).isOk());
            CYVEYL_CHECK(probe.sawMotion);
            CYVEYL_CHECK(device->waitIdle().isOk()); // the probe buffer is read on the host
            double worstMoving = 0.0;
            double smallestMoving = 1.0;
            for (const auto& px : pixels) {
                const cyskalyr::Vec2 got = probe.motionAt(px[0], px[1]);
                worstMoving = std::max(worstMoving, static_cast<double>(std::max(
                                                        std::abs(got.x - expected.x),
                                                        std::abs(got.y - expected.y))));
                smallestMoving = std::min(smallestMoving, std::hypot(static_cast<double>(got.x),
                                                                     static_cast<double>(got.y)));
            }

            // No new evaluation: the pose did not change since the previous frame
            CYVEYL_CHECK(renderer.renderFrame(skinScene, cam, rt, rs).isOk());
            CYVEYL_CHECK(device->waitIdle().isOk());
            double largestStill = 0.0;
            for (const auto& px : pixels) {
                const cyskalyr::Vec2 got = probe.motionAt(px[0], px[1]);
                largestStill = std::max(largestStill, std::hypot(static_cast<double>(got.x),
                                                                 static_cast<double>(got.y)));
            }
            std::printf("[SKINNED] B motion: expected=(%.4f, %.4f) |%.4f| uv, moving frame: "
                        "smallest |mv|=%.4f worst error=%.5f uv, still frame: largest |mv|=%.5f uv\n",
                        expected.x, expected.y, expectedLen, smallestMoving, worstMoving,
                        largestStill);
            CYVEYL_CHECK(expectedLen > 0.02);                    // several pixels of motion
            CYVEYL_CHECK(smallestMoving > 0.5 * expectedLen);   // the deformation is in the vectors
            CYVEYL_CHECK(worstMoving < 0.1 * expectedLen + 1.5e-3);
            CYVEYL_CHECK(largestStill < 1e-3);                  // no ghost motion once still
        }

        CYVEYL_CHECK(device->waitIdle().isOk());
        CYVEYL_CHECK(renderer.unregisterExtension(&probe));
        skinRefit.shutdown();
        skinScene.clear();
        staleScene.clear();
        refScene.clear();
        device->destroyTexture(targetTex);
        renderer.shutdown();
    }
    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());

    const u64 valErr = device->validationErrorCount();
    const u64 valWarn = device->validationWarningCount();
    std::printf("[SKINNED] Vulkan Validation summary: enabled=%d errors=%llu warnings=%llu\n",
                static_cast<int>(device->validationEnabled()),
                static_cast<unsigned long long>(valErr), static_cast<unsigned long long>(valWarn));
    CYVEYL_CHECK(valErr == 0ull);
    CYVEYL_CHECK(valWarn == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl SkinnedRasterRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl SkinnedRasterRegression PASSED\n");
    return 0;
}
