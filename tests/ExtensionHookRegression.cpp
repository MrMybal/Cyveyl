#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace cyveyl;

namespace {

// Vertical wall quad in the YZ plane facing -X (towards a camera looking down +X): half width
// along Y (right), half height along Z (up), in centimetres; u runs along +Y, v along +Z.
cyprisme::RawMesh makeWallQuad(float halfW, float halfH) {
    cyprisme::RawMesh m;
    m.positions = {
        {0.0f, -halfW, -halfH},
        {0.0f, halfW, -halfH},
        {0.0f, halfW, halfH},
        {0.0f, -halfW, halfH},
    };
    m.normals = {
        {-1.0f, 0.0f, 0.0f},
        {-1.0f, 0.0f, 0.0f},
        {-1.0f, 0.0f, 0.0f},
        {-1.0f, 0.0f, 0.0f},
    };
    m.uv0 = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    m.indices = {0u, 2u, 1u, 0u, 3u, 2u};
    m.materials.push_back({"WallMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

double computePsnr(const std::vector<u8>& a, const std::vector<u8>& b) {
    if (a.size() != b.size() || a.empty()) {
        return 0.0;
    }
    double mse = 0.0;
    const usize pixelCount = a.size() / 4u;
    for (usize i = 0u; i < pixelCount; ++i) {
        for (usize c = 0u; c < 3u; ++c) {
            const double d =
                static_cast<double>(a[i * 4u + c]) - static_cast<double>(b[i * 4u + c]);
            mse += d * d;
        }
    }
    mse /= static_cast<double>(pixelCount * 3u);
    if (mse < 1e-9) {
        return 99.0;
    }
    return 10.0 * cyskalyr::log10((255.0 * 255.0) / mse);
}

std::vector<u8> readbackTarget(rhi::Device& device, rhi::TextureHandle tex, u32 w, u32 h) {
    const u64 bytes = static_cast<u64>(w) * h * 4ull;
    rhi::BufferDesc rbDesc{};
    rbDesc.size = bytes;
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.registerBindless = false;
    rbDesc.debugName = "ExtHookTest.Readback";
    auto rb = device.createBuffer(rbDesc).takeValue();

    auto cmd = device.beginCommandList().takeValue();
    rhi::BufferTextureCopyRegion reg{};
    reg.textureExtent = {w, h, 1u};
    cmd->copyTextureToBuffer(tex, rhi::TextureLayout::TransferSrc, rb, reg);
    (void)device.submitAndWait(std::move(cmd));

    std::vector<u8> out(static_cast<usize>(bytes));
    (void)device.readBuffer(rb, out.data(), bytes);
    device.destroyBuffer(rb);
    return out;
}

struct ExtSimPushGpu {
    u64 cameraAddr = 0ull;
    u64 outParticleAddr = 0ull;
    f32 targetPosAndSize[4]{200.0f, 0.0f, 0.0f, 80.0f}; // camera-relative centre, half size (cm)
    f32 colorAndAlpha[4]{0.15f, 4.5f, 0.35f, 0.85f};
    f32 deltaTime = 1.0f / 60.0f;
    u32 frameIndex = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

struct ExtQuadPushGpu {
    u64 cameraAddr = 0ull;
    u64 particleAddr = 0ull;
};

// Minimal probe extension used to validate deterministic per-stage priority ordering & lifecycle
class OrderProbeExtension final : public renderer::IRenderExtension {
public:
    OrderProbeExtension(std::string name, std::vector<std::string>& log)
        : name_(std::move(name)), log_(log) {}

    [[nodiscard]] std::string_view getName() const noexcept override {
        return name_;
    }
    [[nodiscard]] renderer::RenderStageMask getSupportedStages() const noexcept override {
        return renderer::RenderStageMask::FrameUpload | renderer::RenderStageMask::UiOverlay;
    }
    [[nodiscard]] Status onRegister(renderer::ExtensionContext&) override {
        registered_ = true;
        return Status::ok();
    }
    void onUnregister() override {
        unregistered_ = true;
    }
    [[nodiscard]] Status recordPasses(renderer::RenderStage stage, graph::RenderGraph&,
                                      const renderer::FrameBlackboard&) override {
        log_.push_back(name_ + ":" + std::to_string(static_cast<u32>(stage)));
        return Status::ok();
    }

    bool registered_ = false;
    bool unregistered_ = false;

private:
    std::string name_;
    std::vector<std::string>& log_;
};

// Extension whose lifecycle callbacks re-enter the registry: onRegister() registers another
// extension, onUnregister() unregisters another one (outside of a frame, so nothing is deferred).
class ReentrantExtension final : public renderer::IRenderExtension {
public:
    explicit ReentrantExtension(std::string name) : name_(std::move(name)) {}

    [[nodiscard]] std::string_view getName() const noexcept override {
        return name_;
    }
    [[nodiscard]] renderer::RenderStageMask getSupportedStages() const noexcept override {
        return renderer::RenderStageMask::FrameUpload;
    }
    [[nodiscard]] Status onRegister(renderer::ExtensionContext&) override {
        ++registerCount;
        if (failRegister) {
            return Status::error(StatusCode::AllocationFailed, "ReentrantExtension: asked to fail");
        }
        if (owner != nullptr && registerInOnRegister != nullptr) {
            return owner->registerExtension(registerInOnRegister, 0);
        }
        return Status::ok();
    }
    void onUnregister() override {
        ++unregisterCount;
        if (owner != nullptr && unregisterInOnUnregister != nullptr) {
            (void)owner->unregisterExtension(unregisterInOnUnregister);
        }
    }
    [[nodiscard]] Status recordPasses(renderer::RenderStage, graph::RenderGraph&,
                                      const renderer::FrameBlackboard&) override {
        return Status::ok();
    }

    bool failRegister = false;
    renderer::Renderer* owner = nullptr;
    renderer::IRenderExtension* registerInOnRegister = nullptr;
    renderer::IRenderExtension* unregisterInOnUnregister = nullptr;
    u32 registerCount = 0u;
    u32 unregisterCount = 0u;

private:
    std::string name_;
};

// Records whether FrameBlackboard::tlasHandle is valid at PreRayTrace (previous frame's TLAS) and
// at TransparentAndVolumetric (this frame's TLAS).
class TlasProbeExtension final : public renderer::IRenderExtension {
public:
    [[nodiscard]] std::string_view getName() const noexcept override {
        return "TlasProbeExtension";
    }
    [[nodiscard]] renderer::RenderStageMask getSupportedStages() const noexcept override {
        return renderer::RenderStageMask::PreRayTrace |
               renderer::RenderStageMask::TransparentAndVolumetric;
    }
    [[nodiscard]] Status recordPasses(renderer::RenderStage stage, graph::RenderGraph&,
                                      const renderer::FrameBlackboard& bb) override {
        const bool valid = bb.tlasHandle.valid() && bb.tlasBindlessIndex != kInvalidBindlessIndex;
        if (stage == renderer::RenderStage::PreRayTrace) {
            preRayTraceTlas = valid;
        } else {
            lateTlas = valid;
        }
        return Status::ok();
    }

    bool preRayTraceTlas = false;
    bool lateTlas = false;
};

// Minimal external VFX-style extension injecting:
//  - PreCullCompute (Compute): updates GPU particle state reading GpuCameraData via BDA
//  - TransparentAndVolumetric (Graphics): renders depth-tested alpha-blended quad into hdrColorTarget
class TestVfxExtension final : public renderer::IRenderExtension {
public:
    // Camera-relative centre and half size of the particle quad, in centimetres.
    // The shader expands the quad in the YZ plane: it faces this test's camera (looking down +X).
    cyskalyr::Vec3 particleCamRelPos{220.0f, 0.0f, 0.0f};
    f32 particleHalfSize = 125.0f;
    bool sawValidPreCullBlackboard = false;
    bool sawValidTransparentBlackboard = false;
    bool sawValidHybridTlas = false;

    [[nodiscard]] std::string_view getName() const noexcept override {
        return "TestVfxExtension";
    }
    [[nodiscard]] renderer::RenderStageMask getSupportedStages() const noexcept override {
        return renderer::RenderStageMask::PreCullCompute |
               renderer::RenderStageMask::TransparentAndVolumetric;
    }

    [[nodiscard]] Status onRegister(renderer::ExtensionContext& ctx) override {
        device_ = &ctx.device;

        auto loadStage = [&](std::string key, std::string entry, rhi::ShaderStage stage,
                             std::string spv) -> Result<rhi::ShaderHandle> {
            shader::ShaderCompileRequest req{};
            req.sourcePath = std::filesystem::path(CYVEYL_SOURCE_DIR) /
                             "tests/shaders/cyveyl/tests/ExtensionHookTest.slang";
            req.entryPoint = std::move(entry);
            req.stage = stage;
            req.precompiledSpirvPath = ctx.precompiledSpvDir / spv;
            return ctx.shaderSystem.registerShader(std::move(key), req);
        };

        auto cs = loadStage("ExtTest.SimCS", "csExtParticleSim", rhi::ShaderStage::Compute,
                            "ExtHookSim.cs.spv");
        auto vs = loadStage("ExtTest.QuadVS", "vsExtParticleQuad", rhi::ShaderStage::Vertex,
                            "ExtHookQuad.vs.spv");
        auto fs = loadStage("ExtTest.QuadFS", "fsExtParticleQuad", rhi::ShaderStage::Fragment,
                            "ExtHookQuad.fs.spv");
        if (!cs) return cs.status();
        if (!vs) return vs.status();
        if (!fs) return fs.status();

        auto simPipe = device_->createComputePipeline({cs.value(), "ExtTest.Pipeline.Sim"});
        if (!simPipe) {
            return simPipe.status();
        }
        simPipeline_ = simPipe.value();

        rhi::GraphicsPipelineDesc gfx{};
        gfx.vertexShader = vs.value();
        gfx.fragmentShader = fs.value();
        gfx.colorFormats = {rhi::Format::RGBA16_FLOAT};
        gfx.depthFormat = rhi::Format::D32_FLOAT;
        gfx.cullMode = rhi::CullMode::None;
        gfx.depthTestEnable = true;
        gfx.depthWriteEnable = false;
        gfx.depthCompareOp = rhi::CompareOp::GreaterOrEqual; // Reversed-Z
        gfx.blendMode = rhi::BlendMode::AlphaBlend;
        gfx.debugName = "ExtTest.Pipeline.Quad";
        auto quadPipe = device_->createGraphicsPipeline(gfx);
        if (!quadPipe) {
            return quadPipe.status();
        }
        quadPipeline_ = quadPipe.value();

        rhi::BufferDesc bd{};
        bd.size = 64ull;
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress;
        bd.memory = rhi::MemoryUsage::GpuOnly;
        bd.debugName = "ExtTest.ParticleState";
        auto bufRes = device_->createBuffer(bd);
        if (!bufRes) {
            return bufRes.status();
        }
        particleBuf_ = bufRes.value();
        return Status::ok();
    }

    void onUnregister() override {
        if (device_ != nullptr) {
            device_->destroyPipeline(simPipeline_);
            device_->destroyPipeline(quadPipeline_);
            device_->destroyBuffer(particleBuf_);
            simPipeline_ = {};
            quadPipeline_ = {};
            particleBuf_ = {};
            device_ = nullptr;
        }
    }

    [[nodiscard]] Status recordPasses(renderer::RenderStage stage, graph::RenderGraph& rg,
                                      const renderer::FrameBlackboard& bb) override {
        if (stage == renderer::RenderStage::PreCullCompute) {
            sawValidPreCullBlackboard =
                (bb.device != nullptr) && (bb.bindlessHeap != nullptr) &&
                (bb.shaderSystem != nullptr) && (bb.cameraUniforms.gpuCameraBufferAddr != 0ull) &&
                bb.hiZPyramid.valid() && (bb.cameraUniforms.deltaTime > 0.0f);

            rhi::BufferDesc dummy{};
            rgParticleBuf_ = rg.importBuffer("ExtTest_ParticleBuf", particleBuf_, dummy);

            const u64 camAddr = bb.cameraUniforms.gpuCameraBufferAddr;
            const f32 dt = bb.cameraUniforms.deltaTime;
            const u32 frameIdx = bb.cameraUniforms.frameIndex;
            const cyskalyr::Vec3 pos = particleCamRelPos;
            const f32 halfSz = particleHalfSize;

            rg.addPass(
                "ExtTest_PreCullParticleSim", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.writeBuffer(rgParticleBuf_, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                },
                [this, camAddr, dt, frameIdx, pos, halfSz](const graph::RenderGraphContext&,
                                                           rhi::CommandList& cmd) {
                    ExtSimPushGpu pc{};
                    pc.cameraAddr = camAddr;
                    pc.outParticleAddr = device_->getBufferDeviceAddress(particleBuf_);
                    pc.targetPosAndSize[0] = pos.x;
                    pc.targetPosAndSize[1] = pos.y;
                    pc.targetPosAndSize[2] = pos.z;
                    pc.targetPosAndSize[3] = halfSz;
                    pc.colorAndAlpha[0] = 0.10f;
                    pc.colorAndAlpha[1] = 4.20f;
                    pc.colorAndAlpha[2] = 0.25f;
                    pc.colorAndAlpha[3] = 0.85f;
                    pc.deltaTime = dt;
                    pc.frameIndex = frameIdx;
                    cmd.bindComputePipeline(simPipeline_);
                    cmd.pushConstants(pc);
                    cmd.dispatch(1u, 1u, 1u);
                });
            return Status::ok();
        }

        if (stage == renderer::RenderStage::TransparentAndVolumetric) {
            sawValidTransparentBlackboard = bb.depthBuffer.valid() && bb.hdrColorTarget.valid() &&
                                            bb.motionVectors.valid() && rgParticleBuf_.valid();
            if (bb.activeMode == renderer::RenderMode::Hybrid && bb.tlasHandle.valid() &&
                bb.tlasBindlessIndex != kInvalidBindlessIndex) {
                sawValidHybridTlas = true;
            }
            if (!bb.depthBuffer.valid() || !bb.hdrColorTarget.valid()) {
                return Status::ok();
            }

            const u64 camAddr = bb.cameraUniforms.gpuCameraBufferAddr;
            const Extent2D vp = bb.renderExtent;
            const auto depthH = bb.depthBuffer;
            const auto hdrH = bb.hdrColorTarget;

            rg.addPass(
                "ExtTest_TransparentParticleQuad", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgParticleBuf_, rhi::PipelineStage::VertexShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readTexture(depthH,
                                  rhi::PipelineStage::EarlyFragmentTests |
                                      rhi::PipelineStage::LateFragmentTests,
                                  rhi::AccessFlags::DepthStencilRead,
                                  rhi::TextureLayout::DepthStencilReadOnly);
                    b.readWriteColorAttachment(hdrH);
                },
                [this, camAddr, vp, depthH, hdrH](const graph::RenderGraphContext& ctx,
                                                  rhi::CommandList& cmd) {
                    rhi::RenderingAttachment colAtt{};
                    colAtt.texture = ctx.texture(hdrH);
                    colAtt.layout = rhi::TextureLayout::ColorAttachment;
                    colAtt.loadOp = rhi::LoadOp::Load;
                    colAtt.storeOp = rhi::StoreOp::Store;

                    rhi::RenderingAttachment depAtt{};
                    depAtt.texture = ctx.texture(depthH);
                    depAtt.layout = rhi::TextureLayout::DepthStencilReadOnly;
                    depAtt.loadOp = rhi::LoadOp::Load;
                    depAtt.storeOp = rhi::StoreOp::Store;

                    rhi::RenderingInfo ri{};
                    ri.renderArea = {{0, 0}, vp};
                    ri.colorAttachments = {colAtt};
                    ri.hasDepthAttachment = true;
                    ri.depthAttachment = depAtt;

                    cmd.beginRendering(ri);
                    cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(vp.width),
                                             static_cast<f32>(vp.height), 0.0f, 1.0f});
                    cmd.setScissor(Rect2D{{0, 0}, vp});
                    cmd.bindGraphicsPipeline(quadPipeline_);
                    ExtQuadPushGpu pc{};
                    pc.cameraAddr = camAddr;
                    pc.particleAddr = device_->getBufferDeviceAddress(particleBuf_);
                    cmd.pushConstants(pc);
                    cmd.draw(6u, 1u, 0u, 0u);
                    cmd.endRendering();
                });
        }
        return Status::ok();
    }

private:
    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle simPipeline_{};
    rhi::PipelineHandle quadPipeline_{};
    rhi::BufferHandle particleBuf_{};
    graph::RgBufferHandle rgParticleBuf_{};
};

} // namespace

int main() {
    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylExtensionHookRegression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[ExtHook] createVulkanDevice failed: %s\n",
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

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcShaders;
    rDesc.precompiledSpvDir = spvDir;
    rDesc.shadowMapResolution = 512u;
    if (!renderer.initialize(*device, shaderSys, rDesc).isOk()) {
        std::fprintf(stderr, "[ExtHook] Renderer::initialize failed\n");
        return 1;
    }

    constexpr u32 kW = 320u;
    constexpr u32 kH = 240u;

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc |
               rhi::TextureUsage::ColorAttachment;
    td.debugName = "ExtHookTest.Target";
    auto targetTex = device->createTexture(td).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = targetTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    auto wallAsset = cyprisme::cookMesh(makeWallQuad(300.0f, 300.0f), cookCfg).takeValue().asset;

    scene::GpuScene scene(*device);
    const auto wallMesh = scene.uploadAsset(wallAsset, "OpaqueWall").takeValue();
    const u32 matWall = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.20f, 0.22f, 0.26f).roughness(0.8f).build());
    (void)scene.addInstance({wallMesh, {400.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matWall});

    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.6f, 0.4f, 0.7f};
    sun.color = {1.0f, 1.0f, 1.0f};
    sun.intensity = 2.5f;
    scene.addLight(sun);

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-100.0, 0.0, 0.0}, {400.0, 0.0, 0.0});

    renderer::RenderSettings settings{};
    settings.mode = renderer::RenderMode::RasterPure;
    settings.enableTaa = false;
    settings.enableBloom = false;
    settings.enableAutoExposure = false;
    settings.enableGtao = false;
    settings.enableShadows = false;
    settings.enableHizOcclusionCull = false;
    settings.deltaTime = 1.0f / 60.0f;

    bool ok = true;

    // 1. Baseline frame with NO extension registered
    if (!renderer.renderFrame(scene, cam, rt, settings).isOk()) {
        std::fprintf(stderr, "[ExtHook] Baseline renderFrame failed\n");
        return 1;
    }
    const auto baselineImg = readbackTarget(*device, targetTex, kW, kH);

    // 2. Register priority-ordered probe extensions + TestVfxExtension
    std::vector<std::string> orderLog;
    OrderProbeExtension probeLate("LateExt", orderLog);
    OrderProbeExtension probeEarly("EarlyExt", orderLog);
    TestVfxExtension vfxExt;

    if (!renderer.registerExtension(&probeLate, 20).isOk() ||
        !renderer.registerExtension(&probeEarly, -10).isOk() ||
        !renderer.registerExtension(&vfxExt, 0).isOk()) {
        std::fprintf(stderr, "[ExtHook] registerExtension failed\n");
        return 1;
    }
    if (renderer.extensionCount() != 3u || !probeEarly.registered_ || !probeLate.registered_) {
        std::fprintf(stderr, "[ExtHook] Extension lifecycle / count mismatch\n");
        ok = false;
    }

    // 3. Render with particle quad IN FRONT of opaque wall (cam at x=-100 cm -> x_camRel=+300 is
    // world x=+200 cm)
    vfxExt.particleCamRelPos = {300.0f, 0.0f, 0.0f};
    if (!renderer.renderFrame(scene, cam, rt, settings).isOk()) {
        std::fprintf(stderr, "[ExtHook] Extension front renderFrame failed\n");
        return 1;
    }
    const auto frontImg = readbackTarget(*device, targetTex, kW, kH);
    const u32 extInvocations = renderer.lastFrameGraphStats().extensionStageInvocations;

    // Check deterministic per-stage priority ordering: EarlyExt (-10) before LateExt (+20)
    const bool orderCorrect =
        (orderLog.size() == 4u) && (orderLog[0] == "EarlyExt:0") && (orderLog[1] == "LateExt:0") &&
        (orderLog[2] == "EarlyExt:6") && (orderLog[3] == "LateExt:6");

    // 4. Render with particle quad BEHIND opaque wall (wall at camRel x=+500 cm, quad at camRel
    // x=+650 cm)
    vfxExt.particleCamRelPos = {650.0f, 0.0f, 0.0f};
    if (!renderer.renderFrame(scene, cam, rt, settings).isOk()) {
        std::fprintf(stderr, "[ExtHook] Extension occluded renderFrame failed\n");
        return 1;
    }
    const auto occludedImg = readbackTarget(*device, targetTex, kW, kH);

    // 5. Verify Hybrid mode exposes valid TLAS handle & bindless index to external extensions
    if (device->capabilities().hasRayQuery) {
        renderer::RenderSettings hybSettings = settings;
        hybSettings.mode = renderer::RenderMode::Hybrid;
        vfxExt.particleCamRelPos = {300.0f, 0.0f, 0.0f};
        if (!renderer.renderFrame(scene, cam, rt, hybSettings).isOk()) {
            std::fprintf(stderr, "[ExtHook] Hybrid extension renderFrame failed\n");
            ok = false;
        }
        if (!vfxExt.sawValidHybridTlas) {
            std::fprintf(stderr, "[ExtHook] FAIL: Hybrid FrameBlackboard missing valid TLAS\n");
            ok = false;
        }

        // 5b. A raster frame (no DDGI) does not synchronize RtScene: extensions must not receive
        // the TLAS left by the Hybrid frame, except at PreRayTrace of the frame that follows it
        // (documented as "previous frame's TLAS").
        TlasProbeExtension tlasProbe;
        if (!renderer.registerExtension(&tlasProbe, 0).isOk()) {
            std::fprintf(stderr, "[ExtHook] registerExtension(TlasProbe) failed\n");
            return 1;
        }
        bool tlasOk = renderer.renderFrame(scene, cam, rt, hybSettings).isOk();
        tlasOk = tlasOk && tlasProbe.preRayTraceTlas && tlasProbe.lateTlas;
        tlasOk = tlasOk && renderer.renderFrame(scene, cam, rt, settings).isOk();
        const bool rasterPre1 = tlasProbe.preRayTraceTlas; // the Hybrid frame's TLAS: valid
        const bool rasterLate1 = tlasProbe.lateTlas;       // no TLAS for this raster frame
        tlasOk = tlasOk && renderer.renderFrame(scene, cam, rt, settings).isOk();
        const bool rasterPre2 = tlasProbe.preRayTraceTlas; // previous frame had no TLAS
        const bool rasterLate2 = tlasProbe.lateTlas;
        if (!tlasOk || !rasterPre1 || rasterLate1 || rasterPre2 || rasterLate2) {
            std::fprintf(stderr,
                         "[ExtHook] FAIL: stale TLAS exposed to extensions (frames ok=%d, raster "
                         "frame 1 pre=%d late=%d, raster frame 2 pre=%d late=%d)\n",
                         static_cast<int>(tlasOk), static_cast<int>(rasterPre1),
                         static_cast<int>(rasterLate1), static_cast<int>(rasterPre2),
                         static_cast<int>(rasterLate2));
            ok = false;
        }
        if (!renderer.unregisterExtension(&tlasProbe)) {
            std::fprintf(stderr, "[ExtHook] FAIL: unregisterExtension(TlasProbe)\n");
            ok = false;
        }
    }

    const double psnrFrontVsBase = computePsnr(baselineImg, frontImg);
    const double psnrOccludedVsBase = computePsnr(baselineImg, occludedImg);
    const usize centerIdx = (static_cast<usize>(kH / 2u) * kW + (kW / 2u)) * 4u;
    const int baseCenterG = static_cast<int>(baselineImg[centerIdx + 1u]);
    const int frontCenterG = static_cast<int>(frontImg[centerIdx + 1u]);

    std::printf("[ExtHook] Stage invocations = %u | PriorityOrder=%s\n", extInvocations,
                orderCorrect ? "OK" : "FAIL");
    std::printf("[ExtHook] Blackboard checks: PreCull=%d Transparent=%d HybridTLAS=%d\n",
                static_cast<int>(vfxExt.sawValidPreCullBlackboard),
                static_cast<int>(vfxExt.sawValidTransparentBlackboard),
                static_cast<int>(vfxExt.sawValidHybridTlas));
    std::printf("[ExtHook] Front Quad vs Baseline PSNR    = %.2f dB (center G: %d -> %d)\n",
                psnrFrontVsBase, baseCenterG, frontCenterG);
    std::printf("[ExtHook] Occluded Quad vs Baseline PSNR = %.2f dB\n", psnrOccludedVsBase);

    if (!orderCorrect || extInvocations < 6u) {
        std::fprintf(stderr, "[ExtHook] FAIL: Extension stage priority/dispatch check failed\n");
        ok = false;
    }
    if (!vfxExt.sawValidPreCullBlackboard || !vfxExt.sawValidTransparentBlackboard) {
        std::fprintf(stderr, "[ExtHook] FAIL: FrameBlackboard handles missing\n");
        ok = false;
    }
    if (psnrFrontVsBase > 24.0 || frontCenterG < baseCenterG + 40) {
        std::fprintf(stderr, "[ExtHook] FAIL: TransparentAndVolumetric quad did not render into HDR\n");
        ok = false;
    }
    if (psnrOccludedVsBase < 60.0) {
        std::fprintf(stderr, "[ExtHook] FAIL: Depth test against FrameBlackboard::depthBuffer leaked\n");
        ok = false;
    }

    // 6. Verify clean unregister lifecycle
    const bool unregOk = renderer.unregisterExtension(&probeEarly) &&
                         renderer.unregisterExtension(&probeLate) &&
                         renderer.unregisterExtension(&vfxExt);
    if (!unregOk || !probeEarly.unregistered_ || !probeLate.unregistered_ ||
        renderer.extensionCount() != 0u) {
        std::fprintf(stderr, "[ExtHook] FAIL: unregisterExtension lifecycle mismatch\n");
        ok = false;
    }

    // 7. Re-entrancy outside a frame: onUnregister() unregisters an extension stored BEFORE it
    // (the registry shifts under the caller). The parent and the sub-extension must both be
    // gone, each notified once, and the unrelated extension must be untouched.
    {
        ReentrantExtension sub("ReentrantSub");
        ReentrantExtension parent("ReentrantParent");
        ReentrantExtension other("ReentrantOther");
        parent.owner = &renderer;
        parent.unregisterInOnUnregister = &sub;
        const bool regOk = renderer.registerExtension(&sub, 0).isOk() &&
                           renderer.registerExtension(&parent, 0).isOk() &&
                           renderer.registerExtension(&other, 0).isOk();
        const bool removed = renderer.unregisterExtension(&parent);
        const bool otherKept = renderer.extensionCount() == 1u && other.unregisterCount == 0u;
        const bool parentGone = !renderer.unregisterExtension(&parent);
        const bool subGone = !renderer.unregisterExtension(&sub);
        const bool otherRemoved = renderer.unregisterExtension(&other);
        if (!regOk || !removed || !otherKept || !parentGone || !subGone || !otherRemoved ||
            parent.unregisterCount != 1u || sub.unregisterCount != 1u ||
            other.unregisterCount != 1u || renderer.extensionCount() != 0u) {
            std::fprintf(stderr,
                         "[ExtHook] FAIL: re-entrant unregisterExtension (removed=%d otherKept=%d "
                         "parentGone=%d subGone=%d otherRemoved=%d, onUnregister parent=%u sub=%u "
                         "other=%u)\n",
                         static_cast<int>(removed), static_cast<int>(otherKept),
                         static_cast<int>(parentGone), static_cast<int>(subGone),
                         static_cast<int>(otherRemoved), parent.unregisterCount,
                         sub.unregisterCount, other.unregisterCount);
            ok = false;
        }
    }

    device->destroyTexture(targetTex);

    // 8. Same re-entrancy from Renderer::shutdown(): the sub-extension unregistered by its
    // parent's onUnregister() is notified exactly once.
    {
        ReentrantExtension shutParent("ShutdownParent");
        ReentrantExtension shutSub("ShutdownSub");
        shutParent.owner = &renderer;
        shutParent.unregisterInOnUnregister = &shutSub;
        const bool regOk = renderer.registerExtension(&shutParent, 0).isOk() &&
                           renderer.registerExtension(&shutSub, 0).isOk();
        renderer.shutdown();
        if (!regOk || shutParent.unregisterCount != 1u || shutSub.unregisterCount != 1u) {
            std::fprintf(stderr,
                         "[ExtHook] FAIL: re-entrant shutdown (onUnregister parent=%u sub=%u)\n",
                         shutParent.unregisterCount, shutSub.unregisterCount);
            ok = false;
        }
        // Extensions stay registered across shutdown(): remove the parent before it dies
        (void)renderer.unregisterExtension(&shutParent);
        if (renderer.extensionCount() != 0u) {
            std::fprintf(stderr, "[ExtHook] FAIL: extensions left after shutdown\n");
            ok = false;
        }
    }

    // 9. An extension registered BEFORE initialize() whose onRegister() registers another one
    // (the registry grows while initialize() walks it): both are registered once and both are
    // notified once by shutdown().
    {
        ReentrantExtension initChild("InitChild");
        ReentrantExtension initParent("InitParent");
        renderer::Renderer fresh;
        initParent.owner = &fresh;
        initParent.registerInOnRegister = &initChild;
        const bool preOk = fresh.registerExtension(&initParent, 0).isOk();
        const bool initOk = fresh.initialize(*device, shaderSys, rDesc).isOk();
        const bool registeredOnce = initParent.registerCount == 1u &&
                                    initChild.registerCount == 1u && fresh.extensionCount() == 2u;
        fresh.shutdown();
        if (!preOk || !initOk || !registeredOnce || initParent.unregisterCount != 1u ||
            initChild.unregisterCount != 1u) {
            std::fprintf(stderr,
                         "[ExtHook] FAIL: onRegister() re-entrancy in initialize() (init=%d, "
                         "onRegister parent=%u child=%u, onUnregister parent=%u child=%u)\n",
                         static_cast<int>(initOk), initParent.registerCount,
                         initChild.registerCount, initParent.unregisterCount,
                         initChild.unregisterCount);
            ok = false;
        }
        (void)fresh.unregisterExtension(&initParent);
        (void)fresh.unregisterExtension(&initChild);
    }

    // 10. An onRegister() that fails may have made resources: onUnregister() releases them, once,
    // whether the extension comes before or after initialize().
    {
        ReentrantExtension late("FailsAfterInit");
        ReentrantExtension early("FailsInInit");
        late.failRegister = true;
        early.failRegister = true;
        renderer::Renderer fresh;
        const bool initOk = fresh.initialize(*device, shaderSys, rDesc).isOk();
        const bool lateRefused = !fresh.registerExtension(&late, 0).isOk();
        const u32 lateCount = late.unregisterCount;
        const bool lateGone = fresh.extensionCount() == 0u;
        fresh.shutdown();
        const bool earlyKept = fresh.registerExtension(&early, 0).isOk();
        const bool initRefused = !fresh.initialize(*device, shaderSys, rDesc).isOk();
        const u32 earlyCount = early.unregisterCount;
        (void)fresh.unregisterExtension(&early);
        if (!initOk || !lateRefused || !lateGone || !earlyKept || !initRefused ||
            lateCount != 1u || late.unregisterCount != 1u || earlyCount != 1u ||
            early.unregisterCount != 1u) {
            std::fprintf(stderr,
                         "[ExtHook] FAIL: onRegister() that fails (onUnregister after init=%u, in "
                         "init=%u, in the end %u and %u)\n",
                         lateCount, earlyCount, late.unregisterCount, early.unregisterCount);
            ok = false;
        }
    }

    scene.clear();
    shaderSys.clear();
    (void)device->waitIdle();

    const u64 valErrors = device->validationErrorCount();
    const u64 valWarns = device->validationWarningCount();
    std::printf("[ExtHook] Validation errors=%llu warnings=%llu -> %s\n",
                static_cast<unsigned long long>(valErrors),
                static_cast<unsigned long long>(valWarns),
                (ok && valErrors == 0ull && valWarns == 0ull) ? "PASSED" : "FAILED");

    return (ok && valErrors == 0ull && valWarns == 0ull) ? 0 : 1;
}
