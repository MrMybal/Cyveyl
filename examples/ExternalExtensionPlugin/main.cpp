#include <cyveyl/Cyveyl.h>

#include <cyprisme/cook/Cooker.h>

#include <cstdio>
#include <filesystem>

using namespace cyveyl;

namespace {

// Axis-aligned cube of half extent h centred on the origin (centimetres, +X forward, +Y right,
// +Z up).
cyprisme::RawMesh makeCube(float h) {
    cyprisme::RawMesh m;
    // Each face: outward normal n and in-plane axes (u, v) with cross(u, v) == n, so the corners
    // c - u - v, c + u - v, c + u + v, c - u + v keep cross(b - a, c - a) pointing outward.
    struct Face {
        cyskalyr::Vec3 n, u, v;
    };
    const Face faces[6] = {
        {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},   // front (+X)
        {{-1, 0, 0}, {0, -1, 0}, {0, 0, 1}}, // back (-X)
        {{0, 1, 0}, {-1, 0, 0}, {0, 0, 1}},  // right (+Y)
        {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}},  // left (-Y)
        {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}},   // top (+Z)
        {{0, 0, -1}, {0, 1, 0}, {1, 0, 0}},  // bottom (-Z)
    };
    const float su[4] = {-1.0f, 1.0f, 1.0f, -1.0f};
    const float sv[4] = {-1.0f, -1.0f, 1.0f, 1.0f};
    for (const Face& f : faces) {
        const u32 b = static_cast<u32>(m.positions.size());
        for (int k = 0; k < 4; ++k) {
            m.positions.push_back((f.n + f.u * su[k] + f.v * sv[k]) * h);
            m.normals.push_back(f.n);
            m.uv0.push_back({su[k] * 0.5f + 0.5f, sv[k] * 0.5f + 0.5f});
        }
        m.indices.push_back(b + 0u);
        m.indices.push_back(b + 1u);
        m.indices.push_back(b + 2u);
        m.indices.push_back(b + 0u);
        m.indices.push_back(b + 2u);
        m.indices.push_back(b + 3u);
    }
    m.materials.push_back({"CubeMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<u32>(m.indices.size())});
    return m;
}

struct ExternalHudPushGpu {
    u64 cameraAddr = 0ull;
    u32 ldrTargetStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 borderThickness = 6u;
};

class ExternalHudExtension final : public renderer::IRenderExtension {
public:
    [[nodiscard]] std::string_view getName() const noexcept override {
        return "ExternalHudOverlayPlugin";
    }
    [[nodiscard]] renderer::RenderStageMask getSupportedStages() const noexcept override {
        return renderer::RenderStageMask::UiOverlay;
    }
    [[nodiscard]] Status onRegister(renderer::ExtensionContext& ctx) override {
        device_ = &ctx.device;
        shader::ShaderCompileRequest req{};
        req.sourcePath =
            std::filesystem::path(EXTERNAL_PLUGIN_SOURCE_DIR) / "shaders/ExternalOverlay.slang";
        req.entryPoint = "csExternalHudOverlay";
        req.stage = rhi::ShaderStage::Compute;
        req.precompiledSpirvPath =
            std::filesystem::path(EXTERNAL_PLUGIN_SPV_DIR) / "ExternalOverlay.cs.spv";
        auto sh = ctx.shaderSystem.registerShader("ExternalPlugin.HudCS", req);
        if (!sh) return sh.status();
        auto pipe = device_->createComputePipeline({sh.value(), "ExternalPlugin.Pipeline.Hud"});
        if (!pipe) return pipe.status();
        pipeline_ = pipe.value();
        return Status::ok();
    }
    void onUnregister() override {
        if (device_ != nullptr) {
            device_->destroyPipeline(pipeline_);
            pipeline_ = {};
            device_ = nullptr;
        }
    }
    [[nodiscard]] Status recordPasses(renderer::RenderStage stage, graph::RenderGraph& rg,
                                      const renderer::FrameBlackboard& bb) override {
        if (stage != renderer::RenderStage::UiOverlay || !bb.ldrOutputTarget.valid()) {
            return Status::ok();
        }
        const auto ldrH = bb.ldrOutputTarget;
        const Extent2D ext = bb.displayExtent;
        const u64 camAddr = bb.cameraUniforms.gpuCameraBufferAddr;
        rg.addPass(
            "ExternalPlugin_HudBorder", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) { b.writeStorageTexture(ldrH); },
            [this, ldrH, ext, camAddr](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                ExternalHudPushGpu pc{};
                pc.cameraAddr = camAddr;
                pc.ldrTargetStorageIndex =
                    device_->textureInfo(ctx.texture(ldrH)).value().bindlessStorageIndex;
                pc.width = ext.width;
                pc.height = ext.height;
                pc.borderThickness = 6u;
                cmd.bindComputePipeline(pipeline_);
                cmd.pushConstants(pc);
                cmd.dispatch((ext.width + 7u) / 8u, (ext.height + 7u) / 8u, 1u);
            });
        return Status::ok();
    }

private:
    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle pipeline_{};
};

} // namespace

int main() {
    std::printf("[ExternalConsumer] Consuming Cyveyl v%s via find_package(Cyveyl CONFIG REQUIRED)\n",
                cyveyl::versionString());

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylExternalExtensionConsumer";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (!devRes) {
        std::fprintf(stderr, "[ExternalConsumer] Device error: %s\n",
                     devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path cyveylShaders(CYVEYL_SHADERS_DIR);
    shaderSys.addDefaultIncludeDir(cyveylShaders);
    shaderSys.addDefaultIncludeDir(cyveylShaders / "cyveyl/common");
    shaderSys.addDefaultIncludeDir(cyveylShaders / "cyveyl/material");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = cyveylShaders;
#ifdef CYVEYL_SPIRV_DIR
    rDesc.precompiledSpvDir = std::filesystem::path(CYVEYL_SPIRV_DIR);
#endif
    rDesc.shadowMapResolution = 512u;
    if (const Status initSt = renderer.initialize(*device, shaderSys, rDesc); !initSt.isOk()) {
        std::fprintf(stderr, "[ExternalConsumer] Renderer init failed: %s\n",
                     initSt.message.c_str());
        return 1;
    }

    ExternalHudExtension ext;
    if (!renderer.registerExtension(&ext, 0).isOk()) {
        std::fprintf(stderr, "[ExternalConsumer] registerExtension failed\n");
        return 1;
    }

    constexpr u32 kW = 320u;
    constexpr u32 kH = 180u;
    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto targetTex = device->createTexture(td).takeValue();

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    auto cubeAsset = cyprisme::cookMesh(makeCube(85.0f), cookCfg).takeValue().asset;

    scene::GpuScene scene(*device);
    const auto mesh = scene.uploadAsset(cubeAsset, "ExternalCube").takeValue();
    const u32 mat = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.20f, 0.55f, 0.92f).roughness(0.30f).build());
    (void)scene.addInstance({mesh, {300.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, mat});

    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.55f, 0.4f, 0.75f};
    sun.color = {1.0f, 0.98f, 0.95f};
    sun.intensity = 3.2f;
    scene.addLight(sun);

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-120.0, 140.0, 90.0}, {300.0, 0.0, 0.0});

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = targetTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    renderer::RenderSettings settings{};
    settings.mode = renderer::RenderMode::RasterPure;
    settings.enableTaa = false;
    if (!renderer.renderFrame(scene, cam, rt, settings).isOk()) {
        std::fprintf(stderr, "[ExternalConsumer] RasterPure renderFrame failed\n");
        return 1;
    }

    const auto outDir = std::filesystem::temp_directory_path() / "cyveyl_v100_external_consumer";
    const auto bmpPath = outDir / "external_consumer_raster.bmp";
    const auto ppmPath = outDir / "external_consumer_raster.ppm";
    if (!renderer
             .captureLdrTextureToFile(targetTex, {kW, kH}, rhi::TextureLayout::TransferSrc, bmpPath)
             .isOk() ||
        !renderer
             .captureLdrTextureToFile(targetTex, {kW, kH}, rhi::TextureLayout::TransferSrc, ppmPath)
             .isOk()) {
        std::fprintf(stderr, "[ExternalConsumer] LDR frame capture (.bmp/.ppm) failed\n");
        return 1;
    }

    bool hdrOk = true;
    const auto hdrPath = outDir / "external_consumer_pathtrace.hdr";
    if (device->capabilities().hasRayQuery) {
        renderer::RenderSettings ptSettings{};
        ptSettings.mode = renderer::RenderMode::PathTraceOffline;
        if (!renderer.renderFrame(scene, cam, rt, ptSettings).isOk() ||
            !renderer.capturePathTraceHdrToFile(hdrPath).isOk()) {
            std::fprintf(stderr, "[ExternalConsumer] PathTrace HDR capture (.hdr) failed\n");
            hdrOk = false;
        }
    }

    const auto bmpSize = std::filesystem::file_size(bmpPath);
    const auto ppmSize = std::filesystem::file_size(ppmPath);
    const auto hdrSize =
        (device->capabilities().hasRayQuery && hdrOk) ? std::filesystem::file_size(hdrPath) : 0ull;

    renderer.unregisterExtension(&ext);
    device->destroyTexture(targetTex);
    renderer.shutdown();
    scene.clear();
    shaderSys.clear();
    (void)device->waitIdle();

    const u64 errs = device->validationErrorCount();
    const u64 warns = device->validationWarningCount();
    std::printf("[ExternalConsumer] Captured BMP=%llu B, PPM=%llu B, HDR=%llu B | "
                "validation errors=%llu warnings=%llu -> %s\n",
                static_cast<unsigned long long>(bmpSize), static_cast<unsigned long long>(ppmSize),
                static_cast<unsigned long long>(hdrSize), static_cast<unsigned long long>(errs),
                static_cast<unsigned long long>(warns),
                (hdrOk && bmpSize > 54 && ppmSize > 16 && errs == 0ull && warns == 0ull)
                    ? "PASSED"
                    : "FAILED");
    return (hdrOk && bmpSize > 54 && ppmSize > 16 && errs == 0ull && warns == 0ull) ? 0 : 1;
}
