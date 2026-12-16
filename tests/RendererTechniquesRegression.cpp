// The pipelines of the ray-traced techniques are created when a frame first asks for them, or by
// Renderer::prepareTechniques(), never by Renderer::initialize(): a game that only rasterizes
// does not wait for the path tracers, ReSTIR or the hardware ray-tracing pipeline to compile.
//   * initialize() creates none of them; a raster frame neither;
//   * a Hybrid frame creates Hybrid only, and gives the image of a renderer that prepared every
//     technique beforehand;
//   * ReSTIR PT asked for creates ReSTIR PT, not the ReSTIR DI + GI passes, and the reverse;
//   * PathTraceOffline creates the tracer it prefers;
//   * prepareTechniques() creates what it is given, ahead of the frame.
// The times printed are those of this machine with the validation layer.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <vector>

using namespace cyveyl;
using renderer::RendererTechnique;

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] RendererTechniquesRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

constexpr u32 kW = 256u;
constexpr u32 kH = 160u;

cyprisme::RawMesh makeBox(float h) {
    cyprisme::RawMesh m;
    struct Face {
        cyskalyr::Vec3 n;
        cyskalyr::Vec3 p[4];
    };
    const Face faces[6] = {
        {{-1, 0, 0}, {{-h, -h, -h}, {-h, h, -h}, {-h, h, h}, {-h, -h, h}}},
        {{1, 0, 0}, {{h, h, -h}, {h, -h, -h}, {h, -h, h}, {h, h, h}}},
        {{0, 1, 0}, {{-h, h, -h}, {h, h, -h}, {h, h, h}, {-h, h, h}}},
        {{0, -1, 0}, {{h, -h, -h}, {-h, -h, -h}, {-h, -h, h}, {h, -h, h}}},
        {{0, 0, 1}, {{-h, -h, h}, {-h, h, h}, {h, h, h}, {h, -h, h}}},
        {{0, 0, -1}, {{h, -h, -h}, {h, h, -h}, {-h, h, -h}, {-h, -h, -h}}},
    };
    for (const auto& f : faces) {
        const u32 base = static_cast<u32>(m.positions.size());
        const cyskalyr::Vec2 uvs[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int i = 0; i < 4; ++i) {
            m.positions.push_back(f.p[i]);
            m.normals.push_back(f.n);
            m.uv0.push_back(uvs[i]);
        }
        for (u32 idx : {0u, 2u, 1u, 0u, 3u, 2u}) {
            m.indices.push_back(base + idx);
        }
    }
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<u32>(m.indices.size())});
    return m;
}

double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool has(RendererTechnique set, RendererTechnique t) {
    return (set & t) == t;
}

} // namespace

int main() {
    rhi::DeviceDesc devDesc{};
    devDesc.headless = true;
    devDesc.applicationName = "CyveylRendererTechniquesRegression";
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[Techniques] createVulkanDevice failed: %s\n",
                     devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();
    const auto& caps = device->capabilities();

    const std::filesystem::path srcShaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
    shader::ShaderSystem shaderSys(device.get());
    shaderSys.addDefaultIncludeDir(srcShaders);
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcShaders;
    rDesc.precompiledSpvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
    rDesc.shadowMapResolution = 512u;

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    td.debugName = "Techniques.Color";
    auto target = device->createTexture(td).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = target;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    renderer::RenderSettings rs{};
    rs.mode = renderer::RenderMode::RasterPure;
    rs.enableTaa = false;
    rs.enableBloom = false;
    rs.enableAutoExposure = false;
    rs.enableGtao = false;
    rs.enableShadows = false;
    rs.enableHizOcclusionCull = false;

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-200.0, 0.0, 0.0}, {400.0, 0.0, 0.0});

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    const auto boxAsset = cyprisme::cookMesh(makeBox(40.0f), cookCfg).takeValue().asset;
    scene::GpuScene gpu(*device);
    const auto mesh = gpu.uploadAsset(boxAsset, "Techniques.Box").takeValue();
    const u32 mat = gpu.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.85f, 0.55f, 0.25f).roughness(0.6f).build());
    (void)gpu.addInstance({mesh, {300.0, -80.0, 0.0}, {}, {1, 1, 1}, mat});
    (void)gpu.addInstance({mesh, {300.0, 80.0, 0.0}, {}, {1, 1, 1}, mat});
    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.4f, 0.3f, 0.85f};
    sun.intensity = 3.0f;
    gpu.addLight(sun);

    auto shoot = [&](renderer::Renderer& r, const renderer::RenderSettings& settings) {
        std::vector<u8> pixels;
        CYVEYL_CHECK(r.renderFrame(gpu, cam, rt, settings).isOk());
        CYVEYL_CHECK(r.captureLdrTexture(target, {kW, kH}, rhi::TextureLayout::TransferSrc, pixels,
                                         rhi::TextureLayout::TransferSrc)
                         .isOk());
        return pixels;
    };

    const bool rayQuery = caps.hasRayQuery;
    std::vector<u8> hybridLazy;
    {
        renderer::Renderer renderer;
        auto t0 = std::chrono::steady_clock::now();
        CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());
        const double initMs = msSince(t0);
        CYVEYL_CHECK(renderer.preparedTechniques() == RendererTechnique::None);

        t0 = std::chrono::steady_clock::now();
        (void)shoot(renderer, rs);
        const double rasterMs = msSince(t0);
        CYVEYL_CHECK(renderer.preparedTechniques() == RendererTechnique::None);
        CYVEYL_CHECK(renderer.lastFrameGraphStats().effectiveMode == renderer::RenderMode::RasterPure);
        std::printf("[Techniques] initialize %.0f ms, first raster frame %.0f ms\n", initMs, rasterMs);

        if (rayQuery) {
            renderer::RenderSettings hybrid = rs;
            hybrid.mode = renderer::RenderMode::Hybrid;
            t0 = std::chrono::steady_clock::now();
            hybridLazy = shoot(renderer, hybrid);
            std::printf("[Techniques] first Hybrid frame (creates Hybrid) %.0f ms\n", msSince(t0));
            CYVEYL_CHECK(renderer.preparedTechniques() == RendererTechnique::Hybrid);
            CYVEYL_CHECK(renderer.lastFrameGraphStats().effectiveMode == renderer::RenderMode::Hybrid);

            renderer::RenderSettings realtime = rs;
            realtime.mode = renderer::RenderMode::PathTraceRealtime;
            realtime.realtimePathTracer = renderer::RealtimePathTracer::RestirPt;
            t0 = std::chrono::steady_clock::now();
            (void)shoot(renderer, realtime);
            std::printf("[Techniques] first ReSTIR PT frame %.0f ms\n", msSince(t0));
            const RendererTechnique afterPt = renderer.preparedTechniques();
            CYVEYL_CHECK(has(afterPt, RendererTechnique::RestirPt));
            CYVEYL_CHECK(!has(afterPt, RendererTechnique::RealtimePathTracer));
            CYVEYL_CHECK(!has(afterPt, RendererTechnique::OfflinePathTracer));
            CYVEYL_CHECK(!has(afterPt, RendererTechnique::HardwareRtPathTracer));
            CYVEYL_CHECK(renderer.lastFrameGraphStats().usedRestirPt);

            realtime.realtimePathTracer = renderer::RealtimePathTracer::RestirDiGi;
            t0 = std::chrono::steady_clock::now();
            (void)shoot(renderer, realtime);
            std::printf("[Techniques] first ReSTIR DI + GI frame %.0f ms\n", msSince(t0));
            CYVEYL_CHECK(has(renderer.preparedTechniques(), RendererTechnique::RealtimePathTracer));
            CYVEYL_CHECK(!renderer.lastFrameGraphStats().usedRestirPt);

            renderer::RenderSettings offline = rs;
            offline.mode = renderer::RenderMode::PathTraceOffline;
            offline.preferHardwareRtPipeline = false;
            t0 = std::chrono::steady_clock::now();
            (void)shoot(renderer, offline);
            std::printf("[Techniques] first offline (compute) frame %.0f ms\n", msSince(t0));
            CYVEYL_CHECK(has(renderer.preparedTechniques(), RendererTechnique::OfflinePathTracer));
            CYVEYL_CHECK(!has(renderer.preparedTechniques(), RendererTechnique::HardwareRtPathTracer));
            CYVEYL_CHECK(!renderer.lastFrameGraphStats().usedHardwareRtPipeline);

            if (caps.hasRayTracingPipeline) {
                t0 = std::chrono::steady_clock::now();
                CYVEYL_CHECK(renderer.prepareTechniques(RendererTechnique::HardwareRtPathTracer).isOk());
                std::printf("[Techniques] prepareTechniques(HardwareRtPathTracer) %.0f ms\n", msSince(t0));
                CYVEYL_CHECK(has(renderer.preparedTechniques(), RendererTechnique::HardwareRtPathTracer));
                offline.preferHardwareRtPipeline = true;
                (void)shoot(renderer, offline);
                CYVEYL_CHECK(renderer.lastFrameGraphStats().usedHardwareRtPipeline);
            }

            renderer::RenderSettings ddgi = rs;
            ddgi.enableDdgi = true;
            (void)shoot(renderer, ddgi);
            CYVEYL_CHECK(has(renderer.preparedTechniques(), RendererTechnique::Ddgi));
        }
        CYVEYL_CHECK(renderer.flushInFlightFrames().isOk());
        renderer.shutdown();
        CYVEYL_CHECK(renderer.preparedTechniques() == RendererTechnique::None);
    }

    // Everything prepared before the first frame: the same Hybrid image.
    if (rayQuery) {
        renderer::Renderer eager;
        CYVEYL_CHECK(eager.initialize(*device, shaderSys, rDesc).isOk());
        const auto t0 = std::chrono::steady_clock::now();
        CYVEYL_CHECK(eager.prepareTechniques(RendererTechnique::All).isOk());
        std::printf("[Techniques] prepareTechniques(All) %.0f ms\n", msSince(t0));
        RendererTechnique expected = RendererTechnique::Hybrid | RendererTechnique::OfflinePathTracer |
                                     RendererTechnique::RealtimePathTracer |
                                     RendererTechnique::RestirPt | RendererTechnique::Ddgi;
        if (caps.hasRayTracingPipeline) {
            expected = expected | RendererTechnique::HardwareRtPathTracer;
        }
        CYVEYL_CHECK(eager.preparedTechniques() == expected);
        (void)shoot(eager, rs);
        renderer::RenderSettings hybrid = rs;
        hybrid.mode = renderer::RenderMode::Hybrid;
        CYVEYL_CHECK(shoot(eager, hybrid) == hybridLazy);
        CYVEYL_CHECK(eager.flushInFlightFrames().isOk());
        eager.shutdown();
    }

    gpu.clear();
    device->destroyTexture(target);
    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());
    CYVEYL_CHECK(device->validationErrorCount() == 0ull);
    CYVEYL_CHECK(device->validationWarningCount() == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl Renderer Techniques Regression FAILED (%d checks)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl Renderer Techniques Regression PASSED%s\n",
                rayQuery ? "" : " (no ray query: nothing to create)");
    return 0;
}
