#include "cyveyl/Cyveyl.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <filesystem>

namespace {

cyprisme::RawMesh makeCube(float h) {
    cyprisme::RawMesh m;
    const cyskalyr::Vec3 v[8] = {{-h, -h, -h}, {h, -h, -h}, {h, h, -h}, {-h, h, -h},
                                 {-h, -h, h},  {h, -h, h},  {h, h, h},  {-h, h, h}};
    const int f[6][4] = {{0, 1, 2, 3}, {5, 4, 7, 6}, {4, 0, 3, 7},
                         {1, 5, 6, 2}, {3, 2, 6, 7}, {4, 5, 1, 0}};
    const cyskalyr::Vec3 n[6] = {{0, 0, -1}, {0, 0, 1}, {-1, 0, 0},
                                 {1, 0, 0},  {0, 1, 0}, {0, -1, 0}};
    for (int i = 0; i < 6; ++i) {
        const cyprisme::u32 b = static_cast<cyprisme::u32>(m.positions.size());
        for (int k = 0; k < 4; ++k) {
            m.positions.push_back(v[f[i][k]]);
            m.normals.push_back(n[i]);
            m.uv0.push_back({(k == 1 || k == 2) ? 1.0f : 0.0f, (k >= 2) ? 1.0f : 0.0f});
        }
        m.indices.push_back(b + 0);
        m.indices.push_back(b + 2);
        m.indices.push_back(b + 1);
        m.indices.push_back(b + 0);
        m.indices.push_back(b + 3);
        m.indices.push_back(b + 2);
    }
    m.materials.push_back({"CubeMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

} // namespace

// Example 2: Embedding Cyveyl as a headless offscreen viewport inside a host SDK (e.g. CyGameSDK)
// Demonstrates live viewport resize, mode switching, and Chrome Trace JSON GPU profiling export.
int main() {
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyGameSdkViewportIntegration";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    auto device = rhi::createVulkanDevice(devDesc).takeValue();

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    if (!renderer.initialize(*device, shaderSys, {srcRoot / "shaders", spvRoot, 512u}).isOk()) {
        return 1;
    }

    graph::GpuProfiler profiler;
    (void)profiler.initialize(*device, 128u);

    cyprisme::CookSettings cook{};
    cook.clean.degenerateAreaEpsilon = 1e-12f; // metre data until migration phase 2b (1e-4 cm^4)
    cook.buildRtMetadata = true;
    auto cube = cyprisme::cookMesh(makeCube(0.9f), cook).takeValue().asset;

    scene::GpuScene scene(*device);
    auto mCube = scene.uploadAsset(cube, "EditorProp").takeValue();
    const u32 mat = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.25f, 0.72f, 0.52f).roughness(0.32f).coat(0.6f, 0.1f).build());
    (void)scene.addInstance({mCube, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, mat});

    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {0.4f, 0.8f, 0.5f};
    sun.intensity = 3.2f;
    scene.addLight(sun);

    scene::Camera cam;
    const Extent2D sizes[2] = {{320u, 180u}, {640u, 360u}};
    std::string traceJson;

    for (u32 sIdx = 0u; sIdx < 2u; ++sIdx) {
        const Extent2D vp = sizes[sIdx];
        cam.setPerspective(1.04719755f, vp.width, vp.height, 0.1f);
        cam.lookAt({2.8, 1.9, 3.2}, {0.0, 0.0, 0.0});

        rhi::TextureDesc td{};
        td.extent = {vp.width, vp.height, 1u};
        td.format = rhi::Format::RGBA8_UNORM;
        td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        auto hostViewportTex = device->createTexture(td).takeValue();

        renderer::RenderTargetDesc rt{};
        rt.colorTarget = hostViewportTex;
        rt.extent = vp;
        rt.format = rhi::Format::RGBA8_UNORM;
        rt.finalLayout = rhi::TextureLayout::ShaderReadOnly; // ready for ImGui / host UI composite

        renderer::RenderSettings rs{};
        rs.mode = (sIdx == 0u) ? renderer::RenderMode::RasterPure
                               : (device->capabilities().hasRayQuery
                                      ? renderer::RenderMode::PathTraceRealtime
                                      : renderer::RenderMode::RasterPure);
        if (!renderer.renderFrame(scene, cam, rt, rs, &profiler).isOk()) {
            return 1;
        }
        (void)profiler.resolve();
        traceJson = profiler.exportChromeTraceJson();

        device->destroyTexture(hostViewportTex);
    }

    std::printf("[Example:CyGameSdkViewport] Resize 320x180 -> 640x360 OK | ChromeTrace=%zu bytes "
                "| validation errors=%llu\n",
                traceJson.size(), static_cast<unsigned long long>(device->validationErrorCount()));

    profiler.shutdown();
    renderer.shutdown();
    scene.clear();
    shaderSys.clear();
    (void)device->waitIdle();
    return (!traceJson.empty() && device->validationErrorCount() == 0ull) ? 0 : 1;
}
