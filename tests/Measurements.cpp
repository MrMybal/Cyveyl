#include "cyveyl/Cyveyl.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace {

// UV sphere (radius in centimetres), poles along +Z. Front faces: cross(b - a, c - a) outward.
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
    m.materials.push_back({"Mat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylMeasurements";
    devDesc.enableValidation = false; // clean benchmark timings without validation overhead
    devDesc.headless = true;
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (!devRes) {
        std::fprintf(stderr, "Device creation failed: %s\n", devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();
    const auto& caps = device->capabilities();
    std::printf("Cyveyl GPU Measurements — %s (Vulkan %u.%u.%u)\n", caps.deviceName.c_str(),
                caps.apiVersionMajor, caps.apiVersionMinor, caps.apiVersionPatch);

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    if (!renderer.initialize(*device, shaderSys, {srcRoot / "shaders", spvRoot, 1024u}).isOk()) {
        std::fprintf(stderr, "Renderer init failed\n");
        return 1;
    }

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;
    auto sphereAsset = cyprisme::cookMesh(makeSphere(75.0f, 32, 48), cookCfg).takeValue().asset;

    scene::GpuScene gpuScene(*device);
    auto mSphere = gpuScene.uploadAsset(sphereAsset, "BenchSphere").takeValue();
    const u32 matGold = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.95f, 0.78f, 0.35f).metallic(1.0f).roughness(0.22f).build());
    const u32 matCeramic = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.82f, 0.80f, 0.76f).roughness(0.35f).coat(0.8f, 0.1f).build());

    // 4x4 grid of spheres (16 instances, ~50k tris, ~900 meshlets)
    for (int z = -2; z < 2; ++z) {
        for (int x = -2; x < 2; ++x) {
            (void)gpuScene.addInstance(
                {mSphere, {-z * 210.0, x * 210.0, 0.0}, {}, {1, 1, 1}, ((x + z) & 1) ? matGold : matCeramic});
        }
    }

    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.35f, 0.45f, 0.82f};
    sun.color = {1.0f, 0.96f, 0.90f};
    sun.intensity = 3.2f;
    gpuScene.addLight(sun);
    for (int i = 0; i < 16; ++i) {
        scene::LightDesc pt{};
        pt.type = scene::LightType::Point;
        const f32 ang = static_cast<f32>(i) * (6.2831853f / 16.0f);
        pt.worldPos = {-cyskalyr::sin(ang) * 400.0, cyskalyr::cos(ang) * 400.0, 220.0};
        pt.color = {1.0f, 0.85f, 0.7f};
        pt.intensity = 2.0f;
        pt.range = 1200.0f;
        gpuScene.addLight(pt);
    }

    constexpr u32 kW = 1280u;
    constexpr u32 kH = 720u;
    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-900.0, 0.0, 450.0}, {0.0, 0.0, 0.0});

    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto outTex = device->createTexture(outDesc).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::General;

    graph::GpuProfiler profiler;
    (void)profiler.initialize(*device, 128u);

    auto benchMode = [&](const char* label, renderer::RenderMode mode) {
        renderer.resetTemporalHistory();
        renderer::RenderSettings s{};
        s.mode = mode;
        s.maxBounces = 3u;
        // 3 warm-up frames
        for (int i = 0; i < 3; ++i) {
            (void)renderer.renderFrame(gpuScene, cam, rt, s);
        }
        // Measured frame
        (void)renderer.renderFrame(gpuScene, cam, rt, s, &profiler);
        auto res = profiler.resolve();
        std::printf("\n=== %s (%ux%u) ===\n", label, kW, kH);
        if (res) {
            f64 totalMs = 0.0;
            for (const auto& t : res.value()) {
                std::printf("  %-36s : %7.4f ms\n", t.name.c_str(), t.durationMs);
                totalMs += t.durationMs;
            }
            std::printf("  %-36s : %7.4f ms (%.1f FPS)\n", "TOTAL GPU FRAME", totalMs,
                        totalMs > 1e-4 ? 1000.0 / totalMs : 0.0);
        }
    };

    benchMode("Mode 1: Pure Raster (OpenPBR)", renderer::RenderMode::RasterPure);
    if (caps.hasRayQuery) {
        benchMode("Mode 2: Hybrid (VisBuf + RayQuery)", renderer::RenderMode::Hybrid);
        benchMode("Mode 3: PathTraceRealtime (Wavefront+ReSTIR+SVGF)",
                  renderer::RenderMode::PathTraceRealtime);
        benchMode("Mode 4: PathTraceOffline (Ground Truth 1spp step)",
                  renderer::RenderMode::PathTraceOffline);
    }

    // Cost of the passes that walk every cluster, in scenes much larger than what a view shows.
    // Low percentile of many frames: what the passes cost when nothing else uses the GPU.
    auto benchPasses = [&](const char* label, scene::GpuScene& scene, scene::Camera& camera,
                           renderer::RenderSettings s) {
        constexpr int kFrames = 80;
        std::map<std::string, std::vector<f64>> passes;
        renderer.resetTemporalHistory();
        for (int i = 0; i < kFrames; ++i) {
            if (!renderer.renderFrame(scene, camera, rt, s, &profiler).isOk()) {
                std::printf("  renderFrame failed\n");
                return;
            }
            auto res = profiler.resolve();
            if (!res || i < 5) {
                continue;
            }
            f64 total = 0.0;
            std::map<std::string, f64> frame;
            for (const auto& t : res.value()) {
                frame[t.name] += t.durationMs;
                total += t.durationMs;
            }
            frame["TOTAL"] = total;
            for (const auto& [name, ms] : frame) {
                passes[name].push_back(ms);
            }
        }
        std::printf("\n=== %s (%ux%u, %u cluster tasks) ===\n", label, kW, kH,
                    scene.gpuBuffers().totalClusterTasks);
        for (auto& [name, times] : passes) {
            std::sort(times.begin(), times.end());
            if (name == "TOTAL" || name.find("hadow") != std::string::npos ||
                name.find("Visibility") != std::string::npos || name.find("Cull") != std::string::npos ||
                name.find("WBOIT") != std::string::npos || name.find("Refraction") != std::string::npos) {
                std::printf("  %-36s : %7.4f ms\n", name.c_str(), times[times.size() / 5u]);
            }
        }
    };
    renderer::RenderSettings rasterCost{};
    rasterCost.mode = renderer::RenderMode::RasterPure;
    rasterCost.enableTaa = false;
    rasterCost.enableBloom = false;
    rasterCost.enableGtao = false;
    {
        // Spheres over 360 m x 360 m: each cascade and each spot sees a small part of them
        scene::GpuScene field(*device);
        const auto ball = field.uploadAsset(sphereAsset, "FieldSphere").takeValue();
        const u32 grey = field.addMaterial(scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).build());
        for (int y = 0; y < 64; ++y) {
            for (int x = 0; x < 64; ++x) {
                (void)field.addInstance({ball, {(x - 31.5) * 560.0, (y - 31.5) * 560.0, 0.0}, {}, {1, 1, 1}, grey});
            }
        }
        field.addLight(sun);
        scene::Camera above;
        above.setPerspective(1.04719755f, kW, kH, 10.0f);
        above.lookAt({-900.0, 0.0, 450.0}, {900.0, 0.0, 0.0});
        benchPasses("Shadows: field of spheres, sun", field, above, rasterCost);
        for (int i = 0; i < 4; ++i) {
            scene::LightDesc spot{};
            spot.type = scene::LightType::Spot;
            spot.worldPos = {i * 600.0, 0.0, 900.0};
            spot.direction = {0.0f, 0.0f, -1.0f};
            spot.intensity = 100.0f;
            spot.range = 1500.0f;
            spot.castShadows = true;
            field.addLight(spot);
        }
        benchPasses("Shadows: field of spheres, sun and 4 spots", field, above, rasterCost);
        field.clear();
    }
    {
        // Overdraw: 96 walls that fill the image, the farthest drawn first, then 1024 spheres
        scene::TextureManager textures(*device);
        if (!textures.initialize().isOk()) {
            std::printf("TextureManager::initialize failed\n");
            return 1;
        }
        std::vector<u8> texels(64u * 64u * 4u, 255u);
        for (u32 i = 0u; i < 64u * 64u; ++i) {
            texels[i * 4u + 3u] = ((i ^ (i / 64u)) & 8u) != 0u ? 255u : 0u;
        }
        const u32 checker = textures.bindlessIndex(
            textures.createTextureRgba8(64u, 64u, texels, true, true, false, "Checker").takeValue());
        scene::GpuScene walls(*device);
        const auto ball = walls.uploadAsset(sphereAsset, "WallSphere").takeValue();
        const u32 plain = walls.addMaterial(scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).build());
        const u32 other = walls.addMaterial(scene::MaterialBuilder{}.baseColor(0.6f, 0.5f, 0.4f).build());
        const u32 third = walls.addMaterial(scene::MaterialBuilder{}.baseColor(0.4f, 0.5f, 0.6f).build());
        cyprisme::CookSettings wallCook{};
        wallCook.buildClusterDag = false;
        const auto wall =
            walls.uploadAsset(cyprisme::cookMesh(makeSphere(75.0f, 2, 4), wallCook).takeValue().asset, "Wall")
                .takeValue(); // an octahedron, flattened
        for (int i = 0; i < 96; ++i) {
            (void)walls.addInstance({wall, {6000.0 - i * 50.0, 0.0, 0.0}, {}, {0.01f, 160.0f, 160.0f},
                                     i % 2 != 0 ? other : plain});
        }
        for (int i = 0; i < 1024; ++i) {
            (void)walls.addInstance({ball, {7000.0 + (i / 32) * 200.0, (i % 32 - 15.5) * 200.0, 0.0}, {}, {1, 1, 1}, plain});
        }
        const auto near = walls.addInstance({ball, {500.0, 0.0, 0.0}, {}, {0.01f, 1.0f, 1.0f}, third});
        walls.addLight(sun);
        scene::Camera front;
        front.setPerspective(1.04719755f, kW, kH, 10.0f);
        front.lookAt({0.0, 0.0, 0.0}, {1000.0, 0.0, 0.0});
        renderer::RenderSettings s = rasterCost;
        s.enableShadows = false;
        s.enableHizOcclusionCull = false; // everything is drawn, whatever the last frame hid
        for (const bool mesh : {true, false}) {
            s.preferMeshShaders = mesh;
            const std::string path = mesh ? "mesh shaders" : "indirect draws";
            walls.updateMaterial(other, scene::MaterialBuilder{}.baseColor(0.6f, 0.5f, 0.4f).build());
            walls.updateMaterial(third, scene::MaterialBuilder{}.baseColor(0.4f, 0.5f, 0.6f).build());
            benchPasses(("Overdraw, " + path + ": opaque").c_str(), walls, front, s);
            scene::GpuMaterial cut =
                scene::MaterialBuilder{}.albedoTexture(checker, textures.defaultPbrSamplerIndex()).build();
            cut.surfaceFlags |= static_cast<u32>(cyprisme::SurfaceFlags::AlphaMasked);
            cut.alphaCutoff = 0.5f;
            walls.updateMaterial(other, cut);
            benchPasses(("Overdraw, " + path + ": one wall in two is cut").c_str(), walls, front, s);
            walls.updateMaterial(third, scene::MaterialBuilder{}.transmission(0.9f).build());
            benchPasses(("Overdraw, " + path + ": and one glass").c_str(), walls, front, s);
        }
        (void)near;
        walls.clear();
        (void)device->waitIdle();
    }

    profiler.shutdown();
    device->destroyTexture(outTex);
    renderer.shutdown();
    gpuScene.clear();
    shaderSys.clear();
    (void)device->waitIdle();
    return 0;
}
