#include "debug/ApplicationTrace.h"
#include "cyveyl/Cyveyl.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <filesystem>

namespace {

cyprisme::RawMesh makeOrbitalCraft(float radius) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    const int stacks = 16;
    const int slices = 24;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            // phi runs from the top (+Z) down, theta turns from +X toward +Y; the hull is
            // flattened along Z.
            const float sx = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float sy = cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float sz = cyskalyr::cos(phi);
            m.positions.push_back({sx * radius, sy * radius, sz * radius * 0.6f});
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
            // cross(b - a, c - a) points out of the hull.
            m.indices.push_back(a);
            m.indices.push_back(b);
            m.indices.push_back(c);
            m.indices.push_back(a);
            m.indices.push_back(c);
            m.indices.push_back(d);
        }
    }
    m.materials.push_back({"CraftHull", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

} // namespace

// Example 3: Multi-Scale LWC Planetary Scene about 10^8 km (1e13 cm) from the World Origin
// (all lengths in centimetres, +X forward, +Y right, +Z up)
int main(int argc, char** argv) {
    cyveyl::debug::ApplicationTrace traceCapture(argc, argv);
    CYVEYL_TRACE_SCOPE("Cyveyl.Application.MultiScaleExample");
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylMultiScalePlanetScene";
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

    cyprisme::CookSettings cook{};
    cook.buildRtMetadata = true;
    auto craft = cyprisme::cookMesh(makeOrbitalCraft(120.0f), cook).takeValue().asset;

    scene::GpuScene scene(*device);
    auto mCraft = scene.uploadAsset(craft, "OrbitalStation").takeValue();
    const u32 matGoldFoil = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.95f, 0.78f, 0.30f).metallic(1.0f).roughness(0.22f).build());

    // Place the orbital station and an Earth-sized planet about 10^8 km (1e13 cm) from the world
    // origin
    const cyskalyr::DVec3 sectorPos{7.5e12, 1.0e13, 2.5e12};
    (void)scene.addInstance({mCraft, sectorPos, {}, {1, 1, 1}, matGoldFoil});

    scene::PlanetaryBodyDesc planet{};
    planet.enabled = true;
    planet.radius = 637100000.0;           // 6371 km
    planet.atmosphereHeight = 12000000.0f; // 120 km
    // The station orbits 420 km above the surface; the planet centre is also 2200 km ahead (+X).
    planet.worldPos = {sectorPos.x + 220000000.0, sectorPos.y,
                       sectorPos.z - (planet.radius + 42000000.0)};
    scene.setPlanetaryBody(planet);

    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.50f, 0.72f, 0.48f};
    sun.intensity = 4.2f;
    scene.addLight(sun);

    constexpr u32 kW = 320u;
    constexpr u32 kH = 180u;
    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({sectorPos.x - 500.0, sectorPos.y, sectorPos.z + 80.0}, sectorPos);

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage;
    auto outTex = device->createTexture(td).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::General;

    renderer::RenderSettings rs{};
    rs.mode = device->capabilities().hasRayQuery ? renderer::RenderMode::Hybrid
                                                 : renderer::RenderMode::RasterPure;
    rs.enableMultiScaleAtmosphere = true;

    cyveyl::debug::ApplicationTraceFrame traceFrame(0);
    if (!renderer.renderFrame(scene, cam, rt, rs).isOk()) {
        return 1;
    }

    std::printf("[Example:MultiScalePlanetScene] Orbital LWC @ (%.2e, %.2e, %.2e) cm OK "
                "(validation errors=%llu)\n",
                sectorPos.x, sectorPos.y, sectorPos.z,
                static_cast<unsigned long long>(device->validationErrorCount()));

    device->destroyTexture(outTex);
    renderer.shutdown();
    scene.clear();
    shaderSys.clear();
    (void)device->waitIdle();
    return device->validationErrorCount() == 0ull ? 0 : 1;
}
