#include "debug/ApplicationTrace.h"
#include "cyveyl/Cyveyl.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            // phi runs from the north pole (+Z) down, theta turns from +X toward +Y.
            const float sx = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float sy = cyskalyr::sin(phi) * cyskalyr::sin(theta);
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
            // cross(b - a, c - a) points out of the sphere.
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

// Example 1: Headless progressive Ground-Truth Path Tracing (OpenPBR + AgX -> optional PPM export)
int main(int argc, char** argv) {
    cyveyl::debug::ApplicationTrace traceCapture(argc, argv);
    CYVEYL_TRACE_SCOPE("Cyveyl.Application.HeadlessPathTrace");
    using namespace cyveyl;

    std::string outputPpm;
    u32 spp = 32u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outputPpm = argv[++i];
        } else if (std::strcmp(argv[i], "--spp") == 0 && i + 1 < argc) {
            spp = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylExampleHeadlessPathTrace";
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
    auto sphere = cyprisme::cookMesh(makeSphere(85.0f, 20, 32), cook).takeValue().asset;

    scene::GpuScene scene(*device);
    auto mSphere = scene.uploadAsset(sphere, "PtSphere").takeValue();
    const u32 matGold = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.98f, 0.78f, 0.30f).metallic(1.0f).roughness(0.16f).build());
    const u32 matCeramic = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.82f, 0.16f, 0.14f).roughness(0.35f).coat(1.0f, 0.06f).build());

    (void)scene.addInstance({mSphere, {0.0, -105.0, 0.0}, {}, {1, 1, 1}, matGold});
    (void)scene.addInstance({mSphere, {0.0, +105.0, 0.0}, {}, {1, 1, 1}, matCeramic});

    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.35f, 0.45f, 0.85f};
    sun.intensity = 3.5f;
    scene.addLight(sun);

    constexpr u32 kW = 320u;
    constexpr u32 kH = 180u;
    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-420.0, 0.0, 60.0}, {0.0, 0.0, 0.0});

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto outTex = device->createTexture(td).takeValue();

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

    renderer::RenderSettings s{};
    s.mode = device->capabilities().hasRayQuery ? renderer::RenderMode::PathTraceOffline
                                                : renderer::RenderMode::RasterPure;
    s.maxBounces = 4u;
    s.toneMapper = renderer::ToneMapOperator::AgX;

    for (u32 i = 0u; i < spp; ++i) {
        cyveyl::debug::ApplicationTraceFrame traceFrame(i);
        s.resetAccumulation = (i == 0u);
        if (!renderer.renderFrame(scene, cam, rt, s).isOk()) {
            return 1;
        }
    }

    auto cmd = device->beginCommandList(rhi::QueueType::Graphics).takeValue();
    rhi::BufferTextureCopyRegion reg{};
    reg.textureExtent = {kW, kH, 1u};
    cmd->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, rbBuf, reg);
    (void)device->submitAndWait(std::move(cmd));

    const auto* px = static_cast<const u8*>(device->bufferInfo(rbBuf).value().mappedData);
    if (!outputPpm.empty()) {
        std::ofstream ofs(outputPpm, std::ios::binary);
        ofs << "P6\n" << kW << " " << kH << "\n255\n";
        for (u32 i = 0u; i < kW * kH; ++i) {
            ofs.write(reinterpret_cast<const char*>(px + i * 4u), 3);
        }
    }

    std::printf("[Example:HeadlessPathTrace] Rendered %ux%u @ %u spp (validation errors=%llu)\n",
                kW, kH, spp, static_cast<unsigned long long>(device->validationErrorCount()));

    device->destroyBuffer(rbBuf);
    device->destroyTexture(outTex);
    renderer.shutdown();
    scene.clear();
    shaderSys.clear();
    (void)device->waitIdle();
    return device->validationErrorCount() == 0ull ? 0 : 1;
}
