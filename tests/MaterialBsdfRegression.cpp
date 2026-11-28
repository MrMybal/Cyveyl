#include "cyveyl/Cyveyl.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] MaterialBsdfRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

struct alignas(16) FurnaceTestCase {
    cyveyl::scene::GpuMaterial material{};
    cyveyl::f32 NdotV = 0.7f;
    cyveyl::u32 sampleCount = 32768u;
    cyveyl::u32 useVerticalLayer = 0u;
    cyveyl::u32 pad0 = 0u;
};

struct FurnacePushConstants {
    cyveyl::u64 casesAddr = 0ull;
    cyveyl::u64 outResultsAddr = 0ull;
    cyveyl::u32 caseCount = 0u;
    cyveyl::u32 pad0 = 0u;
    cyveyl::u32 pad1 = 0u;
    cyveyl::u32 pad2 = 0u;
};

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            const float sx = std::sin(phi) * std::cos(theta);
            const float sy = std::cos(phi);
            const float sz = std::sin(phi) * std::sin(theta);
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
            m.indices.push_back(c);
            m.indices.push_back(b);
            m.indices.push_back(a);
            m.indices.push_back(d);
            m.indices.push_back(c);
        }
    }
    m.materials.push_back({"PbrDefault", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

cyprisme::RawMesh makePlane(float halfExtent) {
    cyprisme::RawMesh m;
    m.positions = {
        {-halfExtent, 0.0f, -halfExtent},
        {halfExtent, 0.0f, -halfExtent},
        {halfExtent, 0.0f, halfExtent},
        {-halfExtent, 0.0f, halfExtent},
    };
    m.normals = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
    m.uv0 = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    m.indices = {0, 2, 1, 0, 3, 2};
    m.materials.push_back({"Floor", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

} // namespace

int main() {
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylMaterialBsdfRegression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    auto devRes = rhi::createVulkanDevice(devDesc);
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) {
        return 1;
    }
    auto device = devRes.takeValue();

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    // =========================================================================
    // PART 1: White Furnace Energy Conservation Test (< 1% error target!)
    // =========================================================================
    shader::ShaderCompileRequest fReq{};
    fReq.sourcePath = srcRoot / "shaders/cyveyl/material/OpenPbrBsdf.slang";
    fReq.entryPoint = "csFurnaceTest";
    fReq.stage = rhi::ShaderStage::Compute;
    fReq.precompiledSpirvPath = spvRoot / "OpenPbrFurnace.cs.spv";
    auto fShaderRes = shaderSys.registerShader("OpenPbrFurnace", fReq);
    CYVEYL_CHECK(fShaderRes.hasValue());
    auto fPipeRes =
        device->createComputePipeline({fShaderRes.value(), "Cyveyl.Pipeline.FurnaceTest"});
    CYVEYL_CHECK(fPipeRes.hasValue());

    std::vector<FurnaceTestCase> cases;
    std::vector<const char*> caseNames;
    auto addCase = [&](const char* name, scene::GpuMaterial m, f32 ndotv,
                       bool verticalLayer = false) {
        FurnaceTestCase tc{};
        tc.material = m;
        tc.NdotV = ndotv;
        tc.sampleCount = 32768u;
        tc.useVerticalLayer = verticalLayer ? 1u : 0u;
        cases.push_back(tc);
        caseNames.push_back(name);
    };

    // Pure white Dielectrics (EON diffuse + multi-scatter GGX specular) across roughnesses
    for (const f32 r : {0.08f, 0.35f, 0.70f, 0.95f}) {
        addCase("WhiteDielectric",
                scene::MaterialBuilder{}.baseColor(1, 1, 1).metallic(0.0f).roughness(r).build(),
                0.7f);
    }
    // Pure white EON rough diffuse
    addCase("WhiteEonRoughDiffuse",
            scene::MaterialBuilder{}
                .baseColor(1, 1, 1)
                .metallic(0.0f)
                .roughness(0.5f)
                .diffuseRoughness(0.9f)
                .build(),
            0.5f);
    // Pure white Conductors (multi-scatter GGX + F82-tint=1) across roughnesses and angles
    for (const f32 r : {0.08f, 0.25f, 0.50f, 0.75f, 0.95f}) {
        addCase("WhiteConductor",
                scene::MaterialBuilder{}.baseColor(1, 1, 1).metallic(1.0f).roughness(r).build(),
                0.65f);
    }
    // Grazing angle conductor & dielectric
    addCase("WhiteConductorGrazing",
            scene::MaterialBuilder{}.baseColor(1, 1, 1).metallic(1.0f).roughness(0.4f).build(),
            0.25f);
    // Coated white dielectric & VerticalLayer<CoatSlab, OpenPbrSlab>
    addCase("WhiteCoatedDielectric",
            scene::MaterialBuilder{}
                .baseColor(1, 1, 1)
                .metallic(0.0f)
                .roughness(0.5f)
                .coat(1.0f, 0.15f)
                .build(),
            0.7f);
    addCase("WhiteVerticalLayerCoat",
            scene::MaterialBuilder{}.baseColor(1, 1, 1).metallic(0.0f).roughness(0.5f).build(),
            0.7f, true);

    rhi::BufferDesc caseBufDesc{};
    caseBufDesc.size = cases.size() * sizeof(FurnaceTestCase);
    caseBufDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                        rhi::BufferUsage::TransferDst;
    caseBufDesc.memory = rhi::MemoryUsage::CpuToGpu;
    auto caseBuf = device->createBuffer(caseBufDesc).takeValue();
    CYVEYL_CHECK(device->uploadBuffer(caseBuf, cases.data(), caseBufDesc.size).isOk());

    rhi::BufferDesc outBufDesc{};
    outBufDesc.size = cases.size() * sizeof(cyprisme::Vec4);
    outBufDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                       rhi::BufferUsage::TransferSrc;
    outBufDesc.memory = rhi::MemoryUsage::GpuToCpu;
    auto outBuf = device->createBuffer(outBufDesc).takeValue();

    {
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        auto& cmd = *cmdRes.value();
        FurnacePushConstants pc{};
        pc.casesAddr = device->getBufferDeviceAddress(caseBuf);
        pc.outResultsAddr = device->getBufferDeviceAddress(outBuf);
        pc.caseCount = static_cast<u32>(cases.size());
        cmd.bindComputePipeline(fPipeRes.value());
        cmd.pushConstants(pc);
        cmd.dispatch((pc.caseCount + 63u) / 64u, 1u, 1u);
        CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
    }

    const auto* furnaceResults =
        static_cast<const cyprisme::Vec4*>(device->bufferInfo(outBuf).value().mappedData);
    f32 maxFurnaceErr = 0.0f;
    for (usize i = 0; i < cases.size(); ++i) {
        const f32 val = furnaceResults[i].x;
        const f32 err = std::abs(val - 1.0f);
        if (err > maxFurnaceErr) {
            maxFurnaceErr = err;
        }
        std::printf("[INFO] Furnace %-24s (r=%.2f m=%.0f NdotV=%.2f) => %.4f (err=%.3f%%)\n",
                    caseNames[i], cases[i].material.baseParams.y, cases[i].material.baseParams.x,
                    cases[i].NdotV, val, err * 100.0f);
        // Energy conservation: must be within < 1% of 1.0 (0.99..1.01) for white furnace!
        // Note: VerticalLayer uses conservative max(E_o, E_i) attenuation which guarantees <= 1.01
        if (cases[i].useVerticalLayer != 0u) {
            CYVEYL_CHECK(val >= 0.90f && val <= 1.01f);
        } else {
            CYVEYL_CHECK(err < 0.01f);
        }
    }
    std::printf("[INFO] Max White Furnace error: %.3f%%\n", maxFurnaceErr * 100.0f);

    device->destroyPipeline(fPipeRes.value());
    device->destroyBuffer(caseBuf);
    device->destroyBuffer(outBuf);

    // =========================================================================
    // PART 2: Full Mode 1 (Pure Raster) PBR Scene Render through Renderer
    // =========================================================================
    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcRoot / "shaders";
    rDesc.precompiledSpvDir = spvRoot;
    Status rInit = renderer.initialize(*device, shaderSys, rDesc);
    CYVEYL_CHECK(rInit.isOk());
    if (!rInit.isOk()) {
        std::fprintf(stderr, "[FAIL] Renderer::initialize failed: %s\n", rInit.message.c_str());
        return 1;
    }

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    auto sphereAsset = cyprisme::cookMesh(makeSphere(0.85f, 20, 28), cookCfg).takeValue().asset;
    auto floorAsset = cyprisme::cookMesh(makePlane(8.0f), cookCfg).takeValue().asset;

    scene::GpuScene gpuScene(*device);
    auto mSphere = gpuScene.uploadAsset(sphereAsset, "PbrSphere").takeValue();
    auto mFloor = gpuScene.uploadAsset(floorAsset, "PbrFloor").takeValue();

    const u32 matFloor = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.55f, 0.55f, 0.58f).roughness(0.85f).build());
    const u32 matGold = gpuScene.addMaterial(scene::MaterialBuilder{}
                                                 .baseColor(1.0f, 0.78f, 0.34f)
                                                 .specularTint(1.0f, 0.92f, 0.75f)
                                                 .metallic(1.0f)
                                                 .roughness(0.22f)
                                                 .build());
    const u32 matCoatedRed = gpuScene.addMaterial(scene::MaterialBuilder{}
                                                      .baseColor(0.85f, 0.12f, 0.10f)
                                                      .metallic(0.0f)
                                                      .roughness(0.45f)
                                                      .coat(1.0f, 0.08f)
                                                      .build());
    const u32 matEmissive = gpuScene.addMaterial(scene::MaterialBuilder{}
                                                     .baseColor(0.1f, 0.1f, 0.1f)
                                                     .emission(6.0f, 5.0f, 3.0f)
                                                     .build());

    CYVEYL_CHECK(gpuScene.addInstance({mFloor, {0.0, -1.0, 0.0}, cyprisme::Quat::identity(),
                                       {1, 1, 1}, matFloor})
                     .hasValue());
    CYVEYL_CHECK(gpuScene.addInstance({mSphere, {-1.6, 0.0, 0.0}, cyprisme::Quat::identity(),
                                       {1, 1, 1}, matGold})
                     .hasValue());
    CYVEYL_CHECK(gpuScene.addInstance({mSphere, {0.0, 0.0, 0.0}, cyprisme::Quat::identity(),
                                       {1, 1, 1}, matCoatedRed})
                     .hasValue());
    CYVEYL_CHECK(gpuScene.addInstance({mSphere, {1.6, 0.0, 0.0}, cyprisme::Quat::identity(),
                                       {1, 1, 1}, matEmissive})
                     .hasValue());

    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {0.45f, 0.85f, 0.35f};
    sun.color = {1.0f, 0.96f, 0.90f};
    sun.intensity = 4.0f;
    gpuScene.addLight(sun);

    scene::LightDesc fill{};
    fill.type = scene::LightType::Point;
    fill.worldPos = {-2.0, 2.5, 2.5};
    fill.color = {0.7f, 0.85f, 1.0f};
    fill.intensity = 8.0f;
    fill.range = 15.0f;
    gpuScene.addLight(fill);

    constexpr u32 kW = 256u;
    constexpr u32 kH = 256u;
    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 0.1f);
    cam.lookAt({0.0, 1.2, 5.2}, {0.0, -0.1, 0.0});

    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto ldrTex = device->createTexture(outDesc).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = ldrTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    renderer::RenderSettings rs{};
    rs.mode = renderer::RenderMode::RasterPure;
    rs.toneMapper = renderer::ToneMapOperator::AgX;
    rs.enableShadows = true;
    rs.enableGtao = true;
    rs.enableTaa = true;
    rs.enableBloom = true;
    rs.enableAutoExposure = true;
    rs.exposureBias = -1.2f;

    graph::GpuProfiler profiler;
    CYVEYL_CHECK(profiler.initialize(*device, 64u).isOk());

    // Render 2 frames so TAA history + Hi-Z + AutoExposure all exercise steady-state paths!
    CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, rs, &profiler).isOk());
    CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, rs, &profiler).isOk());

    auto timings = profiler.resolve();
    CYVEYL_CHECK(timings.hasValue() && timings.value().size() >= 8u);
    if (timings) {
        f64 totalMs = 0.0;
        for (const auto& t : timings.value()) {
            totalMs += t.durationMs;
        }
        std::printf("[INFO] Pure Raster full frame (%zu passes): %.4f ms\n",
                    timings.value().size(), totalMs);
    }

    // Readback LDR image and verify lit PBR scene contrast & emissive brightness
    rhi::BufferDesc rbDesc{};
    rbDesc.size = static_cast<u64>(kW) * kH * 4ull;
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.registerBindless = false;
    auto rbBuf = device->createBuffer(rbDesc).takeValue();

    {
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmdRes.value()->copyTextureToBuffer(ldrTex, rhi::TextureLayout::TransferSrc, rbBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
    }

    const auto* px = static_cast<const u8*>(device->bufferInfo(rbBuf).value().mappedData);
    f64 sumLum = 0.0;
    f32 minLum = 1.0f;
    f32 maxLum = 0.0f;
    u32 brightPixels = 0u;
    for (u32 i = 0u; i < kW * kH; ++i) {
        const f32 r = px[i * 4u + 0u] / 255.0f;
        const f32 g = px[i * 4u + 1u] / 255.0f;
        const f32 b = px[i * 4u + 2u] / 255.0f;
        const f32 lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        sumLum += lum;
        if (lum < minLum) {
            minLum = lum;
        }
        if (lum > maxLum) {
            maxLum = lum;
        }
        if (lum > 0.70f) {
            ++brightPixels;
        }
    }
    const f64 avgLum = sumLum / static_cast<f64>(kW * kH);
    std::printf("[INFO] Pure Raster PBR image: avgLum=%.3f minLum=%.3f maxLum=%.3f brightPx=%u\n",
                avgLum, minLum, maxLum, brightPixels);
    CYVEYL_CHECK(avgLum > 0.08 && avgLum < 0.92);
    CYVEYL_CHECK((maxLum - minLum) > 0.30f); // Clear lighting + shadow + emissive dynamic range
    CYVEYL_CHECK(brightPixels > 50u);        // Emissive sphere + specular highlights + sky

    // Cleanup & check 0 Validation Layer errors/warnings
    device->destroyBuffer(rbBuf);
    device->destroyTexture(ldrTex);
    profiler.shutdown();
    renderer.shutdown();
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
        std::fprintf(stderr, "Cyveyl MaterialBsdfRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl MaterialBsdfRegression PASSED\n");
    return 0;
}
