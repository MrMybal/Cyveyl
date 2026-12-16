#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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
    cyveyl::u32 passIndex = 0u;      // see FurnacePushConstants in OpenPbrBsdf.slang
    cyveyl::u32 samplesPerPass = 0u;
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
            // Poles along +Z; theta = 90 deg faces -X (towards a camera looking down +X).
            const float nx = -cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float ny = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float nz = cyskalyr::cos(phi);
            m.positions.push_back({nx * radius, ny * radius, nz * radius});
            m.normals.push_back({nx, ny, nz});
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
            // Clockwise seen from outside: cross(b - a, c - a) points outward.
            m.indices.push_back(a);
            m.indices.push_back(b);
            m.indices.push_back(c);
            m.indices.push_back(a);
            m.indices.push_back(c);
            m.indices.push_back(d);
        }
    }
    m.materials.push_back({"PbrDefault", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// Horizontal plane (z = 0) facing +Z.
cyprisme::RawMesh makePlane(float halfExtent) {
    cyprisme::RawMesh m;
    m.positions = {
        {-halfExtent, -halfExtent, 0.0f},
        {halfExtent, -halfExtent, 0.0f},
        {halfExtent, halfExtent, 0.0f},
        {-halfExtent, halfExtent, 0.0f},
    };
    m.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    m.uv0 = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    m.indices = {0, 1, 2, 0, 2, 3}; // clockwise seen from above: cross(b - a, c - a) = +Z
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
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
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
    // Every case declares the white-furnace albedo it must reach and a tolerance; ALL THREE
    // channels are checked (a lobe-selection / pdf / EON / transmission bug changes the result).
    std::vector<f32> caseMin;
    std::vector<f32> caseMax;
    auto addCaseRange = [&](const char* name, scene::GpuMaterial m, f32 ndotv, f32 lo, f32 hi,
                            bool verticalLayer = false) {
        FurnaceTestCase tc{};
        tc.material = m;
        tc.NdotV = ndotv;
        tc.sampleCount = 65536u;
        tc.useVerticalLayer = verticalLayer ? 1u : 0u;
        cases.push_back(tc);
        caseNames.push_back(name);
        caseMin.push_back(lo);
        caseMax.push_back(hi);
    };
    auto addCase = [&](const char* name, scene::GpuMaterial m, f32 ndotv,
                       bool verticalLayer = false) {
        addCaseRange(name, m, ndotv, 0.99f, 1.01f, verticalLayer);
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
    // Energy-conserving albedo-scaling coupling: a white base under a coat must stay at 1
    addCaseRange("WhiteVerticalLayerCoat",
                 scene::MaterialBuilder{}.baseColor(1, 1, 1).metallic(0.0f).roughness(0.5f).build(),
                 0.7f, 0.98f, 1.01f, true);
    // specular weight != 1: the diffuse base must pick up the energy the weaker specular
    // leaves (eval/pdf/sample share one lobe selection, so the estimator stays exact)
    for (const f32 sw : {0.0f, 0.5f}) {
        addCase("WhiteDielectricSpecW",
                scene::MaterialBuilder{}
                    .baseColor(1, 1, 1)
                    .specularTint(1.0f, 1.0f, 1.0f, sw)
                    .metallic(0.0f)
                    .roughness(0.45f)
                    .build(),
                0.6f);
    }
    // EON rough diffuse: energy preserving for every view angle (polynomial in 1 - mu)
    for (const f32 nv : {0.15f, 0.5f, 0.95f}) {
        addCase("WhiteEonRough1",
                scene::MaterialBuilder{}
                    .baseColor(1, 1, 1)
                    .metallic(0.0f)
                    .roughness(0.6f)
                    .diffuseRoughness(1.0f)
                    .build(),
                nv);
    }
    // Smooth glass (Dirac refraction): R + T = 1
    addCase("WhiteSmoothGlass",
            scene::MaterialBuilder{}
                .baseColor(1, 1, 1)
                .metallic(0.0f)
                .roughness(0.0f)
                .transmission(1.0f)
                .build(),
            0.7f);
    // Partial transmission: the diffuse/specular base must NOT disappear (former "any
    // transmission = perfect glass" bug), total stays at 1 for the smooth interface
    addCase("WhiteHalfTransmission",
            scene::MaterialBuilder{}
                .baseColor(1, 1, 1)
                .metallic(0.0f)
                .roughness(0.0f)
                .transmission(0.5f)
                .build(),
            0.7f);
    // Rough dielectric BTDF (Walter): single-scattering only -> bounded loss, never > 1
    addCaseRange("WhiteRoughGlass",
                 scene::MaterialBuilder{}
                     .baseColor(1, 1, 1)
                     .metallic(0.0f)
                     .roughness(0.45f)
                     .transmission(1.0f)
                     .build(),
                 0.7f, 0.88f, 1.01f);

    // Fuzz (sheen) over a white base: the lobe's own directional albedo reaches 1.5 at grazing
    // views (low fuzz roughness), so the layer is albedo-scaled with its tabulated albedo: the
    // total stays at 1 for every view angle. The former fixed 25 % base attenuation gave 1.63 at
    // NdotV = 0.05 and 0.93 at NdotV = 0.9 (fuzz roughness 0.15). Measured now: within 0.4 % of 1
    // (the table lookup error stays under 1.2 % over the whole roughness / angle range).
    for (const f32 nv : {0.05f, 0.15f, 0.5f, 0.9f}) {
        for (const f32 fr : {0.15f, 0.5f, 1.0f}) {
            addCaseRange("WhiteFuzz",
                         scene::MaterialBuilder{}
                             .baseColor(1, 1, 1)
                             .metallic(0.0f)
                             .roughness(0.5f)
                             .fuzz(1.0f, fr)
                             .build(),
                         nv, 0.985f, 1.015f);
        }
    }
    // Fuzz over a coat: the coat lobe is under the fuzz and must be attenuated by it too (1.51)
    addCaseRange("WhiteCoatedFuzz",
                 scene::MaterialBuilder{}
                     .baseColor(1, 1, 1)
                     .metallic(0.0f)
                     .roughness(0.5f)
                     .coat(1.0f, 0.15f)
                     .fuzz(1.0f, 0.3f)
                     .build(),
                 0.1f, 0.985f, 1.015f);
    // Half-weight fuzz: the base keeps exactly what the fuzz does not reflect (formerly 1.19)
    addCaseRange("WhiteHalfFuzz",
                 scene::MaterialBuilder{}
                     .baseColor(1, 1, 1)
                     .metallic(0.0f)
                     .roughness(0.5f)
                     .fuzz(0.5f, 0.3f)
                     .build(),
                 0.1f, 0.985f, 1.015f);
    // Subsurface (wrapped diffuse) with a white scatter tint: normalised over the hemisphere the
    // integrators actually use (the former normalisation reflected up to 3.5 % too much: 1.024
    // and 1.027 for the first two radii). What is left is a loss, growing with the wrap (0.4 % to
    // 1.0 %): the specular / diffuse coupling assumes a Lambertian base and the wrapped lobe
    // sends more light to grazing angles, where the specular layer transmits less.
    for (const f32 radiusCm : {50.0f, 71.0f}) {
        addCase("WhiteSubsurface",
                scene::MaterialBuilder{}
                    .baseColor(1, 1, 1)
                    .metallic(0.0f)
                    .roughness(0.5f)
                    .subsurface(1.0f, radiusCm, 1.0f, 1.0f, 1.0f)
                    .build(),
                0.7f);
    }
    addCaseRange("WhiteSubsurfaceWide",
                 scene::MaterialBuilder{}
                     .baseColor(1, 1, 1)
                     .metallic(0.0f)
                     .roughness(0.5f)
                     .subsurface(1.0f, 150.0f, 1.0f, 1.0f, 1.0f)
                     .build(),
                 0.7f, 0.98f, 1.01f);

    rhi::BufferDesc caseBufDesc{};
    caseBufDesc.size = cases.size() * sizeof(FurnaceTestCase);
    caseBufDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                        rhi::BufferUsage::TransferDst;
    caseBufDesc.memory = rhi::MemoryUsage::CpuToGpu;
    auto caseBuf = device->createBuffer(caseBufDesc).takeValue();
    CYVEYL_CHECK(device->uploadBuffer(caseBuf, cases.data(), caseBufDesc.size).isOk());

    rhi::BufferDesc outBufDesc{};
    outBufDesc.size = cases.size() * sizeof(cyskalyr::Vec4);
    outBufDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                       rhi::BufferUsage::TransferSrc;
    outBufDesc.memory = rhi::MemoryUsage::GpuToCpu;
    auto outBuf = device->createBuffer(outBufDesc).takeValue();

    // The 65 536 samples of a case are drawn over sixteen submissions of 4 096 samples,
    // each a fraction of the two seconds after which Windows resets a card that does not answer
    // (one submission of everything lost the device on an RTX 3090). The shader adds its sums to
    // the results, cleared here and divided below.
    constexpr u32 kSamplesPerPass = 4096u;
    constexpr u32 kPasses = 65536u / kSamplesPerPass;
    auto* furnaceSums = static_cast<cyskalyr::Vec4*>(device->bufferInfo(outBuf).value().mappedData);
    CYVEYL_CHECK(furnaceSums != nullptr);
    std::memset(furnaceSums, 0, static_cast<usize>(outBufDesc.size));
    double longestPassMs = 0.0;
    double allPassesMs = 0.0;
    bool passesOk = true;
    for (u32 pass = 0; pass < kPasses && passesOk; ++pass) {
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        auto& cmd = *cmdRes.value();
        FurnacePushConstants pc{};
        pc.casesAddr = device->getBufferDeviceAddress(caseBuf);
        pc.outResultsAddr = device->getBufferDeviceAddress(outBuf);
        pc.caseCount = static_cast<u32>(cases.size());
        pc.passIndex = pass;
        pc.samplesPerPass = kSamplesPerPass;
        cmd.bindComputePipeline(fPipeRes.value());
        cmd.pushConstants(pc);
        cmd.dispatch((pc.caseCount + 63u) / 64u, 1u, 1u);
        const auto passStart = std::chrono::steady_clock::now();
        passesOk = device->submitAndWait(cmdRes.takeValue()).isOk();
        const double passMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - passStart).count();
        longestPassMs = std::max(longestPassMs, passMs);
        allPassesMs += passMs;
    }
    CYVEYL_CHECK(passesOk);
    std::printf("[INFO] Furnace: %u cases, %u passes of %u samples, %.1f ms in all, longest pass %.1f ms\n",
                static_cast<u32>(cases.size()), kPasses, kSamplesPerPass, allPassesMs, longestPassMs);
    // A submission stays far from the two seconds of the reset.
    CYVEYL_CHECK(longestPassMs < 1000.0);

    f32 maxFurnaceErr = 0.0f;
    for (usize i = 0; i < cases.size(); ++i) {
        const cyskalyr::Vec4 total = furnaceSums[i];
        CYVEYL_CHECK(total.w == static_cast<f32>(kSamplesPerPass * kPasses));
        const f32 count = total.w > 0.0f ? total.w : 1.0f;
        const f32 rgb[3] = {total.x / count, total.y / count, total.z / count};
        f32 err = 0.0f;
        for (const f32 c : rgb) {
            err = std::max(err, std::abs(c - 1.0f));
        }
        if (err > maxFurnaceErr) {
            maxFurnaceErr = err;
        }
        std::printf("[INFO] Furnace %-24s (r=%.2f m=%.0f t=%.2f sw=%.2f NdotV=%.2f) => "
                    "(%.4f, %.4f, %.4f) expected [%.2f, %.2f]\n",
                    caseNames[i], cases[i].material.baseParams.y, cases[i].material.baseParams.x,
                    cases[i].material.diffuseAndSubsurface.y, cases[i].material.specularColorWeight.w,
                    cases[i].NdotV, rgb[0], rgb[1], rgb[2], caseMin[i], caseMax[i]);
        for (const f32 c : rgb) {
            CYVEYL_CHECK(c >= caseMin[i] && c <= caseMax[i]);
        }
        // White furnace must be grey: channels may only differ by Monte Carlo noise
        CYVEYL_CHECK(std::abs(rgb[0] - rgb[1]) < 0.005f && std::abs(rgb[1] - rgb[2]) < 0.005f);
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
    auto sphereAsset = cyprisme::cookMesh(makeSphere(85.0f, 20, 28), cookCfg).takeValue().asset;
    auto floorAsset = cyprisme::cookMesh(makePlane(800.0f), cookCfg).takeValue().asset;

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

    CYVEYL_CHECK(gpuScene.addInstance({mFloor, {0.0, 0.0, -100.0}, cyskalyr::Quat::identity(),
                                       {1, 1, 1}, matFloor})
                     .hasValue());
    CYVEYL_CHECK(gpuScene.addInstance({mSphere, {0.0, -160.0, 0.0}, cyskalyr::Quat::identity(),
                                       {1, 1, 1}, matGold})
                     .hasValue());
    CYVEYL_CHECK(gpuScene.addInstance({mSphere, {0.0, 0.0, 0.0}, cyskalyr::Quat::identity(),
                                       {1, 1, 1}, matCoatedRed})
                     .hasValue());
    CYVEYL_CHECK(gpuScene.addInstance({mSphere, {0.0, 160.0, 0.0}, cyskalyr::Quat::identity(),
                                       {1, 1, 1}, matEmissive})
                     .hasValue());

    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.35f, 0.45f, 0.85f};
    sun.color = {1.0f, 0.96f, 0.90f};
    sun.intensity = 4.0f;
    gpuScene.addLight(sun);

    scene::LightDesc fill{};
    fill.type = scene::LightType::Point;
    fill.worldPos = {-250.0, -200.0, 250.0};
    fill.color = {0.7f, 0.85f, 1.0f};
    fill.intensity = 8.0f;
    fill.range = 1500.0f;
    gpuScene.addLight(fill);

    constexpr u32 kW = 256u;
    constexpr u32 kH = 256u;
    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-520.0, 0.0, 120.0}, {0.0, 0.0, -10.0});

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
