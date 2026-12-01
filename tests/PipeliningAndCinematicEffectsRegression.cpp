#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] PipeliningAndCinematicEffectsRegression.cpp:%d: %s\n", line,
                     expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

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
    m.materials.push_back({"SphereMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// Axis-aligned box centred on the origin, half extents in centimetres along X (forward),
// Y (right) and Z (up). Front faces: cross(b - a, c - a) points out of the box.
cyprisme::RawMesh makeBox(float hx, float hy, float hz) {
    cyprisme::RawMesh m;
    const float v[8][3] = {
        {hx, -hy, -hz},  {hx, hy, -hz},  {hx, hy, hz},  {hx, -hy, hz},
        {-hx, -hy, -hz}, {-hx, hy, -hz}, {-hx, hy, hz}, {-hx, -hy, hz},
    };
    const int faces[6][4] = {
        {0, 1, 2, 3}, {5, 4, 7, 6}, {4, 0, 3, 7},
        {1, 5, 6, 2}, {3, 2, 6, 7}, {4, 5, 1, 0},
    };
    const float normals[6][3] = {
        {1, 0, 0},  {-1, 0, 0}, {0, -1, 0},
        {0, 1, 0},  {0, 0, 1},  {0, 0, -1},
    };
    for (int f = 0; f < 6; ++f) {
        const cyprisme::u32 base = static_cast<cyprisme::u32>(m.positions.size());
        for (int k = 0; k < 4; ++k) {
            const int vi = faces[f][k];
            m.positions.push_back({v[vi][0], v[vi][1], v[vi][2]});
            m.normals.push_back({normals[f][0], normals[f][1], normals[f][2]});
            m.uv0.push_back({(k == 1 || k == 2) ? 1.0f : 0.0f, (k >= 2) ? 1.0f : 0.0f});
        }
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 1u);
        m.indices.push_back(base + 2u);
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 2u);
        m.indices.push_back(base + 3u);
    }
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// Horizontal square at Z = 0 (half size in centimetres), facing +Z.
cyprisme::RawMesh makeFloor(float halfSize) {
    cyprisme::RawMesh m;
    m.positions = {{halfSize, -halfSize, 0.0f},
                   {halfSize, halfSize, 0.0f},
                   {-halfSize, halfSize, 0.0f},
                   {-halfSize, -halfSize, 0.0f}};
    m.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    m.uv0 = {{0, 0}, {4, 0}, {4, 4}, {0, 4}};
    m.indices = {0, 1, 2, 0, 2, 3};
    m.materials.push_back({"FloorMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

double computePsnr(const std::vector<cyveyl::u8>& a, const std::vector<cyveyl::u8>& b) {
    double mse = 0.0;
    const std::size_t pxCount = a.size() / 4u;
    for (std::size_t i = 0; i < pxCount; ++i) {
        for (int c = 0; c < 3; ++c) {
            const double diff =
                (static_cast<double>(a[i * 4u + c]) - static_cast<double>(b[i * 4u + c])) / 255.0;
            mse += diff * diff;
        }
    }
    mse /= static_cast<double>(pxCount * 3u);
    return (mse <= 1e-12) ? 99.0 : (10.0 * cyskalyr::log10(1.0 / mse));
}

double computeMeanLum(const std::vector<cyveyl::u8>& img) {
    double sum = 0.0;
    const std::size_t pxCount = img.size() / 4u;
    for (std::size_t i = 0; i < pxCount; ++i) {
        sum += (0.2126 * img[i * 4u] + 0.7152 * img[i * 4u + 1u] + 0.0722 * img[i * 4u + 2u]) /
               255.0;
    }
    return sum / static_cast<double>(pxCount);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylPipeliningCinematicV05";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) return 1;
    auto device = devRes.takeValue();

    shader::ShaderSystem shaderSys(device.get());
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    CYVEYL_CHECK(
        renderer.initialize(*device, shaderSys, {srcRoot / "shaders", spvRoot, 512u}).isOk());

    scene::TextureManager texMgr(*device);
    CYVEYL_CHECK(texMgr.initialize().isOk());

    constexpr u32 kW = 256u;
    constexpr u32 kH = 256u;
    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;

    rhi::TextureHandle targets[3]{};
    for (int i = 0; i < 3; ++i) {
        targets[i] = device->createTexture(outDesc).takeValue();
    }

    rhi::BufferDesc rbDesc{};
    rbDesc.size = static_cast<u64>(kW) * kH * 4ull;
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.registerBindless = false;
    auto rbBuf = device->createBuffer(rbDesc).takeValue();

    auto makeRt = [&](rhi::TextureHandle tex) {
        renderer::RenderTargetDesc rt{};
        rt.colorTarget = tex;
        rt.extent = {kW, kH};
        rt.format = rhi::Format::RGBA8_UNORM;
        rt.finalLayout = rhi::TextureLayout::TransferSrc;
        return rt;
    };

    auto readback = [&](rhi::TextureHandle tex) -> std::vector<u8> {
        CYVEYL_CHECK(renderer.flushInFlightFrames().isOk());
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmdRes.value()->copyTextureToBuffer(tex, rhi::TextureLayout::TransferSrc, rbBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
        std::vector<u8> out(static_cast<usize>(rbDesc.size));
        std::memcpy(out.data(), device->bufferInfo(rbBuf).value().mappedData, out.size());
        return out;
    };

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;
    auto sphereAsset = cyprisme::cookMesh(makeSphere(75.0f, 20, 32), cookCfg).takeValue().asset;
    auto floorAsset = cyprisme::cookMesh(makeFloor(1200.0f), cookCfg).takeValue().asset;
    auto pillarAsset = cyprisme::cookMesh(makeBox(35.0f, 35.0f, 150.0f), cookCfg).takeValue().asset;

    scene::GpuScene scene(*device);
    auto mSphere = scene.uploadAsset(sphereAsset, "Sphere").takeValue();
    auto mFloor = scene.uploadAsset(floorAsset, "Floor").takeValue();
    auto mPillar = scene.uploadAsset(pillarAsset, "Pillar").takeValue();

    const u32 matFloor = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.72f, 0.72f, 0.72f).roughness(0.75f).build());
    const u32 matChrome = scene.addMaterial(scene::MaterialBuilder{}
                                                .baseColor(0.95f, 0.95f, 0.96f)
                                                .metallic(1.0f)
                                                .roughness(0.14f)
                                                .build());
    const u32 matRed = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.85f, 0.16f, 0.12f).roughness(0.35f).build());
    const u32 matBlue = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.14f, 0.38f, 0.88f).roughness(0.40f).build());

    (void)scene.addInstance({mFloor, {0.0, 0.0, -80.0}, {}, {1, 1, 1}, matFloor});
    (void)scene.addInstance({mSphere, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, matChrome});
    (void)scene.addInstance({mSphere, {350.0, -220.0, 0.0}, {}, {1, 1, 1}, matRed});
    (void)scene.addInstance({mSphere, {350.0, +220.0, 0.0}, {}, {1, 1, 1}, matBlue});
    (void)scene.addInstance({mPillar, {-120.0, -80.0, 70.0}, {}, {1, 1, 1}, matRed});

    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.35f, 0.4f, 0.85f};
    sun.color = {1.0f, 0.96f, 0.90f};
    sun.intensity = 2.8f;
    scene.addLight(sun);

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);

    // =========================================================================
    // TEST 1: CPU/GPU Pipelining — 3 Frames-in-Flight vs 1 Frame Synchronous
    // =========================================================================
    {
        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableAsyncCompute = true;

        constexpr u32 kFrames = 18u;
        rs.framesInFlight = 1u;
        const auto tSync0 = std::chrono::steady_clock::now();
        for (u32 f = 0u; f < kFrames; ++f) {
            const f64 a = static_cast<f64>(f) * 0.12;
            cam.lookAt({-cyskalyr::cos(a) * 450.0, cyskalyr::sin(a) * 450.0, 180.0},
                       {0.0, 0.0, 0.0});
            CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[f % 3u]), rs).isOk());
        }
        const auto tSync1 = std::chrono::steady_clock::now();
        const double syncMs = std::chrono::duration<double, std::milli>(tSync1 - tSync0).count();
        const auto imgLastSync = readback(targets[(kFrames - 1u) % 3u]);

        renderer.resetTemporalHistory();
        rs.framesInFlight = 3u;
        const auto tPipe0 = std::chrono::steady_clock::now();
        for (u32 f = 0u; f < kFrames; ++f) {
            const f64 a = static_cast<f64>(f) * 0.12;
            cam.lookAt({-cyskalyr::cos(a) * 450.0, cyskalyr::sin(a) * 450.0, 180.0},
                       {0.0, 0.0, 0.0});
            CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[f % 3u]), rs).isOk());
            CYVEYL_CHECK(renderer.lastFrameGraphStats().framesInFlightConfigured == 3u);
        }
        CYVEYL_CHECK(renderer.flushInFlightFrames().isOk());
        const auto tPipe1 = std::chrono::steady_clock::now();
        const double pipeMs = std::chrono::duration<double, std::milli>(tPipe1 - tPipe0).count();
        CYVEYL_CHECK(renderer.inFlightFrameCount() == 0u);
        const auto imgLastPipe = readback(targets[(kFrames - 1u) % 3u]);

        const double fifParity = computePsnr(imgLastSync, imgLastPipe);
        std::printf("[V05] FramesInFlight(3): %u frames | sync=%.2f ms vs pipelined=%.2f ms | "
                    "parity=%.2f dB\n",
                    kFrames, syncMs, pipeMs, fifParity);
        CYVEYL_CHECK(fifParity > 55.0);
    }

    // =========================================================================
    // TEST 2: HDRI Radiance .hdr + GPU IBL Prefiltering (Irradiance + 5-mip GGX)
    // =========================================================================
    {
        cam.lookAt({-420.0, 0.0, 120.0}, {0.0, 0.0, 0.0});
        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableShadows = false;
        rs.enableGtao = false;

        // Baseline: procedural sky without HDRI
        scene.clearLights();
        scene.clearIblEnvironment();
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgNoHdri = readback(targets[0]);

        // Generate Radiance .hdr environment (warm golden sunset), round-trip RGBE parse/write
        auto hdrTexRes = texMgr.createProceduralHdrEnvironment(
            256u, 128u, {-0.7f, -0.6f, 0.35f}, {22.0f, 11.0f, 3.5f}, {1.8f, 0.85f, 0.35f},
            {0.25f, 0.12f, 0.08f});
        CYVEYL_CHECK(hdrTexRes.hasValue());
        const u32 envBindless = texMgr.bindlessIndex(hdrTexRes.value());
        CYVEYL_CHECK(envBindless != kInvalidBindlessIndex);

        auto iblRes = renderer.buildAndBindIblEnvironment(
            scene, envBindless, texMgr.defaultPbrSamplerIndex(), 1.35f, 0.0f);
        CYVEYL_CHECK(iblRes.hasValue() && iblRes.value().valid());
        auto ibl = iblRes.takeValue();

        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgWithHdri = readback(targets[0]);
        const double iblDiff = computePsnr(imgNoHdri, imgWithHdri);
        const double iblLum = computeMeanLum(imgWithHdri);
        std::printf("[V05] HDRI IBL: diff=%.2f dB | meanLum=%.3f | specMips=%u\n", iblDiff, iblLum,
                    ibl.specularMipCount);
        CYVEYL_CHECK(iblDiff < 26.0);
        CYVEYL_CHECK(iblLum > 0.10);

        scene.clearIblEnvironment();
        renderer.destroyIblEnvironment(ibl);
    }

    // =========================================================================
    // TEST 3: Clustered 3D Light Culling (128 Local Lights) & Local Spot Shadows
    // =========================================================================
    {
        scene.clearLights();
        // Add 128 local Point lights across the scene
        for (u32 i = 0u; i < 128u; ++i) {
            scene::LightDesc pl{};
            pl.type = scene::LightType::Point;
            const f32 ang = static_cast<f32>(i) * 0.31f;
            const f32 rad = 150.0f + static_cast<f32>(i % 7u) * 65.0f;
            pl.worldPos = {150.0 - cyskalyr::sin(ang) * rad, cyskalyr::cos(ang) * rad,
                           50.0 + static_cast<f64>(i % 3u) * 60.0};
            pl.color = {(i % 3u == 0u) ? 1.0f : 0.3f, (i % 3u == 1u) ? 1.0f : 0.3f,
                        (i % 3u == 2u) ? 1.0f : 0.3f};
            pl.intensity = 1.4f;
            pl.range = 450.0f;
            scene.addLight(pl);
        }

        cam.lookAt({-500.0, 0.0, 220.0}, {0.0, 0.0, 0.0});
        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableShadows = false;
        rs.enableGtao = false;

        rs.enableClusteredLights = false;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgBruteForce = readback(targets[0]);

        rs.enableClusteredLights = true;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgClustered = readback(targets[0]);
        CYVEYL_CHECK(renderer.lastFrameGraphStats().usedClusteredLights);

        const double clusterParity = computePsnr(imgBruteForce, imgClustered);
        std::printf("[V05] ClusteredLights(128): parity=%.2f dB\n", clusterParity);
        CYVEYL_CHECK(clusterParity > 42.0);

        // Local Spot Light Shadow Atlas (Spot shining through pillar onto open floor)
        scene.clearLights();
        scene::LightDesc spot{};
        spot.type = scene::LightType::Spot;
        spot.worldPos = {-240.0, -260.0, 280.0};
        spot.direction = {0.38f, 0.72f, -0.58f};
        spot.color = {1.0f, 0.95f, 0.85f};
        spot.intensity = 45.0f;
        spot.range = 1800.0f;
        spot.spotInnerConeRad = 0.55f;
        spot.spotOuterConeRad = 0.85f;
        spot.castShadows = true;
        scene.addLight(spot);

        cam.lookAt({-420.0, 200.0, 360.0}, {-50.0, 0.0, -40.0});
        rs.enableShadows = true;
        rs.enableLocalShadows = false;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgSpotNoShadow = readback(targets[0]);

        rs.enableLocalShadows = true;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgSpotShadow = readback(targets[0]);
        CYVEYL_CHECK(renderer.lastFrameGraphStats().localShadowCasters == 1u);

        const double spotShadowDiff = computePsnr(imgSpotNoShadow, imgSpotShadow);
        std::printf("[V05] LocalSpotShadow: casters=%u | diff=%.2f dB\n",
                    renderer.lastFrameGraphStats().localShadowCasters, spotShadowDiff);
        CYVEYL_CHECK(spotShadowDiff < 36.0);
    }

    // =========================================================================
    // TEST 4: Projected OBB Decals + Depth of Field + Motion Blur + 3D LUT (.cube)
    // =========================================================================
    {
        scene.clearLights();
        scene.addLight(sun);
        scene.clearDecals();

        cam.lookAt({-440.0, 0.0, 240.0}, {0.0, 0.0, -30.0});
        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableShadows = true;
        rs.enableGtao = false;

        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgBase = readback(targets[0]);

        // 4A. Projected Decal on the floor
        auto checkerTex = texMgr.createCheckerboardAlbedo(128u, 4u, {255, 40, 20, 255},
                                                          {20, 220, 255, 255}, false)
                              .takeValue();
        scene::DecalDesc dec{};
        dec.worldPos = {0.0, 0.0, -80.0};
        // Decals project along their local +Z (up): this one lies on the floor.
        dec.size = {600.0f, 600.0f, 200.0f};
        dec.baseColorAndOpacity = {1.0f, 1.0f, 1.0f, 0.95f};
        dec.albedoTexIndex = texMgr.bindlessIndex(checkerTex);
        dec.samplerIndex = texMgr.defaultPbrSamplerIndex();
        dec.roughnessOverride = 0.25f;
        scene.addDecal(dec);

        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgDecal = readback(targets[0]);
        const double decalDiff = computePsnr(imgBase, imgDecal);
        CYVEYL_CHECK(decalDiff < 30.0);

        // 4B. Physical Depth of Field (focus near, blur far spheres)
        rs.enableDepthOfField = true;
        rs.dofFocusDistance = 200.0f;
        rs.dofApertureFStop = 1.4f;
        rs.dofFocalLengthMm = 85.0f;
        rs.dofMaxBlurPixels = 14.0f;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgDof = readback(targets[0]);
        const double dofDiff = computePsnr(imgDecal, imgDof);
        CYVEYL_CHECK(dofDiff < 34.0);
        rs.enableDepthOfField = false;

        // 4C. Velocity Motion Blur (pan camera between frames)
        cam.lookAt({-440.0, 0.0, 240.0}, {0.0, 0.0, -30.0});
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        cam.lookAt({-440.0, 95.0, 240.0}, {0.0, 40.0, -30.0});
        rs.enableMotionBlur = false;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgNoMb = readback(targets[0]);

        // Repeat exact same pan with Motion Blur enabled
        cam.lookAt({-440.0, 0.0, 240.0}, {0.0, 0.0, -30.0});
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        cam.lookAt({-440.0, 95.0, 240.0}, {0.0, 40.0, -30.0});
        rs.enableMotionBlur = true;
        rs.motionBlurStrength = 2.0f;
        rs.motionBlurMaxPixels = 28.0f;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgMb = readback(targets[0]);
        const double mbDiff = computePsnr(imgNoMb, imgMb);
        CYVEYL_CHECK(mbDiff < 34.0);
        rs.enableMotionBlur = false;

        // 4D. 3D Color Grading LUT (Preset + Adobe .cube text parser)
        auto warmLut = texMgr.createColorGradingLut(16u, scene::ColorGradingPreset::WarmFilmic)
                           .takeValue();
        // Also build & parse a synthetic 8^3 Adobe .cube LUT inverting R/B tint slightly
        std::ostringstream cube;
        cube << "# Cyveyl v0.5 Test LUT\nLUT_3D_SIZE 8\n";
        for (int b = 0; b < 8; ++b) {
            for (int g = 0; g < 8; ++g) {
                for (int r = 0; r < 8; ++r) {
                    const float rf = static_cast<float>(r) / 7.0f;
                    const float gf = static_cast<float>(g) / 7.0f;
                    const float bf = static_cast<float>(b) / 7.0f;
                    cube << (rf * 0.7f + 0.15f) << " " << (gf * 0.9f) << " "
                         << std::min(1.0f, bf * 1.25f) << "\n";
                }
            }
        }
        const std::string cubeStr = cube.str();
        u32 parsedCubeSize = 0u;
        auto cubeLut = texMgr.loadCubeLutFromMemory(
            std::span<const u8>(reinterpret_cast<const u8*>(cubeStr.data()), cubeStr.size()),
            parsedCubeSize, "TestCubeLut");
        CYVEYL_CHECK(cubeLut.hasValue() && parsedCubeSize == 8u);

        rs.colorGradingLutIndex = texMgr.bindlessIndex(warmLut);
        rs.colorGradingLutSize = 16u;
        rs.colorGradingLutStrength = 1.0f;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, makeRt(targets[0]), rs).isOk());
        const auto imgLut = readback(targets[0]);
        const double lutDiff = computePsnr(imgNoMb, imgLut);
        CYVEYL_CHECK(lutDiff < 28.0);

        std::printf("[V05] Cinematic: Decal_diff=%.2f dB | DoF_diff=%.2f dB | "
                    "MotionBlur_diff=%.2f dB | Lut3D_diff=%.2f dB (cube=%u^3)\n",
                    decalDiff, dofDiff, mbDiff, lutDiff, parsedCubeSize);
    }

    CYVEYL_CHECK(renderer.flushInFlightFrames().isOk());
    for (int i = 0; i < 3; ++i) {
        device->destroyTexture(targets[i]);
    }
    device->destroyBuffer(rbBuf);
    renderer.shutdown();
    texMgr.shutdown();
    scene.clear();
    shaderSys.clear();
    (void)device->waitIdle();

    CYVEYL_CHECK(device->validationErrorCount() == 0ull);
    CYVEYL_CHECK(device->validationWarningCount() == 0ull);

    if (gFailures == 0) {
        std::printf("Cyveyl Pipelining & Cinematic Effects v0.5 Regression PASSED (0 validation "
                    "errors, 0 warnings)\n");
        return 0;
    }
    std::fprintf(stderr, "Cyveyl Pipelining & Cinematic Effects v0.5 Regression FAILED (%d checks)\n",
                 gFailures);
    return 1;
}
