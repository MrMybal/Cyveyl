#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>
#include <cyprisme/cook/MeshCleaner.h>
#include <cyprisme/cook/OmmBuilder.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] AdvancedMaterialsVolumetricsRtRegression.cpp:%d: %s\n", line,
                     expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices,
                             cyprisme::SurfaceFlags flags = cyprisme::SurfaceFlags::DefaultOpaque) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            // Poles along +Z (v = 0 at the top pole).
            const float sx = -cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float sy = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float sz = cyskalyr::cos(phi);
            m.positions.push_back({sx * radius, sy * radius, sz * radius});
            m.normals.push_back({sx, sy, sz});
            m.uv0.push_back({u * 2.0f, v * 2.0f});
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
    m.materials.push_back({"Sphere", flags, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// Vertical quad in the YZ plane facing -X (towards a camera looking down +X): half width along
// Y (right), half height along Z (up), in centimetres; u runs along +Y, v along +Z.
cyprisme::RawMesh makeQuadYZ(float halfW, float halfH, cyprisme::SurfaceFlags flags) {
    cyprisme::RawMesh m;
    m.positions = {
        {0.0f, -halfW, -halfH},
        {0.0f, +halfW, -halfH},
        {0.0f, +halfW, +halfH},
        {0.0f, -halfW, +halfH},
    };
    m.normals = {{-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}};
    m.uv0 = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    m.indices = {0, 2, 1, 0, 3, 2};
    m.materials.push_back({"Quad", flags, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

// Horizontal floor at Z = 0 facing +Z: half extents along X (forward) and Y (right), in
// centimetres; u runs along +Y, v along -X.
cyprisme::RawMesh makeFloor(float halfX, float halfY) {
    cyprisme::RawMesh m;
    m.positions = {
        {+halfX, -halfY, 0.0f},
        {+halfX, +halfY, 0.0f},
        {-halfX, +halfY, 0.0f},
        {-halfX, -halfY, 0.0f},
    };
    m.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    m.uv0 = {{0, 0}, {8, 0}, {8, 8}, {0, 8}};
    m.indices = {0, 1, 2, 0, 2, 3};
    m.materials.push_back({"Floor", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

std::vector<cyveyl::u8> readbackRgba8(cyveyl::rhi::Device& device, cyveyl::rhi::TextureHandle tex,
                                      cyveyl::Extent2D ext) {
    const cyveyl::u64 bytes = static_cast<cyveyl::u64>(ext.width) * ext.height * 4ull;
    cyveyl::rhi::BufferDesc rbDesc{};
    rbDesc.size = bytes;
    rbDesc.usage = cyveyl::rhi::BufferUsage::TransferDst;
    rbDesc.memory = cyveyl::rhi::MemoryUsage::GpuToCpu;
    rbDesc.debugName = "V03Readback";
    auto rb = device.createBuffer(rbDesc).takeValue();

    auto cmd = device.beginCommandList(cyveyl::rhi::QueueType::Graphics).takeValue();
    cyveyl::rhi::BarrierBatch b{};
    cyveyl::rhi::TextureBarrierDesc tb{};
    tb.texture = tex;
    tb.srcStage = cyveyl::rhi::PipelineStage::AllCommands;
    tb.srcAccess = cyveyl::rhi::AccessFlags::MemoryWrite;
    tb.dstStage = cyveyl::rhi::PipelineStage::Transfer;
    tb.dstAccess = cyveyl::rhi::AccessFlags::TransferRead;
    tb.oldLayout = cyveyl::rhi::TextureLayout::General;
    tb.newLayout = cyveyl::rhi::TextureLayout::TransferSrc;
    b.textureBarriers.push_back(tb);
    cmd->pipelineBarrier(b);
    cyveyl::rhi::BufferTextureCopyRegion region{};
    region.textureExtent = {ext.width, ext.height, 1u};
    cmd->copyTextureToBuffer(tex, cyveyl::rhi::TextureLayout::TransferSrc, rb, region);
    cyveyl::rhi::BarrierBatch b2{};
    tb.srcStage = cyveyl::rhi::PipelineStage::Transfer;
    tb.srcAccess = cyveyl::rhi::AccessFlags::TransferRead;
    tb.dstStage = cyveyl::rhi::PipelineStage::AllCommands;
    tb.dstAccess = cyveyl::rhi::AccessFlags::MemoryWrite;
    tb.oldLayout = cyveyl::rhi::TextureLayout::TransferSrc;
    tb.newLayout = cyveyl::rhi::TextureLayout::General;
    b2.textureBarriers.push_back(tb);
    cmd->pipelineBarrier(b2);
    (void)device.submitAndWait(std::move(cmd));

    std::vector<cyveyl::u8> px(static_cast<cyveyl::usize>(bytes));
    (void)device.readBuffer(rb, px.data(), px.size());
    device.destroyBuffer(rb);
    return px;
}

double computePsnr(const std::vector<cyveyl::u8>& a, const std::vector<cyveyl::u8>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double mse = 0.0;
    const cyveyl::usize n = a.size() / 4u;
    for (cyveyl::usize i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            const double d = static_cast<double>(a[i * 4u + c]) - static_cast<double>(b[i * 4u + c]);
            mse += d * d;
        }
    }
    mse /= static_cast<double>(n * 3u);
    if (mse < 1e-6) return 99.0;
    return 10.0 * cyskalyr::log10((255.0 * 255.0) / mse);
}

double computeStdDev(const std::vector<cyveyl::u8>& img) {
    const cyveyl::usize n = img.size() / 4u;
    double sum = 0.0, sumSq = 0.0;
    for (cyveyl::usize i = 0; i < n; ++i) {
        const double l = 0.2126 * img[i * 4u] + 0.7152 * img[i * 4u + 1u] + 0.0722 * img[i * 4u + 2u];
        sum += l;
        sumSq += l * l;
    }
    const double mean = sum / std::max<double>(1.0, static_cast<double>(n));
    return cyskalyr::sqrt(std::max(0.0, sumSq / std::max<double>(1.0, static_cast<double>(n)) - mean * mean));
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylAdvancedV03Regression";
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
    const auto& caps = device->capabilities();

    std::printf("[V03] GPU: %s | CLAS=%d (maxGeomIdx=%u) | OMM=%d (maxSubdiv=%u) | SER=%d\n",
                caps.deviceName.c_str(), static_cast<int>(caps.hasClusterAccelerationStructure),
                caps.maxClusterGeometryIndex, static_cast<int>(caps.hasOpacityMicromap),
                caps.maxOpacity2StateSubdivisionLevel,
                static_cast<int>(caps.hasShaderExecutionReordering));

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    CYVEYL_CHECK(renderer.initialize(*device, shaderSys, {srcRoot / "shaders", spvRoot, 512u}).isOk());

    constexpr u32 kW = 160u;
    constexpr u32 kH = 120u;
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

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;

    auto sphereAsset = cyprisme::cookMesh(makeSphere(78.0f, 24, 36), cookCfg).takeValue().asset;
    auto wallAsset =
        cyprisme::cookMesh(makeQuadYZ(280.0f, 220.0f, cyprisme::SurfaceFlags::DefaultOpaque), cookCfg)
            .takeValue()
            .asset;

    // Cook alpha-tested foliage quad + real Cyprisme Opacity Micromap (OMM) data!
    const auto rawFoliage = makeQuadYZ(85.0f, 85.0f, cyprisme::SurfaceFlags::AlphaMasked);
    auto foliageAsset = cyprisme::cookMesh(rawFoliage, cookCfg).takeValue().asset;
    {
        // Build a 64x64 circular leaf alpha mask (opaque center disc r<0.32, transparent corners)
        constexpr u32 kMaskSz = 64u;
        std::vector<u8> alphaBuf(kMaskSz * kMaskSz, 0u);
        for (u32 y = 0u; y < kMaskSz; ++y) {
            for (u32 x = 0u; x < kMaskSz; ++x) {
                const f32 u = (static_cast<f32>(x) + 0.5f) / static_cast<f32>(kMaskSz) - 0.5f;
                const f32 v = (static_cast<f32>(y) + 0.5f) / static_cast<f32>(kMaskSz) - 0.5f;
                alphaBuf[y * kMaskSz + x] = (u * u + v * v < 0.32f * 0.32f) ? 255u : 0u;
            }
        }
        auto cleanRes = cyprisme::cleanMesh(rawFoliage);
        CYVEYL_CHECK(cleanRes.hasValue());
        if (cleanRes) {
            cyprisme::AlphaTextureView alphaView{};
            alphaView.alphaData = alphaBuf.data();
            alphaView.width = kMaskSz;
            alphaView.height = kMaskSz;
            alphaView.pixelStride = 1u;
            alphaView.rowPitch = kMaskSz;
            cyprisme::OmmBuildSettings ommCfg{};
            ommCfg.stateMode = 2u;
            ommCfg.maxSubdivisionLevel = 3u;
            auto ommRes =
                cyprisme::buildOpacityMicromaps(cleanRes.value(), {&alphaView, 1u}, ommCfg);
            CYVEYL_CHECK(ommRes.hasValue());
            if (ommRes) {
                foliageAsset.ommData = std::move(ommRes.value());
            }
        }
    }
    CYVEYL_CHECK(!foliageAsset.ommData.empty());

    // =========================================================================
    // PART A & B: Hardware CLAS + Hardware OMM + Refractive Glass (Beer-Lambert) + SSS
    // =========================================================================
    {
        scene::TextureManager texMgr(*device);
        CYVEYL_CHECK(texMgr.initialize().isOk());
        const u32 samp = texMgr.defaultPbrSamplerIndex();
        auto checkerTex =
            texMgr.createCheckerboardAlbedo(128u, 8u, {245, 240, 230, 255}, {210, 40, 35, 255})
                .takeValue();
        auto leafTex = texMgr.createAlphaCutoutMask(128u, {45, 185, 55}).takeValue();

        scene::GpuScene advScene(*device);
        auto mWall = advScene.uploadAsset(wallAsset, "BackdropWall").takeValue();
        auto mSphere = advScene.uploadAsset(sphereAsset, "AdvSphere").takeValue();
        auto mFoliage = advScene.uploadAsset(foliageAsset, "OmmFoliage").takeValue();

        const u32 matWall = advScene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(1.0f, 1.0f, 1.0f)
                .roughness(0.65f)
                .albedoTexture(texMgr.bindlessIndex(checkerTex), samp)
                .build());
        const u32 matEmeraldGlass = advScene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(1.0f, 1.0f, 1.0f)
                .roughness(0.06f)
                .ior(1.52f)
                .transmission(1.0f, 0.18f, 0.90f, 0.65f, 110.0f)
                .flags(cyprisme::SurfaceFlags::Translucent)
                .build());
        const u32 matSssWax = advScene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(0.92f, 0.80f, 0.68f)
                .roughness(0.42f)
                .subsurface(0.85f, 85.0f, 1.0f, 0.32f, 0.18f)
                .build());
        const u32 matFoliage = advScene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(1.0f, 1.0f, 1.0f)
                .roughness(0.5f)
                .flags(cyprisme::SurfaceFlags::AlphaMasked)
                .alphaCutoff(0.5f)
                .albedoTexture(texMgr.bindlessIndex(leafTex), samp)
                .build());

        (void)advScene.addInstance({mWall, {150.0, 0.0, 0.0}, {}, {1, 1, 1}, matWall});
        (void)advScene.addInstance({mSphere, {-85.0, -110.0, 0.0}, {}, {1.25f, 1.25f, 1.25f}, matEmeraldGlass});
        (void)advScene.addInstance({mSphere, {-25.0, 15.0, 0.0}, {}, {1, 1, 1}, matSssWax});
        (void)advScene.addInstance({mFoliage, {-35.0, +135.0, 0.0}, {}, {1, 1, 1}, matFoliage});

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.75f, 0.35f, 0.65f};
        sun.color = {1.0f, 0.97f, 0.92f};
        sun.intensity = 3.4f;
        advScene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(0.95f, kW, kH, 10.0f);
        cam.lookAt({-400.0, 0.0, 10.0}, {0.0, 0.0, 0.0});

        renderer::RenderSettings rs{};
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableBloom = false;
        rs.enableGtao = false;
        rs.enableShadows = false;
        rs.enableScreenSpaceRefraction = true;
        rs.mode = renderer::RenderMode::RasterPure;

        // 1. Raster Pure + Ordered Screen-Space Refraction (Beer-Lambert) + SSS
        CYVEYL_CHECK(renderer.renderFrame(advScene, cam, rt, rs).isOk());
        const auto imgRasterRefract = readbackRgba8(*device, outTex, {kW, kH});
        CYVEYL_CHECK(computeStdDev(imgRasterRefract) > 12.0);

        // Compare Raster Screen-Space Refraction vs disabling refraction -> must differ visibly
        rs.enableScreenSpaceRefraction = false;
        CYVEYL_CHECK(renderer.renderFrame(advScene, cam, rt, rs).isOk());
        const auto imgRasterNoRefract = readbackRgba8(*device, outTex, {kW, kH});
        const double ssrDiffPsnr = computePsnr(imgRasterRefract, imgRasterNoRefract);
        CYVEYL_CHECK(ssrDiffPsnr < 28.0);
        rs.enableScreenSpaceRefraction = true;

        // 2. Hybrid & Offline Ground-Truth Path Tracing (Beer-Lambert Refraction + Hardware CLAS + Hardware OMM!)
        if (caps.hasRayQuery) {
            renderer.resetTemporalHistory();
            rs.mode = renderer::RenderMode::Hybrid;
            CYVEYL_CHECK(renderer.renderFrame(advScene, cam, rt, rs).isOk());
            const auto imgHybrid = readbackRgba8(*device, outTex, {kW, kH});
            CYVEYL_CHECK(computeStdDev(imgHybrid) > 12.0);

            const auto rtStats = renderer.rtScene()->stats();
            std::printf("[V03] RtScene: blas=%u clasHwBlas=%u ommHwBlas=%u clasClusters=%u\n",
                        rtStats.blasCount, rtStats.clasHardwareBlasCount,
                        rtStats.ommHardwareBlasCount, rtStats.clasClusterCount);
            if (caps.hasClusterAccelerationStructure) {
                CYVEYL_CHECK(rtStats.clasHardwareBlasCount >= 1u);
            }
            if (caps.hasOpacityMicromap) {
                CYVEYL_CHECK(rtStats.ommHardwareBlasCount >= 1u);
            }

            // Offline Ground-Truth PT (16 spp) comparing Emerald Glass vs Clear Glass Beer-Lambert absorption
            renderer.resetTemporalHistory();
            rs.mode = renderer::RenderMode::PathTraceOffline;
            rs.maxBounces = 6u;
            for (u32 s = 0u; s < 16u; ++s) {
                rs.resetAccumulation = (s == 0u);
                CYVEYL_CHECK(renderer.renderFrame(advScene, cam, rt, rs).isOk());
            }
            const auto imgPtEmerald = readbackRgba8(*device, outTex, {kW, kH});
            CYVEYL_CHECK(computeStdDev(imgPtEmerald) > 12.0);

            // Switch to Clear Glass (minimal Beer-Lambert absorption) and assert measurable difference
            advScene.updateMaterial(
                matEmeraldGlass,
                scene::MaterialBuilder{}
                    .baseColor(1.0f, 1.0f, 1.0f)
                    .roughness(0.06f)
                    .ior(1.52f)
                    .transmission(1.0f, 0.98f, 0.98f, 0.98f, 110.0f)
                    .flags(cyprisme::SurfaceFlags::Translucent)
                    .build());
            renderer.resetTemporalHistory();
            for (u32 s = 0u; s < 16u; ++s) {
                rs.resetAccumulation = (s == 0u);
                CYVEYL_CHECK(renderer.renderFrame(advScene, cam, rt, rs).isOk());
            }
            const auto imgPtClear = readbackRgba8(*device, outTex, {kW, kH});
            const double glassBeerPsnr = computePsnr(imgPtEmerald, imgPtClear);
            std::printf("[V03] Glass & SSS: RasterSSR_diff=%.2f dB | PT_EmeraldVsClear=%.2f dB\n",
                        ssrDiffPsnr, glassBeerPsnr);
            CYVEYL_CHECK(glassBeerPsnr < 32.0);
        }

        texMgr.shutdown();
        advScene.clear();
    }

    // =========================================================================
    // PART C: 4-Cascade CSM Shadows + Froxel Volumetric Fog + Volumetric Clouds
    // =========================================================================
    {
        auto floorAsset = cyprisme::cookMesh(makeFloor(6000.0f, 6000.0f), cookCfg).takeValue().asset;
        auto bigSphereAsset = cyprisme::cookMesh(makeSphere(150.0f, 16, 24), cookCfg).takeValue().asset;

        scene::GpuScene outScene(*device);
        auto mFloor = outScene.uploadAsset(floorAsset, "OutdoorFloor").takeValue();
        auto mOccl = outScene.uploadAsset(bigSphereAsset, "CascadeOccluder").takeValue();

        const u32 matGround = outScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.55f, 0.56f, 0.52f).roughness(0.85f).build());
        const u32 matPillar = outScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.38f, 0.42f, 0.48f).roughness(0.55f).build());

        (void)outScene.addInstance({mFloor, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, matGround});
        // Tall side-lit pillars in Cascade 0 (~600 cm) and Cascade 1 (~1800 cm) casting long shadows across
        // open floor. Non-uniform scales are per local axis (X forward, Y right, Z up).
        (void)outScene.addInstance({mOccl, {500.0, +350.0, 220.0}, {}, {1.8f, 0.8f, 2.2f}, matPillar});
        (void)outScene.addInstance({mOccl, {1600.0, +650.0, 350.0}, {}, {2.5f, 1.2f, 3.5f}, matPillar});

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.12f, 0.85f, 0.42f};
        sun.color = {1.0f, 0.95f, 0.86f};
        sun.intensity = 4.5f;
        outScene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-350.0, -150.0, 500.0}, {800.0, -100.0, 0.0});

        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableBloom = false;
        rs.enableGtao = false;

        // 1. CSM 4 Cascades on vs off
        rs.enableShadows = true;
        CYVEYL_CHECK(renderer.renderFrame(outScene, cam, rt, rs).isOk());
        const auto imgCsmOn = readbackRgba8(*device, outTex, {kW, kH});

        rs.enableShadows = false;
        CYVEYL_CHECK(renderer.renderFrame(outScene, cam, rt, rs).isOk());
        const auto imgCsmOff = readbackRgba8(*device, outTex, {kW, kH});
        const double csmPsnr = computePsnr(imgCsmOn, imgCsmOff);
        CYVEYL_CHECK(csmPsnr < 34.0);

        // 2. Froxel Volumetric Fog (Raster CSM-shadowed + Hybrid RT-shadowed)
        rs.enableShadows = true;
        rs.enableVolumetricFog = true;
        rs.fogDensity = 0.00045f;
        rs.fogHeightFalloff = 0.0008f;
        CYVEYL_CHECK(renderer.renderFrame(outScene, cam, rt, rs).isOk());
        const auto imgFogRaster = readbackRgba8(*device, outTex, {kW, kH});
        const double fogDiffPsnr = computePsnr(imgCsmOn, imgFogRaster);
        CYVEYL_CHECK(fogDiffPsnr < 30.0);

        if (caps.hasRayQuery) {
            rs.mode = renderer::RenderMode::Hybrid;
            CYVEYL_CHECK(renderer.renderFrame(outScene, cam, rt, rs).isOk());
            const auto imgFogHybrid = readbackRgba8(*device, outTex, {kW, kH});
            CYVEYL_CHECK(computeStdDev(imgFogHybrid) > 8.0);
        }

        // 3. Volumetric Clouds coupled to SkyAndMultiScale.slang (looking upward toward sky)
        cam.lookAt({0.0, 0.0, 200.0}, {1500.0, 0.0, 800.0});
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableVolumetricFog = false;
        rs.enableVolumetricClouds = false;
        CYVEYL_CHECK(renderer.renderFrame(outScene, cam, rt, rs).isOk());
        const auto imgClearSky = readbackRgba8(*device, outTex, {kW, kH});

        rs.enableVolumetricClouds = true;
        rs.cloudCoverage = 0.65f;
        CYVEYL_CHECK(renderer.renderFrame(outScene, cam, rt, rs).isOk());
        const auto imgCloudSky = readbackRgba8(*device, outTex, {kW, kH});
        const double cloudDiffPsnr = computePsnr(imgClearSky, imgCloudSky);
        CYVEYL_CHECK(cloudDiffPsnr < 30.0);

        std::printf("[V03] CSM4_diff=%.2f dB | FroxelFog_diff=%.2f dB | VolClouds_diff=%.2f dB\n",
                    csmPsnr, fogDiffPsnr, cloudDiffPsnr);
        outScene.clear();
    }

    device->destroyTexture(outTex);
    renderer.shutdown();
    shaderSys.clear();
    (void)device->waitIdle();

    CYVEYL_CHECK(device->validationErrorCount() == 0ull);
    CYVEYL_CHECK(device->validationWarningCount() == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl Advanced v0.3 Regression FAILED (%d failures, valErrors=%llu, "
                             "valWarnings=%llu)\n",
                     gFailures, static_cast<unsigned long long>(device->validationErrorCount()),
                     static_cast<unsigned long long>(device->validationWarningCount()));
        return 1;
    }
    std::printf("Cyveyl Advanced v0.3 Regression PASSED (0 validation errors, 0 warnings)\n");
    return 0;
}
