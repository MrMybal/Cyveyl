#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>
#include <cyprisme/cook/Writer.h>
#include <cyprisme/runtime/Asset.h>
#include <cyprisme/runtime/Reader.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

#define CYVEYL_CHECK(expr)                                                                         \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr);                 \
            ++gFailures;                                                                           \
        }                                                                                          \
    } while (0)

// Axis-aligned box centred on the origin, half extents in centimetres along X (forward),
// Y (right) and Z (up). Front faces: cross(b - a, c - a) points out of the box.
cyprisme::RawMesh makeBox(float hx, float hy, float hz) {
    cyprisme::RawMesh m;
    struct Face {
        cyskalyr::Vec3 n;
        cyskalyr::Vec3 p[4];
    };
    const Face faces[6] = {
        {{-1, 0, 0}, {{-hx, -hy, -hz}, {-hx, hy, -hz}, {-hx, hy, hz}, {-hx, -hy, hz}}},
        {{1, 0, 0}, {{hx, hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {hx, hy, hz}}},
        {{0, 1, 0}, {{-hx, hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}, {-hx, hy, hz}}},
        {{0, -1, 0}, {{hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, -hy, hz}, {hx, -hy, hz}}},
        {{0, 0, 1}, {{-hx, -hy, hz}, {-hx, hy, hz}, {hx, hy, hz}, {hx, -hy, hz}}},
        {{0, 0, -1}, {{hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz}, {-hx, -hy, -hz}}},
    };
    for (const auto& f : faces) {
        const cyveyl::u32 base = static_cast<cyveyl::u32>(m.positions.size());
        const cyskalyr::Vec2 uvs[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int i = 0; i < 4; ++i) {
            m.positions.push_back(f.p[i]);
            m.normals.push_back(f.n);
            m.uv0.push_back(uvs[i]);
        }
        m.indices.push_back(base + 0);
        m.indices.push_back(base + 2);
        m.indices.push_back(base + 1);
        m.indices.push_back(base + 0);
        m.indices.push_back(base + 3);
        m.indices.push_back(base + 2);
    }
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// UV sphere of radius r (centimetres), poles along +Z. Front faces: cross(b - a, c - a) outward.
cyprisme::RawMesh makeSphere(float r, cyveyl::u32 stacks, cyveyl::u32 slices) {
    cyprisme::RawMesh m;
    constexpr float kPi = 3.14159265358979323846f;
    for (cyveyl::u32 y = 0; y <= stacks; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (cyveyl::u32 x = 0; x <= slices; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            const cyskalyr::Vec3 n{-cyskalyr::sin(phi) * cyskalyr::sin(theta),
                                   cyskalyr::sin(phi) * cyskalyr::cos(theta), cyskalyr::cos(phi)};
            m.positions.push_back(n * r);
            m.normals.push_back(n);
            m.uv0.push_back({u, v});
        }
    }
    const cyveyl::u32 stride = slices + 1u;
    for (cyveyl::u32 y = 0; y < stacks; ++y) {
        for (cyveyl::u32 x = 0; x < slices; ++x) {
            const cyveyl::u32 i0 = y * stride + x;
            const cyveyl::u32 i1 = i0 + 1u;
            const cyveyl::u32 i2 = i0 + stride;
            const cyveyl::u32 i3 = i2 + 1u;
            m.indices.push_back(i0);
            m.indices.push_back(i2);
            m.indices.push_back(i1);
            m.indices.push_back(i1);
            m.indices.push_back(i2);
            m.indices.push_back(i3);
        }
    }
    m.materials.push_back({"SphereMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

std::vector<cyveyl::u8> readbackRgba8(cyveyl::rhi::Device& device, cyveyl::rhi::TextureHandle tex,
                                      cyveyl::Extent2D ext) {
    const cyveyl::u64 bytes = static_cast<cyveyl::u64>(ext.width) * ext.height * 4ull;
    cyveyl::rhi::BufferDesc bd{};
    bd.size = bytes;
    bd.usage = cyveyl::rhi::BufferUsage::TransferDst;
    bd.memory = cyveyl::rhi::MemoryUsage::GpuToCpu;
    bd.registerBindless = false;
    bd.debugName = "V06Test.Readback";
    auto buf = device.createBuffer(bd).takeValue();

    auto cmd = device.beginCommandList().takeValue();
    cyveyl::rhi::BufferTextureCopyRegion reg{};
    reg.textureExtent = {ext.width, ext.height, 1u};
    cmd->copyTextureToBuffer(tex, cyveyl::rhi::TextureLayout::TransferSrc, buf, reg);
    (void)device.submitAndWait(std::move(cmd));

    std::vector<cyveyl::u8> out(static_cast<cyveyl::usize>(bytes));
    (void)device.readBuffer(buf, out.data(), bytes);
    device.destroyBuffer(buf);
    return out;
}

double computePsnr(const std::vector<cyveyl::u8>& a, const std::vector<cyveyl::u8>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double mse = 0.0;
    for (cyveyl::usize i = 0; i < a.size(); i += 4) {
        for (int c = 0; c < 3; ++c) {
            const double d = static_cast<double>(a[i + c]) - static_cast<double>(b[i + c]);
            mse += d * d;
        }
    }
    mse /= static_cast<double>((a.size() / 4) * 3);
    if (mse <= 1e-9) return 99.0;
    return 10.0 * cyskalyr::log10((255.0 * 255.0) / mse);
}

double computeStdDev(const std::vector<cyveyl::u8>& img) {
    if (img.empty()) return 0.0;
    const double n = static_cast<double>(img.size() / 4);
    double sum = 0.0;
    double sumSq = 0.0;
    for (cyveyl::usize i = 0; i < img.size(); i += 4) {
        const double lum = 0.2126 * img[i] + 0.7152 * img[i + 1] + 0.0722 * img[i + 2];
        sum += lum;
        sumSq += lum * lum;
    }
    const double mean = sum / n;
    return cyskalyr::sqrt(std::max(0.0, sumSq / n - mean * mean));
}

} // namespace

int main() {
    using namespace cyveyl;
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylNextGenV06Regression";
    devDesc.enableValidation = true;
    devDesc.headless = true;

    cyveyl::test::applyValidationPolicy(devDesc);

    auto devRes = rhi::createVulkanDevice(devDesc);

    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {

        return cyveyl::test::kSkipExitCode;

    }
    CYVEYL_CHECK(devRes.isOk());
    if (!devRes) return 1;
    auto device = devRes.takeValue();
    const auto& caps = device->capabilities();

    const std::filesystem::path srcShaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
    const std::filesystem::path spvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);

    shader::ShaderSystem shaderSys(device.get());
    shaderSys.addDefaultIncludeDir(srcShaders);
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcShaders;
    rDesc.precompiledSpvDir = spvDir;
    rDesc.shadowMapResolution = 512u;
    CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());

    constexpr u32 kW = 320u;
    constexpr u32 kH = 180u;
    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    outDesc.debugName = "V06Test.OutLdr";
    auto outTex = device->createTexture(outDesc).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.initialLayout = rhi::TextureLayout::Undefined;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;
    auto floorAsset = cyprisme::cookMesh(makeBox(4000.0f, 4000.0f, 25.0f), cookCfg).takeValue().asset;
    auto sphereAsset = cyprisme::cookMesh(makeSphere(75.0f, 12, 18), cookCfg).takeValue().asset;
    auto grassBladeAsset = cyprisme::cookMesh(makeBox(14.0f, 14.0f, 70.0f), cookCfg).takeValue().asset;
    auto pillarAsset = cyprisme::cookMesh(makeBox(120.0f, 80.0f, 300.0f), cookCfg).takeValue().asset;

    // =========================================================================
    // PART A: Massive GPU Indirect Instancing (100,000 instances, 100% GPU-culled + Wind)
    // =========================================================================
    {
        scene::GpuScene scene(*device);
        auto mFloor = scene.uploadAsset(floorAsset, "TerrainFloor").takeValue();
        auto mGrass = scene.uploadAsset(grassBladeAsset, "GrassCluster").takeValue();

        const u32 matSoil = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.28f, 0.24f, 0.18f).roughness(0.9f).build());
        const u32 matGrass = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.22f, 0.62f, 0.18f).roughness(0.65f).build());
        const u32 matGrassWarm = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.45f, 0.58f, 0.16f).roughness(0.70f).build());

        (void)scene.addInstance({mFloor, {0.0, 0.0, -25.0}, {}, {1, 1, 1}, matSoil});

        // Build 100,000 compact instances spread over a 200m x 200m field (most outside frustum/dist!)
        constexpr u32 kGridSide = 317u; // 317 * 317 = 100,489 instances -> slice to 100,000
        constexpr u32 kTotalInst = 100000u;
        std::vector<scene::CompactInstanceData> compact(kTotalInst);
        for (u32 i = 0u; i < kTotalInst; ++i) {
            const u32 gy = i % kGridSide;
            const u32 gx = i / kGridSide;
            const f32 fx = (158.0f - static_cast<f32>(gx)) * 65.0f; // forward (cm)
            const f32 fy = (static_cast<f32>(gy) - 158.0f) * 65.0f; // right (cm)
            scene::CompactInstanceData ci{};
            ci.posOffset = {fx, fy, 55.0f};
            ci.scale = 0.75f + 0.45f * static_cast<f32>((i * 2654435761u) & 255u) / 255.0f;
            ci.yawRad = static_cast<f32>(i & 63u) * 0.1f;
            ci.pitchRad = 0.0f;
            ci.materialOverride = ((i % 3u) == 0u) ? matGrassWarm : matGrass;
            ci.seed = i * 747796405u + 1u;
            compact[i] = ci;
        }

        scene::MassiveInstanceBatchDesc batchDesc{};
        batchDesc.mesh = mGrass;
        batchDesc.batchOrigin = {0.0, 0.0, 0.0};
        batchDesc.materialIndex = matGrass;
        batchDesc.maxDrawDistance = 2800.0f;
        batchDesc.lod1Distance = 1400.0f;
        batchDesc.windStrength = 0.35f;
        batchDesc.windFrequency = 3.0f;
        batchDesc.debugName = "MassiveGrassField_100k";
        CYVEYL_CHECK(scene.addMassiveInstanceBatch(batchDesc, compact).isOk());

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.3f, 0.5f, 0.85f};
        sun.color = {1.0f, 0.96f, 0.88f};
        sun.intensity = 4.0f;
        scene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-600.0, 0.0, 320.0}, {800.0, 0.0, 80.0});

        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableBloom = false;
        rs.enableGtao = false;
        rs.enableShadows = false;

        renderer.resetTemporalHistory();
        scene.setAnimationTime(0.0f);
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk()); // 2nd frame exercises Hi-Z!
        const auto mStats = renderer.readMassiveInstancingStats();
        const auto imgWind0 = readbackRgba8(*device, outTex, {kW, kH});

        scene.setAnimationTime(1.1f);
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        const auto imgWind1 = readbackRgba8(*device, outTex, {kW, kH});
        const double windPsnr = computePsnr(imgWind0, imgWind1);

        std::printf("[V06] MassiveInstancing: processed=%u | visible=%u | frustDistCulled=%u | "
                    "hizCulled=%u | windAnim_diff=%.2f dB\n",
                    mStats.processedInstances, mStats.visibleInstances,
                    mStats.frustumOrDistanceCulled, mStats.hizCulled, windPsnr);

        CYVEYL_CHECK(mStats.processedInstances == kTotalInst);
        CYVEYL_CHECK(mStats.visibleInstances > 50u && mStats.visibleInstances < 10000u);
        CYVEYL_CHECK(mStats.frustumOrDistanceCulled > 80000u);
        CYVEYL_CHECK(computeStdDev(imgWind0) > 8.0);
        CYVEYL_CHECK(windPsnr < 38.0);
        scene.clear();
    }

    // =========================================================================
    // PART A1b: More visible instances than the limit: counted, and all drawn once it is raised
    // =========================================================================
    {
        constexpr u32 kSide = 200u;
        constexpr u32 kField = kSide * kSide;
        scene::GpuScene scene(*device);
        const auto mesh = scene.uploadAsset(
            cyprisme::cookMesh(makeBox(6.0f, 6.0f, 6.0f), cookCfg).takeValue().asset, "Tile");
        scene::MassiveInstanceBatchDesc desc{};
        desc.mesh = mesh.value();
        desc.materialIndex = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.9f, 0.4f, 0.1f).roughness(0.8f).build());
        std::vector<scene::CompactInstanceData> tiles(kField);
        for (u32 i = 0u; i < kField; ++i) {
            tiles[i].posOffset = {(static_cast<f32>(i % kSide) - 99.5f) * 20.0f,
                                  (static_cast<f32>(i / kSide) - 99.5f) * 20.0f, 0.0f};
        }
        CYVEYL_CHECK(scene.addMassiveInstanceBatch(desc, tiles).isOk());
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.3f, 0.5f, 0.85f};
        sun.intensity = 4.0f;
        scene.addLight(sun);
        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-100.0, 0.0, 5000.0}, {0.0, 0.0, 0.0});
        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableBloom = false;
        rs.enableGtao = false;

        auto shoot = [&] {
            CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
            return readbackRgba8(*device, outTex, {kW, kH});
        };
        CYVEYL_CHECK(scene.maxVisibleMassiveInstances() ==
                     scene::GpuScene::kMaxVisibleMassiveInstances);
        renderer.resetTemporalHistory();
        (void)shoot();
        const auto few = renderer.readMassiveInstancingStats();
        scene.setMaxVisibleMassiveInstances(kField);
        renderer.resetTemporalHistory();
        const auto first = shoot();
        const auto all = renderer.readMassiveInstancingStats();
        const auto second = shoot();
        std::printf("[V06] %u visible instances: %u drawn, %u dropped (shadow maps %u, %u); limit "
                    "raised: %u drawn, %u dropped (%u, %u)\n",
                    kField, few.visibleInstances, few.droppedInstances, few.shadowInstances,
                    few.droppedShadowInstances, all.visibleInstances, all.droppedInstances,
                    all.shadowInstances, all.droppedShadowInstances);
        CYVEYL_CHECK(few.visibleInstances == scene::GpuScene::kMaxVisibleMassiveInstances);
        CYVEYL_CHECK(few.visibleInstances + few.droppedInstances == kField);
        CYVEYL_CHECK(all.visibleInstances == kField && all.droppedInstances == 0u);
        CYVEYL_CHECK(all.droppedShadowInstances == 0u);
        CYVEYL_CHECK(first == second); // nothing missing, so nothing that flickers
        scene.clear();
    }

    // =========================================================================
    // PART A2: Massive batches vs mesh bounds away from the pivot, rollbackTo(), stale mesh
    //          handles and streamed mesh swaps
    // =========================================================================
    {
        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableBloom = false;
        rs.enableGtao = false;
        rs.enableShadows = false;

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.3f, 0.5f, 0.85f};
        sun.intensity = 4.0f;

        // --- 1. A box 12 m above its pivot: the pivot is far below the view, the box is in it.
        cyprisme::RawMesh raisedBox = makeBox(40.0f, 40.0f, 40.0f);
        for (auto& p : raisedBox.positions) {
            p.z += 1200.0f;
        }
        auto raisedAsset = cyprisme::cookMesh(raisedBox, cookCfg).takeValue().asset;

        scene::GpuScene scene(*device);
        auto mFloor = scene.uploadAsset(floorAsset, "A2Floor").takeValue();
        const u32 matSoil = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.28f, 0.24f, 0.18f).roughness(0.9f).build());
        const u32 matBox = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.90f, 0.15f, 0.10f).roughness(0.5f).build());
        (void)scene.addInstance({mFloor, {0.0, 0.0, -25.0}, {}, {1, 1, 1}, matSoil});
        scene.addLight(sun);

        const auto beforeRaised = scene.checkpoint();
        auto mRaised = scene.uploadAsset(raisedAsset, "RaisedBox").takeValue();
        constexpr u32 kRowCount = 8u;
        std::vector<scene::CompactInstanceData> row(kRowCount);
        for (u32 i = 0u; i < kRowCount; ++i) {
            row[i].posOffset = {0.0f, (static_cast<f32>(i) - 3.5f) * 160.0f, 0.0f};
            row[i].scale = 1.0f;
            row[i].materialOverride = matBox;
            row[i].seed = i + 1u;
        }
        scene::MassiveInstanceBatchDesc rowDesc{};
        rowDesc.mesh = mRaised;
        rowDesc.batchOrigin = {0.0, 0.0, 0.0};
        rowDesc.materialIndex = matBox;
        rowDesc.maxDrawDistance = 6000.0f;
        rowDesc.lod1Distance = 5000.0f;
        rowDesc.debugName = "RaisedBoxRow";
        CYVEYL_CHECK(scene.addMassiveInstanceBatch(rowDesc, row).isOk());

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-900.0, 0.0, 1200.0}, {0.0, 0.0, 1200.0});
        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        const auto rowStats = renderer.readMassiveInstancingStats();
        const auto imgRow = readbackRgba8(*device, outTex, {kW, kH});
        CYVEYL_CHECK(rowStats.processedInstances == kRowCount);
        CYVEYL_CHECK(rowStats.visibleInstances == kRowCount);

        // --- 2. rollbackTo() drops the mesh: its batch goes with it, its handle dies.
        scene.rollbackTo(beforeRaised);
        CYVEYL_CHECK(scene.massiveBatchCount() == 0u);
        CYVEYL_CHECK(!scene.isMeshAlive(mRaised));
        CYVEYL_CHECK(scene.isMeshAlive(mFloor));
        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        const auto imgNoRow = readbackRgba8(*device, outTex, {kW, kH});
        const double rowPsnr = computePsnr(imgRow, imgNoRow);
        CYVEYL_CHECK(rowPsnr < 36.0); // the boxes were drawn

        // --- 3. Another mesh takes the slot: the old handle must not reach it.
        auto mReused = scene.uploadAsset(sphereAsset, "ReusesTheSlot").takeValue();
        CYVEYL_CHECK(mReused.index == mRaised.index);
        CYVEYL_CHECK(!(mReused == mRaised));
        CYVEYL_CHECK(scene.isMeshAlive(mReused) && !scene.isMeshAlive(mRaised));
        CYVEYL_CHECK(scene.meshUid(mRaised) == 0ull && scene.meshUid(mReused) != 0ull);
        CYVEYL_CHECK(!scene.addInstance({mRaised, {0.0, 0.0, 300.0}, {}, {1, 1, 1}, matBox}).hasValue());
        CYVEYL_CHECK(!scene.addMassiveInstanceBatch(rowDesc, row).isOk());
        CYVEYL_CHECK(scene.addInstance({mReused, {0.0, 0.0, 1200.0}, {}, {1, 1, 1}, matBox}).hasValue());
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        scene.clear();

        // --- 4. A streamed mesh in a batch: after its pages changed, the batch draws the same
        //        meshlets as a batch created on the final mesh.
        cyprisme::CookSettings pagedCfg = cookCfg;
        pagedCfg.targetPageSizeBytes = 8u * 1024u;
        auto paged = cyprisme::cookMesh(makeSphere(75.0f, 32, 48), pagedCfg).takeValue().asset;
        const auto pagedBytes = cyprisme::writeCyprismeToMemory(paged).takeValue();
        const cyprisme::ByteSpan pagedSpan{pagedBytes.data(), pagedBytes.size()};
        cyprisme::ReadOptions rootOnly{};
        rootOnly.loadAllPages = false;
        rootOnly.loadRootPageOnly = true;
        const auto pagedRoot = cyprisme::readCyprismeFromMemory(pagedSpan, rootOnly).takeValue();
        const auto pagedFull = cyprisme::readCyprismeFromMemory(pagedSpan).takeValue();
        CYVEYL_CHECK(pagedFull.pages.size() >= 2u && pagedRoot.pages.size() == 1u);

        std::vector<scene::CompactInstanceData> balls(6u);
        for (u32 i = 0u; i < 6u; ++i) {
            balls[i].posOffset = {0.0f, (static_cast<f32>(i) - 2.5f) * 190.0f, 0.0f};
            balls[i].scale = 1.0f;
            balls[i].materialOverride = matBox;
            balls[i].seed = i + 1u;
        }
        auto buildBallScene = [&](scene::GpuScene& s, const cyprisme::CyprismeAsset& first) {
            auto mesh = s.uploadAsset(first, "PagedBall").takeValue();
            (void)s.addMaterial(scene::MaterialBuilder{}.baseColor(0.3f, 0.3f, 0.3f).build());
            const u32 mat = s.addMaterial(
                scene::MaterialBuilder{}.baseColor(0.90f, 0.15f, 0.10f).roughness(0.5f).build());
            scene::MassiveInstanceBatchDesc d{};
            d.mesh = mesh;
            d.materialIndex = mat;
            d.maxDrawDistance = 6000.0f;
            d.lod1Distance = 5000.0f;
            d.debugName = "PagedBallRow";
            for (auto& b : balls) {
                b.materialOverride = mat;
            }
            CYVEYL_CHECK(s.addMassiveInstanceBatch(d, balls).isOk());
            s.addLight(sun);
            return mesh;
        };
        scene::GpuScene swapped(*device);
        const auto mSwapped = buildBallScene(swapped, pagedRoot);
        CYVEYL_CHECK(swapped.updateStreamedMesh(mSwapped, pagedFull, "PagedBallFull").isOk());
        scene::GpuScene direct(*device);
        (void)buildBallScene(direct, pagedFull);

        cam.lookAt({-700.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(direct, cam, rt, rs).isOk());
        CYVEYL_CHECK(renderer.renderFrame(direct, cam, rt, rs).isOk());
        const auto imgDirect = readbackRgba8(*device, outTex, {kW, kH});
        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(swapped, cam, rt, rs).isOk());
        CYVEYL_CHECK(renderer.renderFrame(swapped, cam, rt, rs).isOk());
        const auto imgSwapped = readbackRgba8(*device, outTex, {kW, kH});
        const double swapPsnr = computePsnr(imgDirect, imgSwapped);
        CYVEYL_CHECK(computeStdDev(imgDirect) > 8.0);
        CYVEYL_CHECK(swapPsnr > 45.0);

        std::printf("[V06] Massive batches: raisedVisible=%u/%u rowVsRollback=%.2f dB | "
                    "streamedSwapVsDirect=%.2f dB\n",
                    rowStats.visibleInstances, kRowCount, rowPsnr, swapPsnr);
        swapped.clear();
        direct.clear();
    }

    // =========================================================================
    // PART B: Paged Virtual Shadow Maps (VSM) & Analytical LTC Rectangular Area Lights
    // =========================================================================
    {
        scene::GpuScene scene(*device);
        auto mFloor = scene.uploadAsset(floorAsset, "VsmFloor").takeValue();
        auto mPillar = scene.uploadAsset(pillarAsset, "VsmPillar").takeValue();
        auto mSphere = scene.uploadAsset(sphereAsset, "LtcSphere").takeValue();

        const u32 matFloor = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.62f, 0.62f, 0.60f).roughness(0.32f).build());
        const u32 matPillar = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.35f, 0.38f, 0.42f).roughness(0.6f).build());
        const u32 matGloss = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.75f, 0.72f, 0.68f).roughness(0.18f).metallic(0.25f).build());

        (void)scene.addInstance({mFloor, {0.0, 0.0, -25.0}, {}, {1, 1, 1}, matFloor});
        (void)scene.addInstance({mPillar, {500.0, 250.0, 250.0}, {}, {2.2f, 1.2f, 1.2f}, matPillar});
        (void)scene.addInstance({mPillar, {1200.0, 550.0, 300.0}, {}, {2.8f, 1.5f, 1.5f}, matPillar});
        (void)scene.addInstance({mSphere, {450.0, -150.0, 75.0}, {}, {1, 1, 1}, matGloss});

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.15f, 0.85f, 0.45f};
        sun.color = {1.0f, 0.96f, 0.88f};
        sun.intensity = 4.5f;
        scene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-400.0, -200.0, 450.0}, {500.0, 0.0, 50.0});

        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableBloom = false;
        rs.enableGtao = false;
        rs.enableShadows = true;
        rs.enableVirtualShadowMaps = true;

        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        const auto vsmStats = renderer.readVsmStats();
        const auto imgVsmOn = readbackRgba8(*device, outTex, {kW, kH});
        CYVEYL_CHECK(renderer.lastFrameGraphStats().usedVirtualShadowMaps);

        rs.enableShadows = true;
        rs.enableVirtualShadowMaps = false;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        const auto imgCsmOn = readbackRgba8(*device, outTex, {kW, kH});

        rs.enableShadows = false;
        rs.enableVirtualShadowMaps = false;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        const auto imgNoShadow = readbackRgba8(*device, outTex, {kW, kH});
        const double vsmDiffPsnr = computePsnr(imgVsmOn, imgNoShadow);
        const double csmDiffPsnr = computePsnr(imgCsmOn, imgNoShadow);
        const double vsmVsCsmPsnr = computePsnr(imgVsmOn, imgCsmOn);

        // Analytical LTC AreaRect Light test (no sun, pure rectangular panel)
        scene.clearLights();
        rs.enableShadows = false;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        const auto imgNoLtc = readbackRgba8(*device, outTex, {kW, kH});

        scene::LightDesc areaPanel{};
        areaPanel.type = scene::LightType::AreaRect;
        areaPanel.worldPos = {350.0, -80.0, 280.0};
        areaPanel.direction = {-0.15f, 0.0f, -1.0f};
        areaPanel.color = {1.0f, 0.80f, 0.48f};
        areaPanel.intensity = 22.0f;
        areaPanel.range = 3000.0f;
        areaPanel.rectHalfWidth = 260.0f;
        areaPanel.rectHalfHeight = 140.0f;
        areaPanel.rectRollRad = 0.2f; // roll reference kept physically identical by rectLightBasis()
        scene.addLight(areaPanel);

        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        const auto imgWithLtc = readbackRgba8(*device, outTex, {kW, kH});
        const double ltcDiffPsnr = computePsnr(imgNoLtc, imgWithLtc);

        std::printf("[V06] VSM & LTC: reqPages=%u allocPhys=%u/64 draws=%u | VSM_diff=%.2f dB "
                    "(CSM=%.2f dB, VSMvsCSM=%.2f dB) | LTC_AreaRect_diff=%.2f dB\n",
                    vsmStats.requestedPages, vsmStats.allocatedPhysicalPages, vsmStats.emittedDraws,
                    vsmDiffPsnr, csmDiffPsnr, vsmVsCsmPsnr, ltcDiffPsnr);

        CYVEYL_CHECK(vsmStats.requestedPages > 0u);
        CYVEYL_CHECK(vsmStats.allocatedPhysicalPages > 0u && vsmStats.allocatedPhysicalPages <= 64u);
        CYVEYL_CHECK(vsmStats.emittedDraws > 0u);
        CYVEYL_CHECK(vsmDiffPsnr < 34.0);
        // Since 2.3.0 the ground triangles that cross the camera plane are shaded at their true
        // position (homogeneous barycentrics): the shadowed ground area grew (VSM_diff 28.8 ->
        // 18.7 dB) and with it the absolute VSM/CSM filtering difference (46.3 -> 39.5 dB).
        CYVEYL_CHECK(vsmVsCsmPsnr > 36.0);
        CYVEYL_CHECK(ltcDiffPsnr < 24.0);
        scene.clear();
    }

    // =========================================================================
    // PART C: DDGI (Dynamic Diffuse GI) + Hardware RT Pipeline & SER + Built-In Hooks
    // =========================================================================
    if (caps.hasRayQuery) {
        scene::GpuScene scene(*device);
        auto wallAsset = cyprisme::cookMesh(makeBox(600.0f, 25.0f, 400.0f), cookCfg).takeValue().asset;
        auto mFloor = scene.uploadAsset(floorAsset, "CornellFloor").takeValue();
        auto mWall = scene.uploadAsset(wallAsset, "RedWall").takeValue();
        auto mSphere = scene.uploadAsset(sphereAsset, "WhiteSphere").takeValue();

        const u32 matWhite = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.82f, 0.82f, 0.82f).roughness(0.75f).build());
        const u32 matRedWall = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.95f, 0.08f, 0.05f).roughness(0.85f).build());
        const u32 matGold = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.95f, 0.72f, 0.28f).roughness(0.22f).metallic(0.9f).build());

        (void)scene.addInstance({mFloor, {0.0, 0.0, -25.0}, {}, {1, 1, 1}, matWhite});
        (void)scene.addInstance({mWall, {400.0, -300.0, 200.0}, {}, {1, 1, 1}, matRedWall});
        (void)scene.addInstance({mSphere, {400.0, -50.0, 85.0}, {}, {1, 1, 1}, matWhite});
        (void)scene.addInstance({mSphere, {450.0, 140.0, 85.0}, {}, {1, 1, 1}, matGold});

        scene::LightDesc pt{};
        pt.type = scene::LightType::Point;
        pt.worldPos = {350.0, -120.0, 280.0};
        pt.color = {1.0f, 0.96f, 0.90f};
        pt.intensity = 18.0f;
        pt.range = 2000.0f;
        scene.addLight(pt);

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-150.0, 50.0, 200.0}, {400.0, -40.0, 90.0});

        // 1. DDGI Probe GI in Mode 1 Pure Raster (6 convergence frames) vs DDGI Off
        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableBloom = false;
        rs.enableGtao = false;
        rs.enableShadows = false;
        rs.enableDdgi = false;

        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        const auto imgDdgiOff = readbackRgba8(*device, outTex, {kW, kH});

        rs.enableDdgi = true;
        // Lower corner of the 8 (forward) x 8 (right) x 4 (up) probe grid, spanning X in
        // [-150, 900], Y in [-500, 550] and Z in [25, 475]: the same probes as before.
        rs.ddgiOriginX = -150.0f;
        rs.ddgiOriginY = -500.0f;
        rs.ddgiOriginZ = 25.0f;
        rs.ddgiProbeSpacing = 150.0f;
        rs.ddgiIntensity = 1.25f;
        rs.ddgiHysteresis = 0.75f;
        for (int f = 0; f < 6; ++f) {
            CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        }
        const auto imgDdgiOn = readbackRgba8(*device, outTex, {kW, kH});
        const double ddgiDiffPsnr = computePsnr(imgDdgiOff, imgDdgiOn);
        CYVEYL_CHECK(renderer.lastFrameGraphStats().usedDdgi);
        CYVEYL_CHECK(ddgiDiffPsnr < 30.0);

        // Also test DDGI active in Mode 2 Hybrid
        rs.mode = renderer::RenderMode::Hybrid;
        CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, rs).isOk());
        CYVEYL_CHECK(renderer.lastFrameGraphStats().usedDdgi);

        // 2. Hardware RT Pipeline (VK_KHR_ray_tracing_pipeline) + Hardware SER vs RayQuery Compute
        double hwRtParityPsnr = 0.0;
        bool hwRtActive = false;
        bool hwSerActive = false;
        if (caps.hasRayTracingPipeline) {
            renderer::RenderSettings ptRs{};
            ptRs.mode = renderer::RenderMode::PathTraceOffline;
            ptRs.maxBounces = 4u;
            ptRs.preferHardwareRtPipeline = true;
            ptRs.enableHardwareSer = true;
            renderer.resetTemporalHistory();
            for (u32 s = 0u; s < 24u; ++s) {
                ptRs.resetAccumulation = (s == 0u);
                CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, ptRs).isOk());
            }
            hwRtActive = renderer.lastFrameGraphStats().usedHardwareRtPipeline;
            hwSerActive = renderer.lastFrameGraphStats().usedHardwareSer;
            const auto imgHwRt = readbackRgba8(*device, outTex, {kW, kH});

            ptRs.preferHardwareRtPipeline = false;
            renderer.resetTemporalHistory();
            for (u32 s = 0u; s < 24u; ++s) {
                ptRs.resetAccumulation = (s == 0u);
                CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, ptRs).isOk());
            }
            const auto imgRayQuery = readbackRgba8(*device, outTex, {kW, kH});
            hwRtParityPsnr = computePsnr(imgHwRt, imgRayQuery);
            CYVEYL_CHECK(hwRtActive);
            if (caps.hasShaderExecutionReordering) {
                CYVEYL_CHECK(hwSerActive);
            }
            // HW RT and RayQuery PT now share the light model / BSDF / alpha test: measured 30.9 dB
            CYVEYL_CHECK(hwRtParityPsnr > 27.0);
        }

        // 3. Concrete SpatialTemporalUpscalerHook (0.5x renderScale -> native 1.0x)
        renderer::SpatialTemporalUpscalerHook upscaler;
        CYVEYL_CHECK(upscaler.initialize(*device, shaderSys, srcShaders, spvDir).isOk());
        renderer.setUpscalerHook(&upscaler);
        renderer::RenderSettings upRs{};
        upRs.mode = renderer::RenderMode::RasterPure;
        upRs.enableShadows = false;
        upRs.enableAutoExposure = false;
        upRs.enableBloom = false;
        upRs.enableGtao = false;
        upRs.renderScale = 0.5f; // Render at 160x90 -> upscale to 320x180!
        renderer.resetTemporalHistory();
        for (int f = 0; f < 6; ++f) {
            CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, upRs).isOk());
        }
        const auto imgUpscaled = readbackRgba8(*device, outTex, {kW, kH});
        const double upscaleParity = computePsnr(imgDdgiOff, imgUpscaled);
        CYVEYL_CHECK(upscaler.upscaledFrameCount() == 6ull);
        CYVEYL_CHECK(computeStdDev(imgUpscaled) > 10.0);
        CYVEYL_CHECK(upscaleParity > 18.0);
        renderer.setUpscalerHook(nullptr);
        upscaler.shutdown();

        // 4. Concrete JointBilateralDenoiserHook (Albedo-Demodulated Temporal + Spatial)
        renderer::JointBilateralDenoiserHook jbDenoiser;
        CYVEYL_CHECK(jbDenoiser.initialize(*device, shaderSys, srcShaders, spvDir).isOk());
        renderer.setDenoiserHook(&jbDenoiser);
        renderer::RenderSettings dnRs{};
        dnRs.mode = renderer::RenderMode::PathTraceRealtime;
        dnRs.enableSvgf = true;
        dnRs.enableTaa = false;
        dnRs.enableAutoExposure = false;
        dnRs.enableBloom = false;
        renderer.resetTemporalHistory();
        for (int f = 0; f < 6; ++f) {
            CYVEYL_CHECK(renderer.renderFrame(scene, cam, rt, dnRs).isOk());
        }
        const auto imgDenoised = readbackRgba8(*device, outTex, {kW, kH});
        CYVEYL_CHECK(jbDenoiser.denoisedFrameCount() == 6ull);
        CYVEYL_CHECK(computeStdDev(imgDenoised) > 8.0);
        renderer.setDenoiserHook(nullptr);
        jbDenoiser.shutdown();

        std::printf("[V06] DDGI & HwRT+SER & Hooks: DDGI_diff=%.2f dB | HwRT=%d SER=%d "
                    "parity=%.2f dB | Upscale0.5x=%.2f dB | JbDenoiser_frames=%llu\n",
                    ddgiDiffPsnr, hwRtActive ? 1 : 0, hwSerActive ? 1 : 0, hwRtParityPsnr,
                    upscaleParity, static_cast<unsigned long long>(6ull));
        scene.clear();
    }

    device->destroyTexture(outTex);
    renderer.shutdown();
    shaderSys.clear();
    (void)device->waitIdle();

    CYVEYL_CHECK(device->validationErrorCount() == 0ull);
    CYVEYL_CHECK(device->validationWarningCount() == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr,
                     "Cyveyl NextGen v0.6 Regression FAILED (%d failures, valErrors=%llu, "
                     "valWarnings=%llu)\n",
                     gFailures, static_cast<unsigned long long>(device->validationErrorCount()),
                     static_cast<unsigned long long>(device->validationWarningCount()));
        return 1;
    }
    std::printf(
        "Cyveyl NextGen v0.6 Regression PASSED (0 validation errors, 0 warnings)\n");
    return 0;
}
