#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>
#include <cyprisme/cook/Writer.h>
#include <cyprisme/runtime/DynamicRefit.h>
#include <cyprisme/runtime/Reader.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] StreamingAndLwcRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

cyprisme::RawMesh makeHiResSphere(float radius, int stacks, int slices) {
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
    m.materials.push_back({"SphereMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// 2-bone skinned vertical cylinder (z in [-halfHeight, +halfHeight]) for GPU Compute Skinning +
// BLAS Refit tests
cyprisme::RawMesh makeSkinnedCylinder(float radius, float halfHeight, int rings, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;

    cyprisme::SkeletonBone b0{};
    b0.name = "Root";
    b0.parentIndex = -1;
    cyprisme::SkeletonBone b1{};
    b1.name = "Upper";
    b1.parentIndex = 0;
    m.skeleton = {b0, b1};

    for (int i = 0; i <= rings; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(rings);
        const float z = -halfHeight + t * (2.0f * halfHeight);
        // Smooth blend from bone 0 (bottom) to bone 1 (top)
        const float w1 = std::clamp((t - 0.25f) / 0.5f, 0.0f, 1.0f);
        const float w0 = 1.0f - w1;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            // theta = 90 deg faces -X (towards a camera looking down +X).
            const float nx = -cyskalyr::sin(theta);
            const float ny = cyskalyr::cos(theta);
            m.positions.push_back({nx * radius, ny * radius, z});
            m.normals.push_back({nx, ny, 0.0f});
            m.uv0.push_back({u, t});
            m.skinBoneIndices.push_back({0u, 1u, 0u, 0u});
            m.skinBoneWeights.push_back({w0, w1, 0.0f, 0.0f});
        }
    }
    const int stride = slices + 1;
    for (int i = 0; i < rings; ++i) {
        for (int j = 0; j < slices; ++j) {
            const cyprisme::u32 a = static_cast<cyprisme::u32>(i * stride + j);
            const cyprisme::u32 b = static_cast<cyprisme::u32>((i + 1) * stride + j);
            const cyprisme::u32 c = static_cast<cyprisme::u32>((i + 1) * stride + j + 1);
            const cyprisme::u32 d = static_cast<cyprisme::u32>(i * stride + j + 1);
            // Clockwise seen from outside: cross(b - a, c - a) points outward.
            m.indices.push_back(a);
            m.indices.push_back(d);
            m.indices.push_back(c);
            m.indices.push_back(a);
            m.indices.push_back(c);
            m.indices.push_back(b);
        }
    }
    m.materials.push_back({"SkinnedMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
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

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylStreamingAndLwcRegression";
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
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    CYVEYL_CHECK(renderer.initialize(*device, shaderSys, {srcRoot / "shaders", spvRoot, 512u}).isOk());

    scene::StreamingManager streamer;
    CYVEYL_CHECK(streamer.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot).isOk());

    scene::SkeletalRefitPipeline skinRefit;
    CYVEYL_CHECK(skinRefit.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot).isOk());

    constexpr u32 kW = 192u;
    constexpr u32 kH = 192u;
    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto outTex = device->createTexture(outDesc).takeValue();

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

    auto readback = [&]() -> std::vector<u8> {
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmdRes.value()->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, rbBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
        std::vector<u8> out(static_cast<usize>(rbDesc.size));
        std::memcpy(out.data(), device->bufferInfo(rbBuf).value().mappedData, out.size());
        return out;
    };

    // =========================================================================
    // TEST A: Virtualized Cyprisme DAG Streaming under Strict VRAM Budget
    // =========================================================================
    {
        cyprisme::CookSettings cookCfg{};
        cookCfg.buildClusterDag = true;
        cookCfg.targetPageSizeBytes = 12u * 1024u; // force multiple streaming pages
        cookCfg.buildRtMetadata = true;

        auto cooked = cyprisme::cookMesh(makeHiResSphere(120.0f, 40, 64), cookCfg);
        CYVEYL_CHECK(cooked.hasValue());
        auto bytesRes = cyprisme::writeCyprismeToMemory(cooked.value().asset);
        CYVEYL_CHECK(bytesRes.hasValue());
        auto serialized = bytesRes.takeValue();

        cyprisme::ReadOptions rootOnlyOpts{};
        rootOnlyOpts.loadAllPages = false;
        rootOnlyOpts.loadRootPageOnly = true;
        auto rootAssetRes = cyprisme::readCyprismeFromMemory(
            cyprisme::ByteSpan{serialized.data(), serialized.size()}, rootOnlyOpts);
        CYVEYL_CHECK(rootAssetRes.hasValue());
        auto rootAsset = rootAssetRes.takeValue();

        u64 totalPageBytes = 0ull;
        for (const auto& p : rootAsset.pageTable) {
            totalPageBytes += p.uncompressedSize;
        }
        const u64 rootBytes =
            rootAsset.pageTable.empty() ? 16384ull : rootAsset.pageTable[0].uncompressedSize;
        // Strict budget: holds Root Page 0 + ~50% of remaining pages to force streaming & LRU
        const u64 strictBudget = std::max(rootBytes * 2ull, totalPageBytes / 2ull);

        scene::GpuScene streamScene(*device);
        auto meshH = streamScene.uploadAsset(rootAsset, "StreamedHiResSphere").takeValue();
        const u32 matIdx = streamScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.35f, 0.65f, 0.90f).roughness(0.35f).build());
        const cyskalyr::DVec3 meshPos{0.0, 0.0, 0.0};
        (void)streamScene.addInstance({meshH, meshPos, {}, {1, 1, 1}, matIdx});

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.4f, 0.5f, 0.8f};
        sun.intensity = 3.5f;
        streamScene.addLight(sun);

        cyprisme::PageStreamerConfig sCfg{};
        sCfg.budgetBytes = strictBudget;
        sCfg.maxLoadsPerFrame = 2u;
        CYVEYL_CHECK(
            streamer.registerStreamedMesh(streamScene, meshH, std::move(rootAsset),
                                          std::move(serialized), sCfg)
                .isOk());

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;

        // Move camera from far -> close across 6 frames to trigger DAG refinement & page streaming
        const f64 distances[6] = {2500.0, 1200.0, 500.0, 280.0, 240.0, 220.0};
        for (u32 f = 0u; f < 6u; ++f) {
            cam.lookAt({-distances[f], 0.0, 0.0}, meshPos);
            CYVEYL_CHECK(
                streamer.updateMeshStreaming(streamScene, meshH, meshPos, cam, f + 1u, 1.0f).isOk());
            CYVEYL_CHECK(renderer.renderFrame(streamScene, cam, rt, rs).isOk());
        }

        const auto st = streamer.stats(meshH);
        std::printf("[INFO] DAG Streaming: pages=%u/%u resident=%llu/%llu B loads=%u evictions=%u "
                    "cutClusters=%u gpuGroups=%u rootPinned=%d\n",
                    st.residentPages, st.totalPages, static_cast<unsigned long long>(st.residentBytes),
                    static_cast<unsigned long long>(st.budgetBytes), st.totalLoads,
                    st.totalEvictions, st.selectedClusters, st.gpuSelectedGroups,
                    static_cast<int>(st.rootPagePinned));

        CYVEYL_CHECK(st.totalPages >= 2u);
        CYVEYL_CHECK(st.rootPagePinned);
        CYVEYL_CHECK(st.residentBytes <= st.budgetBytes);
        CYVEYL_CHECK(st.totalLoads > 0u);
        CYVEYL_CHECK(st.selectedClusters > 0u);
        CYVEYL_CHECK(st.gpuSelectedGroups > 0u);

        // Shut down while the GPU cut of a last update has yet to run, behind long copies
        CYVEYL_CHECK(device->waitIdle().isOk());
        rhi::BufferDesc big{};
        big.size = 64ull << 20u;
        big.usage = rhi::BufferUsage::TransferSrc | rhi::BufferUsage::TransferDst;
        big.registerBindless = false;
        const rhi::BufferHandle from = device->createBuffer(big).takeValue();
        const rhi::BufferHandle to = device->createBuffer(big).takeValue();
        auto busy = device->beginCommandList(rhi::QueueType::Graphics).takeValue();
        for (u32 i = 0u; i < 64u; ++i) {
            busy->copyBuffer(from, to, big.size);
            rhi::BarrierBatch again{};
            again.memoryBarriers.push_back(
                {rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
                 rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite});
            busy->pipelineBarrier(again);
        }
        CYVEYL_CHECK(device->submit(std::move(busy)).hasValue());
        CYVEYL_CHECK(
            streamer.updateMeshStreaming(streamScene, meshH, meshPos, cam, 100u, 1.0f).isOk());
        device->retireBuffer(from);
        device->retireBuffer(to);
        streamer.shutdown();
        streamScene.clear();
    }

    // =========================================================================
    // TEST B: GPU Compute Skinning -> Meshlet Bounds Refit -> Dynamic BLAS Refit
    // =========================================================================
    {
        cyprisme::CookSettings skinCook{};
        skinCook.dynamicPositions = true;
        skinCook.buildClusterDag = false;
        skinCook.buildRtMetadata = true;
        auto cookedSkin = cyprisme::cookMesh(makeSkinnedCylinder(45.0f, 150.0f, 16, 20), skinCook);
        CYVEYL_CHECK(cookedSkin.hasValue());
        const auto& skinAsset = cookedSkin.value().asset;

        scene::GpuScene skinScene(*device);
        auto meshH = skinScene.uploadAsset(skinAsset, "SkinnedCylinder").takeValue();
        const u32 matIdx = skinScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.88f, 0.42f, 0.22f).roughness(0.40f).build());
        (void)skinScene.addInstance({meshH, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, matIdx});
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.5f, 0.4f, 0.8f};
        sun.intensity = 3.5f;
        skinScene.addLight(sun);

        CYVEYL_CHECK(skinRefit.registerSkinnedMesh(skinScene, meshH).isOk());

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-520.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

        renderer::RenderSettings rs{};
        rs.mode = device->capabilities().hasRayQuery ? renderer::RenderMode::Hybrid
                                                     : renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;

        // Render initial pose first so RtScene builds the updatable BLAS
        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(skinScene, cam, rt, rs).isOk());
        const auto imgPose0 = readback();

        // Animate upper bone bending 0 -> 45 degrees & verify GPU skinning == CPU evaluatePageSkinning
        std::vector<u8> imgPoseFinal;
        f32 maxGpuVsCpuErr = 0.0f;
        u32 boundsViolations = 0u;
        for (int step = 1; step <= 4; ++step) {
            const f32 angle = static_cast<f32>(step) * 0.22f; // up to ~50 deg bend
            // Bends the top towards -Y (the screen's left): rotation about -X by -angle.
            const cyskalyr::Quat qBend =
                cyskalyr::Quat::fromAxisAngle(cyskalyr::Vec3{-1.0f, 0.0f, 0.0f}, -angle);
            const cyskalyr::Mat4 bones[2] = {
                cyskalyr::Mat4::identity(),
                cyskalyr::Mat4::fromTRS({0.0f, 35.0f * cyskalyr::sin(angle), 0.0f}, qBend, {1.0f, 1.0f, 1.0f}),
            };

            CYVEYL_CHECK(
                skinRefit.evaluateAndRefit(skinScene, renderer.rtScene(), meshH, bones).isOk());
            CYVEYL_CHECK(renderer.renderFrame(skinScene, cam, rt, rs).isOk());

            if (step == 4) {
                imgPoseFinal = readback();
                // Cross-check GPU deformed vertices against Cyprisme CPU evaluatePageSkinning
                auto gpuPos = skinRefit.readbackDeformedPositions(meshH).takeValue();
                std::vector<cyskalyr::Vec3> cpuPos(skinAsset.pages[0].vertexCount);
                cyprisme::evaluatePageSkinning(skinAsset, skinAsset.pages[0], bones, cpuPos);
                for (usize i = 0; i < cpuPos.size() && i < gpuPos.size(); ++i) {
                    const f32 dx = gpuPos[i].x - cpuPos[i].x;
                    const f32 dy = gpuPos[i].y - cpuPos[i].y;
                    const f32 dz = gpuPos[i].z - cpuPos[i].z;
                    maxGpuVsCpuErr = std::max(maxGpuVsCpuErr, cyskalyr::sqrt(dx * dx + dy * dy + dz * dz));
                }

                // Verify GPU refitted bounding spheres tightly enclose all deformed vertices
                auto gpuBounds = skinRefit.readbackRefittedBounds(meshH).takeValue();
                const auto& page = skinAsset.pages[0];
                for (usize mi = 0; mi < page.meshlets.size() && mi < gpuBounds.size(); ++mi) {
                    const auto& m = page.meshlets[mi];
                    const auto& bs = gpuBounds[mi].boundingSphere;
                    for (u32 k = 0u; k < m.vertexCount; ++k) {
                        const u32 vi = page.meshletVertices[m.vertexOffset + k];
                        const f32 dx = gpuPos[vi].x - bs.x;
                        const f32 dy = gpuPos[vi].y - bs.y;
                        const f32 dz = gpuPos[vi].z - bs.z;
                        if (cyskalyr::sqrt(dx * dx + dy * dy + dz * dz) > bs.w + 0.1f) {
                            ++boundsViolations;
                        }
                    }
                }
            }
        }

        const double poseDiffPsnr = computePsnr(imgPose0, imgPoseFinal);
        std::printf("[INFO] GPU Skinning + BLAS Refit: maxGpuVsCpuErr=%.6f boundsViolations=%u "
                    "pose0VsPose4_PSNR=%.2f dB\n",
                    maxGpuVsCpuErr, boundsViolations, poseDiffPsnr);
        CYVEYL_CHECK(maxGpuVsCpuErr < 0.5f); // cm
        CYVEYL_CHECK(boundsViolations == 0u);
        CYVEYL_CHECK(poseDiffPsnr < 30.0); // mesh visibly bent and RT/Raster updated!

        skinRefit.shutdown();
        skinScene.clear();
        if (renderer.rtScene()) {
            renderer.rtScene()->clear();
        }
    }

    // =========================================================================
    // TEST C: LWC Precision at 10^8 km (1e13 cm) + Multi-Scale Planetary Composition
    // =========================================================================
    {
        cyprisme::CookSettings cookCfg{};
        cookCfg.buildRtMetadata = true;
        auto craftAsset = cyprisme::cookMesh(makeHiResSphere(100.0f, 16, 24), cookCfg).takeValue().asset;

        scene::GpuScene lwcScene(*device);
        auto mCraft = lwcScene.uploadAsset(craftAsset, "OrbitalProbe").takeValue();
        const u32 matHull = lwcScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.88f, 0.85f, 0.78f).metallic(0.85f).roughness(0.25f).build());
        auto instH = lwcScene.addInstance({mCraft, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, matHull}).takeValue();

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.6f, 0.6f, 0.5f};
        sun.color = {1.0f, 0.96f, 0.90f};
        sun.intensity = 4.0f;
        lwcScene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);

        renderer::RenderSettings rs{};
        rs.mode = device->capabilities().hasRayQuery ? renderer::RenderMode::Hybrid
                                                     : renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableBloom = false;
        rs.enableMultiScaleAtmosphere = false;

        // 1. Deterministic Pure Raster bit-exact parity: Origin vs 10^8 km (1e13 cm)
        auto rsDet = rs;
        rsDet.mode = renderer::RenderMode::RasterPure;
        renderer.resetTemporalHistory();
        lwcScene.updateInstanceTransform(instH, {0.0, 0.0, 0.0}, cyskalyr::Quat::identity(), {1, 1, 1});
        cam.lookAt({-420.0, 0.0, 40.0}, {0.0, 0.0, 0.0});
        CYVEYL_CHECK(renderer.renderFrame(lwcScene, cam, rt, rsDet).isOk());
        const auto imgDetOrigin = readback();

        const cyskalyr::DVec3 deepSpaceOrigin{-8.0e12, 1.0e13, -5.0e12};
        renderer.resetTemporalHistory();
        lwcScene.updateInstanceTransform(instH, deepSpaceOrigin, cyskalyr::Quat::identity(), {1, 1, 1});
        cam.lookAt({deepSpaceOrigin.x - 420.0, deepSpaceOrigin.y, deepSpaceOrigin.z + 40.0},
                   deepSpaceOrigin);
        CYVEYL_CHECK(renderer.renderFrame(lwcScene, cam, rt, rsDet).isOk());
        const auto imgDet1e8Km = readback();
        const double lwcDetPsnr = computePsnr(imgDetOrigin, imgDet1e8Km);

        // 2. Hybrid RT TLAS camera-relative parity: Origin vs 10^8 km (1e13 cm)
        renderer.resetTemporalHistory();
        lwcScene.updateInstanceTransform(instH, {0.0, 0.0, 0.0}, cyskalyr::Quat::identity(), {1, 1, 1});
        cam.lookAt({-420.0, 0.0, 40.0}, {0.0, 0.0, 0.0});
        CYVEYL_CHECK(renderer.renderFrame(lwcScene, cam, rt, rs).isOk());
        const auto imgAtOrigin = readback();

        renderer.resetTemporalHistory();
        lwcScene.updateInstanceTransform(instH, deepSpaceOrigin, cyskalyr::Quat::identity(), {1, 1, 1});
        cam.lookAt({deepSpaceOrigin.x - 420.0, deepSpaceOrigin.y, deepSpaceOrigin.z + 40.0},
                   deepSpaceOrigin);
        CYVEYL_CHECK(renderer.renderFrame(lwcScene, cam, rt, rs).isOk());
        const auto imgAt1e8Km = readback();

        const double lwcHybridPsnr = computePsnr(imgAtOrigin, imgAt1e8Km);
        std::printf("[INFO] LWC Zero-Jitter (Origin vs 10^8 km = 1e13 cm): RasterPSNR=%.2f dB | "
                    "HybridRT_PSNR=%.2f dB\n",
                    lwcDetPsnr, lwcHybridPsnr);
        CYVEYL_CHECK(lwcDetPsnr > 60.0);     // Sub-0.25/255 RMS (zero visible jitter!) at 10^8 km
        CYVEYL_CHECK(lwcHybridPsnr > 35.0);  // Same camera-relative RT TLAS (only RNG seed differs)

        // 3. Multi-Scale Planetary & Orbital Atmosphere Composition at 10^8 km from world origin!
        // Earth-sized planet (R = 6,371 km) positioned 400 km below the orbital probe!
        scene::PlanetaryBodyDesc earth{};
        earth.enabled = true;
        earth.radius = 637100000.0;
        earth.atmosphereHeight = 12000000.0f;
        earth.worldPos = {deepSpaceOrigin.x + 250000000.0, deepSpaceOrigin.y,
                          deepSpaceOrigin.z - (637100000.0 + 40000000.0)};
        lwcScene.setPlanetaryBody(earth);

        auto rsOrbit = rs;
        rsOrbit.enableMultiScaleAtmosphere = true;
        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(lwcScene, cam, rt, rsOrbit).isOk());
        const auto imgOrbital = readback();
        const double orbitLum = computeMeanLum(imgOrbital);
        std::printf("[INFO] Multi-Scale Orbital Composition @ 10^8 km: meanLum=%.3f\n", orbitLum);
        CYVEYL_CHECK(orbitLum > 0.03 && orbitLum < 0.95);

        lwcScene.clear();
    }

    device->destroyBuffer(rbBuf);
    device->destroyTexture(outTex);
    renderer.shutdown();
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
        std::fprintf(stderr, "Cyveyl StreamingAndLwcRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl StreamingAndLwcRegression PASSED\n");
    return 0;
}
