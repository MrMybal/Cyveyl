#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <set>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] VisibilityBufferRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

cyprisme::RawMesh makeUvSphere(float radius, int stacks, int slices) {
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
    m.materials.push_back({"DefaultOpaque", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// Axis-aligned box with half extents hx (along X, forward), hy (along Y, right), hz (along Z, up);
// every face is clockwise seen from outside (cross(b - a, c - a) points outward).
cyprisme::RawMesh makeBox(float hx, float hy, float hz) {
    cyprisme::RawMesh m;
    const cyskalyr::Vec3 verts[8] = {
        {-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz},
        {-hx, -hy, hz},  {hx, -hy, hz},  {hx, hy, hz},  {-hx, hy, hz},
    };
    const int faces[6][4] = {
        {0, 1, 2, 3}, {5, 4, 7, 6}, {4, 0, 3, 7}, {1, 5, 6, 2}, {3, 2, 6, 7}, {4, 5, 1, 0},
    };
    const cyskalyr::Vec3 norms[6] = {
        {0, 0, -1}, {0, 0, 1}, {-1, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, -1, 0},
    };
    for (int f = 0; f < 6; ++f) {
        const cyprisme::u32 base = static_cast<cyprisme::u32>(m.positions.size());
        for (int k = 0; k < 4; ++k) {
            m.positions.push_back(verts[faces[f][k]]);
            m.normals.push_back(norms[f]);
            m.uv0.push_back({(k == 1 || k == 2) ? 1.0f : 0.0f, (k >= 2) ? 1.0f : 0.0f});
        }
        m.indices.push_back(base + 0);
        m.indices.push_back(base + 2);
        m.indices.push_back(base + 1);
        m.indices.push_back(base + 0);
        m.indices.push_back(base + 3);
        m.indices.push_back(base + 2);
    }
    m.materials.push_back({"WallMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    // 1. Cook real Cyprisme meshlet + Cluster DAG assets (zero duplicated mesh format!)
    cyprisme::CookSettings cookCfg{};
    cookCfg.positionQuantization = cyprisme::PositionQuantizationMode::Unorm16;
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;

    auto sphereCooked = cyprisme::cookMesh(makeUvSphere(120.0f, 24, 32), cookCfg);
    auto wallCooked = cyprisme::cookMesh(makeBox(15.0f, 150.0f, 250.0f), cookCfg);
    CYVEYL_CHECK(sphereCooked.hasValue());
    CYVEYL_CHECK(wallCooked.hasValue());
    if (!sphereCooked || !wallCooked) {
        return 1;
    }

    std::printf("[INFO] Cooked Cyprisme sphere: meshlets=%llu, tris=%llu, maxLod=%u\n",
                static_cast<unsigned long long>(sphereCooked.value().asset.totalResidentMeshlets()),
                static_cast<unsigned long long>(sphereCooked.value().asset.totalResidentTriangles()),
                sphereCooked.value().asset.maxLodLevel);

    // 2. Initialize headless Vulkan 1.3/1.4 Device with Validation Layers
    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylVisibilityBufferRegression";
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

    renderer::VisibilityBufferPipeline visPipeline;
    Status visInit = visPipeline.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot);
    CYVEYL_CHECK(visInit.isOk());
    if (!visInit.isOk()) {
        std::fprintf(stderr, "[FAIL] VisibilityBufferPipeline init: %s\n", visInit.message.c_str());
        return 1;
    }

    // 3. Build LWC scene at 10,000 km (1e9 cm) from world origin to validate Camera-Relative rendering!
    constexpr f64 kLwcOffset = 1'000'000'000.0;
    constexpr u32 kWidth = 256u;
    constexpr u32 kHeight = 256u;

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kWidth, kHeight, 10.0f);
    cam.lookAt({-kLwcOffset - 500.0, kLwcOffset, 0.0}, {-kLwcOffset, kLwcOffset, 0.0});
    cam.beginFrame(0u);

    scene::GpuScene gpuScene(*device);
    auto sphereMesh = gpuScene.uploadAsset(sphereCooked.value().asset, "TestSphere");
    auto wallMesh = gpuScene.uploadAsset(wallCooked.value().asset, "OccluderWall");
    CYVEYL_CHECK(sphereMesh.hasValue() && wallMesh.hasValue());

    // Instance 0: Foreground visible sphere on the left (unobstructed, many meshlets!)
    CYVEYL_CHECK(gpuScene.addInstance({sphereMesh.value(), {-kLwcOffset, kLwcOffset - 140.0, 0.0},
                                       cyskalyr::Quat::identity(), {1.0f, 1.0f, 1.0f}})
                     .hasValue());
    // Instance 1: Large occluder wall strictly on the right half
    CYVEYL_CHECK(gpuScene.addInstance({wallMesh.value(), {-kLwcOffset - 120.0, kLwcOffset + 160.0, 0.0},
                                       cyskalyr::Quat::identity(), {1.0f, 1.0f, 1.0f}})
                     .hasValue());
    // Instance 2: Occluded sphere hidden strictly behind the right wall!
    CYVEYL_CHECK(gpuScene.addInstance({sphereMesh.value(), {-kLwcOffset + 250.0, kLwcOffset + 160.0, 0.0},
                                       cyskalyr::Quat::identity(), {0.65f, 0.65f, 0.65f}})
                     .hasValue());
    // Instance 3: Completely off-screen sphere behind camera (must be 100% frustum-culled!)
    CYVEYL_CHECK(gpuScene.addInstance({sphereMesh.value(), {-kLwcOffset - 2500.0, kLwcOffset, 0.0},
                                       cyskalyr::Quat::identity(), {1.0f, 1.0f, 1.0f}})
                     .hasValue());

    // Readback resources
    rhi::TextureDesc debugOutDesc{};
    debugOutDesc.extent = {kWidth, kHeight, 1u};
    debugOutDesc.format = rhi::Format::RGBA8_UNORM;
    debugOutDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    debugOutDesc.debugName = "Cyveyl.VisDebugColor";
    auto debugOutTex = device->createTexture(debugOutDesc).takeValue();

    rhi::BufferDesc rbImgDesc{};
    rbImgDesc.size = static_cast<u64>(kWidth) * kHeight * 4ull;
    rbImgDesc.usage = rhi::BufferUsage::TransferDst;
    rbImgDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbImgDesc.registerBindless = false;
    auto rbImgBuf = device->createBuffer(rbImgDesc).takeValue();

    rhi::BufferDesc rbVisDesc = rbImgDesc;
    auto rbVisBuf = device->createBuffer(rbVisDesc).takeValue();

    rhi::BufferDesc rbCntDesc{};
    rbCntDesc.size = 16ull;
    rbCntDesc.usage = rhi::BufferUsage::TransferDst;
    rbCntDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbCntDesc.registerBindless = false;
    auto rbCntBuf = device->createBuffer(rbCntDesc).takeValue();

    struct RunResult {
        u32 visibleClusters = 0u;
        u32 coveredPixels = 0u;
        u32 distinctMeshletColors = 0u;
    };

    auto runFrame = [&](bool useMeshShaders, bool useHiz, u32 frameIdx) -> RunResult {
        cam.beginFrame(frameIdx);
        CYVEYL_CHECK(gpuScene.syncToGpu(cam, visPipeline.hizMipCount()).isOk());

        renderer::VisibilityBufferSettings settings{};
        settings.enableFrustumCull = true;
        settings.enableNormalConeCull = true;
        settings.enableHizOcclusionCull = useHiz;
        settings.preferMeshShaders = useMeshShaders;

        graph::RenderGraph rg;
        renderer::VisibilityPassOutputs visOut{};
        CYVEYL_CHECK(visPipeline.addPasses(rg, gpuScene, {kWidth, kHeight}, settings, visOut).isOk());

        const auto rgDbg = rg.importTexture("DebugOut", debugOutTex, debugOutDesc,
                                            rhi::TextureLayout::Undefined,
                                            rhi::TextureLayout::TransferSrc);
        visPipeline.addDebugViewPass(rg, gpuScene, visOut, rgDbg, {kWidth, kHeight},
                                     debug::DebugViewMode::MeshletId);

        const auto rgRbImg = rg.importBuffer("RbImg", rbImgBuf, rbImgDesc);
        const auto rgRbVis = rg.importBuffer("RbVis", rbVisBuf, rbVisDesc);
        const auto rgRbCnt = rg.importBuffer("RbCnt", rbCntBuf, rbCntDesc);

        rg.addPass(
            "ReadbackVisAndCount", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readTransferTexture(rgDbg);
                b.readTransferTexture(visOut.visBuffer);
                b.readBuffer(visOut.visibleCount, rhi::PipelineStage::Transfer,
                             rhi::AccessFlags::TransferRead);
                b.writeBuffer(rgRbImg, rhi::PipelineStage::Transfer,
                              rhi::AccessFlags::TransferWrite);
                b.writeBuffer(rgRbVis, rhi::PipelineStage::Transfer,
                              rhi::AccessFlags::TransferWrite);
                b.writeBuffer(rgRbCnt, rhi::PipelineStage::Transfer,
                              rhi::AccessFlags::TransferWrite);
            },
            [&](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                rhi::BufferTextureCopyRegion reg{};
                reg.textureExtent = {kWidth, kHeight, 1u};
                cmd.copyTextureToBuffer(ctx.texture(rgDbg), rhi::TextureLayout::TransferSrc,
                                        ctx.buffer(rgRbImg), reg);
                cmd.copyTextureToBuffer(ctx.texture(visOut.visBuffer),
                                        rhi::TextureLayout::TransferSrc, ctx.buffer(rgRbVis), reg);
                cmd.copyBuffer(ctx.buffer(visOut.visibleCount), ctx.buffer(rgRbCnt), 16ull);
            });

        CYVEYL_CHECK(rg.compile(device.get()).isOk());
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        auto allocs = rg.execute(*device, *cmdRes.value());
        CYVEYL_CHECK(allocs.hasValue());
        CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
        if (allocs) {
            allocs.value().release(*device);
        }

        RunResult rr{};
        const auto* cntPtr =
            static_cast<const u32*>(device->bufferInfo(rbCntBuf).value().mappedData);
        rr.visibleClusters = cntPtr[0];

        const auto* visPtr =
            static_cast<const u32*>(device->bufferInfo(rbVisBuf).value().mappedData);
        const auto* rgbaPtr =
            static_cast<const u32*>(device->bufferInfo(rbImgBuf).value().mappedData);
        std::set<u32> colors;
        for (u32 i = 0u; i < kWidth * kHeight; ++i) {
            if (visPtr[i] != 0u) {
                ++rr.coveredPixels;
                colors.insert(rgbaPtr[i]);
            }
        }
        rr.distinctMeshletColors = static_cast<u32>(colors.size());
        return rr;
    };

    // Frame 0: Compute/Indirect fallback without prior Hi-Z (builds Hi-Z pyramid)
    visPipeline.invalidateHizHistory();
    const RunResult indirectNoHiz = runFrame(false, false, 0u);
    // Frame 1: Compute/Indirect fallback WITH Hi-Z occlusion culling (occluded sphere behind wall culled!)
    const RunResult indirectWithHiz = runFrame(false, true, 1u);

    std::printf(
        "[INFO] Total cluster tasks=%u | Indirect(NoHiZ): visible=%u pixels=%u colors=%u | "
        "Indirect(HiZ): visible=%u pixels=%u colors=%u\n",
        gpuScene.totalClusterTasks(), indirectNoHiz.visibleClusters, indirectNoHiz.coveredPixels,
        indirectNoHiz.distinctMeshletColors, indirectWithHiz.visibleClusters,
        indirectWithHiz.coveredPixels, indirectWithHiz.distinctMeshletColors);

    CYVEYL_CHECK(gpuScene.totalClusterTasks() > 0u);
    // Without a DAG cut every instance draws exactly its LOD 0 meshlets, read from the DAG nodes as
    // Cyprisme defines them: a coarser meshlet drawn with them would overlap the LOD 0 surface.
    {
        auto lod0Meshlets = [](const cyprisme::CyprismeAsset& a) {
            u32 n = 0u;
            for (const auto& node : a.dagNodes) {
                n += node.lodLevel == 0u ? 1u : 0u;
            }
            return n;
        };
        const u32 sphereLod0 = lod0Meshlets(sphereCooked.value().asset);
        const u32 wallLod0 = lod0Meshlets(wallCooked.value().asset);
        std::printf("[INFO] LOD 0 meshlets: sphere=%u (of %llu), wall=%u\n", sphereLod0,
                    static_cast<unsigned long long>(sphereCooked.value().asset.totalResidentMeshlets()),
                    wallLod0);
        CYVEYL_CHECK(sphereLod0 > 0u &&
                     sphereLod0 < sphereCooked.value().asset.totalResidentMeshlets());
        CYVEYL_CHECK(gpuScene.totalClusterTasks() == 3u * sphereLod0 + wallLod0);
    }
    // Frustum + Normal Cone culling must cull at least the offscreen sphere + backfaces
    CYVEYL_CHECK(indirectNoHiz.visibleClusters > 0u &&
                 indirectNoHiz.visibleClusters < gpuScene.totalClusterTasks());
    // Hi-Z occlusion culling must cull additional clusters behind the occluder wall!
    CYVEYL_CHECK(indirectWithHiz.visibleClusters < indirectNoHiz.visibleClusters);
    // Significant foreground raster coverage & multiple distinct meshlet debug colors!
    CYVEYL_CHECK(indirectNoHiz.coveredPixels > 1000u);
    CYVEYL_CHECK(indirectNoHiz.distinctMeshletColors >= 4u);
    // Hi-Z culling must preserve visible screen coverage (no false occlusion of visible surfaces!)
    CYVEYL_CHECK(indirectWithHiz.coveredPixels == indirectNoHiz.coveredPixels);

    // Also test Hardware Mesh Shader path (VK_EXT_mesh_shader) when supported!
    if (visPipeline.supportsMeshShaders()) {
        visPipeline.invalidateHizHistory();
        const RunResult meshNoHiz = runFrame(true, false, 2u);
        std::printf("[INFO] MeshShader(NoHiZ): visible=%u pixels=%u colors=%u\n",
                    meshNoHiz.visibleClusters, meshNoHiz.coveredPixels,
                    meshNoHiz.distinctMeshletColors);
        CYVEYL_CHECK(meshNoHiz.visibleClusters == indirectNoHiz.visibleClusters);
        CYVEYL_CHECK(meshNoHiz.coveredPixels == indirectNoHiz.coveredPixels);
        CYVEYL_CHECK(meshNoHiz.distinctMeshletColors == indirectNoHiz.distinctMeshletColors);
    }

    // Cleanup & assert 0 Vulkan Validation Layer errors/warnings
    device->destroyTexture(debugOutTex);
    device->destroyBuffer(rbImgBuf);
    device->destroyBuffer(rbVisBuf);
    device->destroyBuffer(rbCntBuf);
    visPipeline.shutdown();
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
        std::fprintf(stderr, "Cyveyl VisibilityBufferRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl VisibilityBufferRegression PASSED\n");
    return 0;
}
