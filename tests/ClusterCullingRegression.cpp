// Regression tests of the GPU cluster culling (VisibilityBufferPipeline, standalone):
//  A. cluster tasks beyond the visible-cluster capacity are still culled and drawn
//     (single pass, mesh shaders, two-pass), with a bounded culling dispatch (grid-stride loop);
//  B. a visible-cluster overflow is bounded and counted, and the 2D mesh-task grid draws the same
//     image as the indirect path;
//  C. the previous frame's Hi-Z is tested in the previous frame's screen space (camera rotation);
//  D. a negatively scaled massive instance keeps the meshlets facing the camera (cone culling);
//  E. a massive batch split over several dispatches; overflow of the wave-reserved cluster slots;
//     the same instances found again by the second pass of the two-pass culling, all at once;
//  F. limits: maxClusters above the 24-bit cluster index, integer textures in FlatBufferPasses;
//  G. the GPU DAG cut (DagCutGpu.slang) selects as many clusters as the CPU cut.

#include "cyveyl/Cyveyl.h"
#include "cyveyl/scene/StreamingManager.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>
#include <cyprisme/cook/Writer.h>
#include <cyprisme/runtime/Reader.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] ClusterCullingRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

// Poles along +Z; clockwise seen from outside (cross(b - a, c - a) points outward).
cyprisme::RawMesh makeUvSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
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

// Axis-aligned box (half extents along X forward, Y right, Z up), clockwise seen from outside.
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

std::string gLastError;

void captureLog(cyveyl::LogLevel level, const char* message, void*) {
    if (level == cyveyl::LogLevel::Error) {
        gLastError = message;
    }
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    cyprisme::CookSettings cookCfg{};
    cookCfg.positionQuantization = cyprisme::PositionQuantizationMode::Unorm16;
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;
    auto sphereCooked = cyprisme::cookMesh(makeUvSphere(120.0f, 24, 32), cookCfg);
    auto wallCooked = cyprisme::cookMesh(makeBox(15.0f, 150.0f, 250.0f), cookCfg);
    CYVEYL_CHECK(sphereCooked.hasValue() && wallCooked.hasValue());
    if (!sphereCooked || !wallCooked) {
        return 1;
    }
    const cyprisme::CyprismeAsset& sphereAsset = sphereCooked.value().asset;
    u32 sphereLod0 = 0u;
    for (const auto& node : sphereAsset.dagNodes) {
        sphereLod0 += node.lodLevel == 0u ? 1u : 0u;
    }
    CYVEYL_CHECK(sphereLod0 > 0u);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylClusterCullingRegression";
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

    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shader::ShaderSystem shaderSys(device.get());
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    constexpr u32 kWidth = 256u;
    constexpr u32 kHeight = 256u;
    constexpr u32 kSmallCapacity = 1024u;
    // Low limits (same GPU work: every task is still visited once, every cluster drawn once).
    constexpr u32 kLowCullGroups = 4u; // 256 threads: the kernels stride over the other tasks
    constexpr u32 kLowMeshGroupsX = 64u; // mesh tasks dispatched as a 64-column grid

    // F. maxClusters above the 24-bit cluster index of the visibility id is refused.
    {
        renderer::VisibilityBufferPipeline tooLarge;
        renderer::VisibilityBufferSettings s{};
        s.maxClusters = renderer::VisibilityBufferPipeline::kMaxClusterCapacity + 1u;
        const Status st = tooLarge.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot, s);
        CYVEYL_CHECK(!st.isOk());
        CYVEYL_CHECK(st.code == StatusCode::InvalidArgument);
    }

    // pipeRef: defaults. pipeLow: low dispatch limits. pipeSmall: low limits + smallest capacity.
    renderer::VisibilityBufferPipeline pipeRef;
    renderer::VisibilityBufferPipeline pipeLow;
    renderer::VisibilityBufferPipeline pipeSmall;
    {
        renderer::VisibilityBufferSettings low{};
        low.maxCullDispatchGroups = kLowCullGroups;
        low.maxMeshTaskGroupsX = kLowMeshGroupsX;
        renderer::VisibilityBufferSettings small = low;
        small.maxClusters = kSmallCapacity;
        const Status a = pipeRef.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot);
        const Status b = pipeLow.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot, low);
        const Status c =
            pipeSmall.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot, small);
        CYVEYL_CHECK(a.isOk() && b.isOk() && c.isOk());
        if (!a.isOk() || !b.isOk() || !c.isOk()) {
            std::fprintf(stderr, "[FAIL] pipeline init: %s %s %s\n", a.message.c_str(),
                         b.message.c_str(), c.message.c_str());
            return 1;
        }
        CYVEYL_CHECK(pipeSmall.maxClusters() == kSmallCapacity);
        if (pipeLow.supportsMeshShaders()) {
            CYVEYL_CHECK(pipeLow.meshTaskGridWidth() == kLowMeshGroupsX);
        }
    }
    const bool hasMesh = pipeRef.supportsMeshShaders() && pipeLow.supportsMeshShaders() &&
                         pipeSmall.supportsMeshShaders();
    std::printf("[INFO] sphere LOD 0 meshlets=%u, mesh shaders=%d, maxMeshWorkGroupCount=%u/%u/%u "
                "total=%u, computeSubgroupOps=%d\n",
                sphereLod0, static_cast<int>(hasMesh),
                device->capabilities().maxMeshWorkGroupCount[0],
                device->capabilities().maxMeshWorkGroupCount[1],
                device->capabilities().maxMeshWorkGroupCount[2],
                device->capabilities().maxMeshWorkGroupTotalCount,
                static_cast<int>(device->capabilities().hasComputeSubgroupOps));

    // Readback buffers
    constexpr u32 kClusterReadback = 16384u;
    auto makeReadback = [&](u64 bytes) {
        rhi::BufferDesc d{};
        d.size = bytes;
        d.usage = rhi::BufferUsage::TransferDst;
        d.memory = rhi::MemoryUsage::GpuToCpu;
        d.registerBindless = false;
        return device->createBuffer(d).takeValue();
    };
    rhi::BufferDesc rbDesc{};
    auto rbVisBuf = makeReadback(static_cast<u64>(kWidth) * kHeight * 4ull);
    auto rbCntBuf = makeReadback(16ull);
    auto rbClBuf = makeReadback(static_cast<u64>(kClusterReadback) * sizeof(scene::GpuVisibleCluster));

    struct FrameResult {
        u32 visibleClusters = 0u;
        u32 droppedClusters = 0u;
        u32 coveredPixels = 0u;
        bool usedTwoPass = false;
        bool usedMesh = false;
        std::vector<u32> vis;
        std::vector<scene::GpuVisibleCluster> clusters;
        renderer::TwoPassCullStats twoPass{};
        renderer::MassiveInstancingStats massive{};
        renderer::ClusterCullStats cull{};
    };

    u32 frameCounter = 0u;
    auto runFrame = [&](renderer::VisibilityBufferPipeline& pipe, scene::GpuScene& gpuScene,
                        scene::Camera& cam,
                        const renderer::VisibilityBufferSettings& settings) -> FrameResult {
        cam.beginFrame(frameCounter++);
        CYVEYL_CHECK(gpuScene.syncToGpu(cam, pipe.hizMipCount()).isOk());

        graph::RenderGraph rg;
        renderer::VisibilityPassOutputs out{};
        CYVEYL_CHECK(pipe.addPasses(rg, gpuScene, {kWidth, kHeight}, settings, out).isOk());
        pipe.addTelemetryReadbackPass(rg, out, 0u);

        const u32 clusterCopy = std::min(pipe.maxClusters(), kClusterReadback);
        const auto rgRbVis = rg.importBuffer("RbVis", rbVisBuf, rbDesc);
        const auto rgRbCnt = rg.importBuffer("RbCnt", rbCntBuf, rbDesc);
        const auto rgRbCl = rg.importBuffer("RbClusters", rbClBuf, rbDesc);
        rg.addPass(
            "ReadbackVisibility", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readTransferTexture(out.visBuffer);
                b.readBuffer(out.visibleCount, rhi::PipelineStage::Transfer,
                             rhi::AccessFlags::TransferRead);
                b.readBuffer(out.visibleClusters, rhi::PipelineStage::Transfer,
                             rhi::AccessFlags::TransferRead);
                b.writeBuffer(rgRbVis, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
                b.writeBuffer(rgRbCnt, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
                b.writeBuffer(rgRbCl, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
            },
            [&](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                rhi::BufferTextureCopyRegion reg{};
                reg.textureExtent = {kWidth, kHeight, 1u};
                cmd.copyTextureToBuffer(ctx.texture(out.visBuffer), rhi::TextureLayout::TransferSrc,
                                        ctx.buffer(rgRbVis), reg);
                cmd.copyBuffer(ctx.buffer(out.visibleCount), ctx.buffer(rgRbCnt), 16ull);
                cmd.copyBuffer(ctx.buffer(out.visibleClusters), ctx.buffer(rgRbCl),
                               static_cast<u64>(clusterCopy) * sizeof(scene::GpuVisibleCluster));
            });

        CYVEYL_CHECK(rg.compile(device.get()).isOk());
        auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
        auto allocs = rg.execute(*device, *cmdRes.value());
        CYVEYL_CHECK(allocs.hasValue());
        CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
        if (allocs) {
            allocs.value().release(*device);
        }

        FrameResult r{};
        r.usedTwoPass = out.usedTwoPass;
        r.usedMesh = out.usedMeshShaders;
        const auto* cnt = static_cast<const u32*>(device->bufferInfo(rbCntBuf).value().mappedData);
        r.visibleClusters = cnt[0];
        r.droppedClusters = cnt[1];
        const auto* vis = static_cast<const u32*>(device->bufferInfo(rbVisBuf).value().mappedData);
        r.vis.assign(vis, vis + kWidth * kHeight);
        for (const u32 v : r.vis) {
            r.coveredPixels += v != 0u ? 1u : 0u;
        }
        const auto* cl = static_cast<const scene::GpuVisibleCluster*>(
            device->bufferInfo(rbClBuf).value().mappedData);
        r.clusters.assign(cl, cl + std::min(r.visibleClusters, clusterCopy));
        r.twoPass = pipe.readTwoPassCullStats(0u);
        r.massive = pipe.readMassiveInstancingStats(0u);
        r.cull = pipe.readClusterCullStats(0u);
        return r;
    };

    // Pixels covered by one image and not by the other.
    auto coverageDiff = [&](const FrameResult& a, const FrameResult& b) {
        u32 n = 0u;
        for (u32 i = 0u; i < kWidth * kHeight; ++i) {
            n += ((a.vis[i] != 0u) != (b.vis[i] != 0u)) ? 1u : 0u;
        }
        return n;
    };

    auto baseSettings = [](bool mesh) {
        renderer::VisibilityBufferSettings s{};
        s.enableFrustumCull = true;
        s.enableNormalConeCull = false;
        s.enableHizOcclusionCull = false;
        s.preferMeshShaders = mesh;
        return s;
    };

    const cyskalyr::DVec3 kEye{-500.0, 0.0, 0.0};

    // =====================================================================================
    // A. More cluster tasks than the visible-cluster capacity, the LAST instance visible.
    //    Every sphere but the last is behind the camera (frustum-culled): the tasks of the last
    //    one lie beyond index `capacity` and used never to be tested.
    // =====================================================================================
    {
        scene::GpuScene gpuScene(*device);
        auto sphereMesh = gpuScene.uploadAsset(sphereAsset, "Sphere");
        CYVEYL_CHECK(sphereMesh.hasValue());
        const u32 hidden = (kSmallCapacity + 200u) / sphereLod0 + 1u;
        for (u32 i = 0u; i < hidden; ++i) {
            const f64 y = (static_cast<f64>(i % 10u) - 4.5) * 300.0;
            const f64 z = static_cast<f64>(i / 10u) * 300.0;
            CYVEYL_CHECK(gpuScene.addInstance({sphereMesh.value(), {-3000.0, y, z}}).hasValue());
        }
        CYVEYL_CHECK(gpuScene.addInstance({sphereMesh.value(), {0.0, 0.0, 0.0}}).hasValue());

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kWidth, kHeight, 10.0f);
        cam.lookAt(kEye, {0.0, 0.0, 0.0});

        pipeRef.invalidateHizHistory();
        pipeSmall.invalidateHizHistory();
        const FrameResult ref = runFrame(pipeRef, gpuScene, cam, baseSettings(false));
        const FrameResult small = runFrame(pipeSmall, gpuScene, cam, baseSettings(false));
        std::printf("[INFO] A tasks=%u capacity=%u | ref: visible=%u pixels=%u | small: visible=%u "
                    "dropped=%u pixels=%u\n",
                    gpuScene.totalClusterTasks(), kSmallCapacity, ref.visibleClusters,
                    ref.coveredPixels, small.visibleClusters, small.droppedClusters,
                    small.coveredPixels);
        CYVEYL_CHECK(gpuScene.totalClusterTasks() > kSmallCapacity + sphereLod0);
        CYVEYL_CHECK(ref.coveredPixels > 1000u);
        CYVEYL_CHECK(ref.visibleClusters == sphereLod0);
        CYVEYL_CHECK(small.visibleClusters == ref.visibleClusters);
        CYVEYL_CHECK(small.droppedClusters == 0u);
        CYVEYL_CHECK(coverageDiff(small, ref) == 0u);
        CYVEYL_CHECK(small.cull.visibleClusters == small.visibleClusters);
        CYVEYL_CHECK(small.cull.droppedClusters == 0u);

        if (hasMesh) {
            const FrameResult mesh = runFrame(pipeSmall, gpuScene, cam, baseSettings(true));
            std::printf("[INFO] A mesh shaders: visible=%u pixels=%u\n", mesh.visibleClusters,
                        mesh.coveredPixels);
            CYVEYL_CHECK(mesh.usedMesh);
            CYVEYL_CHECK(mesh.visibleClusters == ref.visibleClusters);
            CYVEYL_CHECK(coverageDiff(mesh, ref) == 0u);
        }

        // Two-pass: the previous frame's pyramid is valid, pass 1 + pass 2 see every task.
        renderer::VisibilityBufferSettings tp = baseSettings(false);
        tp.enableHizOcclusionCull = true;
        tp.enableTwoPassHizCulling = true;
        const FrameResult two = runFrame(pipeSmall, gpuScene, cam, tp);
        std::printf("[INFO] A two-pass: visible=%u pixels=%u p1Vis=%u p1Occ=%u rescued=%u "
                    "trueOcc=%u\n",
                    two.visibleClusters, two.coveredPixels, two.twoPass.pass1Visible,
                    two.twoPass.pass1OccludedCandidates, two.twoPass.pass2Rescued,
                    two.twoPass.pass2TrueOccluded);
        CYVEYL_CHECK(two.usedTwoPass);
        CYVEYL_CHECK(coverageDiff(two, ref) == 0u);
        CYVEYL_CHECK(two.visibleClusters > 0u && two.visibleClusters <= ref.visibleClusters);
        // Every candidate of pass 1 is re-tested exactly once by pass 2
        CYVEYL_CHECK(two.twoPass.pass2Rescued + two.twoPass.pass2TrueOccluded ==
                     two.twoPass.pass1OccludedCandidates);
        CYVEYL_CHECK(two.twoPass.pass1Visible + two.twoPass.pass2Rescued == two.visibleClusters);
        gpuScene.clear();
    }

    // =====================================================================================
    // B. More VISIBLE clusters than the capacity: bounded and counted. The low-limit pipeline
    //    (strided culling dispatch, 2D mesh-task grid) draws the reference image.
    // =====================================================================================
    {
        scene::GpuScene gpuScene(*device);
        auto sphereMesh = gpuScene.uploadAsset(sphereAsset, "Sphere");
        CYVEYL_CHECK(sphereMesh.hasValue());
        constexpr u32 kSide = 12u;
        for (u32 i = 0u; i < kSide * kSide; ++i) {
            const f64 y = (static_cast<f64>(i % kSide) - 5.5) * 40.0;
            const f64 z = (static_cast<f64>(i / kSide) - 5.5) * 40.0;
            CYVEYL_CHECK(gpuScene
                             .addInstance({sphereMesh.value(), {0.0, y, z},
                                           cyskalyr::Quat::identity(), {0.1f, 0.1f, 0.1f}})
                             .hasValue());
        }
        scene::Camera cam;
        cam.setPerspective(1.04719755f, kWidth, kHeight, 10.0f);
        cam.lookAt(kEye, {0.0, 0.0, 0.0});

        pipeRef.invalidateHizHistory();
        pipeLow.invalidateHizHistory();
        pipeSmall.invalidateHizHistory();
        const FrameResult ref = runFrame(pipeRef, gpuScene, cam, baseSettings(false));
        const FrameResult low = runFrame(pipeLow, gpuScene, cam, baseSettings(false));
        const FrameResult small = runFrame(pipeSmall, gpuScene, cam, baseSettings(false));
        std::printf("[INFO] B tasks=%u | ref: visible=%u pixels=%u | low limits: visible=%u "
                    "pixels=%u | small: visible=%u dropped=%u pixels=%u\n",
                    gpuScene.totalClusterTasks(), ref.visibleClusters, ref.coveredPixels,
                    low.visibleClusters, low.coveredPixels, small.visibleClusters,
                    small.droppedClusters, small.coveredPixels);
        CYVEYL_CHECK(ref.visibleClusters == kSide * kSide * sphereLod0);
        CYVEYL_CHECK(ref.visibleClusters > kSmallCapacity);
        CYVEYL_CHECK(ref.droppedClusters == 0u);
        CYVEYL_CHECK(low.visibleClusters == ref.visibleClusters);
        CYVEYL_CHECK(coverageDiff(low, ref) == 0u);
        // Overflow: the counter stops at the capacity, the rest is counted as dropped
        CYVEYL_CHECK(small.visibleClusters == kSmallCapacity);
        CYVEYL_CHECK(small.droppedClusters == ref.visibleClusters - kSmallCapacity);
        CYVEYL_CHECK(small.cull.visibleClusters == kSmallCapacity);
        CYVEYL_CHECK(small.cull.droppedClusters == small.droppedClusters);
        CYVEYL_CHECK(small.coveredPixels > 0u && small.coveredPixels < ref.coveredPixels);

        if (hasMesh) {
            const FrameResult lowMesh = runFrame(pipeLow, gpuScene, cam, baseSettings(true));
            const FrameResult smallMesh = runFrame(pipeSmall, gpuScene, cam, baseSettings(true));
            std::printf("[INFO] B mesh shaders: low limits visible=%u pixels=%u (grid %u x %u) | "
                        "small visible=%u dropped=%u pixels=%u\n",
                        lowMesh.visibleClusters, lowMesh.coveredPixels, kLowMeshGroupsX,
                        (lowMesh.visibleClusters + kLowMeshGroupsX - 1u) / kLowMeshGroupsX,
                        smallMesh.visibleClusters, smallMesh.droppedClusters,
                        smallMesh.coveredPixels);
            CYVEYL_CHECK(lowMesh.usedMesh && smallMesh.usedMesh);
            CYVEYL_CHECK(lowMesh.visibleClusters == ref.visibleClusters);
            CYVEYL_CHECK(coverageDiff(lowMesh, ref) == 0u);
            CYVEYL_CHECK(smallMesh.visibleClusters == kSmallCapacity);
            CYVEYL_CHECK(smallMesh.droppedClusters == ref.visibleClusters - kSmallCapacity);
            CYVEYL_CHECK(smallMesh.coveredPixels > 0u);
        }
        gpuScene.clear();
    }

    // =====================================================================================
    // C. Camera rotation between two frames. Seen from the eye: a wall on the right, a sphere
    //    (S1) visible on its left and farther, a sphere (S2) hidden behind the wall. The camera
    //    turns 15 degrees to the left: S1 now lies where the wall WAS on screen. Testing the
    //    previous pyramid at the current screen position flags the visible S1 as occluded: here
    //    two-pass culling had to rescue 18 of its clusters in pass 2 (1 with the right space).
    // =====================================================================================
    {
        scene::GpuScene gpuScene(*device);
        auto sphereMesh = gpuScene.uploadAsset(sphereAsset, "Sphere");
        auto wallMesh = gpuScene.uploadAsset(wallCooked.value().asset, "Wall");
        CYVEYL_CHECK(sphereMesh.hasValue() && wallMesh.hasValue());
        CYVEYL_CHECK(gpuScene.addInstance({wallMesh.value(), {-120.0, 160.0, 0.0}}).hasValue());
        CYVEYL_CHECK(gpuScene
                         .addInstance({sphereMesh.value(), {300.0, -150.0, 0.0},
                                       cyskalyr::Quat::identity(), {0.65f, 0.65f, 0.65f}})
                         .hasValue());
        CYVEYL_CHECK(gpuScene
                         .addInstance({sphereMesh.value(), {250.0, 160.0, 0.0},
                                       cyskalyr::Quat::identity(), {0.65f, 0.65f, 0.65f}})
                         .hasValue());

        const f64 kYaw = 15.0 * 3.14159265358979323846 / 180.0;
        const cyskalyr::DVec3 straight{kEye.x + 1000.0, 0.0, 0.0};
        const cyskalyr::DVec3 turned{kEye.x + 1000.0 * std::cos(kYaw), -1000.0 * std::sin(kYaw),
                                     0.0};

        for (u32 mode = 0u; mode < 2u; ++mode) {
            const bool twoPass = mode == 1u;
            scene::Camera cam;
            cam.setPerspective(1.04719755f, kWidth, kHeight, 10.0f);

            // Frame N-1: looking straight, builds the pyramid
            cam.lookAt(kEye, straight);
            pipeRef.invalidateHizHistory();
            const FrameResult before = runFrame(pipeRef, gpuScene, cam, baseSettings(false));

            // Frame N: turned, culled against the pyramid of frame N-1
            cam.lookAt(kEye, turned);
            renderer::VisibilityBufferSettings hiz = baseSettings(false);
            hiz.enableHizOcclusionCull = true;
            hiz.enableTwoPassHizCulling = twoPass;
            const FrameResult culled = runFrame(pipeRef, gpuScene, cam, hiz);

            // Same view without Hi-Z culling
            const FrameResult ref = runFrame(pipeRef, gpuScene, cam, baseSettings(false));

            const u32 diff = coverageDiff(culled, ref);
            std::printf("[INFO] C %s: before pixels=%u | turned: Hi-Z visible=%u pixels=%u, no "
                        "Hi-Z visible=%u pixels=%u, differing pixels=%u (rescued=%u trueOcc=%u)\n",
                        twoPass ? "two-pass" : "one-pass", before.coveredPixels,
                        culled.visibleClusters, culled.coveredPixels, ref.visibleClusters,
                        ref.coveredPixels, diff, culled.twoPass.pass2Rescued,
                        culled.twoPass.pass2TrueOccluded);
            CYVEYL_CHECK(culled.usedTwoPass == twoPass);
            CYVEYL_CHECK(ref.coveredPixels > 1000u);
            // Nothing visible is missing...
            CYVEYL_CHECK(diff == 0u);
            // ...and the sphere behind the wall is still culled
            CYVEYL_CHECK(culled.visibleClusters < ref.visibleClusters);
            if (twoPass) {
                // Pass 1 tests in the right screen space: the visible sphere is not sent to pass 2
                // (at most a cluster at the edge of the wall is; the wrong screen space sent the
                // whole visible sphere)
                CYVEYL_CHECK(culled.twoPass.pass2Rescued <= 2u);
                CYVEYL_CHECK(culled.twoPass.pass2TrueOccluded > 0u);
                CYVEYL_CHECK(culled.twoPass.pass2Rescued + culled.twoPass.pass2TrueOccluded ==
                             culled.twoPass.pass1OccludedCandidates);
            }
        }
        gpuScene.clear();
    }

    // =====================================================================================
    // D. Massive instance with a negative scale + normal-cone culling. The meshlets kept must be
    //    the ones facing the camera: every covered pixel shows a triangle whose front side (in
    //    mesh space, where the cone test is done) faces the camera.
    // =====================================================================================
    if (device->capabilities().hasComputeSubgroupOps) {
        for (u32 pass = 0u; pass < 2u; ++pass) {
            const f32 scale = pass == 0u ? 1.0f : -1.0f;
            scene::GpuScene gpuScene(*device);
            auto sphereMesh = gpuScene.uploadAsset(sphereAsset, "Sphere");
            CYVEYL_CHECK(sphereMesh.hasValue());
            scene::CompactInstanceData ci{};
            ci.posOffset = {0.0f, 0.0f, 0.0f};
            ci.scale = scale;
            scene::MassiveInstanceBatchDesc batch{};
            batch.mesh = sphereMesh.value();
            batch.batchOrigin = {0.0, 0.0, 0.0};
            CYVEYL_CHECK(gpuScene.addMassiveInstanceBatch(batch, {&ci, 1u}).isOk());

            scene::Camera cam;
            cam.setPerspective(1.04719755f, kWidth, kHeight, 10.0f);
            cam.lookAt(kEye, {0.0, 0.0, 0.0});

            renderer::VisibilityBufferSettings cone = baseSettings(false);
            cone.enableNormalConeCull = true;
            pipeRef.invalidateHizHistory();
            const FrameResult noCone = runFrame(pipeRef, gpuScene, cam, baseSettings(false));
            const FrameResult withCone = runFrame(pipeRef, gpuScene, cam, cone);

            // Flattened meshlet order of the uploaded mesh: asset pages in order.
            std::vector<std::pair<usize, u32>> meshletOf;
            for (usize ps = 0u; ps < sphereAsset.pages.size(); ++ps) {
                for (u32 lm = 0u; lm < static_cast<u32>(sphereAsset.pages[ps].meshlets.size());
                     ++lm) {
                    meshletOf.push_back({ps, lm});
                }
            }
            // Camera in mesh space: (eye - instance position) / scale (no rotation).
            const cyskalyr::Vec3 camLocal{static_cast<f32>(kEye.x) / scale, 0.0f, 0.0f};
            u32 covered = 0u;
            u32 farSide = 0u;
            u32 undecodable = 0u;
            for (u32 i = 0u; i < kWidth * kHeight; ++i) {
                if (withCone.vis[i] == 0u) {
                    continue;
                }
                ++covered;
                const u32 packed = withCone.vis[i] - 1u;
                if ((packed >> 8u) >= withCone.clusters.size() ||
                    withCone.clusters[packed >> 8u].meshletIndex >= meshletOf.size()) {
                    ++undecodable;
                    continue;
                }
                const auto& vc = withCone.clusters[packed >> 8u];
                const auto& page = sphereAsset.pages[meshletOf[vc.meshletIndex].first];
                const auto& m = page.meshlets[meshletOf[vc.meshletIndex].second];
                cyskalyr::Vec3 p[3];
                for (u32 c = 0u; c < 3u; ++c) {
                    const u8 local =
                        page.meshletTriangles[m.triangleOffset + (packed & 0xFFu) * 3u + c];
                    p[c] = sphereAsset.decodePosition(page,
                                                      page.meshletVertices[m.vertexOffset + local]);
                }
                if (cyskalyr::dot(cyskalyr::cross(p[1] - p[0], p[2] - p[0]), camLocal - p[0]) <=
                    0.0f) {
                    ++farSide;
                }
            }
            std::printf("[INFO] D scale=%.0f: no cone visible=%u pixels=%u | cone visible=%u "
                        "pixels=%u far-side pixels=%u undecodable=%u (instances visible=%u)\n",
                        static_cast<double>(scale), noCone.visibleClusters, noCone.coveredPixels,
                        withCone.visibleClusters, withCone.coveredPixels, farSide, undecodable,
                        withCone.massive.visibleInstances);
            CYVEYL_CHECK(withCone.massive.visibleInstances == 1u);
            CYVEYL_CHECK(noCone.visibleClusters == sphereLod0);
            CYVEYL_CHECK(withCone.visibleClusters > 0u &&
                         withCone.visibleClusters < noCone.visibleClusters);
            CYVEYL_CHECK(covered > 1000u);
            CYVEYL_CHECK(coverageDiff(withCone, noCone) == 0u);
            CYVEYL_CHECK(undecodable == 0u);
            CYVEYL_CHECK(farSide == 0u);
            gpuScene.clear();
        }

        // =================================================================================
        // E. Massive batch larger than one culling dispatch (low group limit: several
        //    dispatches with a first-instance offset), then overflow of the cluster capacity.
        // =================================================================================
        {
            scene::GpuScene gpuScene(*device);
            auto sphereMesh = gpuScene.uploadAsset(sphereAsset, "Sphere");
            CYVEYL_CHECK(sphereMesh.hasValue());
            constexpr u32 kSide = 24u; // 576 instances: 3 dispatches of 256 threads
            std::vector<scene::CompactInstanceData> compact(kSide * kSide);
            for (u32 i = 0u; i < kSide * kSide; ++i) {
                compact[i].posOffset = {0.0f, (static_cast<f32>(i % kSide) - 11.5f) * 20.0f,
                                        (static_cast<f32>(i / kSide) - 11.5f) * 20.0f};
                compact[i].scale = 0.05f;
            }
            scene::MassiveInstanceBatchDesc batch{};
            batch.mesh = sphereMesh.value();
            CYVEYL_CHECK(gpuScene.addMassiveInstanceBatch(batch, compact).isOk());

            scene::Camera cam;
            cam.setPerspective(1.04719755f, kWidth, kHeight, 10.0f);
            cam.lookAt(kEye, {0.0, 0.0, 0.0});

            pipeRef.invalidateHizHistory();
            pipeLow.invalidateHizHistory();
            pipeSmall.invalidateHizHistory();
            const FrameResult ref = runFrame(pipeRef, gpuScene, cam, baseSettings(false));
            const FrameResult low = runFrame(pipeLow, gpuScene, cam, baseSettings(false));
            const FrameResult small = runFrame(pipeSmall, gpuScene, cam, baseSettings(false));
            std::printf("[INFO] E instances=%u | ref: processed=%u visibleInst=%u clusters=%u "
                        "pixels=%u | low limits: processed=%u visibleInst=%u clusters=%u pixels=%u "
                        "| small: clusters=%u dropped=%u\n",
                        kSide * kSide, ref.massive.processedInstances,
                        ref.massive.visibleInstances, ref.visibleClusters, ref.coveredPixels,
                        low.massive.processedInstances, low.massive.visibleInstances,
                        low.visibleClusters, low.coveredPixels, small.visibleClusters,
                        small.droppedClusters);
            CYVEYL_CHECK(ref.massive.processedInstances == kSide * kSide);
            CYVEYL_CHECK(ref.massive.visibleInstances == kSide * kSide);
            CYVEYL_CHECK(ref.visibleClusters == kSide * kSide * sphereLod0);
            CYVEYL_CHECK(ref.coveredPixels > 1000u);
            CYVEYL_CHECK(low.massive.processedInstances == ref.massive.processedInstances);
            CYVEYL_CHECK(low.massive.visibleInstances == ref.massive.visibleInstances);
            CYVEYL_CHECK(low.visibleClusters == ref.visibleClusters);
            CYVEYL_CHECK(coverageDiff(low, ref) == 0u);
            CYVEYL_CHECK(small.visibleClusters == kSmallCapacity);
            CYVEYL_CHECK(small.droppedClusters == ref.visibleClusters - kSmallCapacity);
            if (hasMesh) {
                const FrameResult lowMesh = runFrame(pipeLow, gpuScene, cam, baseSettings(true));
                CYVEYL_CHECK(lowMesh.usedMesh);
                CYVEYL_CHECK(lowMesh.visibleClusters == ref.visibleClusters);
                CYVEYL_CHECK(coverageDiff(lowMesh, ref) == 0u);
            }

            // A wall hides them all, then goes: 576 instances to test again, by 256 threads
            const auto wallMesh = gpuScene.uploadAsset(wallCooked.value().asset, "Wall");
            CYVEYL_CHECK(wallMesh.hasValue());
            renderer::VisibilityBufferSettings two = baseSettings(false);
            two.enableHizOcclusionCull = true;
            two.enableTwoPassHizCulling = true;
            for (renderer::VisibilityBufferPipeline* pipe : {&pipeRef, &pipeLow, &pipeSmall}) {
                pipe->invalidateHizHistory();
                const auto wall = gpuScene.addInstance(
                    {wallMesh.value(), {-300.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, 0u});
                CYVEYL_CHECK(wall.hasValue());
                (void)runFrame(*pipe, gpuScene, cam, two);
                (void)runFrame(*pipe, gpuScene, cam, two);
                const FrameResult hidden = runFrame(*pipe, gpuScene, cam, two);
                CYVEYL_CHECK(gpuScene.removeInstance(wall.value()));
                const FrameResult seen = runFrame(*pipe, gpuScene, cam, two);
                std::printf("[INFO] E two passes: behind the wall %u hidden, then %u visible, "
                            "clusters=%u dropped=%u pixels=%u\n",
                            hidden.massive.hizCulled, seen.massive.visibleInstances,
                            seen.visibleClusters, seen.droppedClusters, seen.coveredPixels);
                CYVEYL_CHECK(seen.usedTwoPass);
                CYVEYL_CHECK(hidden.massive.hizCulled == kSide * kSide);
                CYVEYL_CHECK(seen.massive.hizCulled == 0u);
                CYVEYL_CHECK(seen.massive.visibleInstances == kSide * kSide);
                CYVEYL_CHECK(seen.twoPass.pass2Rescued == seen.visibleClusters);
                if (pipe == &pipeSmall) {
                    CYVEYL_CHECK(seen.visibleClusters == kSmallCapacity);
                    CYVEYL_CHECK(seen.droppedClusters == ref.visibleClusters - kSmallCapacity);
                } else {
                    CYVEYL_CHECK(seen.visibleClusters == ref.visibleClusters);
                    CYVEYL_CHECK(coverageDiff(seen, ref) == 0u);
                }
            }
            gpuScene.clear();
        }
    } else {
        std::printf("[INFO] D/E skipped: no subgroup arithmetic in compute shaders\n");
    }

    // =====================================================================================
    // F. FlatBufferPasses: an integer texture is refused (it would be read as float4), a D32
    //    depth texture is read with the depth read-only layout it is registered with.
    // =====================================================================================
    {
        renderer::FlatBufferPasses flat;
        CYVEYL_CHECK(flat.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot).isOk());

        constexpr u32 kSize = 8u;
        rhi::BufferDesc flatDesc{};
        flatDesc.size = static_cast<u64>(kSize) * kSize * 4ull;
        flatDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc |
                         rhi::BufferUsage::TransferDst;
        flatDesc.memory = rhi::MemoryUsage::GpuOnly;
        auto flatBuf = device->createBuffer(flatDesc).takeValue();
        auto rbFlat = makeReadback(flatDesc.size);

        for (u32 pass = 0u; pass < 2u; ++pass) {
            const bool integer = pass == 0u;
            graph::RenderGraph rg;
            rhi::TextureDesc td{};
            td.extent = {kSize, kSize, 1u};
            td.format = integer ? rhi::Format::R32_UINT : rhi::Format::D32_FLOAT;
            td.usage = integer ? (rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled)
                               : (rhi::TextureUsage::DepthStencilAttachment |
                                  rhi::TextureUsage::Sampled);
            const auto rgTex = rg.createTexture(integer ? "FlatUint" : "FlatDepth", td);
            const auto rgFlat = rg.importBuffer("FlatBuf", flatBuf, flatDesc);
            const auto rgRb = rg.importBuffer("FlatRb", rbFlat, rbDesc);

            // Clear the texture (0.25 for the depth), fill the buffer with a sentinel
            rg.addPass(
                "FlatClear", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    if (integer) {
                        b.writeColorAttachment(rgTex);
                    } else {
                        b.writeDepthAttachment(rgTex);
                    }
                    b.writeBuffer(rgFlat, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlags::TransferWrite);
                },
                [&, rgTex, rgFlat, integer](const graph::RenderGraphContext& ctx,
                                            rhi::CommandList& cmd) {
                    cmd.fillBuffer(ctx.buffer(rgFlat), 0ull, flatDesc.size, 0x7F7F7F7Fu);
                    rhi::RenderingAttachment att{};
                    att.texture = ctx.texture(rgTex);
                    att.loadOp = rhi::LoadOp::Clear;
                    att.storeOp = rhi::StoreOp::Store;
                    rhi::RenderingInfo ri{};
                    ri.renderArea = {{0, 0}, {kSize, kSize}};
                    if (integer) {
                        att.layout = rhi::TextureLayout::ColorAttachment;
                        att.clearColor = {{0.0f, 0.0f, 0.0f, 0.0f}};
                        ri.colorAttachments = {att};
                    } else {
                        att.layout = rhi::TextureLayout::DepthStencilAttachment;
                        att.clearDepthStencil = {0.25f, 0u};
                        ri.hasDepthAttachment = true;
                        ri.depthAttachment = att;
                    }
                    cmd.beginRendering(ri);
                    cmd.endRendering();
                });

            renderer::TextureToBufferDesc toBuffer{};
            toBuffer.texture = rgTex;
            toBuffer.buffer = rgFlat;
            toBuffer.components = 1u;
            toBuffer.extent = {kSize, kSize};
            gLastError.clear();
            setLogSink(captureLog);
            flat.addTextureToBuffer(rg, "FlatToBuffer", toBuffer);
            rg.addPass(
                "FlatReadback", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgFlat, rhi::PipelineStage::Transfer,
                                 rhi::AccessFlags::TransferRead);
                    b.writeBuffer(rgRb, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlags::TransferWrite);
                },
                [&, rgFlat, rgRb](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    cmd.copyBuffer(ctx.buffer(rgFlat), ctx.buffer(rgRb), flatDesc.size);
                });
            CYVEYL_CHECK(rg.compile(device.get()).isOk());
            auto cmdRes = device->beginCommandList(rhi::QueueType::Graphics);
            auto allocs = rg.execute(*device, *cmdRes.value());
            CYVEYL_CHECK(allocs.hasValue());
            CYVEYL_CHECK(device->submitAndWait(cmdRes.takeValue()).isOk());
            if (allocs) {
                allocs.value().release(*device);
            }
            setLogSink(nullptr);

            const auto* words =
                static_cast<const u32*>(device->bufferInfo(rbFlat).value().mappedData);
            f32 first = 0.0f;
            std::memcpy(&first, words, sizeof(first));
            std::printf("[INFO] F %s: first word=0x%08X (%.3f) error=\"%s\"\n",
                        integer ? "R32_UINT" : "D32_FLOAT", words[0], static_cast<double>(first),
                        gLastError.c_str());
            if (integer) {
                CYVEYL_CHECK(gLastError.find("integer texture formats") != std::string::npos);
                CYVEYL_CHECK(words[0] == 0x7F7F7F7Fu && words[kSize * kSize - 1u] == 0x7F7F7F7Fu);
            } else {
                CYVEYL_CHECK(gLastError.empty());
                CYVEYL_CHECK(first == 0.25f);
            }
        }
        flat.shutdown();
        device->destroyBuffer(flatBuf);
        device->destroyBuffer(rbFlat);
    }

    // =====================================================================================
    // G. DagCutGpu.slang selects the same DAG cut as cyprisme::selectDagCut (StreamingManager
    //    runs both): same number of clusters once the streaming is steady, with every page
    //    resident and under a budget that keeps some pages out.
    // =====================================================================================
    {
        cyprisme::CookSettings dagCook{};
        dagCook.buildClusterDag = true;
        dagCook.targetPageSizeBytes = 12u * 1024u; // several streaming pages
        dagCook.buildRtMetadata = true;
        auto cooked = cyprisme::cookMesh(makeUvSphere(120.0f, 40, 64), dagCook);
        CYVEYL_CHECK(cooked.hasValue());

        scene::StreamingManager streamer;
        CYVEYL_CHECK(streamer.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot).isOk());

        for (u32 pass = 0u; cooked.hasValue() && pass < 2u; ++pass) {
            const bool strictBudget = pass == 1u;
            auto bytesRes = cyprisme::writeCyprismeToMemory(cooked.value().asset);
            CYVEYL_CHECK(bytesRes.hasValue());
            if (!bytesRes) {
                break;
            }
            auto serialized = bytesRes.takeValue();
            cyprisme::ReadOptions rootOnly{};
            rootOnly.loadAllPages = false;
            rootOnly.loadRootPageOnly = true;
            auto rootRes = cyprisme::readCyprismeFromMemory(
                cyprisme::ByteSpan{serialized.data(), serialized.size()}, rootOnly);
            CYVEYL_CHECK(rootRes.hasValue());
            if (!rootRes) {
                break;
            }
            auto rootAsset = rootRes.takeValue();
            u64 totalPageBytes = 0ull;
            for (const auto& p : rootAsset.pageTable) {
                totalPageBytes += p.uncompressedSize;
            }
            const u64 rootBytes =
                rootAsset.pageTable.empty() ? 16384ull : rootAsset.pageTable[0].uncompressedSize;

            scene::GpuScene gpuScene(*device);
            auto meshRes = gpuScene.uploadAsset(rootAsset, "StreamedSphere");
            CYVEYL_CHECK(meshRes.hasValue());
            if (!meshRes) {
                break;
            }
            const scene::MeshHandle mesh = meshRes.value();
            const cyskalyr::DVec3 meshPos{0.0, 0.0, 0.0};
            CYVEYL_CHECK(gpuScene.addInstance({mesh, meshPos}).hasValue());

            cyprisme::PageStreamerConfig cfg{};
            cfg.budgetBytes = strictBudget ? std::max(rootBytes * 2ull, totalPageBytes / 2ull)
                                           : totalPageBytes * 4ull;
            cfg.maxLoadsPerFrame = 4u;
            CYVEYL_CHECK(streamer
                             .registerStreamedMesh(gpuScene, mesh, std::move(rootAsset),
                                                   std::move(serialized), cfg)
                             .isOk());

            scene::Camera cam;
            cam.setPerspective(1.04719755f, kWidth, kHeight, 10.0f);
            // Far (coarse cut), then close (fine cut: pages requested, some missing if strict)
            const f64 distances[2] = {2500.0, 260.0};
            u64 frame = 1ull;
            for (const f64 distance : distances) {
                cam.lookAt({-distance, 0.0, 0.0}, meshPos);
                // Static camera until the page streaming is steady (bounded)
                bool steady = false;
                scene::StreamingStats st{};
                for (u32 i = 0u; i < 48u && !steady; ++i) {
                    CYVEYL_CHECK(device->waitIdle().isOk());
                    const scene::StreamingStats before = streamer.stats(mesh); // polls the GPU cut
                    CYVEYL_CHECK(
                        streamer.updateMeshStreaming(gpuScene, mesh, meshPos, cam, frame++, 1.0f)
                            .isOk());
                    CYVEYL_CHECK(device->waitIdle().isOk());
                    st = streamer.stats(mesh); // GPU cut of THIS update (same residency mask)
                    steady = st.totalLoads == before.totalLoads &&
                             st.totalEvictions == before.totalEvictions;
                }
                std::printf("[INFO] G %s budget, distance %.0f: steady=%d pages=%u/%u "
                            "cutClusters(CPU)=%u gpuGroups=%u\n",
                            strictBudget ? "strict" : "large", distance, static_cast<int>(steady),
                            st.residentPages, st.totalPages, st.selectedClusters,
                            st.gpuSelectedGroups);
                CYVEYL_CHECK(st.selectedClusters > 0u);
                if (!strictBudget) {
                    CYVEYL_CHECK(steady);
                }
                if (steady) {
                    CYVEYL_CHECK(st.gpuSelectedGroups == st.selectedClusters);
                }
            }
            CYVEYL_CHECK(device->waitIdle().isOk());
            (void)streamer.stats(mesh);
            gpuScene.clear();
        }
        streamer.shutdown();
    }

    device->destroyBuffer(rbVisBuf);
    device->destroyBuffer(rbCntBuf);
    device->destroyBuffer(rbClBuf);
    pipeRef.shutdown();
    pipeLow.shutdown();
    pipeSmall.shutdown();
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
        std::fprintf(stderr, "Cyveyl ClusterCullingRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl ClusterCullingRegression PASSED\n");
    return 0;
}
