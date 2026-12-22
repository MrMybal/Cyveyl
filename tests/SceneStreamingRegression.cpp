// Streamed Cyprisme meshes: ray tracing of a mesh whose LOD 0 pages are not resident, page loads
// that fail, the idle wait of the asynchronous path, re-registration and the instance transform
// in the DAG cut selection.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include "../src/scene/MeshletLod.h"

#include <chrono>
#include <cyprisme/cook/Cooker.h>
#include <cyprisme/cook/Writer.h>
#include <cyprisme/runtime/Reader.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] SceneStreamingRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

using cyveyl::u32;
using cyveyl::u64;
using cyveyl::u8;
using cyveyl::usize;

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

u64 nodeKey(u32 pageIndex, u32 localMeshlet) {
    return (static_cast<u64>(pageIndex) << 32u) | localMeshlet;
}

// Area and open edges of a set of meshlets. Vertices are welded by decoded position; an edge used
// by an odd number of triangles lies on a border: the UV seam of the sphere (its two sides are
// not at the same positions, sin(2 pi) is not 0 in float), or a hole.
struct SurfaceProbe {
    std::map<std::array<u32, 3>, u32> positionIds;
    std::unordered_map<u64, u32> edgeUses;
    double area = 0.0;

    void add(const cyprisme::CyprismeAsset& asset, const cyprisme::MeshletPageData& page,
             u32 meshletIndex) {
        const auto& m = page.meshlets[meshletIndex];
        for (u32 t = 0u; t < m.triangleCount; ++t) {
            cyskalyr::Vec3 p[3];
            u32 id[3];
            for (u32 k = 0u; k < 3u; ++k) {
                const u8 local = page.meshletTriangles[m.triangleOffset + t * 3u + k];
                p[k] = asset.decodePosition(page, page.meshletVertices[m.vertexOffset + local]);
                std::array<u32, 3> bits{};
                const float xyz[3] = {p[k].x + 0.0f, p[k].y + 0.0f, p[k].z + 0.0f}; // -0 -> +0
                std::memcpy(bits.data(), xyz, sizeof(xyz));
                id[k] = positionIds.emplace(bits, static_cast<u32>(positionIds.size())).first->second;
            }
            area += 0.5 *
                    static_cast<double>(cyskalyr::length(cyskalyr::cross(p[1] - p[0], p[2] - p[0])));
            if (id[0] == id[1] || id[1] == id[2] || id[0] == id[2]) {
                continue; // degenerate once welded: no surface, no edge
            }
            for (u32 k = 0u; k < 3u; ++k) {
                const u32 a = std::min(id[k], id[(k + 1u) % 3u]);
                const u32 b = std::max(id[k], id[(k + 1u) % 3u]);
                ++edgeUses[(static_cast<u64>(a) << 32u) | b];
            }
        }
    }

    [[nodiscard]] usize openEdges() const {
        usize open = 0u;
        for (const auto& [edge, uses] : edgeUses) {
            open += (uses & 1u) != 0u ? 1u : 0u;
        }
        return open;
    }
};

struct CutReport {
    bool valid = false;  // a uniform error threshold selects exactly the cut, all of it resident
    bool finest = false; // no finer threshold is served by the resident pages
    bool isLod0 = false;
    usize meshlets = 0u;
    double area = 0.0;
    usize openEdges = 0u;
    // What the BLAS used to be built from: the LOD 0 clusters of the resident pages.
    usize lod0Meshlets = 0u;
    usize lod0OpenEdges = 0u;
};

// Checks detail::selectResidentRtCut(asset) against the definition of a crack-free cut, evaluated
// here on the whole DAG: { error <= t < parentError } for one threshold t.
CutReport inspectResidentRtCut(const cyprisme::CyprismeAsset& asset) {
    CutReport report{};
    const cyveyl::scene::detail::ResidentRtCut cut =
        cyveyl::scene::detail::selectResidentRtCut(asset);
    report.isLod0 = cut.isLod0;
    report.meshlets = cut.meshlets.size();
    if (cut.meshlets.empty()) {
        return report;
    }

    std::unordered_set<u64> cutKeys;
    SurfaceProbe cutSurface;
    for (const auto& ref : cut.meshlets) {
        const auto& page = asset.pages[ref.pageSlot];
        cutKeys.insert(nodeKey(page.pageIndex, ref.localMeshletIndex));
        cutSurface.add(asset, page, ref.localMeshletIndex);
    }
    report.area = cutSurface.area;
    report.openEdges = cutSurface.openEdges();
    const bool noDuplicate = cutKeys.size() == cut.meshlets.size();

    SurfaceProbe lod0Surface;
    for (const auto& node : asset.dagNodes) {
        const auto* page = node.lodLevel == 0u ? asset.findResidentPage(node.pageIndex) : nullptr;
        if (page != nullptr && node.childOffset < page->meshlets.size()) {
            lod0Surface.add(asset, *page, node.childOffset);
            ++report.lod0Meshlets;
        }
    }
    report.lod0OpenEdges = lod0Surface.openEdges();

    float tLow = 0.0f;
    float tHigh = 3.0e38f;
    for (const auto& node : asset.dagNodes) {
        if (cutKeys.count(nodeKey(node.pageIndex, node.childOffset)) != 0u) {
            tLow = std::max(tLow, node.error);
            tHigh = std::min(tHigh, node.parentError);
        }
    }
    // Every cluster the threshold selects is in the cut (none missing: no hole), and the cut
    // holds nothing else (no two levels of detail over the same surface).
    std::unordered_set<u64> expected;
    for (const auto& node : asset.dagNodes) {
        if (node.error <= tLow && node.parentError > tLow) {
            expected.insert(nodeKey(node.pageIndex, node.childOffset));
        }
    }
    report.valid = noDuplicate && tLow < tHigh && expected == cutKeys;

    // Finest: any threshold below tLow selects a cluster whose page is not resident.
    report.finest = true;
    std::vector<float> finer{0.0f};
    for (const auto& node : asset.dagNodes) {
        if (node.error < tLow) {
            finer.push_back(node.error);
        }
    }
    for (const float t : finer) {
        bool allResident = true;
        for (const auto& node : asset.dagNodes) {
            if (node.error <= t && node.parentError > t) {
                const auto* page = asset.findResidentPage(node.pageIndex);
                if (page == nullptr || node.childOffset >= page->meshlets.size()) {
                    allResident = false;
                    break;
                }
            }
        }
        if (allResident) {
            report.finest = false;
            break;
        }
    }
    return report;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylSceneStreamingRegression";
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
    const bool hasRayQuery = device->capabilities().hasRayQuery;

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

    constexpr u32 kW = 192u;
    constexpr u32 kH = 192u;
    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto outTex = device->createTexture(outDesc).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    // One cooked sphere for every part: a cluster DAG split into many small pages.
    constexpr float kRadius = 120.0f;
    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.targetPageSizeBytes = 12u * 1024u;
    cookCfg.buildRtMetadata = true;
    auto cooked = cyprisme::cookMesh(makeHiResSphere(kRadius, 40, 64), cookCfg);
    CYVEYL_CHECK(cooked.hasValue());
    if (!cooked.hasValue()) return 1;
    auto bytesRes = cyprisme::writeCyprismeToMemory(cooked.value().asset);
    CYVEYL_CHECK(bytesRes.hasValue());
    if (!bytesRes.hasValue()) return 1;
    const std::vector<u8> serialized = bytesRes.takeValue();
    const cyprisme::ByteSpan serializedSpan{serialized.data(), serialized.size()};

    cyprisme::ReadOptions rootOnlyOpts{};
    rootOnlyOpts.loadAllPages = false;
    rootOnlyOpts.loadRootPageOnly = true;
    auto readRootOnly = [&]() {
        return cyprisme::readCyprismeFromMemory(serializedSpan, rootOnlyOpts).takeValue();
    };
    const cyprisme::CyprismeAsset rootAsset = readRootOnly();
    const cyprisme::CyprismeAsset fullAsset =
        cyprisme::readCyprismeFromMemory(serializedSpan).takeValue();

    u64 totalPageBytes = 0ull;
    u32 lod0StreamedPages = 0u; // pages other than the root one that hold LOD 0 clusters
    for (const auto& p : rootAsset.pageTable) {
        totalPageBytes += p.uncompressedSize;
        if (!p.isRootPage() && p.lodMin == 0u) {
            ++lod0StreamedPages;
        }
    }
    CYVEYL_CHECK(rootAsset.pageTable.size() >= 4u);
    CYVEYL_CHECK(rootAsset.pages.size() == 1u);
    CYVEYL_CHECK(lod0StreamedPages >= 3u);

    // =========================================================================
    // PART 1 (CPU): the BLAS source of a partially resident mesh is a crack-free cut
    // =========================================================================
    {
        const double sphereArea = 4.0 * 3.14159265358979323846 * kRadius * kRadius;

        const CutReport full = inspectResidentRtCut(fullAsset);
        u32 lod0Nodes = 0u;
        for (const auto& node : fullAsset.dagNodes) {
            lod0Nodes += node.lodLevel == 0u ? 1u : 0u;
        }
        CYVEYL_CHECK(full.isLod0);
        CYVEYL_CHECK(full.valid);
        CYVEYL_CHECK(full.meshlets == lod0Nodes);
        CYVEYL_CHECK(full.area > 0.97 * sphereArea && full.area < 1.01 * sphereArea);
        // The borders of the sphere itself (UV seam): any cut with more has a hole.
        const usize seamEdges = full.openEdges;

        // Root page only: the coarsest clusters, none of LOD 0.
        const CutReport root = inspectResidentRtCut(rootAsset);
        CYVEYL_CHECK(!root.isLod0);
        CYVEYL_CHECK(root.meshlets > 0u);
        CYVEYL_CHECK(root.valid);
        CYVEYL_CHECK(root.finest);
        // No hole, however coarse (the cooker simplifies the last levels far beyond the shape:
        // no bound on the area).
        CYVEYL_CHECK(root.openEdges == seamEdges && root.area > 0.0);
        CYVEYL_CHECK(root.lod0Meshlets == 0u); // nothing to build the old LOD 0 BLAS from

        // Every other page in turn added to the root: holes in every level of detail.
        u32 partialChecked = 0u;
        for (u32 phase = 0u; phase < 3u; ++phase) {
            cyprisme::CyprismeAsset partial = readRootOnly();
            for (const auto& desc : partial.pageTable) {
                if (desc.isRootPage() || (desc.pageIndex % 3u) != phase) {
                    continue;
                }
                auto page = cyprisme::readCyprismePageFromMemory(serializedSpan, partial,
                                                                 desc.pageIndex);
                CYVEYL_CHECK(page.hasValue());
                if (page.hasValue()) {
                    partial.pages.push_back(page.takeValue());
                }
            }
            const CutReport part = inspectResidentRtCut(partial);
            CYVEYL_CHECK(part.meshlets > 0u);
            CYVEYL_CHECK(part.valid);
            CYVEYL_CHECK(part.finest);
            CYVEYL_CHECK(part.openEdges == seamEdges && part.area > 0.0);
            // The resident LOD 0 clusters alone, the old BLAS source, are a surface full of holes.
            CYVEYL_CHECK(part.lod0Meshlets > 0u && part.lod0Meshlets < full.meshlets);
            CYVEYL_CHECK(part.lod0OpenEdges > seamEdges);
            std::printf("[INFO] Resident RT cut, %zu/%zu pages: %zu meshlets, area ratio %.3f, "
                        "open edges %zu, lod0=%d (resident LOD 0 clusters alone: %zu meshlets, "
                        "%zu open edges)\n",
                        partial.pages.size(), partial.pageTable.size(), part.meshlets,
                        part.area / sphereArea, part.openEdges, static_cast<int>(part.isLod0),
                        part.lod0Meshlets, part.lod0OpenEdges);
            ++partialChecked;
        }
        CYVEYL_CHECK(partialChecked == 3u);

        // Every page but one of LOD 0: the cut stays close to LOD 0 (it does not fall back to the
        // root clusters) and still has no hole.
        {
            cyprisme::CyprismeAsset almost = readRootOnly();
            bool skipped = false;
            for (const auto& desc : almost.pageTable) {
                if (desc.isRootPage()) {
                    continue;
                }
                if (!skipped && desc.lodMin == 0u) {
                    skipped = true;
                    continue;
                }
                auto page = cyprisme::readCyprismePageFromMemory(serializedSpan, almost,
                                                                 desc.pageIndex);
                CYVEYL_CHECK(page.hasValue());
                if (page.hasValue()) {
                    almost.pages.push_back(page.takeValue());
                }
            }
            const CutReport almostCut = inspectResidentRtCut(almost);
            CYVEYL_CHECK(skipped && !almostCut.isLod0);
            CYVEYL_CHECK(almostCut.valid && almostCut.finest);
            CYVEYL_CHECK(almostCut.openEdges == seamEdges);
            CYVEYL_CHECK(almostCut.meshlets > root.meshlets * 4u);
            CYVEYL_CHECK(almostCut.area > 0.97 * sphereArea && almostCut.area < 1.01 * sphereArea);
            CYVEYL_CHECK(almostCut.lod0OpenEdges > seamEdges);
            std::printf("[INFO] Resident RT cut, one LOD 0 page missing: %zu meshlets, area ratio "
                        "%.3f, open edges %zu (resident LOD 0 clusters alone: %zu open edges)\n",
                        almostCut.meshlets, almostCut.area / sphereArea, almostCut.openEdges,
                        almostCut.lod0OpenEdges);
        }
        std::printf("[INFO] Resident RT cut: root only %zu meshlets (area ratio %.3f), full %zu "
                    "meshlets (area ratio %.3f), %zu seam edges\n",
                    root.meshlets, root.area / sphereArea, full.meshlets, full.area / sphereArea,
                    seamEdges);
    }

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    const cyskalyr::DVec3 meshPos{0.0, 0.0, 0.0};

    auto addSun = [](scene::GpuScene& s) {
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.4f, 0.5f, 0.8f};
        sun.intensity = 3.5f;
        s.addLight(sun);
    };

    // =========================================================================
    // PART 2: Hybrid ray tracing of a streamed mesh, from its root page to LOD 0
    // =========================================================================
    if (hasRayQuery) {
        scene::GpuScene rtSceneGpu(*device);
        auto meshH = rtSceneGpu.uploadAsset(rootAsset, "StreamedRtSphere").takeValue();
        const u32 matIdx = rtSceneGpu.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.35f, 0.65f, 0.90f).roughness(0.35f).build());
        (void)rtSceneGpu.addInstance({meshH, meshPos, {}, {1, 1, 1}, matIdx});
        addSun(rtSceneGpu);

        cyprisme::PageStreamerConfig sCfg{};
        sCfg.budgetBytes = totalPageBytes * 2ull; // everything fits
        sCfg.maxLoadsPerFrame = 4u;
        CYVEYL_CHECK(streamer.registerStreamedMesh(rtSceneGpu, meshH, readRootOnly(), serialized, sCfg)
                         .isOk());

        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::Hybrid;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;

        // Only the root page is resident: no LOD 0 cluster to build the BLAS from.
        cam.lookAt({-420.0, 0.0, 0.0}, meshPos);
        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(rtSceneGpu, cam, rt, rs).isOk());
        CYVEYL_CHECK(renderer.rtScene() != nullptr);
        if (renderer.rtScene() != nullptr) {
            const auto rtStats = renderer.rtScene()->stats();
            CYVEYL_CHECK(rtStats.tlasValid);
            CYVEYL_CHECK(rtStats.blasCount == 1u);
            CYVEYL_CHECK(rtStats.instanceCount == 1u);
            CYVEYL_CHECK(rtStats.residentCutBlasCount == 1u);
        }

        // Stream towards LOD 0: the BLAS follows the resident pages, every frame renders.
        bool reachedLod0 = false;
        u32 framesToLod0 = 0u;
        for (u32 f = 0u; f < 80u && !reachedLod0 && renderer.rtScene() != nullptr; ++f) {
            CYVEYL_CHECK(
                streamer.updateMeshStreaming(rtSceneGpu, meshH, meshPos, cam, f + 1u, 0.02f).isOk());
            CYVEYL_CHECK(renderer.renderFrame(rtSceneGpu, cam, rt, rs).isOk());
            const auto rtStats = renderer.rtScene()->stats();
            CYVEYL_CHECK(rtStats.tlasValid && rtStats.blasCount == 1u);
            reachedLod0 = rtStats.residentCutBlasCount == 0u;
            framesToLod0 = f + 1u;
        }
        CYVEYL_CHECK(reachedLod0);
        const auto st = streamer.stats(meshH);
        std::printf("[INFO] Streamed mesh in Hybrid: LOD 0 BLAS after %u frames, pages=%u/%u, "
                    "loads=%u\n",
                    framesToLod0, st.residentPages, st.totalPages, st.totalLoads);
        CYVEYL_CHECK(st.totalLoads >= lod0StreamedPages);

        // Registering the mesh again (root page only) replaces the registration: the mesh and
        // its BLAS go back to the coarse cut.
        CYVEYL_CHECK(streamer.registerStreamedMesh(rtSceneGpu, meshH, readRootOnly(), serialized, sCfg)
                         .isOk());
        const auto stAgain = streamer.stats(meshH);
        CYVEYL_CHECK(stAgain.residentPages == 1u && stAgain.totalLoads == 0u);
        // The geometry swap waits for its upload (no CPU wait on the Transfer timeline): the
        // BLAS follows within a few frames, and every frame in between still has a valid one.
        bool backToCoarse = false;
        for (u32 f = 0u; f < 16u && !backToCoarse && renderer.rtScene() != nullptr; ++f) {
            CYVEYL_CHECK(renderer.renderFrame(rtSceneGpu, cam, rt, rs).isOk());
            const auto rtStats = renderer.rtScene()->stats();
            CYVEYL_CHECK(rtStats.tlasValid && rtStats.blasCount == 1u);
            backToCoarse = rtStats.residentCutBlasCount == 1u;
        }
        CYVEYL_CHECK(backToCoarse);

        // Unregistered: the mesh keeps its pages and is not streamed any more.
        streamer.unregisterStreamedMesh(meshH);
        CYVEYL_CHECK(streamer.stats(meshH).totalPages == 0u);
        CYVEYL_CHECK(
            streamer.updateMeshStreaming(rtSceneGpu, meshH, meshPos, cam, 200u, 0.02f).code ==
            StatusCode::NotFound);
        CYVEYL_CHECK(renderer.renderFrame(rtSceneGpu, cam, rt, rs).isOk());

        rtSceneGpu.clear();
        if (renderer.rtScene() != nullptr) {
            renderer.rtScene()->clear();
        }

        // The TLAS instance indices are compact: removing an instance renumbers the ones after
        // it, which whatever is kept across frames by index (ReSTIR PT reservoirs) has to learn.
        scene::GpuScene idxScene(*device);
        auto idxMesh = idxScene.uploadAsset(fullAsset, "IndexedSphere").takeValue();
        const u32 idxMat = idxScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).roughness(0.5f).build());
        auto firstInst =
            idxScene.addInstance({idxMesh, {0.0, -300.0, 0.0}, {}, {1, 1, 1}, idxMat}).takeValue();
        (void)idxScene.addInstance({idxMesh, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, idxMat});
        (void)idxScene.addInstance({idxMesh, {0.0, 300.0, 0.0}, {}, {1, 1, 1}, idxMat});
        addSun(idxScene);
        cam.lookAt({-900.0, 0.0, 0.0}, meshPos);
        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(idxScene, cam, rt, rs).isOk());
        if (renderer.rtScene() != nullptr) {
            const u64 indexVersion = renderer.rtScene()->instanceIndexVersion();
            CYVEYL_CHECK(renderer.renderFrame(idxScene, cam, rt, rs).isOk());
            CYVEYL_CHECK(renderer.rtScene()->instanceIndexVersion() == indexVersion);
            // Appended: the existing indices keep their instance.
            (void)idxScene.addInstance({idxMesh, {0.0, 0.0, 300.0}, {}, {1, 1, 1}, idxMat});
            CYVEYL_CHECK(renderer.renderFrame(idxScene, cam, rt, rs).isOk());
            CYVEYL_CHECK(renderer.rtScene()->instanceIndexVersion() == indexVersion);
            CYVEYL_CHECK(renderer.rtScene()->stats().instanceCount == 4u);
            // First one removed: every index now names the next instance.
            CYVEYL_CHECK(idxScene.removeInstance(firstInst));
            CYVEYL_CHECK(renderer.renderFrame(idxScene, cam, rt, rs).isOk());
            CYVEYL_CHECK(renderer.rtScene()->instanceIndexVersion() != indexVersion);
            CYVEYL_CHECK(renderer.rtScene()->stats().instanceCount == 3u);
        }
        idxScene.clear();
        if (renderer.rtScene() != nullptr) {
            renderer.rtScene()->clear();
        }
    }

    // =========================================================================
    // PART 3: a page that fails to load (corrupted bytes), synchronous then asynchronous
    // =========================================================================
    {
        // Corrupt the blob of one LOD 0 page; the page table and the other pages stay intact.
        std::vector<u8> corrupted = serialized;
        u32 badPage = 0xFFFFFFFFu;
        auto header = cyprisme::inspectCyprismeHeader(serializedSpan);
        CYVEYL_CHECK(header.hasValue());
        if (header.hasValue()) {
            u64 blobBase = 0ull;
            for (const auto& section : header.value().sections) {
                if (section.type == cyprisme::SectionType::StreamingPagesBlob) {
                    blobBase = section.offset;
                }
            }
            for (const auto& desc : rootAsset.pageTable) {
                if (!desc.isRootPage() && desc.lodMin == 0u && desc.compressedSize >= 64u) {
                    badPage = desc.pageIndex;
                    const u64 first = blobBase + desc.blobOffset + desc.compressedSize / 2u;
                    for (u64 b = first; b < first + 16ull && b < corrupted.size(); ++b) {
                        corrupted[static_cast<usize>(b)] ^= 0xFFu;
                    }
                    break;
                }
            }
        }
        CYVEYL_CHECK(badPage != 0xFFFFFFFFu);
        const cyprisme::ByteSpan corruptedSpan{corrupted.data(), corrupted.size()};
        u32 unreadablePages = 0u;
        for (const auto& desc : rootAsset.pageTable) {
            const bool readable =
                cyprisme::readCyprismePageFromMemory(corruptedSpan, rootAsset, desc.pageIndex)
                    .hasValue();
            unreadablePages += readable ? 0u : 1u;
            CYVEYL_CHECK(readable == (desc.pageIndex != badPage));
        }
        CYVEYL_CHECK(unreadablePages == 1u);

        scene::GpuScene failScene(*device);
        auto meshH = failScene.uploadAsset(rootAsset, "StreamedCorruptedSphere").takeValue();
        const u32 matIdx = failScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.80f, 0.55f, 0.30f).roughness(0.45f).build());
        (void)failScene.addInstance({meshH, meshPos, {}, {1, 1, 1}, matIdx});
        addSun(failScene);

        cyprisme::PageStreamerConfig sCfg{};
        sCfg.budgetBytes = totalPageBytes * 2ull;
        sCfg.maxLoadsPerFrame = 4u;
        CYVEYL_CHECK(
            streamer.registerStreamedMesh(failScene, meshH, readRootOnly(), corrupted, sCfg).isOk());

        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        cam.lookAt({-420.0, 0.0, 0.0}, meshPos);
        renderer.resetTemporalHistory();

        // --- synchronous: the failing page is reported once, the others load and are drawn
        u32 failedUpdates = 0u;
        for (u32 f = 1u; f <= 12u; ++f) {
            const Status upd = streamer.updateMeshStreaming(failScene, meshH, meshPos, cam, f, 0.02f);
            failedUpdates += upd.isOk() ? 0u : 1u;
            CYVEYL_CHECK(renderer.renderFrame(failScene, cam, rt, rs).isOk());
        }
        auto st = streamer.stats(meshH);
        std::printf("[INFO] Corrupted page %u (sync): failedUpdates=%u failedPageLoads=%u "
                    "inBackoff=%u loads=%u pages=%u/%u\n",
                    badPage, failedUpdates, st.failedPageLoads, st.pagesInBackoff, st.totalLoads,
                    st.residentPages, st.totalPages);
        CYVEYL_CHECK(failedUpdates == 1u); // not once per frame: the page waits for its retry
        CYVEYL_CHECK(st.failedPageLoads == 1u);
        CYVEYL_CHECK(st.pagesInBackoff == 1u);
        CYVEYL_CHECK(st.totalLoads >= lod0StreamedPages - 1u);
        CYVEYL_CHECK(st.residentPages == st.totalLoads + 1u);
        CYVEYL_CHECK(st.selectedClusters > 0u);
        // The GPU scene holds the pages that did load, although updates failed meanwhile.
        const cyprisme::CyprismeAsset* gpuAsset = failScene.meshAssetSnapshot(meshH);
        CYVEYL_CHECK(gpuAsset != nullptr);
        if (gpuAsset != nullptr) {
            CYVEYL_CHECK(gpuAsset->pages.size() == st.residentPages);
            CYVEYL_CHECK(gpuAsset->findResidentPage(badPage) == nullptr);
        }

        // The retry comes after the delay, and fails again.
        const Status retry = streamer.updateMeshStreaming(failScene, meshH, meshPos, cam, 60u, 0.02f);
        CYVEYL_CHECK(!retry.isOk());
        CYVEYL_CHECK(streamer.stats(meshH).failedPageLoads == 2u);
        CYVEYL_CHECK(
            streamer.updateMeshStreaming(failScene, meshH, meshPos, cam, 61u, 0.02f).isOk());
        CYVEYL_CHECK(streamer.stats(meshH).failedPageLoads == 2u);
        CYVEYL_CHECK(renderer.renderFrame(failScene, cam, rt, rs).isOk());

        // --- asynchronous, registered again from the root page
        CYVEYL_CHECK(
            streamer.registerStreamedMesh(failScene, meshH, readRootOnly(), corrupted, sCfg).isOk());
        st = streamer.stats(meshH);
        CYVEYL_CHECK(st.residentPages == 1u && st.failedPageLoads == 0u && st.totalLoads == 0u);

        u32 firstBatch = 0u;
        for (u32 f = 0u; f < 10u; ++f) {
            const u64 frame = 100ull + f;
            const auto before = streamer.stats(meshH);
            CYVEYL_CHECK(
                streamer.updateMeshStreamingAsync(failScene, meshH, meshPos, cam, frame, 0.02f)
                    .isOk());
            const u32 requested = streamer.stats(meshH).inFlightDecodeJobs;
            if (f == 0u) {
                firstBatch = requested;
            }
            CYVEYL_CHECK(streamer.waitForAsyncStreamingIdle(failScene, meshH, frame, 5000u).isOk());
            const auto after = streamer.stats(meshH);
            // Idle means decoded: every page requested above was installed or reported failed.
            CYVEYL_CHECK(after.inFlightDecodeJobs == 0u);
            CYVEYL_CHECK(after.inFlightGpuTransfers == 0u);
            CYVEYL_CHECK((after.totalLoads - before.totalLoads) +
                             (after.failedPageLoads - before.failedPageLoads) ==
                         requested);
            CYVEYL_CHECK(renderer.renderFrame(failScene, cam, rt, rs).isOk());
        }
        st = streamer.stats(meshH);
        std::printf("[INFO] Corrupted page %u (async): firstBatch=%u failedPageLoads=%u "
                    "inBackoff=%u loads=%u pages=%u/%u\n",
                    badPage, firstBatch, st.failedPageLoads, st.pagesInBackoff, st.totalLoads,
                    st.residentPages, st.totalPages);
        CYVEYL_CHECK(firstBatch == sCfg.maxLoadsPerFrame);
        CYVEYL_CHECK(st.failedPageLoads == 1u);
        CYVEYL_CHECK(st.pagesInBackoff == 1u);
        CYVEYL_CHECK(st.totalLoads >= lod0StreamedPages - 1u);
        CYVEYL_CHECK(st.residentPages == st.totalLoads + 1u);
        gpuAsset = failScene.meshAssetSnapshot(meshH);
        CYVEYL_CHECK(gpuAsset != nullptr && gpuAsset->pages.size() == st.residentPages);

        streamer.unregisterStreamedMesh(meshH);
        failScene.clear();
    }

    // =========================================================================
    // PART 4: the DAG cut follows the rotation and the scale of the instance
    // =========================================================================
    {
        scene::GpuScene xfScene(*device);
        auto meshH = xfScene.uploadAsset(rootAsset, "StreamedTransformedSphere").takeValue();
        cyprisme::PageStreamerConfig sCfg{};
        sCfg.budgetBytes = totalPageBytes * 2ull;
        sCfg.maxLoadsPerFrame = 64u;
        CYVEYL_CHECK(
            streamer.registerStreamedMesh(xfScene, meshH, readRootOnly(), serialized, sCfg).isOk());

        // The camera 4 m from the mesh in the mesh's own space, off every axis.
        const cyskalyr::Vec3 localCam{-330.0f, 180.0f, 140.0f};
        const cyskalyr::Quat rot =
            cyskalyr::Quat::fromAxisAngle(cyskalyr::Vec3{0.0f, 0.0f, 1.0f}, 1.1f);
        constexpr f32 kScale = 4.0f;
        const cyskalyr::Vec3 worldCamF = cyskalyr::rotate(rot, localCam * kScale);
        const cyskalyr::DVec3 worldCam{worldCamF.x, worldCamF.y, worldCamF.z};

        // Reference: the instance without rotation nor scale, seen from localCam. Loads the pages.
        cam.lookAt({localCam.x, localCam.y, localCam.z}, meshPos);
        for (u32 f = 1u; f <= 4u; ++f) {
            CYVEYL_CHECK(
                streamer.updateMeshStreaming(xfScene, meshH, meshPos, cam, f, 1.0f).isOk());
        }
        const u32 refClusters = streamer.stats(meshH).selectedClusters;

        // Same view of the mesh, the instance rotated and 4 times larger.
        cam.lookAt(worldCam, meshPos);
        CYVEYL_CHECK(streamer
                         .updateMeshStreaming(xfScene, meshH, meshPos, rot,
                                              cyskalyr::Vec3{kScale, kScale, kScale}, cam, 5u, 1.0f)
                         .isOk());
        const u32 xfClusters = streamer.stats(meshH).selectedClusters;

        // The overload without transform sees a small mesh 16 m away: a coarser cut.
        CYVEYL_CHECK(streamer.updateMeshStreaming(xfScene, meshH, meshPos, cam, 6u, 1.0f).isOk());
        const u32 untransformedClusters = streamer.stats(meshH).selectedClusters;

        // The asynchronous overload selects as the synchronous one.
        CYVEYL_CHECK(streamer
                         .updateMeshStreamingAsync(xfScene, meshH, meshPos, rot,
                                                   cyskalyr::Vec3{kScale, kScale, kScale}, cam, 7u,
                                                   1.0f)
                         .isOk());
        const u32 xfAsyncClusters = streamer.stats(meshH).selectedClusters;
        CYVEYL_CHECK(streamer.waitForAsyncStreamingIdle(xfScene, meshH, 7u, 5000u).isOk());

        std::printf("[INFO] DAG cut vs instance transform: reference=%u transformed=%u (async %u) "
                    "ignoring the transform=%u\n",
                    refClusters, xfClusters, xfAsyncClusters, untransformedClusters);
        const u32 tolerance = std::max(2u, refClusters / 50u);
        CYVEYL_CHECK(refClusters > 8u);
        CYVEYL_CHECK(xfClusters + tolerance >= refClusters && xfClusters <= refClusters + tolerance);
        CYVEYL_CHECK(xfAsyncClusters == xfClusters);
        CYVEYL_CHECK(untransformedClusters * 2u < refClusters);

        streamer.unregisterStreamedMesh(meshH);
        xfScene.clear();
    }

    // =========================================================================
    // PART 5 (RHI O3): pages that arrive while an upload is on its way go in the next one
    // =========================================================================
    {
        scene::GpuScene busyScene(*device);
        auto meshH = busyScene.uploadAsset(rootAsset, "StreamedBusySphere").takeValue();
        cyprisme::PageStreamerConfig sCfg{};
        sCfg.budgetBytes = totalPageBytes * 2ull;
        sCfg.maxLoadsPerFrame = 1u;
        CYVEYL_CHECK(
            streamer.registerStreamedMesh(busyScene, meshH, readRootOnly(), serialized, sCfg)
                .isOk());
        cam.lookAt({-330.0, 180.0, 140.0}, meshPos);
        CYVEYL_CHECK(device->waitIdle().isOk());
        // RHI B14: no time to wait: the answer says whether everything is there
        CYVEYL_CHECK(
            streamer.updateMeshStreamingAsync(busyScene, meshH, meshPos, cam, 1u, 0.02f).isOk());
        const Status noTime = streamer.waitForAsyncStreamingIdle(busyScene, meshH, 1u, 0u);
        const bool idle = streamer.stats(meshH).inFlightDecodeJobs == 0u &&
                          busyScene.pendingAsyncUploadCount() == 0u;
        std::printf("[INFO] waitForAsyncStreamingIdle(0 ms): %s, %s\n", statusCodeName(noTime.code),
                    idle ? "idle" : "not idle");
        CYVEYL_CHECK(noTime.code == (idle ? StatusCode::Ok : StatusCode::Timeout));

        const auto before = device->stagingRingStats();
        u32 most = 0u;
        u64 frame = 2ull;
        // As fast as the CPU can: uploads are still on their way when the next page is decoded
        using Clock = std::chrono::steady_clock;
        u32 resident = 0u;
        auto lastPage = Clock::now(); // the pages of the view are there: none came for a while
        while (Clock::now() - lastPage < std::chrono::milliseconds(300)) {
            if (const u32 now = streamer.stats(meshH).residentPages; now != resident) {
                resident = now;
                lastPage = Clock::now();
            }
            CYVEYL_CHECK(
                streamer.updateMeshStreamingAsync(busyScene, meshH, meshPos, cam, frame++, 0.02f)
                    .isOk());
            most = std::max(most, busyScene.pendingAsyncUploadCount());
        }
        CYVEYL_CHECK(streamer.waitForAsyncStreamingIdle(busyScene, meshH, frame, 5000u).isOk());
        CYVEYL_CHECK(streamer.waitForAsyncStreamingIdle(busyScene, meshH, frame, 0u).isOk());
        const auto after = device->stagingRingStats();
        const auto st = streamer.stats(meshH);
        std::printf("[INFO] Pages while uploads are in flight: %u pages, %llu frames, at most %u "
                    "uploads at once, %.1f MiB sent\n",
                    st.residentPages, static_cast<unsigned long long>(frame), most,
                    static_cast<double>(after.totalUploadedBytes - before.totalUploadedBytes) /
                        (1024.0 * 1024.0));
        CYVEYL_CHECK(most == 1u);
        CYVEYL_CHECK(st.residentPages > lod0StreamedPages);
        // The last changes are on the GPU too
        CYVEYL_CHECK(busyScene.pendingAsyncUploadCount() == 0u);
        const auto last = busyScene.meshAssetSnapshot(meshH);
        CYVEYL_CHECK(last != nullptr && last->pages.size() == st.residentPages);
        streamer.unregisterStreamedMesh(meshH);
        busyScene.clear();
    }

    streamer.shutdown();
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
        std::fprintf(stderr, "Cyveyl SceneStreamingRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    if (cyveyl::test::skipWithoutRayQuery(*device, "SceneStreamingRegression (ray-traced part)")) {
        return cyveyl::test::kSkipExitCode;
    }
    std::printf("Cyveyl SceneStreamingRegression PASSED\n");
    return 0;
}
