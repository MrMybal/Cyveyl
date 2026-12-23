// The massive instance batches draw what ordinary instances draw:
//  * at every level of detail of a mesh, with the parts that have no coarser version (a root of the
//    cluster DAG at a fine level), in the image and in the shadow maps; the same for an ordinary
//    instance whose level is forced, and for a mesh whose fine pages are not loaded;
//  * in the frame that uncovers them, with the two-pass Hi-Z culling.
#include "RenderFixture.h"

using namespace cyveyl;

namespace {

constexpr u32 kW = 256u;
constexpr u32 kH = 192u;
constexpr f64 kSphereY = -120.0;
constexpr f64 kKnobY = 150.0;

// A fine sphere and, apart, a small box: twelve triangles, nothing to simplify
[[nodiscard]] cyprisme::RawMesh makeSphereAndKnob() {
    constexpr u32 kStacks = 96u;
    constexpr u32 kSlices = 128u;
    constexpr f32 kPi = 3.14159265f;
    cyprisme::RawMesh m = test::makeBox(40.0f, 40.0f, 40.0f);
    for (cyskalyr::Vec3& p : m.positions) {
        p.y += static_cast<f32>(kKnobY);
    }
    const u32 boxIndices = static_cast<u32>(m.indices.size());
    const u32 base = static_cast<u32>(m.positions.size());
    for (u32 i = 0u; i <= kStacks; ++i) {
        const f32 phi = kPi * static_cast<f32>(i) / kStacks;
        for (u32 j = 0u; j <= kSlices; ++j) {
            const f32 theta = 2.0f * kPi * static_cast<f32>(j) / kSlices;
            const cyskalyr::Vec3 n{-std::sin(phi) * std::sin(theta), std::sin(phi) * std::cos(theta),
                                   std::cos(phi)};
            m.positions.push_back(
                {n.x * 100.0f, n.y * 100.0f + static_cast<f32>(kSphereY), n.z * 100.0f});
            m.normals.push_back(n);
            m.uv0.push_back({static_cast<f32>(j) / kSlices, static_cast<f32>(i) / kStacks});
        }
    }
    for (u32 i = 0u; i < kStacks; ++i) {
        for (u32 j = 0u; j < kSlices; ++j) {
            const u32 a = base + i * (kSlices + 1u) + j;
            const u32 b = a + kSlices + 1u;
            for (const u32 index : {a, b, b + 1u, a, b + 1u, a + 1u}) {
                m.indices.push_back(index);
            }
        }
    }
    m.materials.push_back({"Sphere", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({1u, boxIndices, static_cast<u32>(m.indices.size()) - boxIndices});
    return m;
}

// Pixels where one image has a surface and the other the sky
[[nodiscard]] usize coverageDifference(const test::HdrImage& a, const test::HdrImage& b) {
    usize n = 0u;
    for (usize i = 0u; i < a.pixels.size(); ++i) {
        n += (a.pixels[i].surface > 0.5f) != (b.pixels[i].surface > 0.5f) ? 1u : 0u;
    }
    return n;
}

// The same, on the side of the sphere and on the side of the box
struct OutlineDifference {
    usize sphere = 0u;
    usize box = 0u;
};
[[nodiscard]] OutlineDifference outlineDifference(const test::HdrImage& a, const test::HdrImage& b,
                                                  const scene::Camera& camera) {
    const f64 middle = (kSphereY + 100.0 + kKnobY - 40.0) * 0.5; // between the two parts
    const u32 split = test::pixelOf(camera, {0.0, middle, 0.0}, kW, kH)[0];
    const bool boxIsRight = test::pixelOf(camera, {0.0, kKnobY, 0.0}, kW, kH)[0] > split;
    OutlineDifference n{};
    for (usize i = 0u; i < a.pixels.size(); ++i) {
        if ((a.pixels[i].surface > 0.5f) != (b.pixels[i].surface > 0.5f)) {
            ++((static_cast<u32>(i % kW) > split) == boxIsRight ? n.box : n.sphere);
        }
    }
    return n;
}

void levelsOfDetail(test::RenderFixture& fx) {
    cyprisme::CookSettings cfg{};
    cfg.buildClusterDag = true;
    cfg.targetPageSizeBytes = 32u * 1024u;
    cyprisme::CyprismeAsset asset = cyprisme::cookMesh(makeSphereAndKnob(), cfg).takeValue().asset;
    u32 maxLod = 0u;
    u32 fineRoots = 0u;
    for (const auto& node : asset.dagNodes) {
        maxLod = std::max(maxLod, node.lodLevel);
    }
    for (const auto& node : asset.dagNodes) {
        fineRoots += node.groupIndex == cyprisme::kInvalidId && node.lodLevel < maxLod ? 1u : 0u;
    }
    std::printf("[MassiveBatch] mesh: %zu pages, %zu clusters, levels 0 to %u, %u roots below the "
                "coarsest\n",
                asset.pages.size(), asset.dagNodes.size(), maxLod, fineRoots);
    fx.check(maxLod >= 2u && fineRoots > 0u && asset.pages.size() > 2u, "the mesh of the test");

    // The coarse half of the mesh: the pages without any cluster of level 0 but the roots
    cyprisme::CyprismeAsset coarse = asset;
    std::erase_if(coarse.pages, [&](const cyprisme::MeshletPageData& page) {
        for (const auto& node : asset.dagNodes) {
            if (node.pageIndex == page.pageIndex && node.lodLevel == 0u &&
                node.groupIndex != cyprisme::kInvalidId) {
                return true;
            }
        }
        return false;
    });
    std::printf("[MassiveBatch] without its finest clusters: %zu pages\n", coarse.pages.size());
    fx.check(!coarse.pages.empty() && coarse.pages.size() < asset.pages.size(), "the coarse pages");

    scene::GpuScene scene(fx.device());
    const auto whole = scene.uploadAsset(asset, "Whole").takeValue();
    const auto part = scene.uploadAsset(coarse, "Coarse").takeValue();
    const auto ground = scene.uploadAsset(test::cookBox(900.0f, 900.0f, 5.0f), "Ground").takeValue();
    const u32 grey = scene.addMaterial(scene::MaterialBuilder{}.roughness(1.0f).build());
    (void)scene.addInstance({ground, {0.0, 0.0, -205.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
    scene::LightDesc sun{};
    sun.direction = {0.0f, 0.0f, 1.0f};
    scene.addLight(sun);
    scene::Camera camera;
    camera.setPerspective(0.8f, kW, kH, 10.0f);
    camera.lookAt({-900.0, 0.0, 250.0}, {0.0, 0.0, -50.0});

    for (const auto mode : {renderer::RenderMode::RasterPure, renderer::RenderMode::RasterForward}) {
        for (const bool vsm : {false, true}) {
            renderer::RenderSettings rs = test::plainSettings(mode);
            rs.enableVirtualShadowMaps = vsm;
            const std::string how = std::string(test::modeName(mode)) + (vsm ? ", VSM" : "");
            const auto shoot = [&] {
                fx.renderer().resetTemporalHistory();
                return fx.shoot(scene, camera, rs);
            };
            const auto ordinary = [&](scene::MeshHandle mesh, u32 lod) {
                scene::InstanceDesc desc{mesh, {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, grey};
                desc.forcedLodLevel = lod;
                const auto handle = scene.addInstance(desc).takeValue();
                const test::HdrImage img = shoot();
                scene.removeInstance(handle);
                return img;
            };
            const auto massive = [&](scene::MeshHandle mesh, f32 lod1Distance) {
                scene::MassiveInstanceBatchDesc desc{};
                desc.mesh = mesh;
                desc.materialIndex = grey;
                desc.lod1Distance = lod1Distance;
                const std::vector<scene::CompactInstanceData> one(1u);
                fx.check(scene.addMassiveInstanceBatch(desc, one).isOk(), "addMassiveInstanceBatch");
                const test::HdrImage img = shoot();
                scene.clearMassiveInstanceBatches();
                return img;
            };
            const test::HdrImage reference = ordinary(whole, kInvalidIndex);
            const f64 radius =
                std::abs(static_cast<f64>(test::pixelOf(camera, {0.0, kSphereY + 100.0, 0.0}, kW, kH)[0]) -
                         static_cast<f64>(test::pixelOf(camera, {0.0, kSphereY, 0.0}, kW, kH)[0]));
            const usize sphereDisk = static_cast<usize>(3.14159265 * radius * radius);
            const auto compare = [&](const std::string& what, const test::HdrImage& img,
                                     usize tolerance) {
                const auto shade = [&](const test::HdrImage& of, f64 y) {
                    const auto px = test::pixelOf(camera, {0.0, y, -200.0}, kW, kH);
                    return of.mean(px[0], px[1], 1u).g;
                };
                const OutlineDifference wrong = outlineDifference(reference, img, camera);
                std::printf("[MassiveBatch] %s, %s: %zu + %zu pixels of the outline differ; shadow of the "
                            "sphere %.3f (%.3f), of the box %.3f (%.3f)\n",
                            how.c_str(), what.c_str(), wrong.sphere, wrong.box, shade(img, kSphereY),
                            shade(reference, kSphereY), shade(img, kKnobY), shade(reference, kKnobY));
                fx.check(wrong.sphere <= tolerance && wrong.box <= std::min<usize>(tolerance, 2u),
                         how + ", " + what + ": a part is missing");
                for (const f64 y : {kSphereY, kKnobY}) {
                    fx.check(std::abs(shade(img, y) - shade(reference, y)) < 0.05f,
                             how + ", " + what + ": a shadow is missing");
                }
            };
            compare("massive, level 0", massive(whole, 1e9f), 0u);
            compare("massive, level 1", massive(whole, 1.0f), 10u);
            for (u32 lod = 0u; lod <= maxLod + 1u; ++lod) {
                // The two coarsest levels cut corners off the sphere, as many as the simplification
                // of Cyprisme takes: up to a quarter of its disk. The box never changes.
                compare("forced level " + std::to_string(lod), ordinary(whole, lod),
                        lod == 0u ? 0u : (lod + 1u < maxLod ? 40u : sphereDisk / 4u));
            }
            compare("coarse pages", ordinary(part, kInvalidIndex), 10u);
            compare("massive, coarse pages", massive(part, 1e9f), 10u);
            compare("massive, coarse pages, next level", massive(part, 1.0f), 10u);
        }
    }
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

// A wall hides a field for some frames, then goes: the pyramid of the frame before says that the
// field is hidden, the second pass sees that it no longer is.
void uncovered(test::RenderFixture& fx, bool meshShaders, bool massiveWall) {
    constexpr u32 kSide = 12u;
    scene::GpuScene scene(fx.device());
    const auto box = scene.uploadAsset(test::cookBox(15.0f, 15.0f, 15.0f), "Box").takeValue();
    const auto wall = scene.uploadAsset(test::cookBox(5.0f, 600.0f, 600.0f), "Wall").takeValue();
    const u32 grey = scene.addMaterial(scene::MaterialBuilder{}.build());
    std::vector<scene::CompactInstanceData> field(kSide * kSide);
    for (u32 i = 0u; i < field.size(); ++i) {
        field[i].posOffset = {static_cast<f32>(i % 3u) * 40.0f,
                              (static_cast<f32>(i % kSide) - 5.5f) * 45.0f,
                              (static_cast<f32>(i / kSide) - 5.5f) * 35.0f};
    }
    const auto addField = [&] {
        scene::MassiveInstanceBatchDesc desc{};
        desc.mesh = box;
        desc.materialIndex = grey;
        fx.check(scene.addMassiveInstanceBatch(desc, field).isOk(), "addMassiveInstanceBatch");
    };
    scene::InstanceHandle standing{};
    // y: 0 the whole view, 600 its right half
    const auto addWall = [&](f64 y) {
        if (massiveWall) {
            scene::MassiveInstanceBatchDesc desc{};
            desc.mesh = wall;
            desc.materialIndex = grey;
            desc.batchOrigin = {-300.0, y, 0.0};
            const std::vector<scene::CompactInstanceData> one(1u);
            fx.check(scene.addMassiveInstanceBatch(desc, one).isOk(), "addMassiveInstanceBatch");
        } else {
            standing =
                scene.addInstance({wall, {-300.0, y, 0.0}, {}, {1.0f, 1.0f, 1.0f}, grey}).takeValue();
        }
    };
    const auto removeWall = [&] {
        if (massiveWall) {
            scene.clearMassiveInstanceBatches();
            addField();
        } else {
            scene.removeInstance(standing);
        }
    };
    if (!massiveWall) { // something else than the batches, out of sight
        (void)scene.addInstance({box, {-5000.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
    }
    scene::Camera camera;
    camera.setPerspective(0.8f, kW, kH, 10.0f);
    camera.lookAt({-900.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    const std::string how = std::string(meshShaders ? "mesh shaders" : "indirect draws") +
                            (massiveWall ? ", batches alone" : "");

    addField();
    for (const auto mode : {renderer::RenderMode::RasterPure, renderer::RenderMode::RasterForward,
                            renderer::RenderMode::Hybrid}) {
        for (const f64 next : {-1.0, 600.0}) { // the wall goes, or steps aside
            renderer::RenderSettings rs = test::plainSettings(mode);
            rs.preferMeshShaders = meshShaders;
            rs.enableHizOcclusionCull = true;
            rs.enableTwoPassHizCulling = true;
            fx.renderer().resetTemporalHistory();
            addWall(0.0);
            for (u32 f = 0u; f < 3u; ++f) {
                (void)fx.shoot(scene, camera, rs);
            }
            const auto hidden = fx.renderer().readMassiveInstancingStats();
            removeWall();
            if (next > 0.0) {
                addWall(next);
            }
            const test::HdrImage first = fx.shoot(scene, camera, rs);
            const auto stats = fx.renderer().readMassiveInstancingStats();
            const auto two = fx.renderer().readTwoPassCullStats();
            rs.enableHizOcclusionCull = false;
            const test::HdrImage all = fx.shoot(scene, camera, rs);
            // The rays of Hybrid give another noise every frame: there, the outline alone
            const bool noisy = mode == renderer::RenderMode::Hybrid;
            const usize wrong = coverageDifference(first, all) +
                                (noisy ? 0u : differingPixels(first, all, 1e-3f));
            std::printf("[MassiveBatch] %s, %s, %s: %zu wrong pixels; behind the wall %u of %u "
                        "hidden, then %u drawn and %u hidden (%u clusters rescued)\n",
                        how.c_str(), test::modeName(mode), next > 0.0 ? "wall aside" : "wall gone",
                        wrong, hidden.hizCulled, hidden.processedInstances, stats.visibleInstances,
                        stats.hizCulled, two.pass2Rescued);
            const std::string what = how + ", " + test::modeName(mode);
            fx.check(hidden.hizCulled == field.size(), what + ": the wall hides nothing");
            fx.check(wrong == 0u, what + ": instances missing in the frame that uncovers them");
            fx.check(stats.processedInstances == stats.visibleInstances +
                                                     stats.frustumOrDistanceCulled +
                                                     stats.hizCulled + stats.droppedInstances,
                     what + ": the counters do not add up");
            fx.check(next > 0.0 ? stats.hizCulled > 0u : stats.hizCulled == 0u,
                     what + ": count of the hidden instances");
            if (next > 0.0) {
                removeWall();
            }
        }
    }

    // The limit of the visible instances holds for the two passes together
    renderer::RenderSettings rs = test::plainSettings(renderer::RenderMode::RasterPure);
    rs.preferMeshShaders = meshShaders;
    rs.enableHizOcclusionCull = true;
    rs.enableTwoPassHizCulling = true;
    scene.setMaxVisibleMassiveInstances(50u);
    addWall(0.0);
    for (u32 f = 0u; f < 2u; ++f) {
        (void)fx.shoot(scene, camera, rs);
    }
    removeWall();
    (void)fx.shoot(scene, camera, rs);
    const auto limited = fx.renderer().readMassiveInstancingStats();
    std::printf("[MassiveBatch] %s, at most 50: %u drawn, %u dropped\n", how.c_str(),
                limited.visibleInstances, limited.droppedInstances);
    fx.check(limited.visibleInstances == 50u && limited.droppedInstances == field.size() - 50u,
             how + ": the limit of the visible instances");
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("MassiveBatch", kW, kH);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    levelsOfDetail(fx);
    for (const bool meshShaders : {false, true}) {
        for (const bool massiveWall : {false, true}) {
            uncovered(fx, meshShaders, massiveWall);
        }
    }
    return fx.finish();
}
