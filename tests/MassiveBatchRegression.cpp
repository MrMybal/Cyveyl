// The massive instance batches draw what ordinary instances draw:
//  * at every level of detail of a mesh, with the parts that have no coarser version (a root of the
//    cluster DAG at a fine level), in the image and in the shadow maps; the same for an ordinary
//    instance whose level is forced, and for a mesh whose fine pages are not loaded.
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
            const auto compare = [&](const std::string& what, const test::HdrImage& img,
                                     usize tolerance) {
                const auto shade = [&](const test::HdrImage& of, f64 y) {
                    const auto px = test::pixelOf(camera, {0.0, y, -200.0}, kW, kH);
                    return of.mean(px[0], px[1], 1u).g;
                };
                const usize wrong = coverageDifference(reference, img);
                std::printf("[MassiveBatch] %s, %s: %zu pixels of the outline differ; shadow of the "
                            "sphere %.3f (%.3f), of the box %.3f (%.3f)\n",
                            how.c_str(), what.c_str(), wrong, shade(img, kSphereY),
                            shade(reference, kSphereY), shade(img, kKnobY), shade(reference, kKnobY));
                fx.check(wrong <= tolerance, how + ", " + what + ": a part is missing");
                for (const f64 y : {kSphereY, kKnobY}) {
                    fx.check(std::abs(shade(img, y) - shade(reference, y)) < 0.05f,
                             how + ", " + what + ": a shadow is missing");
                }
            };
            compare("massive, level 0", massive(whole, 1e9f), 0u);
            compare("massive, level 1", massive(whole, 1.0f), 10u);
            for (u32 lod = 0u; lod <= maxLod + 1u; ++lod) {
                compare("forced level " + std::to_string(lod), ordinary(whole, lod),
                        lod == 0u ? 0u : (lod < maxLod ? 40u : 120u));
            }
            compare("coarse pages", ordinary(part, kInvalidIndex), 10u);
            compare("massive, coarse pages", massive(part, 1e9f), 10u);
            compare("massive, coarse pages, next level", massive(part, 1.0f), 10u);
        }
    }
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
    return fx.finish();
}
