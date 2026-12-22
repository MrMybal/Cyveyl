// Which light casts which shadow in the raster modes: a plate above a floor, seen from the side.
//  * Rendu B1: the sun keeps its shadow (cascades, virtual shadow map) wherever it sits in the
//    list of lights.
//  * Rendu B2: a rectangular light that asks for shadows, which it does not have in raster, does
//    not shift the shadow maps of the spots and points after it.
//  * Rendu B6: a plate cut by its texture shadows where the texture is opaque, as with shadow rays;
//    glass does not shadow, a panel nearly opaque does. Cascades, virtual shadow map, spot.
//  * Rendu B7: a plate drawn by a massive batch shadows as an ordinary one, in the image or out of
//    it, and not at all with massiveShadowCascades = 0.
//  * Rendu O1: in a scene of thousands of clusters, no shadow map draws them all, and the shadows of
//    each cascade are there, that of a caster far above the scene too.
#include <volk.h>

#include "RenderFixture.h"

#include "cyveyl/scene/TextureManager.h"

using namespace cyveyl;

namespace {

constexpr u32 kW = 256u;
constexpr u32 kH = 192u;
const renderer::RenderMode kRasterModes[] = {renderer::RenderMode::RasterPure,
                                             renderer::RenderMode::RasterForward};

f32 luma(const test::HdrPixel& p) {
    return 0.2126f * p.r + 0.7152f * p.g + 0.0722f * p.b;
}

class ShadowScene {
  public:
    explicit ShadowScene(test::RenderFixture& fx, f64 height = 150.0, bool massive = false)
        : fx_(fx), scene(fx.device()) {
        const auto floor = scene.uploadAsset(test::cookBox(500.0f, 500.0f, 5.0f), "Floor");
        const auto plate = scene.uploadAsset(test::cookBox(60.0f, 60.0f, 2.0f), "Plate");
        const u32 grey = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).roughness(1.0f).build());
        plateMaterial = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).roughness(1.0f).build());
        (void)scene.addInstance({floor.value(), {0.0, 0.0, -5.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
        if (massive) {
            scene::MassiveInstanceBatchDesc batch{};
            batch.mesh = plate.value();
            batch.materialIndex = plateMaterial;
            std::vector<scene::CompactInstanceData> one(1u);
            one[0].posOffset = {0.0f, 0.0f, static_cast<f32>(height)};
            fx.check(scene.addMassiveInstanceBatch(batch, one).isOk(), "addMassiveInstanceBatch");
        } else {
            (void)scene.addInstance(
                {plate.value(), {0.0, 0.0, height}, {}, {1.0f, 1.0f, 1.0f}, plateMaterial});
        }
        camera.setPerspective(1.0f, kW, kH, 10.0f);
        camera.lookAt({-600.0, 0.0, 350.0}, {0.0, 0.0, 0.0});
    }

    struct Floor {
        f32 under = 0.0f; // below the plate
        f32 open = 0.0f;  // beside it
    };
    [[nodiscard]] Floor shoot(const renderer::RenderSettings& settings) {
        fx_.renderer().resetTemporalHistory();
        const test::HdrImage img = fx_.shoot(scene, camera, settings);
        const auto at = [&](const cyskalyr::DVec3& p) {
            const auto px = test::pixelOf(camera, p, kW, kH);
            return luma(img.mean(px[0], px[1], 1u));
        };
        return {at({0.0, 0.0, 0.0}), at({0.0, 220.0, 0.0})};
    }

    test::RenderFixture& fx_;
    scene::GpuScene scene;
    scene::Camera camera;
    u32 plateMaterial = 0u;
};

[[nodiscard]] scene::LightDesc sunAbove() {
    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {0.0f, 0.0f, 1.0f};
    sun.intensity = 20.0f;
    return sun;
}
[[nodiscard]] scene::LightDesc spotAbove() {
    scene::LightDesc spot{};
    spot.type = scene::LightType::Spot;
    spot.worldPos = {0.0, 0.0, 600.0};
    spot.direction = {0.0f, 0.0f, -1.0f};
    spot.intensity = 800.0f;
    spot.range = 3000.0f;
    spot.spotInnerConeRad = 0.6f;
    spot.spotOuterConeRad = 0.8f;
    spot.castShadows = true;
    return spot;
}
// A light that lights nothing here, first in the list.
[[nodiscard]] scene::LightDesc elsewhere(scene::LightType type) {
    scene::LightDesc l{};
    l.type = type;
    l.worldPos = {0.0, 0.0, -5000.0};
    l.direction = {0.0f, 0.0f, -1.0f};
    l.intensity = 0.001f;
    l.range = 100.0f;
    l.castShadows = true;
    return l;
}

void check(test::RenderFixture& fx, const char* what, ShadowScene::Floor alone,
           ShadowScene::Floor second) {
    std::printf("[Shadow] %s: under the plate %.3f, beside %.3f; with another light first %.3f, "
                "%.3f\n",
                what, alone.under, alone.open, second.under, second.open);
    fx.check(alone.open > 1.0f && alone.under < 0.6f * alone.open,
             std::string(what) + ": no shadow to look at");
    fx.check(std::abs(second.under - alone.under) < 0.03f * alone.open &&
                 std::abs(second.open - alone.open) < 0.03f * alone.open,
             std::string(what) + ": the shadow depends on the place of the light in the list");
}

// Rendu B1
void sunAnywhere(test::RenderFixture& fx, ShadowScene& s) {
    for (const renderer::RenderMode mode : kRasterModes) {
        for (const bool vsm : {false, true}) {
            renderer::RenderSettings rs = test::plainSettings(mode);
            rs.enableVirtualShadowMaps = vsm;
            s.scene.clearLights();
            s.scene.addLight(sunAbove());
            const auto alone = s.shoot(rs);
            s.scene.clearLights();
            s.scene.addLight(elsewhere(scene::LightType::Point));
            s.scene.addLight(sunAbove());
            const auto second = s.shoot(rs);
            check(fx, (std::string("sun, ") + test::modeName(mode) + (vsm ? ", VSM" : "")).c_str(),
                  alone, second);
        }
    }
}

// Rendu B2
void spotAfterRect(test::RenderFixture& fx, ShadowScene& s) {
    for (const renderer::RenderMode mode : kRasterModes) {
        renderer::RenderSettings rs = test::plainSettings(mode);
        rs.enableLocalShadows = true;
        s.scene.clearLights();
        s.scene.addLight(spotAbove());
        const auto alone = s.shoot(rs);
        s.scene.clearLights();
        s.scene.addLight(elsewhere(scene::LightType::AreaRect));
        s.scene.addLight(spotAbove());
        const auto second = s.shoot(rs);
        check(fx, (std::string("spot, ") + test::modeName(mode)).c_str(), alone, second);
    }
}

// Rendu B6
void cutouts(test::RenderFixture& fx) {
    scene::TextureManager textures(fx.device());
    fx.check(textures.initialize().isOk(), "TextureManager::initialize");
    // Left half cut, right half kept
    constexpr u32 kSize = 64u;
    std::vector<u8> texels(static_cast<usize>(kSize) * kSize * 4u, 255u);
    for (u32 i = 0u; i < kSize * kSize; ++i) {
        texels[i * 4u + 3u] = (i % kSize) < kSize / 2u ? 0u : 255u;
    }
    const u32 half = textures.bindlessIndex(
        textures.createTextureRgba8(kSize, kSize, texels, true, true, false, "Half").takeValue());
    const auto grey = [] {
        return scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).roughness(1.0f);
    };
    const auto textured = [&] {
        return grey().albedoTexture(half, textures.defaultPbrSamplerIndex());
    };
    scene::GpuMaterial masked = textured().build();
    masked.surfaceFlags |= static_cast<u32>(cyprisme::SurfaceFlags::AlphaMasked);
    masked.alphaCutoff = 0.5f;

    // What the floor shows under the four quarters of the plate: lit or not
    struct Case {
        const char* name;
        scene::GpuMaterial material;
        int lit; // quarters
    };
    const Case cases[] = {
        {"opaque", grey().build(), 0},
        {"cut by its texture", masked, 2},
        {"blended by its texture", textured().opacity(0.98f).build(), 2},
        {"opacity 0.9", grey().opacity(0.9f).build(), 0},
        {"opacity 0.2", grey().opacity(0.2f).build(), 4},
        {"glass", grey().transmission(1.0f).build(), 4},
    };

    scene::GpuScene scene(fx.device());
    cyprisme::RawMesh raw = test::makeBox(100.0f, 100.0f, 2.0f);
    for (auto& m : raw.materials) {
        m.flags = cyprisme::SurfaceFlags::AlphaMasked; // what the rays read
    }
    cyprisme::CookSettings cook{};
    cook.buildClusterDag = false;
    cook.buildRtMetadata = true;
    const auto plate = scene.uploadAsset(cyprisme::cookMesh(raw, cook).takeValue().asset, "Plate");
    const auto floor = scene.uploadAsset(test::cookBox(500.0f, 500.0f, 5.0f), "Floor");
    const u32 floorMaterial = scene.addMaterial(grey().build());
    const u32 plateMaterial = scene.addMaterial(grey().build());
    (void)scene.addInstance({floor.value(), {0.0, 0.0, -5.0}, {}, {1.0f, 1.0f, 1.0f}, floorMaterial});
    const auto plateInstance = scene.addInstance(
        {plate.value(), {0.0, 0.0, 200.0}, {}, {1.0f, 1.0f, 1.0f}, plateMaterial});
    scene::Camera camera;
    camera.setPerspective(1.0f, kW, kH, 10.0f);
    camera.lookAt({-600.0, 0.0, 100.0}, {0.0, 0.0, 0.0});

    struct Shadow {
        const char* name;
        renderer::RenderMode mode;
        bool vsm;
        bool spot;
    };
    std::vector<Shadow> shadows;
    std::string cutHalf;
    for (const auto mode : kRasterModes) {
        shadows.push_back({"cascades", mode, false, false});
        shadows.push_back({"VSM", mode, true, false});
        shadows.push_back({"spot", mode, false, true});
    }
    if (fx.device().capabilities().hasRayQuery) {
        shadows.push_back({"rays", renderer::RenderMode::Hybrid, false, false});
    }
    // Then the same plate in a massive batch, which the rays do not see
    const usize ordinary = shadows.size();
    for (usize i = 0u; i < ordinary; ++i) {
        if (shadows[i].mode != renderer::RenderMode::Hybrid) {
            shadows.push_back(shadows[i]);
        }
    }
    for (usize i = 0u; i < shadows.size(); ++i) {
        const Shadow& how = shadows[i];
        const bool massive = i >= ordinary;
        if (i == ordinary) {
            scene.removeInstance(plateInstance.value());
            scene::MassiveInstanceBatchDesc batch{};
            batch.mesh = plate.value();
            batch.materialIndex = plateMaterial;
            std::vector<scene::CompactInstanceData> one(1u);
            one[0].posOffset = {0.0f, 0.0f, 200.0f};
            fx.check(scene.addMassiveInstanceBatch(batch, one).isOk(), "addMassiveInstanceBatch");
        }
        renderer::RenderSettings rs = test::plainSettings(how.mode);
        rs.enableVirtualShadowMaps = how.vsm;
        rs.enableLocalShadows = how.spot;
        scene.clearLights();
        scene.addLight(how.spot ? spotAbove() : sunAbove());
        for (const Case& c : cases) {
            if (how.mode == renderer::RenderMode::Hybrid && c.lit != 0 && &c != &cases[1]) {
                continue; // a shadow ray stops at any translucent surface
            }
            scene.updateMaterial(plateMaterial, c.material);
            fx.renderer().resetTemporalHistory();
            const test::HdrImage img = fx.shoot(scene, camera, rs);
            const auto at = [&](f64 x, f64 y) {
                const auto px = test::pixelOf(camera, {x, y, 0.0}, kW, kH);
                return luma(img.mean(px[0], px[1], 1u));
            };
            const f32 open = at(0.0, 200.0);
            std::string lit;
            for (const f64 x : {-45.0, 45.0}) {
                for (const f64 y : {-45.0, 45.0}) {
                    lit += at(x, y) > 0.5f * open ? '1' : '0';
                }
            }
            const std::string name =
                std::string(test::modeName(how.mode)) + ", " + how.name +
                (massive ? ", massive plate " : ", plate ") + c.name;
            std::printf("[Shadow] %s: lit under it %s\n", name.c_str(), lit.c_str());
            fx.check(std::count(lit.begin(), lit.end(), '1') == c.lit, name);
            if (&c == &cases[1]) {
                // The same half in every technique
                cutHalf = cutHalf.empty() ? lit : cutHalf;
                fx.check(lit == cutHalf, name + ": another half");
            }
        }
    }
    textures.shutdown();
}

// Rendu B7
void massiveBatch(test::RenderFixture& fx) {
    for (const f64 height : {150.0, 450.0}) { // in the image, above it
        ShadowScene scenes[2] = {ShadowScene(fx, height, false), ShadowScene(fx, height, true)};
        for (const renderer::RenderMode mode : kRasterModes) {
            for (const char* how : {"cascades", "VSM", "spot"}) {
                renderer::RenderSettings rs = test::plainSettings(mode);
                rs.enableVirtualShadowMaps = how[0] == 'V';
                rs.enableLocalShadows = how[0] == 's';
                scene::LightDesc light = sunAbove();
                if (how[0] == 's') {
                    light = spotAbove();
                    light.worldPos.z = 1500.0;
                    light.intensity = 5000.0f;
                }
                for (ShadowScene& s : scenes) {
                    s.scene.clearLights();
                    s.scene.addLight(light);
                }
                const auto ordinary = scenes[0].shoot(rs);
                const auto massive = scenes[1].shoot(rs);
                const auto stats = fx.renderer().readMassiveInstancingStats();
                rs.massiveShadowCascades = 0u;
                const auto none = scenes[1].shoot(rs);
                const std::string name = std::string(test::modeName(mode)) + ", " + how +
                                         ", plate at " + std::to_string(static_cast<int>(height));
                std::printf("[Shadow] %s: under it %.3f of %.3f, in a massive batch %.3f of %.3f "
                            "(%u drawn, %u in the maps), without massive shadows %.3f\n",
                            name.c_str(), ordinary.under, ordinary.open, massive.under,
                            massive.open, stats.visibleInstances, stats.shadowInstances,
                            none.under);
                fx.check(ordinary.open > 1.0f && ordinary.under < 0.6f * ordinary.open,
                         name + ": no shadow to look at");
                fx.check(std::abs(massive.under - ordinary.under) < 0.01f * ordinary.open &&
                             std::abs(massive.open - ordinary.open) < 0.01f * ordinary.open,
                         name + ": a massive instance has another shadow");
                fx.check(stats.visibleInstances == (height < 300.0 ? 1u : 0u) &&
                             stats.shadowInstances == 1u && stats.droppedShadowInstances == 0u,
                         name + ": statistics");
                fx.check(none.under > 0.9f * none.open, name + ": massiveShadowCascades = 0");
            }
        }
    }
}

// Rendu O1
struct DrawWatch {
    PFN_vkCmdDraw draw = nullptr;
    u32 largest = 0u; // instances of the largest direct draw
} gDraws;
VKAPI_ATTR void VKAPI_CALL watchDraw(VkCommandBuffer cmd, uint32_t vertices, uint32_t instances,
                                     uint32_t firstVertex, uint32_t firstInstance) {
    gDraws.largest = std::max(gDraws.largest, instances);
    gDraws.draw(cmd, vertices, instances, firstVertex, firstInstance);
}

void largeScene(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    const auto box = scene.uploadAsset(test::cookBox(50.0f, 50.0f, 5.0f), "Box");
    const u32 grey = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).roughness(1.0f).build());
    const auto add = [&](f64 x, f64 y, f64 z, cyskalyr::Vec3 scale) {
        (void)scene.addInstance({box.value(), {x, y, z}, {}, scale, grey});
    };
    add(0.0, 0.0, -5.0, {800.0f, 800.0f, 1.0f}); // one cluster under every cascade
    constexpr f64 kPlates[] = {600.0, 2000.0, 5000.0, 15000.0};
    for (const f64 x : kPlates) {
        // Low enough to hide no other from the camera. The third is 2 km up: in front of the near
        // plane of its cascade.
        const f32 size = static_cast<f32>(x) / 600.0f;
        add(x, 0.0, x == 5000.0 ? 200000.0 : 100.0, {2.0f * size, size, 0.2f});
    }
    // Clusters that shadow nothing the camera sees
    constexpr i32 kSide = 64;
    for (i32 y = 0; y < kSide; ++y) {
        for (i32 x = 0; x < kSide; ++x) {
            add(-3000.0 - 400.0 * x, 400.0 * (y - kSide / 2), 5.0, {1.0f, 1.0f, 1.0f});
        }
    }
    scene.addLight(sunAbove());
    scene::Camera camera;
    camera.setPerspective(1.0f, kW, kH, 10.0f);
    camera.lookAt({0.0, 0.0, 350.0}, {2000.0, 0.0, 0.0});

    for (const renderer::RenderMode mode : kRasterModes) {
        for (const bool vsm : {false, true}) {
            renderer::RenderSettings rs = test::plainSettings(mode);
            rs.enableVirtualShadowMaps = vsm;
            fx.renderer().resetTemporalHistory();
            gDraws.largest = 0u;
            const test::HdrImage img = fx.shoot(scene, camera, rs);
            const std::string what =
                std::string(test::modeName(mode)) + (vsm ? " virtual shadow map" : " cascades");
            const auto at = [&](f64 x, f64 y) {
                const auto px = test::pixelOf(camera, {x, y, 0.0}, kW, kH);
                return luma(img.at(px[0], px[1]));
            };
            for (const f64 x : kPlates) {
                const f32 under = at(x, 0.0);
                const f32 open = at(x, 0.2 * x);
                std::printf("[Shadow] large scene, %s, %.0f m: under the plate %.3f, beside %.3f\n",
                            what.c_str(), x * 0.01, under, open);
                fx.check(open > 1.0f && under < 0.2f * open,
                         what + ": no shadow at " + std::to_string(static_cast<int>(x / 100.0)) +
                             " m");
            }
            fx.check(gDraws.largest < static_cast<u32>(kSide * kSide),
                     what + ": a draw goes through every cluster of the scene (" +
                         std::to_string(gDraws.largest) + " instances)");
        }
    }
}

// Rendu B11: more draws in the virtual shadow map than its first capacity (65536)
void manyCasters(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    const auto box = scene.uploadAsset(test::cookBox(50.0f, 50.0f, 5.0f), "Box");
    const u32 grey = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).roughness(1.0f).build());
    const auto add = [&](f64 z, cyskalyr::Vec3 scale) {
        (void)scene.addInstance({box.value(), {0.0, 0.0, z}, {}, scale, grey});
    };
    add(-5.0, {800.0f, 800.0f, 1.0f});
    // Under the floor: seen by no one, but drawn in every page of the map
    for (u32 i = 0u; i < 4000u; ++i) {
        add(-1000.0 - 20.0 * i, {800.0f, 800.0f, 1.0f});
    }
    add(100.0, {2.0f, 2.0f, 0.2f});
    scene.addLight(sunAbove());
    scene::Camera camera;
    camera.setPerspective(1.0f, kW, kH, 10.0f);
    camera.lookAt({-600.0, 0.0, 350.0}, {0.0, 0.0, 0.0});
    renderer::RenderSettings rs = test::plainSettings(renderer::RenderMode::RasterPure);
    rs.enableVirtualShadowMaps = true;
    fx.renderer().resetTemporalHistory();
    f32 under = 0.0f;
    f32 open = 0.0f;
    renderer::VsmStats stats{};
    for (u32 frame = 0u; frame < 4u; ++frame) {
        const test::HdrImage img = fx.shoot(scene, camera, rs);
        const auto at = [&](f64 y) {
            const auto px = test::pixelOf(camera, {0.0, y, 0.0}, kW, kH);
            return luma(img.at(px[0], px[1]));
        };
        under = at(0.0);
        open = at(220.0);
        stats = fx.renderer().readVsmStats();
        std::printf("[Shadow] many casters, frame %u: %u pages, %u draws, %u dropped; under the "
                    "plate %.3f, beside %.3f\n",
                    frame, stats.allocatedPhysicalPages, stats.emittedDraws, stats.droppedDraws,
                    under, open);
    }
    fx.check(stats.emittedDraws > 65536u && stats.droppedDraws == 0u,
             "the virtual shadow map never gets room for its draws");
    fx.check(open > 1.0f && under < 0.2f * open, "no shadow of the plate");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("Shadow", kW, kH);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    {
        ShadowScene s(fx);
        sunAnywhere(fx, s);
        spotAfterRect(fx, s);
    }
    cutouts(fx);
    massiveBatch(fx);
    gDraws.draw = vkCmdDraw;
    vkCmdDraw = watchDraw;
    largeScene(fx);
    vkCmdDraw = gDraws.draw;
    manyCasters(fx);
    return fx.finish();
}
