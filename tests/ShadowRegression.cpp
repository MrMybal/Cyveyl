// Which light casts which shadow in the raster modes: a plate above a floor, seen from the side.
//  * Rendu B1: the sun keeps its shadow (cascades, virtual shadow map) wherever it sits in the
//    list of lights.
//  * Rendu B2: a rectangular light that asks for shadows, which it does not have in raster, does
//    not shift the shadow maps of the spots and points after it.
//  * Rendu B6: a plate cut by its texture shadows where the texture is opaque, as with shadow rays;
//    glass does not shadow, a panel nearly opaque does. Cascades, virtual shadow map, spot.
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
    explicit ShadowScene(test::RenderFixture& fx) : fx_(fx), scene(fx.device()) {
        const auto floor = scene.uploadAsset(test::cookBox(500.0f, 500.0f, 5.0f), "Floor");
        const auto plate = scene.uploadAsset(test::cookBox(60.0f, 60.0f, 2.0f), "Plate");
        const u32 grey = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).roughness(1.0f).build());
        plateMaterial = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).roughness(1.0f).build());
        (void)scene.addInstance({floor.value(), {0.0, 0.0, -5.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
        (void)scene.addInstance(
            {plate.value(), {0.0, 0.0, 150.0}, {}, {1.0f, 1.0f, 1.0f}, plateMaterial});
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
    (void)scene.addInstance(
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
    for (const Shadow& how : shadows) {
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
                std::string(test::modeName(how.mode)) + ", " + how.name + ", plate " + c.name;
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
    return fx.finish();
}
