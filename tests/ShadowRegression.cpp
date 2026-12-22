// Which light casts which shadow in the raster modes: a plate above a floor, seen from the side.
//  * Rendu B1: the sun keeps its shadow (cascades, virtual shadow map) wherever it sits in the
//    list of lights.
//  * Rendu B2: a rectangular light that asks for shadows, which it does not have in raster, does
//    not shift the shadow maps of the spots and points after it.
#include "RenderFixture.h"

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
    return fx.finish();
}
