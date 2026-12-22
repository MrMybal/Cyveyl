// Rendu B9: the planetary atmosphere (RenderSettings::enableMultiScaleAtmosphere) seen from the
// ground. In 32 bits the distance to the surface of a planet of 6371 km is lost in rounding: below
// 0.8 m the rays under the horizon missed the ground, and the lower half of the sky was black. So
// it was at any height below the surface, which a scene laid on a plane reaches at once.
#include "RenderFixture.h"

using namespace cyveyl;

namespace {

constexpr u32 kSize = 64u;

// Mean of the row that looks `degrees` above the horizon, from `altitude` metres, facing +X.
f32 skyAt(test::RenderFixture& fx, f64 altitude, f64 degrees, f32 sunElevation = 40.0f) {
    scene::GpuScene scene(fx.device());
    scene::PlanetaryBodyDesc planet{};
    planet.enabled = true;
    scene.setPlanetaryBody(planet);
    scene::GpuSkyParams sky = scene.skyParams();
    const f32 sun = sunElevation * 3.14159265f / 180.0f;
    sky.sunDirAndIntensity = {std::cos(sun), 0.0f, std::sin(sun), 3.0f};
    scene.setSkyParams(sky);
    const f64 z = altitude * 100.0;
    const f64 rad = degrees * 3.141592653589793 / 180.0;
    scene::Camera camera;
    camera.setPerspective(0.1f, kSize, kSize, 10.0f);
    // Away from the sun: neither its disk nor its halo
    camera.lookAt({0.0, 0.0, z}, {-1000.0 * std::cos(rad), 0.0, z + 1000.0 * std::sin(rad)});
    renderer::RenderSettings rs = test::plainSettings(renderer::RenderMode::RasterPure);
    rs.enableMultiScaleAtmosphere = true;
    fx.renderer().resetTemporalHistory();
    const test::HdrPixel p = fx.shoot(scene, camera, rs).mean(kSize / 2u, kSize / 2u, 8u);
    return 0.2126f * p.r + 0.7152f * p.g + 0.0722f * p.b;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("Atmosphere", kSize, kSize);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    for (const f64 degrees : {-80.0, -20.0, -5.0}) {
        const f32 reference = skyAt(fx, 10.0, degrees);
        fx.check(reference > 0.05f, "the ground is dark from 10 m");
        for (const f64 altitude : {-2000.0, -50.0, -1.0, 0.0, 0.1, 0.3, 0.6, 1.0, 1.7, 3.0}) {
            const f32 seen = skyAt(fx, altitude, degrees);
            std::printf("[Atmosphere] %.1f m, %.0f degrees: %.4f (from 10 m %.4f)\n", altitude,
                        degrees, seen, reference);
            fx.check(std::abs(seen - reference) < 0.05f * reference,
                     "the ground seen " + std::to_string(static_cast<int>(degrees)) +
                         " degrees under the horizon changes at " + std::to_string(altitude) + " m");
        }
    }
    // Above the horizon, and from high up, for the eye of whoever changes the formulas
    for (const f64 altitude : {0.0, 2.0, 1000.0, 100000.0, 2000000.0}) {
        for (const f64 degrees : {-60.0, -5.0, 2.0, 60.0}) {
            std::printf("[Atmosphere] %.0f m, %.0f degrees: day %.4f, dusk %.4f\n", altitude,
                        degrees, skyAt(fx, altitude, degrees), skyAt(fx, altitude, degrees, -3.0f));
        }
    }
    return fx.finish();
}
