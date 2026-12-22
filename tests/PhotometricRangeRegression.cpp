// Rendu A2: the range of light the renderer takes.
//  * An emitter of 1000 nits is 1000 in the image of every mode, alone, behind a translucent
//    surface, with the reflections, the fog and the light shafts; one of a million nits gives a
//    finite image.
//  * The camera sees the sphere and rectangle lights in every path-traced mode, with their radiance
//    and a sharp outline, in front of a surface and of the sky.
//  * A scene in real units (sun of 98 304 lux) with its luminance unit gives the image of the same
//    scene lit by a sun of 3: lights, sky, environment map, emission.
//  * Auto-exposure reaches the exposure of a very bright and of a very dark scene when
//    autoExposureMin and autoExposureMax allow it, and stops at them.
#include "RenderFixture.h"

#include "cyveyl/renderer/BuiltInHooks.h"
#include "cyveyl/scene/TextureManager.h"

using namespace cyveyl;
using renderer::RenderMode;

namespace {

constexpr u32 kW = 160u;
constexpr u32 kH = 120u;
constexpr f32 kRealUnit = 32768.0f; // a power of two: the division is exact

struct ModeCase {
    RenderMode mode;
    renderer::RealtimePathTracer tracer = renderer::RealtimePathTracer::RestirDiGi;
};
constexpr ModeCase kModes[] = {
    {RenderMode::RasterPure},
    {RenderMode::RasterForward},
    {RenderMode::Hybrid},
    {RenderMode::PathTraceRealtime},
    {RenderMode::PathTraceRealtime, renderer::RealtimePathTracer::RestirPt},
    {RenderMode::PathTraceOffline},
};

[[nodiscard]] std::string nameOf(const ModeCase& m) {
    return std::string(test::modeName(m.mode)) +
           (m.tracer == renderer::RealtimePathTracer::RestirPt ? " (ReSTIR PT)" : "");
}

[[nodiscard]] renderer::RenderSettings settingsOf(const ModeCase& m) {
    renderer::RenderSettings rs = test::plainSettings(m.mode);
    rs.realtimePathTracer = m.tracer;
    return rs;
}

[[nodiscard]] scene::MaterialBuilder black() {
    return scene::MaterialBuilder{}
        .baseColor(0.0f, 0.0f, 0.0f)
        .roughness(1.0f)
        .specularTint(1.0f, 1.0f, 1.0f, 0.0f);
}

void near(test::RenderFixture& fx, const std::string& what, f32 got, f32 expected, f32 tolerance) {
    std::printf("[PhotometricRange] %s: %g, expected %g\n", what.c_str(), got, expected);
    // Written so that a NaN fails
    fx.check(std::abs(got - expected) <= tolerance * expected, what);
}

void emitters(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    const auto wall = scene.uploadAsset(test::cookBox(5.0f, 600.0f, 600.0f), "Wall").takeValue();
    const auto pane = scene.uploadAsset(test::cookBox(1.0f, 60.0f, 60.0f), "Pane").takeValue();
    const u32 bright = scene.addMaterial(black().emission(1000.0f, 1000.0f, 1000.0f).build());
    const u32 veil = scene.addMaterial(black().opacity(0.5f).build());
    (void)scene.addInstance({wall, {300.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, bright});
    const auto front =
        scene.addInstance({pane, {0.0, 0.0, -20000.0}, {}, {1.0f, 1.0f, 1.0f}, veil}).value();
    scene::LightDesc sun{};
    sun.direction = {0.9f, 0.0f, 0.4f}; // in front of the camera: the light shafts are drawn
    scene.addLight(sun);
    scene::Camera camera;
    camera.setPerspective(0.8f, kW, kH, 10.0f);
    camera.lookAt({-500.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    const auto centre = [&](const renderer::RenderSettings& rs) {
        fx.renderer().resetTemporalHistory();
        return fx.shoot(scene, camera, rs).mean(kW / 2u, kH / 2u, 4u).g;
    };

    for (const ModeCase& m : kModes) {
        const renderer::RenderSettings rs = settingsOf(m);
        near(fx, nameOf(m) + ", 1000 nits", centre(rs), 1000.0f, 0.01f);
        scene.updateMaterial(bright, black().emission(1e6f, 1e6f, 1e6f).build());
        const f32 huge = centre(rs);
        std::printf("[PhotometricRange] %s, a million nits: %g\n", nameOf(m).c_str(), huge);
        fx.check(huge >= 60000.0f && huge <= 1e6f, nameOf(m) + ", a million nits");
        scene.updateMaterial(bright, black().emission(1000.0f, 1000.0f, 1000.0f).build());
    }
    for (const auto mode : {RenderMode::RasterPure, RenderMode::RasterForward, RenderMode::Hybrid}) {
        renderer::RenderSettings rs = test::plainSettings(mode);
        const std::string name = test::modeName(mode);
        rs.enableSsr = true;
        near(fx, name + ", with the reflections", centre(rs), 1000.0f, 0.01f);
        rs.enableSsr = false;
        rs.enableVolumetricFog = true;
        rs.fogDensity = 1e-7f;
        near(fx, name + ", with the fog", centre(rs), 1000.0f, 0.02f);
        rs.enableVolumetricFog = false;
        rs.enableLightShafts = true;
        near(fx, name + ", with the light shafts", centre(rs), 1000.0f, 0.01f);
        rs.enableLightShafts = false;
        scene.updateInstanceTransform(front, {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f});
        if (mode != RenderMode::Hybrid) { // no refraction pass there
            near(fx, name + ", half hidden", centre(rs), 500.0f, 0.01f);
        }
        rs.enableWboit = true;
        // A box: two faces
        near(fx, name + ", half hidden twice, WBOIT", centre(rs), 250.0f, 0.02f);
        scene.updateInstanceTransform(front, {0.0, 0.0, -20000.0}, {}, {1.0f, 1.0f, 1.0f});
    }
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

// The lights that have a surface, seen by the camera: the offline path tracer is the reference
void lamps(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    // Behind the lower half of the lamps; the sky is behind the other one
    const auto wall = scene.uploadAsset(test::cookBox(5.0f, 600.0f, 300.0f), "Wall").takeValue();
    const u32 dark = scene.addMaterial(black().build());
    (void)scene.addInstance({wall, {300.0, 0.0, -300.0}, {}, {1.0f, 1.0f, 1.0f}, dark});
    scene::LightDesc l{};
    l.type = scene::LightType::AreaSphere;
    l.worldPos = {0.0, -100.0, 0.0};
    l.radius = 50.0f;
    l.intensity = 40.0f;
    scene.addLight(l);
    l = {};
    l.type = scene::LightType::AreaRect;
    l.worldPos = {0.0, 100.0, 0.0};
    l.direction = {-1.0f, 0.0f, 0.0f};
    l.rectHalfWidth = 50.0f;
    l.rectHalfHeight = 50.0f;
    l.intensity = 40.0f;
    scene.addLight(l);
    scene::Camera camera;
    camera.setPerspective(0.8f, kW, kH, 10.0f);
    camera.lookAt({-500.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

    renderer::JointBilateralDenoiserHook bilateral;
    fx.check(bilateral
                 .initialize(fx.device(), fx.shaders(),
                             std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders",
                             std::filesystem::path(CYVEYL_SHADER_BINARY_DIR))
                 .isOk(),
             "JointBilateralDenoiserHook");
    const auto shoot = [&](const renderer::RenderSettings& rs) {
        fx.renderer().resetTemporalHistory();
        test::HdrImage img = fx.shoot(scene, camera, rs);
        for (u32 f = 0u; f < 3u; ++f) { // the denoisers have a history
            img = fx.shoot(scene, camera, rs);
        }
        return img;
    };
    const test::HdrImage reference = shoot(test::plainSettings(RenderMode::PathTraceOffline));
    enum class Denoiser { None, Svgf, Bilateral };
    for (const auto tracer :
         {renderer::RealtimePathTracer::RestirDiGi, renderer::RealtimePathTracer::RestirPt}) {
        for (const Denoiser denoiser : {Denoiser::None, Denoiser::Svgf, Denoiser::Bilateral}) {
            renderer::RenderSettings rs = settingsOf({RenderMode::PathTraceRealtime, tracer});
            rs.enableSvgf = denoiser == Denoiser::Svgf;
            fx.renderer().setDenoiserHook(denoiser == Denoiser::Bilateral ? &bilateral : nullptr);
            const test::HdrImage img = shoot(rs);
            fx.renderer().setDenoiserHook(nullptr);
            const std::string name =
                nameOf({RenderMode::PathTraceRealtime, tracer}) +
                (denoiser == Denoiser::None ? "" : denoiser == Denoiser::Svgf ? ", SVGF" : ", bilateral");
            // Before the sky and before the wall
            for (const f64 y : {-100.0, 100.0}) {
                for (const f64 z : {25.0, -25.0}) {
                    const auto px = test::pixelOf(camera, {0.0, y, z}, kW, kH);
                    near(fx,
                         name + (y < 0.0 ? ", sphere" : ", rectangle") +
                             (z > 0.0 ? " before the sky" : " before the wall"),
                         img.mean(px[0], px[1], 2u).g, reference.mean(px[0], px[1], 2u).g, 0.02f);
                }
            }
            // The wall is black: three pixels away from the lamp there is no light on it
            const auto edge = test::pixelOf(camera, {0.0, 100.0, -50.0}, kW, kH);
            const u32 below = edge[1] + (edge[1] > kH / 2u ? 3u : 0u) - (edge[1] > kH / 2u ? 0u : 3u);
            const f32 halo = img.at(edge[0], below).g;
            std::printf("[PhotometricRange] %s, beside the rectangle: %g (offline %g)\n",
                        name.c_str(), halo, reference.at(edge[0], below).g);
            fx.check(halo < 0.01f, name + ": the outline of a lamp is blurred");
        }
    }
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
    bilateral.shutdown();
}

void realUnits(test::RenderFixture& fx) {
    scene::TextureManager textures(fx.device());
    fx.check(textures.initialize().isOk(), "TextureManager::initialize");
    std::vector<u8> texels(16u * 16u * 4u, 128u);
    const u32 sky = textures.bindlessIndex(
        textures.createTextureRgba8(16u, 16u, texels, false, false, false, "Sky").takeValue());

    scene::GpuScene scene(fx.device());
    const auto ground = scene.uploadAsset(test::cookBox(600.0f, 600.0f, 5.0f), "Ground").takeValue();
    const auto box = scene.uploadAsset(test::cookBox(60.0f, 60.0f, 60.0f), "Box").takeValue();
    const u32 grey = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.6f, 0.5f, 0.4f).roughness(0.8f).build());
    const u32 metal = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.9f, 0.9f, 0.9f).metallic(1.0f).roughness(0.3f).build());
    const u32 lamp = scene.addMaterial(black().build());
    (void)scene.addInstance({ground, {0.0, 0.0, -65.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
    (void)scene.addInstance({box, {0.0, -80.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, metal});
    (void)scene.addInstance({box, {0.0, 80.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, lamp});
    scene::Camera camera;
    camera.setPerspective(0.9f, kW, kH, 10.0f);
    camera.lookAt({-400.0, 0.0, 150.0}, {0.0, 0.0, 0.0});

    // Every source of light, `scale` times brighter
    const auto light = [&](f32 scale, bool map) {
        scene.clearLights();
        scene::LightDesc l{};
        l.intensity = 3.0f * scale;
        scene.addLight(l);
        l = {};
        l.type = scene::LightType::Point;
        l.worldPos = {-150.0, 100.0, 120.0};
        l.intensity = 4.0f * scale;
        scene.addLight(l);
        l = {};
        l.type = scene::LightType::AreaRect;
        l.worldPos = {-100.0, -200.0, 200.0};
        l.direction = {0.3f, 0.6f, -0.7f};
        l.rectHalfWidth = 40.0f;
        l.rectHalfHeight = 40.0f;
        l.intensity = 5.0f * scale;
        scene.addLight(l);
        scene::GpuSkyParams params{};
        params.sunDirAndIntensity.w *= scale;
        scene.setSkyParams(params);
        if (map) {
            scene.setIblEnvironment(sky, sky, sky, textures.defaultPbrSamplerIndex(), scale, 0.0f);
        }
        scene.updateMaterial(lamp, black().emission(2.0f * scale, 1.0f * scale, 0.5f * scale).build());
    };
    // Mean of `frames` images, each without history: the noise of the ray-traced modes differs
    const auto shoot = [&](const renderer::RenderSettings& rs, u32 frames) {
        test::HdrImage sum = fx.shoot(scene, camera, rs);
        for (u32 f = 1u; f < frames; ++f) {
            const test::HdrImage img = fx.shoot(scene, camera, rs);
            for (usize i = 0u; i < img.pixels.size(); ++i) {
                sum.pixels[i].r += img.pixels[i].r;
                sum.pixels[i].g += img.pixels[i].g;
                sum.pixels[i].b += img.pixels[i].b;
            }
        }
        for (auto& p : sum.pixels) {
            p.r /= static_cast<f32>(frames);
            p.g /= static_cast<f32>(frames);
            p.b /= static_cast<f32>(frames);
        }
        return sum;
    };
    for (const ModeCase& m : kModes) {
        for (const bool map : {false, true}) {
            const bool raster = m.mode == RenderMode::RasterPure || m.mode == RenderMode::RasterForward;
            const u32 frames = raster ? 1u : 16u;
            const renderer::RenderSettings rs = settingsOf(m);
            fx.renderer().resetTemporalHistory();
            light(1.0f, map);
            scene.setLuminanceUnit(1.0f);
            const test::HdrImage small = shoot(rs, frames);
            // No reset by the test: what the histories hold is in the unit of before
            light(kRealUnit, map);
            scene.setLuminanceUnit(kRealUnit);
            const test::HdrImage real = shoot(rs, frames);
            const std::string name = nameOf(m) + (map ? ", environment map" : ", sky");
            const auto a = small.mean(kW / 2u, kH / 2u, kH / 2u);
            const auto b = real.mean(kW / 2u, kH / 2u, kH / 2u);
            near(fx, name + ", mean in real units", b.g, a.g, raster ? 1e-3f : 0.02f);
            if (raster) {
                fx.check(test::differingPixels(small, real, 1e-3f) == 0u, name + ": other image");
            }
        }
    }
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

void autoExposure(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    const auto wall = scene.uploadAsset(test::cookBox(5.0f, 600.0f, 600.0f), "Wall").takeValue();
    const u32 glow = scene.addMaterial(black().build());
    (void)scene.addInstance({wall, {300.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, glow});
    scene::Camera camera;
    camera.setPerspective(0.8f, kW, kH, 10.0f);
    camera.lookAt({-500.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    // Grey level of a wall of `nits` once the exposure is settled
    const auto level = [&](f32 nits, renderer::RenderSettings rs) {
        scene.updateMaterial(glow, black().emission(nits, nits, nits).build());
        rs.enableAutoExposure = true;
        rs.deltaTime = 100.0f;
        (void)fx.shoot(scene, camera, rs);
        (void)fx.shoot(scene, camera, rs);
        std::vector<u8> ldr;
        fx.check(fx.renderer()
                     .captureLdrTexture(fx.target.colorTarget, fx.target.extent,
                                        fx.target.finalLayout, ldr, fx.target.finalLayout)
                     .isOk(),
                 "captureLdrTexture");
        return static_cast<int>(ldr[(kH / 2u * kW + kW / 2u) * 4u + 1u]);
    };
    for (const bool histogram : {true, false}) {
        renderer::RenderSettings rs = test::plainSettings(RenderMode::RasterPure);
        rs.enableHistogramAutoExposure = histogram;
        renderer::RenderSettings wide = rs;
        wide.autoExposureMin = 1e-5f;
        wide.autoExposureMax = 1e4f;
        const int grey = level(1.0f, rs);
        const int brightWide = level(5000.0f, wide);
        const int darkWide = level(1e-4f, wide);
        const int bright = level(5000.0f, rs);
        const int dark = level(1e-4f, rs);
        std::printf("[PhotometricRange] auto-exposure (%s): 1 nit %d; wide range: 5000 nits %d, "
                    "0.0001 nit %d; default range: %d, %d\n",
                    histogram ? "histogram" : "8x8", grey, brightWide, darkWide, bright, dark);
        const std::string name = histogram ? "histogram: " : "8x8: ";
        fx.check(grey > 40 && grey < 200, name + "a wall of 1 nit is grey");
        fx.check(std::abs(brightWide - grey) <= 6, name + "a bright wall is as grey");
        fx.check(std::abs(darkWide - grey) <= 6, name + "a dark wall is as grey");
        fx.check(bright > 240 && dark < 10, name + "the default range has not moved");
    }
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("PhotometricRange", kW, kH);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    emitters(fx);
    lamps(fx);
    realUnits(fx);
    autoExposure(fx);
    return fx.finish();
}
