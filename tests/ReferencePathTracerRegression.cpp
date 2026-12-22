// Rendu B8: the direct light of the reference path tracers, with one bounce and with more, is the
// analytic one. A diffuse floor under a rectangular light, at three heights: the radiance of the
// floor is albedo x L x F, F the form factor of the rectangle. The light sample of the last vertex
// was weighted against a BSDF ray that is never traced.
#include "RenderFixture.h"

#include "cyveyl/scene/TextureManager.h"

using namespace cyveyl;

namespace {

constexpr u32 kW = 64u;
constexpr u32 kH = 48u;

// Form factor of a parallel rectangle (half sizes a, b) centred at a height c above a point
[[nodiscard]] f64 formFactor(f64 a, f64 b, f64 c) {
    const f64 x = a / c;
    const f64 y = b / c;
    const f64 kPi = 3.14159265358979323846;
    const f64 sx = std::sqrt(1.0 + x * x);
    const f64 sy = std::sqrt(1.0 + y * y);
    return 4.0 / (2.0 * kPi) * (x / sx * std::atan(y / sx) + y / sy * std::atan(x / sy));
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("ReferencePathTracer", kW, kH);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    if (!fx.device().capabilities().hasRayQuery) {
        std::printf("[ReferencePathTracer] no ray query: skipped\n");
        return test::kSkipExitCode;
    }
    {
        scene::TextureManager textures(fx.device());
        fx.check(textures.initialize().isOk(), "TextureManager::initialize");
        std::vector<u8> texels(4u * 4u * 4u, 0u);
        const u32 night = textures.bindlessIndex(
            textures.createTextureRgba8(4u, 4u, texels, false, false, false, "Night").takeValue());

        scene::GpuScene scene(fx.device());
        const auto floor = scene.uploadAsset(test::cookBox(500.0f, 500.0f, 5.0f), "Floor");
        scene::GpuMaterial lambert = scene::MaterialBuilder{}
                                         .baseColor(0.5f, 0.5f, 0.5f)
                                         .roughness(1.0f)
                                         .specularTint(1.0f, 1.0f, 1.0f, 0.0f)
                                         .build();
        lambert.diffuseAndSubsurface.x = 0.0f; // diffuse roughness
        const u32 white = scene.addMaterial(lambert);
        (void)scene.addInstance({floor.value(), {0.0, 0.0, -5.0}, {}, {1.0f, 1.0f, 1.0f}, white});
        scene.setIblEnvironment(night, night, night, textures.defaultPbrSamplerIndex(), 0.0f, 0.0f);
        scene::Camera camera;
        camera.setPerspective(0.03f, kW, kH, 10.0f);
        camera.lookAt({-80.0, 0.0, 45.0}, {0.0, 0.0, 0.0}); // under the lowest light

        for (const f32 height : {50.0f, 100.0f, 200.0f}) {
            scene::LightDesc rect{};
            rect.type = scene::LightType::AreaRect;
            rect.worldPos = {0.0, 0.0, height};
            rect.direction = {0.0f, 0.0f, -1.0f};
            rect.color = {1.0f, 1.0f, 1.0f};
            rect.intensity = 2.0f;
            rect.rectHalfWidth = 100.0f;
            rect.rectHalfHeight = 100.0f;
            scene.clearLights();
            scene.addLight(rect);
            const f64 expected = 0.5 * 2.0 * formFactor(100.0, 100.0, height);
            for (const bool pipeline : {false, true}) {
                if (pipeline && !fx.device().capabilities().hasRayTracingPipeline) {
                    continue;
                }
                for (const u32 bounces : {1u, 2u, 4u}) {
                    renderer::RenderSettings rs =
                        test::plainSettings(renderer::RenderMode::PathTraceOffline);
                    rs.preferHardwareRtPipeline = pipeline;
                    rs.maxBounces = bounces;
                    rs.samplesPerPixel = 16u;
                    fx.renderer().resetTemporalHistory();
                    test::HdrImage img;
                    for (u32 frame = 0u; frame < 12u; ++frame) {
                        img = fx.shoot(scene, camera, rs);
                    }
                    const f32 got = img.mean(kW / 2u, kH / 2u, 12u).g;
                    std::printf("[ReferencePathTracer] %s, light at %.0f cm, %u bounce(s): %.4f, "
                                "analytic %.4f\n",
                                pipeline ? "ray tracing pipeline" : "ray query",
                                static_cast<f64>(height), bounces, static_cast<f64>(got), expected);
                    fx.check(std::abs(got - expected) < 0.01 * expected,
                             "direct light, " + std::to_string(bounces) + " bounce(s)");
                }
            }
        }
        scene.clear();
        fx.check(fx.device().waitIdle().isOk(), "waitIdle");
    }
    return fx.finish();
}
