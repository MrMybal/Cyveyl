// Rendu B5: a translucent surface in the raster modes is the background and the lit surface mixed
// by its opacity, `lerp(background, surface, opacity)`. A panel in front of a bright wall; the
// surface is the same panel, opaque, in the same light, shadow and ambient.
//  * opacity 0.9, 0.5 and 0.1, in the sun, under a plate that shades it, and lit by a rectangle;
//  * a surface half transmissive hides half of what is behind it;
//  * through the default pass (screen-space refraction) and through WBOIT.
// Rendu O2: opaque surfaces, surfaces cut by their texture and translucent ones in one image.
// And an opaque surface reflects the sky by the weight of its specular.
#include "RenderFixture.h"

#include "cyveyl/scene/TextureManager.h"

using namespace cyveyl;

namespace {

constexpr u32 kW = 192u;
constexpr u32 kH = 144u;
constexpr cyskalyr::DVec3 kAway{0.0, 0.0, -20000.0};

// Square facing -X, one face only: WBOIT blends every face, the back of a box too.
[[nodiscard]] cyprisme::RawMesh square(f32 half) {
    cyprisme::RawMesh m;
    m.positions = {
        {0.0f, -half, -half}, {0.0f, half, -half}, {0.0f, half, half}, {0.0f, -half, half}};
    m.normals.assign(4u, {-1.0f, 0.0f, 0.0f});
    m.uv0 = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    m.indices = {0u, 2u, 1u, 0u, 3u, 2u};
    m.materials.push_back({"Square", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

class PanelScene {
  public:
    explicit PanelScene(test::RenderFixture& fx) : fx_(fx), scene(fx.device()) {
        const auto wall = scene.uploadAsset(test::cookBox(5.0f, 600.0f, 600.0f), "Wall");
        cyprisme::CookSettings cook{};
        cook.buildClusterDag = false;
        const auto panel = scene.uploadAsset(
            cyprisme::cookMesh(square(80.0f), cook).takeValue().asset, "Panel");
        const auto plate = scene.uploadAsset(test::cookBox(150.0f, 150.0f, 2.0f), "Plate");
        const u32 bright = scene.addMaterial(scene::MaterialBuilder{}
                                                 .baseColor(0.0f, 0.0f, 0.0f)
                                                 .roughness(1.0f)
                                                 .emission(1.0f, 4.0f, 2.0f)
                                                 .build());
        const u32 grey = scene.addMaterial(scene::MaterialBuilder{}.baseColor(0.5f, 0.5f, 0.5f).build());
        material_ = scene.addMaterial(panelMaterial().build());
        (void)scene.addInstance({wall.value(), {300.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, bright});
        panel_ = scene.addInstance({panel.value(), {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, material_})
                     .value();
        plate_ = scene.addInstance({plate.value(), kAway, {}, {1.0f, 1.0f, 1.0f}, grey}).value();
        camera.setPerspective(0.8f, kW, kH, 10.0f);
        camera.lookAt({-500.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    }

    [[nodiscard]] static scene::MaterialBuilder panelMaterial() {
        return scene::MaterialBuilder{}.baseColor(0.8f, 0.1f, 0.05f).roughness(0.9f);
    }
    // A plate between the sun and the panel
    void shade(bool on) {
        scene.updateInstanceTransform(plate_, on ? cyskalyr::DVec3{-150.0, 0.0, 250.0} : kAway, {},
                             {1.0f, 1.0f, 1.0f});
    }
    // The wall without the panel
    [[nodiscard]] test::HdrPixel wall(const renderer::RenderSettings& rs) {
        scene.updateInstanceTransform(panel_, kAway, {}, {1.0f, 1.0f, 1.0f});
        const auto pixel = shoot(rs, panelMaterial().build());
        scene.updateInstanceTransform(panel_, {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f});
        return pixel;
    }
    [[nodiscard]] test::HdrPixel shoot(const renderer::RenderSettings& rs,
                                       const scene::GpuMaterial& panel) {
        scene.updateMaterial(material_, panel);
        fx_.renderer().resetTemporalHistory();
        return fx_.shoot(scene, camera, rs).mean(kW / 2u, kH / 2u, 4u);
    }

  private:
    test::RenderFixture& fx_;
    u32 material_ = 0u;
    scene::InstanceHandle panel_{};
    scene::InstanceHandle plate_{};

  public:
    scene::GpuScene scene;
    scene::Camera camera;
};

[[nodiscard]] test::HdrPixel mix(const test::HdrPixel& a, const test::HdrPixel& b, f32 t) {
    test::HdrPixel m = a;
    m.r += (b.r - a.r) * t;
    m.g += (b.g - a.g) * t;
    m.b += (b.b - a.b) * t;
    return m;
}
[[nodiscard]] test::HdrPixel colour(f32 r, f32 g, f32 b) {
    test::HdrPixel p{};
    p.r = r;
    p.g = g;
    p.b = b;
    return p;
}
[[nodiscard]] f32 distance(const test::HdrPixel& a, const test::HdrPixel& b) {
    return std::max({std::abs(a.r - b.r), std::abs(a.g - b.g), std::abs(a.b - b.b)});
}

void check(test::RenderFixture& fx, const std::string& what, const test::HdrPixel& got,
           const test::HdrPixel& expected, f32 tolerance) {
    std::printf("[Translucency] %s: %.3f %.3f %.3f, expected %.3f %.3f %.3f\n", what.c_str(), got.r,
                got.g, got.b, expected.r, expected.g, expected.b);
    fx.check(distance(got, expected) < tolerance, what);
}

// Rendu O2: the clusters without test, those cut by their texture and the translucent ones are drawn
// apart, from their own lists. A green wall; a red plate with two holes in front of it; a blue
// panel, half opaque, in front of a hole and of a full quarter; a white box in front of the panel.
void drawClasses(test::RenderFixture& fx) {
    scene::TextureManager textures(fx.device());
    fx.check(textures.initialize().isOk(), "TextureManager::initialize");
    constexpr u32 kSize = 64u; // left half (u < 0.5) cut
    std::vector<u8> texels(static_cast<usize>(kSize) * kSize * 4u, 255u);
    for (u32 i = 0u; i < kSize * kSize; ++i) {
        texels[i * 4u + 3u] = (i % kSize) < kSize / 2u ? 0u : 255u;
    }
    const u32 half = textures.bindlessIndex(
        textures.createTextureRgba8(kSize, kSize, texels, true, true, false, "Half").takeValue());
    const auto glow = [](f32 r, f32 g, f32 b) {
        return scene::MaterialBuilder{}
            .baseColor(0.0f, 0.0f, 0.0f)
            .roughness(1.0f)
            .specularTint(1.0f, 1.0f, 1.0f, 0.0f)
            .emission(r, g, b);
    };
    scene::GpuMaterial cut =
        glow(1.0f, 0.0f, 0.0f).albedoTexture(half, textures.defaultPbrSamplerIndex()).build();
    cut.surfaceFlags |= static_cast<u32>(cyprisme::SurfaceFlags::AlphaMasked);
    cut.alphaCutoff = 0.5f;

    scene::GpuScene scene(fx.device());
    cyprisme::CookSettings cook{};
    cook.buildClusterDag = false;
    const auto panel =
        scene.uploadAsset(cyprisme::cookMesh(square(100.0f), cook).takeValue().asset, "Panel").takeValue();
    const auto box = scene.uploadAsset(test::cookBox(10.0f, 10.0f, 10.0f), "Box").takeValue();
    const u32 green = scene.addMaterial(glow(0.0f, 1.0f, 0.0f).build());
    const u32 red = scene.addMaterial(cut);
    const u32 blue = scene.addMaterial(glow(0.0f, 0.0f, 1.0f).opacity(0.5f).build());
    const u32 white = scene.addMaterial(glow(1.0f, 1.0f, 1.0f).build());
    (void)scene.addInstance({panel, {300.0, 0.0, 0.0}, {}, {1.0f, 6.0f, 6.0f}, green});
    const auto plate = scene.addInstance({panel, {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, red}).value();
    const auto glass = scene.addInstance({panel, {-50.0, 0.0, 50.0}, {}, {1.0f, 1.0f, 0.5f}, blue}).value();
    (void)scene.addInstance({box, {-100.0, 0.0, 40.0}, {}, {1.0f, 1.0f, 1.0f}, white});
    scene::Camera camera;
    camera.setPerspective(0.8f, kW, kH, 10.0f);
    camera.lookAt({-500.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

    struct Point {
        const char* name;
        cyskalyr::DVec3 at;
        bool behindGlass, inHole;
    };
    const Point points[] = {
        {"a hole", {0.0, -50.0, -50.0}, false, true},
        {"the plate", {0.0, 50.0, -50.0}, false, false},
        {"a hole behind the glass", {0.0, -50.0, 50.0}, true, true},
        {"the plate behind the glass", {0.0, 50.0, 50.0}, true, false},
    };
    enum class Glass { None, Refraction, Wboit };
    for (const auto mode : {renderer::RenderMode::RasterPure, renderer::RenderMode::RasterForward}) {
        for (const bool mesh : {true, false}) {
            for (const Glass pass : {Glass::None, Glass::Refraction, Glass::Wboit}) {
                for (const bool plateShown : {true, false}) {
                    renderer::RenderSettings rs = test::plainSettings(mode);
                    rs.preferMeshShaders = mesh;
                    rs.enableWboit = pass == Glass::Wboit;
                    const cyskalyr::Vec3 one{1.0f, 1.0f, 1.0f};
                    scene.updateInstanceTransform(
                        glass, pass != Glass::None ? cyskalyr::DVec3{-50.0, 0.0, 50.0} : kAway, {},
                        {1.0f, 1.0f, 0.5f});
                    scene.updateInstanceTransform(
                        plate, plateShown ? cyskalyr::DVec3{0.0, 0.0, 0.0} : kAway, {}, one);
                    fx.renderer().resetTemporalHistory();
                    // Twice: the second image is culled with the depth of the first
                    (void)fx.shoot(scene, camera, rs);
                    const test::HdrImage img = fx.shoot(scene, camera, rs);
                    const std::string what =
                        std::string(test::modeName(mode)) + (mesh ? ", mesh shaders, " : ", indirect draws, ") +
                        (pass == Glass::None ? "no glass" : pass == Glass::Wboit ? "WBOIT" : "refraction") +
                        (plateShown ? "" : ", no plate");
                    for (const Point& p : points) {
                        const auto px = test::pixelOf(camera, p.at, kW, kH);
                        const bool wall = p.inHole || !plateShown;
                        const f32 behind = p.behindGlass && pass != Glass::None ? 0.5f : 1.0f;
                        check(fx, what + ": " + p.name, img.at(px[0], px[1]),
                              colour(wall ? 0.0f : behind, wall ? behind : 0.0f, 1.0f - behind), 0.03f);
                    }
                    const auto px = test::pixelOf(camera, {-110.0, 0.0, 40.0}, kW, kH);
                    check(fx, what + ": the box", img.at(px[0], px[1]), colour(1.0f, 1.0f, 1.0f), 0.03f);
                }
            }
        }
    }
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("Translucency", kW, kH);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    {
        PanelScene s(fx);
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.6f, 0.0f, 1.0f};
        sun.intensity = 12.0f;
        scene::LightDesc rect{};
        rect.type = scene::LightType::AreaRect;
        rect.worldPos = {-300.0, 0.0, 200.0};
        rect.direction = {0.8f, 0.0f, -0.6f};
        rect.intensity = 60.0f;
        rect.range = 3000.0f;
        rect.rectHalfWidth = 50.0f;
        rect.rectHalfHeight = 50.0f;
        struct Case {
            const char* name;
            scene::LightDesc light;
            bool shaded;
        };
        const Case cases[] = {
            {"sun", sun, false}, {"in the shadow", sun, true}, {"rectangular light", rect, false}};
        for (const auto mode : {renderer::RenderMode::RasterPure, renderer::RenderMode::RasterForward}) {
            for (const Case& c : cases) {
                s.scene.clearLights();
                s.scene.addLight(c.light);
                s.shade(c.shaded);
                for (const bool wboit : {false, true}) {
                    renderer::RenderSettings rs = test::plainSettings(mode);
                    rs.enableWboit = wboit;
                    const std::string name = std::string(test::modeName(mode)) +
                                             (wboit ? ", WBOIT, " : ", ") + c.name;
                    const test::HdrPixel wall = s.wall(rs);
                    const test::HdrPixel opaque = s.shoot(rs, PanelScene::panelMaterial().build());
                    const f32 tolerance = 0.01f * std::max(wall.g, opaque.r);
                    for (const f32 a : {0.9f, 0.5f, 0.1f}) {
                        const auto got = s.shoot(rs, PanelScene::panelMaterial().opacity(a).build());
                        check(fx, name + ", opacity " + std::to_string(a).substr(0u, 3u), got,
                              mix(wall, opaque, a), tolerance);
                    }
                    if (!wboit) {
                        // Hardly transmissive: hardly different from opaque
                        const auto got =
                            s.shoot(rs, PanelScene::panelMaterial().transmission(0.02f).build());
                        check(fx, name + ", transmission 0.02", got, mix(opaque, wall, 0.02f),
                              tolerance);
                    }
                }
            }
            // The reflection of the sky follows the weight of the specular (specularTint), as in
            // the lights, the screen-space reflections and the translucent passes
            s.scene.clearLights();
            const auto black = [](f32 weight) {
                return scene::MaterialBuilder{}
                    .baseColor(0.0f, 0.0f, 0.0f)
                    .roughness(0.3f)
                    .specularTint(1.0f, 1.0f, 1.0f, weight)
                    .build();
            };
            const renderer::RenderSettings rs = test::plainSettings(mode);
            const test::HdrPixel full = s.shoot(rs, black(1.0f));
            const std::string name = std::string(test::modeName(mode)) + ", sky reflected, weight ";
            fx.check(full.b > 0.005f, name + "1: nothing to look at");
            for (const f32 w : {0.5f, 0.0f}) {
                check(fx, name + std::to_string(w).substr(0u, 3u), s.shoot(rs, black(w)),
                      mix(s.shoot(rs, black(0.0f)), full, w), 1e-4f);
            }
            check(fx, name + "0, a black surface", s.shoot(rs, black(0.0f)), {}, 1e-4f);
        }
    }
    drawClasses(fx);
    return fx.finish();
}
