// What a frame gives its host besides the image: motion vectors, debug views, the answer to a
// pick, captures (audit of 2026-12-22, minor points of the renderer).
#include "RenderFixture.h"

#include "cyveyl/renderer/BuiltInHooks.h"

using namespace cyveyl;

namespace {

constexpr u32 kW = 129u; // odd: the middle of the image is the centre of a pixel
constexpr u32 kH = 129u;

constexpr renderer::RenderMode kRasterModes[] = {renderer::RenderMode::RasterPure,
                                                 renderer::RenderMode::RasterForward};

[[nodiscard]] scene::Camera cameraAt(const cyskalyr::DVec3& eye, const cyskalyr::DVec3& at) {
    scene::Camera camera;
    camera.setPerspective(1.0f, kW, kH, 10.0f);
    camera.lookAt(eye, at);
    return camera;
}

// Rendu B12: the wind of a massive batch moves as the time of the scene does, not by 1/60 s
void windMotion(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    const auto box = scene.uploadAsset(test::cookBox(50.0f, 50.0f, 200.0f), "Blade");
    const u32 grey = scene.addMaterial(scene::MaterialBuilder{}.roughness(1.0f).build());
    scene::MassiveInstanceBatchDesc batch{};
    batch.mesh = box.value();
    batch.materialIndex = grey;
    batch.windStrength = 0.3f;
    batch.windFrequency = 2.0f;
    const std::vector<scene::CompactInstanceData> one(1u);
    fx.check(scene.addMassiveInstanceBatch(batch, one).isOk(), "addMassiveInstanceBatch");
    scene::Camera camera = cameraAt({-600.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    const renderer::RenderSettings rs = test::plainSettings(renderer::RenderMode::RasterPure);

    fx.renderer().resetTemporalHistory();
    // Longest motion vector of the frame at `time`, in pixels
    const auto motionAt = [&](f32 time) {
        scene.setAnimationTime(time);
        f32 longest = 0.0f;
        for (const test::HdrPixel& p : fx.shoot(scene, camera, rs).pixels) {
            if (p.surface > 0.5f) {
                longest = std::max(longest, std::hypot(p.motionX * kW, p.motionY * kH));
            }
        }
        return longest;
    };
    constexpr f32 kStart = 10.0f;
    const f32 first = motionAt(kStart);
    const f32 paused = motionAt(kStart);
    const f32 slow = motionAt(kStart + 1.0f / 240.0f);
    (void)motionAt(kStart);
    const f32 fast = motionAt(kStart + 1.0f / 60.0f);
    std::printf("[FrameOutputs] wind, longest motion vector: first frame %.4f px, paused %.4f px, "
                "1/240 s %.4f px, 1/60 s %.4f px\n",
                first, paused, slow, fast);
    fx.check(first < 1e-3f, "wind: motion on the first frame");
    fx.check(paused < 1e-3f, "wind: motion while the time stands still");
    fx.check(fast > 0.05f, "wind: no motion");
    fx.check(slow > 0.2f * fast && slow < 0.3f * fast,
             "wind: the motion of 1/240 s is not a quarter of that of 1/60 s");
}

// Rendu B13: a pixel that looks straight along the normal, under a rectangular light
void rectLightHeadOn(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    const auto box = scene.uploadAsset(test::cookBox(100.0f, 100.0f, 100.0f), "Box");
    const u32 grey = scene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.6f, 0.6f, 0.6f).roughness(0.4f).build());
    (void)scene.addInstance({box.value(), {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
    scene::LightDesc light{};
    light.type = scene::LightType::AreaRect;
    light.worldPos = {-400.0, 150.0, 0.0};
    light.direction = {1.0f, 0.0f, 0.0f};
    light.intensity = 10.0f;
    light.range = 3000.0f;
    scene.addLight(light);
    scene::Camera camera = cameraAt({-600.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    for (const renderer::RenderMode mode : kRasterModes) {
        fx.renderer().resetTemporalHistory();
        const test::HdrImage img = fx.shoot(scene, camera, test::plainSettings(mode));
        usize invalid = 0u;
        for (const test::HdrPixel& p : img.pixels) {
            invalid += std::isfinite(p.r + p.g + p.b) ? 0u : 1u;
        }
        const test::HdrPixel& centre = img.at(kW / 2u, kH / 2u);
        const test::HdrPixel& beside = img.at(kW / 2u + 1u, kH / 2u);
        std::printf("[FrameOutputs] rect light head-on, %s: %zu invalid pixels, centre %.4f, beside "
                    "%.4f\n",
                    test::modeName(mode), invalid, centre.g, beside.g);
        fx.check(invalid == 0u, std::string(test::modeName(mode)) + ": NaN under a rect light");
        fx.check(std::abs(centre.g - beside.g) < 0.05f * beside.g,
                 std::string(test::modeName(mode)) + ": the pixel seen head-on stands out");
    }
}

// Rendu B14: a debug view fills the target whatever the render scale
void debugViewScaled(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    const auto box = scene.uploadAsset(test::cookBox(100.0f, 100.0f, 100.0f), "Box");
    const u32 grey = scene.addMaterial(scene::MaterialBuilder{}.build());
    (void)scene.addInstance({box.value(), {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
    scene::Camera camera = cameraAt({-500.0, 150.0, 200.0}, {0.0, 0.0, 0.0});
    renderer::SpatialTemporalUpscalerHook upscaler;
    fx.check(upscaler
                 .initialize(fx.device(), fx.shaders(),
                             std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders",
                             std::filesystem::path(CYVEYL_SHADER_BINARY_DIR))
                 .isOk(),
             "SpatialTemporalUpscalerHook::initialize");
    fx.renderer().setUpscalerHook(&upscaler);
    for (const auto view : {debug::DebugViewMode::MeshletId, debug::DebugViewMode::DepthLinear}) {
        std::vector<u8> images[2];
        for (const bool scaled : {false, true}) {
            renderer::RenderSettings rs = test::plainSettings(renderer::RenderMode::RasterPure);
            rs.debugView = view;
            rs.renderScale = scaled ? 0.5f : 1.0f;
            fx.renderer().resetTemporalHistory();
            fx.check(fx.renderer().renderFrame(scene, camera, fx.target, rs).isOk(), "renderFrame");
            fx.check(fx.renderer()
                         .captureLdrTexture(fx.target.colorTarget, {kW, kH},
                                            rhi::TextureLayout::TransferSrc,
                                            images[scaled ? 1u : 0u])
                         .isOk(),
                     "captureLdrTexture");
        }
        // Only the edges may differ
        usize other = 0u;
        for (usize i = 0u; i < images[0].size() && i < images[1].size(); i += 4u) {
            int most = 0;
            for (usize c = 0u; c < 3u; ++c) {
                most = std::max(most, std::abs(static_cast<int>(images[0][i + c]) -
                                               static_cast<int>(images[1][i + c])));
            }
            other += most > 8 ? 1u : 0u;
        }
        std::printf("[FrameOutputs] debug view %s at half scale: %zu pixels of %u differ\n",
                    std::string(debug::debugViewName(view)).c_str(), other, kW * kH);
        fx.check(other < static_cast<usize>(kW) * kH / 25u,
                 std::string(debug::debugViewName(view)) + ": not the same view at half scale");
    }
    fx.renderer().setUpscalerHook(nullptr);
    upscaler.shutdown();
}

// Rendu B15: a frame with enablePick waits for the GPU before renderFrame() returns, whatever
// framesInFlight: the answer is that of the frame, from its camera
void pickInFlight(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    const auto box = scene.uploadAsset(test::cookBox(100.0f, 100.0f, 100.0f), "Box");
    const u32 grey = scene.addMaterial(scene::MaterialBuilder{}.build());
    constexpr u32 kBoxes = 4u;
    for (u32 i = 0u; i < kBoxes; ++i) {
        (void)scene.addInstance(
            {box.value(), {0.0, 2000.0 * i, 0.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
    }
    for (const u32 inFlight : {1u, 2u, 3u}) {
        renderer::RenderSettings rs = test::plainSettings(renderer::RenderMode::RasterPure);
        rs.framesInFlight = inFlight;
        rs.pickPixelX = kW / 2u;
        rs.pickPixelY = kH / 2u;
        fx.renderer().resetTemporalHistory();
        u32 wrong = 0u;
        for (u32 f = 0u; f < 24u; ++f) {
            const u32 seen = f % kBoxes;
            const f64 y = 2000.0 * seen;
            scene::Camera camera = cameraAt({-600.0, y, 0.0}, {0.0, y, 0.0});
            rs.enablePick = f % 3u != 0u; // among frames that do not wait
            fx.check(fx.renderer().renderFrame(scene, camera, fx.target, rs).isOk(), "renderFrame");
            if (!rs.enablePick) {
                continue;
            }
            const renderer::PickResult& r = fx.renderer().lastPickResult();
            wrong += (r.hit && r.instanceIndex == seen && std::abs(r.worldPos.x + 100.0) < 1.0 &&
                      std::abs(r.worldPos.y - y) < 2.0)
                         ? 0u
                         : 1u;
        }
        std::printf("[FrameOutputs] pick with %u frames in flight: %u wrong answers\n", inFlight,
                    wrong);
        fx.check(wrong == 0u, "a pick gives the object or the place of another frame");
    }
}

// Rendu B16: captureLdrTexture() reads four bytes a pixel, and refuses what is not RGBA8 or BGRA8
void captureFormats(test::RenderFixture& fx) {
    struct Case {
        rhi::Format format;
        Extent2D extent;
        bool good;
    };
    constexpr Case kCases[] = {
        {rhi::Format::RGBA8_UNORM, {16u, 16u}, true},
        {rhi::Format::BGRA8_UNORM, {16u, 16u}, true},
        {rhi::Format::RGBA8_UNORM, {8u, 4u}, true}, // a corner of it
        {rhi::Format::RGBA8_UNORM, {17u, 16u}, false},
        {rhi::Format::RGBA16_FLOAT, {16u, 16u}, false},
        {rhi::Format::RGBA32_FLOAT, {16u, 16u}, false},
        {rhi::Format::R8_UNORM, {16u, 16u}, false},
        {rhi::Format::R32_FLOAT, {16u, 16u}, false}, // four bytes, but no colour
    };
    for (const Case& c : kCases) {
        rhi::TextureDesc td{};
        td.extent = {16u, 16u, 1u};
        td.format = c.format;
        td.usage = rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
        const auto texture = fx.device().createTexture(td).takeValue();
        std::vector<u8> pixels;
        const Status st = fx.renderer().captureLdrTexture(
            texture, c.extent, rhi::TextureLayout::Undefined, pixels);
        const std::string what = "capture of format " +
                                 std::to_string(static_cast<u32>(c.format)) + ", " +
                                 std::to_string(c.extent.width) + "x" +
                                 std::to_string(c.extent.height);
        fx.check(c.good ? st.isOk() : st.code == StatusCode::InvalidArgument,
                 what + ": " + (st.isOk() ? "accepted" : st.message));
        fx.check(!c.good || pixels.size() == static_cast<usize>(c.extent.width) * c.extent.height * 4u,
                 what + ": size of the image");
        fx.device().destroyTexture(texture);
    }
}

// No bindless slot left for the TLAS: the frame of a ray-traced mode is refused with the reason, and
// the next one after a slot is free works. There is no raster frame in between.
void noSlotForTheTlas(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    const auto box = scene.uploadAsset(test::cookBox(50.0f, 50.0f, 50.0f), "Box").takeValue();
    const u32 grey = scene.addMaterial(scene::MaterialBuilder{}.build());
    (void)scene.addInstance({box, {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
    std::vector<rhi::AccelerationStructureHandle> others;
    StatusCode full = StatusCode::Ok;
    while (full == StatusCode::Ok && others.size() < 4096u) {
        const auto tlas = fx.device().createTlas({});
        full = tlas.status().code;
        if (tlas) {
            others.push_back(tlas.value());
        }
    }
    fx.check(full == StatusCode::OutOfBounds, "createTlas gives a TLAS without a slot");
    scene::Camera camera = cameraAt({-400.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    const renderer::RenderSettings rs = test::plainSettings(renderer::RenderMode::PathTraceRealtime);
    const Status refused = fx.renderer().renderFrame(scene, camera, fx.target, rs);
    std::printf("[FrameOutputs] %zu TLAS take every slot; the frame: %s\n", others.size(),
                refused.message.c_str());
    fx.check(refused.code == StatusCode::OutOfBounds, "the frame without a TLAS is not refused");
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
    for (const auto tlas : others) {
        fx.device().destroyAccelerationStructure(tlas);
    }
    const test::HdrImage img = fx.shoot(scene, camera, rs);
    fx.check(img.at(kW / 2u, kH / 2u).surface > 0.5f, "no image once a slot is free");
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("FrameOutputs", kW, kH);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    windMotion(fx);
    rectLightHeadOn(fx);
    debugViewScaled(fx);
    pickInFlight(fx);
    captureFormats(fx);
    if (fx.device().capabilities().hasRayQuery) {
        // Its own device: the TLAS of the other tests has a slot already
        test::RenderFixture full("FrameOutputs.NoSlot", kW, kH);
        if (const int rc = full.init(); rc != 0) {
            return rc;
        }
        noSlotForTheTlas(full);
        if (const int rc = full.finish(); rc != 0) {
            (void)fx.finish();
            return rc;
        }
    }
    return fx.finish();
}
