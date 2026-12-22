// What a frame gives its host besides the image: motion vectors, debug views, the answer to a
// pick, captures (audit of 2026-12-22, minor points of the renderer).
#include "RenderFixture.h"

using namespace cyveyl;

namespace {

constexpr u32 kW = 129u; // odd: the middle of the image is the centre of a pixel
constexpr u32 kH = 129u;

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

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("FrameOutputs", kW, kH);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    windMotion(fx);
    return fx.finish();
}
