// Rendu B3: the reservoirs of ReSTIR (DI, GI and PT) keep a light and a point on it from one
// frame to the next. When a light moves or leaves the list, what they keep must follow.
//  * A lamp jumps to the other side of a wall: its old side goes dark, the new one is lit, in the
//    frame of the change and not over the twenty frames of the history.
//  * A lamp that moves a little each frame leaves nothing behind.
//  * A lamp is removed from the middle of the list: the one after it takes its index, neither its
//    place nor its light.
//  * The same for every type of light, among lights that stay.
//  * Lights that do not change: a list built again each frame gives the same image, bit for bit.
//  * The ids of GpuScene::addLight / updateLight / removeLight / clearLights.
// The denoiser and TAA are off: only the history of ReSTIR is looked at.
// `--timing` prints the GPU time of the ReSTIR passes instead, lights at rest then moving.
#include "RenderFixture.h"

#include <cstring>
#include <map>

using namespace cyveyl;

namespace {

constexpr u32 kW = 160u;
constexpr u32 kH = 120u;

struct Technique {
    const char* name;
    renderer::RealtimePathTracer tracer;
    bool gi;
};
const Technique kTechniques[] = {
    {"ReSTIR DI", renderer::RealtimePathTracer::RestirDiGi, false},
    {"ReSTIR DI + GI", renderer::RealtimePathTracer::RestirDiGi, true},
    {"ReSTIR PT", renderer::RealtimePathTracer::RestirPt, true},
};

[[nodiscard]] renderer::RenderSettings settingsOf(const Technique& t) {
    renderer::RenderSettings s = test::plainSettings(renderer::RenderMode::PathTraceRealtime);
    s.realtimePathTracer = t.tracer;
    s.enableRestirGi = t.gi;
    s.maxBounces = t.gi ? 3u : 1u;
    s.enableSvgf = false;
    return s;
}

[[nodiscard]] scene::LightDesc lamp(const cyskalyr::DVec3& at, const cyskalyr::Vec3& color,
                                    f32 candelas) {
    scene::LightDesc l{};
    l.type = scene::LightType::Point;
    l.worldPos = at;
    l.color = color;
    l.intensity = candelas;
    l.range = 3000.0f;
    return l;
}

// A floor, and a wall along X that separates the left side (-Y) from the right side
struct Room {
    Room(test::RenderFixture& fixture, bool withWall) : fx(fixture), scene(fixture.device()) {
        const auto floor = scene.uploadAsset(test::cookBox(500.0f, 500.0f, 5.0f), "Floor");
        const auto wall = scene.uploadAsset(test::cookBox(500.0f, 5.0f, 100.0f), "Wall");
        const u32 grey = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.7f, 0.7f, 0.7f).roughness(1.0f).build());
        (void)scene.addInstance({floor.value(), {0.0, 0.0, -5.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
        if (withWall) {
            (void)scene.addInstance(
                {wall.value(), {0.0, 0.0, 100.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
        }
        // No light from the sky
        scene::GpuSkyParams sky = scene.skyParams();
        sky.sunDirAndIntensity.w = 0.0f;
        sky.zenithColorAndScale = {0.0f, 0.0f, 0.0f, 0.0f};
        sky.horizonColorAndGround = {0.0f, 0.0f, 0.0f, 0.0f};
        scene.setSkyParams(sky);
        restart();
    }

    void restart() {
        camera = scene::Camera{};
        camera.setPerspective(1.0f, kW, kH, 10.0f);
        camera.lookAt({-650.0, 0.0, 700.0}, {0.0, 0.0, 0.0});
        fx.renderer().resetTemporalHistory();
    }

    // Mean colour of the floor around a point, over `frames` frames
    [[nodiscard]] cyskalyr::Vec3 at(const cyskalyr::DVec3& where,
                                    const std::vector<test::HdrImage>& images) const {
        const auto px = test::pixelOf(camera, where, kW, kH);
        cyskalyr::Vec3 sum{0.0f, 0.0f, 0.0f};
        for (const test::HdrImage& img : images) {
            const test::HdrPixel p = img.mean(px[0], px[1], 6u);
            sum = sum + cyskalyr::Vec3{p.r, p.g, p.b};
        }
        return sum * (1.0f / static_cast<f32>(images.size()));
    }
    [[nodiscard]] std::vector<test::HdrImage> frames(const renderer::RenderSettings& rs, u32 n) {
        std::vector<test::HdrImage> images;
        for (u32 i = 0u; i < n; ++i) {
            images.push_back(fx.shoot(scene, camera, rs));
        }
        return images;
    }

    test::RenderFixture& fx;
    scene::GpuScene scene;
    scene::Camera camera;
};

[[nodiscard]] f32 maxOf(const cyskalyr::Vec3& v) {
    return std::max({v.x, v.y, v.z});
}
[[nodiscard]] cyskalyr::Vec3 absDifference(const cyskalyr::Vec3& a, const cyskalyr::Vec3& b) {
    return {std::abs(a.x - b.x), std::abs(a.y - b.y), std::abs(a.z - b.z)};
}

// Frames after a change, against the image that the same lights give once settled. `scale`: what
// counts as fully lit. `images`: consecutive frames, compared two by two (their noise halves).
void checkSettled(Room& room, const std::string& what, const cyskalyr::DVec3& where,
                  const std::vector<test::HdrImage>& images,
                  const std::vector<test::HdrImage>& reference, f32 scale, f32 tolerance) {
    const cyskalyr::Vec3 ref = room.at(where, reference);
    std::printf("[LightHistory] %s: settled %.3f %.3f %.3f, after the change", what.c_str(), ref.x,
                ref.y, ref.z);
    f32 worst = 0.0f;
    for (usize i = 0u; i + 1u < images.size(); i += 2u) {
        const cyskalyr::Vec3 now = room.at(where, {images[i], images[i + 1u]});
        const f32 error = maxOf(absDifference(now, ref)) / scale;
        worst = std::max(worst, error);
        std::printf(" %+.0f%%", 100.0f * maxOf(now - ref) / scale);
    }
    std::printf(" (worst %.0f%%)\n", 100.0f * worst);
    room.fx.check(worst < tolerance, what + ": the light of before the change is still there");
}

constexpr u32 kHistory = 32u; // more than the 20 frames the reservoirs keep

void lampBehindTheWall(test::RenderFixture& fx, const Technique& t) {
    Room room(fx, true);
    const renderer::RenderSettings rs = settingsOf(t);
    const cyskalyr::DVec3 left{0.0, -200.0, 0.0};
    const cyskalyr::DVec3 right{0.0, 200.0, 0.0};
    const u32 id = room.scene.addLight({});
    const auto lampAt = [&](f64 y) {
        fx.check(room.scene.updateLight(id, lamp({0.0, y, 150.0}, {1.0f, 1.0f, 1.0f}, 30.0f)),
                 "updateLight");
    };
    lampAt(200.0);
    (void)room.frames(rs, kHistory);
    const auto reference = room.frames(rs, 16u);
    const f32 lit = maxOf(room.at(right, reference));
    fx.check(lit > 1.0f && maxOf(room.at(left, reference)) < 0.2f * lit, "the wall separates");

    room.restart();
    lampAt(-200.0);
    (void)room.frames(rs, kHistory);
    lampAt(200.0);
    const auto after = room.frames(rs, 8u);
    const std::string name = std::string(t.name) + ", lamp to the other side";
    checkSettled(room, name + ", side left", left, after, reference, lit, 0.05f);
    checkSettled(room, name + ", side reached", right, after, reference, lit, 0.12f);
}

void lampThatMoves(test::RenderFixture& fx, const Technique& t) {
    Room room(fx, true);
    const renderer::RenderSettings rs = settingsOf(t);
    const auto lampAt = [&](f64 x) { // as a host that fills the list again each frame
        room.scene.clearLights();
        room.scene.addLight(lamp({x, 150.0, 60.0}, {1.0f, 1.0f, 1.0f}, 12.0f));
    };
    lampAt(200.0);
    (void)room.frames(rs, kHistory);
    const auto reference = room.frames(rs, 16u);
    const f32 lit = maxOf(room.at({200.0, 150.0, 0.0}, reference));

    room.restart();
    lampAt(-400.0);
    (void)room.frames(rs, kHistory);
    for (f64 x = -400.0; x < 200.0; x += 25.0) {
        lampAt(x);
        (void)room.frames(rs, 1u);
    }
    lampAt(200.0);
    const auto after = room.frames(rs, 2u);
    const std::string name = std::string(t.name) + ", lamp that moves";
    checkSettled(room, name + ", 1 m behind", {100.0, 150.0, 0.0}, after, reference, lit, 0.12f);
    checkSettled(room, name + ", 2 m behind", {0.0, 150.0, 0.0}, after, reference, lit, 0.08f);
}

void lampRemoved(test::RenderFixture& fx, const Technique& t, bool rebuild) {
    Room room(fx, false);
    const renderer::RenderSettings rs = settingsOf(t);
    const scene::LightDesc red = lamp({0.0, -300.0, 80.0}, {1.0f, 0.0f, 0.0f}, 12.0f);
    const scene::LightDesc green = lamp({0.0, 0.0, 80.0}, {0.0f, 1.0f, 0.0f}, 12.0f);
    const scene::LightDesc blue = lamp({0.0, 300.0, 80.0}, {0.0f, 0.0f, 1.0f}, 12.0f);
    room.scene.addLight(red);
    room.scene.addLight(blue);
    (void)room.frames(rs, kHistory);
    const auto reference = room.frames(rs, 16u);
    const f32 lit = maxOf(room.at({0.0, 300.0, 0.0}, reference));

    room.restart();
    room.scene.clearLights();
    room.scene.addLight(red);
    const u32 middle = room.scene.addLight(green);
    room.scene.addLight(blue);
    (void)room.frames(rs, kHistory);
    if (rebuild) {
        room.scene.clearLights();
        room.scene.addLight(red);
        room.scene.addLight(blue);
    } else {
        fx.check(room.scene.removeLight(middle), "removeLight");
    }
    const auto after = room.frames(rs, 8u);
    const std::string name =
        std::string(t.name) + (rebuild ? ", list without the lamp" : ", lamp removed");
    checkSettled(room, name + ", its place", {0.0, 0.0, 0.0}, after, reference, lit, 0.06f);
    checkSettled(room, name + ", under the next one", {0.0, 300.0, 0.0}, after, reference, lit,
                 0.12f);
}

// A light of each type moves (and changes size) among three lamps that stay
void everyType(test::RenderFixture& fx, const Technique& t) {
    struct Case {
        const char* name;
        scene::LightDesc before, after;
    };
    std::vector<Case> cases;
    scene::LightDesc sphere = lamp({0.0, -200.0, 120.0}, {1.0f, 1.0f, 1.0f}, 20.0f);
    sphere.type = scene::LightType::AreaSphere;
    sphere.radius = 20.0f;
    cases.push_back({"sphere", sphere, sphere});
    cases.back().after.worldPos = {0.0, 200.0, 120.0};
    cases.back().after.radius = 40.0f;
    scene::LightDesc rect = lamp({0.0, -200.0, 150.0}, {1.0f, 1.0f, 1.0f}, 15.0f);
    rect.type = scene::LightType::AreaRect;
    rect.direction = {0.0f, 0.0f, -1.0f};
    rect.rectHalfWidth = 60.0f;
    rect.rectHalfHeight = 40.0f;
    cases.push_back({"rectangle", rect, rect});
    cases.back().after.worldPos = {0.0, 200.0, 150.0};
    cases.back().after.rectHalfWidth = 90.0f;
    cases.back().after.rectRollRad = 0.7f;
    scene::LightDesc spot = lamp({0.0, 0.0, 300.0}, {1.0f, 1.0f, 1.0f}, 40.0f);
    spot.type = scene::LightType::Spot;
    spot.direction = {0.0f, -0.6f, -1.0f};
    cases.push_back({"spot", spot, spot});
    cases.back().after.direction = {0.0f, 0.6f, -1.0f};
    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.color = {1.0f, 1.0f, 1.0f};
    sun.intensity = 10.0f;
    sun.direction = {0.0f, -1.0f, 0.7f};
    cases.push_back({"sun", sun, sun});
    cases.back().after.direction = {0.0f, 1.0f, 0.7f};
    cases.back().after.angularRadius = 0.1f;

    const renderer::RenderSettings rs = settingsOf(t);
    for (const Case& c : cases) {
        Room room(fx, true);
        for (const f64 x : {-300.0, 0.0, 300.0}) {
            room.scene.addLight(lamp({x, 0.0, 260.0}, {1.0f, 0.7f, 0.4f}, 6.0f));
        }
        const u32 id = room.scene.addLight(c.after);
        (void)room.frames(rs, kHistory);
        const auto reference = room.frames(rs, 16u);
        const cyskalyr::DVec3 left{0.0, -200.0, 0.0};
        const cyskalyr::DVec3 right{0.0, 200.0, 0.0};
        const f32 lit = std::max(maxOf(room.at(left, reference)), maxOf(room.at(right, reference)));
        room.restart();
        fx.check(room.scene.updateLight(id, c.before), "updateLight");
        (void)room.frames(rs, kHistory);
        fx.check(room.scene.updateLight(id, c.after), "updateLight");
        const auto after = room.frames(rs, 6u);
        const std::string name = std::string(t.name) + ", " + c.name;
        checkSettled(room, name + ", side left", left, after, reference, lit, 0.15f);
        checkSettled(room, name + ", side reached", right, after, reference, lit, 0.15f);
    }
}

void fiveLamps(scene::GpuScene& scene) {
    scene.clearLights();
    for (int i = 0; i < 5; ++i) {
        scene::LightDesc l = lamp({-300.0 + 150.0 * i, (i % 2) ? 180.0 : -180.0, 120.0},
                                  {1.0f, 0.8f, 0.6f}, 10.0f);
        l.type = (i == 3) ? scene::LightType::AreaSphere : scene::LightType::Point;
        scene.addLight(l);
    }
}

// Frames of every technique from a new renderer, whose random numbers start again
int nothingChanges(int& failures) {
    std::vector<test::HdrImage> images[2];
    for (const bool rebuilt : {false, true}) {
        test::RenderFixture fx("LightHistory", kW, kH);
        if (const int rc = fx.init(); rc != 0) {
            return rc;
        }
        if (!fx.device().capabilities().hasRayQuery) {
            std::printf("[LightHistory] no ray query on this device: skipped\n");
            return test::kSkipExitCode;
        }
        for (const Technique& t : kTechniques) {
            Room room(fx, true);
            fiveLamps(room.scene);
            for (u32 i = 0u; i < 10u; ++i) {
                if (rebuilt) {
                    fiveLamps(room.scene);
                }
                images[rebuilt].push_back(fx.shoot(room.scene, room.camera, settingsOf(t)));
            }
        }
        failures += fx.finish();
    }
    usize differing = 0u;
    u64 hash = 14695981039346656037ull;
    for (usize i = 0u; i < images[0].size(); ++i) {
        differing += test::differingPixels(images[0][i], images[1][i], 0.0f);
        for (const test::HdrPixel& p : images[0][i].pixels) {
            u32 bits[3];
            std::memcpy(bits, &p, sizeof(bits));
            for (const u32 b : bits) {
                hash = (hash ^ b) * 1099511628211ull;
            }
        }
    }
    std::printf("[LightHistory] lights at rest, list built again each frame: %zu pixels differ "
                "(images %016llx)\n",
                differing, static_cast<unsigned long long>(hash));
    if (differing != 0u) {
        std::fprintf(stderr, "[LightHistory] FAIL: the same lights give another image\n");
        ++failures;
    }
    return 0;
}

void ids(test::RenderFixture& fx) {
    scene::GpuScene scene(fx.device());
    const auto at = [](f64 x) { return lamp({x, 0.0, 0.0}, {1.0f, 1.0f, 1.0f}, 1.0f); };
    const auto order = [&](std::vector<f64> xs) {
        bool same = scene.lights().size() == xs.size() && scene.lightKeys().size() == xs.size();
        for (usize i = 0u; same && i < xs.size(); ++i) {
            same = scene.lights()[i].worldPos.x == xs[i];
        }
        return same;
    };
    for (u32 i = 0u; i < 4u; ++i) {
        fx.check(scene.addLight(at(i)) == i, "ids are positions as long as nothing is removed");
    }
    const u64 key1 = scene.lightKeys()[1];
    const u64 key3 = scene.lightKeys()[3];
    const u64 version = scene.lightsVersion();
    fx.check(scene.removeLight(1u) && !scene.removeLight(1u), "removeLight");
    fx.check(scene.lightsVersion() != version, "lightsVersion");
    fx.check(order({0.0, 2.0, 3.0}), "removeLight keeps the order, without a hole");
    fx.check(!scene.isLightAlive(1u) && !scene.updateLight(1u, at(9.0)), "a removed light");
    fx.check(scene.lightIndex(3u) == 2u && scene.lightKeys()[2] == key3, "the others keep their id");
    fx.check(scene.updateLight(3u, at(30.0)) && order({0.0, 2.0, 30.0}), "updateLight by id");
    fx.check(scene.addLight(at(5.0)) == 1u && order({0.0, 2.0, 30.0, 5.0}), "the id is taken again");
    fx.check(scene.lightKeys()[3] != key1, "by another light");
    fx.check(!scene.updateLight(77u, at(0.0)) && !scene.removeLight(77u), "unknown id");
    const std::vector<u64> keys(scene.lightKeys().begin(), scene.lightKeys().end());
    scene.clearLights();
    fx.check(order({}) && !scene.isLightAlive(0u), "clearLights");
    fx.check(scene.addLight(at(1.0)) == 0u && scene.lightKeys()[0] == keys[0],
             "a list built again names the same lights");
}

int timing() {
    constexpr u32 kWide = 1920u;
    constexpr u32 kHigh = 1080u;
    test::RenderFixture fx("LightHistory", kWide, kHigh);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    graph::GpuProfiler profiler;
    fx.check(profiler.initialize(fx.device()).isOk(), "GpuProfiler");
    for (const Technique& t : kTechniques) {
        for (const bool moving : {false, true}) {
            Room room(fx, true);
            room.camera.setPerspective(1.0f, kWide, kHigh, 10.0f);
            fiveLamps(room.scene);
            std::map<std::string, std::vector<f64>> times;
            for (u32 i = 0u; i < 34u; ++i) {
                if (moving) {
                    fiveLamps(room.scene);
                    scene::LightDesc l = room.scene.lights()[2];
                    l.worldPos.x += 5.0 * (i % 20u);
                    fx.check(room.scene.updateLight(2u, l), "updateLight");
                }
                fx.check(fx.renderer()
                             .renderFrame(room.scene, room.camera, fx.target, settingsOf(t), &profiler)
                             .isOk(),
                         "renderFrame");
                const auto timings = profiler.resolve();
                fx.check(timings.isOk(), "GpuProfiler::resolve");
                for (const auto& pass : profiler.lastTimings()) {
                    if (i >= 10u && pass.name.rfind("Restir", 0u) == 0u) {
                        times[pass.name].push_back(pass.durationMs);
                    }
                }
            }
            std::printf("[LightHistory] %s, lights %s:", t.name, moving ? "moving" : "at rest");
            for (auto& [name, ms] : times) {
                std::sort(ms.begin(), ms.end());
                std::printf(" %s %.3f ms", name.c_str(), ms[ms.size() / 2u]);
            }
            std::printf("\n");
        }
    }
    profiler.shutdown();
    return fx.finish();
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc > 1 && std::strcmp(argv[1], "--timing") == 0) {
        return timing();
    }
    int failures = 0;
    if (const int rc = nothingChanges(failures); rc != 0) {
        return rc;
    }
    test::RenderFixture fx("LightHistory", kW, kH);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    ids(fx);
    for (const Technique& t : kTechniques) {
        lampBehindTheWall(fx, t);
        lampThatMoves(fx, t);
        lampRemoved(fx, t, false);
        everyType(fx, t);
    }
    lampRemoved(fx, kTechniques[1], true);
    return fx.finish() + failures;
}
