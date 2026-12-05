// Raster shadows and froxel fog checked at KNOWN positions (not "the image changed"):
//  * cascade selection by box containment: a receiver closer than the former cascade 0 split
//    but outside its box must still be shadowed (CSM, VSM and Forward+);
//  * occluders far towards the sun (beyond the former light near plane, and beyond the caster
//    range where they are flattened onto the near plane) must cast their shadow;
//  * texel-sized biases: contact shadow of a 7 cm marble on the ground (sun) and of a small
//    object under a spot light 8 m away, whatever its atlas slot, without self-shadowing of
//    lit surfaces;
//  * VSM pool overflow: every visible receiver keeps a shadow, deterministically;
//  * fog density noise anchored to the world, not to the camera.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

namespace {

using namespace cyveyl;

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] ShadowsAndFogRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

constexpr u32 kW = 320u;
constexpr u32 kH = 240u;

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float phi = kPi * static_cast<float>(i) / static_cast<float>(stacks);
        for (int j = 0; j <= slices; ++j) {
            const float theta = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(slices);
            const float sx = -std::sin(phi) * std::sin(theta);
            const float sy = std::sin(phi) * std::cos(theta);
            const float sz = std::cos(phi);
            m.positions.push_back({sx * radius, sy * radius, sz * radius});
            m.normals.push_back({sx, sy, sz});
            m.uv0.push_back({static_cast<float>(j) / static_cast<float>(slices),
                             static_cast<float>(i) / static_cast<float>(stacks)});
        }
    }
    const int ring = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            const auto a = static_cast<cyprisme::u32>(i * ring + j);
            const auto b = static_cast<cyprisme::u32>((i + 1) * ring + j);
            const auto c = static_cast<cyprisme::u32>((i + 1) * ring + j + 1);
            const auto d = static_cast<cyprisme::u32>(i * ring + j + 1);
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
    }
    m.materials.push_back({"Sphere", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// Horizontal quad at Z = 0 facing +Z (two triangles), half extents in centimetres
cyprisme::RawMesh makeFloor(float halfX, float halfY) {
    cyprisme::RawMesh m;
    m.positions = {{+halfX, -halfY, 0.0f}, {+halfX, +halfY, 0.0f}, {-halfX, +halfY, 0.0f},
                   {-halfX, -halfY, 0.0f}};
    m.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    m.uv0 = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    m.indices = {0, 1, 2, 0, 2, 3};
    m.materials.push_back({"Floor", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

std::vector<u8> readbackRgba8(rhi::Device& device, rhi::TextureHandle tex) {
    const u64 bytes = static_cast<u64>(kW) * kH * 4ull;
    rhi::BufferDesc rbDesc{};
    rbDesc.size = bytes;
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.debugName = "ShadowsFogReadback";
    auto rb = device.createBuffer(rbDesc).takeValue();
    auto cmd = device.beginCommandList(rhi::QueueType::Graphics).takeValue();
    rhi::BufferTextureCopyRegion region{};
    region.textureExtent = {kW, kH, 1u};
    cmd->copyTextureToBuffer(tex, rhi::TextureLayout::TransferSrc, rb, region);
    (void)device.submitAndWait(std::move(cmd));
    std::vector<u8> px(static_cast<usize>(bytes));
    (void)device.readBuffer(rb, px.data(), px.size());
    device.destroyBuffer(rb);
    return px;
}

double pixelLum(const std::vector<u8>& img, u32 x, u32 y) {
    const usize o = (static_cast<usize>(y) * kW + x) * 4u;
    return 0.2126 * img[o] + 0.7152 * img[o + 1u] + 0.0722 * img[o + 2u];
}

// Mean luminance of the (2 * half + 1)^2 block at the image centre
double centreLum(const std::vector<u8>& img, u32 half) {
    double sum = 0.0;
    u32 n = 0u;
    for (u32 y = kH / 2u - half; y <= kH / 2u + half; ++y) {
        for (u32 x = kW / 2u - half; x <= kW / 2u + half; ++x) {
            sum += pixelLum(img, x, y);
            ++n;
        }
    }
    return sum / static_cast<double>(n);
}

int maxAbsDiff(const std::vector<u8>& a, const std::vector<u8>& b) {
    int m = 0;
    for (usize i = 0; i < a.size() && i < b.size(); ++i) {
        if ((i & 3u) != 3u) {
            m = std::max(m, std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i])));
        }
    }
    return m;
}

struct ShadowMode {
    const char* name;
    renderer::RenderMode mode;
    bool vsm;
};

constexpr ShadowMode kModes[] = {
    {"CSM", renderer::RenderMode::RasterPure, false},
    {"VSM", renderer::RenderMode::RasterPure, true},
    {"Forward+", renderer::RenderMode::RasterForward, false},
};

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylShadowsAndFogRegression";
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) {
        return 1;
    }
    auto device = devRes.takeValue();

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcRoot / "shaders";
    rDesc.precompiledSpvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
    rDesc.shadowMapResolution = 2048u;
    CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());

    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    outDesc.debugName = "ShadowsFog.Color";
    auto outTex = device->createTexture(outDesc).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    auto floorAsset = cyprisme::cookMesh(makeFloor(20000.0f, 20000.0f), cookCfg).takeValue().asset;
    auto hugeFloorAsset =
        cyprisme::cookMesh(makeFloor(300000.0f, 300000.0f), cookCfg).takeValue().asset;
    auto sphereAsset = cyprisme::cookMesh(makeSphere(100.0f, 16, 24), cookCfg).takeValue().asset;

    renderer::RenderSettings base{};
    base.enableTaa = false;
    base.enableAutoExposure = false;
    base.enableBloom = false;
    base.enableGtao = false;
    base.enableHizOcclusionCull = false;

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);

    auto shoot = [&](scene::GpuScene& s, const renderer::RenderSettings& rs) {
        renderer.resetTemporalHistory();
        CYVEYL_CHECK(renderer.renderFrame(s, cam, rt, rs).isOk());
        return readbackRgba8(*device, outTex);
    };
    // Luminance at the image centre with shadows / without shadows (1 = fully lit)
    auto shadowRatio = [&](scene::GpuScene& s, renderer::RenderSettings rs,
                           const cyskalyr::DVec3& eye, const cyskalyr::DVec3& target) {
        cam.lookAt(eye, target);
        rs.enableShadows = true;
        const double on = centreLum(shoot(s, rs), 2u);
        rs.enableShadows = false;
        const double off = centreLum(shoot(s, rs), 2u);
        return on / std::max(off, 1.0);
    };
    auto withMode = [&](const ShadowMode& m) {
        renderer::RenderSettings rs = base;
        rs.mode = m.mode;
        rs.enableVirtualShadowMaps = m.vsm;
        return rs;
    };

    // Direction TOWARDS the sun: 53 degrees of elevation, in the YZ plane, so that world X is a
    // lateral axis of the light frustum.
    const cyskalyr::Vec3 kSun{0.0f, 0.6f, 0.8f};
    auto towardsSun = [&](const cyskalyr::DVec3& p, double dist) {
        return cyskalyr::DVec3{p.x + kSun.x * dist, p.y + kSun.y * dist, p.z + kSun.z * dist};
    };

    // =========================================================================================
    // 1. Directional shadows at known receivers (CSM, VSM, Forward+)
    // =========================================================================================
    {
        scene::GpuScene sc(*device);
        const auto mFloor = sc.uploadAsset(floorAsset, "Floor").takeValue();
        const auto mSphere = sc.uploadAsset(sphereAsset, "Occluder").takeValue();
        const u32 matGround = sc.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.5f, 0.5f, 0.5f).roughness(0.9f).build());
        (void)sc.addInstance({mFloor, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, matGround});

        // A: 9.4 m from the camera sideways: nearer than the former cascade 0 split (10 m) but
        //    outside its 18 m box -> used to be "lit" without falling back to cascade 1.
        const cyskalyr::DVec3 qEdge{940.0, 0.0, 0.0};
        (void)sc.addInstance({mSphere, towardsSun(qEdge, 300.0), {}, {1, 1, 1}, matGround});
        // B: occluder 40 m towards the sun, beyond the former cascade 0 light near plane (26.5 m)
        const cyskalyr::DVec3 qFar{0.0, -700.0, 0.0};
        (void)sc.addInstance({mSphere, towardsSun(qFar, 4000.0), {}, {3, 3, 3}, matGround});
        // C: occluder 1.5 km towards the sun (beyond the caster range: flattened on the near plane)
        const cyskalyr::DVec3 qPancake{-6000.0, 0.0, 0.0};
        (void)sc.addInstance({mSphere, towardsSun(qPancake, 150000.0), {}, {40, 40, 40}, matGround});
        // D: contact shadow of a 7 cm marble 1 cm above the ground: its sunlit side is 9 cm from
        //    the receiver along the sun ray, less than the former constant biases (11 to 13 cm)
        const cyskalyr::DVec3 qContactSphere{300.0, 300.0, 4.5};
        const cyskalyr::DVec3 qContact{300.0, 296.625, 0.0};
        (void)sc.addInstance({mSphere, qContactSphere, {}, {0.035f, 0.035f, 0.035f}, matGround});
        // Control: lit ground, no occluder on its sun ray
        const cyskalyr::DVec3 qLit{300.0, 700.0, 0.0};

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = kSun;
        sun.intensity = 3.0f;
        sc.addLight(sun);

        for (const ShadowMode& m : kModes) {
            const renderer::RenderSettings rs = withMode(m);
            const double rEdge = shadowRatio(sc, rs, {0.0, 0.0, 200.0}, qEdge);
            const double rFar = shadowRatio(sc, rs, {-300.0, -700.0, 200.0}, qFar);
            const double rPancake = shadowRatio(sc, rs, {-6300.0, 0.0, 200.0}, qPancake);
            const double rContact = shadowRatio(sc, rs, {300.0, 246.6, 25.0}, qContact);
            const double rLit = shadowRatio(sc, rs, {0.0, 700.0, 200.0}, qLit);
            std::printf("[Shadows] %-8s on/off luminance: cascadeEdge=%.3f farOccluder=%.3f "
                        "pancake=%.3f contact=%.3f lit=%.3f\n",
                        m.name, rEdge, rFar, rPancake, rContact, rLit);
            CYVEYL_CHECK(rEdge < 0.8);
            CYVEYL_CHECK(rFar < 0.8);
            CYVEYL_CHECK(rPancake < 0.8);
            CYVEYL_CHECK(rContact < 0.8);
            CYVEYL_CHECK(rLit > 0.97);
        }
        sc.clear();
    }

    // =========================================================================================
    // 2. No self-shadowing: ground lit at 80 degrees of incidence, from 2 m to the horizon (all
    //    cascades), on a 6 km quad whose triangles cross the light near plane. Shadows on and
    //    off must give the same image.
    // =========================================================================================
    {
        scene::GpuScene sc(*device);
        const auto mFloor = sc.uploadAsset(hugeFloorAsset, "HugeFloor").takeValue();
        const u32 matGround = sc.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.5f, 0.5f, 0.5f).roughness(0.9f).build());
        (void)sc.addInstance({mFloor, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, matGround});
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {0.2f, 0.9f, 0.17f};
        sun.intensity = 12.0f;
        sc.addLight(sun);

        cam.lookAt({0.0, 0.0, 170.0}, {2000.0, 300.0, 0.0});
        for (const ShadowMode& m : kModes) {
            renderer::RenderSettings rs = withMode(m);
            rs.enableShadows = true;
            const auto on = shoot(sc, rs);
            rs.enableShadows = false;
            const auto off = shoot(sc, rs);
            const int diff = maxAbsDiff(on, off);
            std::printf("[Shadows] %-8s grazing ground: max |on - off| = %d / 255\n", m.name, diff);
            CYVEYL_CHECK(diff <= 2);
        }
        sc.clear();
    }

    // =========================================================================================
    // 3. Local light: contact shadow of a 15 cm sphere under a spot 8.4 m away, in atlas slot 0
    //    and in slot 1, and no self-shadowing of the lit ground.
    // =========================================================================================
    for (u32 slot = 0u; slot < 2u; ++slot) {
        scene::GpuScene sc(*device);
        const auto mFloor = sc.uploadAsset(floorAsset, "Floor").takeValue();
        const auto mSphere = sc.uploadAsset(sphereAsset, "SmallOccluder").takeValue();
        const u32 matGround = sc.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.5f, 0.5f, 0.5f).roughness(0.9f).build());
        (void)sc.addInstance({mFloor, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, matGround});
        (void)sc.addInstance({mSphere, {0.0, 0.0, 35.0}, {}, {0.15f, 0.15f, 0.15f}, matGround});

        scene::LightDesc spot{};
        spot.type = scene::LightType::Spot;
        spot.worldPos = {-240.0, 0.0, 800.0};
        spot.direction = {0.287f, 0.0f, -0.958f};
        spot.intensity = 600.0f;
        spot.range = 1500.0f;
        spot.spotInnerConeRad = 0.25f;
        spot.spotOuterConeRad = 0.35f;
        spot.castShadows = true;
        if (slot == 1u) {
            // Takes atlas slot 0, far away from the measured area
            scene::LightDesc other = spot;
            other.worldPos = {9000.0, 9000.0, 800.0};
            sc.addLight(other);
        }
        sc.addLight(spot);

        renderer::RenderSettings rs = base;
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableLocalShadows = true;
        // The spot ray through the sphere centre reaches the ground at x = 10.5
        const double rContact = shadowRatio(sc, rs, {10.5, -250.0, 120.0}, {10.5, 0.0, 0.0});
        const double rLit = shadowRatio(sc, rs, {100.0, -250.0, 120.0}, {100.0, 0.0, 0.0});
        std::printf("[Shadows] spot slot %u on/off luminance: contact=%.3f lit=%.3f\n", slot,
                    rContact, rLit);
        CYVEYL_CHECK(rContact < 0.8);
        CYVEYL_CHECK(rLit > 0.97);
        sc.clear();
    }

    // =========================================================================================
    // 4. VSM pool overflow: a high camera requests more than 64 pages. A roof shadows the whole
    //    visible ground: every pixel must stay shadowed (coarser clipmap fallback), and the
    //    result must be the same from one frame to the next.
    // =========================================================================================
    {
        scene::GpuScene sc(*device);
        const auto mFloor = sc.uploadAsset(floorAsset, "Floor").takeValue();
        const u32 matGround = sc.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.5f, 0.5f, 0.5f).roughness(0.9f).build());
        (void)sc.addInstance({mFloor, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, matGround});
        (void)sc.addInstance({mFloor, {0.0, 0.0, 4000.0}, {}, {0.5f, 0.5f, 1.0f}, matGround});
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = kSun;
        sun.intensity = 3.0f;
        sc.addLight(sun);

        scene::Camera high;
        high.setPerspective(1.7453293f, kW, kH, 10.0f);
        high.lookAt({0.0, 0.0, 1500.0}, {300.0, 0.0, 0.0});
        auto shootHigh = [&](const renderer::RenderSettings& rs) {
            renderer.resetTemporalHistory();
            CYVEYL_CHECK(renderer.renderFrame(sc, high, rt, rs).isOk());
            return readbackRgba8(*device, outTex);
        };
        renderer::RenderSettings rs = base;
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableVirtualShadowMaps = true;
        rs.enableShadows = true;
        const auto on = shootHigh(rs);
        const auto stats = renderer.readVsmStats();
        CYVEYL_CHECK(renderer.lastFrameGraphStats().usedVirtualShadowMaps);
        const auto onAgain = shootHigh(rs);
        rs.enableShadows = false;
        const auto off = shootHigh(rs);

        u32 shadowed = 0u;
        for (u32 y = 0u; y < kH; ++y) {
            for (u32 x = 0u; x < kW; ++x) {
                shadowed += (pixelLum(on, x, y) < 0.8 * pixelLum(off, x, y)) ? 1u : 0u;
            }
        }
        const double fraction = static_cast<double>(shadowed) / static_cast<double>(kW * kH);
        std::printf("[Shadows] VSM overflow: requested=%u allocated=%u/64 | shadowed pixels=%.4f "
                    "| frame-to-frame max diff=%d\n",
                    stats.requestedPages, stats.allocatedPhysicalPages, fraction,
                    maxAbsDiff(on, onAgain));
        CYVEYL_CHECK(stats.requestedPages > 64u); // the scene really overflows the pool
        CYVEYL_CHECK(stats.allocatedPhysicalPages <= 64u);
        CYVEYL_CHECK(fraction > 0.995);
        CYVEYL_CHECK(maxAbsDiff(on, onAgain) == 0);
        sc.clear();
    }

    // =========================================================================================
    // 5. Fog density noise is anchored to the world: with no geometry, two cameras 58 m apart
    //    looking the same way see different fog (a camera-anchored noise gives the same image).
    //    The cameras look 45 degrees up through a thin layer (1 m scale height, optical depth
    //    about 1): a long path would average the 8 m noise cells out.
    // =========================================================================================
    {
        scene::GpuScene sc(*device);
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = kSun;
        sun.intensity = 6.0f;
        sc.addLight(sun);

        renderer::RenderSettings rs = base;
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableShadows = false;
        rs.enableVolumetricFog = true;
        rs.fogDensity = 0.02f;
        rs.fogHeightFalloff = 0.01f;
        cam.lookAt({0.0, 0.0, 100.0}, {1000.0, 0.0, 1100.0});
        const auto fogA = shoot(sc, rs);
        const auto fogAgain = shoot(sc, rs);
        cam.lookAt({5000.0, 3000.0, 100.0}, {6000.0, 3000.0, 1100.0});
        const auto fogB = shoot(sc, rs);
        rs.enableVolumetricFog = false;
        const auto noFog = shoot(sc, rs);
        std::printf("[Fog] max diff: same camera=%d | camera moved 58 m=%d | fog on/off=%d\n",
                    maxAbsDiff(fogA, fogAgain), maxAbsDiff(fogA, fogB), maxAbsDiff(fogB, noFog));
        CYVEYL_CHECK(maxAbsDiff(fogA, fogAgain) == 0);
        CYVEYL_CHECK(maxAbsDiff(fogB, noFog) > 8); // the fog is visible
        CYVEYL_CHECK(maxAbsDiff(fogA, fogB) >= 2); // and its noise does not follow the camera
        sc.clear();
    }

    device->destroyTexture(outTex);
    renderer.shutdown();
    shaderSys.clear();
    (void)device->waitIdle();

    CYVEYL_CHECK(device->validationErrorCount() == 0ull);
    CYVEYL_CHECK(device->validationWarningCount() == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl Shadows & Fog Regression FAILED (%d failures, valErrors=%llu, "
                             "valWarnings=%llu)\n",
                     gFailures, static_cast<unsigned long long>(device->validationErrorCount()),
                     static_cast<unsigned long long>(device->validationWarningCount()));
        return 1;
    }
    std::printf("Cyveyl Shadows & Fog Regression PASSED (0 validation errors, 0 warnings)\n");
    return 0;
}
