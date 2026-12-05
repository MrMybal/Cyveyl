// What a host engine (Cyngine) needs from Cyveyl beyond rendering a frame:
//   * instances leave the scene (GpuScene::removeInstance) without disturbing the others;
//   * a frame is read back into memory (Renderer::captureLdrTexture);
//   * the library's messages go to the host (setLogSink);
//   * instance extensions asked for by the host's window library are checked.
// Parallel command recording on the host's executor is checked by cyveyl_aaa_features_v07 and
// page decoding on the host's executor by cyveyl_runtime_async_v04.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace cyveyl;

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] HostIntegrationRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

constexpr u32 kW = 320u;
constexpr u32 kH = 192u;

// Axis-aligned box centred on the origin (half extents in cm along X forward, Y right, Z up);
// triangles have cross(b - a, c - a) along the outward normal.
cyprisme::RawMesh makeBox(float hx, float hy, float hz) {
    cyprisme::RawMesh m;
    struct Face {
        cyskalyr::Vec3 n;
        cyskalyr::Vec3 p[4];
    };
    const Face faces[6] = {
        {{-1, 0, 0}, {{-hx, -hy, -hz}, {-hx, hy, -hz}, {-hx, hy, hz}, {-hx, -hy, hz}}},
        {{1, 0, 0}, {{hx, hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {hx, hy, hz}}},
        {{0, 1, 0}, {{-hx, hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}, {-hx, hy, hz}}},
        {{0, -1, 0}, {{hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, -hy, hz}, {hx, -hy, hz}}},
        {{0, 0, 1}, {{-hx, -hy, hz}, {-hx, hy, hz}, {hx, hy, hz}, {hx, -hy, hz}}},
        {{0, 0, -1}, {{hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz}, {-hx, -hy, -hz}}},
    };
    for (const auto& f : faces) {
        const u32 base = static_cast<u32>(m.positions.size());
        const cyskalyr::Vec2 uvs[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int i = 0; i < 4; ++i) {
            m.positions.push_back(f.p[i]);
            m.normals.push_back(f.n);
            m.uv0.push_back(uvs[i]);
        }
        for (u32 idx : {0u, 2u, 1u, 0u, 3u, 2u}) {
            m.indices.push_back(base + idx);
        }
    }
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<u32>(m.indices.size())});
    return m;
}

// Pixels whose RGB differ, in the columns [x0, x1).
u32 differingPixelsIn(const std::vector<u8>& a, const std::vector<u8>& b, u32 x0, u32 x1) {
    u32 n = 0u;
    if (a.size() != b.size()) {
        return 0xFFFFFFFFu;
    }
    for (u32 y = 0u; y < kH; ++y) {
        for (u32 x = x0; x < x1 && x < kW; ++x) {
            const usize i = (static_cast<usize>(y) * kW + x) * 4u;
            if (a[i] != b[i] || a[i + 1u] != b[i + 1u] || a[i + 2u] != b[i + 2u]) {
                ++n;
            }
        }
    }
    return n;
}

std::vector<std::string> gSinkMessages;
LogLevel gSinkLastLevel = LogLevel::Info;
int gSinkUserTag = 0;

void testSink(LogLevel level, const char* message, void* user) {
    if (user == &gSinkUserTag) {
        gSinkMessages.emplace_back(message);
        gSinkLastLevel = level;
    }
}

} // namespace

int main() {
    // --- Log sink: messages reach the host, not stderr -------------------------------------
    setLogSink(&testSink, &gSinkUserTag);
    cyveyl::detail::log(LogLevel::Warning, "host sink check %d", 42);
    setLogSink(nullptr);
    cyveyl::detail::log(LogLevel::Info, "this one goes to stderr, not to the sink");
    CYVEYL_CHECK(gSinkMessages.size() == 1u);
    CYVEYL_CHECK(!gSinkMessages.empty() && gSinkMessages[0] == "host sink check 42");
    CYVEYL_CHECK(gSinkLastLevel == LogLevel::Warning);

    // --- Instance extensions asked for by the host's window library ------------------------
    {
        rhi::DeviceDesc d{};
        d.headless = false;
        d.enableValidation = false;
        d.applicationName = "CyveylHostIntegration.MissingExtension";
        d.instanceExtensions = {"VK_CYVEYL_extension_that_does_not_exist"};
        auto missing = rhi::createVulkanDevice(d);
        CYVEYL_CHECK(!missing);
        CYVEYL_CHECK(!missing && missing.code() == StatusCode::UnsupportedFeature);
    }

    rhi::DeviceDesc devDesc{};
    devDesc.headless = true;
    devDesc.applicationName = "CyveylHostIntegrationRegression";
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[Host] createVulkanDevice failed: %s\n",
                     devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();

    const std::filesystem::path srcShaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
    shader::ShaderSystem shaderSys(device.get());
    shaderSys.addDefaultIncludeDir(srcShaders);
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcShaders;
    rDesc.precompiledSpvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
    rDesc.shadowMapResolution = 512u;
    if (!renderer.initialize(*device, shaderSys, rDesc).isOk()) {
        std::fprintf(stderr, "[Host] Renderer init failed\n");
        return 1;
    }

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    td.debugName = "HostTest.Color";
    auto target = device->createTexture(td).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = target;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    renderer::RenderSettings rs{};
    rs.mode = renderer::RenderMode::RasterPure;
    rs.enableTaa = false;
    rs.enableBloom = false;
    rs.enableAutoExposure = false;
    rs.enableGtao = false;
    rs.enableShadows = false;
    rs.enableHizOcclusionCull = false;

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-200.0, 0.0, 0.0}, {400.0, 0.0, 0.0});

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    const auto boxAsset = cyprisme::cookMesh(makeBox(40.0f, 40.0f, 40.0f), cookCfg).takeValue().asset;

    struct Boxes {
        scene::MeshHandle mesh{};
        u32 material = 0u;
        scene::InstanceHandle left{}, middle{}, right{};
    };
    auto build = [&](scene::GpuScene& s) {
        Boxes b;
        b.mesh = s.uploadAsset(boxAsset, "HostTest.Box").takeValue();
        b.material = s.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.85f, 0.55f, 0.25f).roughness(0.6f).build());
        b.left = s.addInstance({b.mesh, {300.0, -150.0, 0.0}, {}, {1, 1, 1}, b.material}).value();
        b.middle = s.addInstance({b.mesh, {300.0, 0.0, 0.0}, {}, {1, 1, 1}, b.material}).value();
        b.right = s.addInstance({b.mesh, {300.0, 150.0, 0.0}, {}, {1, 1, 1}, b.material}).value();
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.4f, 0.3f, 0.85f};
        sun.color = {1.0f, 1.0f, 1.0f};
        sun.intensity = 3.0f;
        s.addLight(sun);
        return b;
    };
    auto shoot = [&](scene::GpuScene& s, renderer::RenderMode mode) {
        renderer::RenderSettings settings = rs;
        settings.mode = mode;
        std::vector<u8> pixels;
        CYVEYL_CHECK(renderer.renderFrame(s, cam, rt, settings).isOk());
        CYVEYL_CHECK(renderer
                         .captureLdrTexture(target, {kW, kH}, rhi::TextureLayout::TransferSrc,
                                            pixels, rhi::TextureLayout::TransferSrc)
                         .isOk());
        CYVEYL_CHECK(pixels.size() == static_cast<usize>(kW) * kH * 4u);
        return pixels;
    };

    {
        scene::GpuScene gpu(*device);
        const Boxes boxes = build(gpu);
        const auto full = shoot(gpu, renderer::RenderMode::RasterPure);
        CYVEYL_CHECK(gpu.instanceCount() == 3u);
        CYVEYL_CHECK(gpu.liveInstanceCount() == 3u);

        // The right box leaves: its third of the image changes, the left third does not.
        CYVEYL_CHECK(gpu.isInstanceAlive(boxes.right));
        CYVEYL_CHECK(gpu.removeInstance(boxes.right));
        CYVEYL_CHECK(!gpu.isInstanceAlive(boxes.right));
        CYVEYL_CHECK(!gpu.removeInstance(boxes.right)); // once only
        CYVEYL_CHECK(gpu.instanceDesc(boxes.right) == nullptr);
        CYVEYL_CHECK(gpu.instanceAt(boxes.right.index) == nullptr);
        CYVEYL_CHECK(gpu.instanceCount() == 3u); // the slot stays
        CYVEYL_CHECK(gpu.liveInstanceCount() == 2u);
        const auto without = shoot(gpu, renderer::RenderMode::RasterPure);
        const u32 changedRight = differingPixelsIn(full, without, kW * 2u / 3u, kW);
        const u32 changedLeft = differingPixelsIn(full, without, 0u, kW / 3u);
        std::printf("[Host] removeInstance: changed right=%u left=%u\n", changedRight, changedLeft);
        CYVEYL_CHECK(changedRight > 200u);
        CYVEYL_CHECK(changedLeft == 0u);

        // A scene built without that box gives the same image.
        {
            scene::GpuScene never(*device);
            const Boxes nb = build(never);
            CYVEYL_CHECK(never.removeInstance(nb.right));
            const auto reference = shoot(never, renderer::RenderMode::RasterPure);
            CYVEYL_CHECK(reference == without);
            never.clear();
        }

        // Changes addressed to the removed instance are refused.
        gpu.updateInstanceTransform(boxes.right, {300.0, 0.0, 120.0}, cyskalyr::Quat::identity(),
                                    {3, 3, 3});
        gpu.setInstanceMaterial(boxes.right, 0u);
        CYVEYL_CHECK(shoot(gpu, renderer::RenderMode::RasterPure) == without);

        // A newcomer takes the free slot with a new generation; the old handle stays refused.
        const auto again =
            gpu.addInstance({boxes.mesh, {300.0, 150.0, 0.0}, {}, {1, 1, 1}, boxes.material});
        CYVEYL_CHECK(again.hasValue());
        if (again.hasValue()) {
            CYVEYL_CHECK(again.value().index == boxes.right.index);
            CYVEYL_CHECK(again.value().generation != boxes.right.generation);
            CYVEYL_CHECK(gpu.isInstanceAlive(again.value()));
            CYVEYL_CHECK(!gpu.isInstanceAlive(boxes.right));
            CYVEYL_CHECK(gpu.liveInstanceCount() == 3u);
            CYVEYL_CHECK(shoot(gpu, renderer::RenderMode::RasterPure) == full);
        }

        // Entities coming and going: the table does not grow past its peak.
        std::vector<scene::InstanceHandle> crowd;
        for (int round = 0; round < 4; ++round) {
            for (int i = 0; i < 40; ++i) {
                const auto added = gpu.addInstance({boxes.mesh,
                                                    {900.0 + 30.0 * i, -500.0 + 25.0 * i, 200.0},
                                                    {},
                                                    {0.2f, 0.2f, 0.2f},
                                                    boxes.material});
                if (added.hasValue()) {
                    crowd.push_back(added.value());
                }
            }
            CYVEYL_CHECK(gpu.liveInstanceCount() == 43u);
            CYVEYL_CHECK(renderer.renderFrame(gpu, cam, rt, rs).isOk());
            for (const scene::InstanceHandle h : crowd) {
                CYVEYL_CHECK(gpu.removeInstance(h));
            }
            crowd.clear();
            CYVEYL_CHECK(gpu.liveInstanceCount() == 3u);
            CYVEYL_CHECK(gpu.instanceCount() == 43u);
        }
        CYVEYL_CHECK(shoot(gpu, renderer::RenderMode::RasterPure) == full);

        // The ray-tracing scene follows: a removed instance is not traced.
        if (device->capabilities().hasRayQuery) {
            const auto hybridFull = shoot(gpu, renderer::RenderMode::Hybrid);
            const auto middleHandle = boxes.middle;
            CYVEYL_CHECK(gpu.removeInstance(middleHandle));
            const auto hybridWithout = shoot(gpu, renderer::RenderMode::Hybrid);
            CYVEYL_CHECK(differingPixelsIn(hybridFull, hybridWithout, kW * 2u / 5u, kW * 3u / 5u) >
                         200u);
        }

        // Everything can leave: an empty scene still renders.
        CYVEYL_CHECK(gpu.removeInstance(boxes.left));
        (void)gpu.removeInstance(boxes.middle);
        if (again.hasValue()) {
            CYVEYL_CHECK(gpu.removeInstance(again.value()));
        }
        CYVEYL_CHECK(gpu.liveInstanceCount() == 0u);
        CYVEYL_CHECK(renderer.renderFrame(gpu, cam, rt, rs).isOk());

        CYVEYL_CHECK(device->waitIdle().isOk());
        gpu.clear();
    }

    device->destroyTexture(target);
    renderer.shutdown();
    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());
    const u64 valErrors = device->validationErrorCount();
    const u64 valWarnings = device->validationWarningCount();
    CYVEYL_CHECK(valErrors == 0ull);
    CYVEYL_CHECK(valWarnings == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl Host Integration Regression FAILED (%d checks)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl Host Integration Regression PASSED (0 validation errors, 0 warnings)\n");
    return 0;
}
