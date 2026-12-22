#include "debug/ApplicationTrace.h"
#include "cyveyl/Cyveyl.h"
#include "cyveyl/renderer/BuiltInHooks.h"
#if defined(CYVEYL_HAS_GLTF) && CYVEYL_HAS_GLTF
#include "cyveyl/scene/GltfSceneLoader.h"
#endif

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            // phi runs from the north pole (+Z) down, theta turns from +X toward +Y.
            const float sx = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float sy = cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float sz = cyskalyr::cos(phi);
            m.positions.push_back({sx * radius, sy * radius, sz * radius});
            m.normals.push_back({sx, sy, sz});
            m.uv0.push_back({u * 2.0f, v * 2.0f});
        }
    }
    const int ring = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            const cyprisme::u32 a = static_cast<cyprisme::u32>(i * ring + j);
            const cyprisme::u32 b = static_cast<cyprisme::u32>((i + 1) * ring + j);
            const cyprisme::u32 c = static_cast<cyprisme::u32>((i + 1) * ring + j + 1);
            const cyprisme::u32 d = static_cast<cyprisme::u32>(i * ring + j + 1);
            // cross(b - a, c - a) points out of the sphere.
            m.indices.push_back(a);
            m.indices.push_back(b);
            m.indices.push_back(c);
            m.indices.push_back(a);
            m.indices.push_back(c);
            m.indices.push_back(d);
        }
    }
    m.materials.push_back({"Mat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// Horizontal square in the XY plane, facing up (+Z).
cyprisme::RawMesh makeFloor(float halfSize) {
    cyprisme::RawMesh m;
    m.positions = {{-halfSize, -halfSize, 0.0f},
                   {halfSize, -halfSize, 0.0f},
                   {halfSize, halfSize, 0.0f},
                   {-halfSize, halfSize, 0.0f}};
    m.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    m.uv0 = {{0, 0}, {4, 0}, {4, 4}, {0, 4}};
    m.indices = {0, 1, 2, 0, 2, 3};
    m.materials.push_back({"Floor", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

// Orbit camera around targetPos (centimetres, +X forward, +Y right, +Z up). The eye sits orbitDist
// behind the target along the direction given by yaw and pitch: yaw turns about +Z (a positive yaw
// turns the camera right), a negative pitch looks down.
struct SandboxState {
    cyveyl::renderer::RenderSettings settings{};
    cyveyl::f32 yaw = 0.0f;
    cyveyl::f32 pitch = -0.25f;
    cyveyl::f32 orbitDist = 650.0f;
    cyskalyr::DVec3 targetPos{0.0, 0.0, 0.0};
    bool reloadRequested = false;
    bool resetRequested = false;
    bool captureRequested = false;
    bool pickPending = false;
    cyveyl::u32 pickX = 0u;
    cyveyl::u32 pickY = 0u;
    bool resizePending = false;
    bool minimized = false;
    cyveyl::u32 pendingWidth = 960u;
    cyveyl::u32 pendingHeight = 540u;
    bool quit = false;
};

#if defined(_WIN32)
LRESULT CALLBACK sandboxWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* st = reinterpret_cast<SandboxState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (msg == WM_CLOSE || msg == WM_DESTROY) {
        if (st) st->quit = true;
        PostQuitMessage(0);
        return 0;
    }
    if (msg == WM_SIZE && st != nullptr) {
        const cyveyl::u32 w = static_cast<cyveyl::u32>(LOWORD(lp));
        const cyveyl::u32 h = static_cast<cyveyl::u32>(HIWORD(lp));
        st->minimized = (wp == SIZE_MINIMIZED || w == 0u || h == 0u);
        if (!st->minimized) {
            st->pendingWidth = w;
            st->pendingHeight = h;
            st->resizePending = true;
        }
        return 0;
    }
    if (msg == WM_LBUTTONDOWN && st != nullptr) {
        const int mx = static_cast<short>(LOWORD(lp));
        const int my = static_cast<short>(HIWORD(lp));
        if (mx >= 0 && my >= 0) {
            st->pickPending = true;
            st->pickX = static_cast<cyveyl::u32>(mx);
            st->pickY = static_cast<cyveyl::u32>(my);
        }
        return 0;
    }
    if (msg == WM_KEYDOWN && st != nullptr) {
        using RM = cyveyl::renderer::RenderMode;
        using DV = cyveyl::debug::DebugViewMode;
        switch (wp) {
        case VK_ESCAPE:
            st->quit = true;
            break;
        case '1':
            st->settings.mode = RM::RasterPure;
            st->resetRequested = true;
            break;
        case '2':
            st->settings.mode = RM::Hybrid;
            st->resetRequested = true;
            break;
        case '3':
            st->settings.mode = RM::PathTraceRealtime;
            st->resetRequested = true;
            break;
        case '4':
            st->settings.mode = RM::PathTraceOffline;
            st->resetRequested = true;
            break;
        case VK_F1:
            st->settings.debugView = DV::None;
            break;
        case VK_F2:
            st->settings.debugView = DV::MeshletId;
            break;
        case VK_F3:
            st->settings.debugView = DV::DagLodLevel;
            break;
        case VK_F4:
            st->settings.debugView = DV::NormalCone;
            break;
        case VK_F5:
            st->settings.debugView = DV::WorldNormal;
            break;
        case VK_F6:
            st->settings.debugView = DV::Variance;
            break;
        case 'M':
            st->settings.enableMultiScaleAtmosphere = !st->settings.enableMultiScaleAtmosphere;
            st->resetRequested = true;
            break;
        case 'F':
            st->settings.enableVolumetricFog = !st->settings.enableVolumetricFog;
            st->resetRequested = true;
            break;
        case 'C':
            st->settings.enableVolumetricClouds = !st->settings.enableVolumetricClouds;
            st->resetRequested = true;
            break;
        case 'Q':
            st->settings.enableAsyncCompute = !st->settings.enableAsyncCompute;
            break;
        case 'B':
            st->settings.enableMotionBlur = !st->settings.enableMotionBlur;
            break;
        case 'K':
            st->settings.enableDepthOfField = !st->settings.enableDepthOfField;
            break;
        case 'V':
            st->settings.enableVirtualShadowMaps = !st->settings.enableVirtualShadowMaps;
            break;
        case 'G':
            st->settings.enableDdgi = !st->settings.enableDdgi;
            st->resetRequested = true;
            break;
        case 'O':
            st->settings.enableWboit = !st->settings.enableWboit;
            st->resetRequested = true;
            break;
        case 'N':
            st->settings.enableSsr = !st->settings.enableSsr;
            break;
        case 'L':
            st->settings.enableLightShafts = !st->settings.enableLightShafts;
            break;
        case 'H':
            st->settings.enableTwoPassHizCulling = !st->settings.enableTwoPassHizCulling;
            break;
        case 'X':
            st->settings.enableFxaa = !st->settings.enableFxaa;
            break;
        case 'P':
            st->captureRequested = true;
            break;
        case 'R':
            st->reloadRequested = true;
            break;
        case 'A': // orbit left around the target: the camera turns right to keep facing it
            st->yaw += 0.08f;
            st->resetRequested = true;
            break;
        case 'D': // orbit right around the target: the camera turns left
            st->yaw -= 0.08f;
            st->resetRequested = true;
            break;
        case 'W': // move closer (50 cm minimum)
            st->orbitDist = std::max(50.0f, st->orbitDist * 0.92f);
            st->resetRequested = true;
            break;
        case 'S': // move away (500 m maximum)
            st->orbitDist = std::min(50000.0f, st->orbitDist * 1.09f);
            st->resetRequested = true;
            break;
        default:
            break;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}
#endif

} // namespace

int main(int argc, char** argv) {
    cyveyl::debug::ApplicationTrace traceCapture(argc, argv);
    CYVEYL_TRACE_SCOPE("Cyveyl.Application.Sandbox");
    using namespace cyveyl;

    bool headless = false;
    bool gameUpscale = false;
    u32 maxFrames = 0u;
    std::filesystem::path gltfPath;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--headless") == 0) {
            headless = true;
        } else if (std::strcmp(argv[i], "--game-upscale") == 0) {
            gameUpscale = true;
        } else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            maxFrames = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--gltf") == 0 && i + 1 < argc) {
            gltfPath = argv[++i];
        }
    }

    const u32 kWidth = headless && gameUpscale ? 2560u : 960u;
    const u32 kHeight = headless && gameUpscale ? 1440u : 540u;

    SandboxState state{};
    state.settings.mode = renderer::RenderMode::RasterPure;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylSandbox";
    devDesc.enableValidation = true;
    devDesc.headless = headless;
    devDesc.pipelineCachePath =
        pathToUtf8(std::filesystem::temp_directory_path() / "cyveyl_sandbox.vkcache");
    devDesc.deviceLostCallback = [](const rhi::DeviceLostInfo& info) {
        std::fprintf(stderr,
                     "[CyveylSandbox] VK_ERROR_DEVICE_LOST in %s (Gfx=%llu, Compute=%llu, "
                     "Transfer=%llu)\n",
                     info.context.c_str(),
                     static_cast<unsigned long long>(info.lastGraphicsTimeline),
                     static_cast<unsigned long long>(info.lastComputeTimeline),
                     static_cast<unsigned long long>(info.lastTransferTimeline));
    };
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (!devRes) {
        std::fprintf(stderr, "[CyveylSandbox] Device error: %s\n", devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();
    const auto& caps = device->capabilities();
    std::printf("[CyveylSandbox] GPU: %s (Vulkan %u.%u.%u, RayQuery=%d, RtPipe=%d, CLAS=%d, "
                "OMM=%d, SER=%d, MeshShaders=%d, AsyncCompute=%d, TransferQ=%d, CacheLoaded=%d)\n",
                caps.deviceName.c_str(), caps.apiVersionMajor, caps.apiVersionMinor,
                caps.apiVersionPatch, static_cast<int>(caps.hasRayQuery),
                static_cast<int>(caps.hasRayTracingPipeline),
                static_cast<int>(caps.hasClusterAccelerationStructure),
                static_cast<int>(caps.hasOpacityMicromap),
                static_cast<int>(caps.hasShaderExecutionReordering),
                static_cast<int>(caps.hasMeshShaders),
                static_cast<int>(caps.hasDedicatedComputeQueue),
                static_cast<int>(caps.hasDedicatedTransferQueue),
                static_cast<int>(device->pipelineCacheLoadedFromDisk()));
    std::printf("[CyveylSandbox] Controls: [1]Raster [2]Hybrid [3]RT-PT [4]GroundTruth | "
                "[F1-F6]DebugViews | [LMB]GPU Pick | [WASD]Orbit/Zoom | [V]VSM [G]DDGI [O]WBOIT "
                "[N]SSR [L]Shafts [H]2PassHiZ [X]FXAA [F]Fog [C]Clouds [K]DoF [B]MotionBlur "
                "[Q]AsyncComp [M]MultiScale | [P]Capture | [R]HotReload | [ESC]Quit\n");

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::SpatialTemporalUpscalerHook gameUpscaler;
    renderer::Renderer renderer;
    if (!renderer.initialize(*device, shaderSys, {srcRoot / "shaders", spvRoot, 1024u}).isOk()) {
        std::fprintf(stderr, "[CyveylSandbox] Renderer init failed\n");
        return 1;
    }

    if (gameUpscale) {
        Status st = gameUpscaler.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot);
        if (!st.isOk()) {
            std::fprintf(stderr, "[CyveylSandbox] Game upscaler init failed: %s\n", st.message.c_str());
            return 1;
        }
        std::puts("[CyveylSandbox] --game-upscale: native Cyveyl reconstruction at 75% per axis, offline unchanged");
    }
    // Let Cyveyl own the final reconstruction. Its native path handles jitter
    // and invalidates history on render mode, viewport or hook changes.
    auto prepareOutput = [&](u32 width, u32 height) {
        if (!gameUpscale) return;
        auto& settings = state.settings;
        const bool active = settings.mode != renderer::RenderMode::PathTraceOffline;
        renderer.setUpscalerHook(active ? &gameUpscaler : nullptr);
        settings.renderScale = active ? .75f : 1.f;
        settings.enableTaa = !active;
        if (settings.enablePick && active && width && height) {
            const auto renderPixels = [](u32 n) { return std::max(16u, u32(cyskalyr::roundToInt(n*.75f))); };
            const auto pick = [&](u32 p, u32 n) {
                u32 r = renderPixels(n);
                return std::min(r-1u, u32((u64(p)*2u+1u)*r/(u64(n)*2u)));
            };
            settings.pickPixelX = pick(settings.pickPixelX, width);
            settings.pickPixelY = pick(settings.pickPixelY, height);
        }
    };

    scene::TextureManager texMgr(*device);
    if (!texMgr.initialize().isOk()) {
        std::fprintf(stderr, "[CyveylSandbox] TextureManager init failed\n");
        return 1;
    }
    renderer.setTextureManager(&texMgr); // per-frame GPU mip-feedback driven streaming

    scene::GpuScene scene(*device);
    bool loadedCustomGltf = false;

#if defined(CYVEYL_HAS_GLTF) && CYVEYL_HAS_GLTF
    if (!gltfPath.empty()) {
        scene::GltfLoadOptions gltfOpts{};
        gltfOpts.textureManager = &texMgr;
        auto gltfRes = scene::GltfSceneLoader::loadFromFile(gltfPath, scene, gltfOpts);
        if (!gltfRes) {
            std::fprintf(stderr, "[CyveylSandbox] Failed to load glTF '%s': %s\n",
                         pathToUtf8(gltfPath).c_str(), gltfRes.status().message.c_str());
            return 1;
        }
        const auto& loaded = gltfRes.value();
        state.targetPos = loaded.boundsCenter;
        state.orbitDist = static_cast<f32>(std::max(150.0, loaded.boundsRadius * 2.6));
        loadedCustomGltf = true;
        std::printf("[CyveylSandbox] Loaded glTF '%s': %zu meshes, %zu instances, %u tris, "
                    "%u meshlets (radius=%.1f cm)\n",
                    pathToUtf8(gltfPath).c_str(), loaded.meshes.size(), loaded.instances.size(),
                    loaded.totalTriangles, loaded.totalMeshlets, loaded.boundsRadius);
    }
#endif

    if (!loadedCustomGltf) {
        // Cook showcase textured OpenPBR scene via Cyprisme::Cook + TextureManager
        cyprisme::CookSettings cookCfg{};
        cookCfg.buildClusterDag = true;
        cookCfg.buildRtMetadata = true;
        auto sphereAsset = cyprisme::cookMesh(makeSphere(85.0f, 24, 36), cookCfg).takeValue().asset;
        auto floorAsset = cyprisme::cookMesh(makeFloor(800.0f), cookCfg).takeValue().asset;

        auto mSphere = scene.uploadAsset(sphereAsset, "SandboxSphere").takeValue();
        auto mFloor = scene.uploadAsset(floorAsset, "SandboxFloor").takeValue();

        const u32 pbrSamp = texMgr.defaultPbrSamplerIndex();
        auto checkerTex = texMgr.createCheckerboardAlbedo(256u, 8u, {215, 218, 224, 255},
                                                          {52, 62, 78, 255})
                              .takeValue();
        auto normalTex = texMgr.createProceduralNormalMap(256u, 1.8f).takeValue();
        auto ormTex = texMgr.createProceduralOrmMap(256u, 0.35f, 0.0f).takeValue();

        const u32 matFloor = scene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(1.0f, 1.0f, 1.0f)
                .roughness(0.72f)
                .albedoTexture(texMgr.bindlessIndex(checkerTex), pbrSamp)
                .normalTexture(texMgr.bindlessIndex(normalTex), 0.6f, pbrSamp)
                .build());
        const u32 matGold = scene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(0.98f, 0.78f, 0.32f)
                .metallic(1.0f)
                .roughness(0.22f)
                .normalTexture(texMgr.bindlessIndex(normalTex), 1.2f, pbrSamp)
                .build());
        const u32 matCoatRed = scene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(0.82f, 0.14f, 0.12f)
                .roughness(1.0f)
                .coat(1.0f, 0.08f)
                .ormTexture(texMgr.bindlessIndex(ormTex), pbrSamp)
                .build());
        const u32 matIridescent = scene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(0.20f, 0.55f, 0.85f)
                .roughness(0.25f)
                .thinFilm(1.0f, 480.0f, 1.45f)
                .build());

        // Three spheres in a row from left (-Y) to right (+Y), resting on the floor.
        (void)scene.addInstance({mFloor, {0.0, 0.0, -85.0}, {}, {1, 1, 1}, matFloor});
        (void)scene.addInstance({mSphere, {0.0, -210.0, 0.0}, {}, {1, 1, 1}, matGold});
        (void)scene.addInstance({mSphere, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, matCoatRed});
        (void)scene.addInstance({mSphere, {0.0, +210.0, 0.0}, {}, {1, 1, 1}, matIridescent});
    }

    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.45f, 0.5f, 0.82f};
    sun.color = {1.0f, 0.96f, 0.90f};
    sun.intensity = 3.6f;
    scene.addLight(sun);

    scene::PlanetaryBodyDesc planet{};
    planet.enabled = true;
    planet.radius = 637100000.0;           // 6371 km
    planet.atmosphereHeight = 10000000.0f; // 100 km
    // The scene sits 350 km above the surface; the planet centre is also 2500 km ahead (+X).
    planet.worldPos = {250000000.0, 0.0, -(planet.radius + 35000000.0)};
    scene.setPlanetaryBody(planet);

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kWidth, kHeight, 10.0f);

    if (headless) {
        // Non-interactive smoke test cycling through all 4 RenderModes + GPU Picking at screen center
        rhi::TextureDesc td{};
        td.extent = {kWidth, kHeight, 1u};
        td.format = rhi::Format::RGBA8_UNORM;
        td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
        auto targetTex = device->createTexture(td).takeValue();

        renderer::RenderTargetDesc rt{};
        rt.colorTarget = targetTex;
        rt.extent = {kWidth, kHeight};
        rt.format = rhi::Format::RGBA8_UNORM;
        rt.finalLayout = rhi::TextureLayout::General;

        const renderer::RenderMode modes[4] = {
            renderer::RenderMode::RasterPure,
            renderer::RenderMode::Hybrid,
            renderer::RenderMode::PathTraceRealtime,
            renderer::RenderMode::PathTraceOffline,
        };
        const u32 framesToRun = (maxFrames > 0u) ? maxFrames : 4u;
        for (u32 f = 0u; f < framesToRun; ++f) {
            cyveyl::debug::ApplicationTraceFrame traceFrame(f);
            // Hold the same realtime mode so the second frame can actually
            // exercise upscaler history. The default smoke test still cycles.
            state.settings.mode = gameUpscale ? renderer::RenderMode::RasterPure : modes[f % 4u];
            state.settings.enablePick = (f == 0u);
            state.settings.pickPixelX = kWidth / 2u;
            state.settings.pickPixelY = kHeight / 2u;
            prepareOutput(kWidth, kHeight);
            // Start behind the target (-X) and circle it toward +Y, slightly above.
            const f32 orbitAngle = static_cast<f32>(f) * 0.2f;
            cam.lookAt({state.targetPos.x - cyskalyr::cos(orbitAngle) * state.orbitDist,
                        state.targetPos.y + cyskalyr::sin(orbitAngle) * state.orbitDist,
                        state.targetPos.z + state.orbitDist * 0.28},
                       state.targetPos);
            Status st = renderer.renderFrame(scene, cam, rt, state.settings);
            if (!st.isOk()) {
                std::fprintf(stderr, "[CyveylSandbox] Frame %u failed: %s\n", f, st.message.c_str());
                return 1;
            }
            if (f == 0u) {
                const auto& pk = renderer.lastPickResult();
                std::printf("[CyveylSandbox] Center Pick: hit=%d inst=%u meshlet=%u tri=%u mat=%u "
                            "depth=%.1f cm\n",
                            static_cast<int>(pk.hit), pk.instanceIndex, pk.meshletIndex,
                            pk.triangleIndex, pk.materialIndex, pk.linearDepth);
            }
        }
        if (gameUpscale && gameUpscaler.upscaledFrameCount() != framesToRun) {
            std::fprintf(stderr, "[CyveylSandbox] Missing committed upscale pass\n");
            device->destroyTexture(targetTex);
            return 1;
        }
        device->destroyTexture(targetTex);
        renderer.setUpscalerHook(nullptr);
        gameUpscaler.shutdown();
        renderer.shutdown();
        texMgr.shutdown();
        scene.clear();
        shaderSys.clear();
        (void)device->waitIdle();
        std::printf("[CyveylSandbox] Headless smoke run (%u frames, errors=%llu) PASSED\n",
                    framesToRun, static_cast<unsigned long long>(device->validationErrorCount()));
        return device->validationErrorCount() == 0ull ? 0 : 1;
    }

#if defined(_WIN32)
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = sandboxWndProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"CyveylSandboxWnd";
    RegisterClassExW(&wc);

    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"Cyveyl Sandbox — Vulkan 1.3/1.4 + OpenPBR",
                                WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT,
                                static_cast<int>(kWidth), static_cast<int>(kHeight), nullptr,
                                nullptr, wc.hInstance, nullptr);
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&state));

    rhi::SwapchainDesc scDesc{};
    scDesc.window.platform = rhi::NativeWindowPlatform::Win32;
    scDesc.window.handle = hwnd;
    scDesc.window.connection = wc.hInstance;
    scDesc.extent = {kWidth, kHeight};
    scDesc.vsync = true;
    auto scRes = device->createSwapchain(scDesc);
    if (!scRes) {
        std::fprintf(stderr, "[CyveylSandbox] Swapchain creation failed: %s\n",
                     scRes.status().message.c_str());
        DestroyWindow(hwnd);
        return 1;
    }
    auto swapchain = scRes.takeValue();

    state.settings.framesInFlight = 3u;
    u32 frame = 0u;
    MSG msg{};
    while (!state.quit && (maxFrames == 0u || frame < maxFrames)) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (state.quit) break;
        if (device->isDeviceLost()) {
            std::fprintf(stderr, "[CyveylSandbox] Stopping render loop due to VK_ERROR_DEVICE_LOST\n");
            break;
        }
        if (state.minimized) {
            Sleep(16);
            continue;
        }
        if (state.resizePending || swapchain->needsResize()) {
            RECT rc{};
            GetClientRect(hwnd, &rc);
            const u32 w = static_cast<u32>(std::max<LONG>(0, rc.right - rc.left));
            const u32 h = static_cast<u32>(std::max<LONG>(0, rc.bottom - rc.top));
            if (w > 0u && h > 0u) {
                Status rSt = swapchain->resize({w, h});
                if (rSt.code == StatusCode::DeviceLost) {
                    break;
                }
                if (rSt.isOk()) {
                    renderer.resetTemporalHistory();
                    state.resizePending = false;
                }
            } else {
                Sleep(16);
                continue;
            }
        }
        if (state.reloadRequested) {
            (void)shaderSys.pollHotReload();
            state.reloadRequested = false;
        }
        if (state.resetRequested) {
            renderer.resetTemporalHistory();
            state.resetRequested = false;
        }

        auto acq = swapchain->acquireNextImage();
        if (!acq) {
            if (acq.status().code == StatusCode::SwapchainOutOfDate) {
                state.resizePending = true;
                continue;
            }
            if (acq.status().code == StatusCode::DeviceLost) {
                break;
            }
            continue;
        }
        const auto& img = acq.value();
        cyveyl::debug::ApplicationTraceFrame traceFrame(frame);

        // The eye sits orbitDist behind the target along the viewing direction, raised by 60 cm.
        const f64 cosPitch = cyskalyr::cos(state.pitch);
        const f64 ex = state.targetPos.x - cosPitch * cyskalyr::cos(state.yaw) * state.orbitDist;
        const f64 ey = state.targetPos.y - cosPitch * cyskalyr::sin(state.yaw) * state.orbitDist;
        const f64 ez = state.targetPos.z - cyskalyr::sin(state.pitch) * state.orbitDist + 60.0;
        cam.setPerspective(1.04719755f, swapchain->extent().width, swapchain->extent().height, 10.0f);
        cam.lookAt({ex, ey, ez}, state.targetPos);

        state.settings.enablePick = state.pickPending;
        state.settings.pickPixelX = state.pickX;
        state.settings.pickPixelY = state.pickY;

        renderer::RenderTargetDesc rt{};
        rt.colorTarget = img.texture;
        rt.extent = swapchain->extent();
        rt.format = swapchain->format();
        rt.initialLayout = rhi::TextureLayout::Undefined;
        rt.finalLayout = rhi::TextureLayout::PresentSrc;
        prepareOutput(rt.extent.width, rt.extent.height);
        Status renderSt = renderer.renderFrame(scene, cam, rt, state.settings);
        if (renderSt.code == StatusCode::DeviceLost) {
            break;
        }

        if (state.pickPending) {
            state.pickPending = false;
            const auto& pk = renderer.lastPickResult();
            if (pk.hit) {
                std::printf("[CyveylSandbox] Pick (%u,%u): HIT inst=%u mesh=%u meshlet=%u tri=%u "
                            "mat=%u world=(%.1f, %.1f, %.1f) cm depth=%.1f cm\n",
                            state.pickX, state.pickY, pk.instanceIndex, pk.meshIndex,
                            pk.meshletIndex, pk.triangleIndex, pk.materialIndex, pk.worldPos.x,
                            pk.worldPos.y, pk.worldPos.z, pk.linearDepth);
            } else {
                std::printf("[CyveylSandbox] Pick (%u,%u): SKY/MISS\n", state.pickX, state.pickY);
            }
        }

        if (state.captureRequested) {
            state.captureRequested = false;
            const auto bmpPath =
                std::filesystem::current_path() /
                ("cyveyl_capture_" + std::to_string(frame) + ".bmp");
            if (renderer
                    .captureLdrTextureToFile(img.texture, swapchain->extent(),
                                             rhi::TextureLayout::PresentSrc, bmpPath,
                                             rhi::TextureLayout::PresentSrc)
                    .isOk()) {
                std::printf("[CyveylSandbox] Captured LDR screenshot -> %s\n",
                            pathToUtf8(bmpPath).c_str());
            }
            if (state.settings.mode == renderer::RenderMode::PathTraceOffline) {
                const auto hdrPath =
                    std::filesystem::current_path() /
                    ("cyveyl_capture_" + std::to_string(frame) + ".hdr");
                if (renderer.capturePathTraceHdrToFile(hdrPath).isOk()) {
                    std::printf("[CyveylSandbox] Captured linear HDR -> %s\n",
                                pathToUtf8(hdrPath).c_str());
                }
            }
        }

        Status presSt = swapchain->present(img.imageIndex);
        if (presSt.code == StatusCode::SwapchainOutOfDate || img.suboptimal) {
            state.resizePending = true;
        } else if (presSt.code == StatusCode::DeviceLost) {
            break;
        }
        ++frame;
    }

    (void)device->waitIdle();
    swapchain.reset();
    DestroyWindow(hwnd);
#endif

    renderer.setUpscalerHook(nullptr);
    gameUpscaler.shutdown();
    renderer.shutdown();
    texMgr.shutdown();
    scene.clear();
    shaderSys.clear();
    (void)device->waitIdle();
    return 0;
}
