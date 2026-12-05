// B7 (Cyngine neural rendering, CyNFI frame generation): what frame interpolation needs from
// Cyveyl.
//   1. FrameDataMask::FinalWithoutUi: the final image before RenderStage::UiOverlay, and the
//      previous frame's, readable at UiOverlay. A test extension draws a "UI" marker on the target
//      at UiOverlay and reads both images back:
//        - the target is the same with and without the bit (texel exact, FXAA on and off);
//        - finalWithoutUi is the frame without the marker;
//        - prevFinalWithoutUi is invalid on the first frame, after resetTemporalHistory() and
//          after the bit was off, and equals the previous frame's image otherwise.
//   2. Swapchain pacing (when a surface can be made: a Win32 window, VK_EXT_headless_surface
//      elsewhere): VK_KHR_present_id / VK_KHR_present_wait asked through hostDeviceRequest, two
//      acquire / present per rendered frame (the second image is a "generated" frame cleared by
//      the host), increasing present ids, waitForPresent with a timeout, presentState().

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <vulkan/vulkan_core.h>

#include "TestSupport.h"
#include "cyveyl/Cyveyl.h"
#include "cyveyl/interop/VulkanInterop.h"

#include <cyprisme/cook/Cooker.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] FrameInterpolationRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

using namespace cyveyl;

constexpr u32 kW = 96u;
constexpr u32 kH = 64u;
// The "UI" marker drawn at UiOverlay
constexpr u32 kUiX = 8u;
constexpr u32 kUiY = 8u;
constexpr u32 kUiSize = 16u;

bool inUi(u32 x, u32 y) {
    return x >= kUiX && x < kUiX + kUiSize && y >= kUiY && y < kUiY + kUiSize;
}

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float phi = static_cast<float>(i) / static_cast<float>(stacks) * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            const float sx = -cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float sy = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float sz = cyskalyr::cos(phi);
            m.positions.push_back({sx * radius, sy * radius, sz * radius});
            m.normals.push_back({sx, sy, sz});
            m.uv0.push_back({u, static_cast<float>(i) / static_cast<float>(stacks)});
        }
    }
    const int ring = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            const cyprisme::u32 a = static_cast<cyprisme::u32>(i * ring + j);
            const cyprisme::u32 b = static_cast<cyprisme::u32>((i + 1) * ring + j);
            const cyprisme::u32 c = static_cast<cyprisme::u32>((i + 1) * ring + j + 1);
            const cyprisme::u32 d = static_cast<cyprisme::u32>(i * ring + j + 1);
            for (cyprisme::u32 v : {a, b, c, a, c, d}) {
                m.indices.push_back(v);
            }
        }
    }
    m.materials.push_back({"SphereMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

void transition(rhi::CommandList& cmd, rhi::TextureHandle tex, rhi::TextureLayout from,
                rhi::TextureLayout to) {
    rhi::BarrierBatch b{};
    rhi::TextureBarrierDesc tb{};
    tb.texture = tex;
    tb.srcStage = rhi::PipelineStage::AllCommands;
    tb.srcAccess = rhi::AccessFlags::TransferWrite;
    tb.dstStage = rhi::PipelineStage::AllCommands;
    tb.dstAccess = rhi::AccessFlags::TransferRead | rhi::AccessFlags::TransferWrite;
    tb.oldLayout = from;
    tb.newLayout = to;
    b.textureBarriers.push_back(tb);
    cmd.pipelineBarrier(b);
}

rhi::BufferHandle makeReadback(rhi::Device& device, u64 size) {
    rhi::BufferDesc bd{};
    bd.size = size;
    bd.usage = rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc;
    bd.memory = rhi::MemoryUsage::GpuToCpu;
    bd.registerBindless = false;
    return device.createBuffer(bd).takeValue();
}

// Draws the "UI" at UiOverlay (a magenta square copied onto the target) and reads back
// finalWithoutUi / prevFinalWithoutUi.
class UiOverlayProbe final : public renderer::IRenderExtension {
  public:
    explicit UiOverlayProbe(rhi::Device& device) : device_(device) {
        const u64 imageBytes = u64(kW) * kH * 4ull;
        cur_ = makeReadback(device, imageBytes);
        prev_ = makeReadback(device, imageBytes);
        rhi::BufferDesc md{};
        md.size = u64(kUiSize) * kUiSize * 4ull;
        md.usage = rhi::BufferUsage::TransferSrc;
        md.memory = rhi::MemoryUsage::CpuToGpu;
        md.registerBindless = false;
        marker_ = device.createBuffer(md).takeValue();
        u8* px = static_cast<u8*>(device.bufferInfo(marker_).value().mappedData);
        for (u32 i = 0u; i < kUiSize * kUiSize; ++i) {
            px[i * 4u + 0u] = 255u;
            px[i * 4u + 1u] = 0u;
            px[i * 4u + 2u] = 255u;
            px[i * 4u + 3u] = 255u;
        }
    }
    void release() {
        device_.destroyBuffer(cur_);
        device_.destroyBuffer(prev_);
        device_.destroyBuffer(marker_);
    }

    bool drawUi = true;
    bool sawCur = false;
    bool sawPrev = false;

    const u8* cur() const {
        return static_cast<const u8*>(device_.bufferInfo(cur_).value().mappedData);
    }
    const u8* prev() const {
        return static_cast<const u8*>(device_.bufferInfo(prev_).value().mappedData);
    }

    [[nodiscard]] std::string_view getName() const noexcept override {
        return "UiOverlayProbe";
    }
    [[nodiscard]] renderer::RenderStageMask getSupportedStages() const noexcept override {
        return renderer::RenderStageMask::UiOverlay;
    }
    [[nodiscard]] Status recordPasses(renderer::RenderStage stage, graph::RenderGraph& rg,
                                      const renderer::FrameBlackboard& bb) override {
        if (stage != renderer::RenderStage::UiOverlay) {
            return Status::ok();
        }
        sawCur = bb.frameData.finalWithoutUi.valid();
        sawPrev = bb.frameData.prevFinalWithoutUi.valid();
        rhi::BufferDesc rd{};
        rd.size = u64(kW) * kH * 4ull;
        rd.usage = rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc;
        auto readBack = [&](graph::RgTextureHandle tex, rhi::BufferHandle buf, const char* name) {
            const auto rgBuf = rg.importBuffer(name, buf, rd);
            rg.addPass(
                name, rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readTransferTexture(tex);
                    b.writeBuffer(rgBuf, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlags::TransferWrite);
                    b.setSideEffect();
                },
                [tex, rgBuf](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    rhi::BufferTextureCopyRegion reg{};
                    reg.textureExtent = {kW, kH, 1u};
                    cmd.copyTextureToBuffer(ctx.texture(tex), rhi::TextureLayout::TransferSrc,
                                            ctx.buffer(rgBuf), reg);
                });
        };
        if (sawCur) {
            readBack(bb.frameData.finalWithoutUi, cur_, "ProbeReadFinalWithoutUi");
        }
        if (sawPrev) {
            readBack(bb.frameData.prevFinalWithoutUi, prev_, "ProbeReadPrevFinalWithoutUi");
        }
        if (drawUi) {
            const auto target = bb.ldrOutputTarget;
            rhi::BufferDesc md{};
            md.size = u64(kUiSize) * kUiSize * 4ull;
            md.usage = rhi::BufferUsage::TransferSrc;
            const auto rgMarker = rg.importBuffer("ProbeUiMarker", marker_, md);
            rg.addPass(
                "ProbeDrawUi", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgMarker, rhi::PipelineStage::Transfer,
                                 rhi::AccessFlags::TransferRead);
                    b.writeTransferTexture(target);
                    b.setSideEffect();
                },
                [target, rgMarker](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    rhi::BufferTextureCopyRegion reg{};
                    reg.textureOffset = {static_cast<i32>(kUiX), static_cast<i32>(kUiY), 0};
                    reg.textureExtent = {kUiSize, kUiSize, 1u};
                    cmd.copyBufferToTexture(ctx.buffer(rgMarker), ctx.texture(target),
                                            rhi::TextureLayout::TransferDst, reg);
                });
        }
        return Status::ok();
    }

  private:
    rhi::Device& device_;
    rhi::BufferHandle cur_{};
    rhi::BufferHandle prev_{};
    rhi::BufferHandle marker_{};
};

using Image = std::vector<u8>;

// Number of texels (RGB) that differ, inside or outside the UI square
struct Diff {
    u32 inside = 0u;
    u32 outside = 0u;
};
Diff compare(const u8* a, const u8* b) {
    Diff d{};
    for (u32 y = 0u; y < kH; ++y) {
        for (u32 x = 0u; x < kW; ++x) {
            const u32 i = (y * kW + x) * 4u;
            if (a[i] != b[i] || a[i + 1u] != b[i + 1u] || a[i + 2u] != b[i + 2u]) {
                ++(inUi(x, y) ? d.inside : d.outside);
            }
        }
    }
    return d;
}

bool uiIsMagenta(const u8* img) {
    for (u32 y = kUiY; y < kUiY + kUiSize; ++y) {
        for (u32 x = kUiX; x < kUiX + kUiSize; ++x) {
            const u32 i = (y * kW + x) * 4u;
            if (img[i] != 255u || img[i + 1u] != 0u || img[i + 2u] != 255u) {
                return false;
            }
        }
    }
    return true;
}

// ---- 2. Swapchain pacing -------------------------------------------------------------------

#if defined(_WIN32)
struct TestWindow {
    HWND hwnd = nullptr;
    HINSTANCE instance = nullptr;
    bool create() {
        instance = GetModuleHandleW(nullptr);
        WNDCLASSW wc{};
        wc.lpfnWndProc = DefWindowProcW;
        wc.hInstance = instance;
        wc.lpszClassName = L"CyveylFrameInterpolationTest";
        RegisterClassW(&wc);
        hwnd = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, wc.lpszClassName,
                               L"Cyveyl frame interpolation test", WS_POPUP, 0, 0, 160, 120,
                               nullptr, nullptr, instance, nullptr);
        if (hwnd == nullptr) {
            return false;
        }
        ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        pump();
        return true;
    }
    void pump() {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0u, 0u, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    void destroy() {
        if (hwnd != nullptr) {
            DestroyWindow(hwnd);
            pump();
            hwnd = nullptr;
        }
    }
};
#endif

void swapchainPacing() {
    VkPhysicalDevicePresentWaitFeaturesKHR waitFeat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR};
    waitFeat.presentWait = VK_TRUE;
    VkPhysicalDevicePresentIdFeaturesKHR idFeat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
    idFeat.presentId = VK_TRUE;
    idFeat.pNext = &waitFeat;

    rhi::DeviceDesc dd{};
    dd.applicationName = "CyveylFrameInterpolationSwapchain";
    dd.headless = false;
#if !defined(_WIN32) && !defined(__ANDROID__)
    dd.instanceExtensions = {VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
#endif
    cyveyl::test::applyValidationPolicy(dd);
    dd.hostDeviceRequest = [&](const rhi::HostDeviceQuery&) {
        rhi::HostDeviceRequest req{};
        req.extensions = {VK_KHR_PRESENT_ID_EXTENSION_NAME, VK_KHR_PRESENT_WAIT_EXTENSION_NAME};
        req.featureChain = &idFeat;
        return req;
    };
    auto devRes = rhi::createVulkanDevice(dd);
    if (!devRes) {
        std::printf("[SKIP] swapchain part: no presenting device (%s)\n",
                    devRes.status().message.c_str());
        return;
    }
    auto device = devRes.takeValue();
    const rhi::DeviceCapabilities caps = device->capabilities();
    std::printf("[INFO] present_id %s, present_wait %s\n", caps.hasPresentId ? "on" : "off",
                caps.hasPresentWait ? "on" : "off");
    CYVEYL_CHECK(caps.hasPresentId || !caps.hasPresentWait);

    rhi::SwapchainDesc sd{};
    sd.extent = {160u, 120u};
    sd.vsync = true;
    sd.preferredFormat = rhi::Format::BGRA8_UNORM;
#if defined(_WIN32)
    TestWindow window;
    if (!window.create()) {
        std::printf("[SKIP] swapchain part: no window\n");
        return;
    }
    sd.window.platform = rhi::NativeWindowPlatform::Win32;
    sd.window.handle = window.hwnd;
    sd.window.connection = window.instance;
#else
    const interop::VulkanDeviceInfo info = interop::vulkanDeviceInfo(*device);
    sd.createSurface = [&](void* instance) -> u64 {
        auto create = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(info.getInstanceProcAddr(
            static_cast<VkInstance>(instance), "vkCreateHeadlessSurfaceEXT"));
        if (create == nullptr) {
            return 0u;
        }
        VkHeadlessSurfaceCreateInfoEXT ci{VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        if (create(static_cast<VkInstance>(instance), &ci, nullptr, &surface) != VK_SUCCESS) {
            return 0u;
        }
        return reinterpret_cast<u64>(surface);
    };
#endif
    auto scRes = device->createSwapchain(sd);
    if (!scRes) {
        std::printf("[SKIP] swapchain part: %s\n", scRes.status().message.c_str());
#if defined(_WIN32)
        window.destroy();
#endif
        return;
    }
    auto swapchain = scRes.takeValue();
    rhi::SwapchainPresentState st0 = swapchain->presentState();
    CYVEYL_CHECK(st0.presentMode == rhi::PresentMode::Fifo);
    CYVEYL_CHECK(st0.imageCount >= st0.minImageCount && st0.minImageCount >= 1u);
    CYVEYL_CHECK(st0.presentIdEnabled == caps.hasPresentId);
    CYVEYL_CHECK(st0.presentWaitEnabled == caps.hasPresentWait);
    CYVEYL_CHECK(st0.lastPresentId == 0u && st0.presentsInFlight() == 0u);

    // One rendered frame = two presentations: the rendered image, then a generated one.
    auto presentCleared = [&](float r, float g, float b) -> u64 {
        auto acq = swapchain->acquireNextImage(2'000'000'000ull);
        CYVEYL_CHECK(acq.hasValue());
        if (!acq) {
            return 0u;
        }
        const rhi::TextureHandle img = acq.value().texture;
        auto cmd = device->beginCommandList(rhi::QueueType::Graphics).takeValue();
        transition(*cmd, img, rhi::TextureLayout::Undefined, rhi::TextureLayout::TransferDst);
        rhi::ClearColorValue c{};
        c.rgba = {r, g, b, 1.0f};
        cmd->clearColorTexture(img, rhi::TextureLayout::TransferDst, c);
        transition(*cmd, img, rhi::TextureLayout::TransferDst, rhi::TextureLayout::PresentSrc);
        CYVEYL_CHECK(device->submit(std::move(cmd)).hasValue());
        auto id = swapchain->presentWithId(acq.value().imageIndex);
        CYVEYL_CHECK(id.hasValue());
        return id ? id.value() : 0u;
    };
    u64 lastId = 0u;
    bool idsOk = true;
    constexpr u32 kFrames = 6u;
    for (u32 f = 0u; f < kFrames; ++f) {
        const u64 rendered = presentCleared(0.8f, 0.2f, 0.1f);
        const u64 generated = presentCleared(0.1f, 0.2f, 0.8f);
        if (caps.hasPresentId) {
            idsOk = idsOk && rendered == lastId + 1u && generated == rendered + 1u;
            lastId = generated;
        } else {
            idsOk = idsOk && rendered == 0u && generated == 0u;
        }
#if defined(_WIN32)
        window.pump();
#endif
    }
    CYVEYL_CHECK(idsOk);
    const rhi::SwapchainPresentState st1 = swapchain->presentState();
    CYVEYL_CHECK(st1.lastPresentId == lastId);
    if (caps.hasPresentId) {
        CYVEYL_CHECK(lastId == 2u * kFrames);
    }

    if (caps.hasPresentWait) {
        // An id not presented yet, and 0, are refused
        CYVEYL_CHECK(swapchain->waitForPresent(lastId + 1u, 1'000'000ull).code ==
                     StatusCode::InvalidArgument);
        CYVEYL_CHECK(swapchain->waitForPresent(0u, 1'000'000ull).code ==
                     StatusCode::InvalidArgument);
        // The first presentation is long shown (or the surface never shows: then a timeout)
        const Status w = swapchain->waitForPresent(lastId, 2'000'000'000ull);
        std::printf("[INFO] waitForPresent(%llu): %s\n", static_cast<unsigned long long>(lastId),
                    w.isOk() ? "shown" : w.message.c_str());
        CYVEYL_CHECK(w.isOk() || w.code == StatusCode::Timeout);
        const rhi::SwapchainPresentState st2 = swapchain->presentState();
        if (w.isOk()) {
            CYVEYL_CHECK(st2.lastCompletedPresentId == lastId && st2.presentsInFlight() == 0u);
            // Already known shown: no wait
            CYVEYL_CHECK(swapchain->waitForPresent(1u, 0u).isOk());
        } else {
            CYVEYL_CHECK(st2.lastCompletedPresentId < lastId);
        }
    } else {
        CYVEYL_CHECK(swapchain->waitForPresent(1u, 0u).code == StatusCode::UnsupportedFeature);
    }

    CYVEYL_CHECK(device->waitIdle().isOk());
    swapchain.reset();
#if defined(_WIN32)
    window.destroy();
#endif
    const u64 valErr = device->validationErrorCount();
    const u64 valWarn = device->validationWarningCount();
    std::printf("[INFO] swapchain device validation: errors=%llu warnings=%llu\n",
                static_cast<unsigned long long>(valErr), static_cast<unsigned long long>(valWarn));
    CYVEYL_CHECK(valErr == 0ull);
    CYVEYL_CHECK(valWarn == 0ull);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylFrameInterpolationRegression";
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes)
        return 1;
    auto device = devRes.takeValue();

    // Everything that holds the device lives in this scope, so it is destroyed before the
    // validation summary and device.reset().
    {
        shader::ShaderSystem shaderSys(device.get());
        const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
        shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
        shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
        shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));
        renderer::Renderer renderer;
        renderer::RendererDesc rDesc{};
        rDesc.shaderSourceRoot = srcRoot / "shaders";
        rDesc.precompiledSpvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
        CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());

        cyprisme::CookSettings cookCfg{};
        cookCfg.buildClusterDag = true;
        cookCfg.buildRtMetadata = true;
        auto ball = cyprisme::cookMesh(makeSphere(120.0f, 16, 24), cookCfg).takeValue().asset;
        scene::GpuScene gpuScene(*device);
        auto mBall = gpuScene.uploadAsset(ball, "Ball").takeValue();
        const u32 mat = gpuScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.2f, 0.7f, 0.3f).roughness(0.6f).build());
        (void)gpuScene.addInstance({mBall, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, mat});
        (void)gpuScene.addInstance({mBall, {150.0, -180.0, 60.0}, {}, {0.5, 0.5, 0.5}, mat});
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-1.0f, 0.3f, -0.4f};
        sun.intensity = 2.0f;
        gpuScene.addLight(sun);
        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-500.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

        rhi::TextureDesc outDesc{};
        outDesc.extent = {kW, kH, 1u};
        outDesc.format = rhi::Format::RGBA8_UNORM;
        outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc |
                        rhi::TextureUsage::TransferDst;
        auto outTex = device->createTexture(outDesc).takeValue();
        renderer::RenderTargetDesc rt{};
        rt.colorTarget = outTex;
        rt.extent = {kW, kH};
        rt.format = rhi::Format::RGBA8_UNORM;
        rt.finalLayout = rhi::TextureLayout::TransferSrc;
        auto outBuf = makeReadback(*device, u64(kW) * kH * 4ull);

        renderer::RenderSettings settings{};
        settings.mode = renderer::RenderMode::RasterPure;
        settings.enableAutoExposure = false;
        settings.enableBloom = false;
        settings.enableGtao = false;
        settings.enableTaa = false;
        settings.framesInFlight = 1u;

        UiOverlayProbe probe(*device);
        CYVEYL_CHECK(renderer.registerExtension(&probe).isOk());

        auto render = [&]() -> Image {
            std::memset(const_cast<u8*>(probe.cur()), 0, kW * kH * 4u);
            std::memset(const_cast<u8*>(probe.prev()), 0, kW * kH * 4u);
            CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, settings).isOk());
            CYVEYL_CHECK(device->waitIdle().isOk());
            auto cmd = device->beginCommandList(rhi::QueueType::Graphics).takeValue();
            rhi::BufferTextureCopyRegion reg{};
            reg.textureExtent = {kW, kH, 1u};
            cmd->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, outBuf, reg);
            CYVEYL_CHECK(device->submitAndWait(std::move(cmd)).isOk());
            const u8* px = static_cast<const u8*>(device->bufferInfo(outBuf).value().mappedData);
            return Image(px, px + kW * kH * 4u);
        };
        const renderer::FrameDataMask kBit = renderer::FrameDataMask::FinalWithoutUi;

        for (const bool fxaa : {false, true}) {
            settings.enableFxaa = fxaa;
            settings.frameData = renderer::FrameDataMask::None;
            std::printf("[INFO] FXAA %s\n", fxaa ? "on" : "off");

            // References without the bit: without and with the UI
            probe.drawUi = false;
            const Image ref = render();
            CYVEYL_CHECK(!probe.sawCur && !probe.sawPrev);
            probe.drawUi = true;
            const Image refUi = render();
            CYVEYL_CHECK(!probe.sawCur && !probe.sawPrev);
            const Diff uiDiff = compare(ref.data(), refUi.data());
            CYVEYL_CHECK(uiDiff.outside == 0u && uiDiff.inside > 0u);
            CYVEYL_CHECK(uiIsMagenta(refUi.data()));
            // Something rendered (not a blank image)
            u32 lit = 0u;
            for (u32 i = 0u; i < kW * kH; ++i) {
                lit += (u32{ref[i * 4u]} + ref[i * 4u + 1u] + ref[i * 4u + 2u]) > 30u ? 1u : 0u;
            }
            CYVEYL_CHECK(lit > (kW * kH) / 10u);

            // With the bit: same target, finalWithoutUi = the frame without UI, prev from frame 2
            // on
            settings.frameData = kBit;
            for (u32 f = 0u; f < 3u; ++f) {
                const Image out = render();
                const Diff dOut = compare(out.data(), refUi.data());
                CYVEYL_CHECK(dOut.inside == 0u && dOut.outside == 0u);
                CYVEYL_CHECK(probe.sawCur);
                if (probe.sawCur) {
                    const Diff dCur = compare(probe.cur(), ref.data());
                    if (dCur.inside != 0u || dCur.outside != 0u) {
                        std::printf(
                            "[INFO] frame %u finalWithoutUi differs: %u inside, %u outside\n", f,
                            dCur.inside, dCur.outside);
                    }
                    CYVEYL_CHECK(dCur.inside == 0u && dCur.outside == 0u);
                }
                CYVEYL_CHECK(probe.sawPrev == (f > 0u));
                if (probe.sawPrev) {
                    const Diff dPrev = compare(probe.prev(), ref.data());
                    CYVEYL_CHECK(dPrev.inside == 0u && dPrev.outside == 0u);
                }
            }
            // resetTemporalHistory(): no previous image for one frame
            renderer.resetTemporalHistory();
            (void)render();
            CYVEYL_CHECK(probe.sawCur && !probe.sawPrev);
            (void)render();
            CYVEYL_CHECK(probe.sawCur && probe.sawPrev);
            // The bit off then on again: the previous image is gone
            settings.frameData = renderer::FrameDataMask::None;
            const Image off = render();
            CYVEYL_CHECK(!probe.sawCur && !probe.sawPrev);
            CYVEYL_CHECK(compare(off.data(), refUi.data()).outside == 0u);
            settings.frameData = kBit;
            (void)render();
            CYVEYL_CHECK(probe.sawCur && !probe.sawPrev);
            settings.frameData = kBit | renderer::FrameDataMask::Guides;
            const Image withGuides = render();
            CYVEYL_CHECK(probe.sawCur && probe.sawPrev);
            CYVEYL_CHECK(compare(withGuides.data(), refUi.data()).outside == 0u);
        }
        // Debug views never produce it
        settings.frameData = kBit;
        settings.enableFxaa = false;
        settings.debugView = debug::DebugViewMode::MeshletId;
        (void)render();
        CYVEYL_CHECK(!probe.sawCur && !probe.sawPrev);
        settings.debugView = debug::DebugViewMode::None;

        CYVEYL_CHECK(device->waitIdle().isOk());
        // The renderer keeps raw-pointer extensions registered across shutdown(): unregister the
        // probe before it goes out of scope (the Renderer's destructor would call it).
        (void)renderer.unregisterExtension(&probe);
        renderer.shutdown();
        probe.release();
        device->destroyBuffer(outBuf);
        device->destroyTexture(outTex);
    }
    CYVEYL_CHECK(device->waitIdle().isOk());
    const u64 valErr = device->validationErrorCount();
    const u64 valWarn = device->validationWarningCount();
    std::printf("[INFO] Vulkan Validation summary: enabled=%d errors=%llu warnings=%llu\n",
                static_cast<int>(device->validationEnabled()),
                static_cast<unsigned long long>(valErr), static_cast<unsigned long long>(valWarn));
    CYVEYL_CHECK(valErr == 0ull);
    CYVEYL_CHECK(valWarn == 0ull);
    device.reset();

    swapchainPacing();

    if (gFailures != 0) {
        std::printf("[FAIL] FrameInterpolationRegression: %d check(s) failed\n", gFailures);
        return 1;
    }
    std::printf("[PASS] FrameInterpolationRegression\n");
    return 0;
}
