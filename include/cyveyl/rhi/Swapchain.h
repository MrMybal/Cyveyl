#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Resources.h"

#include <functional>

namespace cyveyl::rhi {

enum class NativeWindowPlatform : u8 {
    None = 0,
    Win32,
    Xlib,
    Wayland,
    Android,
};

struct NativeWindowHandle {
    NativeWindowPlatform platform = NativeWindowPlatform::None;
    void* handle = nullptr;     // HWND, Window*, wl_surface*, ANativeWindow*
    void* connection = nullptr; // HINSTANCE, Display*, wl_display*
};

struct SwapchainDesc {
    NativeWindowHandle window{};
    // Cyngine: when set, the host creates the surface and `window` is not used. It receives the
    // VkInstance and returns the VkSurfaceKHR as a 64-bit value, 0 on failure. The swapchain
    // owns the surface from then on and destroys it with vkDestroySurfaceKHR, with the device's
    // allocation callbacks (interop::VulkanDeviceInfo::allocationCallbacks: create it with them).
    std::function<u64(void* vulkanInstance)> createSurface;
    Extent2D extent{1280u, 720u};
    Format preferredFormat = Format::BGRA8_SRGB;
    bool vsync = true;
    u32 preferredImageCount = 3u;
    std::string debugName = "CyveylSwapchain";
};

enum class PresentMode : u8 {
    Fifo = 0,
    FifoRelaxed,
    Mailbox,
    Immediate,
};

// What the host reads to pace its presentations (Cyngine frame generation, CyNFI).
struct SwapchainPresentState {
    PresentMode presentMode = PresentMode::Fifo;
    u32 imageCount = 0u;
    u32 minImageCount = 0u;        // the surface's minimum (images the engine may hold)
    bool presentIdEnabled = false;   // DeviceCapabilities::hasPresentId
    bool presentWaitEnabled = false; // DeviceCapabilities::hasPresentWait
    u64 lastPresentId = 0u;          // id of the last presentation (0 = none / no present_id)
    u64 lastCompletedPresentId = 0u; // highest id waitForPresent() saw shown
    // Presentations issued and not yet known shown: lastPresentId - lastCompletedPresentId.
    [[nodiscard]] u64 presentsInFlight() const noexcept {
        return lastPresentId - lastCompletedPresentId;
    }
};

struct AcquiredImage {
    u32 imageIndex = 0u;
    TextureHandle texture{};
    bool suboptimal = false;
};

class Swapchain {
public:
    virtual ~Swapchain() = default;

    [[nodiscard]] virtual Extent2D extent() const noexcept = 0;
    [[nodiscard]] virtual Format format() const noexcept = 0;
    [[nodiscard]] virtual u32 imageCount() const noexcept = 0;
    [[nodiscard]] virtual TextureHandle imageTexture(u32 index) const noexcept = 0;
    [[nodiscard]] virtual bool needsResize() const noexcept = 0;
    [[nodiscard]] virtual u32 recreationCount() const noexcept = 0;
    // True once the window's surface is gone (VK_ERROR_SURFACE_LOST_KHR, e.g. an Android
    // onPause/onResume): acquire, present and resize() then fail with SwapchainOutOfDate, and
    // only a new swapchain on the new surface presents again. resize() may be the one to find it.
    [[nodiscard]] virtual bool surfaceLost() const noexcept {
        return false;
    }

    // Any number of images may be acquired and presented per rendered frame: an image Cyveyl did
    // not render (a generated frame copied into it by the host, with Cyveyl's command lists or
    // its own on the graphics queue) is presented like any other. Neither call waits on the CPU
    // for the GPU or for the display.
    [[nodiscard]] virtual Result<AcquiredImage> acquireNextImage(u64 timeoutNs = ~0ull) = 0;
    [[nodiscard]] virtual Status present(u32 imageIndex) = 0;
    // present() returning the presentation's id (VK_KHR_present_id: > 0 and increasing for this
    // swapchain), 0 when the device has no present_id.
    [[nodiscard]] virtual Result<u64> presentWithId(u32 imageIndex) = 0;
    // VK_KHR_present_wait: waits until presentation `presentId` (or a later one) is shown, at most
    // timeoutNs. For the host's pacing: Cyveyl never calls it. StatusCode::Timeout when the time
    // ran out, UnsupportedFeature without present_wait.
    [[nodiscard]] virtual Status waitForPresent(u64 presentId, u64 timeoutNs) = 0;
    [[nodiscard]] virtual SwapchainPresentState presentState() const noexcept = 0;
    [[nodiscard]] virtual Status resize(Extent2D newExtent) = 0;
};

} // namespace cyveyl::rhi
