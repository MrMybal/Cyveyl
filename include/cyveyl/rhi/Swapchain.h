#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Resources.h"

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
    Extent2D extent{1280u, 720u};
    Format preferredFormat = Format::BGRA8_SRGB;
    bool vsync = true;
    u32 preferredImageCount = 3u;
    std::string debugName = "CyveylSwapchain";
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

    [[nodiscard]] virtual Result<AcquiredImage> acquireNextImage(u64 timeoutNs = ~0ull) = 0;
    [[nodiscard]] virtual Status present(u32 imageIndex) = 0;
    [[nodiscard]] virtual Status resize(Extent2D newExtent) = 0;
};

} // namespace cyveyl::rhi
