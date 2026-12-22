#pragma once

// A surface for the tests that present: a small window on Windows, a headless surface
// (VK_EXT_headless_surface) elsewhere. The device needs headless = false and
// TestWindow::extensions(). A test that uses volk includes <volk.h> first.

#include "cyveyl/interop/VulkanInterop.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Swapchain.h"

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

namespace cyveyl::test {

class TestWindow {
  public:
    TestWindow() = default;
    TestWindow(const TestWindow&) = delete;
    TestWindow& operator=(const TestWindow&) = delete;
    ~TestWindow() {
        destroy();
    }

    [[nodiscard]] static std::vector<std::string> extensions() {
#if defined(_WIN32) || defined(__ANDROID__)
        return {};
#else
        return {VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
#endif
    }

    // False: no window here, the test skips.
    [[nodiscard]] bool create([[maybe_unused]] u32 width, [[maybe_unused]] u32 height) {
#if defined(_WIN32)
        HINSTANCE instance = GetModuleHandleW(nullptr);
        WNDCLASSW wc{};
        wc.lpfnWndProc = DefWindowProcW;
        wc.hInstance = instance;
        wc.lpszClassName = L"CyveylTestWindow";
        RegisterClassW(&wc);
        hwnd_ = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, wc.lpszClassName,
                                L"Cyveyl test", WS_POPUP, 0, 0, static_cast<int>(width),
                                static_cast<int>(height), nullptr, nullptr, instance, nullptr);
        if (hwnd_ == nullptr) {
            return false;
        }
        ShowWindow(hwnd_, SW_SHOWNOACTIVATE);
        pump();
#endif
        return true;
    }
    void pump() {
#if defined(_WIN32)
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0u, 0u, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
#endif
    }
    void resize([[maybe_unused]] u32 width, [[maybe_unused]] u32 height) {
#if defined(_WIN32)
        SetWindowPos(hwnd_, nullptr, 0, 0, static_cast<int>(width), static_cast<int>(height),
                     SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
        pump();
#endif
    }
    void destroy() {
#if defined(_WIN32)
        if (hwnd_ != nullptr) {
            DestroyWindow(hwnd_);
            pump();
            hwnd_ = nullptr;
        }
#endif
    }

    // The surface part of a swapchain description. `device` outlives the swapchain creation.
    void describe([[maybe_unused]] const rhi::Device& device, rhi::SwapchainDesc& desc) const {
#if defined(_WIN32)
        desc.window.platform = rhi::NativeWindowPlatform::Win32;
        desc.window.handle = hwnd_;
        desc.window.connection = GetModuleHandleW(nullptr);
#else
        const interop::VulkanDeviceInfo info = interop::vulkanDeviceInfo(device);
        desc.createSurface = [info](void* instance) -> u64 {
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
    }

  private:
#if defined(_WIN32)
    HWND hwnd_ = nullptr;
#endif
};

} // namespace cyveyl::test
