#pragma once

#include "cyveyl/rhi/Swapchain.h"
#include "rhi/vulkan/VulkanDevice.h"

#include <vector>

namespace cyveyl::rhi::vk {

class VulkanSwapchain final : public Swapchain {
public:
    explicit VulkanSwapchain(VulkanDevice& device);
    ~VulkanSwapchain() override;

    [[nodiscard]] Status initialize(const SwapchainDesc& desc);
    void shutdown();

    [[nodiscard]] Extent2D extent() const noexcept override {
        return extent_;
    }
    [[nodiscard]] Format format() const noexcept override {
        return format_;
    }
    [[nodiscard]] u32 imageCount() const noexcept override {
        return static_cast<u32>(imageTextures_.size());
    }
    [[nodiscard]] TextureHandle imageTexture(u32 index) const noexcept override {
        if (index >= imageTextures_.size()) {
            return TextureHandle{};
        }
        return imageTextures_[index];
    }

    [[nodiscard]] Result<AcquiredImage> acquireNextImage(u64 timeoutNs = ~0ull) override;
    [[nodiscard]] Status present(u32 imageIndex) override;
    [[nodiscard]] Status resize(Extent2D newExtent) override;

private:
    [[nodiscard]] Status createSurface(const NativeWindowHandle& window);
    [[nodiscard]] Status createSwapchainResources(Extent2D targetExtent);
    void destroySwapchainResources();

    VulkanDevice& device_;
    SwapchainDesc desc_{};
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat vkFormat_ = VK_FORMAT_B8G8R8A8_SRGB;
    Format format_ = Format::BGRA8_SRGB;
    Extent2D extent_{};
    std::vector<TextureHandle> imageTextures_;
    VkFence acquireFence_ = VK_NULL_HANDLE;
};

} // namespace cyveyl::rhi::vk
