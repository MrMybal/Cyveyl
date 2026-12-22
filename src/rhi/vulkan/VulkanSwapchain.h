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
    [[nodiscard]] bool needsResize() const noexcept override {
        return needsResize_;
    }
    [[nodiscard]] u32 recreationCount() const noexcept override {
        return recreationCount_;
    }
    [[nodiscard]] bool surfaceLost() const noexcept override {
        return surfaceLost_;
    }

    [[nodiscard]] Result<AcquiredImage> acquireNextImage(u64 timeoutNs = ~0ull) override;
    [[nodiscard]] Status present(u32 imageIndex) override;
    [[nodiscard]] Result<u64> presentWithId(u32 imageIndex) override;
    [[nodiscard]] Status waitForPresent(u64 presentId, u64 timeoutNs) override;
    [[nodiscard]] SwapchainPresentState presentState() const noexcept override;
    [[nodiscard]] Status resize(Extent2D newExtent) override;

private:
    [[nodiscard]] Status createSurface(const NativeWindowHandle& window);
    [[nodiscard]] Status createSwapchainResources(Extent2D targetExtent);
    void destroySwapchainResources();
    [[nodiscard]] Status createSyncObjects(u32 imageCount);
    void destroySyncObjects();
    [[nodiscard]] bool suboptimalNeedsRecreation();
    [[nodiscard]] bool surfaceChangedSinceCreation(
        const VkSurfaceCapabilitiesKHR& caps) const noexcept;
    [[nodiscard]] Status surfaceLostStatus(const char* context);
    [[nodiscard]] Status surfaceErrorStatus(VkResult res, const char* context);

    VulkanDevice& device_;
    SwapchainDesc desc_{};
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat vkFormat_ = VK_FORMAT_B8G8R8A8_SRGB;
    Format format_ = Format::BGRA8_SRGB;
    Extent2D extent_{};
    std::vector<TextureHandle> imageTextures_;
    // GPU-side frame pacing (no CPU wait in acquire/present):
    //  - acquireSemaphores_: ring of imageCount + 1 binary semaphores signaled by
    //    vkAcquireNextImageKHR and waited (ALL_COMMANDS) by a command-buffer-less Graphics submit,
    //    which orders every later Graphics submission after the image is available.
    //  - renderFinishedSemaphores_: one per image, signaled by a Graphics submit issued in present()
    //    (after all prior Graphics work) and waited by vkQueuePresentKHR.
    std::vector<VkSemaphore> acquireSemaphores_;
    std::vector<u64> acquireSemaphoreWaitValues_; // Graphics timeline value of the consuming submit
    u32 nextAcquireSemaphore_ = 0u;
    std::vector<VkSemaphore> renderFinishedSemaphores_;
    bool needsResize_ = false;
    // A failed acquire/present left a binary semaphore signaled or an image acquired: nothing is
    // acquired again before resize() recreated the swapchain and its semaphores.
    bool recreateRequired_ = false;
    bool surfaceLost_ = false; // VK_ERROR_SURFACE_LOST_KHR: the host must create a new swapchain
    // preTransform is identity whenever the surface supports it; when that is not the surface's
    // current transform, VK_SUBOPTIMAL_KHR only asks for a recreation once the surface changed.
    bool preTransformDiffers_ = false;
    VkSurfaceTransformFlagBitsKHR surfaceTransformAtCreation_ =
        VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    VkExtent2D surfaceExtentAtCreation_{};
    u32 suboptimalReportsSinceQuery_ = 0u;
    // One recreation was asked for because of VK_SUBOPTIMAL_KHR since the surface last changed.
    bool suboptimalRecreated_ = false;
    u32 recreationCount_ = 0u;
    PresentMode presentMode_ = PresentMode::Fifo;
    u32 minImageCount_ = 0u;
    // VK_KHR_present_id: ids keep increasing across recreations (an id is per swapchain, and a
    // wait on the retired swapchain is not possible: waits after a recreation see the new one).
    u64 nextPresentId_ = 1u;
    u64 lastPresentId_ = 0u;
    u64 lastCompletedPresentId_ = 0u;
};

} // namespace cyveyl::rhi::vk
