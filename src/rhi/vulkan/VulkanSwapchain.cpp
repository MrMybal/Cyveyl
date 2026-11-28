#include "rhi/vulkan/VulkanSwapchain.h"

#include <algorithm>

#if defined(_WIN32)
#    include <windows.h>
#endif

namespace cyveyl::rhi::vk {

VulkanSwapchain::VulkanSwapchain(VulkanDevice& device) : device_(device) {}

VulkanSwapchain::~VulkanSwapchain() {
    shutdown();
}

Status VulkanSwapchain::initialize(const SwapchainDesc& desc) {
    shutdown();
    desc_ = desc;

    Status st = createSurface(desc.window);
    if (!st.isOk()) {
        return st;
    }

    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    const VkResult fenceRes = vkCreateFence(device_.vkDevice(), &fenceInfo, nullptr, &acquireFence_);
    if (fenceRes != VK_SUCCESS) {
        shutdown();
        return vkErrorStatus(StatusCode::DeviceCreationFailed, fenceRes,
                             "vkCreateFence(Swapchain)");
    }

    st = createSwapchainResources(desc.extent);
    if (!st.isOk()) {
        shutdown();
        return st;
    }
    return Status::ok();
}

void VulkanSwapchain::shutdown() {
    if (device_.vkDevice() != VK_NULL_HANDLE) {
        (void)device_.waitIdle();
    }
    destroySwapchainResources();
    if (acquireFence_ != VK_NULL_HANDLE) {
        vkDestroyFence(device_.vkDevice(), acquireFence_, nullptr);
        acquireFence_ = VK_NULL_HANDLE;
    }
    if (surface_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(device_.vkInstance(), surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
}

Status VulkanSwapchain::createSurface(const NativeWindowHandle& window) {
    if (window.platform == NativeWindowPlatform::None || window.handle == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "Swapchain requires a valid native window handle");
    }

#if defined(_WIN32)
    if (window.platform == NativeWindowPlatform::Win32) {
        if (vkCreateWin32SurfaceKHR == nullptr) {
            return Status::error(StatusCode::UnsupportedFeature,
                                 "VK_KHR_win32_surface extension was not enabled (device created "
                                 "in headless mode?)");
        }
        VkWin32SurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
        info.hwnd = static_cast<HWND>(window.handle);
        info.hinstance = window.connection != nullptr
                             ? static_cast<HINSTANCE>(window.connection)
                             : GetModuleHandleW(nullptr);
        const VkResult res =
            vkCreateWin32SurfaceKHR(device_.vkInstance(), &info, nullptr, &surface_);
        if (res != VK_SUCCESS) {
            return vkErrorStatus(StatusCode::DeviceCreationFailed, res, "vkCreateWin32SurfaceKHR");
        }
        return Status::ok();
    }
#endif

#if defined(__ANDROID__)
    if (window.platform == NativeWindowPlatform::Android) {
        if (vkCreateAndroidSurfaceKHR == nullptr) {
            return Status::error(StatusCode::UnsupportedFeature,
                                 "VK_KHR_android_surface extension not enabled");
        }
        VkAndroidSurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
        info.window = static_cast<ANativeWindow*>(window.handle);
        const VkResult res =
            vkCreateAndroidSurfaceKHR(device_.vkInstance(), &info, nullptr, &surface_);
        if (res != VK_SUCCESS) {
            return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                                 "vkCreateAndroidSurfaceKHR");
        }
        return Status::ok();
    }
#endif

    return Status::error(StatusCode::UnsupportedFeature,
                         "Native window platform is not supported on this build target");
}

void VulkanSwapchain::destroySwapchainResources() {
    for (const TextureHandle h : imageTextures_) {
        device_.destroyTexture(h);
    }
    imageTextures_.clear();
    if (swapchain_ != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device_.vkDevice(), swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
}

Status VulkanSwapchain::createSwapchainResources(Extent2D targetExtent) {
    VkBool32 supported = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(device_.vkPhysicalDevice(),
                                         device_.queueFamilyIndex(QueueType::Graphics), surface_,
                                         &supported);
    if (supported != VK_TRUE) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "Graphics queue family does not support presentation to this surface");
    }

    VkSurfaceCapabilitiesKHR caps{};
    VkResult res =
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device_.vkPhysicalDevice(), surface_, &caps);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                             "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    }

    u32 formatCount = 0u;
    vkGetPhysicalDeviceSurfaceFormatsKHR(device_.vkPhysicalDevice(), surface_, &formatCount,
                                         nullptr);
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(device_.vkPhysicalDevice(), surface_, &formatCount,
                                         formats.data());
    if (formats.empty()) {
        return Status::error(StatusCode::UnsupportedFeature, "Surface reports no formats");
    }

    VkSurfaceFormatKHR chosenFormat = formats[0];
    const VkFormat wanted = toVkFormat(desc_.preferredFormat);
    for (const auto& f : formats) {
        if (f.format == wanted && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosenFormat = f;
            break;
        }
    }

    u32 presentModeCount = 0u;
    vkGetPhysicalDeviceSurfacePresentModesKHR(device_.vkPhysicalDevice(), surface_,
                                              &presentModeCount, nullptr);
    std::vector<VkPresentModeKHR> presentModes(presentModeCount);
    vkGetPhysicalDeviceSurfacePresentModesKHR(device_.vkPhysicalDevice(), surface_,
                                              &presentModeCount, presentModes.data());

    VkPresentModeKHR chosenPresentMode = VK_PRESENT_MODE_FIFO_KHR;
    if (!desc_.vsync) {
        for (const auto pm : presentModes) {
            if (pm == VK_PRESENT_MODE_MAILBOX_KHR) {
                chosenPresentMode = pm;
                break;
            }
            if (pm == VK_PRESENT_MODE_IMMEDIATE_KHR) {
                chosenPresentMode = pm;
            }
        }
    }

    VkExtent2D chosenExtent{};
    if (caps.currentExtent.width != ~0u && caps.currentExtent.height != ~0u) {
        chosenExtent = caps.currentExtent;
    } else {
        chosenExtent.width =
            std::clamp(targetExtent.width, caps.minImageExtent.width, caps.maxImageExtent.width);
        chosenExtent.height =
            std::clamp(targetExtent.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }

    u32 imageCount = std::max(desc_.preferredImageCount, caps.minImageCount);
    if (caps.maxImageCount > 0u) {
        imageCount = std::min(imageCount, caps.maxImageCount);
    }

    VkSwapchainCreateInfoKHR createInfo{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    createInfo.surface = surface_;
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = chosenFormat.format;
    createInfo.imageColorSpace = chosenFormat.colorSpace;
    createInfo.imageExtent = chosenExtent;
    createInfo.imageArrayLayers = 1u;
    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    createInfo.preTransform = caps.currentTransform;
    createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    createInfo.presentMode = chosenPresentMode;
    createInfo.clipped = VK_TRUE;
    createInfo.oldSwapchain = swapchain_;

    VkSwapchainKHR newSwapchain = VK_NULL_HANDLE;
    res = vkCreateSwapchainKHR(device_.vkDevice(), &createInfo, nullptr, &newSwapchain);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res, "vkCreateSwapchainKHR");
    }

    destroySwapchainResources();
    swapchain_ = newSwapchain;
    vkFormat_ = chosenFormat.format;
    format_ = fromVkFormat(vkFormat_);
    extent_ = Extent2D{chosenExtent.width, chosenExtent.height};

    u32 actualImageCount = 0u;
    vkGetSwapchainImagesKHR(device_.vkDevice(), swapchain_, &actualImageCount, nullptr);
    std::vector<VkImage> images(actualImageCount);
    vkGetSwapchainImagesKHR(device_.vkDevice(), swapchain_, &actualImageCount, images.data());

    imageTextures_.reserve(actualImageCount);
    for (u32 i = 0u; i < actualImageCount; ++i) {
        VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        viewInfo.image = images[i];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = vkFormat_;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.baseMipLevel = 0u;
        viewInfo.subresourceRange.levelCount = 1u;
        viewInfo.subresourceRange.baseArrayLayer = 0u;
        viewInfo.subresourceRange.layerCount = 1u;

        VkImageView view = VK_NULL_HANDLE;
        res = vkCreateImageView(device_.vkDevice(), &viewInfo, nullptr, &view);
        if (res != VK_SUCCESS) {
            destroySwapchainResources();
            return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                                 "vkCreateImageView(Swapchain)");
        }
        imageTextures_.push_back(device_.registerExternalTexture(
            images[i], view, format_, extent_,
            TextureUsage::ColorAttachment | TextureUsage::TransferDst));
    }

    return Status::ok();
}

Result<AcquiredImage> VulkanSwapchain::acquireNextImage(u64 timeoutNs) {
    vkResetFences(device_.vkDevice(), 1u, &acquireFence_);
    u32 imageIndex = 0u;
    const VkResult res = vkAcquireNextImageKHR(device_.vkDevice(), swapchain_, timeoutNs,
                                               VK_NULL_HANDLE, acquireFence_, &imageIndex);
    if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        return Result<AcquiredImage>::error(StatusCode::SwapchainOutOfDate,
                                            "Swapchain is out of date");
    }
    if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
        return vkErrorStatus(StatusCode::InternalError, res, "vkAcquireNextImageKHR");
    }
    const VkResult waitRes = vkWaitForFences(device_.vkDevice(), 1u, &acquireFence_, VK_TRUE, timeoutNs);
    if (waitRes != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::InternalError, waitRes, "vkWaitForFences(Acquire)");
    }
    return AcquiredImage{imageIndex, imageTextures_[imageIndex]};
}

Status VulkanSwapchain::present(u32 imageIndex) {
    // Ensure graphics queue finished rendering before presenting.
    const u64 latest = device_.queueTimelineValue(QueueType::Graphics);
    Status waitSt = device_.waitTimeline(QueueType::Graphics, latest);
    if (!waitSt.isOk()) {
        return waitSt;
    }

    VkPresentInfoKHR presentInfo{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    presentInfo.swapchainCount = 1u;
    presentInfo.pSwapchains = &swapchain_;
    presentInfo.pImageIndices = &imageIndex;

    const VkResult res = vkQueuePresentKHR(device_.vkQueue(QueueType::Graphics), &presentInfo);
    if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        return Status::error(StatusCode::SwapchainOutOfDate, "Swapchain out of date on present");
    }
    if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
        return vkErrorStatus(StatusCode::InternalError, res, "vkQueuePresentKHR");
    }
    return Status::ok();
}

Status VulkanSwapchain::resize(Extent2D newExtent) {
    if (newExtent.width == 0u || newExtent.height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Swapchain extent cannot be zero");
    }
    Status st = device_.waitIdle();
    if (!st.isOk()) {
        return st;
    }
    return createSwapchainResources(newExtent);
}

} // namespace cyveyl::rhi::vk
