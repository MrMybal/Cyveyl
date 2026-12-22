#include "debug/Trace.h"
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
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanSwapchain.initialize");
    shutdown();
    desc_ = desc;

    Status st = createSurface(desc.window);
    if (!st.isOk()) {
        return st;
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
    destroySyncObjects();
    if (surface_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(device_.vkInstance(), surface_, device_.allocationCallbacks());
        surface_ = VK_NULL_HANDLE;
    }
}

Status VulkanSwapchain::createSurface(const NativeWindowHandle& window) {
    // Cyngine: the host's window library knows its platform; it creates the surface.
    if (desc_.createSurface) {
        const u64 created = desc_.createSurface(static_cast<void*>(device_.vkInstance()));
        if (created == 0ull) {
            return Status::error(StatusCode::DeviceCreationFailed,
                                 "The host could not create a Vulkan surface for its window");
        }
        // A non-dispatchable handle: a pointer on 64-bit targets, a 64-bit integer elsewhere.
        surface_ = (VkSurfaceKHR)created; // NOLINT(google-readability-casting)
        return Status::ok();
    }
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
            vkCreateWin32SurfaceKHR(device_.vkInstance(), &info, device_.allocationCallbacks(), &surface_);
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
            vkCreateAndroidSurfaceKHR(device_.vkInstance(), &info, device_.allocationCallbacks(), &surface_);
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

void VulkanSwapchain::destroySyncObjects() {
    const VkDevice dev = device_.vkDevice();
    for (VkSemaphore sem : acquireSemaphores_) {
        if (sem != VK_NULL_HANDLE && dev != VK_NULL_HANDLE) {
            vkDestroySemaphore(dev, sem, device_.allocationCallbacks());
        }
    }
    for (VkSemaphore sem : renderFinishedSemaphores_) {
        if (sem != VK_NULL_HANDLE && dev != VK_NULL_HANDLE) {
            vkDestroySemaphore(dev, sem, device_.allocationCallbacks());
        }
    }
    acquireSemaphores_.clear();
    acquireSemaphoreWaitValues_.clear();
    renderFinishedSemaphores_.clear();
    nextAcquireSemaphore_ = 0u;
}

Status VulkanSwapchain::createSyncObjects(u32 imageCount) {
    // Called only while the device is idle (initialize / resize after waitIdle).
    destroySyncObjects();
    VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    const u32 acquireCount = imageCount + 1u;
    acquireSemaphores_.assign(acquireCount, VK_NULL_HANDLE);
    acquireSemaphoreWaitValues_.assign(acquireCount, 0ull);
    renderFinishedSemaphores_.assign(imageCount, VK_NULL_HANDLE);
    for (auto& sem : acquireSemaphores_) {
        const VkResult res = vkCreateSemaphore(device_.vkDevice(), &semInfo, device_.allocationCallbacks(), &sem);
        if (res != VK_SUCCESS) {
            sem = VK_NULL_HANDLE;
            destroySyncObjects();
            return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                                 "vkCreateSemaphore(SwapchainAcquire)");
        }
    }
    for (auto& sem : renderFinishedSemaphores_) {
        const VkResult res = vkCreateSemaphore(device_.vkDevice(), &semInfo, device_.allocationCallbacks(), &sem);
        if (res != VK_SUCCESS) {
            sem = VK_NULL_HANDLE;
            destroySyncObjects();
            return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                                 "vkCreateSemaphore(SwapchainRenderFinished)");
        }
    }
    nextAcquireSemaphore_ = 0u;
    return Status::ok();
}

void VulkanSwapchain::destroySwapchainResources() {
    for (const TextureHandle h : imageTextures_) {
        device_.destroyTexture(h);
    }
    imageTextures_.clear();
    if (swapchain_ != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device_.vkDevice(), swapchain_, device_.allocationCallbacks());
        swapchain_ = VK_NULL_HANDLE;
    }
}

Status VulkanSwapchain::createSwapchainResources(Extent2D targetExtent) {
    const VkPhysicalDevice pd = device_.vkPhysicalDevice();
    VkBool32 supported = VK_FALSE;
    VkResult res = vkGetPhysicalDeviceSurfaceSupportKHR(
        pd, device_.queueFamilyIndex(QueueType::Graphics), surface_, &supported);
    if (res != VK_SUCCESS) {
        return surfaceErrorStatus(res, "vkGetPhysicalDeviceSurfaceSupportKHR");
    }
    if (supported != VK_TRUE) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "Graphics queue family does not support presentation to this surface");
    }

    VkSurfaceCapabilitiesKHR caps{};
    res = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surface_, &caps);
    if (res != VK_SUCCESS) {
        return surfaceErrorStatus(res, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    }

    u32 formatCount = 0u;
    res = vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface_, &formatCount, nullptr);
    if (res != VK_SUCCESS) {
        return surfaceErrorStatus(res, "vkGetPhysicalDeviceSurfaceFormatsKHR(count)");
    }
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    if (formatCount > 0u) {
        res = vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface_, &formatCount, formats.data());
        if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
            return surfaceErrorStatus(res, "vkGetPhysicalDeviceSurfaceFormatsKHR");
        }
        formats.resize(formatCount);
    }
    if (formats.empty()) {
        return Status::error(StatusCode::UnsupportedFeature, "Surface reports no formats");
    }

    // Pick a format the RHI can represent (fromVkFormat != Undefined): the preferred one in sRGB
    // non-linear colour space first, then any mapped sRGB non-linear format, then any mapped one.
    const VkFormat wanted = toVkFormat(desc_.preferredFormat);
    bool haveFormat = false;
    VkSurfaceFormatKHR chosenFormat{};
    if (formats.size() == 1u && formats[0].format == VK_FORMAT_UNDEFINED &&
        wanted != VK_FORMAT_UNDEFINED) {
        chosenFormat = {wanted, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
        haveFormat = true;
    }
    for (const auto& f : formats) {
        if (haveFormat) {
            break;
        }
        if (f.format == wanted && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosenFormat = f;
            haveFormat = true;
        }
    }
    for (const auto& f : formats) {
        if (haveFormat) {
            break;
        }
        if (f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR &&
            fromVkFormat(f.format) != Format::Undefined) {
            chosenFormat = f;
            haveFormat = true;
        }
    }
    for (const auto& f : formats) {
        if (haveFormat) {
            break;
        }
        if (fromVkFormat(f.format) != Format::Undefined) {
            chosenFormat = f;
            haveFormat = true;
        }
    }
    if (!haveFormat) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "Surface exposes no format supported by the Cyveyl RHI");
    }

    u32 presentModeCount = 0u;
    res = vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface_, &presentModeCount, nullptr);
    if (res != VK_SUCCESS) {
        return surfaceErrorStatus(res, "vkGetPhysicalDeviceSurfacePresentModesKHR(count)");
    }
    std::vector<VkPresentModeKHR> presentModes(presentModeCount);
    if (presentModeCount > 0u) {
        res = vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface_, &presentModeCount,
                                                        presentModes.data());
        if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
            return surfaceErrorStatus(res, "vkGetPhysicalDeviceSurfacePresentModesKHR");
        }
        presentModes.resize(presentModeCount);
    }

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

    switch (chosenPresentMode) {
    case VK_PRESENT_MODE_MAILBOX_KHR:
        presentMode_ = PresentMode::Mailbox;
        break;
    case VK_PRESENT_MODE_IMMEDIATE_KHR:
        presentMode_ = PresentMode::Immediate;
        break;
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR:
        presentMode_ = PresentMode::FifoRelaxed;
        break;
    default:
        presentMode_ = PresentMode::Fifo;
        break;
    }
    minImageCount_ = caps.minImageCount;

    VkExtent2D chosenExtent{};
    if (caps.currentExtent.width != ~0u && caps.currentExtent.height != ~0u) {
        chosenExtent = caps.currentExtent;
    } else {
        chosenExtent.width =
            std::clamp(targetExtent.width, caps.minImageExtent.width, caps.maxImageExtent.width);
        chosenExtent.height =
            std::clamp(targetExtent.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (chosenExtent.width == 0u || chosenExtent.height == 0u) {
        needsResize_ = true;
        return Status::error(StatusCode::SwapchainOutOfDate,
                             "Surface extent is zero (window minimized)");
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
    if ((caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0u) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "Surface images cannot be used as color attachments");
    }
    const bool transferDstSupported =
        (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0u;

    // Composite alpha: opaque when available, otherwise the first supported mode.
    VkCompositeAlphaFlagBitsKHR compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if ((caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) == 0u) {
        constexpr VkCompositeAlphaFlagBitsKHR kCandidates[] = {
            VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
        };
        bool found = false;
        for (const auto c : kCandidates) {
            if ((caps.supportedCompositeAlpha & c) != 0u) {
                compositeAlpha = c;
                found = true;
                break;
            }
        }
        if (!found) {
            return Status::error(StatusCode::UnsupportedFeature,
                                 "Surface reports no supported composite alpha mode");
        }
    }

    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                            (transferDstSupported ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT) : 0u);
    createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    // Cyveyl renders unrotated, into an extent that is not swapped for a rotated surface (Android
    // in landscape): let the compositor rotate whenever the surface allows it.
    createInfo.preTransform =
        (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) != 0u
            ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
            : caps.currentTransform;
    createInfo.compositeAlpha = compositeAlpha;
    createInfo.presentMode = chosenPresentMode;
    createInfo.clipped = VK_TRUE;
    createInfo.oldSwapchain = swapchain_;

    const bool wasRecreated = (swapchain_ != VK_NULL_HANDLE);
    VkSwapchainKHR newSwapchain = VK_NULL_HANDLE;
    res = vkCreateSwapchainKHR(device_.vkDevice(), &createInfo, device_.allocationCallbacks(), &newSwapchain);
    if (res != VK_SUCCESS) {
        if (res == VK_ERROR_DEVICE_LOST) {
            device_.notifyDeviceLost("vkCreateSwapchainKHR");
        }
        // The old swapchain is retired even when the creation fails: it gives no image any more and
        // cannot be the old swapchain of another one. The device is idle here: it goes, and the
        // next resize() starts from the surface alone.
        destroySwapchainResources();
        needsResize_ = true;
        return surfaceErrorStatus(res, "vkCreateSwapchainKHR");
    }

    destroySwapchainResources();
    swapchain_ = newSwapchain;
    vkFormat_ = chosenFormat.format;
    format_ = fromVkFormat(vkFormat_);
    extent_ = Extent2D{chosenExtent.width, chosenExtent.height};
    needsResize_ = false;
    recreateRequired_ = false;
    if (surfaceChangedSinceCreation(caps)) {
        suboptimalRecreated_ = false; // another surface state: the next report counts again
    }
    preTransformDiffers_ = (createInfo.preTransform != caps.currentTransform);
    surfaceTransformAtCreation_ = caps.currentTransform;
    surfaceExtentAtCreation_ = caps.currentExtent;
    suboptimalReportsSinceQuery_ = 0u;
    if (wasRecreated) {
        ++recreationCount_;
    }
    // Present ids belong to the swapchain they were presented to: the new one would wait for them
    // for ever. The device was idle: what those images show is over.
    lastCompletedPresentId_ = lastPresentId_;

    u32 actualImageCount = 0u;
    res = vkGetSwapchainImagesKHR(device_.vkDevice(), swapchain_, &actualImageCount, nullptr);
    if (res != VK_SUCCESS) {
        destroySwapchainResources();
        return surfaceErrorStatus(res, "vkGetSwapchainImagesKHR");
    }
    std::vector<VkImage> images(actualImageCount);
    res = vkGetSwapchainImagesKHR(device_.vkDevice(), swapchain_, &actualImageCount, images.data());
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
        destroySwapchainResources();
        return surfaceErrorStatus(res, "vkGetSwapchainImagesKHR");
    }
    images.resize(actualImageCount);

    // The device is idle here (initialize, or resize() after waitIdle): binary semaphores can be
    // recreated safely, which also discards any state left by an out-of-date present.
    Status syncSt = createSyncObjects(actualImageCount);
    if (!syncSt.isOk()) {
        destroySwapchainResources();
        return syncSt;
    }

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
        res = vkCreateImageView(device_.vkDevice(), &viewInfo, device_.allocationCallbacks(), &view);
        if (res != VK_SUCCESS) {
            destroySwapchainResources();
            return surfaceErrorStatus(res, "vkCreateImageView(Swapchain)");
        }
        imageTextures_.push_back(device_.registerExternalTexture(
            images[i], view, format_, extent_,
            transferDstSupported ? (TextureUsage::ColorAttachment | TextureUsage::TransferDst)
                                 : TextureUsage::ColorAttachment));
    }

    return Status::ok();
}

bool VulkanSwapchain::suboptimalNeedsRecreation() {
    if (!preTransformDiffers_ && !suboptimalRecreated_) {
        suboptimalRecreated_ = true;
        return true;
    }
    // Android also reports VK_SUBOPTIMAL_KHR while preTransform is not the surface's transform,
    // which is what this swapchain chose: only a surface that changed since needs a new one. The
    // same for a driver that still reports it once the swapchain was made again for the same
    // surface: another one each frame, and its waitIdle(), would change nothing. The surface query
    // is not free, on Android above all, so it does not run on every report.
    const u32 reportsPerSurfaceQuery = preTransformDiffers_ ? 64u : 8u;
    if (++suboptimalReportsSinceQuery_ < reportsPerSurfaceQuery) {
        return false;
    }
    suboptimalReportsSinceQuery_ = 0u;
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device_.vkPhysicalDevice(), surface_, &caps) !=
        VK_SUCCESS) {
        return true;
    }
    return surfaceChangedSinceCreation(caps);
}

bool VulkanSwapchain::surfaceChangedSinceCreation(
    const VkSurfaceCapabilitiesKHR& caps) const noexcept {
    return caps.currentTransform != surfaceTransformAtCreation_ ||
           caps.currentExtent.width != surfaceExtentAtCreation_.width ||
           caps.currentExtent.height != surfaceExtentAtCreation_.height;
}

Status VulkanSwapchain::surfaceLostStatus(const char* context) {
    surfaceLost_ = true;
    needsResize_ = true;
    recreateRequired_ = true;
    return Status::error(StatusCode::SwapchainOutOfDate,
                         std::string(context) +
                             ": VK_ERROR_SURFACE_LOST_KHR (Swapchain::surfaceLost(): create a "
                             "new swapchain for the new surface)");
}

// A surface lost between two frames is found by a query or by the creation of the new swapchain:
// resize() says so like acquire and present do.
Status VulkanSwapchain::surfaceErrorStatus(VkResult res, const char* context) {
    if (res == VK_ERROR_SURFACE_LOST_KHR) {
        return surfaceLostStatus(context);
    }
    return vkErrorStatus(StatusCode::DeviceCreationFailed, res, context);
}

Result<AcquiredImage> VulkanSwapchain::acquireNextImage(u64 timeoutNs) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanSwapchain.acquireNextImage");
    if (device_.isDeviceLost()) {
        return Result<AcquiredImage>::error(StatusCode::DeviceLost,
                                            "Cannot acquire swapchain image: device lost");
    }
    if (swapchain_ == VK_NULL_HANDLE || acquireSemaphores_.empty()) {
        needsResize_ = true;
        return Result<AcquiredImage>::error(StatusCode::SwapchainOutOfDate,
                                            "Swapchain is not initialized");
    }
    if (recreateRequired_) {
        // A failed acquire or present left a binary semaphore signaled, or an image acquired:
        // only resize() (new semaphores, new images) brings the swapchain back.
        return Result<AcquiredImage>::error(
            StatusCode::SwapchainOutOfDate,
            surfaceLost_ ? "Surface lost: create a new swapchain for the new surface"
                         : "Swapchain must be recreated (resize) after a failed acquire/present");
    }

    // The ring holds imageCount + 1 semaphores, so the submit that consumed this one is normally
    // long complete; this only blocks when the CPU runs more than a full swapchain ahead.
    const u32 slot = nextAcquireSemaphore_;
    if (acquireSemaphoreWaitValues_[slot] != 0ull) {
        Status waitSt =
            device_.waitTimeline(QueueType::Graphics, acquireSemaphoreWaitValues_[slot]);
        if (!waitSt.isOk()) {
            return waitSt;
        }
        acquireSemaphoreWaitValues_[slot] = 0ull;
    }
    const VkSemaphore acquireSem = acquireSemaphores_[slot];

    u32 imageIndex = 0u;
    const VkResult res = vkAcquireNextImageKHR(device_.vkDevice(), swapchain_, timeoutNs,
                                               acquireSem, VK_NULL_HANDLE, &imageIndex);
    if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        needsResize_ = true;
        return Result<AcquiredImage>::error(StatusCode::SwapchainOutOfDate,
                                            "Swapchain is out of date");
    }
    if (res == VK_ERROR_DEVICE_LOST) {
        device_.notifyDeviceLost("vkAcquireNextImageKHR");
        return vkErrorStatus(StatusCode::DeviceLost, res, "vkAcquireNextImageKHR");
    }
    if (res == VK_TIMEOUT || res == VK_NOT_READY) {
        // No image within timeoutNs: no semaphore signal operation was queued.
        return vkErrorStatus(StatusCode::Timeout, res, "vkAcquireNextImageKHR");
    }
    if (res == VK_ERROR_SURFACE_LOST_KHR) {
        return surfaceLostStatus("vkAcquireNextImageKHR");
    }
    if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
        return vkErrorStatus(StatusCode::InternalError, res, "vkAcquireNextImageKHR");
    }
    const bool suboptimal = (res == VK_SUBOPTIMAL_KHR) && suboptimalNeedsRecreation();
    if (suboptimal) {
        needsResize_ = true;
    }

    // GPU-side wait (no CPU stall): a command-buffer-less Graphics submit waits the acquire
    // semaphore at ALL_COMMANDS; with vkQueueSubmit2 that wait also orders every Graphics
    // submission issued afterwards (the frame's rendering and its layout transitions).
    auto waitRes = device_.submitSemaphoreOperations(
        QueueType::Graphics, acquireSem, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_NULL_HANDLE);
    if (!waitRes) {
        // The image is acquired and its semaphore signaled, with nothing left to wait for it:
        // neither can be used again before the swapchain is recreated.
        needsResize_ = true;
        recreateRequired_ = true;
        return waitRes.status();
    }
    acquireSemaphoreWaitValues_[slot] = waitRes.value();
    nextAcquireSemaphore_ = (slot + 1u) % static_cast<u32>(acquireSemaphores_.size());
    if (imageIndex >= imageTextures_.size()) {
        return Result<AcquiredImage>::error(StatusCode::InternalError,
                                            "vkAcquireNextImageKHR returned an invalid index");
    }
    return AcquiredImage{imageIndex, imageTextures_[imageIndex], suboptimal};
}

Status VulkanSwapchain::present(u32 imageIndex) {
    auto res = presentWithId(imageIndex);
    return res ? Status::ok() : res.status();
}

Status VulkanSwapchain::waitForPresent(u64 presentId, u64 timeoutNs) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanSwapchain.waitForPresent");
    if (!device_.capabilities().hasPresentWait) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "waitForPresent needs VK_KHR_present_wait");
    }
    if (presentId == 0u || presentId > lastPresentId_) {
        return Status::error(StatusCode::InvalidArgument, "waitForPresent: unknown present id");
    }
    if (presentId <= lastCompletedPresentId_) {
        return Status::ok();
    }
    if (swapchain_ == VK_NULL_HANDLE) {
        return Status::error(StatusCode::SwapchainOutOfDate, "Swapchain is not initialized");
    }
    const VkResult res = vkWaitForPresentKHR(device_.vkDevice(), swapchain_, presentId, timeoutNs);
    if (res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR) {
        lastCompletedPresentId_ = std::max(lastCompletedPresentId_, presentId);
        if (res == VK_SUBOPTIMAL_KHR && suboptimalNeedsRecreation()) {
            needsResize_ = true;
        }
        return Status::ok();
    }
    if (res == VK_TIMEOUT) {
        return Status::error(StatusCode::Timeout, "waitForPresent: timeout");
    }
    if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        needsResize_ = true;
        return Status::error(StatusCode::SwapchainOutOfDate, "Swapchain out of date on wait");
    }
    if (res == VK_ERROR_DEVICE_LOST) {
        device_.notifyDeviceLost("vkWaitForPresentKHR");
        return vkErrorStatus(StatusCode::DeviceLost, res, "vkWaitForPresentKHR");
    }
    if (res == VK_ERROR_SURFACE_LOST_KHR) {
        return surfaceLostStatus("vkWaitForPresentKHR");
    }
    return vkErrorStatus(StatusCode::InternalError, res, "vkWaitForPresentKHR");
}

SwapchainPresentState VulkanSwapchain::presentState() const noexcept {
    SwapchainPresentState s{};
    s.presentMode = presentMode_;
    s.imageCount = static_cast<u32>(imageTextures_.size());
    s.minImageCount = minImageCount_;
    s.presentIdEnabled = device_.capabilities().hasPresentId;
    s.presentWaitEnabled = device_.capabilities().hasPresentWait;
    s.lastPresentId = lastPresentId_;
    s.lastCompletedPresentId = lastCompletedPresentId_;
    return s;
}

Result<u64> VulkanSwapchain::presentWithId(u32 imageIndex) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanSwapchain.present");
    if (device_.isDeviceLost()) {
        return Status::error(StatusCode::DeviceLost, "Cannot present: device lost");
    }
    if (swapchain_ == VK_NULL_HANDLE || imageIndex >= renderFinishedSemaphores_.size()) {
        return Status::error(StatusCode::InvalidArgument, "Invalid swapchain image index");
    }
    // Signal the image's render-finished semaphore after every Graphics submission issued so far
    // (the signal's first synchronization scope covers all prior commands of the queue), then let
    // the presentation engine wait on it. The CPU never waits for the GPU here.
    const VkSemaphore renderFinished = renderFinishedSemaphores_[imageIndex];
    auto sigRes = device_.submitSemaphoreOperations(QueueType::Graphics, VK_NULL_HANDLE,
                                                    VK_PIPELINE_STAGE_2_NONE, renderFinished);
    if (!sigRes) {
        // The image stays acquired and can no longer be presented: recreate to get it back.
        needsResize_ = true;
        recreateRequired_ = true;
        return sigRes.status();
    }

    VkPresentInfoKHR presentInfo{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    presentInfo.waitSemaphoreCount = 1u;
    presentInfo.pWaitSemaphores = &renderFinished;
    presentInfo.swapchainCount = 1u;
    presentInfo.pSwapchains = &swapchain_;
    presentInfo.pImageIndices = &imageIndex;
    VkPresentIdKHR presentIdInfo{VK_STRUCTURE_TYPE_PRESENT_ID_KHR};
    u64 presentId = 0u;
    if (device_.capabilities().hasPresentId) {
        presentId = nextPresentId_;
        presentIdInfo.swapchainCount = 1u;
        presentIdInfo.pPresentIds = &presentId;
        presentInfo.pNext = &presentIdInfo;
    }

    const VkResult res = device_.queuePresent(QueueType::Graphics, presentInfo);
    if (presentId != 0u &&
        (res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR || res == VK_ERROR_OUT_OF_DATE_KHR)) {
        // The id is consumed whenever the presentation request was queued.
        ++nextPresentId_;
        lastPresentId_ = presentId;
    }
    if (res == VK_SUBOPTIMAL_KHR) {
        // The image was presented: success, but the swapchain should be recreated.
        if (suboptimalNeedsRecreation()) {
            needsResize_ = true;
        }
        return presentId;
    }
    if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        needsResize_ = true;
        return Status::error(StatusCode::SwapchainOutOfDate, "Swapchain out of date on present");
    }
    if (res == VK_ERROR_DEVICE_LOST) {
        device_.notifyDeviceLost("vkQueuePresentKHR");
        return vkErrorStatus(StatusCode::DeviceLost, res, "vkQueuePresentKHR");
    }
    if (res == VK_ERROR_SURFACE_LOST_KHR) {
        return surfaceLostStatus("vkQueuePresentKHR");
    }
    if (res != VK_SUCCESS) {
        // The request was not queued: renderFinished stays signaled (signaling it again would be
        // invalid) and the image stays acquired, until the swapchain is recreated.
        needsResize_ = true;
        recreateRequired_ = true;
        return vkErrorStatus(StatusCode::InternalError, res, "vkQueuePresentKHR");
    }
    return presentId;
}

Status VulkanSwapchain::resize(Extent2D newExtent) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanSwapchain.resize");
    if (device_.isDeviceLost()) {
        return Status::error(StatusCode::DeviceLost, "Cannot resize swapchain: device lost");
    }
    if (surfaceLost_) {
        // The VkSurfaceKHR is gone with its window (Android: onPause/onResume): a swapchain cannot
        // be created on it again.
        return Status::error(StatusCode::SwapchainOutOfDate,
                             "Cannot resize swapchain: surface lost (Swapchain::surfaceLost()), "
                             "create a new swapchain for the new surface");
    }
    if (newExtent.width == 0u || newExtent.height == 0u) {
        needsResize_ = true;
        return Status::error(StatusCode::SwapchainOutOfDate,
                             "Swapchain extent is zero (window minimized)");
    }
    Status st = device_.waitIdle();
    if (!st.isOk()) {
        return st;
    }
    return createSwapchainResources(newExtent);
}

} // namespace cyveyl::rhi::vk
