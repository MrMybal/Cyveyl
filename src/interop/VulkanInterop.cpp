// volk first: the interop header then reuses its Vulkan declarations.
#include "rhi/vulkan/VulkanCommandList.h"
#include "rhi/vulkan/VulkanDevice.h"

#include "cyveyl/interop/VulkanInterop.h"

namespace cyveyl::interop {

namespace {

const rhi::vk::VulkanDevice& asVulkan(const rhi::Device& device) noexcept {
    // VulkanDevice is the only rhi::Device implementation.
    return static_cast<const rhi::vk::VulkanDevice&>(device);
}

rhi::vk::VulkanDevice& asVulkan(rhi::Device& device) noexcept {
    return static_cast<rhi::vk::VulkanDevice&>(device);
}

VulkanQueue queueOf(const rhi::vk::VulkanDevice& device, rhi::QueueType type) noexcept {
    VulkanQueue q;
    q.familyIndex = device.queueFamilyIndex(type);
    q.queue = device.vkQueue(type);
    return q;
}

} // namespace

VulkanDeviceInfo vulkanDeviceInfo(const rhi::Device& device) noexcept {
    const rhi::vk::VulkanDevice& vk = asVulkan(device);
    VulkanDeviceInfo info;
    info.instance = vk.vkInstance();
    info.physicalDevice = vk.vkPhysicalDevice();
    info.device = vk.vkDevice();
    info.getInstanceProcAddr = vkGetInstanceProcAddr;
    info.getDeviceProcAddr = vkGetDeviceProcAddr;
    info.instanceApiVersion = vk.instanceApiVersion();
    info.graphics = queueOf(vk, rhi::QueueType::Graphics);
    info.compute = queueOf(vk, rhi::QueueType::AsyncCompute);
    info.transfer = queueOf(vk, rhi::QueueType::Transfer);
    info.enabledFeatureChain = vk.enabledFeatureChain();
    const auto exts = vk.enabledDeviceExtensions();
    info.enabledExtensionNames = exts.data();
    info.enabledExtensionCount = static_cast<u32>(exts.size());
    info.pipelineCache = vk.vkPipelineCache();
    info.allocationCallbacks = vk.allocationCallbacks();
    return info;
}

VkCommandBuffer vulkanCommandBuffer(const rhi::CommandList& commandList) noexcept {
    return static_cast<const rhi::vk::VulkanCommandList&>(commandList).vkCommandBuffer();
}

void invalidateCommandListState(rhi::CommandList& commandList) noexcept {
    commandList.invalidateBoundState();
}

Result<VulkanBuffer> vulkanBuffer(const rhi::Device& device, rhi::BufferHandle buffer) {
    const rhi::vk::VulkanBuffer* b = asVulkan(device).getBuffer(buffer);
    if (b == nullptr) {
        return Result<VulkanBuffer>::error(StatusCode::InvalidArgument,
                                           "vulkanBuffer: invalid buffer handle");
    }
    VulkanBuffer out;
    out.buffer = b->buffer;
    out.offset = 0u;
    out.size = b->info.size;
    out.deviceAddress = b->info.deviceAddress; // kInvalidDeviceAddress is 0
    return out;
}

Result<VulkanTexture> vulkanTexture(const rhi::Device& device, rhi::TextureHandle texture) {
    const rhi::vk::VulkanTexture* t = asVulkan(device).getTexture(texture);
    if (t == nullptr) {
        return Result<VulkanTexture>::error(StatusCode::InvalidArgument,
                                            "vulkanTexture: invalid texture handle");
    }
    VulkanTexture out;
    out.image = t->image;
    out.view = t->view;
    out.format = rhi::vk::toVkFormat(t->info.format);
    out.extent = {t->info.extent.width, t->info.extent.height, t->info.extent.depth};
    out.mipLevels = t->info.mipLevels;
    out.arrayLayers = t->info.arrayLayers;
    out.usage = rhi::vk::toVkImageUsage(t->info.usage);
    return out;
}

Result<rhi::TextureHandle> importHostTexture(rhi::Device& device,
                                             const HostTextureImport& texture) {
    rhi::TextureUsage usage = rhi::TextureUsage::None;
    if ((texture.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0u) {
        usage = usage | rhi::TextureUsage::Sampled;
    }
    if ((texture.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) {
        usage = usage | rhi::TextureUsage::Storage;
    }
    if ((texture.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u) {
        usage = usage | rhi::TextureUsage::TransferSrc;
    }
    if ((texture.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0u) {
        usage = usage | rhi::TextureUsage::TransferDst;
    }
    if ((texture.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u) {
        usage = usage | rhi::TextureUsage::ColorAttachment;
    }
    return asVulkan(device).importHostTexture(
        texture.image, texture.view, rhi::vk::fromVkFormat(texture.format),
        Extent3D{texture.extent.width, texture.extent.height, texture.extent.depth},
        texture.mipLevels, texture.arrayLayers, usage, texture.sampledLayout);
}

VkFormat vulkanFormat(rhi::Format format) noexcept {
    return rhi::vk::toVkFormat(format);
}

VkImageLayout vulkanImageLayout(rhi::TextureLayout layout) noexcept {
    return rhi::vk::toVkImageLayout(layout);
}

Status runOnQueue(rhi::Device& device, rhi::QueueType queue,
                  const std::function<void(VkCommandBuffer)>& record) {
    auto cmd = device.beginCommandList(queue);
    if (!cmd) {
        return cmd.status();
    }
    std::unique_ptr<rhi::CommandList> list = cmd.takeValue();
    if (record) {
        record(vulkanCommandBuffer(*list));
    }
    invalidateCommandListState(*list);
    return device.submitAndWait(std::move(list));
}

void withQueueLock(rhi::Device& device, rhi::QueueType queue,
                   const std::function<void(VkQueue)>& fn) {
    if (fn) {
        asVulkan(device).withQueueLock(queue, fn);
    }
}

} // namespace cyveyl::interop
