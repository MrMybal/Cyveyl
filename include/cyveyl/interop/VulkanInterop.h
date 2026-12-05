#pragma once

// Cyngine (neural rendering): Cyveyl's Vulkan objects handed to the host, for libraries that
// record into the host's command buffers (CyNNL's ExternalVkContext, BufferSlice...).
//
// cyveyl/Cyveyl.h does not include this header: a host that does not want Vulkan headers never
// sees them. The host provides the Vulkan headers. With volk, include <volk.h> BEFORE this header
// (volk refuses to come after vulkan_core.h declared the prototypes).
//
// Every handle stays valid as long as the Cyveyl object it comes from. The host never destroys
// one.

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/CommandList.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"

#if !defined(VULKAN_CORE_H_)
#include <vulkan/vulkan_core.h>
#endif

#include <functional>

namespace cyveyl::interop {

struct VulkanQueue {
    u32 familyIndex = ~0u;
    VkQueue queue = VK_NULL_HANDLE; // the compute and transfer queues may be the graphics queue
};

struct VulkanDeviceInfo {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr;
    PFN_vkGetDeviceProcAddr getDeviceProcAddr = nullptr;
    u32 instanceApiVersion = 0u; // VkApplicationInfo::apiVersion Cyveyl created the instance with

    VulkanQueue graphics{};
    VulkanQueue compute{};  // rhi::QueueType::AsyncCompute
    VulkanQueue transfer{};

    // The chain passed to VkDeviceCreateInfo::pNext (VkPhysicalDeviceFeatures2 first), with what
    // Cyveyl enabled and what the host asked for (rhi::DeviceDesc::hostDeviceRequest).
    const void* enabledFeatureChain = nullptr;
    const char* const* enabledExtensionNames = nullptr;
    u32 enabledExtensionCount = 0u;

    // Cyveyl's pipeline cache: one cache for every pipeline of the frame. Use it from any thread
    // (Vulkan synchronizes pipeline caches internally unless created externally synchronized).
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;

    // rhi::DeviceDesc::hostAllocation as the VkAllocationCallbacks Cyveyl gives Vulkan (nullptr
    // without them). Objects Cyveyl destroys must be created with them (a surface returned by
    // SwapchainDesc::createSurface); the host may use them for its own objects.
    const VkAllocationCallbacks* allocationCallbacks = nullptr;
};

[[nodiscard]] VulkanDeviceInfo vulkanDeviceInfo(const rhi::Device& device) noexcept;

// The command buffer a CommandList records into (in the recording state).
[[nodiscard]] VkCommandBuffer vulkanCommandBuffer(const rhi::CommandList& commandList) noexcept;

// After the host recorded its own commands into the command buffer: forgets what Cyveyl had bound
// (pipelines, the bindless descriptor set), so the next Cyveyl command binds them again.
// The render graph's native passes do it themselves.
void invalidateCommandListState(rhi::CommandList& commandList) noexcept;

struct VulkanBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0u; // Cyveyl buffers start at 0; kept for BufferSlice
    VkDeviceSize size = 0u;
    VkDeviceAddress deviceAddress = 0u; // 0 without BufferUsage::DeviceAddress
};

// A buffer of the device, or of the render graph (pass the handle the graph resolved).
[[nodiscard]] Result<VulkanBuffer> vulkanBuffer(const rhi::Device& device, rhi::BufferHandle buffer);

struct VulkanTexture {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE; // every mip and layer
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent3D extent{0u, 0u, 0u};
    u32 mipLevels = 0u;
    u32 arrayLayers = 0u;
    VkImageUsageFlags usage = 0u;
};

// The layout is not part of a texture: it is the one its last barrier left it in. Inside the
// render graph, a native pass receives each texture in the layout its declared access implies
// (graph::NativePassContext).
[[nodiscard]] Result<VulkanTexture> vulkanTexture(const rhi::Device& device,
                                                  rhi::TextureHandle texture);

// Cyngine (CyNTC): an image of the host (virtual texture atlas, transcoded texture) seen as a
// Cyveyl texture, so that Cyveyl's shaders sample it through the bindless heap and its command
// lists and render graph (importTexture) use it. Cyveyl never destroys the image nor the view:
// Device::destroyTexture() / retireTexture() only release the bindless slots (after the frames
// in flight that may use them). The host keeps both alive until then.
struct HostTextureImport {
    VkImage image = VK_NULL_HANDLE;
    // The view the shaders sample (every mip and layer the host wants seen; 2D, 2D array or 3D).
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED; // a format rhi::Format lacks gives Format::Undefined
    VkExtent3D extent{0u, 0u, 1u};
    u32 mipLevels = 1u;
    u32 arrayLayers = 1u;
    // The image's usage. SAMPLED: a bindless sampled slot; STORAGE (one mip): a storage slot.
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    // The layout the image is in whenever Cyveyl's shaders sample it.
    VkImageLayout sampledLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
};

// TextureInfo::bindlessSampledIndex (Device::textureInfo) is the index to put in a material or
// read in a shader.
[[nodiscard]] Result<rhi::TextureHandle> importHostTexture(rhi::Device& device,
                                                           const HostTextureImport& texture);

[[nodiscard]] VkFormat vulkanFormat(rhi::Format format) noexcept;
[[nodiscard]] VkImageLayout vulkanImageLayout(rhi::TextureLayout layout) noexcept;

// Synchronous work outside the frame (uploading a model, reading results back): `record` fills a
// fresh primary command buffer, which is submitted on `queue` and waited for. Thread-safe, from
// any host thread; it creates no thread. The work is ordered after nothing: synchronize with
// frames in flight through Device::waitTimeline() or waitIdle() when it touches their resources.
[[nodiscard]] Status runOnQueue(rhi::Device& device, rhi::QueueType queue,
                                const std::function<void(VkCommandBuffer)>& record);

// Runs `fn` while holding Cyveyl's lock on the VkQueue behind `queue`, for the host's own
// vkQueueSubmit / vkQueueWaitIdle on Cyveyl's queues (Vulkan requires external synchronization).
void withQueueLock(rhi::Device& device, rhi::QueueType queue,
                   const std::function<void(VkQueue)>& fn);

} // namespace cyveyl::interop
