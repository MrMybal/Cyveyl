#pragma once

// Device feature chain: Cyveyl's own structures, merged with what the host asks for
// (DeviceDesc::hostDeviceRequest), kept alive as long as the VkDevice.

#include "cyveyl/rhi/Device.h"
#include "rhi/vulkan/VulkanCommon.h"

#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace cyveyl::rhi::vk {

struct EnabledDeviceFeatures {
    VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features vulkan11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features vulkan12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features vulkan13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceRayQueryFeaturesKHR rayQuery{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructure{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rayTracingPipeline{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    VkPhysicalDeviceMeshShaderFeaturesEXT meshShader{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceClusterAccelerationStructureFeaturesNV clusterAccelerationStructure{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV};
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV invocationReorder{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV};
    VkPhysicalDeviceOpacityMicromapFeaturesEXT opacityMicromap{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR fragmentShadingRate{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperativeMatrix{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    // Only chained when the host asks for Vulkan 1.4 features on a Vulkan 1.4 instance & device.
    VkPhysicalDeviceVulkan14Features vulkan14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};

    // Enabled device extensions (static strings or extensionStorage).
    std::vector<const char*> extensionNames;
    std::deque<std::string> extensionStorage;

    // Initializes the chain features2 -> vulkan11 -> vulkan12 -> vulkan13.
    void beginChain() noexcept;
    // Links a structure at the tail of the chain. size == 0: a host structure Cyveyl does not know
    // (never merged nor limited to the device's support).
    void append(void* structure, usize size);
    [[nodiscard]] VkBaseOutStructure* find(VkStructureType sType) const noexcept;
    [[nodiscard]] bool extensionEnabled(const char* name) const noexcept;
    [[nodiscard]] const void* chainHead() const noexcept { return &features2; }

    struct Linked {
        VkBaseOutStructure* structure = nullptr;
        usize size = 0u;
    };
    std::vector<Linked> linked; // after vulkan13
    std::vector<std::unique_ptr<u8[]>> ownedCopies;

private:
    void** tail_ = nullptr;
};

// Feature structures are an sType/pNext header followed by VkBool32 members only. Both arguments
// are complete structures of the same type, structSize bytes long (their tail padding included).
void orFeatureBools(void* dst, const void* src, usize structSize) noexcept;
void andFeatureBools(void* dst, const void* mask, usize structSize) noexcept;

struct HostMergeContext {
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    const std::vector<VkExtensionProperties>* deviceExtensions = nullptr;
    bool allowVulkan14 = false;
    bool disableCooperativeVector = false;
};

struct HostMergeReport {
    std::vector<std::string> missingExtensions;  // asked for, the device does not have them
    // asked for, refused: disableCooperativeVector, or a presentation extension without
    // VK_KHR_swapchain (headless device) / present_wait without present_id
    std::vector<std::string> refusedExtensions;
    std::vector<std::string> droppedStructures;  // their extension or API version is not enabled
    u32 unknownStructures = 0u;
};

// Merges the host's request into `features` (whose chain Cyveyl already built), then limits every
// known structure to what the device supports.
HostMergeReport mergeHostDeviceRequest(const HostDeviceRequest& request, const HostMergeContext& ctx,
                                       EnabledDeviceFeatures& features);

// The feature-structure step of mergeHostDeviceRequest(), without the limit to the device's
// support: no Vulkan call (ctx.physicalDevice is not used), so the tests run it without a device.
void mergeHostFeatureStructures(const HostDeviceRequest& request, const HostMergeContext& ctx,
                                EnabledDeviceFeatures& features, HostMergeReport& report);

} // namespace cyveyl::rhi::vk
