#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/rhi/BindlessHeap.h"
#include "rhi/vulkan/VulkanCommon.h"

#include <mutex>
#include <vector>

namespace cyveyl::rhi::vk {

class VulkanBindlessHeap final : public BindlessHeap {
public:
    VulkanBindlessHeap() = default;
    ~VulkanBindlessHeap() override;

    [[nodiscard]] Status initialize(VkDevice device, const BindlessHeapConfig& requestedConfig,
                                    const VkPhysicalDeviceVulkan12Properties& props12,
                                    bool hasRayQuery, bool usesDescriptorBuffer);
    void shutdown();

    [[nodiscard]] BindlessHeapStats stats() const noexcept override;

    [[nodiscard]] VkDescriptorSetLayout descriptorSetLayout() const noexcept {
        return setLayout_;
    }
    [[nodiscard]] VkPipelineLayout pipelineLayout() const noexcept {
        return pipelineLayout_;
    }
    [[nodiscard]] VkDescriptorSet descriptorSet() const noexcept {
        return descriptorSet_;
    }

    [[nodiscard]] u32 registerStorageBuffer(VkBuffer buffer, VkDeviceSize offset,
                                            VkDeviceSize range);
    void unregisterStorageBuffer(u32 index);

    [[nodiscard]] u32 registerSampledTexture(VkImageView imageView,
                                             VkImageLayout layout =
                                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    void unregisterSampledTexture(u32 index);

    [[nodiscard]] u32 registerStorageTexture(VkImageView imageView);
    void unregisterStorageTexture(u32 index);

    [[nodiscard]] u32 registerSampler(VkSampler sampler);
    void unregisterSampler(u32 index);

    [[nodiscard]] u32 registerAccelerationStructure(VkAccelerationStructureKHR tlas);
    void unregisterAccelerationStructure(u32 index);

private:
    class SlotAllocator {
    public:
        void init(u32 capacity);
        [[nodiscard]] u32 allocate();
        void free(u32 index);
        [[nodiscard]] u32 allocated() const noexcept {
            return allocated_;
        }
        [[nodiscard]] u32 capacity() const noexcept {
            return capacity_;
        }

    private:
        u32 capacity_ = 0u;
        u32 nextIndex_ = 0u;
        u32 allocated_ = 0u;
        std::vector<u32> freeList_;
    };

    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet_ = VK_NULL_HANDLE;
    bool hasRayQuery_ = false;
    bool usesDescriptorBuffer_ = false;

    mutable std::mutex mutex_;
    SlotAllocator storageBufferSlots_;
    SlotAllocator sampledTextureSlots_;
    SlotAllocator storageTextureSlots_;
    SlotAllocator samplerSlots_;
    SlotAllocator accelerationStructureSlots_;
};

} // namespace cyveyl::rhi::vk
