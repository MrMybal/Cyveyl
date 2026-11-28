#include "rhi/vulkan/VulkanBindlessHeap.h"

#include <algorithm>
#include <array>

namespace cyveyl::rhi::vk {

void VulkanBindlessHeap::SlotAllocator::init(u32 capacity) {
    capacity_ = capacity;
    nextIndex_ = 0u;
    allocated_ = 0u;
    freeList_.clear();
}

u32 VulkanBindlessHeap::SlotAllocator::allocate() {
    if (!freeList_.empty()) {
        const u32 idx = freeList_.back();
        freeList_.pop_back();
        ++allocated_;
        return idx;
    }
    if (nextIndex_ >= capacity_) {
        return kInvalidBindlessIndex;
    }
    ++allocated_;
    return nextIndex_++;
}

void VulkanBindlessHeap::SlotAllocator::free(u32 index) {
    if (index == kInvalidBindlessIndex || index >= capacity_) {
        return;
    }
    freeList_.push_back(index);
    if (allocated_ > 0u) {
        --allocated_;
    }
}

VulkanBindlessHeap::~VulkanBindlessHeap() {
    shutdown();
}

Status VulkanBindlessHeap::initialize(VkDevice device, const BindlessHeapConfig& requestedConfig,
                                      const VkPhysicalDeviceVulkan12Properties& props12,
                                      bool hasRayQuery, bool usesDescriptorBuffer) {
    shutdown();
    device_ = device;
    hasRayQuery_ = hasRayQuery;
    usesDescriptorBuffer_ = usesDescriptorBuffer;

    const u32 maxStorageBuffers = std::max(
        1u, std::min(requestedConfig.maxStorageBuffers,
                     std::min(props12.maxDescriptorSetUpdateAfterBindStorageBuffers,
                              props12.maxPerStageDescriptorUpdateAfterBindStorageBuffers) /
                         2u));
    const u32 maxSampledTextures = std::max(
        1u, std::min(requestedConfig.maxSampledTextures,
                     std::min(props12.maxDescriptorSetUpdateAfterBindSampledImages,
                              props12.maxPerStageDescriptorUpdateAfterBindSampledImages) /
                         2u));
    const u32 maxStorageTextures = std::max(
        1u, std::min(requestedConfig.maxStorageTextures,
                     std::min(props12.maxDescriptorSetUpdateAfterBindStorageImages,
                              props12.maxPerStageDescriptorUpdateAfterBindStorageImages) /
                         2u));
    const u32 maxSamplers = std::max(
        1u, std::min(requestedConfig.maxSamplers,
                     std::min(props12.maxDescriptorSetUpdateAfterBindSamplers,
                              props12.maxPerStageDescriptorUpdateAfterBindSamplers) /
                         2u));
    const u32 maxAccelStructs = hasRayQuery ? std::max(1u, requestedConfig.maxAccelerationStructures) : 0u;

    storageBufferSlots_.init(maxStorageBuffers);
    sampledTextureSlots_.init(maxSampledTextures);
    storageTextureSlots_.init(maxStorageTextures);
    samplerSlots_.init(maxSamplers);
    accelerationStructureSlots_.init(maxAccelStructs);

    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorBindingFlags> bindingFlags;
    std::vector<VkDescriptorPoolSize> poolSizes;

    const VkDescriptorBindingFlags commonFlags =
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;

    // Binding 0: Storage Buffers
    bindings.push_back(VkDescriptorSetLayoutBinding{
        kBindlessStorageBuffersBinding,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        maxStorageBuffers,
        VK_SHADER_STAGE_ALL,
        nullptr,
    });
    bindingFlags.push_back(commonFlags);
    poolSizes.push_back(VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, maxStorageBuffers});

    // Binding 1: Sampled Textures
    bindings.push_back(VkDescriptorSetLayoutBinding{
        kBindlessSampledTexturesBinding,
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        maxSampledTextures,
        VK_SHADER_STAGE_ALL,
        nullptr,
    });
    bindingFlags.push_back(commonFlags);
    poolSizes.push_back(VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, maxSampledTextures});

    // Binding 2: Storage Textures
    bindings.push_back(VkDescriptorSetLayoutBinding{
        kBindlessStorageTexturesBinding,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        maxStorageTextures,
        VK_SHADER_STAGE_ALL,
        nullptr,
    });
    bindingFlags.push_back(commonFlags);
    poolSizes.push_back(VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, maxStorageTextures});

    // Binding 3: Samplers
    bindings.push_back(VkDescriptorSetLayoutBinding{
        kBindlessSamplersBinding,
        VK_DESCRIPTOR_TYPE_SAMPLER,
        maxSamplers,
        VK_SHADER_STAGE_ALL,
        nullptr,
    });
    bindingFlags.push_back(commonFlags);
    poolSizes.push_back(VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLER, maxSamplers});

    // Binding 4: Acceleration Structures (only if VK_KHR_ray_query / acceleration_structure enabled)
    if (hasRayQuery && maxAccelStructs > 0u) {
        bindings.push_back(VkDescriptorSetLayoutBinding{
            kBindlessAccelerationStructuresBinding,
            VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
            maxAccelStructs,
            VK_SHADER_STAGE_ALL,
            nullptr,
        });
        bindingFlags.push_back(commonFlags);
        poolSizes.push_back(VkDescriptorPoolSize{
            VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, maxAccelStructs});
    }

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagsInfo.bindingCount = static_cast<u32>(bindingFlags.size());
    flagsInfo.pBindingFlags = bindingFlags.data();

    VkDescriptorSetLayoutCreateInfo layoutInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.pNext = &flagsInfo;
    layoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layoutInfo.bindingCount = static_cast<u32>(bindings.size());
    layoutInfo.pBindings = bindings.data();

    VkResult res = vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr, &setLayout_);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                             "vkCreateDescriptorSetLayout(BindlessHeap)");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                    reinterpret_cast<u64>(setLayout_), "Cyveyl.BindlessSetLayout");

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_ALL;
    pushRange.offset = 0u;
    pushRange.size = kMaxPushConstantBytes;

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayoutInfo.setLayoutCount = 1u;
    pipelineLayoutInfo.pSetLayouts = &setLayout_;
    pipelineLayoutInfo.pushConstantRangeCount = 1u;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;

    res = vkCreatePipelineLayout(device_, &pipelineLayoutInfo, nullptr, &pipelineLayout_);
    if (res != VK_SUCCESS) {
        shutdown();
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                             "vkCreatePipelineLayout(BindlessHeap)");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_PIPELINE_LAYOUT,
                    reinterpret_cast<u64>(pipelineLayout_), "Cyveyl.GlobalPipelineLayout");

    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    poolInfo.maxSets = 1u;
    poolInfo.poolSizeCount = static_cast<u32>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();

    res = vkCreateDescriptorPool(device_, &poolInfo, nullptr, &descriptorPool_);
    if (res != VK_SUCCESS) {
        shutdown();
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                             "vkCreateDescriptorPool(BindlessHeap)");
    }

    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = descriptorPool_;
    allocInfo.descriptorSetCount = 1u;
    allocInfo.pSetLayouts = &setLayout_;

    res = vkAllocateDescriptorSets(device_, &allocInfo, &descriptorSet_);
    if (res != VK_SUCCESS) {
        shutdown();
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                             "vkAllocateDescriptorSets(BindlessHeap)");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_DESCRIPTOR_SET,
                    reinterpret_cast<u64>(descriptorSet_), "Cyveyl.BindlessDescriptorSet");

    return Status::ok();
}

void VulkanBindlessHeap::shutdown() {
    if (device_ == VK_NULL_HANDLE) {
        return;
    }
    if (descriptorPool_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
        descriptorPool_ = VK_NULL_HANDLE;
        descriptorSet_ = VK_NULL_HANDLE;
    }
    if (pipelineLayout_ != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
        pipelineLayout_ = VK_NULL_HANDLE;
    }
    if (setLayout_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
        setLayout_ = VK_NULL_HANDLE;
    }
    device_ = VK_NULL_HANDLE;
}

BindlessHeapStats VulkanBindlessHeap::stats() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    BindlessHeapStats s{};
    s.allocatedStorageBuffers = storageBufferSlots_.allocated();
    s.capacityStorageBuffers = storageBufferSlots_.capacity();
    s.allocatedSampledTextures = sampledTextureSlots_.allocated();
    s.capacitySampledTextures = sampledTextureSlots_.capacity();
    s.allocatedStorageTextures = storageTextureSlots_.allocated();
    s.capacityStorageTextures = storageTextureSlots_.capacity();
    s.allocatedSamplers = samplerSlots_.allocated();
    s.capacitySamplers = samplerSlots_.capacity();
    s.allocatedAccelerationStructures = accelerationStructureSlots_.allocated();
    s.capacityAccelerationStructures = accelerationStructureSlots_.capacity();
    s.usesDescriptorBuffer = usesDescriptorBuffer_;
    return s;
}

u32 VulkanBindlessHeap::registerStorageBuffer(VkBuffer buffer, VkDeviceSize offset,
                                              VkDeviceSize range) {
    std::lock_guard<std::mutex> lock(mutex_);
    const u32 index = storageBufferSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }

    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = buffer;
    bufInfo.offset = offset;
    bufInfo.range = range;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptorSet_;
    write.dstBinding = kBindlessStorageBuffersBinding;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufInfo;

    vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
    return index;
}

void VulkanBindlessHeap::unregisterStorageBuffer(u32 index) {
    std::lock_guard<std::mutex> lock(mutex_);
    storageBufferSlots_.free(index);
}

u32 VulkanBindlessHeap::registerSampledTexture(VkImageView imageView, VkImageLayout layout) {
    std::lock_guard<std::mutex> lock(mutex_);
    const u32 index = sampledTextureSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }

    VkDescriptorImageInfo imgInfo{};
    imgInfo.sampler = VK_NULL_HANDLE;
    imgInfo.imageView = imageView;
    imgInfo.imageLayout = layout;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptorSet_;
    write.dstBinding = kBindlessSampledTexturesBinding;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &imgInfo;

    vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
    return index;
}

void VulkanBindlessHeap::unregisterSampledTexture(u32 index) {
    std::lock_guard<std::mutex> lock(mutex_);
    sampledTextureSlots_.free(index);
}

u32 VulkanBindlessHeap::registerStorageTexture(VkImageView imageView) {
    std::lock_guard<std::mutex> lock(mutex_);
    const u32 index = storageTextureSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }

    VkDescriptorImageInfo imgInfo{};
    imgInfo.sampler = VK_NULL_HANDLE;
    imgInfo.imageView = imageView;
    imgInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptorSet_;
    write.dstBinding = kBindlessStorageTexturesBinding;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &imgInfo;

    vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
    return index;
}

void VulkanBindlessHeap::unregisterStorageTexture(u32 index) {
    std::lock_guard<std::mutex> lock(mutex_);
    storageTextureSlots_.free(index);
}

u32 VulkanBindlessHeap::registerSampler(VkSampler sampler) {
    std::lock_guard<std::mutex> lock(mutex_);
    const u32 index = samplerSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }

    VkDescriptorImageInfo imgInfo{};
    imgInfo.sampler = sampler;
    imgInfo.imageView = VK_NULL_HANDLE;
    imgInfo.imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptorSet_;
    write.dstBinding = kBindlessSamplersBinding;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    write.pImageInfo = &imgInfo;

    vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
    return index;
}

void VulkanBindlessHeap::unregisterSampler(u32 index) {
    std::lock_guard<std::mutex> lock(mutex_);
    samplerSlots_.free(index);
}

u32 VulkanBindlessHeap::registerAccelerationStructure(VkAccelerationStructureKHR tlas) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!hasRayQuery_ || tlas == VK_NULL_HANDLE) {
        return kInvalidBindlessIndex;
    }
    const u32 index = accelerationStructureSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }

    VkWriteDescriptorSetAccelerationStructureKHR asInfo{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    asInfo.accelerationStructureCount = 1u;
    asInfo.pAccelerationStructures = &tlas;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.pNext = &asInfo;
    write.dstSet = descriptorSet_;
    write.dstBinding = kBindlessAccelerationStructuresBinding;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;

    vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
    return index;
}

void VulkanBindlessHeap::unregisterAccelerationStructure(u32 index) {
    std::lock_guard<std::mutex> lock(mutex_);
    accelerationStructureSlots_.free(index);
}

} // namespace cyveyl::rhi::vk
