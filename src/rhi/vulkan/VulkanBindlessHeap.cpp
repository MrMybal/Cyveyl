#include "rhi/vulkan/VulkanBindlessHeap.h"

#include "rhi/vulkan/AdrenoSpirv.h"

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

namespace {

u32 clampCount(u32 requested, u32 setLimit, u32 stageLimit) {
    u32 v = requested;
    if (setLimit > 0u) {
        v = std::min(v, setLimit);
    }
    if (stageLimit > 0u) {
        v = std::min(v, stageLimit);
    }
    return std::max(1u, v);
}

} // namespace

Status VulkanBindlessHeap::initialize(VkDevice device, const BindlessHeapConfig& requestedConfig,
                                      const BindlessHeapLimits& limits,
                                      const BindlessHeapFeatures& features,
                                      const VkAllocationCallbacks* allocationCallbacks) {
    shutdown();
    device_ = device;
    allocCallbacks_ = allocationCallbacks;
    hasAccelerationStructures_ = features.hasAccelerationStructures;
    auto bindingFor = [&](u32 binding) {
        return features.accelerationStructuresFirst ? spirv::accelerationStructuresFirstBinding(binding)
                                                    : binding;
    };
    storageBuffersBinding_ = bindingFor(kBindlessStorageBuffersBinding);
    sampledTexturesBinding_ = bindingFor(kBindlessSampledTexturesBinding);
    storageTexturesBinding_ = bindingFor(kBindlessStorageTexturesBinding);
    samplersBinding_ = bindingFor(kBindlessSamplersBinding);
    accelerationStructuresBinding_ = bindingFor(kBindlessAccelerationStructuresBinding);

    u32 maxStorageBuffers = clampCount(requestedConfig.maxStorageBuffers,
                                       limits.maxSetStorageBuffers, limits.maxStageStorageBuffers);
    u32 maxSampledTextures = clampCount(requestedConfig.maxSampledTextures,
                                        limits.maxSetSampledImages, limits.maxStageSampledImages);
    u32 maxStorageTextures = clampCount(requestedConfig.maxStorageTextures,
                                        limits.maxSetStorageImages, limits.maxStageStorageImages);
    const u32 maxSamplers =
        clampCount(requestedConfig.maxSamplers, limits.maxSetSamplers, limits.maxStageSamplers);
    const u32 maxAccelStructs =
        hasAccelerationStructures_
            ? clampCount(requestedConfig.maxAccelerationStructures,
                         limits.maxSetAccelerationStructures,
                         limits.maxStageAccelerationStructures)
            : 0u;

    // Every binding is visible to every stage (VK_SHADER_STAGE_ALL): storage buffers, sampled and
    // storage images all count against maxPerStage(UpdateAfterBind)Resources. Scale them down
    // proportionally when the sum does not fit.
    if (limits.maxPerStageResources > 0u) {
        const u64 total = static_cast<u64>(maxStorageBuffers) + maxSampledTextures +
                          maxStorageTextures;
        if (total > limits.maxPerStageResources) {
            const f64 scale = static_cast<f64>(limits.maxPerStageResources) /
                              static_cast<f64>(total);
            maxStorageBuffers = std::max(1u, static_cast<u32>(maxStorageBuffers * scale));
            maxSampledTextures = std::max(1u, static_cast<u32>(maxSampledTextures * scale));
            maxStorageTextures = std::max(1u, static_cast<u32>(maxStorageTextures * scale));
        }
    }

    storageBufferSlots_.init(maxStorageBuffers);
    sampledTextureSlots_.init(maxSampledTextures);
    storageTextureSlots_.init(maxStorageTextures);
    samplerSlots_.init(maxSamplers);
    accelerationStructureSlots_.init(maxAccelStructs);

    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorBindingFlags> bindingFlags;
    std::vector<VkDescriptorPoolSize> poolSizes;
    bool anyUpdateAfterBind = false;

    auto flagsFor = [&](bool updateAfterBind) -> VkDescriptorBindingFlags {
        VkDescriptorBindingFlags f = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        if (updateAfterBind) {
            f |= VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
            anyUpdateAfterBind = true;
        }
        if (features.updateUnusedWhilePending) {
            f |= VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
        }
        return f;
    };

    // Binding 0: Storage Buffers
    bindings.push_back(VkDescriptorSetLayoutBinding{
        storageBuffersBinding_,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        maxStorageBuffers,
        VK_SHADER_STAGE_ALL,
        nullptr,
    });
    bindingFlags.push_back(flagsFor(features.storageBufferUpdateAfterBind));
    poolSizes.push_back(VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, maxStorageBuffers});

    // Binding 1: Sampled Textures
    bindings.push_back(VkDescriptorSetLayoutBinding{
        sampledTexturesBinding_,
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        maxSampledTextures,
        VK_SHADER_STAGE_ALL,
        nullptr,
    });
    bindingFlags.push_back(flagsFor(features.sampledImageUpdateAfterBind));
    poolSizes.push_back(VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, maxSampledTextures});

    // Binding 2: Storage Textures
    bindings.push_back(VkDescriptorSetLayoutBinding{
        storageTexturesBinding_,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        maxStorageTextures,
        VK_SHADER_STAGE_ALL,
        nullptr,
    });
    bindingFlags.push_back(flagsFor(features.storageImageUpdateAfterBind));
    poolSizes.push_back(VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, maxStorageTextures});

    // Binding 3: Samplers (UPDATE_AFTER_BIND for samplers is gated by the sampled-image feature)
    bindings.push_back(VkDescriptorSetLayoutBinding{
        samplersBinding_,
        VK_DESCRIPTOR_TYPE_SAMPLER,
        maxSamplers,
        VK_SHADER_STAGE_ALL,
        nullptr,
    });
    bindingFlags.push_back(flagsFor(features.sampledImageUpdateAfterBind));
    poolSizes.push_back(VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLER, maxSamplers});

    // Binding 4: Acceleration Structures (always present when acceleration structures are enabled;
    // UPDATE_AFTER_BIND only when descriptorBindingAccelerationStructureUpdateAfterBind is enabled)
    if (hasAccelerationStructures_ && maxAccelStructs > 0u) {
        bindings.push_back(VkDescriptorSetLayoutBinding{
            accelerationStructuresBinding_,
            VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
            maxAccelStructs,
            VK_SHADER_STAGE_ALL,
            nullptr,
        });
        bindingFlags.push_back(flagsFor(features.accelerationStructureUpdateAfterBind));
        poolSizes.push_back(VkDescriptorPoolSize{
            VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, maxAccelStructs});
    } else {
        hasAccelerationStructures_ = false;
    }

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagsInfo.bindingCount = static_cast<u32>(bindingFlags.size());
    flagsInfo.pBindingFlags = bindingFlags.data();

    VkDescriptorSetLayoutCreateInfo layoutInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.pNext = &flagsInfo;
    layoutInfo.flags =
        anyUpdateAfterBind ? static_cast<VkDescriptorSetLayoutCreateFlags>(
                                 VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT)
                           : 0u;
    layoutInfo.bindingCount = static_cast<u32>(bindings.size());
    layoutInfo.pBindings = bindings.data();

    VkResult res = vkCreateDescriptorSetLayout(device_, &layoutInfo, allocCallbacks_, &setLayout_);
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

    res = vkCreatePipelineLayout(device_, &pipelineLayoutInfo, allocCallbacks_, &pipelineLayout_);
    if (res != VK_SUCCESS) {
        shutdown();
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                             "vkCreatePipelineLayout(BindlessHeap)");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_PIPELINE_LAYOUT,
                    reinterpret_cast<u64>(pipelineLayout_), "Cyveyl.GlobalPipelineLayout");

    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = anyUpdateAfterBind ? static_cast<VkDescriptorPoolCreateFlags>(
                                           VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT)
                                     : 0u;
    poolInfo.maxSets = 1u;
    poolInfo.poolSizeCount = static_cast<u32>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();

    res = vkCreateDescriptorPool(device_, &poolInfo, allocCallbacks_, &descriptorPool_);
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
        vkDestroyDescriptorPool(device_, descriptorPool_, allocCallbacks_);
        descriptorPool_ = VK_NULL_HANDLE;
        descriptorSet_ = VK_NULL_HANDLE;
    }
    if (pipelineLayout_ != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device_, pipelineLayout_, allocCallbacks_);
        pipelineLayout_ = VK_NULL_HANDLE;
    }
    if (setLayout_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, setLayout_, allocCallbacks_);
        setLayout_ = VK_NULL_HANDLE;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    fallbackBuffer_ = VK_NULL_HANDLE;
    fallbackBufferRange_ = 0ull;
    fallbackSampledView_ = VK_NULL_HANDLE;
    fallbackStorageView_ = VK_NULL_HANDLE;
    fallbackSampler_ = VK_NULL_HANDLE;
    fallbackAccelerationStructure_ = VK_NULL_HANDLE;
    mirrorSlotZero_ = false;
    slotZeroSource_ = kInvalidBindlessIndex;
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
    // The heap is built on classic descriptor sets (VK_EXT_descriptor_buffer is not used).
    s.usesDescriptorBuffer = false;
    return s;
}

void VulkanBindlessHeap::setFallbackDescriptors(VkBuffer storageBuffer,
                                                VkDeviceSize storageBufferRange,
                                                VkImageView sampledView,
                                                VkImageLayout sampledLayout,
                                                VkImageView storageView, VkSampler sampler,
                                                VkAccelerationStructureKHR accelerationStructure) {
    std::lock_guard<std::mutex> lock(mutex_);
    fallbackBuffer_ = storageBuffer;
    fallbackBufferRange_ = storageBufferRange;
    fallbackSampledView_ = sampledView;
    fallbackSampledLayout_ = sampledLayout;
    fallbackStorageView_ = storageView;
    fallbackSampler_ = sampler;
    fallbackAccelerationStructure_ = accelerationStructure;
    if (mirrorSlotZero_ && slotZeroSource_ == kInvalidBindlessIndex) {
        writeFallbackLocked(BindlessSlotKind::AccelerationStructure, 0u);
    }
}

void VulkanBindlessHeap::mirrorAccelerationStructuresInSlotZero() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!hasAccelerationStructures_ || mirrorSlotZero_ || accelerationStructureSlots_.allocated() != 0u) {
        return;
    }
    if (accelerationStructureSlots_.allocate() != 0u) {
        return; // nothing was allocated: the first slot handed out is 0
    }
    mirrorSlotZero_ = true;
    writeFallbackLocked(BindlessSlotKind::AccelerationStructure, 0u);
}

void VulkanBindlessHeap::writeStorageBufferLocked(u32 index, VkBuffer buffer, VkDeviceSize offset,
                                                  VkDeviceSize range) {
    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = buffer;
    bufInfo.offset = offset;
    bufInfo.range = range;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptorSet_;
    write.dstBinding = storageBuffersBinding_;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufInfo;
    vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
}

void VulkanBindlessHeap::writeImageLocked(u32 binding, VkDescriptorType type, u32 index,
                                          VkImageView view, VkImageLayout layout) {
    VkDescriptorImageInfo imgInfo{};
    imgInfo.sampler = VK_NULL_HANDLE;
    imgInfo.imageView = view;
    imgInfo.imageLayout = layout;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptorSet_;
    write.dstBinding = binding;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = type;
    write.pImageInfo = &imgInfo;
    vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
}

void VulkanBindlessHeap::writeSamplerLocked(u32 index, VkSampler sampler) {
    VkDescriptorImageInfo imgInfo{};
    imgInfo.sampler = sampler;
    imgInfo.imageView = VK_NULL_HANDLE;
    imgInfo.imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptorSet_;
    write.dstBinding = samplersBinding_;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    write.pImageInfo = &imgInfo;
    vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
}

void VulkanBindlessHeap::writeAccelerationStructureLocked(u32 index,
                                                          VkAccelerationStructureKHR as) {
    VkWriteDescriptorSetAccelerationStructureKHR asInfo{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    asInfo.accelerationStructureCount = 1u;
    asInfo.pAccelerationStructures = &as;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.pNext = &asInfo;
    write.dstSet = descriptorSet_;
    write.dstBinding = accelerationStructuresBinding_;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
}

void VulkanBindlessHeap::writeFallbackLocked(BindlessSlotKind kind, u32 index) {
    if (descriptorSet_ == VK_NULL_HANDLE) {
        return;
    }
    switch (kind) {
    case BindlessSlotKind::StorageBuffer:
        if (fallbackBuffer_ != VK_NULL_HANDLE) {
            writeStorageBufferLocked(index, fallbackBuffer_, 0ull, fallbackBufferRange_);
        }
        break;
    case BindlessSlotKind::SampledTexture:
        if (fallbackSampledView_ != VK_NULL_HANDLE) {
            writeImageLocked(sampledTexturesBinding_, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                             index, fallbackSampledView_, fallbackSampledLayout_);
        }
        break;
    case BindlessSlotKind::StorageTexture:
        if (fallbackStorageView_ != VK_NULL_HANDLE) {
            writeImageLocked(storageTexturesBinding_, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             index, fallbackStorageView_, VK_IMAGE_LAYOUT_GENERAL);
        }
        break;
    case BindlessSlotKind::Sampler:
        if (fallbackSampler_ != VK_NULL_HANDLE) {
            writeSamplerLocked(index, fallbackSampler_);
        }
        break;
    case BindlessSlotKind::AccelerationStructure:
        if (hasAccelerationStructures_ && fallbackAccelerationStructure_ != VK_NULL_HANDLE) {
            writeAccelerationStructureLocked(index, fallbackAccelerationStructure_);
        }
        break;
    }
}

u32 VulkanBindlessHeap::registerStorageBuffer(VkBuffer buffer, VkDeviceSize offset,
                                              VkDeviceSize range) {
    std::lock_guard<std::mutex> lock(mutex_);
    const u32 index = storageBufferSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }
    writeStorageBufferLocked(index, buffer, offset, range);
    return index;
}

u32 VulkanBindlessHeap::registerSampledTexture(VkImageView imageView, VkImageLayout layout) {
    std::lock_guard<std::mutex> lock(mutex_);
    const u32 index = sampledTextureSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }
    writeImageLocked(sampledTexturesBinding_, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, index,
                     imageView, layout);
    return index;
}

u32 VulkanBindlessHeap::registerStorageTexture(VkImageView imageView) {
    std::lock_guard<std::mutex> lock(mutex_);
    const u32 index = storageTextureSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }
    writeImageLocked(storageTexturesBinding_, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, index,
                     imageView, VK_IMAGE_LAYOUT_GENERAL);
    return index;
}

u32 VulkanBindlessHeap::registerSampler(VkSampler sampler) {
    std::lock_guard<std::mutex> lock(mutex_);
    const u32 index = samplerSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }
    writeSamplerLocked(index, sampler);
    return index;
}

u32 VulkanBindlessHeap::registerAccelerationStructure(VkAccelerationStructureKHR tlas) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!hasAccelerationStructures_ || tlas == VK_NULL_HANDLE) {
        return kInvalidBindlessIndex;
    }
    const u32 index = accelerationStructureSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }
    writeAccelerationStructureLocked(index, tlas);
    if (mirrorSlotZero_) {
        writeAccelerationStructureLocked(0u, tlas);
        slotZeroSource_ = index;
    }
    return index;
}

u32 VulkanBindlessHeap::reserveSampledTexture() {
    std::lock_guard<std::mutex> lock(mutex_);
    const u32 index = sampledTextureSlots_.allocate();
    if (index == kInvalidBindlessIndex) {
        return kInvalidBindlessIndex;
    }
    writeFallbackLocked(BindlessSlotKind::SampledTexture, index);
    return index;
}

void VulkanBindlessHeap::writeSampledTexture(u32 index, VkImageView imageView,
                                             VkImageLayout layout) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index == kInvalidBindlessIndex || index >= sampledTextureSlots_.capacity()) {
        return;
    }
    writeImageLocked(sampledTexturesBinding_, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, index,
                     imageView, layout);
}

void VulkanBindlessHeap::releaseSlot(BindlessSlotKind kind, u32 index) {
    if (index == kInvalidBindlessIndex) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    SlotAllocator* alloc = nullptr;
    switch (kind) {
    case BindlessSlotKind::StorageBuffer:
        alloc = &storageBufferSlots_;
        break;
    case BindlessSlotKind::SampledTexture:
        alloc = &sampledTextureSlots_;
        break;
    case BindlessSlotKind::StorageTexture:
        alloc = &storageTextureSlots_;
        break;
    case BindlessSlotKind::Sampler:
        alloc = &samplerSlots_;
        break;
    case BindlessSlotKind::AccelerationStructure:
        alloc = &accelerationStructureSlots_;
        break;
    }
    if (alloc == nullptr || index >= alloc->capacity()) {
        return;
    }
    if (kind == BindlessSlotKind::AccelerationStructure && mirrorSlotZero_) {
        if (index == 0u) {
            return; // the reserved slot is never released
        }
        if (index == slotZeroSource_) {
            writeFallbackLocked(kind, 0u);
            slotZeroSource_ = kInvalidBindlessIndex;
        }
    }
    writeFallbackLocked(kind, index);
    alloc->free(index);
}

} // namespace cyveyl::rhi::vk
