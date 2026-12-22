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
    std::vector<VkDescriptorPoolSize>& poolSizes = poolSizes_;
    poolSizes.clear();
    bool& anyUpdateAfterBind = updateAfterBind_;
    anyUpdateAfterBind = false;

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

    u64 descriptorsPerSet = 0ull;
    for (const VkDescriptorPoolSize& size : poolSizes) {
        descriptorsPerSet += size.descriptorCount;
    }
    maxSets_ = kMaxSets;
    if (updateAfterBind_ && limits.maxDescriptorsInAllPools > 0u) {
        maxSets_ = static_cast<u32>(std::clamp<u64>(
            limits.maxDescriptorsInAllPools / descriptorsPerSet, 1ull, kMaxSets));
    }
    DescriptorSet first{};
    res = createSet(first);
    if (res != VK_SUCCESS) {
        shutdown();
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                             "vkAllocateDescriptorSets(BindlessHeap)");
    }
    sets_.push_back(std::move(first));
    currentSet_ = 0u;
    return Status::ok();
}

VkResult VulkanBindlessHeap::createSet(DescriptorSet& out) {
    // A pool per set: one more can be made at any time.
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = updateAfterBind_ ? static_cast<VkDescriptorPoolCreateFlags>(
                                            VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT)
                                      : 0u;
    poolInfo.maxSets = 1u;
    poolInfo.poolSizeCount = static_cast<u32>(poolSizes_.size());
    poolInfo.pPoolSizes = poolSizes_.data();
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkResult res = vkCreateDescriptorPool(device_, &poolInfo, allocCallbacks_, &pool);
    if (res != VK_SUCCESS) {
        return res;
    }
    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = pool;
    allocInfo.descriptorSetCount = 1u;
    allocInfo.pSetLayouts = &setLayout_;
    res = vkAllocateDescriptorSets(device_, &allocInfo, &out.set);
    if (res != VK_SUCCESS) {
        vkDestroyDescriptorPool(device_, pool, allocCallbacks_);
        return res;
    }
    out.pool = pool;
    setVkObjectName(device_, VK_OBJECT_TYPE_DESCRIPTOR_SET, reinterpret_cast<u64>(out.set),
                    "Cyveyl.BindlessDescriptorSet");
    return VK_SUCCESS;
}

bool VulkanBindlessHeap::addSetLocked() {
    if (sets_.size() >= maxSets_) {
        return false;
    }
    DescriptorSet added{};
    if (createSet(added) != VK_SUCCESS) {
        maxSets_ = static_cast<u32>(sets_.size()); // not tried again at every texture
        return false;
    }
    std::vector<VkCopyDescriptorSet> copies;
    const auto copy = [&](u32 binding, const SlotAllocator& slots) {
        if (slots.used() == 0u) {
            return;
        }
        VkCopyDescriptorSet c{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
        c.srcSet = sets_[currentSet_].set;
        c.srcBinding = binding;
        c.dstSet = added.set;
        c.dstBinding = binding;
        c.descriptorCount = slots.used();
        copies.push_back(c);
    };
    copy(storageBuffersBinding_, storageBufferSlots_);
    copy(sampledTexturesBinding_, sampledTextureSlots_);
    copy(storageTexturesBinding_, storageTextureSlots_);
    copy(samplersBinding_, samplerSlots_);
    if (hasAccelerationStructures_) {
        copy(accelerationStructuresBinding_, accelerationStructureSlots_);
    }
    vkUpdateDescriptorSets(device_, 0u, nullptr, static_cast<u32>(copies.size()), copies.data());
    sets_.push_back(std::move(added));
    return true;
}

void VulkanBindlessHeap::shutdown() {
    if (device_ == VK_NULL_HANDLE) {
        return;
    }
    for (const DescriptorSet& s : sets_) {
        vkDestroyDescriptorPool(device_, s.pool, allocCallbacks_);
    }
    sets_.clear();
    currentSet_ = 0u;
    freshSlots_.clear();
    submittedLists_ = 0ull;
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

void VulkanBindlessHeap::writeEverySetLocked(VkWriteDescriptorSet& write) {
    for (DescriptorSet& s : sets_) {
        write.dstSet = s.set;
        vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
        if (write.dstBinding == sampledTexturesBinding_ && !s.missed.empty()) {
            // Every set holds the same again: nothing older may come back into this one.
            std::erase_if(s.missed, [&](const SampledWrite& w) {
                return w.slot == write.dstArrayElement;
            });
        }
    }
}

void VulkanBindlessHeap::writeSampledLocked(VkDescriptorSet set, const SampledWrite& w) {
    VkDescriptorImageInfo imgInfo{};
    imgInfo.imageView = w.view;
    imgInfo.imageLayout = w.layout;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = sampledTexturesBinding_;
    write.dstArrayElement = w.slot;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &imgInfo;
    vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
}

VkDescriptorSet VulkanBindlessHeap::bindSet(u32& setIndex) {
    std::lock_guard<std::mutex> lock(mutex_);
    setIndex = currentSet_;
    ++sets_[currentSet_].recording;
    return sets_[currentSet_].set;
}

VkDescriptorSet VulkanBindlessHeap::set(u32 setIndex) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sets_[setIndex].set;
}

void VulkanBindlessHeap::submitSet(u32 setIndex, QueueType queue, u64 value) {
    std::lock_guard<std::mutex> lock(mutex_);
    DescriptorSet& s = sets_[setIndex];
    --s.recording;
    // Should the submission fail, the queue's next one signals this value.
    s.lastUse[static_cast<usize>(queue)] = value;
    ++submittedLists_;
}

void VulkanBindlessHeap::abandonSet(u32 setIndex) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (setIndex < sets_.size()) {
        --sets_[setIndex].recording;
    }
}

void VulkanBindlessHeap::writeStorageBufferLocked(u32 index, VkBuffer buffer, VkDeviceSize offset,
                                                  VkDeviceSize range) {
    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = buffer;
    bufInfo.offset = offset;
    bufInfo.range = range;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstBinding = storageBuffersBinding_;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufInfo;
    writeEverySetLocked(write);
}

void VulkanBindlessHeap::writeImageLocked(u32 binding, VkDescriptorType type, u32 index,
                                          VkImageView view, VkImageLayout layout) {
    VkDescriptorImageInfo imgInfo{};
    imgInfo.sampler = VK_NULL_HANDLE;
    imgInfo.imageView = view;
    imgInfo.imageLayout = layout;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstBinding = binding;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = type;
    write.pImageInfo = &imgInfo;
    writeEverySetLocked(write);
}

void VulkanBindlessHeap::writeSamplerLocked(u32 index, VkSampler sampler) {
    VkDescriptorImageInfo imgInfo{};
    imgInfo.sampler = sampler;
    imgInfo.imageView = VK_NULL_HANDLE;
    imgInfo.imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstBinding = samplersBinding_;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    write.pImageInfo = &imgInfo;
    writeEverySetLocked(write);
}

void VulkanBindlessHeap::writeAccelerationStructureLocked(u32 index,
                                                          VkAccelerationStructureKHR as) {
    VkWriteDescriptorSetAccelerationStructureKHR asInfo{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    asInfo.accelerationStructureCount = 1u;
    asInfo.pAccelerationStructures = &as;

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.pNext = &asInfo;
    write.dstBinding = accelerationStructuresBinding_;
    write.dstArrayElement = index;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    writeEverySetLocked(write);
}

void VulkanBindlessHeap::writeFallbackLocked(BindlessSlotKind kind, u32 index) {
    if (sets_.empty()) {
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
    freshSlots_[index] = submittedLists_;
    return index;
}

std::optional<VulkanBindlessHeap::QueueValues> VulkanBindlessHeap::writeSampledTexture(
    u32 index, VkImageView imageView, VkImageLayout layout, const QueueValues& completed) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index == kInvalidBindlessIndex || index >= sampledTextureSlots_.capacity() ||
        sets_.empty()) {
        return std::nullopt;
    }
    if (const auto fresh = freshSlots_.find(index); fresh != freshSlots_.end()) {
        const bool unread = fresh->second == submittedLists_;
        freshSlots_.erase(fresh);
        if (unread) {
            writeImageLocked(sampledTexturesBinding_, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, index,
                             imageView, layout);
            return std::nullopt;
        }
    }

    const auto running = [&](const DescriptorSet& s) {
        for (usize q = 0u; q < completed.size(); ++q) {
            if (s.lastUse[q] > completed[q]) {
                return true;
            }
        }
        return false;
    };
    if (running(sets_[currentSet_])) {
        if (sets_[currentSet_].recording > 0u) {
            // The lists being recorded with this set will read the slot as it is when they run:
            // with the previous texture, which the caller retires now, they would outlive it.
            return sets_[currentSet_].lastUse;
        }
        // No other set has a list being recorded: it would have been the current one then.
        u32 next = static_cast<u32>(sets_.size());
        u32 oldest = currentSet_;
        for (u32 i = 0u; i < sets_.size(); ++i) {
            if (i == currentSet_) {
                continue;
            }
            if (!running(sets_[i])) {
                next = i;
                break;
            }
            if (oldest == currentSet_ || sets_[i].lastUse < sets_[oldest].lastUse) {
                oldest = i;
            }
        }
        if (next == sets_.size() && !addSetLocked()) {
            return sets_[oldest].lastUse;
        }
        DescriptorSet& target = sets_[next];
        for (const SampledWrite& w : target.missed) {
            writeSampledLocked(target.set, w);
        }
        target.missed.clear();
        currentSet_ = next;
    }

    const SampledWrite w{index, imageView, layout};
    for (u32 i = 0u; i < sets_.size(); ++i) {
        if (i == currentSet_) {
            writeSampledLocked(sets_[i].set, w);
            continue;
        }
        std::vector<SampledWrite>& missed = sets_[i].missed;
        const auto same = std::find_if(missed.begin(), missed.end(),
                                       [&](const SampledWrite& m) { return m.slot == index; });
        if (same != missed.end()) {
            *same = w;
        } else {
            missed.push_back(w);
        }
    }
    return std::nullopt;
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
    if (kind == BindlessSlotKind::SampledTexture) {
        freshSlots_.erase(index);
        for (DescriptorSet& s : sets_) {
            std::erase_if(s.missed, [&](const SampledWrite& w) { return w.slot == index; });
        }
    }
    writeFallbackLocked(kind, index);
    alloc->free(index);
}

} // namespace cyveyl::rhi::vk
