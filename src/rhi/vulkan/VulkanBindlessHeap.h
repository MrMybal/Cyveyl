#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/rhi/BindlessHeap.h"
#include "rhi/vulkan/VulkanCommon.h"

#include <array>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace cyveyl::rhi::vk {

enum class BindlessSlotKind : u8 {
    StorageBuffer = 0,
    SampledTexture,
    StorageTexture,
    Sampler,
    AccelerationStructure,
};

// Optional descriptor-indexing features actually enabled on the VkDevice. UPDATE_AFTER_BIND is
// only requested per binding type when the matching descriptorBinding*UpdateAfterBind feature is
// enabled (samplers follow descriptorBindingSampledImageUpdateAfterBind, as required by the spec).
struct BindlessHeapFeatures {
    bool storageBufferUpdateAfterBind = false;
    bool sampledImageUpdateAfterBind = false;
    bool storageImageUpdateAfterBind = false;
    bool accelerationStructureUpdateAfterBind = false;
    bool updateUnusedWhilePending = false;
    bool hasAccelerationStructures = false;
    // Number the acceleration-structure binding 0 and the others after it
    // (spirv::accelerationStructuresFirstBinding), for the Adreno driver; every shader module is
    // then renumbered the same way (spirv::withAccelerationStructuresFirst).
    bool accelerationStructuresFirst = false;
};

// Descriptor count limits that apply to the global set. The device selects the
// maxDescriptorSetUpdateAfterBind* / maxPerStageDescriptorUpdateAfterBind* family when at least one
// binding uses UPDATE_AFTER_BIND (those limits then count every descriptor of the set), and the core
// maxDescriptorSet* / maxPerStageDescriptor* family otherwise.
struct BindlessHeapLimits {
    u32 maxSetStorageBuffers = 0u;
    u32 maxStageStorageBuffers = 0u;
    u32 maxSetSampledImages = 0u;
    u32 maxStageSampledImages = 0u;
    u32 maxSetStorageImages = 0u;
    u32 maxStageStorageImages = 0u;
    u32 maxSetSamplers = 0u;
    u32 maxStageSamplers = 0u;
    u32 maxSetAccelerationStructures = 0u;
    u32 maxStageAccelerationStructures = 0u;
    u32 maxPerStageResources = 0u;
    // Descriptors of every UPDATE_AFTER_BIND pool together (0: no such limit applies).
    u32 maxDescriptorsInAllPools = 0u;
};

class VulkanBindlessHeap final : public BindlessHeap {
public:
    VulkanBindlessHeap() = default;
    ~VulkanBindlessHeap() override;

    [[nodiscard]] Status initialize(VkDevice device, const BindlessHeapConfig& requestedConfig,
                                    const BindlessHeapLimits& limits,
                                    const BindlessHeapFeatures& features,
                                    const VkAllocationCallbacks* allocationCallbacks = nullptr);
    void shutdown();

    [[nodiscard]] BindlessHeapStats stats() const noexcept override;

    [[nodiscard]] VkDescriptorSetLayout descriptorSetLayout() const noexcept {
        return setLayout_;
    }
    [[nodiscard]] VkPipelineLayout pipelineLayout() const noexcept {
        return pipelineLayout_;
    }

    // The set the shaders index is one of a few copies: a slot can only be rewritten while no
    // submitted command list that may read it runs, so writeSampledTexture() writes a copy the GPU
    // does not use, which the lists bind from then on. A heap whose slots are never rewritten under
    // the GPU keeps a single set.
    //
    // A command list binds the current set: every bindSet() is followed by one submitSet() (just
    // before the submission that signals `value` on `queue`) or one abandonSet().
    [[nodiscard]] VkDescriptorSet bindSet(u32& setIndex);
    [[nodiscard]] VkDescriptorSet set(u32 setIndex) const; // of a list that bound it
    void submitSet(u32 setIndex, QueueType queue, u64 value);
    void abandonSet(u32 setIndex);
    // Timeline values, one per queue (QueueType).
    using QueueValues = std::array<u64, 3>;
    [[nodiscard]] bool hasAccelerationStructureBinding() const noexcept {
        return hasAccelerationStructures_;
    }

    // Null-safe descriptors written into a slot when it is released (before it is recycled) and
    // into freshly reserved stable sampled slots. Any of them may be VK_NULL_HANDLE.
    void setFallbackDescriptors(VkBuffer storageBuffer, VkDeviceSize storageBufferRange,
                                VkImageView sampledView, VkImageLayout sampledLayout,
                                VkImageView storageView, VkSampler sampler,
                                VkAccelerationStructureKHR accelerationStructure);

    [[nodiscard]] u32 registerStorageBuffer(VkBuffer buffer, VkDeviceSize offset,
                                            VkDeviceSize range);
    [[nodiscard]] u32 registerSampledTexture(VkImageView imageView,
                                             VkImageLayout layout =
                                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    [[nodiscard]] u32 registerStorageTexture(VkImageView imageView);
    [[nodiscard]] u32 registerSampler(VkSampler sampler);
    [[nodiscard]] u32 registerAccelerationStructure(VkAccelerationStructureKHR tlas);

    // The Adreno driver (Meta Quest 3, Adreno 740, 512.837.9) ignores the index into an
    // array of acceleration-structure descriptors: every ray query reads element 0, whatever the
    // index (uniform or not, update-after-bind or not), and the device is lost when element 0 was
    // never written. It refuses OpConvertUToAccelerationStructureKHR too. With this call, made right
    // after initialize(), slot 0 is reserved and holds the acceleration structure registered last
    // (the fallback once that one is released): the scene TLAS reaches every ray query. Only one
    // TLAS can then be traced at a time, and a frame still in flight traces the newest one.
    void mirrorAccelerationStructuresInSlotZero();
    [[nodiscard]] bool mirrorsAccelerationStructures() const noexcept {
        return mirrorSlotZero_;
    }

    // Stable sampled slot: allocated and initialized with the fallback descriptor.
    [[nodiscard]] u32 reserveSampledTexture();
    // Rewrites a reserved sampled slot for the command lists that bind the heap from now on, and
    // for those being recorded; the submitted ones keep what they read. `completed` holds the
    // values the queues have reached. Returns the values to wait for, then to call again, when
    // every copy of the set is in use (nothing was written).
    [[nodiscard]] std::optional<QueueValues> writeSampledTexture(u32 index, VkImageView imageView,
                                                                 VkImageLayout layout,
                                                                 const QueueValues& completed);

    // Rewrites the slot with the fallback descriptor and returns it to the free list. The caller
    // (VulkanDevice) only calls this once every GPU submission that may index the slot completed.
    void releaseSlot(BindlessSlotKind kind, u32 index);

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
        // Slots handed out at least once: [0, used).
        [[nodiscard]] u32 used() const noexcept {
            return nextIndex_;
        }

    private:
        u32 capacity_ = 0u;
        u32 nextIndex_ = 0u;
        u32 allocated_ = 0u;
        std::vector<u32> freeList_;
    };

    // The frames in flight (3 at most) and the one being recorded.
    static constexpr u32 kMaxSets = 4u;
    struct SampledWrite {
        u32 slot = 0u;
        VkImageView view = VK_NULL_HANDLE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };
    struct DescriptorSet {
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        u32 recording = 0u;      // command lists that bound it and are not submitted yet
        QueueValues lastUse{};   // of the last list submitted with it, per queue
        std::vector<SampledWrite> missed; // rewrites made in the current set only
    };
    [[nodiscard]] VkResult createSet(DescriptorSet& out);
    [[nodiscard]] bool addSetLocked(); // a copy of the current set, last in sets_
    // One write, in every set: only for a slot no submitted command list reads.
    void writeEverySetLocked(VkWriteDescriptorSet& write);
    void writeSampledLocked(VkDescriptorSet set, const SampledWrite& write);

    void writeStorageBufferLocked(u32 index, VkBuffer buffer, VkDeviceSize offset,
                                  VkDeviceSize range);
    void writeImageLocked(u32 binding, VkDescriptorType type, u32 index, VkImageView view,
                          VkImageLayout layout);
    void writeSamplerLocked(u32 index, VkSampler sampler);
    void writeAccelerationStructureLocked(u32 index, VkAccelerationStructureKHR as);
    void writeFallbackLocked(BindlessSlotKind kind, u32 index);

    VkDevice device_ = VK_NULL_HANDLE;
    const VkAllocationCallbacks* allocCallbacks_ = nullptr;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    std::vector<DescriptorSet> sets_;
    u32 currentSet_ = 0u;
    std::vector<VkDescriptorPoolSize> poolSizes_; // of one set
    bool updateAfterBind_ = false;
    u32 maxSets_ = 1u; // kMaxSets within the limits of the device
    // Slots reserved and not written yet -> submittedLists_ then: nobody reads one of them as long
    // as no command list was submitted with the heap since.
    std::unordered_map<u32, u64> freshSlots_;
    u64 submittedLists_ = 0ull;
    bool hasAccelerationStructures_ = false;

    VkBuffer fallbackBuffer_ = VK_NULL_HANDLE;
    VkDeviceSize fallbackBufferRange_ = 0ull;
    VkImageView fallbackSampledView_ = VK_NULL_HANDLE;
    VkImageLayout fallbackSampledLayout_ = VK_IMAGE_LAYOUT_GENERAL;
    VkImageView fallbackStorageView_ = VK_NULL_HANDLE;
    VkSampler fallbackSampler_ = VK_NULL_HANDLE;
    VkAccelerationStructureKHR fallbackAccelerationStructure_ = VK_NULL_HANDLE;
    // The binding numbers of the set (BindlessHeapFeatures::accelerationStructuresFirst).
    u32 storageBuffersBinding_ = kBindlessStorageBuffersBinding;
    u32 sampledTexturesBinding_ = kBindlessSampledTexturesBinding;
    u32 storageTexturesBinding_ = kBindlessStorageTexturesBinding;
    u32 samplersBinding_ = kBindlessSamplersBinding;
    u32 accelerationStructuresBinding_ = kBindlessAccelerationStructuresBinding;
    bool mirrorSlotZero_ = false;                  // see mirrorAccelerationStructuresInSlotZero()
    u32 slotZeroSource_ = kInvalidBindlessIndex;   // the slot whose structure slot 0 holds

    mutable std::mutex mutex_; // taken last (under the submit and pool mutexes of a queue)
    SlotAllocator storageBufferSlots_;
    SlotAllocator sampledTextureSlots_;
    SlotAllocator storageTextureSlots_;
    SlotAllocator samplerSlots_;
    SlotAllocator accelerationStructureSlots_;
};

} // namespace cyveyl::rhi::vk
