#pragma once

#include "cyveyl/rhi/Device.h"
#include "rhi/vulkan/VulkanBindlessHeap.h"
#include "rhi/vulkan/VulkanCommon.h"

#include <atomic>
#include <deque>
#include <mutex>
#include <vector>

namespace cyveyl::rhi::vk {

struct VulkanBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VmaAllocationInfo allocationInfo{};
    BufferInfo info{};
};

struct VulkanTexture {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    std::vector<VkImageView> mipViews;
    VmaAllocation allocation = VK_NULL_HANDLE;
    TextureInfo info{};
    bool ownsImage = true;
    bool aliased = false;
};

struct VulkanMemoryBlock {
    VmaAllocation allocation = VK_NULL_HANDLE;
    u64 size = 0ull;
    u64 alignment = 0ull;
    u32 memoryTypeBits = 0u;
};

struct VulkanSampler {
    VkSampler sampler = VK_NULL_HANDLE;
    u32 bindlessIndex = kInvalidBindlessIndex;
};

struct VulkanShader {
    VkShaderModule module = VK_NULL_HANDLE;
    ShaderStage stage = ShaderStage::Compute;
    std::string entryPoint = "main";
};

struct VulkanPipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineBindPoint bindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
};

struct VulkanQueryPool {
    VkQueryPool pool = VK_NULL_HANDLE;
    u32 queryCount = 0u;
};

struct VulkanAccelerationStructure {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    BufferHandle storageBuffer{};
    u64 deviceAddress = 0ull;
    u32 bindlessIndex = kInvalidBindlessIndex;
    bool isTlas = false;
    bool allowUpdate = false;
};

struct CommandBatch {
    QueueType queueType = QueueType::Graphics;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    u64 signalValue = 0ull;
};

class VulkanDevice final : public Device {
public:
    VulkanDevice() = default;
    ~VulkanDevice() override;

    [[nodiscard]] Status initialize(const DeviceDesc& desc);
    void shutdown();

    [[nodiscard]] const DeviceCapabilities& capabilities() const noexcept override {
        return capabilities_;
    }
    [[nodiscard]] const BindlessHeap& bindlessHeap() const noexcept override {
        return bindlessHeap_;
    }

    [[nodiscard]] bool validationEnabled() const noexcept override {
        return validationEnabled_;
    }
    [[nodiscard]] u64 validationErrorCount() const noexcept override {
        return validationErrors_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] u64 validationWarningCount() const noexcept override {
        return validationWarnings_.load(std::memory_order_relaxed);
    }
    void resetValidationCounters() noexcept override {
        validationErrors_.store(0ull, std::memory_order_relaxed);
        validationWarnings_.store(0ull, std::memory_order_relaxed);
    }

    // Buffers
    [[nodiscard]] Result<BufferHandle> createBuffer(const BufferDesc& desc) override;
    void destroyBuffer(BufferHandle handle) override;
    [[nodiscard]] Result<BufferInfo> bufferInfo(BufferHandle handle) const override;
    [[nodiscard]] u64 getBufferDeviceAddress(BufferHandle handle) const noexcept override;
    [[nodiscard]] Result<void*> mapBuffer(BufferHandle handle) override;
    void unmapBuffer(BufferHandle handle) override;
    [[nodiscard]] Status readBuffer(BufferHandle handle, void* data, u64 sizeBytes,
                                    u64 srcOffset = 0ull) override;
    [[nodiscard]] Status uploadBuffer(BufferHandle handle, const void* data, u64 sizeBytes,
                                      u64 dstOffset = 0ull) override;

    // Textures & transient VRAM aliasing
    [[nodiscard]] Result<TextureHandle> createTexture(const TextureDesc& desc) override;
    [[nodiscard]] Result<MemoryRequirements>
    queryTextureMemoryRequirements(const TextureDesc& desc) const override;
    [[nodiscard]] Result<MemoryBlockHandle>
    allocateTransientMemoryBlock(const TransientMemoryBlockDesc& desc) override;
    void freeTransientMemoryBlock(MemoryBlockHandle block) override;
    [[nodiscard]] Result<TextureHandle>
    createAliasedTexture(const TextureDesc& desc, MemoryBlockHandle block,
                         u64 offsetBytes) override;
    void destroyTexture(TextureHandle handle) override;
    [[nodiscard]] Result<TextureInfo> textureInfo(TextureHandle handle) const override;
    [[nodiscard]] Status uploadTextureMips(
        TextureHandle handle, std::span<const TextureMipUpload> mips,
        TextureLayout finalLayout = TextureLayout::ShaderReadOnly) override;

    // Samplers
    [[nodiscard]] Result<SamplerHandle> createSampler(const SamplerDesc& desc) override;
    void destroySampler(SamplerHandle handle) override;
    [[nodiscard]] u32 getSamplerBindlessIndex(SamplerHandle handle) const noexcept override;

    // Shaders & Pipelines
    [[nodiscard]] Result<ShaderHandle> createShader(const ShaderDesc& desc) override;
    void destroyShader(ShaderHandle handle) override;
    [[nodiscard]] Result<PipelineHandle>
    createComputePipeline(const ComputePipelineDesc& desc) override;
    [[nodiscard]] Result<PipelineHandle>
    createGraphicsPipeline(const GraphicsPipelineDesc& desc) override;
    void destroyPipeline(PipelineHandle handle) override;

    // GPU timestamp query pools
    [[nodiscard]] Result<QueryPoolHandle> createTimestampQueryPool(u32 queryCount) override;
    void destroyQueryPool(QueryPoolHandle handle) override;
    [[nodiscard]] Result<std::vector<u64>>
    resolveTimestampQueries(QueryPoolHandle handle, u32 firstQuery, u32 queryCount) override;

    // Ray Tracing Acceleration Structures
    [[nodiscard]] Result<AccelerationStructureHandle> createBlas(const BlasDesc& desc) override;
    [[nodiscard]] Status refitBlas(AccelerationStructureHandle blas,
                                   const BlasDesc& desc) override;
    [[nodiscard]] Result<AccelerationStructureHandle> createTlas(const TlasDesc& desc) override;
    void destroyAccelerationStructure(AccelerationStructureHandle handle) override;
    [[nodiscard]] u32
    getAccelerationStructureBindlessIndex(AccelerationStructureHandle handle) const noexcept override;
    [[nodiscard]] u64
    getAccelerationStructureDeviceAddress(AccelerationStructureHandle handle) const noexcept override;

    // Command recording & timeline submission
    [[nodiscard]] Result<std::unique_ptr<CommandList>>
    beginCommandList(QueueType queue = QueueType::Graphics) override;
    [[nodiscard]] Result<u64> submit(std::unique_ptr<CommandList> cmd,
                                     const SubmitInfo& submitInfo = {}) override;
    [[nodiscard]] Status submitAndWait(std::unique_ptr<CommandList> cmd) override;
    [[nodiscard]] u64 queueTimelineValue(QueueType queue) const noexcept override;
    [[nodiscard]] Status waitTimeline(QueueType queue, u64 value,
                                      u64 timeoutNs = ~0ull) override;
    [[nodiscard]] Status waitIdle() override;

    // Optional Swapchain
    [[nodiscard]] Result<std::unique_ptr<Swapchain>>
    createSwapchain(const SwapchainDesc& desc) override;

    // Internal accessors for VulkanCommandList & VulkanSwapchain
    [[nodiscard]] VkInstance vkInstance() const noexcept {
        return instance_;
    }
    [[nodiscard]] VkPhysicalDevice vkPhysicalDevice() const noexcept {
        return physicalDevice_;
    }
    [[nodiscard]] VkDevice vkDevice() const noexcept {
        return device_;
    }
    [[nodiscard]] VkPipelineLayout globalPipelineLayout() const noexcept {
        return bindlessHeap_.pipelineLayout();
    }
    [[nodiscard]] VkDescriptorSet globalDescriptorSet() const noexcept {
        return bindlessHeap_.descriptorSet();
    }
    [[nodiscard]] u32 queueFamilyIndex(QueueType queue) const noexcept;
    [[nodiscard]] VkQueue vkQueue(QueueType queue) const noexcept;

    [[nodiscard]] const VulkanBuffer* getBuffer(BufferHandle handle) const noexcept;
    [[nodiscard]] const VulkanTexture* getTexture(TextureHandle handle) const noexcept;
    [[nodiscard]] const VulkanPipeline* getPipeline(PipelineHandle handle) const noexcept;
    [[nodiscard]] const VulkanQueryPool* getQueryPool(QueryPoolHandle handle) const noexcept;

    [[nodiscard]] TextureHandle registerExternalTexture(VkImage image, VkImageView view,
                                                        Format format, Extent2D extent,
                                                        TextureUsage usage);
    void releaseCommandBatch(CommandBatch batch);

private:
    struct QueueState {
        VkQueue queue = VK_NULL_HANDLE;
        u32 familyIndex = kInvalidIndex;
        VkSemaphore timelineSemaphore = VK_NULL_HANDLE;
        u64 lastSubmittedValue = 0ull;
        std::vector<CommandBatch> freeBatches;
        std::deque<CommandBatch> inFlightBatches;
    };

    static VKAPI_ATTR VkBool32 VKAPI_CALL debugMessengerCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT type,
        const VkDebugUtilsMessengerCallbackDataEXT* callbackData, void* userData);

    void recycleCompletedBatchesLocked(QueueState& q);
    QueueState& queueState(QueueType type) noexcept;
    const QueueState& queueState(QueueType type) const noexcept;
    Result<TextureHandle> finalizeTextureCreation(VkImage image, VmaAllocation allocation,
                                                  const TextureDesc& desc, bool aliased);

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VmaAllocator allocator_ = VK_NULL_HANDLE;

    bool headless_ = true;
    bool validationEnabled_ = false;
    ValidationCallback validationCallback_{};
    std::atomic<u64> validationErrors_{0ull};
    std::atomic<u64> validationWarnings_{0ull};

    DeviceCapabilities capabilities_{};
    VulkanBindlessHeap bindlessHeap_{};

    std::array<QueueState, 3> queues_{};
    mutable std::mutex queueMutex_;
    mutable std::mutex resourceMutex_;

    SlotPool<BufferTag, VulkanBuffer> buffers_;
    SlotPool<TextureTag, VulkanTexture> textures_;
    SlotPool<MemoryBlockTag, VulkanMemoryBlock> memoryBlocks_;
    SlotPool<SamplerTag, VulkanSampler> samplers_;
    SlotPool<ShaderTag, VulkanShader> shaders_;
    SlotPool<PipelineTag, VulkanPipeline> pipelines_;
    SlotPool<QueryPoolTag, VulkanQueryPool> queryPools_;
    SlotPool<AccelerationStructureTag, VulkanAccelerationStructure> accelStructs_;
};

} // namespace cyveyl::rhi::vk
