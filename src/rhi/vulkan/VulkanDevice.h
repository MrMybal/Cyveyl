#pragma once

#include "cyveyl/rhi/Device.h"
#include "rhi/vulkan/VulkanBindlessHeap.h"
#include "rhi/vulkan/VulkanCommon.h"
#include "rhi/vulkan/VulkanFeatureChain.h"

#include <array>
#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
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
    bool ownsView = true; // false for a host image imported with its own view (interop)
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
    BufferHandle sbtBuffer{};
    VkStridedDeviceAddressRegionKHR sbtRayGen{};
    VkStridedDeviceAddressRegionKHR sbtMiss{};
    VkStridedDeviceAddressRegionKHR sbtHit{};
    VkStridedDeviceAddressRegionKHR sbtCallable{};
};

struct VulkanQueryPool {
    VkQueryPool pool = VK_NULL_HANDLE;
    u32 queryCount = 0u;
};

// Per-geometry state captured at BLAS build time and replayed verbatim by refitBlas()
// (VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR requires identical flags, counts, maxVertex
// and opacity micromap attachments).
struct BlasGeometryBuildState {
    VkGeometryFlagsKHR flags = 0u;
    u32 primitiveCount = 0u;
    u32 maxVertex = 0u;
    bool hasOmm = false;
    u64 ommIndexAddress = 0ull;
    VkMicromapEXT micromap = VK_NULL_HANDLE;
    std::vector<VkMicromapUsageEXT> ommUsages;
};

struct VulkanAccelerationStructure {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    BufferHandle storageBuffer{};
    BufferHandle clasClustersStorageBuffer{};
    VkMicromapEXT micromap = VK_NULL_HANDLE;
    BufferHandle micromapStorageBuffer{};
    u64 deviceAddress = 0ull;
    u32 bindlessIndex = kInvalidBindlessIndex;
    bool isTlas = false;
    bool isClas = false;
    bool allowUpdate = false;
    VkBuildAccelerationStructureFlagsKHR buildFlags = 0u;
    std::vector<BlasGeometryBuildState> geometries;
    // Persistent OMM per-triangle index buffers referenced by the build (kept for refits).
    std::vector<BufferHandle> ommIndexBuffers;
};

struct CommandBatch {
    QueueType queueType = QueueType::Graphics;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    u64 signalValue = 0ull;
    u32 bindlessSet = ~0u; // VulkanBindlessHeap::bindSet(), until submitSet() or abandonSet()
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
    [[nodiscard]] std::span<const char* const> enabledDeviceExtensions() const noexcept override {
        if (enabledFeatures_ == nullptr) {
            return {};
        }
        return {enabledFeatures_->extensionNames.data(), enabledFeatures_->extensionNames.size()};
    }
    // Head of the feature chain passed to vkCreateDevice (VkPhysicalDeviceFeatures2).
    [[nodiscard]] const void* enabledFeatureChain() const noexcept {
        return enabledFeatures_ != nullptr ? enabledFeatures_->chainHead() : nullptr;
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
    [[nodiscard]] Result<PipelineHandle>
    createRayTracingPipeline(const RayTracingPipelineDesc& desc) override;
    void destroyPipeline(PipelineHandle handle) override;

    // GPU timestamp query pools
    [[nodiscard]] Result<QueryPoolHandle> createTimestampQueryPool(u32 queryCount) override;
    void destroyQueryPool(QueryPoolHandle handle) override;
    [[nodiscard]] Result<std::vector<u64>>
    resolveTimestampQueries(QueryPoolHandle handle, u32 firstQuery, u32 queryCount) override;

    // Ray Tracing Acceleration Structures
    [[nodiscard]] Result<AccelerationStructureHandle> createBlas(const BlasDesc& desc) override;
    [[nodiscard]] Result<AccelerationStructureHandle>
    createClasBlas(const ClasBlasDesc& desc) override;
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
    [[nodiscard]] bool isTimelineComplete(QueueType queue, u64 value) const noexcept override;
    [[nodiscard]] Status waitTimeline(QueueType queue, u64 value,
                                      u64 timeoutNs = ~0ull) override;
    [[nodiscard]] Status waitIdle() override;
    void beginUploadBatch() override;
    Status endUploadBatch() override;

    // Async Transfer ring-buffer uploads & deferred garbage collection
    [[nodiscard]] Result<u64>
    enqueueAsyncBufferUploads(std::span<const AsyncBufferUpload> uploads) override;
    void deferDestroyBuffer(BufferHandle handle, QueueType queue, u64 timelineValue) override;
    void collectGarbage() override;
    [[nodiscard]] StagingRingStats stagingRingStats() const noexcept override;
    [[nodiscard]] DeviceMemoryStats memoryStats() const noexcept override;

    // GPU-safe retirement & stable sampled-texture slots
    void retireBuffer(BufferHandle handle) override;
    void retireTexture(TextureHandle handle) override;
    void retireSampler(SamplerHandle handle) override;
    void retireAccelerationStructure(AccelerationStructureHandle handle) override;
    void retirePipeline(PipelineHandle handle) override;
    void retireQueryPool(QueryPoolHandle handle) override;
    [[nodiscard]] Result<u32> reserveSampledTextureSlot() override;
    [[nodiscard]] Status writeSampledTextureSlot(u32 slot, TextureHandle texture) override;
    void releaseSampledTextureSlot(u32 slot) override;

    // Disk-backed VkPipelineCache
    [[nodiscard]] Status savePipelineCache(std::string_view filePath) const override;
    [[nodiscard]] Result<std::vector<u8>> serializePipelineCache() const override;
    [[nodiscard]] u64 pipelineCacheSizeBytes() const noexcept override;
    [[nodiscard]] bool pipelineCacheLoadedFromDisk() const noexcept override {
        return pipelineCacheLoadedFromDisk_;
    }

    // Device-Lost robustness
    [[nodiscard]] bool isDeviceLost() const noexcept override {
        return deviceLost_.load(std::memory_order_acquire);
    }
    [[nodiscard]] DeviceLostInfo lastDeviceLostInfo() const override;
    void setDeviceLostCallback(DeviceLostCallback callback) override;
    void simulateDeviceLostForTesting(std::string_view reason) override;
    [[nodiscard]] u32 readLastGpuBreadcrumb() const noexcept override;
    [[nodiscard]] u32 readLastGpuBreadcrumb(QueueType queue) const noexcept override;
    void registerBreadcrumbLabel(u32 markerId, std::string_view label) override;
    [[nodiscard]] std::string breadcrumbLabel(u32 markerId) const override;

    [[nodiscard]] BufferHandle breadcrumbBufferHandle() const noexcept {
        return breadcrumbBuffer_;
    }
    [[nodiscard]] VkBuffer breadcrumbVkBuffer() const noexcept {
        return breadcrumbVkBuffer_;
    }
    [[nodiscard]] bool hasBufferMarker() const noexcept {
        return hasBufferMarker_;
    }

    // Marks the device lost and publishes DeviceLostInfo + the user callback. When called while
    // internal locks are held (inside a DeviceLostNotifyScope), publication is deferred until the
    // outermost scope exits, so a callback re-entering the device can never deadlock.
    void notifyDeviceLost(std::string_view context);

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
    // DeviceDesc::hostAllocation as Vulkan callbacks; nullptr without them.
    [[nodiscard]] const VkAllocationCallbacks* allocationCallbacks() const noexcept {
        return vkAllocationCallbacks_;
    }
    [[nodiscard]] VkPipelineLayout globalPipelineLayout() const noexcept {
        return bindlessHeap_.pipelineLayout();
    }
    // The bindless set for a command list that binds it (the same all along the list).
    [[nodiscard]] VkDescriptorSet bindGlobalDescriptorSet(CommandBatch& batch);
    [[nodiscard]] u32 queueFamilyIndex(QueueType queue) const noexcept;
    [[nodiscard]] VkQueue vkQueue(QueueType queue) const noexcept;
    [[nodiscard]] VkPipelineCache vkPipelineCache() const noexcept {
        return pipelineCache_;
    }
    [[nodiscard]] u32 instanceApiVersion() const noexcept {
        return instanceApiVersion_;
    }
    // Runs fn(VkQueue) under the lock of the VkQueue behind `queue` (interop: host submissions).
    void withQueueLock(QueueType queue, const std::function<void(VkQueue)>& fn);

    // Swapchain helpers. Both take the VkQueue lock (shared by queue types aliasing one VkQueue).
    // submitSemaphoreOperations() issues a command-buffer-less vkQueueSubmit2 that optionally waits
    // a binary semaphore and/or signals one, and always signals the queue timeline.
    [[nodiscard]] Result<u64> submitSemaphoreOperations(QueueType queue, VkSemaphore waitBinary,
                                                        VkPipelineStageFlags2 waitStage,
                                                        VkSemaphore signalBinary);
    [[nodiscard]] VkResult queuePresent(QueueType queue, const VkPresentInfoKHR& presentInfo);

    [[nodiscard]] const VulkanBuffer* getBuffer(BufferHandle handle) const noexcept;
    [[nodiscard]] const VulkanTexture* getTexture(TextureHandle handle) const noexcept;
    [[nodiscard]] const VulkanPipeline* getPipeline(PipelineHandle handle) const noexcept;
    [[nodiscard]] const VulkanQueryPool* getQueryPool(QueryPoolHandle handle) const noexcept;

    [[nodiscard]] TextureHandle registerExternalTexture(VkImage image, VkImageView view,
                                                        Format format, Extent2D extent,
                                                        TextureUsage usage);
    // A host image and view (interop::importHostTexture): registered in the bindless heap
    // (sampled when `usage` has Sampled, storage when it has Storage and one mip), never destroyed.
    [[nodiscard]] Result<TextureHandle> importHostTexture(VkImage image, VkImageView view,
                                                          Format format, Extent3D extent,
                                                          u32 mipLevels, u32 arrayLayers,
                                                          TextureUsage usage,
                                                          VkImageLayout sampledLayout);
    void releaseCommandBatch(CommandBatch batch);

private:
    class DeviceLostNotifyScope;

    struct QueueState {
        VkQueue queue = VK_NULL_HANDLE;
        u32 familyIndex = kInvalidIndex;
        VkSemaphore timelineSemaphore = VK_NULL_HANDLE;
        // Written under *submitMutex only after a successful vkQueueSubmit2.
        std::atomic<u64> lastSubmittedValue{0ull};
        // Mutex of the underlying VkQueue (shared by every QueueType aliasing the same VkQueue).
        std::mutex* submitMutex = nullptr;
        // Protects freeBatches / inFlightBatches (lock order: submitMutex -> poolMutex).
        std::mutex poolMutex;
        std::vector<CommandBatch> freeBatches;
        std::deque<CommandBatch> inFlightBatches;
    };

    // Snapshot of every queue's last submitted timeline value.
    struct GpuTicket {
        std::array<u64, 3> values{};
    };

    struct RetiredObject {
        GpuTicket ticket{};
        std::function<void()> destroy;
    };

    struct PendingSlotRelease {
        GpuTicket ticket{};
        BindlessSlotKind kind = BindlessSlotKind::StorageBuffer;
        u32 index = kInvalidBindlessIndex;
    };

    using ResourceReadLock = std::shared_lock<std::shared_mutex>;
    using ResourceWriteLock = std::unique_lock<std::shared_mutex>;

    static VKAPI_ATTR VkBool32 VKAPI_CALL debugMessengerCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT type,
        const VkDebugUtilsMessengerCallbackDataEXT* callbackData, void* userData);

    [[nodiscard]] VkResult recycleCompletedBatchesLocked(QueueState& q);
    [[nodiscard]] Result<u64> submitImpl(CommandBatch batch, const SubmitInfo& submitInfo);
    [[nodiscard]] Status waitIdleAllQueues(const char* context);
    void publishDeviceLost(std::string_view context);
    [[nodiscard]] u64 completedTimelineValue(QueueType queue) const noexcept;

    // GPU-safe retirement helpers
    [[nodiscard]] GpuTicket currentTicketLocked() const noexcept;
    [[nodiscard]] bool isTicketComplete(const GpuTicket& ticket) const noexcept;
    void deferSlotReleaseLocked(BindlessSlotKind kind, u32 index, const GpuTicket& ticket);
    void deferTextureSlotsLocked(const VulkanTexture& tex, const GpuTicket& ticket);
    void reclaimRetired(bool force);
    // Runs `destroy` once every submission issued so far has completed, like retireBuffer(), for
    // an object that has no handle yet (an acceleration structure whose build failed).
    void retireNative(std::function<void()> destroy);
    void destroyBufferNative(VulkanBuffer& buf);
    void destroyTextureNative(VulkanTexture& tex);
    void destroyAccelerationStructureNative(VulkanAccelerationStructure& as);
    [[nodiscard]] Status createFallbackResources();
    void destroyFallbackResources();

    // Work of the device (Device.h): uploads and acceleration structure builds.

    // Memory shared by successive submissions of the device: CPU-visible for the uploads (filled
    // from the start, reused once the GPU read it), GPU-only for the builds (scratch: each build
    // writes over the previous one, behind a barrier).
    struct WorkMemory {
        BufferHandle buffer{};
        VmaAllocation allocation = VK_NULL_HANDLE;
        u8* mapped = nullptr;
        u64 capacity = 0ull;
        u64 used = 0ull;
        u64 lastValue = 0ull; // Graphics timeline of the last submission that uses it
        u32 recording = 0u;   // lists that use it and are not submitted yet
        bool kept = true;     // false: retired as soon as no list records with it
    };
    // One command list of the device while it is recorded.
    struct DeviceWork {
        std::unique_ptr<CommandList> cmd;
        std::vector<std::shared_ptr<WorkMemory>> memory;
        std::vector<std::function<void()>> onSubmitted; // retire what only this list uses
        std::unordered_set<u64> writtenBuffers; // since the last barrier of the list
        u64 stagingBytes = 0ull;
        u32 depth = 0u; // beginUploadBatch() calls not ended yet
    };
    struct StagingSlice {
        BufferHandle buffer{};
        u64 offset = 0ull;
        u8* data = nullptr;
        VmaAllocation allocation = VK_NULL_HANDLE;
    };
    // The open batch of the calling thread; nullptr without one.
    [[nodiscard]] DeviceWork* openBatch() const;
    // Runs `record` on the list of the batch of this thread, or on a list of its own that is
    // submitted at once. `record` gets the list, begun and behind a barrier.
    template <typename Record> [[nodiscard]] Status runDeviceWork(Record&& record);
    [[nodiscard]] Status beginDeviceWork(DeviceWork& work);
    [[nodiscard]] Status submitDeviceWork(DeviceWork& work);
    void releaseWorkMemory(DeviceWork& work, u64 submittedValue);
    // Submits what the batch of this thread holds and keeps it open. Called before the thread
    // submits anything else.
    [[nodiscard]] Status flushOpenBatch();
    // Memory for `sizeBytes` bytes to copy from, kept until the list completed.
    [[nodiscard]] Result<StagingSlice> reserveStaging(DeviceWork& work, u64 sizeBytes);
    [[nodiscard]] Result<u64> reserveScratch(DeviceWork& work, u64 sizeBytes);
    [[nodiscard]] Result<u64> beginBuild(DeviceWork& work, u64 scratchBytes);
    [[nodiscard]] Result<std::shared_ptr<WorkMemory>> createWorkMemory(u64 sizeBytes, bool scratch);
    // True when `destroy` was taken over: the open batch of this thread may use the object.
    [[nodiscard]] bool deferToOpenBatch(std::function<void()> destroy);
    // Uploads or builds submitted by the device that did not complete yet.
    [[nodiscard]] bool deviceWorkInFlight() const noexcept;
    [[nodiscard]] Status waitDeviceWork();
    [[nodiscard]] bool isHostVisible(BufferHandle handle) const;
    [[nodiscard]] bool readsHostMemory(const BlasDesc& desc) const;
    [[nodiscard]] Result<u64> submitList(std::unique_ptr<CommandList> cmd,
                                         const SubmitInfo& submitInfo);

    // Async staging ring helpers (stagingMutex_ held)
    [[nodiscard]] bool tryAllocateStagingLocked(u64 alignedSize, u64& outOffset);
    QueueState& queueState(QueueType type) noexcept;
    const QueueState& queueState(QueueType type) const noexcept;
    // UnsupportedFeature for a format or a view type the enabled features do not cover.
    [[nodiscard]] Status checkTextureSupport(const TextureDesc& desc) const;
    Result<TextureHandle> finalizeTextureCreation(VkImage image, VmaAllocation allocation,
                                                  const TextureDesc& desc, bool aliased);
    Status initializePipelineCache(const std::string& path);
    Status initializeStagingRing(u64 capacityBytes);
    void reclaimStagingRingLocked();

    struct StagingRingSlice {
        u64 offset = 0ull;
        u64 size = 0ull;
        u64 transferTimeline = 0ull;
    };

    struct DeferredDestroyBuffer {
        BufferHandle handle{};
        QueueType queue = QueueType::Graphics;
        u64 timelineValue = 0ull;
    };

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    u32 instanceApiVersion_ = 0u;
    VmaAllocator allocator_ = VK_NULL_HANDLE;
    HostAllocationCallbacks hostAllocation_{};
    VkAllocationCallbacks vkAllocationCallbacksStorage_{};
    const VkAllocationCallbacks* vkAllocationCallbacks_ = nullptr;
    VkPipelineCache pipelineCache_ = VK_NULL_HANDLE;
    std::string pipelineCachePath_;
    bool pipelineCacheLoadedFromDisk_ = false;
    u8 pipelineCacheUuid_[VK_UUID_SIZE]{};

    bool headless_ = true;
    bool validationEnabled_ = false;
    ValidationCallback validationCallback_{};
    std::atomic<u64> validationErrors_{0ull};
    std::atomic<u64> validationWarnings_{0ull};
    std::atomic<bool> deviceLost_{false};
    DeviceLostInfo deviceLostInfo_{}; // guarded by deviceLostMutex_
    DeviceLostCallback deviceLostCallback_{};
    mutable std::mutex deviceLostMutex_;
    BufferHandle breadcrumbBuffer_{};
    VkBuffer breadcrumbVkBuffer_ = VK_NULL_HANDLE;
    VmaAllocation breadcrumbAllocation_ = VK_NULL_HANDLE;
    const u32* breadcrumbMapped_ = nullptr;
    bool hasBufferMarker_ = false;
    mutable std::mutex breadcrumbMutex_;
    std::unordered_map<u32, std::string> breadcrumbLabels_;

    // Unique queue family indices for concurrent sharing across Graphics / AsyncCompute / Transfer
    std::vector<u32> uniqueAllQueueFamilies_;
    std::vector<u32> uniqueRenderQueueFamilies_;

    // Staging ring-buffer for zero-waitIdle Transfer queue uploads
    BufferHandle stagingRingBuffer_{};
    u8* stagingRingMapped_ = nullptr;
    u64 stagingRingCapacity_ = 0ull;
    u64 stagingRingHead_ = 0ull;
    u64 stagingRingTail_ = 0ull;
    u64 stagingRingUsed_ = 0ull;
    u64 stagingRingTotalUploaded_ = 0ull;
    u64 stagingRingSubmissions_ = 0ull;
    std::deque<StagingRingSlice> stagingRingInFlight_;
    // Slices allocated by the batch currently being recorded (not yet submitted). They are counted
    // in stagingRingUsed_ so the ring is never reset underneath them.
    std::vector<StagingRingSlice> stagingRingPending_;
    std::deque<DeferredDestroyBuffer> deferredDestroyBuffers_;
    // Serializes enqueueAsyncBufferUploads() (held across GPU waits, never taken by other paths).
    std::mutex stagingUploadMutex_;
    // Protects the ring state and deferredDestroyBuffers_; never held across GPU waits.
    mutable std::mutex stagingMutex_;

    // Work of the device. workMutex_ protects the memory lists; it is never held across GPU waits.
    std::mutex workMutex_;
    std::vector<std::shared_ptr<WorkMemory>> uploadMemory_;
    std::shared_ptr<WorkMemory> scratchMemory_;
    mutable std::mutex batchesMutex_;
    std::unordered_map<std::thread::id, std::unique_ptr<DeviceWork>> openBatches_;
    std::atomic<u32> openBatchCount_{0u};
    std::atomic<u64> lastDeviceWork_{0ull}; // Graphics timeline value of the last one submitted
    u64 asScratchAlignment_ = 256ull;

    // GPU-safe retirement
    mutable std::mutex retireMutex_;
    std::deque<RetiredObject> retiredObjects_;
    std::deque<PendingSlotRelease> pendingSlotReleases_;
    std::vector<u8> stableSampledSlots_; // 1 = reserved through reserveSampledTextureSlot()

    // Null-safe fallback descriptors written into released bindless slots
    BufferHandle fallbackBuffer_{};
    TextureHandle fallbackTexture_{};
    SamplerHandle fallbackSampler_{};
    AccelerationStructureHandle fallbackTlas_{};

    DeviceCapabilities capabilities_{};
    std::unique_ptr<EnabledDeviceFeatures> enabledFeatures_;
    u64 clasClusterByteAlignment_ = 256ull;
    u64 clasBottomLevelByteAlignment_ = 256ull;
    u64 clasScratchByteAlignment_ = 256ull;
    u32 clasMaxVerticesPerCluster_ = 64u;
    u32 clasMaxTrianglesPerCluster_ = 124u;
    u32 rtShaderGroupHandleSize_ = 32u;
    u32 rtShaderGroupHandleAlignment_ = 32u;
    u32 rtShaderGroupBaseAlignment_ = 64u;
    u32 rtMaxRayRecursionDepth_ = 1u;
    VulkanBindlessHeap bindlessHeap_{};

    std::array<QueueState, 3> queues_;
    std::array<std::mutex, 3> vkQueueMutexes_;
    bool samplerAnisotropyEnabled_ = false;
    bool imageCubeArrayEnabled_ = false;
    f32 maxSamplerAnisotropy_ = 1.0f;
    mutable std::shared_mutex resourceMutex_;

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
