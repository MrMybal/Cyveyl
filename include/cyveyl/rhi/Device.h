#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/BindlessHeap.h"
#include "cyveyl/rhi/CommandList.h"
#include "cyveyl/rhi/Resources.h"
#include "cyveyl/rhi/Swapchain.h"

#include <array>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cyveyl::rhi {

enum class ValidationSeverity : u8 {
    Info = 0,
    Warning,
    Error,
};

using ValidationCallback =
    std::function<void(ValidationSeverity severity, std::string_view message)>;

// Scalar component types reported for cooperative matrix tile shapes.
enum class NumericType : u8 {
    Unknown = 0,
    F16,
    F32,
    F64,
    BF16,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
};

// One supported VK_KHR_cooperative_matrix shape: D (MxN, resultType) = A (MxK) * B (KxN) + C (MxN).
struct CooperativeMatrixShape {
    u32 m = 0u;
    u32 n = 0u;
    u32 k = 0u;
    NumericType aType = NumericType::Unknown;
    NumericType bType = NumericType::Unknown;
    NumericType cType = NumericType::Unknown;
    NumericType resultType = NumericType::Unknown;
    bool saturatingAccumulation = false;
    bool subgroupScope = true; // VK_SCOPE_SUBGROUP_KHR (the only scope used by Cyveyl)
};

struct DeviceCapabilities {
    u32 apiVersionMajor = 0u;
    u32 apiVersionMinor = 0u;
    u32 apiVersionPatch = 0u;
    u32 vendorId = 0u;
    u32 deviceId = 0u;
    u32 driverVersion = 0u;
    std::string deviceName;
    bool isDiscreteGpu = false;

    // Vulkan 1.3 / 1.4 required baseline features
    bool hasDynamicRendering = false;
    bool hasSynchronization2 = false;
    bool hasTimelineSemaphore = false;
    bool hasBufferDeviceAddress = false;
    bool hasDescriptorIndexing = false;
    bool hasScalarBlockLayout = false;
    bool hasStorage16Bit = false;
    bool hasStorage8Bit = false;

    // Optional hardware extensions probed dynamically (Architecture Plan §5.1)
    bool hasRayQuery = false;
    bool hasRayTracingPipeline = false;
    bool hasMeshShaders = false;
    bool hasClusterAccelerationStructure = false;
    bool hasShaderExecutionReordering = false;
    bool hasHardwareSerReordering = false;
    bool hasOpacityMicromap = false;
    bool hasDescriptorBuffer = false;
    bool descriptorBufferEnabled = false;
    bool hasMultiview = false;
    u32 maxMultiviewViewCount = 1u;
    bool hasFragmentShadingRate = false;
    bool hasDiagnosticCheckpoints = false;
    bool hasTextureCompressionBc = false;
    bool hasTextureCompressionAstc = false;
    u32 maxOpacity2StateSubdivisionLevel = 0u;
    u32 maxClusterGeometryIndex = 0u;

    // Compute numerics & matrix units (probed for Cyveyl Neural, enabled whenever present).
    // VK_KHR_cooperative_matrix is the cross-vendor Khronos extension; vendor-specific matrix
    // extensions (VK_NV_cooperative_vector / VK_NV_cooperative_matrix*) are never enabled.
    bool hasShaderFloat16 = false;
    bool hasVulkanMemoryModel = false; // vulkanMemoryModel + vulkanMemoryModelDeviceScope
    u32 subgroupSize = 0u;             // default subgroup size
    u32 minSubgroupSize = 0u;
    u32 maxSubgroupSize = 0u;
    bool hasSubgroupSizeControl = false; // subgroupSizeControl + computeFullSubgroups (compute)
    bool hasCooperativeMatrixKhr = false;
    std::vector<CooperativeMatrixShape> cooperativeMatrixShapes;

    // Queue capabilities
    bool hasDedicatedComputeQueue = false;
    bool hasDedicatedTransferQueue = false;
    bool computeQueueSupportsTimestamps = false;

    // Key hardware limits
    f32 timestampPeriodNs = 0.0f;
    u32 maxPushConstantsSize = 0u;
    u32 maxBindlessSampledImages = 0u;
    u32 maxBindlessStorageImages = 0u;
    u32 maxBindlessStorageBuffers = 0u;
    u32 maxBindlessSamplers = 0u;
    std::array<u32, 3> maxComputeWorkGroupCount{0u, 0u, 0u};
    u32 maxComputeWorkGroupInvocations = 0u;
    u64 minStorageBufferOffsetAlignment = 16ull;
};

struct DeviceLostInfo {
    std::string context;
    u64 lastGraphicsTimeline = 0ull;
    u64 lastComputeTimeline = 0ull;
    u64 lastTransferTimeline = 0ull;
    u32 lastCompletedBreadcrumb = 0u;
    std::string lastCompletedPassName;
    std::vector<std::string> activeCheckpoints;
};

using DeviceLostCallback = std::function<void(const DeviceLostInfo& info)>;

struct DeviceDesc {
    std::string applicationName = "Cyveyl";
    bool enableValidation = true;
    bool requireValidationLayers = false;
    bool enableGpuAssistedValidation = false;
    bool headless = true;
    bool preferDiscreteGpu = true;
    i32 preferredDeviceIndex = -1; // -1 = automatic selection
    BindlessHeapConfig bindlessConfig{};
    ValidationCallback validationCallback{};
    DeviceLostCallback deviceLostCallback{};
    // Optional on-disk VkPipelineCache path (loaded on init, saved automatically on shutdown).
    std::string pipelineCachePath;
    // Persistent host-visible staging ring-buffer size for async Transfer queue uploads (default 32 MiB).
    u64 stagingRingSizeBytes = 32ull * 1024ull * 1024ull;
};

struct AsyncBufferUpload {
    BufferHandle dstBuffer{};
    u64 dstOffset = 0ull;
    const void* data = nullptr;
    u64 sizeBytes = 0ull;
};

struct StagingRingStats {
    u64 capacityBytes = 0ull;
    u64 inFlightBytes = 0ull;
    u64 totalUploadedBytes = 0ull;
    u64 uploadSubmissions = 0ull;
    u64 deferredDestroysPending = 0ull;
};

struct TextureMipUpload {
    u32 mipLevel = 0u;
    u32 arrayLayer = 0u;
    std::span<const u8> data;
};

struct TimelineWait {
    QueueType queue = QueueType::Graphics;
    u64 value = 0ull;
    PipelineStage stage = PipelineStage::AllCommands;
};

struct SubmitInfo {
    std::vector<TimelineWait> waits;
};

class Device {
public:
    virtual ~Device() = default;

    [[nodiscard]] virtual const DeviceCapabilities& capabilities() const noexcept = 0;
    [[nodiscard]] virtual const BindlessHeap& bindlessHeap() const noexcept = 0;

    // Validation diagnostics
    [[nodiscard]] virtual bool validationEnabled() const noexcept = 0;
    [[nodiscard]] virtual u64 validationErrorCount() const noexcept = 0;
    [[nodiscard]] virtual u64 validationWarningCount() const noexcept = 0;
    virtual void resetValidationCounters() noexcept = 0;

    // Buffers
    [[nodiscard]] virtual Result<BufferHandle> createBuffer(const BufferDesc& desc) = 0;
    virtual void destroyBuffer(BufferHandle handle) = 0;
    [[nodiscard]] virtual Result<BufferInfo> bufferInfo(BufferHandle handle) const = 0;
    [[nodiscard]] virtual u64 getBufferDeviceAddress(BufferHandle handle) const noexcept = 0;
    [[nodiscard]] virtual Result<void*> mapBuffer(BufferHandle handle) = 0;
    virtual void unmapBuffer(BufferHandle handle) = 0;
    [[nodiscard]] virtual Status uploadBuffer(BufferHandle handle, const void* data, u64 sizeBytes,
                                              u64 dstOffset = 0ull) = 0;
    // Read host-visible memory after the caller has waited for GPU writes to complete.
    [[nodiscard]] virtual Status readBuffer(BufferHandle handle, void* data, u64 sizeBytes,
                                            u64 srcOffset = 0ull) = 0;

    // Textures & transient VRAM aliasing
    [[nodiscard]] virtual Result<TextureHandle> createTexture(const TextureDesc& desc) = 0;
    [[nodiscard]] virtual Result<MemoryRequirements>
    queryTextureMemoryRequirements(const TextureDesc& desc) const = 0;
    [[nodiscard]] virtual Result<MemoryBlockHandle>
    allocateTransientMemoryBlock(const TransientMemoryBlockDesc& desc) = 0;
    virtual void freeTransientMemoryBlock(MemoryBlockHandle block) = 0;
    [[nodiscard]] virtual Result<TextureHandle>
    createAliasedTexture(const TextureDesc& desc, MemoryBlockHandle block, u64 offsetBytes) = 0;
    virtual void destroyTexture(TextureHandle handle) = 0;
    [[nodiscard]] virtual Result<TextureInfo> textureInfo(TextureHandle handle) const = 0;
    [[nodiscard]] virtual Status uploadTextureMips(
        TextureHandle handle, std::span<const TextureMipUpload> mips,
        TextureLayout finalLayout = TextureLayout::ShaderReadOnly) = 0;

    // Samplers
    [[nodiscard]] virtual Result<SamplerHandle> createSampler(const SamplerDesc& desc) = 0;
    virtual void destroySampler(SamplerHandle handle) = 0;
    [[nodiscard]] virtual u32 getSamplerBindlessIndex(SamplerHandle handle) const noexcept = 0;

    // Shaders & Pipelines
    [[nodiscard]] virtual Result<ShaderHandle> createShader(const ShaderDesc& desc) = 0;
    virtual void destroyShader(ShaderHandle handle) = 0;
    [[nodiscard]] virtual Result<PipelineHandle>
    createComputePipeline(const ComputePipelineDesc& desc) = 0;
    [[nodiscard]] virtual Result<PipelineHandle>
    createGraphicsPipeline(const GraphicsPipelineDesc& desc) = 0;
    [[nodiscard]] virtual Result<PipelineHandle>
    createRayTracingPipeline(const RayTracingPipelineDesc& desc) = 0;
    virtual void destroyPipeline(PipelineHandle handle) = 0;

    // GPU timestamp query pools
    [[nodiscard]] virtual Result<QueryPoolHandle> createTimestampQueryPool(u32 queryCount) = 0;
    virtual void destroyQueryPool(QueryPoolHandle handle) = 0;
    [[nodiscard]] virtual Result<std::vector<u64>>
    resolveTimestampQueries(QueryPoolHandle handle, u32 firstQuery, u32 queryCount) = 0;

    // Ray Tracing Acceleration Structures (VK_KHR_acceleration_structure / VK_KHR_ray_query / CLAS / OMM)
    [[nodiscard]] virtual Result<AccelerationStructureHandle> createBlas(const BlasDesc& desc) = 0;
    [[nodiscard]] virtual Result<AccelerationStructureHandle>
    createClasBlas(const ClasBlasDesc& desc) = 0;
    [[nodiscard]] virtual Status refitBlas(AccelerationStructureHandle blas,
                                           const BlasDesc& desc) = 0;
    [[nodiscard]] virtual Result<AccelerationStructureHandle> createTlas(const TlasDesc& desc) = 0;
    virtual void destroyAccelerationStructure(AccelerationStructureHandle handle) = 0;
    [[nodiscard]] virtual u32
    getAccelerationStructureBindlessIndex(AccelerationStructureHandle handle) const noexcept = 0;
    [[nodiscard]] virtual u64
    getAccelerationStructureDeviceAddress(AccelerationStructureHandle handle) const noexcept = 0;

    // Command recording, timeline submission & synchronization
    [[nodiscard]] virtual Result<std::unique_ptr<CommandList>>
    beginCommandList(QueueType queue = QueueType::Graphics) = 0;
    [[nodiscard]] virtual Result<u64> submit(std::unique_ptr<CommandList> cmd,
                                             const SubmitInfo& submitInfo = {}) = 0;
    [[nodiscard]] virtual Status submitAndWait(std::unique_ptr<CommandList> cmd) = 0;
    [[nodiscard]] virtual u64 queueTimelineValue(QueueType queue) const noexcept = 0;
    [[nodiscard]] virtual bool isTimelineComplete(QueueType queue, u64 value) const noexcept = 0;
    [[nodiscard]] virtual Status waitTimeline(QueueType queue, u64 value,
                                              u64 timeoutNs = ~0ull) = 0;
    [[nodiscard]] virtual Status waitIdle() = 0;

    // Async Transfer queue ring-buffer uploads & deferred garbage collection (zero waitIdle())
    [[nodiscard]] virtual Result<u64>
    enqueueAsyncBufferUploads(std::span<const AsyncBufferUpload> uploads) = 0;
    virtual void deferDestroyBuffer(BufferHandle handle, QueueType queue, u64 timelineValue) = 0;
    virtual void collectGarbage() = 0;

    // GPU-safe retirement: the object (and its bindless slot) is destroyed only once every
    // submission issued on any queue before this call has completed. Safe to call while
    // frames are in flight; never blocks. Bindless slots are rewritten to a fallback descriptor
    // before being recycled. The handle is invalid as soon as the call returns. Retired objects are
    // reclaimed by collectGarbage(), waitIdle() and opportunistically by later retire/destroy calls.
    // The immediate destroy*() functions also defer the recycling of their bindless slots.
    virtual void retireBuffer(BufferHandle handle) = 0;
    virtual void retireTexture(TextureHandle handle) = 0;
    virtual void retireSampler(SamplerHandle handle) = 0;
    virtual void retireAccelerationStructure(AccelerationStructureHandle handle) = 0;

    // Stable sampled-texture bindless slots: the slot index stays valid while the texture bound
    // behind it is swapped (e.g. texture streaming promotions/evictions). The texture written
    // into a slot must stay alive until it is replaced and the previous frames using it retired.
    // releaseSampledTextureSlot() is GPU-safe (deferred like retireTexture()).
    [[nodiscard]] virtual Result<u32> reserveSampledTextureSlot() = 0;
    [[nodiscard]] virtual Status writeSampledTextureSlot(u32 slot, TextureHandle texture) = 0;
    virtual void releaseSampledTextureSlot(u32 slot) = 0;
    [[nodiscard]] virtual StagingRingStats stagingRingStats() const noexcept = 0;

    // Disk-backed pipeline cache serialization (instant startup across runs)
    [[nodiscard]] virtual Status savePipelineCache(std::string_view filePath) const = 0;
    [[nodiscard]] virtual Result<std::vector<u8>> serializePipelineCache() const = 0;
    [[nodiscard]] virtual u64 pipelineCacheSizeBytes() const noexcept = 0;
    [[nodiscard]] virtual bool pipelineCacheLoadedFromDisk() const noexcept = 0;

    // Device-Lost robustness & GPU crash breadcrumbs / diagnostic checkpoints
    [[nodiscard]] virtual bool isDeviceLost() const noexcept = 0;
    // Returned by value: the info is written by whichever thread detects the loss.
    [[nodiscard]] virtual DeviceLostInfo lastDeviceLostInfo() const = 0;
    virtual void setDeviceLostCallback(DeviceLostCallback callback) = 0;
    virtual void simulateDeviceLostForTesting(std::string_view reason) = 0;
    // Last breadcrumb marker reached on the Graphics queue (see readLastGpuBreadcrumb(QueueType)).
    [[nodiscard]] virtual u32 readLastGpuBreadcrumb() const noexcept = 0;
    // Last breadcrumb marker reached on the given queue. With VK_AMD_buffer_marker the value is the
    // last pass whose commands fully completed; otherwise it is the last pass whose start was
    // reached, and the last pass of a command list once that command list completed.
    [[nodiscard]] virtual u32 readLastGpuBreadcrumb(QueueType queue) const noexcept = 0;
    virtual void registerBreadcrumbLabel(u32 markerId, std::string_view label) = 0;
    [[nodiscard]] virtual std::string breadcrumbLabel(u32 markerId) const = 0;

    // Optional Swapchain (not required in headless/offscreen mode)
    [[nodiscard]] virtual Result<std::unique_ptr<Swapchain>>
    createSwapchain(const SwapchainDesc& desc) = 0;
};

[[nodiscard]] Result<std::unique_ptr<Device>> createVulkanDevice(const DeviceDesc& desc = {});

} // namespace cyveyl::rhi
