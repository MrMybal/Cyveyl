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
    bool hasDescriptorBuffer = false;
    bool hasTextureCompressionBc = false;
    bool hasTextureCompressionAstc = false;

    // Queue capabilities
    bool hasDedicatedComputeQueue = false;
    bool hasDedicatedTransferQueue = false;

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
    virtual void destroyPipeline(PipelineHandle handle) = 0;

    // GPU timestamp query pools
    [[nodiscard]] virtual Result<QueryPoolHandle> createTimestampQueryPool(u32 queryCount) = 0;
    virtual void destroyQueryPool(QueryPoolHandle handle) = 0;
    [[nodiscard]] virtual Result<std::vector<u64>>
    resolveTimestampQueries(QueryPoolHandle handle, u32 firstQuery, u32 queryCount) = 0;

    // Ray Tracing Acceleration Structures (VK_KHR_acceleration_structure / VK_KHR_ray_query)
    [[nodiscard]] virtual Result<AccelerationStructureHandle> createBlas(const BlasDesc& desc) = 0;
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
    [[nodiscard]] virtual Status waitTimeline(QueueType queue, u64 value,
                                              u64 timeoutNs = ~0ull) = 0;
    [[nodiscard]] virtual Status waitIdle() = 0;

    // Optional Swapchain (not required in headless/offscreen mode)
    [[nodiscard]] virtual Result<std::unique_ptr<Swapchain>>
    createSwapchain(const SwapchainDesc& desc) = 0;
};

[[nodiscard]] Result<std::unique_ptr<Device>> createVulkanDevice(const DeviceDesc& desc = {});

} // namespace cyveyl::rhi
