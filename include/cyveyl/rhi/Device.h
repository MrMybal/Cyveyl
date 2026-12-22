#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/BindlessHeap.h"
#include "cyveyl/rhi/CommandList.h"
#include "cyveyl/rhi/Resources.h"
#include "cyveyl/rhi/Swapchain.h"

#include <array>
#include <cstddef>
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

    // Compute numerics & matrix units (enabled whenever present). VK_KHR_cooperative_matrix is
    // the cross-vendor Khronos extension. Cyveyl's own code depends on no vendor extension.
    bool hasShaderFloat16 = false;
    bool hasVulkanMemoryModel = false; // vulkanMemoryModel + vulkanMemoryModelDeviceScope
    u32 subgroupSize = 0u;             // default subgroup size
    u32 minSubgroupSize = 0u;
    u32 maxSubgroupSize = 0u;
    bool hasSubgroupSizeControl = false; // subgroupSizeControl + computeFullSubgroups (compute)
    bool hasCooperativeMatrixKhr = false;
    std::vector<CooperativeMatrixShape> cooperativeMatrixShapes;

    // Enabled only when the host asks for them (DeviceDesc::hostDeviceRequest) and the device has
    // them: each flag says the extension and its feature were really enabled.
    // VK_NV_cooperative_vector (cooperativeVector); never when DeviceDesc::disableCooperativeVector.
    bool hasCooperativeVectorNv = false;
    // VK_KHR_present_id / VK_KHR_present_wait (presentId / presentWait), for the host's frame
    // pacing (Swapchain::presentWithId, waitForPresent). Only on a device with VK_KHR_swapchain
    // (DeviceDesc::headless = false); present_wait also needs present_id.
    bool hasPresentId = false;
    bool hasPresentWait = false;
    bool hasPushDescriptor = false;          // VK_KHR_push_descriptor
    bool hasShaderAtomicFloat = false;       // VK_EXT_shader_atomic_float (shaderBufferFloat32AtomicAdd)
    bool hasReplicatedComposites = false;    // VK_EXT_shader_replicated_composites
    bool hasShaderIntegerDotProduct = false; // Vulkan 1.3 shaderIntegerDotProduct
    // Enabled by Cyveyl whenever present.
    bool hasShaderInt16 = false;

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
    u32 maxDrawIndirectCount = 1u; // draws of one drawIndirect() or drawIndirectCount()
    u32 maxComputeWorkGroupInvocations = 0u;
    u64 minStorageBufferOffsetAlignment = 16ull;
    // Highest MSAA sample count usable for color AND depth attachments (1, 2, 4 or 8)
    u32 maxMsaaSamples = 1u;
    // Every MSAA sample count usable for color AND depth attachments: bit n is set when n samples
    // are (1 always). A device may lack a count below its maximum (llvmpipe has 1 and 4).
    u32 msaaSampleCounts = 1u;
    // Subgroup ballot and arithmetic operations available in fragment shaders
    bool hasFragmentSubgroupOps = false;
    // Same operations in compute shaders (MassiveInstancing.slang wave-aggregated atomics)
    bool hasComputeSubgroupOps = false;
    // VK_EXT_mesh_shader limits (0 without mesh shaders). The specification only guarantees
    // 65535 per dimension and 2^22 in total.
    std::array<u32, 3> maxMeshWorkGroupCount{0u, 0u, 0u};
    u32 maxMeshWorkGroupTotalCount = 0u;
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

// Cyngine (neural rendering, CyNNL): what the host asks to enable on the VkDevice on top of what
// Cyveyl enables itself. The Vulkan objects are opaque here so that this header needs no Vulkan
// header; cyveyl/interop/VulkanInterop.h gives typed access.
struct HostDeviceQuery {
    void* instance = nullptr;       // VkInstance
    void* physicalDevice = nullptr; // VkPhysicalDevice: the one Cyveyl selected
    // PFN_vkGetInstanceProcAddr, to be cast back by the host.
    void (*getInstanceProcAddr)() = nullptr;
};

struct HostDeviceRequest {
    // Device extensions to enable. One the device does not have is skipped, not an error:
    // Device::enabledDeviceExtensions() lists what was enabled.
    std::vector<std::string> extensions;
    // Head of a pNext chain of Vulkan feature structures (VkPhysicalDeviceFeatures2,
    // VkPhysicalDeviceVulkan11/12/13/14Features, extension feature structures), as from
    // cynnl::vk::DeviceRequirements::featureChain(). Cyveyl merges it into its own chain:
    // - a structure Cyveyl already chains, or one promoted into Vulkan 1.1-1.3 (e.g.
    //   VkPhysicalDeviceShaderFloat16Int8Features), is ORed into Cyveyl's structure;
    // - a known extension structure is copied, and dropped when its extension is not enabled;
    // - an unknown structure is linked as it is (Cyveyl rewrites its pNext): the host keeps it
    //   alive as long as the device.
    // Every feature is then limited to what the device supports. Only read during
    // createVulkanDevice(), apart from the unknown structures.
    void* featureChain = nullptr;
};

// Called once, after Cyveyl selected the physical device and before vkCreateDevice.
using HostDeviceRequestCallback = std::function<HostDeviceRequest(const HostDeviceQuery& query)>;

// Cyngine: the host's CPU allocation functions (its memory accounting). Either all three are set
// or none. They may be called from any thread, at any time between createVulkanDevice() and the
// device's destruction, and must be thread-safe.
//   allocate:   `size` bytes aligned to `alignment` (a power of two), nullptr on failure;
//   reallocate: `memory` (never nullptr) resized to `size` (never 0) with the same alignment,
//               its first min(old, new) bytes kept, nullptr on failure (`memory` then untouched);
//   free:       releases `memory` (never nullptr).
// Cyveyl gives them to Vulkan as VkAllocationCallbacks for every object it creates (the instance
// and the device included, so the driver's CPU memory is counted) and to VMA for its own
// bookkeeping. interop::VulkanDeviceInfo::allocationCallbacks hands the same callbacks to the
// host, which must use them for the objects Cyveyl destroys (SwapchainDesc::createSurface).
struct HostAllocationCallbacks {
    void* userData = nullptr;
    void* (*allocate)(void* userData, std::size_t size, std::size_t alignment) = nullptr;
    void* (*reallocate)(void* userData, void* memory, std::size_t size,
                        std::size_t alignment) = nullptr;
    void (*free)(void* userData, void* memory) = nullptr;
};

struct DeviceDesc {
    std::string applicationName = "Cyveyl";
    bool enableValidation = true;
    bool requireValidationLayers = false;
    bool enableGpuAssistedValidation = false;
    // With enableValidation: the layer also looks for commands that read or write the same memory
    // without a barrier between them ("... hazard detected"), at a cost of CPU time. It sees
    // copies, attachments, acceleration structure builds and what layout transitions protect; it
    // does not see what a shader reaches through a device address or the bindless arrays.
    bool enableSynchronizationValidation = false;
    bool headless = true;
    // Cyngine: instance extensions the host's window library needs to present to its windows
    // (CySlyn: requiredVulkanInstanceExtensions). Used when headless is false; an extension the
    // system does not have is an error.
    std::vector<std::string> instanceExtensions;
    bool preferDiscreteGpu = true;
    i32 preferredDeviceIndex = -1; // -1 = automatic selection
    BindlessHeapConfig bindlessConfig{};
    ValidationCallback validationCallback{};
    DeviceLostCallback deviceLostCallback{};
    // Optional on-disk VkPipelineCache path (loaded on init, saved automatically on shutdown), in
    // UTF-8 (pathToUtf8 of cyveyl/core/Path.h for a std::filesystem::path).
    std::string pipelineCachePath;
    // Persistent host-visible staging ring-buffer size for async Transfer queue uploads (default 32 MiB).
    u64 stagingRingSizeBytes = 32ull * 1024ull * 1024ull;
    // Cyngine: extensions and features the host needs (see HostDeviceRequest). Empty: Cyveyl
    // creates the device exactly as without it.
    HostDeviceRequestCallback hostDeviceRequest{};
    // Never enable VK_NV_cooperative_vector, even when the host asks for it and the device has it:
    // forces the path without it (comparisons, tests, faulty drivers).
    bool disableCooperativeVector = false;
    // Cyngine: the host's allocation functions (see HostAllocationCallbacks). Empty: the
    // driver's and VMA's defaults.
    HostAllocationCallbacks hostAllocation{};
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

// Device::memoryStats(): GPU memory the device holds through its allocator, every heap together
// (buffers, images, acceleration structures, staging, transient blocks).
struct DeviceMemoryStats {
    u64 allocationCount = 0ull; // live allocations
    u64 allocationBytes = 0ull; // bytes of those allocations
    u64 blockCount = 0ull;      // driver memory objects behind them
    u64 blockBytes = 0ull;      // bytes of those memory objects (allocations plus free space)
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

// Device::resolveTimestampQueries(): a query that has no result yet.
inline constexpr u64 kUnavailableTimestamp = ~0ull;

class Device {
public:
    virtual ~Device() = default;

    [[nodiscard]] virtual const DeviceCapabilities& capabilities() const noexcept = 0;
    [[nodiscard]] virtual const BindlessHeap& bindlessHeap() const noexcept = 0;
    // Device extensions really enabled (Cyveyl's and the host's), valid as long as the device.
    [[nodiscard]] virtual std::span<const char* const> enabledDeviceExtensions() const noexcept = 0;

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
    // Copies `data` before it returns. In GPU memory, the copy itself is a submission of the
    // Graphics queue that the call does not wait for: see "Work of the device" below.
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
    // Never waits: a query without a result (not written since its reset, or by a command list
    // that has not completed) is kUnavailableTimestamp.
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
    // StatusCode::Timeout when timeoutNs ran out before `value` completed.
    [[nodiscard]] virtual Status waitTimeline(QueueType queue, u64 value,
                                              u64 timeoutNs = ~0ull) = 0;
    [[nodiscard]] virtual Status waitIdle() = 0;

    // Work of the device: uploadBuffer() into GPU memory, uploadTextureMips(), createBlas(),
    // createClasBlas(), refitBlas() and createTlas() record and submit commands of their own on the
    // Graphics queue, and return without waiting for them (*). Nothing changes for the caller:
    //  - what was submitted before on the Graphics queue is finished when these commands run, and
    //    what is submitted after sees their result (both barriers are included);
    //  - what is submitted after on another queue through this Device waits for them;
    //  - destroy*() waits for the end of these commands before it frees the object.
    // Only a host that submits to another VkQueue itself has to wait for
    // queueTimelineValue(QueueType::Graphics).
    // (*) A build from a CPU-visible vertex or index buffer does wait: the caller may write it again.
    //
    // UploadBatch (below) groups the work of a thread in one submission instead of one per call.
    // Calls nest; the last endUploadBatch() submits. A Device that does not batch ignores both.
    virtual void beginUploadBatch() {}
    virtual Status endUploadBatch() {
        return Status::ok();
    }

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
    virtual void retirePipeline(PipelineHandle handle) = 0;
    virtual void retireQueryPool(QueryPoolHandle handle) = 0;

    // Stable sampled-texture bindless slots: the slot index stays valid while the texture bound
    // behind it is swapped (e.g. texture streaming promotions/evictions). The texture written
    // into a slot must stay alive until it is replaced and the previous frames using it retired.
    // A write is for the command lists submitted from then on: those in flight keep reading the
    // previous texture. It does not wait for them, unless they hold every copy of the bindless set
    // (more than three frames in flight), or a list being recorded shares the set they use.
    // releaseSampledTextureSlot() is GPU-safe (deferred like retireTexture()).
    [[nodiscard]] virtual Result<u32> reserveSampledTextureSlot() = 0;
    [[nodiscard]] virtual Status writeSampledTextureSlot(u32 slot, TextureHandle texture) = 0;
    virtual void releaseSampledTextureSlot(u32 slot) = 0;
    [[nodiscard]] virtual StagingRingStats stagingRingStats() const noexcept = 0;
    // What the allocator holds now. An object retired (retireBuffer...) still counts until the
    // frames that used it completed and collectGarbage() released it. A Device that does not
    // count returns zeros.
    [[nodiscard]] virtual DeviceMemoryStats memoryStats() const noexcept {
        return {};
    }

    // Disk-backed pipeline cache serialization (instant startup across runs). `filePath` is UTF-8.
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

// Uploads and acceleration structure builds made by this thread while the object lives go into one
// command list, submitted at the end (or before, when the thread submits something else or when the
// batch holds many megabytes). Loading a mesh, or a whole level, is then one submission.
//   rhi::UploadBatch batch(device);
//   ... uploadBuffer / uploadTextureMips / createBlas / createTlas ...
//   Status st = batch.submit();   // also done by the destructor, which drops the error
// While it is open, work given to another thread or to another queue does not see these uploads.
class UploadBatch {
  public:
    explicit UploadBatch(Device& device) : device_(&device) {
        device.beginUploadBatch();
    }
    ~UploadBatch() {
        (void)submit();
    }
    UploadBatch(const UploadBatch&) = delete;
    UploadBatch& operator=(const UploadBatch&) = delete;

    Status submit() {
        Device* device = device_;
        device_ = nullptr;
        return device != nullptr ? device->endUploadBatch() : Status::ok();
    }

  private:
    Device* device_;
};

[[nodiscard]] Result<std::unique_ptr<Device>> createVulkanDevice(const DeviceDesc& desc = {});

} // namespace cyveyl::rhi
