#include "debug/Trace.h"
namespace {
CYVEYL_TRACE_VALUE_DEFINE(kTraceUploadBytes, "Cyveyl.RHI.uploadBytes", "bytes", UInt64);
}
#include "rhi/vulkan/VulkanDevice.h"

#include "cyveyl/core/Log.h"
#include "cyveyl/core/Path.h"
#include "rhi/vulkan/VulkanCommandList.h"
#include "rhi/vulkan/VulkanFeatureChain.h"
#include "rhi/vulkan/AdrenoSpirv.h"
#include "rhi/vulkan/VulkanSwapchain.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <shared_mutex>
#include <utility>

namespace cyveyl::rhi::vk {

namespace {

// DeviceDesc::hostAllocation behind VkAllocationCallbacks (Vulkan's realloc / free conventions)
VKAPI_ATTR void* VKAPI_CALL hostVkAllocate(void* user, std::size_t size, std::size_t alignment,
                                           VkSystemAllocationScope) {
    const auto* h = static_cast<const HostAllocationCallbacks*>(user);
    return size == 0u ? nullptr : h->allocate(h->userData, size, alignment);
}

VKAPI_ATTR void* VKAPI_CALL hostVkReallocate(void* user, void* original, std::size_t size,
                                             std::size_t alignment, VkSystemAllocationScope) {
    const auto* h = static_cast<const HostAllocationCallbacks*>(user);
    if (original == nullptr) {
        return size == 0u ? nullptr : h->allocate(h->userData, size, alignment);
    }
    if (size == 0u) {
        h->free(h->userData, original);
        return nullptr;
    }
    return h->reallocate(h->userData, original, size, alignment);
}

VKAPI_ATTR void VKAPI_CALL hostVkFree(void* user, void* memory) {
    if (memory != nullptr) {
        const auto* h = static_cast<const HostAllocationCallbacks*>(user);
        h->free(h->userData, memory);
    }
}

constexpr u32 kPipelineCacheFileMagic = 0x43505643u; // "CVPC"
// Version 2 (Cyveyl 2.0): caches written by 1.x hold pipelines of the former frame and are ignored.
constexpr u32 kPipelineCacheFileVersion = 2u;

struct PipelineCacheDiskHeader {
    u32 magic = kPipelineCacheFileMagic;
    u32 version = kPipelineCacheFileVersion;
    u32 vendorId = 0u;
    u32 deviceId = 0u;
    u32 driverVersion = 0u;
    u32 reserved = 0u;
    u8 pipelineCacheUuid[VK_UUID_SIZE]{};
    u64 payloadSize = 0ull;
};

bool hasLayer(const std::vector<VkLayerProperties>& layers, const char* name) {
    for (const auto& l : layers) {
        if (std::strcmp(l.layerName, name) == 0) {
            return true;
        }
    }
    return false;
}

bool hasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

std::vector<VkExtensionProperties> enumerateDeviceExtensions(VkPhysicalDevice pd) {
    u32 count = 0u;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    if (count > 0u) {
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, exts.data());
    }
    return exts;
}

VkImageCreateInfo makeVkImageCreateInfo(const TextureDesc& desc, bool aliased,
                                        const std::vector<u32>& concurrentFamilies) {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    if (aliased) {
        info.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
    }
    if (desc.dimension == TextureDimension::TexCube) {
        info.imageType = VK_IMAGE_TYPE_2D;
        info.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    } else if (desc.dimension == TextureDimension::Tex3D) {
        info.imageType = VK_IMAGE_TYPE_3D;
    } else {
        info.imageType = VK_IMAGE_TYPE_2D;
    }
    info.format = toVkFormat(desc.format);
    info.extent = {std::max(1u, desc.extent.width), std::max(1u, desc.extent.height),
                   std::max(1u, desc.extent.depth)};
    info.mipLevels = std::max(1u, desc.mipLevels);
    info.arrayLayers = std::max(1u, desc.arrayLayers);
    info.samples = toVkSampleCount(desc.sampleCount);
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = toVkImageUsage(desc.usage);
    if (concurrentFamilies.size() > 1u) {
        info.sharingMode = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = static_cast<u32>(concurrentFamilies.size());
        info.pQueueFamilyIndices = concurrentFamilies.data();
    } else {
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return info;
}

VkImageViewType toVkImageViewType(TextureDimension dim, u32 arrayLayers) {
    switch (dim) {
    case TextureDimension::Tex3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case TextureDimension::TexCube:
        return arrayLayers > 6u ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
    case TextureDimension::Tex2D:
        return arrayLayers > 1u ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    }
    return VK_IMAGE_VIEW_TYPE_2D;
}

// Runs a callable on scope exit unless dismissed (error-path cleanup).
template <typename Fn>
class ScopeExit {
public:
    explicit ScopeExit(Fn fn) : fn_(std::move(fn)) {}
    ~ScopeExit() {
        if (active_) {
            fn_();
        }
    }
    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
    void dismiss() noexcept {
        active_ = false;
    }

private:
    Fn fn_;
    bool active_ = true;
};

// Deferred device-lost publication (see VulkanDevice::DeviceLostNotifyScope).
thread_local u32 tlsDeviceLostDeferDepth = 0u;
thread_local void* tlsDeviceLostPendingDevice = nullptr;
thread_local std::string tlsDeviceLostPendingContext;

constexpr u64 kBreadcrumbSlotStrideBytes = 16ull;
// Staging memory of the uploads: kept for the next ones up to this size...
constexpr u64 kMaxPersistentUploadStagingBytes = 64ull * 1024ull * 1024ull;
// ...allocated by at least this much at a time...
constexpr u64 kMinUploadStagingBytes = 1024ull * 1024ull;
// ...and never more than this waiting for the GPU: an upload then waits for the oldest one.
constexpr u64 kMaxUploadBytesInFlight = 256ull * 1024ull * 1024ull;
// An open batch submits what it holds once it copied this much.
constexpr u64 kUploadBatchFlushBytes = 64ull * 1024ull * 1024ull;

} // namespace

// While alive, notifyDeviceLost() only flags the device as lost; DeviceLostInfo collection and the
// user callback run when the outermost scope is destroyed. Declare it BEFORE any internal lock so
// that it is destroyed after those locks are released.
class VulkanDevice::DeviceLostNotifyScope {
public:
    explicit DeviceLostNotifyScope(VulkanDevice& device) : device_(device) {
        ++tlsDeviceLostDeferDepth;
    }
    ~DeviceLostNotifyScope() {
        if (--tlsDeviceLostDeferDepth == 0u && tlsDeviceLostPendingDevice == &device_) {
            tlsDeviceLostPendingDevice = nullptr;
            const std::string ctx = std::move(tlsDeviceLostPendingContext);
            tlsDeviceLostPendingContext.clear();
            device_.publishDeviceLost(ctx);
        }
    }
    DeviceLostNotifyScope(const DeviceLostNotifyScope&) = delete;
    DeviceLostNotifyScope& operator=(const DeviceLostNotifyScope&) = delete;

private:
    VulkanDevice& device_;
};

VKAPI_ATTR VkBool32 VKAPI_CALL VulkanDevice::debugMessengerCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT* callbackData, void* userData) {
    auto* self = static_cast<VulkanDevice*>(userData);
    const char* msg = (callbackData != nullptr && callbackData->pMessage != nullptr)
                          ? callbackData->pMessage
                          : "(null)";

    const bool isValidationOrPerf =
        (type & (VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                 VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT)) != 0;

    ValidationSeverity sev = ValidationSeverity::Info;
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
        sev = ValidationSeverity::Error;
        if (self != nullptr) {
            self->validationErrors_.fetch_add(1ull, std::memory_order_relaxed);
        }
    } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0 &&
               isValidationOrPerf) {
        sev = ValidationSeverity::Warning;
        if (self != nullptr) {
            self->validationWarnings_.fetch_add(1ull, std::memory_order_relaxed);
        }
    }

    if (sev == ValidationSeverity::Error) {
        CYVEYL_TRACE_LOG(Error, "Cyveyl.Vulkan.Validation", msg);
    } else if (sev == ValidationSeverity::Warning) {
        CYVEYL_TRACE_LOG(Warning, "Cyveyl.Vulkan.Validation", msg);
    }
    if (self != nullptr && self->validationCallback_) {
        self->validationCallback_(sev, msg);
    } else if (sev != ValidationSeverity::Info) {
        cyveyl::detail::log(sev == ValidationSeverity::Error ? LogLevel::Error : LogLevel::Warning,
                            "Vulkan validation: %s", msg);
    }
    return VK_FALSE;
}

VulkanDevice::~VulkanDevice() {
    shutdown();
}

Status VulkanDevice::initialize(const DeviceDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.initialize");
    shutdown();
    headless_ = desc.headless;
    validationCallback_ = desc.validationCallback;
    deviceLostCallback_ = desc.deviceLostCallback;
    deviceLost_.store(false, std::memory_order_release);
    deviceLostInfo_ = {};
    pipelineCachePath_ = desc.pipelineCachePath;
    pipelineCacheLoadedFromDisk_ = false;

    {
        const HostAllocationCallbacks& ha = desc.hostAllocation;
        const int set = (ha.allocate != nullptr ? 1 : 0) + (ha.reallocate != nullptr ? 1 : 0) +
                        (ha.free != nullptr ? 1 : 0);
        if (set != 0 && set != 3) {
            return Status::error(StatusCode::InvalidArgument,
                                 "DeviceDesc::hostAllocation: allocate, reallocate and free are "
                                 "all set or none");
        }
        hostAllocation_ = ha;
        if (set == 3) {
            vkAllocationCallbacksStorage_ = {};
            vkAllocationCallbacksStorage_.pUserData = &hostAllocation_;
            vkAllocationCallbacksStorage_.pfnAllocation = hostVkAllocate;
            vkAllocationCallbacksStorage_.pfnReallocation = hostVkReallocate;
            vkAllocationCallbacksStorage_.pfnFree = hostVkFree;
            vkAllocationCallbacks_ = &vkAllocationCallbacksStorage_;
        }
    }

    const VkResult volkRes = volkInitialize();
    if (volkRes != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::DeviceCreationFailed, volkRes,
                             "volkInitialize (is a Vulkan 1.3+ driver installed?)");
    }

    const u32 loaderApiVersion = volkGetInstanceVersion();
    if (loaderApiVersion < VK_API_VERSION_1_3) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "Vulkan loader version is older than 1.3");
    }

    // Instance layers & extensions
    u32 layerCount = 0u;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> availableLayers(layerCount);
    if (layerCount > 0u) {
        vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());
    }

    u32 extCount = 0u;
    vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> availableExts(extCount);
    if (extCount > 0u) {
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, availableExts.data());
    }

    std::vector<const char*> enabledLayers;
    std::vector<const char*> enabledInstanceExts;

    constexpr const char* kValidationLayerName = "VK_LAYER_KHRONOS_validation";
    if (desc.enableValidation) {
        if (hasLayer(availableLayers, kValidationLayerName)) {
            enabledLayers.push_back(kValidationLayerName);
            validationEnabled_ = true;
        } else if (desc.requireValidationLayers) {
            return Status::error(StatusCode::UnsupportedFeature,
                                 "VK_LAYER_KHRONOS_validation requested as mandatory but not "
                                 "found (check VK_LAYER_PATH or Vulkan SDK)");
        }
    }

    const bool hasDebugUtils = hasExtension(availableExts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (hasDebugUtils && (validationEnabled_ || desc.enableValidation)) {
        enabledInstanceExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    if (!headless_) {
        if (hasExtension(availableExts, VK_KHR_SURFACE_EXTENSION_NAME)) {
            enabledInstanceExts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
        }
#if defined(_WIN32)
        if (hasExtension(availableExts, VK_KHR_WIN32_SURFACE_EXTENSION_NAME)) {
            enabledInstanceExts.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
        }
#elif defined(__ANDROID__)
        if (hasExtension(availableExts, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME)) {
            enabledInstanceExts.push_back(VK_KHR_ANDROID_SURFACE_EXTENSION_NAME);
        }
#endif
        // Cyngine: what the host's window library asks for (Xlib, Wayland, Win32...).
        for (const std::string& wanted : desc.instanceExtensions) {
            if (!hasExtension(availableExts, wanted.c_str())) {
                return Status::error(StatusCode::UnsupportedFeature,
                                     "Vulkan instance extension required by the window system "
                                     "is not available: " + wanted);
            }
            const bool already =
                std::any_of(enabledInstanceExts.begin(), enabledInstanceExts.end(),
                            [&](const char* name) { return wanted == name; });
            if (!already) {
                enabledInstanceExts.push_back(wanted.c_str());
            }
        }
    }

    // More checks of the validation layer. The extension is the layer's own: the list above, of the
    // loader and the drivers, does not have it.
    VkValidationFeaturesEXT validationFeatures{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    std::array<VkValidationFeatureEnableEXT, 2> validationEnables{};
    u32 validationEnableCount = 0u;
    if (desc.enableGpuAssistedValidation) {
        validationEnables[validationEnableCount++] = VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT;
    }
    if (desc.enableSynchronizationValidation) {
        validationEnables[validationEnableCount++] =
            VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    }
    bool useValidationFeatures = false;
    if (validationEnabled_ && validationEnableCount > 0u) {
        u32 layerExtCount = 0u;
        vkEnumerateInstanceExtensionProperties(kValidationLayerName, &layerExtCount, nullptr);
        std::vector<VkExtensionProperties> layerExts(layerExtCount);
        if (layerExtCount > 0u) {
            vkEnumerateInstanceExtensionProperties(kValidationLayerName, &layerExtCount,
                                                   layerExts.data());
        }
        useValidationFeatures = hasExtension(layerExts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
        if (useValidationFeatures) {
            enabledInstanceExts.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
        } else {
            cyveyl::detail::log(LogLevel::Warning,
                                "The validation layer has no VK_EXT_validation_features: neither "
                                "GPU-assisted nor synchronization validation");
        }
    }

    const u32 requestedApiVersion =
        (loaderApiVersion >= VK_API_VERSION_1_4) ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3;

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = desc.applicationName.c_str();
    appInfo.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    appInfo.pEngineName = "Cyveyl";
    appInfo.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    appInfo.apiVersion = requestedApiVersion;
    instanceApiVersion_ = requestedApiVersion;

    VkDebugUtilsMessengerCreateInfoEXT messengerInfo{
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    messengerInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    messengerInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    messengerInfo.pfnUserCallback = &VulkanDevice::debugMessengerCallback;
    messengerInfo.pUserData = this;

    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &appInfo;
    instanceInfo.enabledLayerCount = static_cast<u32>(enabledLayers.size());
    instanceInfo.ppEnabledLayerNames = enabledLayers.empty() ? nullptr : enabledLayers.data();
    instanceInfo.enabledExtensionCount = static_cast<u32>(enabledInstanceExts.size());
    instanceInfo.ppEnabledExtensionNames =
        enabledInstanceExts.empty() ? nullptr : enabledInstanceExts.data();

    // Instance chain: instanceInfo -> [validationFeatures] -> messengerInfo. The messenger create
    // info itself keeps pNext == nullptr so it can be reused for vkCreateDebugUtilsMessengerEXT.
    const bool wantMessenger = hasDebugUtils && (validationEnabled_ || desc.enableValidation);
    if (wantMessenger) {
        instanceInfo.pNext = &messengerInfo;
    }
    if (useValidationFeatures) {
        validationFeatures.enabledValidationFeatureCount = validationEnableCount;
        validationFeatures.pEnabledValidationFeatures = validationEnables.data();
        validationFeatures.pNext = instanceInfo.pNext;
        instanceInfo.pNext = &validationFeatures;
    }

    VkResult res = vkCreateInstance(&instanceInfo, allocationCallbacks(), &instance_);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res, "vkCreateInstance");
    }
    volkLoadInstance(instance_);

    if (wantMessenger && vkCreateDebugUtilsMessengerEXT != nullptr) {
        messengerInfo.pNext = nullptr;
        const VkResult msgRes =
            vkCreateDebugUtilsMessengerEXT(instance_, &messengerInfo, allocationCallbacks(), &debugMessenger_);
        if (msgRes != VK_SUCCESS) {
            debugMessenger_ = VK_NULL_HANDLE;
            if (desc.requireValidationLayers) {
                shutdown();
                return vkErrorStatus(StatusCode::DeviceCreationFailed, msgRes,
                                     "vkCreateDebugUtilsMessengerEXT");
            }
            cyveyl::detail::log(LogLevel::Warning,
                                "vkCreateDebugUtilsMessengerEXT failed (%s); validation messages "
                                "will not be reported",
                                vkResultName(msgRes));
        }
    }

    // Physical device selection
    u32 pdCount = 0u;
    vkEnumeratePhysicalDevices(instance_, &pdCount, nullptr);
    if (pdCount == 0u) {
        shutdown();
        return Status::error(StatusCode::DeviceCreationFailed, "No Vulkan physical devices found");
    }
    std::vector<VkPhysicalDevice> physicalDevices(pdCount);
    vkEnumeratePhysicalDevices(instance_, &pdCount, physicalDevices.data());

    auto scorePhysicalDevice = [&](VkPhysicalDevice pd) -> i32 {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) {
            return -1;
        }
        i32 score = 100;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            score += desc.preferDiscreteGpu ? 1000 : 100;
        } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            score += desc.preferDiscreteGpu ? 200 : 500;
        }
        const auto exts = enumerateDeviceExtensions(pd);
        if (hasExtension(exts, VK_KHR_RAY_QUERY_EXTENSION_NAME)) {
            score += 50;
        }
        if (hasExtension(exts, VK_EXT_MESH_SHADER_EXTENSION_NAME)) {
            score += 25;
        }
        return score;
    };

    if (desc.preferredDeviceIndex >= 0 &&
        static_cast<u32>(desc.preferredDeviceIndex) < pdCount) {
        VkPhysicalDevice preferred = physicalDevices[static_cast<usize>(desc.preferredDeviceIndex)];
        if (scorePhysicalDevice(preferred) < 0) {
            shutdown();
            return Status::error(StatusCode::UnsupportedFeature,
                                 "DeviceDesc::preferredDeviceIndex selects a physical device that "
                                 "does not support Vulkan 1.3");
        }
        physicalDevice_ = preferred;
    } else {
        i32 bestScore = -1;
        for (VkPhysicalDevice pd : physicalDevices) {
            const i32 s = scorePhysicalDevice(pd);
            if (s > bestScore) {
                bestScore = s;
                physicalDevice_ = pd;
            }
        }
    }

    if (physicalDevice_ == VK_NULL_HANDLE) {
        shutdown();
        return Status::error(StatusCode::UnsupportedFeature,
                             "No Vulkan 1.3+ capable physical device found");
    }

    // Query properties and dynamic hardware capabilities
    VkPhysicalDeviceVulkan12Properties props12{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan11Properties props11{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties props13{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &props12;
    props12.pNext = &props11;
    props11.pNext = &props13;
    vkGetPhysicalDeviceProperties2(physicalDevice_, &props2);

    const auto devExts = enumerateDeviceExtensions(physicalDevice_);

    const bool extRayQuery = hasExtension(devExts, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                             hasExtension(devExts, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                             hasExtension(devExts, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    const bool extRtPipeline =
        extRayQuery && hasExtension(devExts, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    const bool extMeshShader = hasExtension(devExts, VK_EXT_MESH_SHADER_EXTENSION_NAME);
    const bool extClas =
        extRayQuery && hasExtension(devExts, VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    // VK_NV_ray_tracing_invocation_reorder depends on VK_KHR_ray_tracing_pipeline.
    const bool extSer =
        extRtPipeline &&
        hasExtension(devExts, VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
    const bool extBufferMarker = hasExtension(devExts, VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    const bool extOmm =
        extRayQuery && hasExtension(devExts, VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
    const bool extDescBuffer = hasExtension(devExts, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
    const bool extFsr = hasExtension(devExts, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
    const bool extCheckpoints =
        hasExtension(devExts, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    const bool extSwapchain =
        !headless_ && hasExtension(devExts, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    const bool extCoopMatrix = hasExtension(devExts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

    // Query optional RT/OMM/CLAS/SER/Multiview properties
    VkPhysicalDeviceMultiviewProperties propsMultiview{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR propsRtPipeline{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
    VkPhysicalDeviceOpacityMicromapPropertiesEXT propsOmm{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_PROPERTIES_EXT};
    VkPhysicalDeviceClusterAccelerationStructurePropertiesNV propsClas{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV};
    VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV propsSer{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_NV};
    VkPhysicalDeviceAccelerationStructurePropertiesKHR propsAccel{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceMeshShaderPropertiesEXT propsMesh{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
    {
        VkPhysicalDeviceProperties2 extProps2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        void** pTail = &extProps2.pNext;
        auto appendProp = [&](void* s, void*& nextField) {
            *pTail = s;
            nextField = nullptr;
            pTail = &nextField;
        };
        appendProp(&propsMultiview, propsMultiview.pNext);
        if (extRayQuery) {
            appendProp(&propsAccel, propsAccel.pNext);
        }
        if (extRtPipeline) {
            appendProp(&propsRtPipeline, propsRtPipeline.pNext);
        }
        if (extMeshShader) {
            appendProp(&propsMesh, propsMesh.pNext);
        }
        if (extOmm) {
            appendProp(&propsOmm, propsOmm.pNext);
        }
        if (extClas) {
            appendProp(&propsClas, propsClas.pNext);
        }
        if (extSer) {
            appendProp(&propsSer, propsSer.pNext);
        }
        if (extProps2.pNext != nullptr) {
            vkGetPhysicalDeviceProperties2(physicalDevice_, &extProps2);
        }
    }

    VkPhysicalDeviceVulkan11Features query11{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features query12{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features query13{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 query2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    query2.pNext = &query11;
    query11.pNext = &query12;
    query12.pNext = &query13;

    void** tail = &query13.pNext;
    auto appendQuery = [&](void* featStruct, void*& nextField) {
        *tail = featStruct;
        nextField = nullptr;
        tail = &nextField;
    };

    VkPhysicalDeviceRayQueryFeaturesKHR queryRayQuery{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR queryAccel{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR queryRtPipeline{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    VkPhysicalDeviceMeshShaderFeaturesEXT queryMesh{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceClusterAccelerationStructureFeaturesNV queryClas{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV};
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV querySer{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV};
    VkPhysicalDeviceOpacityMicromapFeaturesEXT queryOmm{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
    VkPhysicalDeviceDescriptorBufferFeaturesEXT queryDescBuffer{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT};
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR queryFsr{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR queryCoopMatrix{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};

    if (extRayQuery) {
        appendQuery(&queryRayQuery, queryRayQuery.pNext);
        appendQuery(&queryAccel, queryAccel.pNext);
    }
    if (extRtPipeline) {
        appendQuery(&queryRtPipeline, queryRtPipeline.pNext);
    }
    if (extMeshShader) {
        appendQuery(&queryMesh, queryMesh.pNext);
    }
    if (extClas) {
        appendQuery(&queryClas, queryClas.pNext);
    }
    if (extSer) {
        appendQuery(&querySer, querySer.pNext);
    }
    if (extOmm) {
        appendQuery(&queryOmm, queryOmm.pNext);
    }
    if (extDescBuffer) {
        appendQuery(&queryDescBuffer, queryDescBuffer.pNext);
    }
    if (extFsr) {
        appendQuery(&queryFsr, queryFsr.pNext);
    }
    if (extCoopMatrix) {
        appendQuery(&queryCoopMatrix, queryCoopMatrix.pNext);
    }

    vkGetPhysicalDeviceFeatures2(physicalDevice_, &query2);

    // Populate capabilities
    capabilities_.apiVersionMajor = VK_API_VERSION_MAJOR(props2.properties.apiVersion);
    capabilities_.apiVersionMinor = VK_API_VERSION_MINOR(props2.properties.apiVersion);
    capabilities_.apiVersionPatch = VK_API_VERSION_PATCH(props2.properties.apiVersion);
    capabilities_.vendorId = props2.properties.vendorID;
    capabilities_.deviceId = props2.properties.deviceID;
    capabilities_.driverVersion = props2.properties.driverVersion;
    std::memcpy(pipelineCacheUuid_, props2.properties.pipelineCacheUUID, VK_UUID_SIZE);
    capabilities_.deviceName = props2.properties.deviceName;
    capabilities_.isDiscreteGpu =
        props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;

    capabilities_.hasDynamicRendering = (query13.dynamicRendering == VK_TRUE);
    capabilities_.hasSynchronization2 = (query13.synchronization2 == VK_TRUE);
    capabilities_.hasTimelineSemaphore = (query12.timelineSemaphore == VK_TRUE);
    capabilities_.hasBufferDeviceAddress = (query12.bufferDeviceAddress == VK_TRUE);
    capabilities_.hasDescriptorIndexing =
        (query12.descriptorIndexing == VK_TRUE && query12.descriptorBindingPartiallyBound == VK_TRUE &&
         query12.runtimeDescriptorArray == VK_TRUE);
    capabilities_.hasScalarBlockLayout = (query12.scalarBlockLayout == VK_TRUE);
    capabilities_.hasStorage16Bit = (query11.storageBuffer16BitAccess == VK_TRUE);
    capabilities_.hasStorage8Bit = (query12.storageBuffer8BitAccess == VK_TRUE);

    capabilities_.hasRayQuery =
        extRayQuery && queryRayQuery.rayQuery == VK_TRUE &&
        queryAccel.accelerationStructure == VK_TRUE;
    capabilities_.hasRayTracingPipeline =
        extRtPipeline && capabilities_.hasRayQuery &&
        queryRtPipeline.rayTracingPipeline == VK_TRUE;
    if (capabilities_.hasRayTracingPipeline) {
        rtShaderGroupHandleSize_ = std::max(1u, propsRtPipeline.shaderGroupHandleSize);
        rtShaderGroupHandleAlignment_ = std::max(1u, propsRtPipeline.shaderGroupHandleAlignment);
        rtShaderGroupBaseAlignment_ = std::max(1u, propsRtPipeline.shaderGroupBaseAlignment);
        rtMaxRayRecursionDepth_ = std::max(1u, propsRtPipeline.maxRayRecursionDepth);
    }
    capabilities_.hasMeshShaders =
        extMeshShader && queryMesh.meshShader == VK_TRUE && queryMesh.taskShader == VK_TRUE;
    if (capabilities_.hasMeshShaders) {
        capabilities_.maxMeshWorkGroupCount = {propsMesh.maxMeshWorkGroupCount[0],
                                               propsMesh.maxMeshWorkGroupCount[1],
                                               propsMesh.maxMeshWorkGroupCount[2]};
        capabilities_.maxMeshWorkGroupTotalCount = propsMesh.maxMeshWorkGroupTotalCount;
    }
    capabilities_.hasClusterAccelerationStructure =
        extClas && capabilities_.hasRayQuery &&
        queryClas.clusterAccelerationStructure == VK_TRUE;
    capabilities_.hasShaderExecutionReordering =
        extSer && capabilities_.hasRayTracingPipeline &&
        querySer.rayTracingInvocationReorder == VK_TRUE;
    capabilities_.hasHardwareSerReordering =
        capabilities_.hasShaderExecutionReordering &&
        (propsSer.rayTracingInvocationReorderReorderingHint ==
         VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_NV);
    capabilities_.hasOpacityMicromap =
        extOmm && capabilities_.hasRayQuery && queryOmm.micromap == VK_TRUE;
    capabilities_.maxOpacity2StateSubdivisionLevel =
        capabilities_.hasOpacityMicromap ? propsOmm.maxOpacity2StateSubdivisionLevel : 0u;
    if (capabilities_.hasClusterAccelerationStructure) {
        capabilities_.maxClusterGeometryIndex = propsClas.maxClusterGeometryIndex;
        clasClusterByteAlignment_ = std::max<u64>(256ull, propsClas.clusterByteAlignment);
        clasBottomLevelByteAlignment_ =
            std::max<u64>(256ull, propsClas.clusterBottomLevelByteAlignment);
        clasScratchByteAlignment_ = std::max<u64>(256ull, propsClas.clusterScratchByteAlignment);
        clasMaxVerticesPerCluster_ = std::max<u32>(64u, propsClas.maxVerticesPerCluster);
        clasMaxTrianglesPerCluster_ = std::max<u32>(124u, propsClas.maxTrianglesPerCluster);
    }
    capabilities_.hasDescriptorBuffer =
        extDescBuffer && queryDescBuffer.descriptorBuffer == VK_TRUE;
    capabilities_.hasMultiview = (query11.multiview == VK_TRUE);
    capabilities_.maxMultiviewViewCount =
        capabilities_.hasMultiview ? std::max(1u, propsMultiview.maxMultiviewViewCount) : 1u;
    capabilities_.hasFragmentShadingRate =
        extFsr && queryFsr.pipelineFragmentShadingRate == VK_TRUE;
    capabilities_.hasDiagnosticCheckpoints = extCheckpoints;

    // Compute numerics & matrix units (Cyveyl Neural)
    capabilities_.hasShaderFloat16 = (query12.shaderFloat16 == VK_TRUE);
    capabilities_.hasVulkanMemoryModel = (query12.vulkanMemoryModel == VK_TRUE &&
                                          query12.vulkanMemoryModelDeviceScope == VK_TRUE);
    capabilities_.subgroupSize = props11.subgroupSize;
    capabilities_.minSubgroupSize =
        props13.minSubgroupSize != 0u ? props13.minSubgroupSize : props11.subgroupSize;
    capabilities_.maxSubgroupSize =
        props13.maxSubgroupSize != 0u ? props13.maxSubgroupSize : props11.subgroupSize;
    capabilities_.hasSubgroupSizeControl =
        query13.subgroupSizeControl == VK_TRUE && query13.computeFullSubgroups == VK_TRUE &&
        (props13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u;
    capabilities_.hasCooperativeMatrixKhr =
        extCoopMatrix && queryCoopMatrix.cooperativeMatrix == VK_TRUE &&
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR != nullptr;
    capabilities_.cooperativeMatrixShapes.clear();
    if (capabilities_.hasCooperativeMatrixKhr) {
        u32 shapeCount = 0u;
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physicalDevice_, &shapeCount, nullptr);
        std::vector<VkCooperativeMatrixPropertiesKHR> shapes(
            shapeCount, VkCooperativeMatrixPropertiesKHR{
                            VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        if (shapeCount > 0u) {
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physicalDevice_, &shapeCount,
                                                              shapes.data());
        }
        auto toNumeric = [](VkComponentTypeKHR t) {
            switch (t) {
            case VK_COMPONENT_TYPE_FLOAT16_KHR: return NumericType::F16;
            case VK_COMPONENT_TYPE_FLOAT32_KHR: return NumericType::F32;
            case VK_COMPONENT_TYPE_FLOAT64_KHR: return NumericType::F64;
            case VK_COMPONENT_TYPE_BFLOAT16_KHR: return NumericType::BF16;
            case VK_COMPONENT_TYPE_SINT8_KHR: return NumericType::I8;
            case VK_COMPONENT_TYPE_UINT8_KHR: return NumericType::U8;
            case VK_COMPONENT_TYPE_SINT16_KHR: return NumericType::I16;
            case VK_COMPONENT_TYPE_UINT16_KHR: return NumericType::U16;
            case VK_COMPONENT_TYPE_SINT32_KHR: return NumericType::I32;
            case VK_COMPONENT_TYPE_UINT32_KHR: return NumericType::U32;
            case VK_COMPONENT_TYPE_SINT64_KHR: return NumericType::I64;
            case VK_COMPONENT_TYPE_UINT64_KHR: return NumericType::U64;
            default: return NumericType::Unknown;
            }
        };
        for (u32 i = 0u; i < shapeCount; ++i) {
            const VkCooperativeMatrixPropertiesKHR& s = shapes[i];
            CooperativeMatrixShape shape{};
            shape.m = s.MSize;
            shape.n = s.NSize;
            shape.k = s.KSize;
            shape.aType = toNumeric(s.AType);
            shape.bType = toNumeric(s.BType);
            shape.cType = toNumeric(s.CType);
            shape.resultType = toNumeric(s.ResultType);
            shape.saturatingAccumulation = (s.saturatingAccumulation == VK_TRUE);
            shape.subgroupScope = (s.scope == VK_SCOPE_SUBGROUP_KHR);
            capabilities_.cooperativeMatrixShapes.push_back(shape);
        }
    }
    capabilities_.hasTextureCompressionBc = (query2.features.textureCompressionBC == VK_TRUE);
    capabilities_.hasTextureCompressionAstc =
        (query2.features.textureCompressionASTC_LDR == VK_TRUE);

    {
        const VkPhysicalDeviceLimits& lim = props2.properties.limits;
        const VkSampleCountFlags both =
            lim.framebufferColorSampleCounts & lim.framebufferDepthSampleCounts;
        capabilities_.maxMsaaSamples = 1u;
        capabilities_.msaaSampleCounts = 1u;
        for (const u32 n : {2u, 4u, 8u}) {
            if ((both & static_cast<VkSampleCountFlags>(n)) != 0u) {
                capabilities_.maxMsaaSamples = n;
                capabilities_.msaaSampleCounts |= n;
            }
        }
        constexpr VkSubgroupFeatureFlags kFragmentOps =
            VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
            VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        capabilities_.hasFragmentSubgroupOps =
            (props11.subgroupSupportedStages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
            (props11.subgroupSupportedOperations & kFragmentOps) == kFragmentOps;
        capabilities_.hasComputeSubgroupOps =
            (props11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
            (props11.subgroupSupportedOperations & kFragmentOps) == kFragmentOps;
    }
    capabilities_.timestampPeriodNs = props2.properties.limits.timestampPeriod;
    capabilities_.maxPushConstantsSize = props2.properties.limits.maxPushConstantsSize;
    capabilities_.maxBindlessSampledImages =
        props12.maxDescriptorSetUpdateAfterBindSampledImages;
    capabilities_.maxBindlessStorageImages =
        props12.maxDescriptorSetUpdateAfterBindStorageImages;
    capabilities_.maxBindlessStorageBuffers =
        props12.maxDescriptorSetUpdateAfterBindStorageBuffers;
    capabilities_.maxBindlessSamplers = props12.maxDescriptorSetUpdateAfterBindSamplers;
    capabilities_.maxDrawIndirectCount = props2.properties.limits.maxDrawIndirectCount;
    capabilities_.maxComputeWorkGroupCount = {
        props2.properties.limits.maxComputeWorkGroupCount[0],
        props2.properties.limits.maxComputeWorkGroupCount[1],
        props2.properties.limits.maxComputeWorkGroupCount[2],
    };
    capabilities_.maxComputeWorkGroupInvocations =
        props2.properties.limits.maxComputeWorkGroupInvocations;
    capabilities_.minStorageBufferOffsetAlignment =
        props2.properties.limits.minStorageBufferOffsetAlignment;

    if (!capabilities_.hasDynamicRendering || !capabilities_.hasSynchronization2 ||
        !capabilities_.hasTimelineSemaphore || !capabilities_.hasBufferDeviceAddress ||
        !capabilities_.hasDescriptorIndexing || !capabilities_.hasScalarBlockLayout) {
        shutdown();
        return Status::error(StatusCode::UnsupportedFeature,
                             "Selected GPU does not support required Vulkan 1.3 baseline features "
                             "(DynamicRendering, Sync2, TimelineSemaphore, BDA, Bindless, Scalar)");
    }

    // Queue family discovery: Graphics + dedicated AsyncCompute + dedicated Transfer
    u32 qfCount = 0u;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfProps(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &qfCount, qfProps.data());

    u32 graphicsFamily = kInvalidIndex;
    u32 computeFamily = kInvalidIndex;
    u32 transferFamily = kInvalidIndex;

    for (u32 i = 0u; i < qfCount; ++i) {
        if ((qfProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 &&
            (qfProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            graphicsFamily = i;
            break;
        }
    }
    for (u32 i = 0u; i < qfCount; ++i) {
        if (i != graphicsFamily && (qfProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 &&
            (qfProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
            computeFamily = i;
            break;
        }
    }
    for (u32 i = 0u; i < qfCount; ++i) {
        if (i != graphicsFamily && i != computeFamily &&
            (qfProps[i].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0 &&
            (qfProps[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == 0) {
            transferFamily = i;
            break;
        }
    }

    if (graphicsFamily == kInvalidIndex) {
        shutdown();
        return Status::error(StatusCode::UnsupportedFeature, "No Graphics+Compute queue family");
    }

    capabilities_.hasDedicatedComputeQueue = (computeFamily != kInvalidIndex);
    capabilities_.hasDedicatedTransferQueue = (transferFamily != kInvalidIndex);
    if (computeFamily == kInvalidIndex) {
        computeFamily = graphicsFamily;
    }
    if (transferFamily == kInvalidIndex) {
        transferFamily = graphicsFamily;
    }
    capabilities_.computeQueueSupportsTimestamps = (qfProps[computeFamily].timestampValidBits > 0u);

    std::set<u32> uniqueFamilies = {graphicsFamily, computeFamily, transferFamily};
    uniqueAllQueueFamilies_.assign(uniqueFamilies.begin(), uniqueFamilies.end());
    std::set<u32> uniqueRender = {graphicsFamily, computeFamily};
    uniqueRenderQueueFamilies_.assign(uniqueRender.begin(), uniqueRender.end());
    std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
    const f32 queuePriority = 1.0f;
    for (const u32 fam : uniqueFamilies) {
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = fam;
        qci.queueCount = 1u;
        qci.pQueuePriorities = &queuePriority;
        queueCreateInfos.push_back(qci);
    }

    // Build enabled device extensions & feature chain. Both live as long as the device (the
    // interop header hands them to the host).
    enabledFeatures_ = std::make_unique<EnabledDeviceFeatures>();
    EnabledDeviceFeatures& ef = *enabledFeatures_;
    std::vector<const char*>& enabledDeviceExts = ef.extensionNames;
    if (extSwapchain) {
        enabledDeviceExts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }

    VkPhysicalDeviceFeatures2& enable2 = ef.features2;
    enable2.features.geometryShader = query2.features.geometryShader;
    enable2.features.independentBlend = query2.features.independentBlend;
    enable2.features.shaderInt64 = query2.features.shaderInt64;
    enable2.features.shaderInt16 = query2.features.shaderInt16;
    enable2.features.fragmentStoresAndAtomics = query2.features.fragmentStoresAndAtomics;
    enable2.features.shaderStorageImageWriteWithoutFormat =
        query2.features.shaderStorageImageWriteWithoutFormat;
    enable2.features.samplerAnisotropy = query2.features.samplerAnisotropy;
    samplerAnisotropyEnabled_ = (query2.features.samplerAnisotropy == VK_TRUE);
    maxSamplerAnisotropy_ =
        samplerAnisotropyEnabled_ ? std::max(1.0f, props2.properties.limits.maxSamplerAnisotropy)
                                  : 1.0f;
    enable2.features.multiDrawIndirect = query2.features.multiDrawIndirect;
    enable2.features.drawIndirectFirstInstance = query2.features.drawIndirectFirstInstance;
    enable2.features.textureCompressionBC = query2.features.textureCompressionBC;
    enable2.features.textureCompressionASTC_LDR = query2.features.textureCompressionASTC_LDR;
    // TexCube with more than 6 layers gets a CUBE_ARRAY view.
    enable2.features.imageCubeArray = query2.features.imageCubeArray;
    imageCubeArrayEnabled_ = (query2.features.imageCubeArray == VK_TRUE);
    // The bindless heap is arrays of sampled images, storage images and storage buffers that the
    // shaders index with values read at run time: without these features such an array "must be
    // indexed only by constant integral expressions" (Vulkan spec, features). Every desktop and
    // Quest driver has them; they stay off where they are not supported, as before.
    enable2.features.shaderSampledImageArrayDynamicIndexing =
        query2.features.shaderSampledImageArrayDynamicIndexing;
    enable2.features.shaderStorageBufferArrayDynamicIndexing =
        query2.features.shaderStorageBufferArrayDynamicIndexing;
    enable2.features.shaderStorageImageArrayDynamicIndexing =
        query2.features.shaderStorageImageArrayDynamicIndexing;

    VkPhysicalDeviceVulkan11Features& enable11 = ef.vulkan11;
    enable11.storageBuffer16BitAccess = query11.storageBuffer16BitAccess;
    enable11.shaderDrawParameters = query11.shaderDrawParameters;
    enable11.multiview = query11.multiview;

    VkPhysicalDeviceVulkan12Features& enable12 = ef.vulkan12;
    enable12.storageBuffer8BitAccess = query12.storageBuffer8BitAccess;
    enable12.shaderFloat16 = query12.shaderFloat16;
    enable12.shaderInt8 = query12.shaderInt8;
    enable12.descriptorIndexing = VK_TRUE;
    enable12.shaderSampledImageArrayNonUniformIndexing =
        query12.shaderSampledImageArrayNonUniformIndexing;
    enable12.shaderStorageImageArrayNonUniformIndexing =
        query12.shaderStorageImageArrayNonUniformIndexing;
    enable12.shaderStorageBufferArrayNonUniformIndexing =
        query12.shaderStorageBufferArrayNonUniformIndexing;
    enable12.descriptorBindingSampledImageUpdateAfterBind =
        query12.descriptorBindingSampledImageUpdateAfterBind;
    enable12.descriptorBindingStorageImageUpdateAfterBind =
        query12.descriptorBindingStorageImageUpdateAfterBind;
    enable12.descriptorBindingStorageBufferUpdateAfterBind =
        query12.descriptorBindingStorageBufferUpdateAfterBind;
    enable12.descriptorBindingUpdateUnusedWhilePending =
        query12.descriptorBindingUpdateUnusedWhilePending;
    enable12.descriptorBindingPartiallyBound = VK_TRUE;
    enable12.runtimeDescriptorArray = VK_TRUE;
    enable12.scalarBlockLayout = VK_TRUE;
    enable12.timelineSemaphore = VK_TRUE;
    enable12.bufferDeviceAddress = VK_TRUE;
    enable12.drawIndirectCount = query12.drawIndirectCount;
    // Required by SPIR-V that uses cooperative matrices (Slang emits VulkanMemoryModel).
    enable12.vulkanMemoryModel = query12.vulkanMemoryModel;
    enable12.vulkanMemoryModelDeviceScope = query12.vulkanMemoryModelDeviceScope;

    VkPhysicalDeviceVulkan13Features& enable13 = ef.vulkan13;
    enable13.synchronization2 = VK_TRUE;
    enable13.dynamicRendering = VK_TRUE;
    enable13.maintenance4 = query13.maintenance4;
    enable13.shaderDemoteToHelperInvocation = query13.shaderDemoteToHelperInvocation;
    enable13.subgroupSizeControl = query13.subgroupSizeControl;
    enable13.computeFullSubgroups = query13.computeFullSubgroups;

    ef.beginChain();
    auto appendEnable = [&](auto& featStruct) { ef.append(&featStruct, sizeof(featStruct)); };

    auto& enableRayQuery = ef.rayQuery;
    auto& enableAccel = ef.accelerationStructure;
    auto& enableRtPipeline = ef.rayTracingPipeline;
    auto& enableMesh = ef.meshShader;
    auto& enableClas = ef.clusterAccelerationStructure;
    auto& enableSer = ef.invocationReorder;
    auto& enableOmm = ef.opacityMicromap;
    auto& enableFsr = ef.fragmentShadingRate;
    auto& enableCoopMatrix = ef.cooperativeMatrix;

    if (capabilities_.hasRayQuery) {
        enabledDeviceExts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        enabledDeviceExts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        enabledDeviceExts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        enableRayQuery.rayQuery = VK_TRUE;
        enableAccel.accelerationStructure = VK_TRUE;
        enableAccel.descriptorBindingAccelerationStructureUpdateAfterBind =
            queryAccel.descriptorBindingAccelerationStructureUpdateAfterBind;
        appendEnable(enableRayQuery);
        appendEnable(enableAccel);
    }
    if (capabilities_.hasRayTracingPipeline) {
        enabledDeviceExts.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        enableRtPipeline.rayTracingPipeline = VK_TRUE;
        appendEnable(enableRtPipeline);
    }
    if (capabilities_.hasMeshShaders) {
        enabledDeviceExts.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
        enableMesh.meshShader = VK_TRUE;
        enableMesh.taskShader = VK_TRUE;
        appendEnable(enableMesh);
    }
    if (capabilities_.hasClusterAccelerationStructure) {
        enabledDeviceExts.push_back(VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        enableClas.clusterAccelerationStructure = VK_TRUE;
        appendEnable(enableClas);
    }
    if (capabilities_.hasShaderExecutionReordering) {
        enabledDeviceExts.push_back(VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
        enableSer.rayTracingInvocationReorder = VK_TRUE;
        appendEnable(enableSer);
    }
    if (capabilities_.hasOpacityMicromap) {
        enabledDeviceExts.push_back(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
        enableOmm.micromap = VK_TRUE;
        appendEnable(enableOmm);
    }
    // VK_EXT_descriptor_buffer is only probed (hasDescriptorBuffer): the bindless heap is built on
    // classic descriptor sets, so the extension is not enabled.
    capabilities_.descriptorBufferEnabled = false;
    hasBufferMarker_ = extBufferMarker;
    if (hasBufferMarker_) {
        enabledDeviceExts.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    }
    if (capabilities_.hasFragmentShadingRate) {
        enabledDeviceExts.push_back(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
        enableFsr.pipelineFragmentShadingRate = VK_TRUE;
        appendEnable(enableFsr);
    }
    if (capabilities_.hasDiagnosticCheckpoints) {
        enabledDeviceExts.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    }
    if (capabilities_.hasCooperativeMatrixKhr) {
        enabledDeviceExts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        enableCoopMatrix.cooperativeMatrix = VK_TRUE;
        appendEnable(enableCoopMatrix);
    }

    // Cyngine: what the host needs on top (neural rendering, DeviceDesc::hostDeviceRequest).
    if (desc.hostDeviceRequest) {
        HostDeviceQuery hostQuery{};
        hostQuery.instance = instance_;
        hostQuery.physicalDevice = physicalDevice_;
        hostQuery.getInstanceProcAddr = reinterpret_cast<void (*)()>(vkGetInstanceProcAddr);
        const HostDeviceRequest hostRequest = desc.hostDeviceRequest(hostQuery);
        HostMergeContext mergeCtx{};
        mergeCtx.physicalDevice = physicalDevice_;
        mergeCtx.deviceExtensions = &devExts;
        mergeCtx.allowVulkan14 = requestedApiVersion >= VK_API_VERSION_1_4 &&
                                 props2.properties.apiVersion >= VK_API_VERSION_1_4;
        mergeCtx.disableCooperativeVector = desc.disableCooperativeVector;
        const HostMergeReport report = mergeHostDeviceRequest(hostRequest, mergeCtx, ef);
        for (const std::string& name : report.missingExtensions) {
            cyveyl::detail::log(LogLevel::Info, "Host device extension not available, skipped: %s",
                                name.c_str());
        }
        for (const std::string& name : report.refusedExtensions) {
            cyveyl::detail::log(LogLevel::Info,
                                "Host device extension refused (disableCooperativeVector, or "
                                "presentation without VK_KHR_swapchain / present_id): %s",
                                name.c_str());
        }
        for (const std::string& what : report.droppedStructures) {
            cyveyl::detail::log(LogLevel::Info, "Host feature structure dropped: %s", what.c_str());
        }
    }
    {
        auto featureOn = [&](VkStructureType sType, usize memberOffset) {
            const VkBaseOutStructure* st = ef.find(sType);
            return st != nullptr &&
                   *reinterpret_cast<const VkBool32*>(reinterpret_cast<const u8*>(st) +
                                                      memberOffset) == VK_TRUE;
        };
        capabilities_.hasCooperativeVectorNv =
            ef.extensionEnabled(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME) &&
            featureOn(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV,
                      offsetof(VkPhysicalDeviceCooperativeVectorFeaturesNV, cooperativeVector));
        capabilities_.hasPresentId =
            ef.extensionEnabled(VK_KHR_PRESENT_ID_EXTENSION_NAME) &&
            featureOn(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR,
                      offsetof(VkPhysicalDevicePresentIdFeaturesKHR, presentId));
        capabilities_.hasPresentWait =
            capabilities_.hasPresentId && ef.extensionEnabled(VK_KHR_PRESENT_WAIT_EXTENSION_NAME) &&
            featureOn(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR,
                      offsetof(VkPhysicalDevicePresentWaitFeaturesKHR, presentWait));
        capabilities_.hasPushDescriptor = ef.extensionEnabled(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
        capabilities_.hasShaderAtomicFloat =
            ef.extensionEnabled(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) &&
            featureOn(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
                      offsetof(VkPhysicalDeviceShaderAtomicFloatFeaturesEXT,
                               shaderBufferFloat32AtomicAdd));
        capabilities_.hasReplicatedComposites =
            ef.extensionEnabled(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME) &&
            featureOn(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
                      offsetof(VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT,
                               shaderReplicatedComposites));
        capabilities_.hasShaderIntegerDotProduct = (enable13.shaderIntegerDotProduct == VK_TRUE);
        capabilities_.hasShaderInt16 = (enable2.features.shaderInt16 == VK_TRUE);
    }

    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = &enable2;
    deviceInfo.queueCreateInfoCount = static_cast<u32>(queueCreateInfos.size());
    deviceInfo.pQueueCreateInfos = queueCreateInfos.data();
    deviceInfo.enabledExtensionCount = static_cast<u32>(enabledDeviceExts.size());
    deviceInfo.ppEnabledExtensionNames =
        enabledDeviceExts.empty() ? nullptr : enabledDeviceExts.data();

    res = vkCreateDevice(physicalDevice_, &deviceInfo, allocationCallbacks(), &device_);
    if (res != VK_SUCCESS) {
        shutdown();
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res, "vkCreateDevice");
    }
    volkLoadDevice(device_);

    // Fetch queues and create per-queue timeline semaphores
    const std::array<u32, 3> families = {graphicsFamily, computeFamily, transferFamily};
    for (usize i = 0; i < 3; ++i) {
        queues_[i].familyIndex = families[i];
        vkGetDeviceQueue(device_, families[i], 0u, &queues_[i].queue);
        // Queue types that alias the same VkQueue share one external-synchronization mutex.
        queues_[i].submitMutex = &vkQueueMutexes_[i];
        for (usize j = 0; j < i; ++j) {
            if (queues_[j].queue == queues_[i].queue) {
                queues_[i].submitMutex = queues_[j].submitMutex;
                break;
            }
        }

        VkSemaphoreTypeCreateInfo typeInfo{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        typeInfo.initialValue = 0ull;

        VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        semInfo.pNext = &typeInfo;
        res = vkCreateSemaphore(device_, &semInfo, allocationCallbacks(), &queues_[i].timelineSemaphore);
        if (res != VK_SUCCESS) {
            shutdown();
            return vkErrorStatus(StatusCode::DeviceCreationFailed, res,
                                 "vkCreateSemaphore(Timeline)");
        }
    }

    // Initialize VMA with volk dynamic pointers + BDA support
    VmaVulkanFunctions vmaFuncs{};
    vmaFuncs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vmaFuncs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo vmaInfo{};
    vmaInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    vmaInfo.physicalDevice = physicalDevice_;
    vmaInfo.device = device_;
    vmaInfo.instance = instance_;
    vmaInfo.pVulkanFunctions = &vmaFuncs;
    // The host's allocation functions: VMA's bookkeeping and the memory objects it creates
    vmaInfo.pAllocationCallbacks = allocationCallbacks();
    vmaInfo.vulkanApiVersion = VK_API_VERSION_1_3;

    res = vmaCreateAllocator(&vmaInfo, &allocator_);
    if (res != VK_SUCCESS) {
        shutdown();
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res, "vmaCreateAllocator");
    }

    // Initialize global BindlessHeap. UPDATE_AFTER_BIND is requested per binding type only when the
    // corresponding optional feature is enabled; capacities are clamped to the matching limits.
    {
        BindlessHeapFeatures heapFeatures{};
        heapFeatures.storageBufferUpdateAfterBind =
            (enable12.descriptorBindingStorageBufferUpdateAfterBind == VK_TRUE);
        heapFeatures.sampledImageUpdateAfterBind =
            (enable12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE);
        heapFeatures.storageImageUpdateAfterBind =
            (enable12.descriptorBindingStorageImageUpdateAfterBind == VK_TRUE);
        heapFeatures.accelerationStructureUpdateAfterBind =
            capabilities_.hasRayQuery &&
            (enableAccel.descriptorBindingAccelerationStructureUpdateAfterBind == VK_TRUE);
        heapFeatures.updateUnusedWhilePending =
            (enable12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE);
        heapFeatures.hasAccelerationStructures = capabilities_.hasRayQuery;
        // The Adreno driver reads the acceleration structure at the start of the set
        // (AdrenoSpirv.h); createShader renumbers the modules to match.
        heapFeatures.accelerationStructuresFirst = (capabilities_.vendorId == 0x5143u);

        const bool anyUab = heapFeatures.storageBufferUpdateAfterBind ||
                            heapFeatures.sampledImageUpdateAfterBind ||
                            heapFeatures.storageImageUpdateAfterBind ||
                            heapFeatures.accelerationStructureUpdateAfterBind;
        const VkPhysicalDeviceLimits& lim = props2.properties.limits;
        BindlessHeapLimits heapLimits{};
        if (anyUab) {
            heapLimits.maxSetStorageBuffers = props12.maxDescriptorSetUpdateAfterBindStorageBuffers;
            heapLimits.maxStageStorageBuffers =
                props12.maxPerStageDescriptorUpdateAfterBindStorageBuffers;
            heapLimits.maxSetSampledImages = props12.maxDescriptorSetUpdateAfterBindSampledImages;
            heapLimits.maxStageSampledImages =
                props12.maxPerStageDescriptorUpdateAfterBindSampledImages;
            heapLimits.maxSetStorageImages = props12.maxDescriptorSetUpdateAfterBindStorageImages;
            heapLimits.maxStageStorageImages =
                props12.maxPerStageDescriptorUpdateAfterBindStorageImages;
            heapLimits.maxSetSamplers = props12.maxDescriptorSetUpdateAfterBindSamplers;
            heapLimits.maxStageSamplers = props12.maxPerStageDescriptorUpdateAfterBindSamplers;
            heapLimits.maxSetAccelerationStructures =
                propsAccel.maxDescriptorSetUpdateAfterBindAccelerationStructures;
            heapLimits.maxStageAccelerationStructures =
                propsAccel.maxPerStageDescriptorUpdateAfterBindAccelerationStructures;
            heapLimits.maxPerStageResources = props12.maxPerStageUpdateAfterBindResources;
            heapLimits.maxDescriptorsInAllPools = props12.maxUpdateAfterBindDescriptorsInAllPools;
        } else {
            heapLimits.maxSetStorageBuffers = lim.maxDescriptorSetStorageBuffers;
            heapLimits.maxStageStorageBuffers = lim.maxPerStageDescriptorStorageBuffers;
            heapLimits.maxSetSampledImages = lim.maxDescriptorSetSampledImages;
            heapLimits.maxStageSampledImages = lim.maxPerStageDescriptorSampledImages;
            heapLimits.maxSetStorageImages = lim.maxDescriptorSetStorageImages;
            heapLimits.maxStageStorageImages = lim.maxPerStageDescriptorStorageImages;
            heapLimits.maxSetSamplers = lim.maxDescriptorSetSamplers;
            heapLimits.maxStageSamplers = lim.maxPerStageDescriptorSamplers;
            heapLimits.maxSetAccelerationStructures =
                propsAccel.maxDescriptorSetAccelerationStructures;
            heapLimits.maxStageAccelerationStructures =
                propsAccel.maxPerStageDescriptorAccelerationStructures;
            heapLimits.maxPerStageResources = lim.maxPerStageResources;
        }
        if (!capabilities_.hasRayQuery) {
            heapLimits.maxSetAccelerationStructures = 0u;
            heapLimits.maxStageAccelerationStructures = 0u;
        }
        Status bindlessStatus =
            bindlessHeap_.initialize(device_, desc.bindlessConfig, heapLimits, heapFeatures,
                                     allocationCallbacks());
        if (!bindlessStatus.isOk()) {
            shutdown();
            return bindlessStatus;
        }
        // The Adreno driver reads element 0 of the acceleration-structure array whatever
        // the index (VulkanBindlessHeap::mirrorAccelerationStructuresInSlotZero).
        if (capabilities_.vendorId == 0x5143u) {
            bindlessHeap_.mirrorAccelerationStructuresInSlotZero();
        }
    }
    asScratchAlignment_ =
        std::max<u64>(256ull, propsAccel.minAccelerationStructureScratchOffsetAlignment);

    // Initialize disk-backed VkPipelineCache
    Status cacheStatus = initializePipelineCache(desc.pipelineCachePath);
    if (!cacheStatus.isOk()) {
        shutdown();
        return cacheStatus;
    }

    // Initialize persistent Transfer queue staging ring-buffer (zero waitIdle uploads)
    Status ringStatus = initializeStagingRing(desc.stagingRingSizeBytes);
    if (!ringStatus.isOk()) {
        shutdown();
        return ringStatus;
    }

    // Initialize portable host-visible GPU Crash Breadcrumb buffer (16B slot per queue)
    {
        BufferDesc bcDesc{};
        bcDesc.size = 64ull;
        bcDesc.usage = BufferUsage::TransferDst | BufferUsage::Storage;
        bcDesc.memory = MemoryUsage::GpuToCpu;
        bcDesc.registerBindless = false;
        bcDesc.debugName = "Cyveyl.GpuBreadcrumbs";
        if (auto bcRes = createBuffer(bcDesc)) {
            breadcrumbBuffer_ = bcRes.value();
            if (const VulkanBuffer* bc = getBuffer(breadcrumbBuffer_)) {
                breadcrumbVkBuffer_ = bc->buffer;
                breadcrumbAllocation_ = bc->allocation;
                breadcrumbMapped_ = static_cast<const u32*>(bc->info.mappedData);
            }
            const u32 zeros[16]{};
            (void)uploadBuffer(breadcrumbBuffer_, zeros, sizeof(zeros));
        }
    }

    // Null-safe fallback descriptors used to overwrite released bindless slots
    Status fallbackStatus = createFallbackResources();
    if (!fallbackStatus.isOk()) {
        shutdown();
        return fallbackStatus;
    }

    return Status::ok();
}

void VulkanDevice::shutdown() {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.shutdown");
    // Always drain the GPU before destroying anything: after simulateDeviceLostForTesting() the
    // device is still alive and may be executing; on a really lost device vkDeviceWaitIdle returns
    // VK_ERROR_DEVICE_LOST promptly.
    if (device_ != VK_NULL_HANDLE) {
        (void)waitIdleAllQueues("vkDeviceWaitIdle(shutdown)");
    }
    // Idle (or lost): from here on destroy*() frees at once. A batch left open is dropped.
    lastDeviceWork_.store(0ull, std::memory_order_release);
    openBatchCount_.store(0u, std::memory_order_release);
    {
        std::unordered_map<std::thread::id, std::unique_ptr<DeviceWork>> dropped;
        {
            std::lock_guard<std::mutex> lock(batchesMutex_);
            dropped.swap(openBatches_);
        }
        for (const auto& [thread, work] : dropped) {
            for (const auto& fn : work->onSubmitted) {
                fn();
            }
        }
    }

    // Save pipeline cache to disk if configured and device is healthy
    if (pipelineCache_ != VK_NULL_HANDLE && !pipelineCachePath_.empty() &&
        !deviceLost_.load(std::memory_order_acquire)) {
        (void)savePipelineCache(pipelineCachePath_);
    }

    // Retired objects and pending bindless slots: the GPU is idle (or lost), release everything.
    // Fallback descriptors are cleared first so releaseSlot() does not reference them.
    bindlessHeap_.setFallbackDescriptors(VK_NULL_HANDLE, 0ull, VK_NULL_HANDLE,
                                         VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                         VK_NULL_HANDLE);
    if (device_ != VK_NULL_HANDLE) {
        reclaimRetired(true);
        destroyFallbackResources();
        reclaimRetired(true);
    }
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        retiredObjects_.clear();
        pendingSlotReleases_.clear();
        stableSampledSlots_.clear();
    }

    // Drain any deferred buffer destructions & staging ring buffer before sweeping pools
    {
        std::lock_guard<std::mutex> lock(stagingMutex_);
        stagingRingInFlight_.clear();
        stagingRingPending_.clear();
        stagingRingMapped_ = nullptr;
        stagingRingCapacity_ = 0ull;
        stagingRingHead_ = 0ull;
        stagingRingTail_ = 0ull;
        stagingRingUsed_ = 0ull;
        deferredDestroyBuffers_.clear();
    }
    if (stagingRingBuffer_.valid()) {
        destroyBuffer(stagingRingBuffer_);
        stagingRingBuffer_ = {};
    }
    if (breadcrumbBuffer_.valid()) {
        destroyBuffer(breadcrumbBuffer_);
        breadcrumbBuffer_ = {};
    }
    breadcrumbVkBuffer_ = VK_NULL_HANDLE;
    breadcrumbAllocation_ = VK_NULL_HANDLE;
    breadcrumbMapped_ = nullptr;
    {
        std::lock_guard<std::mutex> lock(workMutex_);
        for (const auto& m : uploadMemory_) {
            destroyBuffer(m->buffer);
        }
        uploadMemory_.clear();
        if (scratchMemory_ != nullptr) {
            destroyBuffer(scratchMemory_->buffer);
        }
        scratchMemory_.reset();
    }

    // Destroy all remaining tracked resources cleanly
    pipelines_.forEachAlive([&](PipelineHandle, VulkanPipeline& p) {
        if (p.pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, p.pipeline, allocationCallbacks());
        }
    });
    pipelines_.clear();

    if (pipelineCache_ != VK_NULL_HANDLE) {
        vkDestroyPipelineCache(device_, pipelineCache_, allocationCallbacks());
        pipelineCache_ = VK_NULL_HANDLE;
    }

    shaders_.forEachAlive([&](ShaderHandle, VulkanShader& s) {
        if (s.module != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device_, s.module, allocationCallbacks());
        }
    });
    shaders_.clear();

    queryPools_.forEachAlive([&](QueryPoolHandle, VulkanQueryPool& qp) {
        if (qp.pool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(device_, qp.pool, allocationCallbacks());
        }
    });
    queryPools_.clear();

    accelStructs_.forEachAlive([&](AccelerationStructureHandle, VulkanAccelerationStructure& as) {
        if (as.handle != VK_NULL_HANDLE && vkDestroyAccelerationStructureKHR != nullptr) {
            vkDestroyAccelerationStructureKHR(device_, as.handle, allocationCallbacks());
        }
        // Micromaps must be destroyed before their storage buffers (swept with buffers_ below).
        if (as.micromap != VK_NULL_HANDLE && vkDestroyMicromapEXT != nullptr) {
            vkDestroyMicromapEXT(device_, as.micromap, allocationCallbacks());
        }
    });
    accelStructs_.clear();

    samplers_.forEachAlive([&](SamplerHandle, VulkanSampler& s) {
        if (s.sampler != VK_NULL_HANDLE) {
            vkDestroySampler(device_, s.sampler, allocationCallbacks());
        }
    });
    samplers_.clear();

    // Keeps the images and the views of the host (importHostTexture)
    textures_.forEachAlive([&](TextureHandle, VulkanTexture& t) { destroyTextureNative(t); });
    textures_.clear();

    buffers_.forEachAlive([&](BufferHandle, VulkanBuffer& b) {
        if (b.buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator_, b.buffer, b.allocation);
        }
    });
    buffers_.clear();

    memoryBlocks_.forEachAlive([&](MemoryBlockHandle, VulkanMemoryBlock& mb) {
        if (mb.allocation != VK_NULL_HANDLE) {
            vmaFreeMemory(allocator_, mb.allocation);
        }
    });
    memoryBlocks_.clear();

    bindlessHeap_.shutdown();

    for (auto& q : queues_) {
        std::lock_guard<std::mutex> poolLock(q.poolMutex);
        for (auto& b : q.freeBatches) {
            if (b.pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device_, b.pool, allocationCallbacks());
            }
        }
        q.freeBatches.clear();
        for (auto& b : q.inFlightBatches) {
            if (b.pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device_, b.pool, allocationCallbacks());
            }
        }
        q.inFlightBatches.clear();
        if (q.timelineSemaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(device_, q.timelineSemaphore, allocationCallbacks());
            q.timelineSemaphore = VK_NULL_HANDLE;
        }
        q.queue = VK_NULL_HANDLE;
        q.familyIndex = kInvalidIndex;
        q.lastSubmittedValue.store(0ull, std::memory_order_release);
        q.submitMutex = nullptr;
    }

    if (allocator_ != VK_NULL_HANDLE) {
        vmaDestroyAllocator(allocator_);
        allocator_ = VK_NULL_HANDLE;
    }
    if (device_ != VK_NULL_HANDLE) {
        vkDestroyDevice(device_, allocationCallbacks());
        device_ = VK_NULL_HANDLE;
    }
    enabledFeatures_.reset();
    if (debugMessenger_ != VK_NULL_HANDLE) {
        // From the instance itself. volk's global pointer is null once another instance was loaded
        // without VK_EXT_debug_utils, and the messenger was left alive.
        const auto destroyMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroyMessenger != nullptr) {
            destroyMessenger(instance_, debugMessenger_, allocationCallbacks());
        }
        debugMessenger_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, allocationCallbacks());
        instance_ = VK_NULL_HANDLE;
    }
    vkAllocationCallbacks_ = nullptr; // nothing created with them remains
    hostAllocation_ = {};
    physicalDevice_ = VK_NULL_HANDLE;
    validationEnabled_ = false;
    pipelineCacheLoadedFromDisk_ = false;
    uniqueAllQueueFamilies_.clear();
    uniqueRenderQueueFamilies_.clear();
    deviceLost_.store(false, std::memory_order_release);
}

VulkanDevice::QueueState& VulkanDevice::queueState(QueueType type) noexcept {
    return queues_[static_cast<usize>(type)];
}

const VulkanDevice::QueueState& VulkanDevice::queueState(QueueType type) const noexcept {
    return queues_[static_cast<usize>(type)];
}

u32 VulkanDevice::queueFamilyIndex(QueueType queue) const noexcept {
    return queueState(queue).familyIndex;
}

VkQueue VulkanDevice::vkQueue(QueueType queue) const noexcept {
    return queueState(queue).queue;
}

void VulkanDevice::withQueueLock(QueueType queue, const std::function<void(VkQueue)>& fn) {
    QueueState& q = queueState(queue);
    if (q.submitMutex == nullptr || q.queue == VK_NULL_HANDLE) {
        return;
    }
    (void)flushOpenBatch(); // before what the host submits
    std::lock_guard<std::mutex> lock(*q.submitMutex);
    fn(q.queue);
}

const VulkanBuffer* VulkanDevice::getBuffer(BufferHandle handle) const noexcept {
    ResourceReadLock lock(resourceMutex_);
    return buffers_.get(handle);
}

const VulkanTexture* VulkanDevice::getTexture(TextureHandle handle) const noexcept {
    ResourceReadLock lock(resourceMutex_);
    return textures_.get(handle);
}

const VulkanPipeline* VulkanDevice::getPipeline(PipelineHandle handle) const noexcept {
    ResourceReadLock lock(resourceMutex_);
    return pipelines_.get(handle);
}

const VulkanQueryPool* VulkanDevice::getQueryPool(QueryPoolHandle handle) const noexcept {
    ResourceReadLock lock(resourceMutex_);
    return queryPools_.get(handle);
}

Result<BufferHandle> VulkanDevice::createBuffer(const BufferDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.createBuffer");
    if (desc.size == 0ull) {
        return Result<BufferHandle>::error(StatusCode::InvalidArgument,
                                           "Buffer size must be greater than zero");
    }

    VkBufferCreateInfo bufInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufInfo.size = desc.size;
    bufInfo.usage = toVkBufferUsage(desc.usage);
    if (hasAnyFlag(desc.usage, BufferUsage::Storage)) {
        bufInfo.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    if (uniqueAllQueueFamilies_.size() > 1u) {
        bufInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bufInfo.queueFamilyIndexCount = static_cast<u32>(uniqueAllQueueFamilies_.size());
        bufInfo.pQueueFamilyIndices = uniqueAllQueueFamilies_.data();
    } else {
        bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    if (desc.memory == MemoryUsage::CpuToGpu) {
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                          VMA_ALLOCATION_CREATE_MAPPED_BIT;
    } else if (desc.memory == MemoryUsage::GpuToCpu) {
        allocInfo.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    } else {
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    }

    VulkanBuffer vkBuf{};
    const VkResult res = vmaCreateBuffer(allocator_, &bufInfo, &allocInfo, &vkBuf.buffer,
                                         &vkBuf.allocation, &vkBuf.allocationInfo);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vmaCreateBuffer");
    }

    setVkObjectName(device_, VK_OBJECT_TYPE_BUFFER, reinterpret_cast<u64>(vkBuf.buffer),
                    desc.debugName);

    vkBuf.info.size = desc.size;
    vkBuf.info.usage = desc.usage;
    vkBuf.info.memory = desc.memory;
    vkBuf.info.mappedData = vkBuf.allocationInfo.pMappedData;

    if ((bufInfo.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) {
        VkBufferDeviceAddressInfo addrInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        addrInfo.buffer = vkBuf.buffer;
        vkBuf.info.deviceAddress = vkGetBufferDeviceAddress(device_, &addrInfo);
    }

    if (desc.registerBindless && hasAnyFlag(desc.usage, BufferUsage::Storage)) {
        vkBuf.info.bindlessIndex =
            bindlessHeap_.registerStorageBuffer(vkBuf.buffer, 0ull, desc.size);
        if (vkBuf.info.bindlessIndex == kInvalidBindlessIndex) {
            // The caller would hand kInvalidBindlessIndex to its shaders as a slot.
            destroyBufferNative(vkBuf);
            return Result<BufferHandle>::error(StatusCode::OutOfBounds,
                                               "createBuffer: bindless storage buffer heap full");
        }
    }

    ResourceWriteLock lock(resourceMutex_);
    return buffers_.insert(vkBuf);
}

void VulkanDevice::destroyBuffer(BufferHandle handle) {
    // The caller is done with the buffer; an upload or a build of the device may not be.
    if (deferToOpenBatch([this, handle]() { retireBuffer(handle); })) {
        return;
    }
    if (deviceWorkInFlight()) {
        retireBuffer(handle);
        return;
    }
    VulkanBuffer removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!buffers_.remove(handle, &removed)) {
            return;
        }
    }
    // The native buffer is destroyed now (caller contract), but its bindless slot is only recycled
    // once every submission issued so far completed: in-flight frames may still index it.
    if (removed.info.bindlessIndex != kInvalidBindlessIndex) {
        std::lock_guard<std::mutex> lock(retireMutex_);
        deferSlotReleaseLocked(BindlessSlotKind::StorageBuffer, removed.info.bindlessIndex,
                               currentTicketLocked());
    }
    destroyBufferNative(removed);
}

void VulkanDevice::destroyBufferNative(VulkanBuffer& buf) {
    if (buf.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator_, buf.buffer, buf.allocation);
        buf.buffer = VK_NULL_HANDLE;
        buf.allocation = VK_NULL_HANDLE;
    }
}

Result<BufferInfo> VulkanDevice::bufferInfo(BufferHandle handle) const {
    ResourceReadLock lock(resourceMutex_);
    const VulkanBuffer* b = buffers_.get(handle);
    if (b == nullptr) {
        return Result<BufferInfo>::error(StatusCode::NotFound, "Invalid BufferHandle");
    }
    return b->info;
}

u64 VulkanDevice::getBufferDeviceAddress(BufferHandle handle) const noexcept {
    ResourceReadLock lock(resourceMutex_);
    const VulkanBuffer* b = buffers_.get(handle);
    return (b != nullptr) ? b->info.deviceAddress : kInvalidDeviceAddress;
}

Result<void*> VulkanDevice::mapBuffer(BufferHandle handle) {
    VulkanBuffer buf{};
    {
        ResourceReadLock lock(resourceMutex_);
        const VulkanBuffer* b = buffers_.get(handle);
        if (b == nullptr) {
            return Result<void*>::error(StatusCode::NotFound, "Invalid BufferHandle");
        }
        buf = *b;
    }
    if (buf.info.mappedData != nullptr) {
        return buf.info.mappedData;
    }
    void* ptr = nullptr;
    const VkResult res = vmaMapMemory(allocator_, buf.allocation, &ptr);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vmaMapMemory");
    }
    return ptr;
}

void VulkanDevice::unmapBuffer(BufferHandle handle) {
    VulkanBuffer buf{};
    {
        ResourceReadLock lock(resourceMutex_);
        const VulkanBuffer* b = buffers_.get(handle);
        if (b == nullptr) {
            return;
        }
        buf = *b;
    }
    if (buf.info.mappedData == nullptr) {
        vmaUnmapMemory(allocator_, buf.allocation);
    }
}

Status VulkanDevice::readBuffer(BufferHandle handle, void* data, u64 sizeBytes, u64 srcOffset) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.readBuffer");
    if (data == nullptr || sizeBytes == 0ull) {
        return Status::error(StatusCode::InvalidArgument, "Invalid readback data or size");
    }
    VulkanBuffer src{};
    {
        ResourceReadLock lock(resourceMutex_);
        const VulkanBuffer* b = buffers_.get(handle);
        if (b == nullptr) {
            return Status::error(StatusCode::NotFound, "Invalid BufferHandle");
        }
        src = *b;
    }
    if (srcOffset > src.info.size || sizeBytes > src.info.size - srcOffset) {
        return Status::error(StatusCode::OutOfBounds, "Buffer readback exceeds buffer size");
    }
    auto mapped = mapBuffer(handle);
    if (!mapped) {
        return mapped.status();
    }
    const VkResult res = vmaInvalidateAllocation(allocator_, src.allocation, srcOffset, sizeBytes);
    if (res == VK_SUCCESS) {
        std::memcpy(data, static_cast<const u8*>(mapped.value()) + srcOffset,
                    static_cast<usize>(sizeBytes));
    }
    unmapBuffer(handle);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::InternalError, res, "vmaInvalidateAllocation");
    }
    return Status::ok();
}

// Everything recorded or submitted before on the queue, then everything after: the lists of the
// device only hold copies and builds, so nothing narrower would run earlier.
static void deviceWorkBarrier(CommandList& cmd) {
    VkMemoryBarrier2 all{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    all.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    all.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    all.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    all.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &all;
    vkCmdPipelineBarrier2(static_cast<VulkanCommandList&>(cmd).vkCommandBuffer(), &dep);
}

Status VulkanDevice::uploadBuffer(BufferHandle handle, const void* data, u64 sizeBytes,
                                  u64 dstOffset) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.uploadBuffer");
    CYVEYL_TRACE_VALUE(kTraceUploadBytes, sizeBytes);
    if (data == nullptr || sizeBytes == 0ull) {
        return Status::error(StatusCode::InvalidArgument, "Invalid upload data or size");
    }
    VulkanBuffer dst{};
    {
        ResourceReadLock lock(resourceMutex_);
        const VulkanBuffer* b = buffers_.get(handle);
        if (b == nullptr) {
            return Status::error(StatusCode::NotFound, "Invalid BufferHandle");
        }
        dst = *b;
    }
    // Overflow-safe bounds check (dstOffset + sizeBytes may wrap in u64)
    if (dstOffset > dst.info.size || sizeBytes > dst.info.size - dstOffset) {
        return Status::error(StatusCode::OutOfBounds, "Buffer upload exceeds buffer size");
    }

    // Fast path: host-visible persistently mapped buffer
    if (dst.info.mappedData != nullptr) {
        std::memcpy(static_cast<u8*>(dst.info.mappedData) + dstOffset, data,
                    static_cast<usize>(sizeBytes));
        const VkResult flushRes =
            vmaFlushAllocation(allocator_, dst.allocation, dstOffset, sizeBytes);
        if (flushRes != VK_SUCCESS) {
            return vkErrorStatus(StatusCode::InternalError, flushRes, "vmaFlushAllocation");
        }
        return Status::ok();
    }

    // GPU-only buffer: a copy on the Graphics queue, from staging memory filled now.
    DeviceLostNotifyScope lostScope(*this);
    return runDeviceWork([&](DeviceWork& work) -> Status {
        auto slice = reserveStaging(work, sizeBytes);
        if (!slice) {
            return slice.status();
        }
        const StagingSlice& s = slice.value();
        std::memcpy(s.data, data, static_cast<usize>(sizeBytes));
        const VkResult flushRes =
            vmaFlushAllocation(allocator_, s.allocation, s.offset, sizeBytes);
        if (flushRes != VK_SUCCESS) {
            return vkErrorStatus(StatusCode::InternalError, flushRes, "vmaFlushAllocation(Staging)");
        }
        if (Status st = beginDeviceWork(work); !st.isOk()) {
            return st;
        }
        // Two uploads to the same buffer land in the order of the calls.
        const u64 key = (static_cast<u64>(handle.generation) << 32u) | handle.index;
        if (!work.writtenBuffers.insert(key).second) {
            deviceWorkBarrier(*work.cmd);
            work.writtenBuffers.clear();
            work.writtenBuffers.insert(key);
        }
        work.cmd->copyBuffer(s.buffer, handle, sizeBytes, s.offset, dstOffset);
        return Status::ok();
    });
}

VulkanDevice::DeviceWork* VulkanDevice::openBatch() const {
    if (openBatchCount_.load(std::memory_order_acquire) == 0u) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(batchesMutex_);
    const auto it = openBatches_.find(std::this_thread::get_id());
    return it != openBatches_.end() ? it->second.get() : nullptr;
}

void VulkanDevice::beginUploadBatch() {
    std::lock_guard<std::mutex> lock(batchesMutex_);
    std::unique_ptr<DeviceWork>& work = openBatches_[std::this_thread::get_id()];
    if (work == nullptr) {
        work = std::make_unique<DeviceWork>();
        openBatchCount_.fetch_add(1u, std::memory_order_acq_rel);
    }
    ++work->depth;
}

Status VulkanDevice::endUploadBatch() {
    std::unique_ptr<DeviceWork> work;
    {
        std::lock_guard<std::mutex> lock(batchesMutex_);
        const auto it = openBatches_.find(std::this_thread::get_id());
        if (it == openBatches_.end() || --it->second->depth > 0u) {
            return Status::ok();
        }
        work = std::move(it->second);
        openBatches_.erase(it);
        openBatchCount_.fetch_sub(1u, std::memory_order_acq_rel);
    }
    return submitDeviceWork(*work);
}

Status VulkanDevice::flushOpenBatch() {
    DeviceWork* work = openBatch();
    return work != nullptr ? submitDeviceWork(*work) : Status::ok();
}

bool VulkanDevice::deferToOpenBatch(std::function<void()> destroy) {
    DeviceWork* work = openBatch();
    if (work == nullptr || work->cmd == nullptr) {
        return false;
    }
    work->onSubmitted.push_back(std::move(destroy));
    return true;
}

bool VulkanDevice::deviceWorkInFlight() const noexcept {
    const u64 value = lastDeviceWork_.load(std::memory_order_acquire);
    return value != 0ull && !isTimelineComplete(QueueType::Graphics, value);
}

template <typename Record> Status VulkanDevice::runDeviceWork(Record&& record) {
    if (DeviceWork* batch = openBatch()) {
        Status st = record(*batch);
        if (st.isOk() && batch->stagingBytes >= kUploadBatchFlushBytes) {
            st = submitDeviceWork(*batch);
        }
        return st;
    }
    DeviceWork own;
    const Status st = record(own);
    if (!st.isOk()) {
        own.cmd.reset(); // recycled, never submitted
        (void)submitDeviceWork(own);
        return st;
    }
    return submitDeviceWork(own);
}

Status VulkanDevice::beginDeviceWork(DeviceWork& work) {
    if (work.cmd != nullptr) {
        return Status::ok();
    }
    auto cmd = beginCommandList(QueueType::Graphics);
    if (!cmd) {
        return cmd.status();
    }
    work.cmd = cmd.takeValue();
    deviceWorkBarrier(*work.cmd);
    return Status::ok();
}

// Also ends a list that was not begun, or that is given up (`cmd` reset): its memory is released.
Status VulkanDevice::submitDeviceWork(DeviceWork& work) {
    Status st = Status::ok();
    u64 value = 0ull;
    if (work.cmd != nullptr) {
        deviceWorkBarrier(*work.cmd);
        // The async compute work submitted so far may still trace a structure this list refits.
        SubmitInfo info{};
        const TimelineWait compute{QueueType::AsyncCompute,
                                   queueTimelineValue(QueueType::AsyncCompute),
                                   PipelineStage::AllCommands};
        if (!isTimelineComplete(compute.queue, compute.value)) {
            info.waits = {compute};
        }
        auto submitted = submitList(std::move(work.cmd), info);
        work.cmd = nullptr;
        if (submitted) {
            value = submitted.value();
            u64 last = lastDeviceWork_.load(std::memory_order_acquire);
            while (last < value &&
                   !lastDeviceWork_.compare_exchange_weak(last, value, std::memory_order_acq_rel)) {
            }
        } else {
            st = submitted.status();
        }
    }
    releaseWorkMemory(work, value);
    // After the submission: what these retire is freed once it completed.
    std::vector<std::function<void()>> onSubmitted;
    onSubmitted.swap(work.onSubmitted);
    for (const auto& fn : onSubmitted) {
        fn();
    }
    return st;
}

void VulkanDevice::releaseWorkMemory(DeviceWork& work, u64 submittedValue) {
    std::vector<BufferHandle> unused;
    {
        std::lock_guard<std::mutex> lock(workMutex_);
        for (const auto& m : work.memory) {
            m->lastValue = std::max(m->lastValue, submittedValue);
            if (--m->recording == 0u && !m->kept) {
                unused.push_back(m->buffer);
            }
        }
    }
    work.memory.clear();
    work.writtenBuffers.clear();
    work.stagingBytes = 0ull;
    for (const BufferHandle b : unused) {
        retireBuffer(b);
    }
}

Result<std::shared_ptr<VulkanDevice::WorkMemory>> VulkanDevice::createWorkMemory(u64 sizeBytes,
                                                                                bool scratch) {
    BufferDesc desc{};
    desc.size = sizeBytes;
    desc.usage = scratch ? BufferUsage::Storage | BufferUsage::ShaderDeviceAddress
                         : BufferUsage::TransferSrc;
    desc.memory = scratch ? MemoryUsage::GpuOnly : MemoryUsage::CpuToGpu;
    desc.registerBindless = false;
    desc.debugName = scratch ? "Cyveyl.AsScratch" : "Cyveyl.UploadStaging";
    auto res = createBuffer(desc);
    if (!res) {
        return res.status();
    }
    auto memory = std::make_shared<WorkMemory>();
    memory->buffer = res.value();
    memory->capacity = sizeBytes;
    if (const VulkanBuffer* b = getBuffer(res.value())) {
        memory->allocation = b->allocation;
        memory->mapped = static_cast<u8*>(b->info.mappedData);
    }
    if (!scratch && memory->mapped == nullptr) {
        destroyBuffer(res.value());
        return Result<std::shared_ptr<WorkMemory>>::error(
            StatusCode::AllocationFailed, "Upload staging buffer is not host-mapped");
    }
    return memory;
}

Result<VulkanDevice::StagingSlice> VulkanDevice::reserveStaging(DeviceWork& work, u64 sizeBytes) {
    const u64 bytes = alignUp(sizeBytes, 16ull); // texel blocks and copies of 4 bytes
    while (true) {
        std::vector<BufferHandle> unused;
        std::shared_ptr<WorkMemory> chosen;
        u64 oldest = 0ull; // to wait for when too much is in flight
        Status st = Status::ok();
        {
            std::lock_guard<std::mutex> lock(workMutex_);
            const u64 completed = completedTimelineValue(QueueType::Graphics);
            u64 kept = 0ull;
            u64 inFlight = 0ull;
            for (const auto& m : uploadMemory_) {
                if (m->recording == 0u && m->lastValue <= completed) {
                    m->used = 0ull;
                }
                kept += m->kept ? m->capacity : 0ull;
                if (m->used != 0ull && m->recording == 0u) {
                    inFlight += m->used;
                    oldest = oldest == 0ull ? m->lastValue : std::min(oldest, m->lastValue);
                }
            }
            // Memory beyond what is worth keeping goes away once idle; the large buffers of a single
            // upload are not kept at all (releaseWorkMemory).
            std::erase_if(uploadMemory_, [&](const std::shared_ptr<WorkMemory>& m) {
                const bool gone = m->used == 0ull && m->recording == 0u &&
                                  (!m->kept || kept > kMaxPersistentUploadStagingBytes);
                if (gone && m->kept) {
                    kept -= m->capacity;
                    unused.push_back(m->buffer);
                }
                return gone;
            });
            for (const auto& m : uploadMemory_) {
                if (m->kept && m->capacity - m->used >= bytes) {
                    chosen = m;
                    break;
                }
            }
            if (inFlight != 0ull && inFlight + bytes > kMaxUploadBytesInFlight) {
                chosen.reset();
            } else if (chosen == nullptr) {
                const bool keep = bytes <= kMaxPersistentUploadStagingBytes;
                auto created = createWorkMemory(
                    keep ? std::max(kMinUploadStagingBytes, std::bit_ceil(bytes)) : bytes, false);
                if (created) {
                    chosen = created.takeValue();
                    chosen->kept = keep;
                    uploadMemory_.push_back(chosen);
                } else {
                    st = created.status();
                }
            }
            if (chosen != nullptr) {
                if (std::find(work.memory.begin(), work.memory.end(), chosen) == work.memory.end()) {
                    work.memory.push_back(chosen);
                    ++chosen->recording;
                }
                StagingSlice slice{};
                slice.buffer = chosen->buffer;
                slice.offset = chosen->used;
                slice.data = chosen->mapped + chosen->used;
                slice.allocation = chosen->allocation;
                chosen->used += bytes;
                work.stagingBytes += bytes;
                for (const BufferHandle b : unused) {
                    work.onSubmitted.push_back([this, b]() { retireBuffer(b); });
                }
                return slice;
            }
        }
        for (const BufferHandle b : unused) {
            retireBuffer(b);
        }
        if (!st.isOk()) {
            return st;
        }
        // Too much waits for the GPU: until the oldest copy is done.
        if (Status waited = waitTimeline(QueueType::Graphics, oldest); !waited.isOk()) {
            return waited;
        }
    }
}

// The list to record a build in, after what the batch holds already (uploads of its inputs, builds
// with the same scratch). Returns the address of the scratch.
Result<u64> VulkanDevice::beginBuild(DeviceWork& work, u64 scratchBytes) {
    auto scratch = reserveScratch(work, scratchBytes);
    if (!scratch) {
        return scratch.status();
    }
    const bool begun = work.cmd != nullptr;
    if (Status st = beginDeviceWork(work); !st.isOk()) {
        return st;
    }
    if (begun) {
        deviceWorkBarrier(*work.cmd);
        work.writtenBuffers.clear();
    }
    return scratch;
}

bool VulkanDevice::readsHostMemory(const BlasDesc& desc) const {
    return std::any_of(desc.geometries.begin(), desc.geometries.end(),
                       [this](const BlasGeometryInput& g) {
                           return isHostVisible(g.vertexBuffer) || isHostVisible(g.indexBuffer);
                       });
}

Result<u64> VulkanDevice::reserveScratch(DeviceWork& work, u64 sizeBytes) {
    const u64 needed = std::max<u64>(256ull, sizeBytes) + asScratchAlignment_;
    BufferHandle replaced{};
    std::shared_ptr<WorkMemory> scratch;
    {
        std::lock_guard<std::mutex> lock(workMutex_);
        if (scratchMemory_ == nullptr || scratchMemory_->capacity < needed) {
            auto created = createWorkMemory(
                alignUp(std::max<u64>(needed, 1024ull * 1024ull), 64ull * 1024ull), true);
            if (!created) {
                return created.status();
            }
            if (scratchMemory_ != nullptr) {
                scratchMemory_->kept = false;
                if (scratchMemory_->recording == 0u) {
                    replaced = scratchMemory_->buffer;
                }
            }
            scratchMemory_ = created.takeValue();
        }
        scratch = scratchMemory_;
        if (std::find(work.memory.begin(), work.memory.end(), scratch) == work.memory.end()) {
            work.memory.push_back(scratch);
            ++scratch->recording;
        }
    }
    if (replaced.valid()) {
        retireBuffer(replaced);
    }
    const u64 addr = getBufferDeviceAddress(scratch->buffer);
    if (addr == 0ull) {
        return Result<u64>::error(StatusCode::InternalError, "AS scratch has no device address");
    }
    return alignUp(addr, asScratchAlignment_);
}

Result<TextureHandle> VulkanDevice::finalizeTextureCreation(VkImage image,
                                                            VmaAllocation allocation,
                                                            const TextureDesc& desc,
                                                            bool aliased) {
    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = image;
    viewInfo.viewType = toVkImageViewType(desc.dimension, desc.arrayLayers);
    viewInfo.format = toVkFormat(desc.format);
    viewInfo.subresourceRange.aspectMask = toVkAspectMask(desc.format, false);
    viewInfo.subresourceRange.baseMipLevel = 0u;
    viewInfo.subresourceRange.levelCount = std::max(1u, desc.mipLevels);
    viewInfo.subresourceRange.baseArrayLayer = 0u;
    viewInfo.subresourceRange.layerCount = std::max(1u, desc.arrayLayers);

    // A texture made for copies alone has no view: Vulkan allows none
    VkImageView view = VK_NULL_HANDLE;
    const bool viewed = hasAnyFlag(desc.usage, TextureUsage::Sampled | TextureUsage::Storage |
                                                   TextureUsage::ColorAttachment |
                                                   TextureUsage::DepthStencilAttachment);
    const VkResult res = viewed
                             ? vkCreateImageView(device_, &viewInfo, allocationCallbacks(), &view)
                             : VK_SUCCESS;
    if (res != VK_SUCCESS) {
        if (aliased) {
            vkDestroyImage(device_, image, allocationCallbacks());
        } else {
            vmaDestroyImage(allocator_, image, allocation);
        }
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vkCreateImageView");
    }

    setVkObjectName(device_, VK_OBJECT_TYPE_IMAGE, reinterpret_cast<u64>(image), desc.debugName);
    if (!desc.debugName.empty() && viewed) {
        setVkObjectName(device_, VK_OBJECT_TYPE_IMAGE_VIEW, reinterpret_cast<u64>(view),
                        desc.debugName + ".View");
    }

    VulkanTexture tex{};
    tex.image = image;
    tex.view = view;
    tex.allocation = allocation;
    tex.ownsImage = true;
    tex.aliased = aliased;
    tex.info.extent = desc.extent;
    tex.info.mipLevels = std::max(1u, desc.mipLevels);
    tex.info.arrayLayers = std::max(1u, desc.arrayLayers);
    tex.info.format = desc.format;
    tex.info.dimension = desc.dimension;
    tex.info.usage = desc.usage;
    tex.info.sampleCount = std::max(1u, desc.sampleCount);

    // A view or a requested bindless slot is missing: the texture was never handed to the GPU, so
    // its slots are released immediately.
    auto abandon = [&]() {
        bindlessHeap_.releaseSlot(BindlessSlotKind::SampledTexture, tex.info.bindlessSampledIndex);
        for (const u32 slot : tex.info.bindlessMipStorageIndices) {
            bindlessHeap_.releaseSlot(BindlessSlotKind::StorageTexture, slot);
        }
        tex.info.bindlessSampledIndex = kInvalidBindlessIndex;
        tex.info.bindlessStorageIndex = kInvalidBindlessIndex;
        tex.info.bindlessMipStorageIndices.clear();
        destroyTextureNative(tex);
    };

    // Multisampled images are attachments only (the bindless arrays hold single-sampled views)
    if (desc.registerBindless && tex.info.sampleCount == 1u) {
        if (hasAnyFlag(desc.usage, TextureUsage::Sampled)) {
            const VkImageLayout sampledLayout = isDepthFormat(desc.format)
                                                    ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                    : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            tex.info.bindlessSampledIndex =
                bindlessHeap_.registerSampledTexture(view, sampledLayout);
            if (tex.info.bindlessSampledIndex == kInvalidBindlessIndex) {
                abandon();
                return Result<TextureHandle>::error(
                    StatusCode::OutOfBounds, "createTexture: bindless sampled texture heap full");
            }
        }
        if (hasAnyFlag(desc.usage, TextureUsage::Storage)) {
            if (tex.info.mipLevels == 1u) {
                tex.info.bindlessStorageIndex = bindlessHeap_.registerStorageTexture(view);
                if (tex.info.bindlessStorageIndex == kInvalidBindlessIndex) {
                    abandon();
                    return Result<TextureHandle>::error(
                        StatusCode::OutOfBounds,
                        "createTexture: bindless storage texture heap full");
                }
                tex.info.bindlessMipStorageIndices.push_back(tex.info.bindlessStorageIndex);
            } else {
                tex.mipViews.reserve(tex.info.mipLevels);
                tex.info.bindlessMipStorageIndices.reserve(tex.info.mipLevels);
                for (u32 mip = 0u; mip < tex.info.mipLevels; ++mip) {
                    VkImageViewCreateInfo mvInfo = viewInfo;
                    mvInfo.subresourceRange.baseMipLevel = mip;
                    mvInfo.subresourceRange.levelCount = 1u;
                    VkImageView mv = VK_NULL_HANDLE;
                    const VkResult mvRes = vkCreateImageView(device_, &mvInfo, allocationCallbacks(), &mv);
                    if (mvRes != VK_SUCCESS) {
                        abandon();
                        return vkErrorStatus(StatusCode::AllocationFailed, mvRes,
                                             "vkCreateImageView(MipStorageView)");
                    }
                    tex.mipViews.push_back(mv);
                    const u32 slot = bindlessHeap_.registerStorageTexture(mv);
                    if (slot == kInvalidBindlessIndex) {
                        abandon();
                        return Result<TextureHandle>::error(
                            StatusCode::OutOfBounds,
                            "createTexture: bindless storage texture heap full");
                    }
                    tex.info.bindlessMipStorageIndices.push_back(slot);
                    if (mip == 0u) {
                        tex.info.bindlessStorageIndex = slot;
                    }
                }
            }
        }
    }

    ResourceWriteLock lock(resourceMutex_);
    return textures_.insert(tex);
}

Status VulkanDevice::checkTextureSupport(const TextureDesc& desc) const {
    // Reported here: vkCreateImage(View) on a format or view type whose feature is off is
    // undefined behavior, which only the validation layers would name.
    if (isBcFormat(desc.format) && !capabilities_.hasTextureCompressionBc) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "BC texture format without textureCompressionBC "
                             "(DeviceCapabilities::hasTextureCompressionBc)");
    }
    if (isAstcFormat(desc.format) && !capabilities_.hasTextureCompressionAstc) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "ASTC texture format without textureCompressionASTC_LDR "
                             "(DeviceCapabilities::hasTextureCompressionAstc)");
    }
    if (desc.dimension == TextureDimension::TexCube && desc.arrayLayers > 6u &&
        !imageCubeArrayEnabled_) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "Cube array texture without imageCubeArray");
    }

    // What no GPU accepts
    const bool volume = desc.dimension == TextureDimension::Tex3D;
    const bool cube = desc.dimension == TextureDimension::TexCube;
    const u32 longest = std::max({desc.extent.width, desc.extent.height, volume ? desc.extent.depth : 1u});
    const u32 layers = std::max(1u, desc.arrayLayers);
    const u32 mips = std::max(1u, desc.mipLevels);
    if (mips > static_cast<u32>(std::bit_width(longest))) {
        return Status::error(StatusCode::InvalidArgument,
                             "Texture with " + std::to_string(mips) + " mips: " +
                                 std::to_string(longest) + " texels make " +
                                 std::to_string(std::bit_width(longest)));
    }
    if ((!volume && desc.extent.depth > 1u) || (volume && layers > 1u) ||
        (cube && (layers % 6u != 0u || desc.extent.width != desc.extent.height))) {
        return Status::error(StatusCode::InvalidArgument,
                             "Texture: a volume has no layers, only a volume has a depth, a cube has "
                             "square faces by six");
    }
    const u32 samples = std::max(1u, desc.sampleCount);
    if (!std::has_single_bit(samples) || (samples > 1u && (mips > 1u || volume || cube))) {
        return Status::error(StatusCode::InvalidArgument,
                             "Multisampled texture: a 2D texture without mips, of 2, 4 or 8 samples");
    }

    // What this one accepts, for this format and these usages
    const VkImageCreateInfo info = makeVkImageCreateInfo(desc, false, uniqueRenderQueueFamilies_);
    VkImageFormatProperties limits{};
    const VkResult res = vkGetPhysicalDeviceImageFormatProperties(
        physicalDevice_, info.format, info.imageType, info.tiling, info.usage, info.flags, &limits);
    if (res != VK_SUCCESS) {
        // A driver that does not list a combination may still create it (it did until now)
        cyveyl::detail::log(LogLevel::Warning,
                            "Texture '%s': the driver does not announce this format with these "
                            "usages (%s)",
                            desc.debugName.c_str(), vkResultName(res));
        return Status::ok();
    }
    if (info.extent.width > limits.maxExtent.width || info.extent.height > limits.maxExtent.height ||
        info.extent.depth > limits.maxExtent.depth || mips > limits.maxMipLevels ||
        layers > limits.maxArrayLayers || (samples & limits.sampleCounts) == 0u) {
        return Status::error(
            StatusCode::UnsupportedFeature,
            "Texture beyond the limits of this GPU: " + std::to_string(info.extent.width) + "x" +
                std::to_string(info.extent.height) + "x" + std::to_string(info.extent.depth) + ", " +
                std::to_string(layers) + " layers, " + std::to_string(samples) +
                " samples; at most " + std::to_string(limits.maxExtent.width) + "x" +
                std::to_string(limits.maxExtent.height) + "x" +
                std::to_string(limits.maxExtent.depth) + ", " +
                std::to_string(limits.maxArrayLayers) + " layers");
    }
    return Status::ok();
}

Result<TextureHandle> VulkanDevice::createTexture(const TextureDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.createTexture");
    if (desc.format == Format::Undefined || desc.extent.width == 0u || desc.extent.height == 0u) {
        return Result<TextureHandle>::error(StatusCode::InvalidArgument,
                                            "Invalid texture format or zero extent");
    }
    if (Status supported = checkTextureSupport(desc); !supported.isOk()) {
        return supported;
    }

    const VkImageCreateInfo imgInfo = makeVkImageCreateInfo(desc, false, uniqueRenderQueueFamilies_);
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    const VkResult res =
        vmaCreateImage(allocator_, &imgInfo, &allocInfo, &image, &allocation, nullptr);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vmaCreateImage");
    }

    return finalizeTextureCreation(image, allocation, desc, false);
}

Result<MemoryRequirements> VulkanDevice::queryTextureMemoryRequirements(
    const TextureDesc& desc) const {
    if (desc.format == Format::Undefined || desc.extent.width == 0u || desc.extent.height == 0u) {
        return Result<MemoryRequirements>::error(StatusCode::InvalidArgument,
                                                 "Invalid texture desc for memory query");
    }
    if (Status supported = checkTextureSupport(desc); !supported.isOk()) {
        return supported;
    }

    const VkImageCreateInfo imgInfo = makeVkImageCreateInfo(desc, true, uniqueRenderQueueFamilies_);
    VkDeviceImageMemoryRequirements devReq{
        VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS};
    devReq.pCreateInfo = &imgInfo;

    VkMemoryRequirements2 memReq2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    vkGetDeviceImageMemoryRequirements(device_, &devReq, &memReq2);

    MemoryRequirements out{};
    out.size = memReq2.memoryRequirements.size;
    out.alignment = memReq2.memoryRequirements.alignment;
    out.memoryTypeBits = memReq2.memoryRequirements.memoryTypeBits;
    return out;
}

Result<MemoryBlockHandle> VulkanDevice::allocateTransientMemoryBlock(
    const TransientMemoryBlockDesc& desc) {
    if (desc.size == 0ull) {
        return Result<MemoryBlockHandle>::error(StatusCode::InvalidArgument,
                                                "Transient memory block size must be > 0");
    }

    VkMemoryRequirements req{};
    req.size = desc.size;
    req.alignment = std::max<u64>(256ull, desc.alignment);
    req.memoryTypeBits = desc.memoryTypeBits != 0u ? desc.memoryTypeBits : ~0u;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    allocInfo.usage = VMA_MEMORY_USAGE_UNKNOWN;
    allocInfo.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    VmaAllocation allocation = VK_NULL_HANDLE;
    const VkResult res = vmaAllocateMemory(allocator_, &req, &allocInfo, &allocation, nullptr);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::OutOfDeviceMemory, res,
                             "vmaAllocateMemory(TransientBlock)");
    }

    VulkanMemoryBlock block{};
    block.allocation = allocation;
    block.size = desc.size;
    block.alignment = req.alignment;
    block.memoryTypeBits = req.memoryTypeBits;

    ResourceWriteLock lock(resourceMutex_);
    return memoryBlocks_.insert(block);
}

void VulkanDevice::freeTransientMemoryBlock(MemoryBlockHandle block) {
    VulkanMemoryBlock removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!memoryBlocks_.remove(block, &removed)) {
            return;
        }
    }
    if (removed.allocation != VK_NULL_HANDLE) {
        vmaFreeMemory(allocator_, removed.allocation);
    }
}

Result<TextureHandle> VulkanDevice::createAliasedTexture(const TextureDesc& desc,
                                                         MemoryBlockHandle block, u64 offsetBytes) {
    VulkanMemoryBlock mb{};
    {
        ResourceReadLock lock(resourceMutex_);
        const VulkanMemoryBlock* found = memoryBlocks_.get(block);
        if (found == nullptr) {
            return Result<TextureHandle>::error(StatusCode::NotFound,
                                                "Invalid MemoryBlockHandle");
        }
        mb = *found;
    }

    if (Status supported = checkTextureSupport(desc); !supported.isOk()) {
        return supported;
    }
    const VkImageCreateInfo imgInfo = makeVkImageCreateInfo(desc, true, uniqueRenderQueueFamilies_);
    VkImage image = VK_NULL_HANDLE;
    VkResult res = vkCreateImage(device_, &imgInfo, allocationCallbacks(), &image);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vkCreateImage(Aliased)");
    }

    VkMemoryRequirements memReq{};
    vkGetImageMemoryRequirements(device_, image, &memReq);
    // Overflow-safe bounds check (offsetBytes + memReq.size may wrap in u64)
    if (offsetBytes > mb.size || memReq.size > mb.size - offsetBytes ||
        (offsetBytes % memReq.alignment) != 0ull) {
        vkDestroyImage(device_, image, allocationCallbacks());
        return Result<TextureHandle>::error(StatusCode::OutOfBounds,
                                            "Aliased texture offset/size invalid for memory block");
    }
    // The block was allocated for a mask of memory types; the image must accept the one it got.
    VmaAllocationInfo blockInfo{};
    vmaGetAllocationInfo(allocator_, mb.allocation, &blockInfo);
    if ((memReq.memoryTypeBits & (1u << blockInfo.memoryType)) == 0u) {
        vkDestroyImage(device_, image, allocationCallbacks());
        return Result<TextureHandle>::error(
            StatusCode::InvalidArgument,
            "Aliased texture cannot be bound to the memory type of this memory block");
    }

    res = vmaBindImageMemory2(allocator_, mb.allocation, offsetBytes, image, nullptr);
    if (res != VK_SUCCESS) {
        vkDestroyImage(device_, image, allocationCallbacks());
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vmaBindImageMemory2");
    }

    return finalizeTextureCreation(image, VK_NULL_HANDLE, desc, true);
}

Result<TextureHandle> VulkanDevice::importHostTexture(VkImage image, VkImageView view,
                                                     Format format, Extent3D extent,
                                                     u32 mipLevels, u32 arrayLayers,
                                                     TextureUsage usage,
                                                     VkImageLayout sampledLayout) {
    if (image == VK_NULL_HANDLE || view == VK_NULL_HANDLE || extent.width == 0u ||
        extent.height == 0u) {
        return Result<TextureHandle>::error(StatusCode::InvalidArgument,
                                            "importHostTexture: image, view and extent required");
    }
    VulkanTexture tex{};
    tex.image = image;
    tex.view = view;
    tex.ownsImage = false;
    tex.ownsView = false;
    tex.info.extent = Extent3D{extent.width, extent.height, std::max(1u, extent.depth)};
    tex.info.mipLevels = std::max(1u, mipLevels);
    tex.info.arrayLayers = std::max(1u, arrayLayers);
    tex.info.format = format;
    tex.info.dimension = extent.depth > 1u ? TextureDimension::Tex3D : TextureDimension::Tex2D;
    tex.info.usage = usage;
    tex.info.sampleCount = 1u;
    if (hasAnyFlag(usage, TextureUsage::Sampled)) {
        tex.info.bindlessSampledIndex = bindlessHeap_.registerSampledTexture(view, sampledLayout);
        if (tex.info.bindlessSampledIndex == kInvalidBindlessIndex) {
            return Result<TextureHandle>::error(StatusCode::OutOfBounds,
                                                "importHostTexture: bindless sampled heap full");
        }
    }
    if (hasAnyFlag(usage, TextureUsage::Storage) && tex.info.mipLevels == 1u) {
        tex.info.bindlessStorageIndex = bindlessHeap_.registerStorageTexture(view);
        if (tex.info.bindlessStorageIndex == kInvalidBindlessIndex) {
            // Never handed to the GPU: the sampled slot is released immediately.
            bindlessHeap_.releaseSlot(BindlessSlotKind::SampledTexture,
                                      tex.info.bindlessSampledIndex);
            return Result<TextureHandle>::error(StatusCode::OutOfBounds,
                                                "importHostTexture: bindless storage heap full");
        }
        tex.info.bindlessMipStorageIndices.push_back(tex.info.bindlessStorageIndex);
    }
    ResourceWriteLock lock(resourceMutex_);
    return textures_.insert(tex);
}

TextureHandle VulkanDevice::registerExternalTexture(VkImage image, VkImageView view, Format format,
                                                    Extent2D extent, TextureUsage usage) {
    VulkanTexture tex{};
    tex.image = image;
    tex.view = view;
    tex.ownsImage = false;
    tex.aliased = false;
    tex.info.extent = Extent3D{extent.width, extent.height, 1u};
    tex.info.mipLevels = 1u;
    tex.info.arrayLayers = 1u;
    tex.info.format = format;
    tex.info.dimension = TextureDimension::Tex2D;
    tex.info.usage = usage;

    ResourceWriteLock lock(resourceMutex_);
    return textures_.insert(tex);
}

void VulkanDevice::destroyTexture(TextureHandle handle) {
    if (deferToOpenBatch([this, handle]() { retireTexture(handle); })) {
        return;
    }
    if (deviceWorkInFlight()) {
        retireTexture(handle);
        return;
    }
    VulkanTexture removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!textures_.remove(handle, &removed)) {
            return;
        }
    }
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        deferTextureSlotsLocked(removed, currentTicketLocked());
    }
    destroyTextureNative(removed);
}

void VulkanDevice::deferTextureSlotsLocked(const VulkanTexture& tex, const GpuTicket& ticket) {
    if (tex.info.bindlessSampledIndex != kInvalidBindlessIndex) {
        deferSlotReleaseLocked(BindlessSlotKind::SampledTexture, tex.info.bindlessSampledIndex,
                               ticket);
    }
    if (!tex.info.bindlessMipStorageIndices.empty()) {
        for (const u32 slot : tex.info.bindlessMipStorageIndices) {
            deferSlotReleaseLocked(BindlessSlotKind::StorageTexture, slot, ticket);
        }
    } else if (tex.info.bindlessStorageIndex != kInvalidBindlessIndex) {
        deferSlotReleaseLocked(BindlessSlotKind::StorageTexture, tex.info.bindlessStorageIndex,
                               ticket);
    }
}

void VulkanDevice::destroyTextureNative(VulkanTexture& tex) {
    for (VkImageView mv : tex.mipViews) {
        if (mv != VK_NULL_HANDLE) {
            vkDestroyImageView(device_, mv, allocationCallbacks());
        }
    }
    tex.mipViews.clear();
    if (tex.view != VK_NULL_HANDLE && tex.ownsView) {
        vkDestroyImageView(device_, tex.view, allocationCallbacks());
    }
    tex.view = VK_NULL_HANDLE;
    if (tex.ownsImage && tex.image != VK_NULL_HANDLE) {
        if (tex.aliased) {
            vkDestroyImage(device_, tex.image, allocationCallbacks());
        } else {
            vmaDestroyImage(allocator_, tex.image, tex.allocation);
        }
    }
    tex.image = VK_NULL_HANDLE;
    tex.allocation = VK_NULL_HANDLE;
}

Result<TextureInfo> VulkanDevice::textureInfo(TextureHandle handle) const {
    ResourceReadLock lock(resourceMutex_);
    const VulkanTexture* t = textures_.get(handle);
    if (t == nullptr) {
        return Result<TextureInfo>::error(StatusCode::NotFound, "Invalid TextureHandle");
    }
    return t->info;
}

Status VulkanDevice::uploadTextureMips(TextureHandle handle, std::span<const TextureMipUpload> mips,
                                       TextureLayout finalLayout) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.uploadTextureMips");
    if (mips.empty()) {
        return Status::ok();
    }
    auto infoRes = textureInfo(handle);
    if (!infoRes) {
        return infoRes.status();
    }
    const TextureInfo info = infoRes.value();
    if (isDepthFormat(info.format) || info.format == Format::Undefined) {
        return Status::error(StatusCode::InvalidArgument,
                             "uploadTextureMips does not support depth/undefined formats");
    }

    // Validate every upload against the real subresource byte size and compute the staging layout
    std::vector<u64> offsets(mips.size(), 0ull);
    u64 totalBytes = 0ull;
    for (usize i = 0; i < mips.size(); ++i) {
        if (mips[i].mipLevel >= info.mipLevels || mips[i].arrayLayer >= info.arrayLayers) {
            return Status::error(StatusCode::OutOfBounds,
                                 "uploadTextureMips mipLevel or arrayLayer out of range");
        }
        const u32 mip = mips[i].mipLevel;
        const u64 expected = computeTextureMipBytes(
            info.format, std::max(1u, info.extent.width >> mip),
            std::max(1u, info.extent.height >> mip), std::max(1u, info.extent.depth >> mip));
        if (expected == 0ull || static_cast<u64>(mips[i].data.size()) != expected) {
            return Status::error(StatusCode::InvalidArgument,
                                 "uploadTextureMips: data size of mip " + std::to_string(mip) +
                                     " layer " + std::to_string(mips[i].arrayLayer) + " is " +
                                     std::to_string(mips[i].data.size()) + " bytes, expected " +
                                     std::to_string(expected));
        }
        totalBytes = alignUp(totalBytes, 16ull);
        offsets[i] = totalBytes;
        totalBytes += expected;
    }
    totalBytes = alignUp(totalBytes, 16ull);

    DeviceLostNotifyScope lostScope(*this);
    return runDeviceWork([&](DeviceWork& work) -> Status {
        auto slice = reserveStaging(work, totalBytes);
        if (!slice) {
            return slice.status();
        }
        const StagingSlice& s = slice.value();
        for (usize i = 0; i < mips.size(); ++i) {
            std::memcpy(s.data + offsets[i], mips[i].data.data(), mips[i].data.size());
        }
        const VkResult flushRes = vmaFlushAllocation(allocator_, s.allocation, s.offset, totalBytes);
        if (flushRes != VK_SUCCESS) {
            return vkErrorStatus(StatusCode::InternalError, flushRes,
                                 "vmaFlushAllocation(TextureStaging)");
        }
        if (Status st = beginDeviceWork(work); !st.isOk()) {
            return st;
        }
        CommandList* const cmd = work.cmd.get();

        // Transition entire image Undefined -> TransferDst, after every use of its previous content
        BarrierBatch toTransfer{};
        TextureBarrierDesc tb0{};
        tb0.texture = handle;
        tb0.srcStage = PipelineStage::AllCommands;
        tb0.srcAccess = AccessFlags::MemoryWrite;
        tb0.dstStage = PipelineStage::Transfer;
        tb0.dstAccess = AccessFlags::TransferWrite;
        tb0.oldLayout = TextureLayout::Undefined;
        tb0.newLayout = TextureLayout::TransferDst;
        tb0.baseMipLevel = 0u;
        tb0.mipLevelCount = info.mipLevels;
        tb0.baseArrayLayer = 0u;
        tb0.arrayLayerCount = info.arrayLayers;
        toTransfer.textureBarriers.push_back(tb0);
        cmd->pipelineBarrier(toTransfer);

        for (usize i = 0; i < mips.size(); ++i) {
            const u32 mip = mips[i].mipLevel;
            const u32 mw = std::max(1u, info.extent.width >> mip);
            const u32 mh = std::max(1u, info.extent.height >> mip);
            const u32 md = std::max(1u, info.extent.depth >> mip);
            BufferTextureCopyRegion reg{};
            reg.bufferOffset = s.offset + offsets[i];
            reg.mipLevel = mip;
            reg.baseArrayLayer = mips[i].arrayLayer;
            reg.layerCount = 1u;
            reg.textureExtent = {mw, mh, md};
            cmd->copyBufferToTexture(s.buffer, handle, TextureLayout::TransferDst, reg);
        }

        // Transition entire image TransferDst -> finalLayout (default ShaderReadOnly)
        BarrierBatch toFinal{};
        TextureBarrierDesc tb1{};
        tb1.texture = handle;
        tb1.srcStage = PipelineStage::Transfer;
        tb1.srcAccess = AccessFlags::TransferWrite;
        tb1.dstStage = PipelineStage::AllCommands;
        tb1.dstAccess = AccessFlags::ShaderRead;
        tb1.oldLayout = TextureLayout::TransferDst;
        tb1.newLayout = finalLayout;
        tb1.baseMipLevel = 0u;
        tb1.mipLevelCount = info.mipLevels;
        tb1.baseArrayLayer = 0u;
        tb1.arrayLayerCount = info.arrayLayers;
        toFinal.textureBarriers.push_back(tb1);
        cmd->pipelineBarrier(toFinal);

        return Status::ok();
    });
}

Result<SamplerHandle> VulkanDevice::createSampler(const SamplerDesc& desc) {
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = toVkFilter(desc.magFilter);
    info.minFilter = toVkFilter(desc.minFilter);
    info.mipmapMode = toVkMipmapMode(desc.mipFilter);
    info.addressModeU = toVkAddressMode(desc.addressU);
    info.addressModeV = toVkAddressMode(desc.addressV);
    info.addressModeW = toVkAddressMode(desc.addressW);
    // Anisotropy requires the samplerAnisotropy feature and is clamped to maxSamplerAnisotropy.
    const bool wantAniso = desc.maxAnisotropy > 1.0f && samplerAnisotropyEnabled_;
    info.anisotropyEnable = wantAniso ? VK_TRUE : VK_FALSE;
    info.maxAnisotropy = wantAniso ? std::min(desc.maxAnisotropy, maxSamplerAnisotropy_) : 1.0f;
    info.minLod = desc.minLod;
    info.maxLod = desc.maxLod;
    info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;

    VulkanSampler s{};
    const VkResult res = vkCreateSampler(device_, &info, allocationCallbacks(), &s.sampler);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vkCreateSampler");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_SAMPLER, reinterpret_cast<u64>(s.sampler),
                    desc.debugName);
    s.bindlessIndex = bindlessHeap_.registerSampler(s.sampler);
    if (s.bindlessIndex == kInvalidBindlessIndex) {
        // A sampler is only reachable through its bindless slot.
        vkDestroySampler(device_, s.sampler, allocationCallbacks());
        return Result<SamplerHandle>::error(StatusCode::OutOfBounds,
                                            "createSampler: bindless sampler heap full");
    }

    ResourceWriteLock lock(resourceMutex_);
    return samplers_.insert(s);
}

void VulkanDevice::destroySampler(SamplerHandle handle) {
    VulkanSampler removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!samplers_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.bindlessIndex != kInvalidBindlessIndex) {
        std::lock_guard<std::mutex> lock(retireMutex_);
        deferSlotReleaseLocked(BindlessSlotKind::Sampler, removed.bindlessIndex,
                               currentTicketLocked());
    }
    if (removed.sampler != VK_NULL_HANDLE) {
        vkDestroySampler(device_, removed.sampler, allocationCallbacks());
    }
}

u32 VulkanDevice::getSamplerBindlessIndex(SamplerHandle handle) const noexcept {
    ResourceReadLock lock(resourceMutex_);
    const VulkanSampler* s = samplers_.get(handle);
    return (s != nullptr) ? s->bindlessIndex : kInvalidBindlessIndex;
}

Result<ShaderHandle> VulkanDevice::createShader(const ShaderDesc& desc) {
    if (desc.spirv.empty() || desc.spirv[0] != 0x07230203u) {
        return Result<ShaderHandle>::error(StatusCode::InvalidSpirv,
                                           "Invalid or empty SPIR-V bytecode");
    }

    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = desc.spirv.size_bytes();
    info.pCode = desc.spirv.data();
    // The Adreno compiler crashes on forward pointers, refuses some pointer chains and
    // mishandles per-invocation copies of constant tables (AdrenoSpirv.h); on a Qualcomm driver the
    // module is given without them when it can be.
    constexpr u32 kVendorQualcomm = 0x5143u;
    std::vector<u32> adapted;
    if (capabilities_.vendorId == kVendorQualcomm && spirv::adaptForAdreno(desc.spirv, adapted)) {
        info.codeSize = adapted.size() * sizeof(u32);
        info.pCode = adapted.data();
    }

    VulkanShader s{};
    s.stage = desc.stage;
    s.entryPoint = desc.entryPoint.empty() ? "main" : desc.entryPoint;
    const VkResult res = vkCreateShaderModule(device_, &info, allocationCallbacks(), &s.module);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::InvalidSpirv, res, "vkCreateShaderModule");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_SHADER_MODULE, reinterpret_cast<u64>(s.module),
                    desc.debugName);

    ResourceWriteLock lock(resourceMutex_);
    return shaders_.insert(std::move(s));
}

void VulkanDevice::destroyShader(ShaderHandle handle) {
    VulkanShader removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!shaders_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.module != VK_NULL_HANDLE) {
        vkDestroyShaderModule(device_, removed.module, allocationCallbacks());
    }
}

Result<PipelineHandle> VulkanDevice::createComputePipeline(const ComputePipelineDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.createComputePipeline");
    VulkanShader shader{};
    {
        ResourceReadLock lock(resourceMutex_);
        const VulkanShader* s = shaders_.get(desc.computeShader);
        if (s == nullptr) {
            return Result<PipelineHandle>::error(StatusCode::NotFound,
                                                 "Invalid compute ShaderHandle");
        }
        shader = *s;
    }

    VkPipelineShaderStageCreateInfo stageInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stageInfo.module = shader.module;
    stageInfo.pName = shader.entryPoint.c_str();

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo requiredSubgroup{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    if (desc.requiredSubgroupSize != 0u || desc.requireFullSubgroups) {
        if (!capabilities_.hasSubgroupSizeControl) {
            return Result<PipelineHandle>::error(
                StatusCode::UnsupportedFeature,
                "Compute pipeline requests subgroup size control (unsupported on this device)");
        }
        if (desc.requiredSubgroupSize != 0u) {
            if (desc.requiredSubgroupSize < capabilities_.minSubgroupSize ||
                desc.requiredSubgroupSize > capabilities_.maxSubgroupSize) {
                return Result<PipelineHandle>::error(
                    StatusCode::UnsupportedFeature,
                    "Requested compute subgroup size outside [minSubgroupSize, maxSubgroupSize]");
            }
            requiredSubgroup.requiredSubgroupSize = desc.requiredSubgroupSize;
            stageInfo.pNext = &requiredSubgroup;
        }
        if (desc.requireFullSubgroups) {
            stageInfo.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
    }

    VkComputePipelineCreateInfo pipeInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeInfo.stage = stageInfo;
    pipeInfo.layout = bindlessHeap_.pipelineLayout();

    VulkanPipeline p{};
    p.bindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
    const VkResult res =
        vkCreateComputePipelines(device_, pipelineCache_, 1u, &pipeInfo, allocationCallbacks(), &p.pipeline);
    if (res != VK_SUCCESS) {
        // Callers often go on without an optional pipeline; the driver's refusal is logged
        // so that the pass that renders nothing can be found (found on the Adreno driver, milestone 13).
        cyveyl::detail::log(LogLevel::Warning, "vkCreateComputePipelines refused %s (VkResult %d)",
                            desc.debugName.c_str(), static_cast<int>(res));
        return vkErrorStatus(StatusCode::PipelineCreationFailed, res, "vkCreateComputePipelines");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_PIPELINE, reinterpret_cast<u64>(p.pipeline),
                    desc.debugName);

    ResourceWriteLock lock(resourceMutex_);
    return pipelines_.insert(p);
}

Result<PipelineHandle> VulkanDevice::createGraphicsPipeline(const GraphicsPipelineDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.createGraphicsPipeline");
    if (desc.viewMask != 0u && !capabilities_.hasMultiview) {
        return Result<PipelineHandle>::error(StatusCode::UnsupportedFeature,
                                             "createGraphicsPipeline: viewMask needs multiview "
                                             "(DeviceCapabilities::hasMultiview)");
    }
    const bool isMeshPipeline = desc.meshShader.valid();
    VulkanShader vs{};
    VulkanShader ts{};
    VulkanShader ms{};
    VulkanShader fs{};
    bool hasTs = false;
    bool hasFs = false;
    {
        ResourceReadLock lock(resourceMutex_);
        if (isMeshPipeline) {
            if (!capabilities_.hasMeshShaders) {
                return Result<PipelineHandle>::error(
                    StatusCode::UnsupportedFeature,
                    "Mesh Shader pipeline requested but VK_EXT_mesh_shader is unavailable");
            }
            const VulkanShader* m = shaders_.get(desc.meshShader);
            if (m == nullptr) {
                return Result<PipelineHandle>::error(StatusCode::NotFound,
                                                     "Invalid mesh ShaderHandle");
            }
            ms = *m;
            if (desc.taskShader.valid()) {
                const VulkanShader* t = shaders_.get(desc.taskShader);
                if (t == nullptr) {
                    return Result<PipelineHandle>::error(StatusCode::NotFound,
                                                         "Invalid task ShaderHandle");
                }
                ts = *t;
                hasTs = true;
            }
        } else {
            const VulkanShader* v = shaders_.get(desc.vertexShader);
            if (v == nullptr) {
                return Result<PipelineHandle>::error(StatusCode::NotFound,
                                                     "Invalid vertex ShaderHandle");
            }
            vs = *v;
        }
        if (desc.fragmentShader.valid()) {
            const VulkanShader* f = shaders_.get(desc.fragmentShader);
            if (f == nullptr) {
                return Result<PipelineHandle>::error(StatusCode::NotFound,
                                                     "Invalid fragment ShaderHandle");
            }
            fs = *f;
            hasFs = true;
        }
    }

    std::vector<VkPipelineShaderStageCreateInfo> stages;
    if (isMeshPipeline) {
        if (hasTs) {
            VkPipelineShaderStageCreateInfo tsStage{
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            tsStage.stage = VK_SHADER_STAGE_TASK_BIT_EXT;
            tsStage.module = ts.module;
            tsStage.pName = ts.entryPoint.c_str();
            stages.push_back(tsStage);
        }
        VkPipelineShaderStageCreateInfo msStage{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        msStage.stage = VK_SHADER_STAGE_MESH_BIT_EXT;
        msStage.module = ms.module;
        msStage.pName = ms.entryPoint.c_str();
        stages.push_back(msStage);
    } else {
        VkPipelineShaderStageCreateInfo vsStage{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        vsStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        vsStage.module = vs.module;
        vsStage.pName = vs.entryPoint.c_str();
        stages.push_back(vsStage);
    }

    if (hasFs) {
        VkPipelineShaderStageCreateInfo fsStage{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        fsStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        fsStage.module = fs.module;
        fsStage.pName = fs.entryPoint.c_str();
        stages.push_back(fsStage);
    }

    VkPipelineVertexInputStateCreateInfo vertexInput{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    switch (desc.topology) {
    case PrimitiveTopology::TriangleList:
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        break;
    case PrimitiveTopology::TriangleStrip:
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        break;
    case PrimitiveTopology::LineList:
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
        break;
    case PrimitiveTopology::PointList:
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        break;
    }

    VkPipelineViewportStateCreateInfo viewportState{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewportState.viewportCount = 1u;
    viewportState.scissorCount = 1u;

    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = (desc.cullMode == CullMode::None)
                          ? VK_CULL_MODE_NONE
                          : (desc.cullMode == CullMode::Front ? VK_CULL_MODE_FRONT_BIT
                                                              : VK_CULL_MODE_BACK_BIT);
    raster.frontFace = (desc.frontFace == FrontFace::CounterClockwise)
                           ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                           : VK_FRONT_FACE_CLOCKWISE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = toVkSampleCount(desc.sampleCount);

    VkPipelineDepthStencilStateCreateInfo depthStencil{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depthStencil.depthTestEnable = desc.depthTestEnable ? VK_TRUE : VK_FALSE;
    depthStencil.depthWriteEnable = desc.depthWriteEnable ? VK_TRUE : VK_FALSE;
    depthStencil.depthCompareOp = toVkCompareOp(desc.depthCompareOp);

    std::vector<VkPipelineColorBlendAttachmentState> blendAttachments(desc.colorFormats.size());
    for (usize attIdx = 0u; attIdx < blendAttachments.size(); ++attIdx) {
        auto& ba = blendAttachments[attIdx];
        const BlendMode mode =
            desc.attachmentBlendModes.empty()
                ? desc.blendMode
                : desc.attachmentBlendModes[std::min(attIdx, desc.attachmentBlendModes.size() - 1u)];
        ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        if (mode == BlendMode::AlphaBlend) {
            ba.blendEnable = VK_TRUE;
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.colorBlendOp = VK_BLEND_OP_ADD;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.alphaBlendOp = VK_BLEND_OP_ADD;
        } else if (mode == BlendMode::Additive) {
            ba.blendEnable = VK_TRUE;
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.colorBlendOp = VK_BLEND_OP_ADD;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.alphaBlendOp = VK_BLEND_OP_ADD;
        } else if (mode == BlendMode::WboitRevealage) {
            ba.blendEnable = VK_TRUE;
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
            ba.colorBlendOp = VK_BLEND_OP_ADD;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.alphaBlendOp = VK_BLEND_OP_ADD;
        }
    }

    VkPipelineColorBlendStateCreateInfo colorBlend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    colorBlend.attachmentCount = static_cast<u32>(blendAttachments.size());
    colorBlend.pAttachments = blendAttachments.empty() ? nullptr : blendAttachments.data();

    std::vector<VkDynamicState> dynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };
    if (desc.enableFragmentShadingRate && capabilities_.hasFragmentShadingRate) {
        dynamicStates.push_back(VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR);
    }
    VkPipelineDynamicStateCreateInfo dynamicInfo{
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamicInfo.dynamicStateCount = static_cast<u32>(dynamicStates.size());
    dynamicInfo.pDynamicStates = dynamicStates.data();

    std::vector<VkFormat> vkColorFormats;
    vkColorFormats.reserve(desc.colorFormats.size());
    for (const Format f : desc.colorFormats) {
        vkColorFormats.push_back(toVkFormat(f));
    }

    VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    renderingInfo.viewMask = desc.viewMask;
    renderingInfo.colorAttachmentCount = static_cast<u32>(vkColorFormats.size());
    renderingInfo.pColorAttachmentFormats =
        vkColorFormats.empty() ? nullptr : vkColorFormats.data();
    renderingInfo.depthAttachmentFormat = toVkFormat(desc.depthFormat);
    if (hasStencilFormat(desc.depthFormat)) {
        renderingInfo.stencilAttachmentFormat = renderingInfo.depthAttachmentFormat;
    }

    VkGraphicsPipelineCreateInfo pipeInfo{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeInfo.pNext = &renderingInfo;
    pipeInfo.stageCount = static_cast<u32>(stages.size());
    pipeInfo.pStages = stages.data();
    pipeInfo.pVertexInputState = isMeshPipeline ? nullptr : &vertexInput;
    pipeInfo.pInputAssemblyState = isMeshPipeline ? nullptr : &inputAssembly;
    pipeInfo.pViewportState = &viewportState;
    pipeInfo.pRasterizationState = &raster;
    pipeInfo.pMultisampleState = &multisample;
    pipeInfo.pDepthStencilState = &depthStencil;
    pipeInfo.pColorBlendState = &colorBlend;
    pipeInfo.pDynamicState = &dynamicInfo;
    pipeInfo.layout = bindlessHeap_.pipelineLayout();
    pipeInfo.renderPass = VK_NULL_HANDLE; // Dynamic Rendering!

    VulkanPipeline p{};
    p.bindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    const VkResult res =
        vkCreateGraphicsPipelines(device_, pipelineCache_, 1u, &pipeInfo, allocationCallbacks(), &p.pipeline);
    if (res != VK_SUCCESS) {
        // Callers often go on without an optional pipeline; the driver's refusal is logged
        // so that the pass that renders nothing can be found (found on the Adreno driver, milestone 13).
        cyveyl::detail::log(LogLevel::Warning, "vkCreateGraphicsPipelines refused %s (VkResult %d)",
                            desc.debugName.c_str(), static_cast<int>(res));
        return vkErrorStatus(StatusCode::PipelineCreationFailed, res, "vkCreateGraphicsPipelines");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_PIPELINE, reinterpret_cast<u64>(p.pipeline),
                    desc.debugName);

    ResourceWriteLock lock(resourceMutex_);
    return pipelines_.insert(p);
}

Result<PipelineHandle> VulkanDevice::createRayTracingPipeline(const RayTracingPipelineDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.createRayTracingPipeline");
    if (!capabilities_.hasRayTracingPipeline || vkCreateRayTracingPipelinesKHR == nullptr ||
        vkGetRayTracingShaderGroupHandlesKHR == nullptr) {
        return Result<PipelineHandle>::error(
            StatusCode::UnsupportedFeature,
            "VK_KHR_ray_tracing_pipeline is not supported on this GPU");
    }
    if (!desc.rayGenShader.valid()) {
        return Result<PipelineHandle>::error(StatusCode::InvalidArgument,
                                             "RayTracingPipelineDesc requires a valid rayGenShader");
    }

    std::vector<VulkanShader> resolvedShaders;
    auto fetchShader = [&](ShaderHandle h) -> Result<u32> {
        const VulkanShader* s = shaders_.get(h);
        if (s == nullptr) {
            return Result<u32>::error(StatusCode::NotFound, "Invalid ray tracing ShaderHandle");
        }
        const u32 idx = static_cast<u32>(resolvedShaders.size());
        resolvedShaders.push_back(*s);
        return idx;
    };

    std::vector<VkRayTracingShaderGroupCreateInfoKHR> groups;
    u32 missCount = 0u;
    u32 hitCount = 0u;
    {
        ResourceReadLock lock(resourceMutex_);
        auto rgRes = fetchShader(desc.rayGenShader);
        if (!rgRes) {
            return rgRes.status();
        }
        VkRayTracingShaderGroupCreateInfoKHR rgGrp{
            VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
        rgGrp.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        rgGrp.generalShader = rgRes.value();
        rgGrp.closestHitShader = VK_SHADER_UNUSED_KHR;
        rgGrp.anyHitShader = VK_SHADER_UNUSED_KHR;
        rgGrp.intersectionShader = VK_SHADER_UNUSED_KHR;
        groups.push_back(rgGrp);

        for (const ShaderHandle mh : desc.missShaders) {
            auto mRes = fetchShader(mh);
            if (!mRes) {
                return mRes.status();
            }
            VkRayTracingShaderGroupCreateInfoKHR mGrp{
                VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
            mGrp.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
            mGrp.generalShader = mRes.value();
            mGrp.closestHitShader = VK_SHADER_UNUSED_KHR;
            mGrp.anyHitShader = VK_SHADER_UNUSED_KHR;
            mGrp.intersectionShader = VK_SHADER_UNUSED_KHR;
            groups.push_back(mGrp);
            ++missCount;
        }

        for (const auto& hg : desc.hitGroups) {
            VkRayTracingShaderGroupCreateInfoKHR hGrp{
                VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
            hGrp.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
            hGrp.generalShader = VK_SHADER_UNUSED_KHR;
            hGrp.closestHitShader = VK_SHADER_UNUSED_KHR;
            hGrp.anyHitShader = VK_SHADER_UNUSED_KHR;
            hGrp.intersectionShader = VK_SHADER_UNUSED_KHR;
            if (hg.closestHitShader.valid()) {
                auto chRes = fetchShader(hg.closestHitShader);
                if (!chRes) {
                    return chRes.status();
                }
                hGrp.closestHitShader = chRes.value();
            }
            if (hg.anyHitShader.valid()) {
                auto ahRes = fetchShader(hg.anyHitShader);
                if (!ahRes) {
                    return ahRes.status();
                }
                hGrp.anyHitShader = ahRes.value();
            }
            groups.push_back(hGrp);
            ++hitCount;
        }
    }

    auto toVkRtStage = [](ShaderStage s) -> VkShaderStageFlagBits {
        switch (s) {
        case ShaderStage::RayGen:
            return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
        case ShaderStage::AnyHit:
            return VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
        case ShaderStage::ClosestHit:
            return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        case ShaderStage::Miss:
            return VK_SHADER_STAGE_MISS_BIT_KHR;
        default:
            return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
        }
    };

    std::vector<VkPipelineShaderStageCreateInfo> stages(resolvedShaders.size());
    for (usize i = 0; i < resolvedShaders.size(); ++i) {
        stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stages[i].stage = toVkRtStage(resolvedShaders[i].stage);
        stages[i].module = resolvedShaders[i].module;
        stages[i].pName = resolvedShaders[i].entryPoint.c_str();
    }

    VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV clasPipeInfo{
        VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV};
    clasPipeInfo.allowClusterAccelerationStructure = VK_TRUE;

    VkRayTracingPipelineCreateInfoKHR pipeInfo{
        VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
    if (capabilities_.hasClusterAccelerationStructure) {
        pipeInfo.pNext = &clasPipeInfo;
    }
    if (capabilities_.hasOpacityMicromap) {
        pipeInfo.flags |= VK_PIPELINE_CREATE_RAY_TRACING_OPACITY_MICROMAP_BIT_EXT;
    }
    pipeInfo.stageCount = static_cast<u32>(stages.size());
    pipeInfo.pStages = stages.data();
    pipeInfo.groupCount = static_cast<u32>(groups.size());
    pipeInfo.pGroups = groups.data();
    pipeInfo.maxPipelineRayRecursionDepth =
        std::min(std::max(1u, desc.maxRecursionDepth), rtMaxRayRecursionDepth_);
    pipeInfo.layout = bindlessHeap_.pipelineLayout();

    VulkanPipeline p{};
    p.bindPoint = VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR;
    VkResult res = vkCreateRayTracingPipelinesKHR(device_, VK_NULL_HANDLE, pipelineCache_, 1u,
                                                  &pipeInfo, allocationCallbacks(), &p.pipeline);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::PipelineCreationFailed, res,
                             "vkCreateRayTracingPipelinesKHR");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_PIPELINE, reinterpret_cast<u64>(p.pipeline),
                    desc.debugName);

    // Fetch raw shader group handles and pack an aligned Shader Binding Table (SBT)
    const u32 groupCount = static_cast<u32>(groups.size());
    const u64 handleSize = rtShaderGroupHandleSize_;
    const u64 handleStride = alignUp(handleSize, rtShaderGroupHandleAlignment_);
    const u64 baseAlign = std::max<u64>(rtShaderGroupBaseAlignment_, 64ull);

    std::vector<u8> rawHandles(static_cast<usize>(groupCount) * static_cast<usize>(handleSize));
    res = vkGetRayTracingShaderGroupHandlesKHR(device_, p.pipeline, 0u, groupCount,
                                               rawHandles.size(), rawHandles.data());
    if (res != VK_SUCCESS) {
        vkDestroyPipeline(device_, p.pipeline, allocationCallbacks());
        return vkErrorStatus(StatusCode::PipelineCreationFailed, res,
                             "vkGetRayTracingShaderGroupHandlesKHR");
    }

    const u64 raygenSize = alignUp(handleStride, baseAlign);
    const u64 missOffset = raygenSize;
    const u64 missSize = (missCount > 0u) ? alignUp(missCount * handleStride, baseAlign) : 0ull;
    const u64 hitOffset = missOffset + missSize;
    const u64 hitSize = (hitCount > 0u) ? alignUp(hitCount * handleStride, baseAlign) : 0ull;
    const u64 sbtPayloadBytes = hitOffset + hitSize;

    BufferDesc sbtDesc{};
    sbtDesc.size = sbtPayloadBytes + baseAlign;
    sbtDesc.usage = BufferUsage::ShaderBindingTable | BufferUsage::ShaderDeviceAddress |
                    BufferUsage::TransferDst;
    sbtDesc.memory = MemoryUsage::CpuToGpu;
    sbtDesc.registerBindless = false;
    sbtDesc.debugName = desc.debugName + ".SBT";

    auto sbtRes = createBuffer(sbtDesc);
    if (!sbtRes) {
        vkDestroyPipeline(device_, p.pipeline, allocationCallbacks());
        return sbtRes.status();
    }
    p.sbtBuffer = sbtRes.value();

    const u64 rawAddr = getBufferDeviceAddress(p.sbtBuffer);
    const u64 alignedAddr = alignUp(rawAddr, baseAlign);
    const u64 startPad = alignedAddr - rawAddr;

    std::vector<u8> sbtCpu(static_cast<usize>(sbtPayloadBytes), 0u);
    // Group 0: RayGen
    std::memcpy(sbtCpu.data(), rawHandles.data(), static_cast<usize>(handleSize));
    // Miss groups
    for (u32 i = 0u; i < missCount; ++i) {
        std::memcpy(sbtCpu.data() + missOffset + static_cast<u64>(i) * handleStride,
                    rawHandles.data() + static_cast<u64>(1u + i) * handleSize,
                    static_cast<usize>(handleSize));
    }
    // Hit groups
    for (u32 i = 0u; i < hitCount; ++i) {
        std::memcpy(sbtCpu.data() + hitOffset + static_cast<u64>(i) * handleStride,
                    rawHandles.data() + static_cast<u64>(1u + missCount + i) * handleSize,
                    static_cast<usize>(handleSize));
    }

    Status upSt = uploadBuffer(p.sbtBuffer, sbtCpu.data(), sbtCpu.size(), startPad);
    if (!upSt.isOk()) {
        destroyBuffer(p.sbtBuffer);
        vkDestroyPipeline(device_, p.pipeline, allocationCallbacks());
        return upSt;
    }

    p.sbtRayGen = {alignedAddr, raygenSize, raygenSize};
    if (missCount > 0u) {
        p.sbtMiss = {alignedAddr + missOffset, handleStride, missSize};
    }
    if (hitCount > 0u) {
        p.sbtHit = {alignedAddr + hitOffset, handleStride, hitSize};
    }
    p.sbtCallable = {0ull, 0ull, 0ull};

    ResourceWriteLock lock(resourceMutex_);
    return pipelines_.insert(p);
}

void VulkanDevice::destroyPipeline(PipelineHandle handle) {
    VulkanPipeline removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!pipelines_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.sbtBuffer.valid()) {
        destroyBuffer(removed.sbtBuffer);
    }
    if (removed.pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device_, removed.pipeline, allocationCallbacks());
    }
}

Result<QueryPoolHandle> VulkanDevice::createTimestampQueryPool(u32 queryCount) {
    if (queryCount == 0u) {
        return Result<QueryPoolHandle>::error(StatusCode::InvalidArgument,
                                              "Query count must be > 0");
    }
    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = queryCount;

    VulkanQueryPool qp{};
    qp.queryCount = queryCount;
    const VkResult res = vkCreateQueryPool(device_, &info, allocationCallbacks(), &qp.pool);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vkCreateQueryPool");
    }

    ResourceWriteLock lock(resourceMutex_);
    return queryPools_.insert(qp);
}

void VulkanDevice::destroyQueryPool(QueryPoolHandle handle) {
    VulkanQueryPool removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!queryPools_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.pool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device_, removed.pool, allocationCallbacks());
    }
}

Result<std::vector<u64>> VulkanDevice::resolveTimestampQueries(QueryPoolHandle handle,
                                                               u32 firstQuery, u32 queryCount) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.resolveTimestampQueries");
    VulkanQueryPool qp{};
    {
        ResourceReadLock lock(resourceMutex_);
        const VulkanQueryPool* found = queryPools_.get(handle);
        if (found == nullptr) {
            return Result<std::vector<u64>>::error(StatusCode::NotFound,
                                                   "Invalid QueryPoolHandle");
        }
        qp = *found;
    }
    // Overflow-safe bounds check (firstQuery + queryCount may wrap in u32)
    if (queryCount == 0u || firstQuery >= qp.queryCount ||
        queryCount > qp.queryCount - firstQuery) {
        return Result<std::vector<u64>>::error(StatusCode::OutOfBounds,
                                               "Timestamp query range out of bounds");
    }

    // {value, availability} per query, without VK_QUERY_RESULT_WAIT_BIT: waiting for a query that
    // was reset and never written (its command list was not submitted) never returns.
    std::vector<u64> raw(static_cast<usize>(queryCount) * 2u, 0ull);
    const VkResult res = vkGetQueryPoolResults(
        device_, qp.pool, firstQuery, queryCount, raw.size() * sizeof(u64), raw.data(),
        2u * sizeof(u64), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    // VK_NOT_READY: some queries have no result; their availability word says which.
    if (res != VK_SUCCESS && res != VK_NOT_READY) {
        return vkErrorStatus(StatusCode::InternalError, res, "vkGetQueryPoolResults");
    }
    std::vector<u64> timestamps(queryCount, kUnavailableTimestamp);
    for (usize i = 0u; i < timestamps.size(); ++i) {
        if (raw[i * 2u + 1u] != 0ull) {
            timestamps[i] = raw[i * 2u];
        }
    }
    return timestamps;
}

bool VulkanDevice::isHostVisible(BufferHandle handle) const {
    const VulkanBuffer* b = getBuffer(handle);
    return b != nullptr && b->info.mappedData != nullptr;
}

Status VulkanDevice::waitDeviceWork() {
    if (Status st = flushOpenBatch(); !st.isOk()) {
        return st;
    }
    return waitTimeline(QueueType::Graphics, lastDeviceWork_.load(std::memory_order_acquire));
}

Result<AccelerationStructureHandle> VulkanDevice::createBlas(const BlasDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.createBlas");
    if (!capabilities_.hasRayQuery || vkCreateAccelerationStructureKHR == nullptr) {
        return Result<AccelerationStructureHandle>::error(
            StatusCode::UnsupportedFeature,
            "VK_KHR_acceleration_structure / VK_KHR_ray_query not supported on this GPU");
    }
    if (desc.geometries.empty()) {
        return Result<AccelerationStructureHandle>::error(StatusCode::InvalidArgument,
                                                          "BLAS requires at least one geometry");
    }

    DeviceLostNotifyScope lostScope(*this);

    const usize geomCount = desc.geometries.size();
    std::vector<VkAccelerationStructureGeometryKHR> vkGeoms;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    std::vector<u32> primCounts;
    std::vector<VkAccelerationStructureTrianglesOpacityMicromapEXT> ommLinks(geomCount);
    std::vector<std::vector<VkMicromapUsageEXT>> blasOmmUsageLists(geomCount);
    std::vector<BlasGeometryBuildState> geomStates(geomCount);
    std::vector<BufferHandle> tempBuffers;     // destroyed on every exit path
    std::vector<BufferHandle> ommIndexBuffers; // kept alive with the BLAS (needed by refits)
    VkMicromapEXT builtMicromap = VK_NULL_HANDLE;
    BufferHandle micromapStorageBuf{};
    VkAccelerationStructureKHR vkAs = VK_NULL_HANDLE;
    BufferHandle storageBuf{};
    std::vector<VkMicromapBuildInfoEXT> micromapBuilds;
    std::vector<std::vector<VkMicromapUsageEXT>> micromapBuildUsageLists;
    micromapBuildUsageLists.reserve(geomCount);

    vkGeoms.reserve(geomCount);
    ranges.reserve(geomCount);
    primCounts.reserve(geomCount);

    bool succeeded = false;
    // RAII cleanup: persistent objects are only released when the build fails; temporaries always.
    ScopeExit cleanupOnFailure([&]() {
        if (succeeded) {
            return;
        }
        // Retired, not destroyed: the build may be submitted, or recorded in the open batch.
        if (vkAs != VK_NULL_HANDLE) {
            retireNative([this, vkAs]() {
                vkDestroyAccelerationStructureKHR(device_, vkAs, allocationCallbacks());
            });
        }
        if (storageBuf.valid()) {
            retireBuffer(storageBuf);
        }
        if (builtMicromap != VK_NULL_HANDLE && vkDestroyMicromapEXT != nullptr) {
            retireNative([this, builtMicromap]() {
                vkDestroyMicromapEXT(device_, builtMicromap, allocationCallbacks());
            });
        }
        if (micromapStorageBuf.valid()) {
            retireBuffer(micromapStorageBuf);
        }
        for (const BufferHandle b : ommIndexBuffers) {
            retireBuffer(b);
        }
    });
    ScopeExit cleanupTemps([&]() {
        for (const BufferHandle b : tempBuffers) {
            retireBuffer(b);
        }
    });

    for (usize gi = 0; gi < geomCount; ++gi) {
        const auto& g = desc.geometries[gi];
        const u64 vAddr = getBufferDeviceAddress(g.vertexBuffer);
        const u64 iAddr = getBufferDeviceAddress(g.indexBuffer);
        if (vAddr == 0ull || iAddr == 0ull || g.vertexCount == 0u || g.triangleCount == 0u) {
            return Result<AccelerationStructureHandle>::error(
                StatusCode::InvalidArgument, "Invalid vertex/index buffer in BlasGeometryInput");
        }
        VkAccelerationStructureGeometryKHR vg{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        vg.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        vg.flags = g.opaque ? static_cast<VkGeometryFlagsKHR>(VK_GEOMETRY_OPAQUE_BIT_KHR) : 0u;
        vg.geometry.triangles.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        vg.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        vg.geometry.triangles.vertexData.deviceAddress = vAddr + g.vertexOffset;
        vg.geometry.triangles.vertexStride = g.vertexStride;
        vg.geometry.triangles.maxVertex = g.vertexCount - 1u;
        vg.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
        vg.geometry.triangles.indexData.deviceAddress = iAddr + g.indexOffset;

        // Optional VK_EXT_opacity_micromap attachment from Cyprisme OmmData
        if (capabilities_.hasOpacityMicromap && g.omm.enabled &&
            g.omm.triangleOmmIndices.size() >= g.triangleCount && vkCreateMicromapEXT != nullptr &&
            vkGetMicromapBuildSizesEXT != nullptr && vkCmdBuildMicromapsEXT != nullptr &&
            builtMicromap == VK_NULL_HANDLE) {
            vg.flags = 0u; // Let OMM micro-triangle opacity states govern opaque/transparent hits

            // Upload per-triangle i32 OMM index array (persistent: referenced again by refits)
            BufferDesc idxBufDesc{};
            idxBufDesc.size = alignUp(static_cast<u64>(g.triangleCount) * sizeof(i32), 16ull);
            idxBufDesc.usage = BufferUsage::AccelerationStructureBuildInput |
                               BufferUsage::ShaderDeviceAddress | BufferUsage::TransferDst;
            idxBufDesc.memory = MemoryUsage::CpuToGpu;
            idxBufDesc.registerBindless = false;
            idxBufDesc.debugName = desc.debugName + ".OmmTriIndices";
            auto ommIdxRes = createBuffer(idxBufDesc);
            if (!ommIdxRes) {
                return ommIdxRes.status();
            }
            ommIndexBuffers.push_back(ommIdxRes.value());
            Status upSt = uploadBuffer(ommIdxRes.value(), g.omm.triangleOmmIndices.data(),
                                       static_cast<u64>(g.triangleCount) * sizeof(i32));
            if (!upSt.isOk()) {
                return upSt;
            }

            // Tally BLAS OMM usage counts for non-special triangle references (>= 0)
            auto addUsage = [](std::vector<VkMicromapUsageEXT>& list, u32 level, u32 fmt) {
                for (auto& u : list) {
                    if (u.subdivisionLevel == level && u.format == fmt) {
                        ++u.count;
                        return;
                    }
                }
                list.push_back(VkMicromapUsageEXT{1u, level, fmt});
            };

            auto& blasUsages = blasOmmUsageLists[gi];
            for (u32 t = 0u; t < g.triangleCount; ++t) {
                const i32 ref = g.omm.triangleOmmIndices[t];
                if (ref >= 0 && static_cast<usize>(ref) < g.omm.entries.size()) {
                    const auto& ent = g.omm.entries[static_cast<usize>(ref)];
                    addUsage(blasUsages, ent.subdivisionLevel, ent.format);
                }
            }

            if (!g.omm.entries.empty() && !g.omm.micromapArrayData.empty()) {
                std::vector<VkMicromapTriangleEXT> vkTris(g.omm.entries.size());
                std::vector<VkMicromapUsageEXT> buildUsages;
                for (usize ei = 0; ei < g.omm.entries.size(); ++ei) {
                    vkTris[ei].dataOffset = g.omm.entries[ei].dataOffset;
                    vkTris[ei].subdivisionLevel = g.omm.entries[ei].subdivisionLevel;
                    vkTris[ei].format = g.omm.entries[ei].format;
                    addUsage(buildUsages, vkTris[ei].subdivisionLevel, vkTris[ei].format);
                }

                BufferDesc dataBufDesc{};
                dataBufDesc.size = alignUp(std::max<u64>(256ull, g.omm.micromapArrayData.size()),
                                           256ull);
                dataBufDesc.usage = BufferUsage::MicromapBuildInput |
                                    BufferUsage::ShaderDeviceAddress | BufferUsage::TransferDst;
                dataBufDesc.memory = MemoryUsage::CpuToGpu;
                dataBufDesc.registerBindless = false;
                dataBufDesc.debugName = desc.debugName + ".OmmRawData";
                auto dataBufRes = createBuffer(dataBufDesc);
                if (dataBufRes) {
                    tempBuffers.push_back(dataBufRes.value());
                }

                BufferDesc triBufDesc{};
                triBufDesc.size =
                    alignUp(vkTris.size() * sizeof(VkMicromapTriangleEXT), 256ull);
                triBufDesc.usage = BufferUsage::MicromapBuildInput |
                                   BufferUsage::ShaderDeviceAddress | BufferUsage::TransferDst;
                triBufDesc.memory = MemoryUsage::CpuToGpu;
                triBufDesc.registerBindless = false;
                triBufDesc.debugName = desc.debugName + ".OmmEntries";
                auto triBufRes = createBuffer(triBufDesc);
                if (triBufRes) {
                    tempBuffers.push_back(triBufRes.value());
                }

                if (!dataBufRes || !triBufRes) {
                    return Status::error(StatusCode::AllocationFailed,
                                         "Failed to allocate OMM build input buffers");
                }
                Status dataUp = uploadBuffer(dataBufRes.value(), g.omm.micromapArrayData.data(),
                                             g.omm.micromapArrayData.size());
                if (!dataUp.isOk()) {
                    return dataUp;
                }
                Status triUp = uploadBuffer(triBufRes.value(), vkTris.data(),
                                            vkTris.size() * sizeof(VkMicromapTriangleEXT));
                if (!triUp.isOk()) {
                    return triUp;
                }

                micromapBuildUsageLists.push_back(std::move(buildUsages));
                VkMicromapBuildInfoEXT mmBuild{VK_STRUCTURE_TYPE_MICROMAP_BUILD_INFO_EXT};
                mmBuild.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
                mmBuild.flags = VK_BUILD_MICROMAP_PREFER_FAST_TRACE_BIT_EXT;
                mmBuild.mode = VK_BUILD_MICROMAP_MODE_BUILD_EXT;
                mmBuild.usageCountsCount = static_cast<u32>(micromapBuildUsageLists.back().size());
                mmBuild.pUsageCounts = micromapBuildUsageLists.back().data();
                mmBuild.data.deviceAddress = getBufferDeviceAddress(dataBufRes.value());
                mmBuild.triangleArray.deviceAddress = getBufferDeviceAddress(triBufRes.value());
                mmBuild.triangleArrayStride = sizeof(VkMicromapTriangleEXT);

                VkMicromapBuildSizesInfoEXT mmSizes{
                    VK_STRUCTURE_TYPE_MICROMAP_BUILD_SIZES_INFO_EXT};
                vkGetMicromapBuildSizesEXT(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                           &mmBuild, &mmSizes);

                BufferDesc mmStoreDesc{};
                mmStoreDesc.size = alignUp(std::max<u64>(256ull, mmSizes.micromapSize), 256ull);
                mmStoreDesc.usage =
                    BufferUsage::MicromapStorage | BufferUsage::ShaderDeviceAddress;
                mmStoreDesc.memory = MemoryUsage::GpuOnly;
                mmStoreDesc.registerBindless = false;
                mmStoreDesc.debugName = desc.debugName + ".OmmStorage";
                auto mmStoreRes = createBuffer(mmStoreDesc);
                if (!mmStoreRes) {
                    return mmStoreRes.status();
                }
                micromapStorageBuf = mmStoreRes.value();

                const VulkanBuffer* mmStoreVk = getBuffer(micromapStorageBuf);
                if (mmStoreVk == nullptr) {
                    return Status::error(StatusCode::InternalError, "OMM storage buffer lost");
                }
                VkMicromapCreateInfoEXT mmCreate{VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT};
                mmCreate.buffer = mmStoreVk->buffer;
                mmCreate.offset = 0ull;
                mmCreate.size = mmSizes.micromapSize;
                mmCreate.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
                const VkResult mmRes =
                    vkCreateMicromapEXT(device_, &mmCreate, allocationCallbacks(), &builtMicromap);
                if (mmRes != VK_SUCCESS) {
                    builtMicromap = VK_NULL_HANDLE;
                    return vkErrorStatus(StatusCode::AllocationFailed, mmRes,
                                         "vkCreateMicromapEXT");
                }
                setVkObjectName(device_, VK_OBJECT_TYPE_MICROMAP_EXT,
                                reinterpret_cast<u64>(builtMicromap), desc.debugName + ".OMM");

                BufferDesc mmScratchDesc{};
                mmScratchDesc.size =
                    alignUp(std::max<u64>(256ull, mmSizes.buildScratchSize) + 256ull, 256ull);
                mmScratchDesc.usage = BufferUsage::Storage | BufferUsage::ShaderDeviceAddress;
                mmScratchDesc.memory = MemoryUsage::GpuOnly;
                mmScratchDesc.registerBindless = false;
                mmScratchDesc.debugName = desc.debugName + ".OmmScratch";
                auto mmScratchRes = createBuffer(mmScratchDesc);
                if (!mmScratchRes) {
                    return mmScratchRes.status();
                }
                tempBuffers.push_back(mmScratchRes.value());
                mmBuild.dstMicromap = builtMicromap;
                mmBuild.scratchData.deviceAddress =
                    alignUp(getBufferDeviceAddress(mmScratchRes.value()), 256ull);
                micromapBuilds.push_back(mmBuild);
            }

            auto& ommLink = ommLinks[gi];
            ommLink.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT;
            ommLink.pNext = nullptr;
            ommLink.indexType = VK_INDEX_TYPE_UINT32;
            ommLink.indexBuffer.deviceAddress = getBufferDeviceAddress(ommIdxRes.value());
            ommLink.indexStride = sizeof(i32);
            ommLink.baseTriangle = 0u;
            ommLink.usageCountsCount = static_cast<u32>(blasUsages.size());
            ommLink.pUsageCounts = blasUsages.empty() ? nullptr : blasUsages.data();
            ommLink.micromap = builtMicromap;
            vg.geometry.triangles.pNext = &ommLink;

            geomStates[gi].hasOmm = true;
            geomStates[gi].ommIndexAddress = ommLink.indexBuffer.deviceAddress;
            geomStates[gi].micromap = builtMicromap;
            geomStates[gi].ommUsages = blasUsages;
        }

        geomStates[gi].flags = vg.flags;
        geomStates[gi].primitiveCount = g.triangleCount;
        geomStates[gi].maxVertex = g.vertexCount - 1u;

        vkGeoms.push_back(vg);

        VkAccelerationStructureBuildRangeInfoKHR r{};
        r.primitiveCount = g.triangleCount;
        ranges.push_back(r);
        primCounts.push_back(g.triangleCount);
    }

    VkBuildAccelerationStructureFlagsKHR flags =
        desc.preferFastTrace ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                             : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    if (desc.allowUpdate) {
        flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    }

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags = flags;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = static_cast<u32>(vkGeoms.size());
    buildInfo.pGeometries = vkGeoms.data();

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &buildInfo, primCounts.data(), &sizeInfo);

    BufferDesc storageDesc{};
    storageDesc.size = alignUp(sizeInfo.accelerationStructureSize, 256ull);
    storageDesc.usage =
        BufferUsage::AccelerationStructureStorage | BufferUsage::ShaderDeviceAddress;
    storageDesc.memory = MemoryUsage::GpuOnly;
    storageDesc.registerBindless = false;
    storageDesc.debugName = desc.debugName + ".Storage";
    auto storageRes = createBuffer(storageDesc);
    if (!storageRes) {
        return storageRes.status();
    }
    storageBuf = storageRes.value();

    const VulkanBuffer* storageVk = getBuffer(storageBuf);
    if (storageVk == nullptr) {
        return Status::error(StatusCode::InternalError, "BLAS storage buffer lost");
    }
    VkAccelerationStructureCreateInfoKHR createInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    createInfo.buffer = storageVk->buffer;
    createInfo.offset = 0ull;
    createInfo.size = sizeInfo.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

    const VkResult res = vkCreateAccelerationStructureKHR(device_, &createInfo, allocationCallbacks(), &vkAs);
    if (res != VK_SUCCESS) {
        vkAs = VK_NULL_HANDLE;
        return vkErrorStatus(StatusCode::AllocationFailed, res,
                             "vkCreateAccelerationStructureKHR(BLAS)");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR,
                    reinterpret_cast<u64>(vkAs), desc.debugName);

    Status built = runDeviceWork([&](DeviceWork& work) -> Status {
        auto cmdRes = beginBuild(work, sizeInfo.buildScratchSize);
        if (!cmdRes) {
            return cmdRes.status();
        }
        buildInfo.dstAccelerationStructure = vkAs;
        buildInfo.scratchData.deviceAddress = cmdRes.value();
        auto* vkCmd = static_cast<VulkanCommandList*>(work.cmd.get());
        if (!micromapBuilds.empty()) {
            vkCmdBuildMicromapsEXT(vkCmd->vkCommandBuffer(),
                                   static_cast<u32>(micromapBuilds.size()), micromapBuilds.data());
            VkMemoryBarrier2 mmBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mmBarrier.srcStageMask = VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT;
            mmBarrier.srcAccessMask = VK_ACCESS_2_MICROMAP_WRITE_BIT_EXT;
            mmBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            mmBarrier.dstAccessMask = VK_ACCESS_2_MICROMAP_READ_BIT_EXT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers = &mmBarrier;
            vkCmdPipelineBarrier2(vkCmd->vkCommandBuffer(), &dep);
        }
        const VkAccelerationStructureBuildRangeInfoKHR* pRange = ranges.data();
        vkCmdBuildAccelerationStructuresKHR(vkCmd->vkCommandBuffer(), 1u, &buildInfo, &pRange);
        return Status::ok();
    });
    if (built.isOk() && readsHostMemory(desc)) {
        built = waitDeviceWork();
    }
    if (!built.isOk()) {
        return built;
    }

    VkAccelerationStructureDeviceAddressInfoKHR addrInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    addrInfo.accelerationStructure = vkAs;
    const u64 asAddr = vkGetAccelerationStructureDeviceAddressKHR(device_, &addrInfo);

    VulkanAccelerationStructure out{};
    out.handle = vkAs;
    out.storageBuffer = storageBuf;
    out.micromap = builtMicromap;
    out.micromapStorageBuffer = micromapStorageBuf;
    out.deviceAddress = asAddr;
    out.isTlas = false;
    out.allowUpdate = desc.allowUpdate;
    out.buildFlags = flags;
    out.geometries = std::move(geomStates);
    out.ommIndexBuffers = ommIndexBuffers;

    succeeded = true;
    ResourceWriteLock lock(resourceMutex_);
    return accelStructs_.insert(std::move(out));
}

Result<AccelerationStructureHandle> VulkanDevice::createClasBlas(const ClasBlasDesc& desc) {
    if (!capabilities_.hasClusterAccelerationStructure ||
        vkGetClusterAccelerationStructureBuildSizesNV == nullptr ||
        vkCmdBuildClusterAccelerationStructureIndirectNV == nullptr) {
        return Result<AccelerationStructureHandle>::error(
            StatusCode::UnsupportedFeature,
            "VK_NV_cluster_acceleration_structure not supported on this GPU");
    }
    if (desc.clusters.empty()) {
        return Result<AccelerationStructureHandle>::error(StatusCode::InvalidArgument,
                                                          "ClasBlasDesc requires >= 1 cluster");
    }
    const u64 vBaseAddr = getBufferDeviceAddress(desc.vertexBuffer);
    const u64 iBaseAddr = getBufferDeviceAddress(desc.indexBuffer);
    if (vBaseAddr == 0ull || iBaseAddr == 0ull) {
        return Result<AccelerationStructureHandle>::error(
            StatusCode::InvalidArgument, "Invalid vertex/index buffer in ClasBlasDesc");
    }

    const u32 clusterCount = static_cast<u32>(desc.clusters.size());
    if (clusterCount - 1u > capabilities_.maxClusterGeometryIndex) {
        return Result<AccelerationStructureHandle>::error(
            StatusCode::UnsupportedFeature,
            "Cluster count exceeds maxClusterGeometryIndex for hardware CLAS");
    }

    u32 maxVerts = 0u;
    u32 maxTris = 0u;
    u32 totalVerts = 0u;
    u32 totalTris = 0u;
    for (const auto& c : desc.clusters) {
        if (c.vertexCount == 0u || c.triangleCount == 0u ||
            c.vertexCount > clasMaxVerticesPerCluster_ ||
            c.triangleCount > clasMaxTrianglesPerCluster_) {
            return Result<AccelerationStructureHandle>::error(
                StatusCode::InvalidArgument, "Cluster vertex/triangle count exceeds CLAS limits");
        }
        maxVerts = std::max(maxVerts, c.vertexCount);
        maxTris = std::max(maxTris, c.triangleCount);
        totalVerts += c.vertexCount;
        totalTris += c.triangleCount;
    }

    const VkBuildAccelerationStructureFlagsKHR buildFlags =
        desc.preferFastTrace ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                             : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;

    // Step 1: Query sizes for Triangle Cluster build (OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV)
    VkClusterAccelerationStructureTriangleClusterInputNV triClusterInput{
        VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV};
    triClusterInput.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triClusterInput.maxGeometryIndexValue = clusterCount - 1u;
    triClusterInput.maxClusterUniqueGeometryCount = 1u;
    triClusterInput.maxClusterTriangleCount = maxTris;
    triClusterInput.maxClusterVertexCount = maxVerts;
    triClusterInput.maxTotalTriangleCount = totalTris;
    triClusterInput.maxTotalVertexCount = totalVerts;
    triClusterInput.minPositionTruncateBitCount = 0u;

    VkClusterAccelerationStructureInputInfoNV clusterInputInfo{
        VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
    clusterInputInfo.maxAccelerationStructureCount = clusterCount;
    clusterInputInfo.flags = buildFlags;
    clusterInputInfo.opType =
        VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV;
    clusterInputInfo.opMode =
        VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
    clusterInputInfo.opInput.pTriangleClusters = &triClusterInput;

    VkAccelerationStructureBuildSizesInfoKHR clusterSizeInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetClusterAccelerationStructureBuildSizesNV(device_, &clusterInputInfo, &clusterSizeInfo);

    // Step 2: Query sizes for Cluster Bottom Level build (OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV)
    VkClusterAccelerationStructureClustersBottomLevelInputNV blasClusterInput{
        VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV};
    blasClusterInput.maxTotalClusterCount = clusterCount;
    blasClusterInput.maxClusterCountPerAccelerationStructure = clusterCount;

    VkClusterAccelerationStructureInputInfoNV blasInputInfo{
        VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
    blasInputInfo.maxAccelerationStructureCount = 1u;
    blasInputInfo.flags = buildFlags;
    blasInputInfo.opType =
        VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
    // At an address given by the host: an implicit one would have to be read back after the build.
    blasInputInfo.opMode =
        VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV;
    blasInputInfo.opInput.pClustersBottomLevel = &blasClusterInput;

    VkAccelerationStructureBuildSizesInfoKHR blasSizeInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetClusterAccelerationStructureBuildSizesNV(device_, &blasInputInfo, &blasSizeInfo);

    // Allocate persistent CLAS cluster storage + persistent CLAS BLAS storage
    BufferDesc clusterStoreDesc{};
    clusterStoreDesc.size = alignUp(
        std::max<u64>(256ull, clusterSizeInfo.accelerationStructureSize) + clasClusterByteAlignment_,
        clasClusterByteAlignment_);
    clusterStoreDesc.usage =
        BufferUsage::AccelerationStructureStorage | BufferUsage::ShaderDeviceAddress;
    clusterStoreDesc.memory = MemoryUsage::GpuOnly;
    clusterStoreDesc.registerBindless = false;
    clusterStoreDesc.debugName = desc.debugName + ".ClasClusters";
    auto clusterStoreRes = createBuffer(clusterStoreDesc);

    BufferDesc blasStoreDesc{};
    blasStoreDesc.size = alignUp(
        std::max<u64>(256ull, blasSizeInfo.accelerationStructureSize) +
            clasBottomLevelByteAlignment_,
        clasBottomLevelByteAlignment_);
    blasStoreDesc.usage =
        BufferUsage::AccelerationStructureStorage | BufferUsage::ShaderDeviceAddress;
    blasStoreDesc.memory = MemoryUsage::GpuOnly;
    blasStoreDesc.registerBindless = false;
    blasStoreDesc.debugName = desc.debugName + ".ClasBlas";
    auto blasStoreRes = createBuffer(blasStoreDesc);

    if (!clusterStoreRes || !blasStoreRes) {
        if (clusterStoreRes) destroyBuffer(clusterStoreRes.value());
        if (blasStoreRes) destroyBuffer(blasStoreRes.value());
        return Status::error(StatusCode::AllocationFailed, "Failed to allocate CLAS storage");
    }

    std::vector<BufferHandle> temps;
    auto makeTemp = [&](u64 sz, BufferUsage usage, MemoryUsage mem,
                        const char* name) -> Result<BufferHandle> {
        BufferDesc bd{};
        bd.size = alignUp(std::max<u64>(256ull, sz), 256ull);
        bd.usage = usage | BufferUsage::ShaderDeviceAddress;
        bd.memory = mem;
        bd.registerBindless = false;
        bd.debugName = name;
        auto r = createBuffer(bd);
        if (r) {
            temps.push_back(r.value());
        }
        return r;
    };
    auto cleanupAll = [&](bool destroyPersistent) {
        for (const auto b : temps) {
            retireBuffer(b);
        }
        temps.clear();
        if (destroyPersistent) {
            retireBuffer(clusterStoreRes.value());
            retireBuffer(blasStoreRes.value());
        }
    };

    const u64 scratchBytes =
        std::max(clusterSizeInfo.buildScratchSize, blasSizeInfo.buildScratchSize) +
        clasScratchByteAlignment_;
    auto scratchBuf =
        makeTemp(scratchBytes, BufferUsage::Storage, MemoryUsage::GpuOnly, "Cyveyl.ClasScratch");
    auto clusterAddrsBuf =
        makeTemp(static_cast<u64>(clusterCount) * sizeof(u64),
                 BufferUsage::Storage | BufferUsage::AccelerationStructureBuildInput,
                 MemoryUsage::GpuOnly, "Cyveyl.ClasClusterAddrs");
    auto clusterSizesBuf = makeTemp(static_cast<u64>(clusterCount) * sizeof(u32),
                                    BufferUsage::Storage, MemoryUsage::GpuOnly,
                                    "Cyveyl.ClasClusterSizes");
    auto clusterInfosBuf =
        makeTemp(static_cast<u64>(clusterCount) *
                     sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV),
                 BufferUsage::AccelerationStructureBuildInput | BufferUsage::TransferDst,
                 MemoryUsage::CpuToGpu, "Cyveyl.ClasClusterInfos");
    auto countsBuf = makeTemp(64ull,
                              BufferUsage::AccelerationStructureBuildInput |
                                  BufferUsage::TransferDst,
                              MemoryUsage::CpuToGpu, "Cyveyl.ClasCounts");
    auto blasInfoBuf =
        makeTemp(sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV),
                 BufferUsage::AccelerationStructureBuildInput | BufferUsage::TransferDst,
                 MemoryUsage::CpuToGpu, "Cyveyl.ClasBlasInfo");
    auto blasAddrBuf = makeTemp(64ull,
                                BufferUsage::AccelerationStructureBuildInput | BufferUsage::Storage,
                                MemoryUsage::CpuToGpu, "Cyveyl.ClasBlasAddr");
    auto blasSizeOutBuf = makeTemp(64ull, BufferUsage::Storage, MemoryUsage::GpuOnly,
                                   "Cyveyl.ClasBlasSizeOut");

    if (!scratchBuf || !clusterAddrsBuf || !clusterSizesBuf || !clusterInfosBuf || !countsBuf ||
        !blasInfoBuf || !blasAddrBuf || !blasSizeOutBuf) {
        cleanupAll(true);
        return Status::error(StatusCode::AllocationFailed, "Failed to allocate CLAS build buffers");
    }

    const u32 idxTypeFlag = (desc.indexStrideBytes == 1u)
                                ? VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV
                                : (desc.indexStrideBytes == 2u
                                       ? VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_16BIT_NV
                                       : VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_32BIT_NV);

    std::vector<VkClusterAccelerationStructureBuildTriangleClusterInfoNV> vkClusterInfos(
        clusterCount);
    for (u32 c = 0u; c < clusterCount; ++c) {
        const auto& cl = desc.clusters[c];
        auto& dst = vkClusterInfos[c];
        dst = {};
        dst.clusterID = cl.clusterId;
        dst.clusterFlags = 0u;
        dst.triangleCount = cl.triangleCount;
        dst.vertexCount = cl.vertexCount;
        dst.positionTruncateBitCount = 0u;
        dst.indexType = idxTypeFlag;
        dst.opacityMicromapIndexType = 0u;
        dst.baseGeometryIndexAndGeometryFlags.geometryIndex = c;
        dst.baseGeometryIndexAndGeometryFlags.geometryFlags =
            cl.opaque ? static_cast<u32>(VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV) : 0u;
        dst.indexBufferStride = static_cast<u16>(desc.indexStrideBytes);
        dst.vertexBufferStride = static_cast<u16>(desc.vertexStride);
        dst.indexBuffer = iBaseAddr + static_cast<u64>(cl.triangleOffset) * desc.indexStrideBytes;
        dst.vertexBuffer = vBaseAddr + static_cast<u64>(cl.vertexOffset) * desc.vertexStride;
    }
    // A failed upload would have the GPU build from uninitialized cluster infos and counts.
    Status inputSt =
        uploadBuffer(clusterInfosBuf.value(), vkClusterInfos.data(),
                     vkClusterInfos.size() *
                         sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV));

    const u32 countsData[2] = {clusterCount, 1u};
    if (inputSt.isOk()) {
        inputSt = uploadBuffer(countsBuf.value(), countsData, sizeof(countsData));
    }

    VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV blasInfo{};
    blasInfo.clusterReferencesCount = clusterCount;
    blasInfo.clusterReferencesStride = sizeof(u64);
    blasInfo.clusterReferences = getBufferDeviceAddress(clusterAddrsBuf.value());
    if (inputSt.isOk()) {
        inputSt = uploadBuffer(blasInfoBuf.value(), &blasInfo, sizeof(blasInfo));
    }
    const u64 blasStoreAddr =
        alignUp(getBufferDeviceAddress(blasStoreRes.value()), clasBottomLevelByteAlignment_);
    if (inputSt.isOk()) {
        inputSt = uploadBuffer(blasAddrBuf.value(), &blasStoreAddr, sizeof(blasStoreAddr));
    }
    if (!inputSt.isOk()) {
        cleanupAll(true);
        return inputSt;
    }

    const u64 scratchAddr =
        alignUp(getBufferDeviceAddress(scratchBuf.value()), clasScratchByteAlignment_);
    const u64 clusterStoreAddr =
        alignUp(getBufferDeviceAddress(clusterStoreRes.value()), clasClusterByteAlignment_);
    const u64 countsBaseAddr = getBufferDeviceAddress(countsBuf.value());

    VkClusterAccelerationStructureCommandsInfoNV cmdCluster{
        VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
    cmdCluster.input = clusterInputInfo;
    cmdCluster.dstImplicitData = clusterStoreAddr;
    cmdCluster.scratchData = scratchAddr;
    cmdCluster.dstAddressesArray = {getBufferDeviceAddress(clusterAddrsBuf.value()), sizeof(u64),
                                    static_cast<u64>(clusterCount) * sizeof(u64)};
    cmdCluster.dstSizesArray = {getBufferDeviceAddress(clusterSizesBuf.value()), sizeof(u32),
                                static_cast<u64>(clusterCount) * sizeof(u32)};
    cmdCluster.srcInfosArray = {
        getBufferDeviceAddress(clusterInfosBuf.value()),
        sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV),
        static_cast<u64>(clusterCount) *
            sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV)};
    cmdCluster.srcInfosCount = countsBaseAddr;
    cmdCluster.addressResolutionFlags =
        VK_CLUSTER_ACCELERATION_STRUCTURE_ADDRESS_RESOLUTION_NONE_NV;

    VkClusterAccelerationStructureCommandsInfoNV cmdBlas{
        VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
    cmdBlas.input = blasInputInfo;
    cmdBlas.scratchData = scratchAddr;
    cmdBlas.dstAddressesArray = {getBufferDeviceAddress(blasAddrBuf.value()), sizeof(u64),
                                 sizeof(u64)};
    cmdBlas.dstSizesArray = {getBufferDeviceAddress(blasSizeOutBuf.value()), sizeof(u32),
                             sizeof(u32)};
    cmdBlas.srcInfosArray = {getBufferDeviceAddress(blasInfoBuf.value()),
                             sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV),
                             sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV)};
    cmdBlas.srcInfosCount = countsBaseAddr + sizeof(u32);
    cmdBlas.addressResolutionFlags = VK_CLUSTER_ACCELERATION_STRUCTURE_ADDRESS_RESOLUTION_NONE_NV;

    Status built = runDeviceWork([&](DeviceWork& work) -> Status {
        if (Status st = beginDeviceWork(work); !st.isOk()) {
            return st;
        }
        deviceWorkBarrier(*work.cmd); // the uploads of this batch
        work.writtenBuffers.clear();
        auto* vkCmd = static_cast<VulkanCommandList*>(work.cmd.get());
        vkCmdBuildClusterAccelerationStructureIndirectNV(vkCmd->vkCommandBuffer(), &cmdCluster);

        VkMemoryBarrier2 clasBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        clasBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        clasBarrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        clasBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        clasBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &clasBarrier;
        vkCmdPipelineBarrier2(vkCmd->vkCommandBuffer(), &dep);

        vkCmdBuildClusterAccelerationStructureIndirectNV(vkCmd->vkCommandBuffer(), &cmdBlas);

        return Status::ok();
    });
    if (built.isOk() && (isHostVisible(desc.vertexBuffer) || isHostVisible(desc.indexBuffer))) {
        built = waitDeviceWork();
    }
    cleanupAll(!built.isOk());
    if (!built.isOk()) {
        return built;
    }

    VulkanAccelerationStructure out{};
    out.handle = VK_NULL_HANDLE;
    out.storageBuffer = blasStoreRes.value();
    out.clasClustersStorageBuffer = clusterStoreRes.value();
    out.deviceAddress = blasStoreAddr;
    out.isTlas = false;
    out.isClas = true;
    out.allowUpdate = false;

    ResourceWriteLock lock(resourceMutex_);
    return accelStructs_.insert(out);
}

Status VulkanDevice::refitBlas(AccelerationStructureHandle blas, const BlasDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.refitBlas");
    if (!capabilities_.hasRayQuery || vkCmdBuildAccelerationStructuresKHR == nullptr) {
        return Status::error(StatusCode::UnsupportedFeature, "RT not supported");
    }
    VulkanAccelerationStructure target{};
    {
        ResourceReadLock lock(resourceMutex_);
        const auto* found = accelStructs_.get(blas);
        if (found == nullptr || found->isTlas) {
            return Status::error(StatusCode::NotFound, "Invalid BLAS handle");
        }
        if (found->isClas || found->handle == VK_NULL_HANDLE) {
            return Status::error(StatusCode::InvalidArgument,
                                 "refitBlas is not supported on cluster (CLAS) BLAS");
        }
        if (!found->allowUpdate ||
            (found->buildFlags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) == 0u) {
            return Status::error(StatusCode::InvalidArgument,
                                 "refitBlas: BLAS was not built with allowUpdate=true");
        }
        target = *found;
    }

    // An update must replay the original build exactly: same geometry count, primitive counts,
    // maxVertex, geometry flags, build flags and opacity micromap attachments.
    if (desc.geometries.size() != target.geometries.size()) {
        return Status::error(StatusCode::InvalidArgument,
                             "refitBlas: geometry count differs from the original build (" +
                                 std::to_string(desc.geometries.size()) + " vs " +
                                 std::to_string(target.geometries.size()) + ")");
    }

    const usize geomCount = desc.geometries.size();
    std::vector<VkAccelerationStructureGeometryKHR> vkGeoms(geomCount);
    std::vector<VkAccelerationStructureTrianglesOpacityMicromapEXT> ommLinks(geomCount);
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges(geomCount);
    std::vector<u32> primCounts(geomCount);
    for (usize gi = 0; gi < geomCount; ++gi) {
        const auto& g = desc.geometries[gi];
        const BlasGeometryBuildState& st = target.geometries[gi];
        if (g.triangleCount != st.primitiveCount || g.vertexCount == 0u ||
            g.vertexCount - 1u != st.maxVertex) {
            return Status::error(StatusCode::InvalidArgument,
                                 "refitBlas: geometry " + std::to_string(gi) +
                                     " triangle/vertex count differs from the original build");
        }
        const u64 vAddr = getBufferDeviceAddress(g.vertexBuffer);
        const u64 iAddr = getBufferDeviceAddress(g.indexBuffer);
        if (vAddr == 0ull || iAddr == 0ull) {
            return Status::error(StatusCode::InvalidArgument,
                                 "refitBlas: invalid vertex/index buffer in geometry " +
                                     std::to_string(gi));
        }

        VkAccelerationStructureGeometryKHR& vg = vkGeoms[gi];
        vg = VkAccelerationStructureGeometryKHR{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        vg.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        vg.flags = st.flags;
        vg.geometry.triangles.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        vg.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        vg.geometry.triangles.vertexData.deviceAddress = vAddr + g.vertexOffset;
        vg.geometry.triangles.vertexStride = g.vertexStride;
        vg.geometry.triangles.maxVertex = st.maxVertex;
        vg.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
        vg.geometry.triangles.indexData.deviceAddress = iAddr + g.indexOffset;
        if (st.hasOmm) {
            auto& link = ommLinks[gi];
            link.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT;
            link.pNext = nullptr;
            link.indexType = VK_INDEX_TYPE_UINT32;
            link.indexBuffer.deviceAddress = st.ommIndexAddress;
            link.indexStride = sizeof(i32);
            link.baseTriangle = 0u;
            link.usageCountsCount = static_cast<u32>(st.ommUsages.size());
            link.pUsageCounts = st.ommUsages.empty() ? nullptr : st.ommUsages.data();
            link.micromap = st.micromap;
            vg.geometry.triangles.pNext = &link;
        }
        ranges[gi].primitiveCount = st.primitiveCount;
        primCounts[gi] = st.primitiveCount;
    }

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags = target.buildFlags;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    buildInfo.srcAccelerationStructure = target.handle;
    buildInfo.dstAccelerationStructure = target.handle;
    buildInfo.geometryCount = static_cast<u32>(vkGeoms.size());
    buildInfo.pGeometries = vkGeoms.data();

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &buildInfo, primCounts.data(), &sizeInfo);

    DeviceLostNotifyScope lostScope(*this);
    Status st = runDeviceWork([&](DeviceWork& work) -> Status {
        auto scratch = beginBuild(work, sizeInfo.updateScratchSize);
        if (!scratch) {
            return scratch.status();
        }
        buildInfo.scratchData.deviceAddress = scratch.value();
        const VkAccelerationStructureBuildRangeInfoKHR* pRange = ranges.data();
        vkCmdBuildAccelerationStructuresKHR(
            static_cast<VulkanCommandList*>(work.cmd.get())->vkCommandBuffer(), 1u, &buildInfo,
            &pRange);
        return Status::ok();
    });
    if (st.isOk() && readsHostMemory(desc)) {
        st = waitDeviceWork();
    }
    return st;
}

Result<AccelerationStructureHandle> VulkanDevice::createTlas(const TlasDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.createTlas");
    if (!capabilities_.hasRayQuery || vkCreateAccelerationStructureKHR == nullptr) {
        return Result<AccelerationStructureHandle>::error(StatusCode::UnsupportedFeature,
                                                          "RT TLAS not supported on this GPU");
    }

    std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
    vkInstances.reserve(std::max<usize>(1u, desc.instances.size()));
    for (const auto& inst : desc.instances) {
        const u64 blasAddr = getAccelerationStructureDeviceAddress(inst.blas);
        if (blasAddr == 0ull) {
            return Result<AccelerationStructureHandle>::error(StatusCode::InvalidArgument,
                                                              "Invalid BLAS handle in TlasDesc");
        }
        VkAccelerationStructureInstanceKHR vi{};
        std::memcpy(vi.transform.matrix, inst.transformRowMajor.data(), sizeof(f32) * 12u);
        vi.instanceCustomIndex = inst.instanceCustomIndex & 0xFFFFFFu;
        vi.mask = inst.mask;
        vi.instanceShaderBindingTableRecordOffset = 0u;
        vi.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR |
                   (inst.forceOpaque ? static_cast<VkGeometryInstanceFlagsKHR>(VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR)
                                      : 0u);
        vi.accelerationStructureReference = blasAddr;
        vkInstances.push_back(vi);
    }

    DeviceLostNotifyScope lostScope(*this);

    const u32 instCount = static_cast<u32>(desc.instances.size());
    BufferDesc instBufDesc{};
    instBufDesc.size = alignUp(
        std::max<u64>(64ull, vkInstances.size() * sizeof(VkAccelerationStructureInstanceKHR)) + 16ull,
        16ull);
    instBufDesc.usage = BufferUsage::AccelerationStructureBuildInput |
                        BufferUsage::ShaderDeviceAddress | BufferUsage::TransferDst;
    instBufDesc.memory = MemoryUsage::CpuToGpu;
    instBufDesc.registerBindless = false;
    instBufDesc.debugName = "Cyveyl.TlasInstances";
    auto instBufRes = createBuffer(instBufDesc);
    if (!instBufRes) {
        return instBufRes.status();
    }
    const BufferHandle instBuf = instBufRes.value();
    ScopeExit destroyInstances([&]() { retireBuffer(instBuf); }); // once the build read them
    if (!vkInstances.empty()) {
        Status upSt = uploadBuffer(instBuf, vkInstances.data(),
                                   vkInstances.size() * sizeof(VkAccelerationStructureInstanceKHR));
        if (!upSt.isOk()) {
            return upSt;
        }
    }

    VkAccelerationStructureGeometryKHR geom{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geom.geometry.instances.arrayOfPointers = VK_FALSE;
    geom.geometry.instances.data.deviceAddress = getBufferDeviceAddress(instBuf);

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      (desc.allowUpdate ? static_cast<VkBuildAccelerationStructureFlagsKHR>(
                                             VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
                                       : 0u);
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = 1u;
    buildInfo.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &buildInfo, &instCount, &sizeInfo);

    BufferDesc storageDesc{};
    storageDesc.size = alignUp(std::max<u64>(256ull, sizeInfo.accelerationStructureSize), 256ull);
    storageDesc.usage =
        BufferUsage::AccelerationStructureStorage | BufferUsage::ShaderDeviceAddress;
    storageDesc.memory = MemoryUsage::GpuOnly;
    storageDesc.registerBindless = false;
    storageDesc.debugName = desc.debugName + ".Storage";
    auto storageRes = createBuffer(storageDesc);
    if (!storageRes) {
        return storageRes.status();
    }
    const BufferHandle storageBuf = storageRes.value();
    VkAccelerationStructureKHR vkAs = VK_NULL_HANDLE;
    bool succeeded = false;
    ScopeExit cleanupOnFailure([&]() {
        if (succeeded) {
            return;
        }
        if (vkAs != VK_NULL_HANDLE) {
            retireNative([this, vkAs]() {
                vkDestroyAccelerationStructureKHR(device_, vkAs, allocationCallbacks());
            });
        }
        retireBuffer(storageBuf);
    });

    const VulkanBuffer* storageVk = getBuffer(storageBuf);
    if (storageVk == nullptr) {
        return Status::error(StatusCode::InternalError, "TLAS storage buffer lost");
    }
    VkAccelerationStructureCreateInfoKHR createInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    createInfo.buffer = storageVk->buffer;
    createInfo.offset = 0ull;
    createInfo.size = sizeInfo.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

    const VkResult res = vkCreateAccelerationStructureKHR(device_, &createInfo, allocationCallbacks(), &vkAs);
    if (res != VK_SUCCESS) {
        vkAs = VK_NULL_HANDLE;
        return vkErrorStatus(StatusCode::AllocationFailed, res,
                             "vkCreateAccelerationStructureKHR(TLAS)");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR,
                    reinterpret_cast<u64>(vkAs), desc.debugName);

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = instCount;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    Status built = runDeviceWork([&](DeviceWork& work) -> Status {
        auto scratch = beginBuild(work, sizeInfo.buildScratchSize);
        if (!scratch) {
            return scratch.status();
        }
        buildInfo.dstAccelerationStructure = vkAs;
        buildInfo.scratchData.deviceAddress = scratch.value();
        vkCmdBuildAccelerationStructuresKHR(
            static_cast<VulkanCommandList*>(work.cmd.get())->vkCommandBuffer(), 1u, &buildInfo,
            &pRange);
        return Status::ok();
    });
    if (!built.isOk()) {
        return built;
    }

    VkAccelerationStructureDeviceAddressInfoKHR addrInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    addrInfo.accelerationStructure = vkAs;

    VulkanAccelerationStructure out{};
    out.handle = vkAs;
    out.storageBuffer = storageBuf;
    out.deviceAddress = vkGetAccelerationStructureDeviceAddressKHR(device_, &addrInfo);
    if (bindlessHeap_.mirrorsAccelerationStructures()) {
        // Slot 0 is about to be rewritten, and the frames in flight trace through it.
        if (Status st = waitIdle(); !st.isOk()) {
            return st;
        }
    }
    out.bindlessIndex = bindlessHeap_.registerAccelerationStructure(vkAs);
    if (out.bindlessIndex == kInvalidBindlessIndex &&
        bindlessHeap_.hasAccelerationStructureBinding()) {
        // cleanupOnFailure retires the TLAS: nothing references it.
        return Result<AccelerationStructureHandle>::error(
            StatusCode::OutOfBounds, "createTlas: bindless acceleration structure heap full");
    }
    out.isTlas = true;
    out.allowUpdate = desc.allowUpdate;
    out.buildFlags = buildInfo.flags;

    succeeded = true;
    ResourceWriteLock lock(resourceMutex_);
    return accelStructs_.insert(std::move(out));
}

void VulkanDevice::destroyAccelerationStructure(AccelerationStructureHandle handle) {
    if (deferToOpenBatch([this, handle]() { retireAccelerationStructure(handle); })) {
        return;
    }
    if (deviceWorkInFlight()) {
        retireAccelerationStructure(handle);
        return;
    }
    VulkanAccelerationStructure removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!accelStructs_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.bindlessIndex != kInvalidBindlessIndex) {
        std::lock_guard<std::mutex> lock(retireMutex_);
        deferSlotReleaseLocked(BindlessSlotKind::AccelerationStructure, removed.bindlessIndex,
                               currentTicketLocked());
    }
    destroyAccelerationStructureNative(removed);
}

void VulkanDevice::destroyAccelerationStructureNative(VulkanAccelerationStructure& as) {
    if (as.handle != VK_NULL_HANDLE && vkDestroyAccelerationStructureKHR != nullptr) {
        vkDestroyAccelerationStructureKHR(device_, as.handle, allocationCallbacks());
    }
    as.handle = VK_NULL_HANDLE;
    if (as.micromap != VK_NULL_HANDLE && vkDestroyMicromapEXT != nullptr) {
        vkDestroyMicromapEXT(device_, as.micromap, allocationCallbacks());
    }
    as.micromap = VK_NULL_HANDLE;
    for (const BufferHandle b : as.ommIndexBuffers) {
        destroyBuffer(b);
    }
    as.ommIndexBuffers.clear();
    if (as.micromapStorageBuffer.valid()) {
        destroyBuffer(as.micromapStorageBuffer);
        as.micromapStorageBuffer = {};
    }
    if (as.clasClustersStorageBuffer.valid()) {
        destroyBuffer(as.clasClustersStorageBuffer);
        as.clasClustersStorageBuffer = {};
    }
    if (as.storageBuffer.valid()) {
        destroyBuffer(as.storageBuffer);
        as.storageBuffer = {};
    }
}

u32 VulkanDevice::getAccelerationStructureBindlessIndex(
    AccelerationStructureHandle handle) const noexcept {
    ResourceReadLock lock(resourceMutex_);
    const auto* as = accelStructs_.get(handle);
    return (as != nullptr) ? as->bindlessIndex : kInvalidBindlessIndex;
}

u64 VulkanDevice::getAccelerationStructureDeviceAddress(
    AccelerationStructureHandle handle) const noexcept {
    ResourceReadLock lock(resourceMutex_);
    const auto* as = accelStructs_.get(handle);
    return (as != nullptr) ? as->deviceAddress : 0ull;
}

VkResult VulkanDevice::recycleCompletedBatchesLocked(QueueState& q) {
    // q.poolMutex must be held.
    if (q.inFlightBatches.empty() || q.timelineSemaphore == VK_NULL_HANDLE) {
        return VK_SUCCESS;
    }
    u64 completed = 0ull;
    const VkResult res = vkGetSemaphoreCounterValue(device_, q.timelineSemaphore, &completed);
    if (res != VK_SUCCESS) {
        return res;
    }
    while (!q.inFlightBatches.empty() && q.inFlightBatches.front().signalValue <= completed) {
        CommandBatch b = q.inFlightBatches.front();
        q.inFlightBatches.pop_front();
        vkResetCommandPool(device_, b.pool, 0u);
        b.signalValue = 0ull;
        q.freeBatches.push_back(b);
    }
    return VK_SUCCESS;
}

void VulkanDevice::releaseCommandBatch(CommandBatch batch) {
    if (batch.pool == VK_NULL_HANDLE) {
        return;
    }
    if (batch.bindlessSet != ~0u) {
        bindlessHeap_.abandonSet(batch.bindlessSet); // never submitted
        batch.bindlessSet = ~0u;
    }
    QueueState& q = queueState(batch.queueType);
    std::lock_guard<std::mutex> lock(q.poolMutex);
    vkResetCommandPool(device_, batch.pool, 0u);
    batch.signalValue = 0ull;
    q.freeBatches.push_back(batch);
}

Result<std::unique_ptr<CommandList>> VulkanDevice::beginCommandList(QueueType queue) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.beginCommandList");
    if (isDeviceLost()) {
        return Result<std::unique_ptr<CommandList>>::error(
            StatusCode::DeviceLost, "Cannot begin command list: Vulkan device is lost");
    }
    QueueState& q = queueState(queue);
    if (q.timelineSemaphore == VK_NULL_HANDLE) {
        return Result<std::unique_ptr<CommandList>>::error(StatusCode::InvalidArgument,
                                                           "Device is not initialized");
    }
    CommandBatch batch{};
    VkResult recycleRes = VK_SUCCESS;
    {
        std::lock_guard<std::mutex> lock(q.poolMutex);
        recycleRes = recycleCompletedBatchesLocked(q);

        if (!q.freeBatches.empty()) {
            batch = q.freeBatches.back();
            q.freeBatches.pop_back();
        } else {
            batch.queueType = queue;
            VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            poolInfo.queueFamilyIndex = q.familyIndex;
            VkResult res = vkCreateCommandPool(device_, &poolInfo, allocationCallbacks(), &batch.pool);
            if (res != VK_SUCCESS) {
                return vkErrorStatus(StatusCode::AllocationFailed, res, "vkCreateCommandPool");
            }

            VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            allocInfo.commandPool = batch.pool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = 1u;
            res = vkAllocateCommandBuffers(device_, &allocInfo, &batch.cmd);
            if (res != VK_SUCCESS) {
                vkDestroyCommandPool(device_, batch.pool, allocationCallbacks());
                return vkErrorStatus(StatusCode::AllocationFailed, res,
                                     "vkAllocateCommandBuffers");
            }
        }
    }
    if (recycleRes == VK_ERROR_DEVICE_LOST) {
        releaseCommandBatch(batch);
        notifyDeviceLost("vkGetSemaphoreCounterValue(beginCommandList)");
        return vkErrorStatus(StatusCode::DeviceLost, recycleRes, "vkGetSemaphoreCounterValue");
    }

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const VkResult res = vkBeginCommandBuffer(batch.cmd, &beginInfo);
    if (res != VK_SUCCESS) {
        releaseCommandBatch(batch);
        return vkErrorStatus(StatusCode::InternalError, res, "vkBeginCommandBuffer");
    }

    return std::unique_ptr<CommandList>(std::make_unique<VulkanCommandList>(*this, batch));
}

Result<u64> VulkanDevice::submit(std::unique_ptr<CommandList> cmd, const SubmitInfo& submitInfo) {
    // The uploads this thread batched come first.
    if (Status st = flushOpenBatch(); !st.isOk()) {
        return st;
    }
    return submitList(std::move(cmd), submitInfo);
}

Result<u64> VulkanDevice::submitList(std::unique_ptr<CommandList> cmd,
                                     const SubmitInfo& submitInfo) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.submit");
    if (isDeviceLost()) {
        return Result<u64>::error(StatusCode::DeviceLost,
                                  "Cannot submit command list: Vulkan device is lost");
    }
    if (!cmd) {
        return Result<u64>::error(StatusCode::InvalidArgument, "CommandList is null");
    }
    auto* vkCmd = static_cast<VulkanCommandList*>(cmd.get());
    // A command was dropped while recording (invalid handle...): the list is not submitted, its
    // destructor recycles the command buffer.
    if (!vkCmd->recordingError().isOk()) {
        return vkCmd->recordingError();
    }
    Status endSt = vkCmd->endRecording();
    if (!endSt.isOk()) {
        return endSt;
    }

    CommandBatch batch = vkCmd->takeBatch();
    cmd.reset();
    return submitImpl(batch, submitInfo);
}

Result<u64> VulkanDevice::submitImpl(CommandBatch batch, const SubmitInfo& submitInfo) {
    QueueState& q = queueState(batch.queueType);
    if (q.submitMutex == nullptr || q.queue == VK_NULL_HANDLE) {
        releaseCommandBatch(batch);
        return Result<u64>::error(StatusCode::InvalidArgument, "Device is not initialized");
    }

    // Wait list: small inline storage, heap only for unusually long lists.
    constexpr usize kInlineWaits = 8u;
    std::array<VkSemaphoreSubmitInfo, kInlineWaits> inlineWaits{};
    std::vector<VkSemaphoreSubmitInfo> heapWaits;
    VkSemaphoreSubmitInfo* waits = inlineWaits.data();
    if (submitInfo.waits.size() + 1u > kInlineWaits) {
        heapWaits.resize(submitInfo.waits.size() + 1u);
        waits = heapWaits.data();
    }
    u32 waitCount = 0u;
    // Uploads and builds of the device run on the Graphics queue: another queue waits for them.
    if (batch.queueType != QueueType::Graphics && deviceWorkInFlight()) {
        VkSemaphoreSubmitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        wi.semaphore = queueState(QueueType::Graphics).timelineSemaphore;
        wi.value = lastDeviceWork_.load(std::memory_order_acquire);
        wi.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        waits[waitCount++] = wi;
    }
    for (const auto& w : submitInfo.waits) {
        if (w.value == 0ull) {
            continue;
        }
        if (w.value > queueState(w.queue).lastSubmittedValue.load(std::memory_order_acquire)) {
            releaseCommandBatch(batch);
            return Result<u64>::error(StatusCode::InvalidArgument,
                                      "SubmitInfo waits on a timeline value that was never "
                                      "submitted (would deadlock the queue)");
        }
        VkSemaphoreSubmitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        wi.semaphore = queueState(w.queue).timelineSemaphore;
        wi.value = w.value;
        wi.stageMask = toVkStage2(w.stage);
        waits[waitCount++] = wi;
    }

    VkCommandBufferSubmitInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmdInfo.commandBuffer = batch.cmd;

    VkResult res = VK_SUCCESS;
    u64 signalValue = 0ull;
    {
        std::lock_guard<std::mutex> lock(*q.submitMutex);
        // The timeline value is only consumed when vkQueueSubmit2 succeeds: a failed submission
        // never leaves a hole that a later wait would block on forever.
        signalValue = q.lastSubmittedValue.load(std::memory_order_acquire) + 1ull;

        VkSemaphoreSubmitInfo signalInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        signalInfo.semaphore = q.timelineSemaphore;
        signalInfo.value = signalValue;
        signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

        VkSubmitInfo2 vkSubmit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        vkSubmit.waitSemaphoreInfoCount = waitCount;
        vkSubmit.pWaitSemaphoreInfos = waitCount > 0u ? waits : nullptr;
        vkSubmit.commandBufferInfoCount = 1u;
        vkSubmit.pCommandBufferInfos = &cmdInfo;
        vkSubmit.signalSemaphoreInfoCount = 1u;
        vkSubmit.pSignalSemaphoreInfos = &signalInfo;

        if (batch.bindlessSet != ~0u) {
            // Before the submission: another thread may rewrite a slot of the set meanwhile.
            bindlessHeap_.submitSet(batch.bindlessSet, batch.queueType, signalValue);
            batch.bindlessSet = ~0u;
        }
        res = vkQueueSubmit2(q.queue, 1u, &vkSubmit, VK_NULL_HANDLE);
        if (res == VK_SUCCESS) {
            q.lastSubmittedValue.store(signalValue, std::memory_order_release);
            batch.signalValue = signalValue;
            std::lock_guard<std::mutex> poolLock(q.poolMutex);
            q.inFlightBatches.push_back(batch);
        }
    }

    // Error handling runs without any queue lock held (no re-entrant locking from
    // notifyDeviceLost or a user callback).
    if (res != VK_SUCCESS) {
        if (res == VK_ERROR_DEVICE_LOST) {
            // The command buffer may be left pending: keep its pool out of circulation (destroyed
            // at shutdown) instead of resetting it.
            {
                std::lock_guard<std::mutex> poolLock(q.poolMutex);
                batch.signalValue = ~0ull;
                q.inFlightBatches.push_back(batch);
            }
            notifyDeviceLost("vkQueueSubmit2");
        } else {
            releaseCommandBatch(batch);
        }
        return vkErrorStatus(StatusCode::InternalError, res, "vkQueueSubmit2");
    }
    return signalValue;
}

Result<u64> VulkanDevice::submitSemaphoreOperations(QueueType queue, VkSemaphore waitBinary,
                                                    VkPipelineStageFlags2 waitStage,
                                                    VkSemaphore signalBinary) {
    if (isDeviceLost()) {
        return Result<u64>::error(StatusCode::DeviceLost, "Cannot submit: Vulkan device is lost");
    }
    if (Status st = flushOpenBatch(); !st.isOk()) {
        return st;
    }
    QueueState& q = queueState(queue);
    if (q.submitMutex == nullptr || q.queue == VK_NULL_HANDLE) {
        return Result<u64>::error(StatusCode::InvalidArgument, "Device is not initialized");
    }

    VkSemaphoreSubmitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    waitInfo.semaphore = waitBinary;
    waitInfo.stageMask = waitStage;

    VkResult res = VK_SUCCESS;
    u64 signalValue = 0ull;
    {
        std::lock_guard<std::mutex> lock(*q.submitMutex);
        signalValue = q.lastSubmittedValue.load(std::memory_order_acquire) + 1ull;

        std::array<VkSemaphoreSubmitInfo, 2> signals{};
        u32 signalCount = 0u;
        signals[signalCount] = VkSemaphoreSubmitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        signals[signalCount].semaphore = q.timelineSemaphore;
        signals[signalCount].value = signalValue;
        signals[signalCount].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        ++signalCount;
        if (signalBinary != VK_NULL_HANDLE) {
            signals[signalCount] = VkSemaphoreSubmitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            signals[signalCount].semaphore = signalBinary;
            signals[signalCount].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            ++signalCount;
        }

        VkSubmitInfo2 vkSubmit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        vkSubmit.waitSemaphoreInfoCount = (waitBinary != VK_NULL_HANDLE) ? 1u : 0u;
        vkSubmit.pWaitSemaphoreInfos = (waitBinary != VK_NULL_HANDLE) ? &waitInfo : nullptr;
        vkSubmit.signalSemaphoreInfoCount = signalCount;
        vkSubmit.pSignalSemaphoreInfos = signals.data();

        res = vkQueueSubmit2(q.queue, 1u, &vkSubmit, VK_NULL_HANDLE);
        if (res == VK_SUCCESS) {
            q.lastSubmittedValue.store(signalValue, std::memory_order_release);
        }
    }
    if (res != VK_SUCCESS) {
        if (res == VK_ERROR_DEVICE_LOST) {
            notifyDeviceLost("vkQueueSubmit2(SemaphoreOperations)");
        }
        return vkErrorStatus(StatusCode::InternalError, res, "vkQueueSubmit2(SemaphoreOperations)");
    }
    return signalValue;
}

VkResult VulkanDevice::queuePresent(QueueType queue, const VkPresentInfoKHR& presentInfo) {
    QueueState& q = queueState(queue);
    if (q.submitMutex == nullptr || q.queue == VK_NULL_HANDLE) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::lock_guard<std::mutex> lock(*q.submitMutex);
    return vkQueuePresentKHR(q.queue, &presentInfo);
}

Status VulkanDevice::submitAndWait(std::unique_ptr<CommandList> cmd) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.submitAndWait");
    if (!cmd) {
        return Status::error(StatusCode::InvalidArgument, "CommandList is null");
    }
    const QueueType qt = cmd->queueType();
    auto val = submit(std::move(cmd));
    if (!val) {
        return val.status();
    }
    return waitTimeline(qt, val.value());
}

u64 VulkanDevice::queueTimelineValue(QueueType queue) const noexcept {
    return queueState(queue).lastSubmittedValue.load(std::memory_order_acquire);
}

u64 VulkanDevice::completedTimelineValue(QueueType queue) const noexcept {
    const QueueState& q = queueState(queue);
    if (device_ == VK_NULL_HANDLE || q.timelineSemaphore == VK_NULL_HANDLE) {
        return ~0ull;
    }
    u64 completed = 0ull;
    const VkResult res = vkGetSemaphoreCounterValue(device_, q.timelineSemaphore, &completed);
    if (res != VK_SUCCESS) {
        if (res == VK_ERROR_DEVICE_LOST) {
            // The device object itself is never const; only this query is.
            const_cast<VulkanDevice*>(this)->notifyDeviceLost("vkGetSemaphoreCounterValue");
        }
        return 0ull;
    }
    return completed;
}

bool VulkanDevice::isTimelineComplete(QueueType queue, u64 value) const noexcept {
    if (value == 0ull) {
        return true;
    }
    if (device_ == VK_NULL_HANDLE || isDeviceLost()) {
        return false;
    }
    if (value > queueState(queue).lastSubmittedValue.load(std::memory_order_acquire)) {
        return false;
    }
    return completedTimelineValue(queue) >= value;
}

Status VulkanDevice::waitTimeline(QueueType queue, u64 value, u64 timeoutNs) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.waitTimeline");
    if (value == 0ull) {
        return Status::ok();
    }
    if (isDeviceLost()) {
        return Status::error(StatusCode::DeviceLost, "Cannot waitTimeline: Vulkan device is lost");
    }
    QueueState& q = queueState(queue);
    if (q.timelineSemaphore == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "Device is not initialized");
    }
    if (value > q.lastSubmittedValue.load(std::memory_order_acquire)) {
        return Status::error(StatusCode::InvalidArgument,
                             "waitTimeline: value " + std::to_string(value) +
                                 " was never submitted on this queue");
    }
    VkSemaphore sem = q.timelineSemaphore;

    VkSemaphoreWaitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    waitInfo.semaphoreCount = 1u;
    waitInfo.pSemaphores = &sem;
    waitInfo.pValues = &value;

    const VkResult res = vkWaitSemaphores(device_, &waitInfo, timeoutNs);
    if (res == VK_TIMEOUT) {
        // Not a failure of the device: the caller's bounded wait ended first.
        return Status::error(StatusCode::Timeout, "waitTimeline: timeout");
    }
    if (res != VK_SUCCESS) {
        if (res == VK_ERROR_DEVICE_LOST) {
            notifyDeviceLost("vkWaitSemaphores");
        }
        return vkErrorStatus(StatusCode::InternalError, res, "vkWaitSemaphores");
    }

    VkResult recycleRes = VK_SUCCESS;
    {
        std::lock_guard<std::mutex> lock(q.poolMutex);
        recycleRes = recycleCompletedBatchesLocked(q);
    }
    if (recycleRes == VK_ERROR_DEVICE_LOST) {
        notifyDeviceLost("vkGetSemaphoreCounterValue(waitTimeline)");
        return vkErrorStatus(StatusCode::DeviceLost, recycleRes, "vkGetSemaphoreCounterValue");
    }
    return Status::ok();
}

Status VulkanDevice::waitIdleAllQueues(const char* context) {
    if (device_ == VK_NULL_HANDLE) {
        return Status::ok();
    }
    VkResult res = VK_SUCCESS;
    {
        // vkDeviceWaitIdle requires external synchronization of every VkQueue of the device.
        std::array<std::unique_lock<std::mutex>, 3> locks;
        std::array<std::mutex*, 3> taken{};
        usize takenCount = 0u;
        for (usize i = 0; i < queues_.size(); ++i) {
            std::mutex* m = queues_[i].submitMutex;
            if (m == nullptr || std::find(taken.begin(), taken.begin() + static_cast<std::ptrdiff_t>(takenCount), m) !=
                                    taken.begin() + static_cast<std::ptrdiff_t>(takenCount)) {
                continue;
            }
            taken[takenCount] = m;
            locks[takenCount] = std::unique_lock<std::mutex>(*m);
            ++takenCount;
        }
        res = vkDeviceWaitIdle(device_);
    }
    if (res != VK_SUCCESS) {
        if (res == VK_ERROR_DEVICE_LOST) {
            notifyDeviceLost(context);
        }
        return vkErrorStatus(StatusCode::InternalError, res, context);
    }
    return Status::ok();
}

Status VulkanDevice::waitIdle() {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.waitIdle");
    if (device_ == VK_NULL_HANDLE) {
        return Status::ok();
    }
    if (isDeviceLost()) {
        return Status::error(StatusCode::DeviceLost, "Cannot waitIdle: Vulkan device is lost");
    }
    if (Status st = flushOpenBatch(); !st.isOk()) {
        return st;
    }
    Status st = waitIdleAllQueues("vkDeviceWaitIdle");
    if (!st.isOk()) {
        return st;
    }
    for (auto& q : queues_) {
        std::lock_guard<std::mutex> lock(q.poolMutex);
        (void)recycleCompletedBatchesLocked(q);
    }
    collectGarbage();
    return Status::ok();
}

Status VulkanDevice::initializePipelineCache(const std::string& path) {
    std::vector<u8> initialData;
    pipelineCacheLoadedFromDisk_ = false;
    if (!path.empty()) {
        std::ifstream ifs(pathFromUtf8(path), std::ios::binary | std::ios::ate);
        if (ifs.is_open()) {
            const std::streamsize fileSize = ifs.tellg();
            if (fileSize >= static_cast<std::streamsize>(sizeof(PipelineCacheDiskHeader))) {
                ifs.seekg(0, std::ios::beg);
                PipelineCacheDiskHeader hdr{};
                if (ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
                    const u64 rem = static_cast<u64>(fileSize) - sizeof(hdr);
                    if (hdr.magic == kPipelineCacheFileMagic &&
                        hdr.version == kPipelineCacheFileVersion &&
                        hdr.vendorId == capabilities_.vendorId &&
                        hdr.deviceId == capabilities_.deviceId &&
                        hdr.driverVersion == capabilities_.driverVersion &&
                        std::memcmp(hdr.pipelineCacheUuid, pipelineCacheUuid_, VK_UUID_SIZE) == 0 &&
                        hdr.payloadSize == rem && rem > 0ull) {
                        initialData.resize(static_cast<usize>(rem));
                        if (ifs.read(reinterpret_cast<char*>(initialData.data()),
                                     static_cast<std::streamsize>(rem))) {
                            pipelineCacheLoadedFromDisk_ = true;
                        } else {
                            initialData.clear();
                        }
                    }
                }
            }
        }
    }

    VkPipelineCacheCreateInfo cacheInfo{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    cacheInfo.initialDataSize = initialData.size();
    cacheInfo.pInitialData = initialData.empty() ? nullptr : initialData.data();
    const VkResult res = vkCreatePipelineCache(device_, &cacheInfo, allocationCallbacks(), &pipelineCache_);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res, "vkCreatePipelineCache");
    }
    return Status::ok();
}

Result<std::vector<u8>> VulkanDevice::serializePipelineCache() const {
    if (device_ == VK_NULL_HANDLE || pipelineCache_ == VK_NULL_HANDLE) {
        return Result<std::vector<u8>>::error(StatusCode::InvalidArgument,
                                              "Pipeline cache is not initialized");
    }
    if (isDeviceLost()) {
        return Result<std::vector<u8>>::error(StatusCode::DeviceLost,
                                              "Cannot serialize pipeline cache: device lost");
    }
    size_t dataSize = 0;
    VkResult res = vkGetPipelineCacheData(device_, pipelineCache_, &dataSize, nullptr);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::InternalError, res, "vkGetPipelineCacheData(size)");
    }
    std::vector<u8> payload(dataSize);
    if (dataSize > 0) {
        res = vkGetPipelineCacheData(device_, pipelineCache_, &dataSize, payload.data());
        if (res != VK_SUCCESS) {
            return vkErrorStatus(StatusCode::InternalError, res, "vkGetPipelineCacheData(read)");
        }
        payload.resize(dataSize);
    }

    PipelineCacheDiskHeader hdr{};
    hdr.vendorId = capabilities_.vendorId;
    hdr.deviceId = capabilities_.deviceId;
    hdr.driverVersion = capabilities_.driverVersion;
    std::memcpy(hdr.pipelineCacheUuid, pipelineCacheUuid_, VK_UUID_SIZE);
    hdr.payloadSize = static_cast<u64>(payload.size());

    std::vector<u8> out(sizeof(hdr) + payload.size());
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    if (!payload.empty()) {
        std::memcpy(out.data() + sizeof(hdr), payload.data(), payload.size());
    }
    return out;
}

Status VulkanDevice::savePipelineCache(std::string_view filePath) const {
    if (filePath.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Pipeline cache path is empty");
    }
    auto bytesRes = serializePipelineCache();
    if (!bytesRes) {
        return bytesRes.status();
    }
    const auto& bytes = bytesRes.value();
    const std::filesystem::path p = pathFromUtf8(filePath);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    // Written beside the file, then renamed over it. A run that is killed in the middle
    // leaves the previous cache whole instead of a cut one (which the next start refuses, and
    // then compiles every pipeline again).
    std::filesystem::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return Status::error(StatusCode::IoError,
                                 "Failed to open pipeline cache file for writing: " + pathToUtf8(tmp));
        }
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        ofs.close();
        if (ofs.fail()) {
            std::error_code ignored;
            std::filesystem::remove(tmp, ignored);
            return Status::error(StatusCode::IoError,
                                 "Failed to write pipeline cache file: " + pathToUtf8(tmp));
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, p, ec);
    if (ec) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        return Status::error(StatusCode::IoError,
                             "Failed to put the pipeline cache file in place: " + pathToUtf8(p));
    }
    return Status::ok();
}

u64 VulkanDevice::pipelineCacheSizeBytes() const noexcept {
    if (device_ == VK_NULL_HANDLE || pipelineCache_ == VK_NULL_HANDLE || isDeviceLost()) {
        return 0ull;
    }
    size_t sz = 0;
    if (vkGetPipelineCacheData(device_, pipelineCache_, &sz, nullptr) != VK_SUCCESS) {
        return 0ull;
    }
    return static_cast<u64>(sz);
}

Status VulkanDevice::initializeStagingRing(u64 capacityBytes) {
    const u64 cap = alignUp(std::max<u64>(1024ull * 1024ull, capacityBytes), 256ull);
    BufferDesc desc{};
    desc.size = cap;
    desc.usage = BufferUsage::TransferSrc;
    desc.memory = MemoryUsage::CpuToGpu;
    desc.registerBindless = false;
    desc.debugName = "Cyveyl.AsyncTransferStagingRing";
    auto res = createBuffer(desc);
    if (!res) {
        return res.status();
    }
    stagingRingBuffer_ = res.value();
    auto info = bufferInfo(stagingRingBuffer_);
    if (!info || info.value().mappedData == nullptr) {
        destroyBuffer(stagingRingBuffer_);
        stagingRingBuffer_ = {};
        return Status::error(StatusCode::AllocationFailed,
                             "Async transfer staging ring buffer is not host-mapped");
    }
    std::lock_guard<std::mutex> lock(stagingMutex_);
    stagingRingMapped_ = static_cast<u8*>(info.value().mappedData);
    stagingRingCapacity_ = cap;
    stagingRingHead_ = 0ull;
    stagingRingTail_ = 0ull;
    stagingRingUsed_ = 0ull;
    stagingRingTotalUploaded_ = 0ull;
    stagingRingSubmissions_ = 0ull;
    stagingRingInFlight_.clear();
    stagingRingPending_.clear();
    return Status::ok();
}

void VulkanDevice::reclaimStagingRingLocked() {
    // stagingMutex_ held. Never publishes device loss here (a lock is held): a failing query just
    // leaves the slices in flight; the loss is reported by the next wait/submit.
    if (!stagingRingInFlight_.empty() && device_ != VK_NULL_HANDLE && !isDeviceLost()) {
        const VkSemaphore sem = queueState(QueueType::Transfer).timelineSemaphore;
        u64 completed = 0ull;
        if (sem != VK_NULL_HANDLE &&
            vkGetSemaphoreCounterValue(device_, sem, &completed) == VK_SUCCESS) {
            while (!stagingRingInFlight_.empty() &&
                   stagingRingInFlight_.front().transferTimeline <= completed) {
                const auto slice = stagingRingInFlight_.front();
                stagingRingInFlight_.pop_front();
                stagingRingTail_ = (slice.offset + slice.size) % stagingRingCapacity_;
                stagingRingUsed_ =
                    (stagingRingUsed_ >= slice.size) ? (stagingRingUsed_ - slice.size) : 0ull;
            }
        }
    }
    // Only rewind when nothing is in flight AND the batch being recorded owns no slice
    // (pending slices are counted in stagingRingUsed_).
    if (stagingRingUsed_ == 0ull && stagingRingInFlight_.empty() && stagingRingPending_.empty()) {
        stagingRingHead_ = 0ull;
        stagingRingTail_ = 0ull;
    }
}

bool VulkanDevice::tryAllocateStagingLocked(u64 alignedSize, u64& outOffset) {
    // stagingMutex_ held. Free space is [head, cap) + [0, tail) when head >= tail, or [head, tail)
    // when the ring wrapped (head < tail). head == tail means empty (used == 0) or full.
    if (alignedSize == 0ull || alignedSize > stagingRingCapacity_ ||
        alignedSize > stagingRingCapacity_ - stagingRingUsed_) {
        return false;
    }
    u64 offset = 0ull;
    if (stagingRingHead_ >= stagingRingTail_) {
        if (stagingRingCapacity_ - stagingRingHead_ >= alignedSize) {
            offset = stagingRingHead_;
        } else if (stagingRingTail_ >= alignedSize) {
            // Wrap: the unused end of the ring becomes a padding slice of the current batch.
            const u64 pad = stagingRingCapacity_ - stagingRingHead_;
            if (pad > 0ull) {
                stagingRingPending_.push_back({stagingRingHead_, pad, 0ull});
                stagingRingUsed_ += pad;
            }
            offset = 0ull;
        } else {
            return false;
        }
    } else {
        if (stagingRingTail_ - stagingRingHead_ >= alignedSize) {
            offset = stagingRingHead_;
        } else {
            return false;
        }
    }
    stagingRingHead_ = offset + alignedSize;
    if (stagingRingHead_ >= stagingRingCapacity_) {
        stagingRingHead_ = 0ull;
    }
    stagingRingUsed_ += alignedSize;
    stagingRingPending_.push_back({offset, alignedSize, 0ull});
    outOffset = offset;
    return true;
}

Result<u64> VulkanDevice::enqueueAsyncBufferUploads(std::span<const AsyncBufferUpload> uploads) {
    if (isDeviceLost()) {
        return Result<u64>::error(StatusCode::DeviceLost,
                                  "Cannot enqueue async uploads: Vulkan device is lost");
    }
    if (uploads.empty()) {
        return queueTimelineValue(QueueType::Transfer);
    }

    // Validate every destination range up front (nothing is written on error).
    for (const auto& u : uploads) {
        if (!u.dstBuffer.valid() || u.data == nullptr || u.sizeBytes == 0ull) {
            continue;
        }
        auto info = bufferInfo(u.dstBuffer);
        if (!info) {
            return info.status();
        }
        const u64 dstSize = info.value().size;
        if (u.dstOffset > dstSize || u.sizeBytes > dstSize - u.dstOffset) {
            return Result<u64>::error(StatusCode::OutOfBounds,
                                      "enqueueAsyncBufferUploads: dstOffset + sizeBytes exceeds "
                                      "the destination buffer size");
        }
    }

    struct PlannedCopy {
        BufferHandle srcBuf{};
        u64 srcOffset = 0ull;
        BufferHandle dstBuf{};
        u64 dstOffset = 0ull;
        u64 size = 0ull;
    };

    // Lock order: lostScope (outermost) -> stagingUploadMutex_ -> stagingMutex_ (short sections).
    DeviceLostNotifyScope lostScope(*this);
    std::lock_guard<std::mutex> uploadLock(stagingUploadMutex_);

    std::vector<PlannedCopy> planned;
    planned.reserve(uploads.size());
    std::vector<BufferHandle> tempStagingBufs;
    u64 batchBytes = 0ull;
    u64 lastValue = 0ull;

    // Abandons the slices of the batch being recorded (never submitted): rewinds the ring head.
    auto rollbackPending = [&]() {
        {
            std::lock_guard<std::mutex> lock(stagingMutex_);
            if (!stagingRingPending_.empty()) {
                u64 bytes = 0ull;
                for (const auto& sl : stagingRingPending_) {
                    bytes += sl.size;
                }
                stagingRingHead_ = stagingRingPending_.front().offset;
                stagingRingUsed_ = (stagingRingUsed_ >= bytes) ? (stagingRingUsed_ - bytes) : 0ull;
                stagingRingPending_.clear();
            }
            reclaimStagingRingLocked();
        }
        for (const BufferHandle tb : tempStagingBufs) {
            destroyBuffer(tb);
        }
        tempStagingBufs.clear();
        planned.clear();
        batchBytes = 0ull;
    };

    // Submits the copies recorded so far; their ring slices become in-flight.
    auto flushBatch = [&]() -> Status {
        if (planned.empty()) {
            return Status::ok();
        }
        if (const VulkanBuffer* ringBuf = getBuffer(stagingRingBuffer_)) {
            // Only the slices this batch wrote, not the whole ring.
            std::vector<VmaAllocation> flushAllocs;
            std::vector<VkDeviceSize> flushOffsets;
            std::vector<VkDeviceSize> flushSizes;
            for (const auto& pc : planned) {
                if (pc.srcBuf == stagingRingBuffer_) {
                    flushAllocs.push_back(ringBuf->allocation);
                    flushOffsets.push_back(pc.srcOffset);
                    flushSizes.push_back(pc.size);
                }
            }
            const VkResult flushRes =
                flushAllocs.empty()
                    ? VK_SUCCESS
                    : vmaFlushAllocations(allocator_, static_cast<u32>(flushAllocs.size()),
                                          flushAllocs.data(), flushOffsets.data(),
                                          flushSizes.data());
            if (flushRes != VK_SUCCESS) {
                rollbackPending();
                return vkErrorStatus(StatusCode::InternalError, flushRes,
                                     "vmaFlushAllocation(StagingRing)");
            }
        }
        auto cmdRes = beginCommandList(QueueType::Transfer);
        if (!cmdRes) {
            rollbackPending();
            return cmdRes.status();
        }
        auto cmd = cmdRes.takeValue();
        for (const auto& pc : planned) {
            cmd->copyBuffer(pc.srcBuf, pc.dstBuf, pc.size, pc.srcOffset, pc.dstOffset);
        }
        auto subRes = submit(std::move(cmd));
        if (!subRes) {
            rollbackPending();
            return subRes.status();
        }
        const u64 transferVal = subRes.value();
        {
            std::lock_guard<std::mutex> lock(stagingMutex_);
            for (auto& sl : stagingRingPending_) {
                sl.transferTimeline = transferVal;
                stagingRingInFlight_.push_back(sl);
            }
            stagingRingPending_.clear();
            for (const BufferHandle tb : tempStagingBufs) {
                deferredDestroyBuffers_.push_back({tb, QueueType::Transfer, transferVal});
            }
            stagingRingTotalUploaded_ += batchBytes;
            ++stagingRingSubmissions_;
        }
        tempStagingBufs.clear();
        planned.clear();
        batchBytes = 0ull;
        lastValue = transferVal;
        return Status::ok();
    };

    for (const auto& u : uploads) {
        if (!u.dstBuffer.valid() || u.data == nullptr || u.sizeBytes == 0ull) {
            continue;
        }
        const u64 alignedSize = alignUp(u.sizeBytes, 16ull);

        // Oversized single upload fallback: dedicated staging buffer retired asynchronously
        if (alignedSize > stagingRingCapacity_ || stagingRingMapped_ == nullptr) {
            BufferDesc sd{};
            sd.size = alignedSize;
            sd.usage = BufferUsage::TransferSrc;
            sd.memory = MemoryUsage::CpuToGpu;
            sd.registerBindless = false;
            sd.debugName = "Cyveyl.AsyncTransferOverflowStaging";
            auto sRes = createBuffer(sd);
            if (!sRes) {
                rollbackPending();
                return sRes.status();
            }
            tempStagingBufs.push_back(sRes.value());
            const VulkanBuffer* sb = getBuffer(sRes.value());
            if (sb == nullptr || sb->info.mappedData == nullptr) {
                rollbackPending();
                return Result<u64>::error(StatusCode::AllocationFailed,
                                          "Overflow staging buffer is not host-mapped");
            }
            std::memcpy(sb->info.mappedData, u.data, static_cast<usize>(u.sizeBytes));
            const VkResult flushRes =
                vmaFlushAllocation(allocator_, sb->allocation, 0ull, u.sizeBytes);
            if (flushRes != VK_SUCCESS) {
                rollbackPending();
                return vkErrorStatus(StatusCode::InternalError, flushRes,
                                     "vmaFlushAllocation(OverflowStaging)");
            }
            planned.push_back({sRes.value(), 0ull, u.dstBuffer, u.dstOffset, u.sizeBytes});
            batchBytes += u.sizeBytes;
            continue;
        }

        // Allocate a ring slice. When the ring is full: first submit the partial batch so its
        // slices become reclaimable, then wait ONLY on the oldest in-flight slice (never waitIdle).
        // No lock but stagingUploadMutex_ is held while waiting.
        u64 sliceOffset = 0ull;
        while (true) {
            bool allocated = false;
            bool hasPending = false;
            u64 oldestInFlight = 0ull;
            {
                std::lock_guard<std::mutex> lock(stagingMutex_);
                reclaimStagingRingLocked();
                allocated = tryAllocateStagingLocked(alignedSize, sliceOffset);
                hasPending = !stagingRingPending_.empty();
                if (!allocated && !stagingRingInFlight_.empty()) {
                    oldestInFlight = stagingRingInFlight_.front().transferTimeline;
                }
            }
            if (allocated) {
                break;
            }
            if (hasPending || !planned.empty()) {
                Status fst = flushBatch();
                if (!fst.isOk()) {
                    return fst;
                }
                continue;
            }
            if (oldestInFlight == 0ull) {
                rollbackPending();
                return Result<u64>::error(StatusCode::InternalError,
                                          "Async staging ring allocation failed on an idle ring");
            }
            Status wst = waitTimeline(QueueType::Transfer, oldestInFlight);
            if (!wst.isOk()) {
                rollbackPending();
                return wst;
            }
        }

        // The slice is reserved for this batch (pending), so it can be written without stagingMutex_.
        std::memcpy(stagingRingMapped_ + sliceOffset, u.data, static_cast<usize>(u.sizeBytes));
        planned.push_back(
            {stagingRingBuffer_, sliceOffset, u.dstBuffer, u.dstOffset, u.sizeBytes});
        batchBytes += u.sizeBytes;
    }

    Status fst = flushBatch();
    if (!fst.isOk()) {
        return fst;
    }
    if (lastValue == 0ull) {
        return queueTimelineValue(QueueType::Transfer);
    }
    // Every split submission targets the Transfer timeline in order: waiting on the last value
    // covers the whole request.
    return lastValue;
}

void VulkanDevice::deferDestroyBuffer(BufferHandle handle, QueueType queue, u64 timelineValue) {
    if (!handle.valid()) {
        return;
    }
    if (deferToOpenBatch([this, handle, queue, timelineValue]() {
            deferDestroyBuffer(handle, queue, timelineValue);
        })) {
        return;
    }
    if (isTimelineComplete(queue, timelineValue)) {
        destroyBuffer(handle);
        return;
    }
    std::lock_guard<std::mutex> lock(stagingMutex_);
    deferredDestroyBuffers_.push_back({handle, queue, timelineValue});
}

void VulkanDevice::collectGarbage() {
    DeviceLostNotifyScope lostScope(*this);
    std::vector<BufferHandle> readyToDestroy;
    {
        std::array<u64, 3> done{};
        for (usize i = 0; i < done.size(); ++i) {
            done[i] = completedTimelineValue(static_cast<QueueType>(i));
        }
        std::lock_guard<std::mutex> lock(stagingMutex_);
        reclaimStagingRingLocked();
        auto it = deferredDestroyBuffers_.begin();
        while (it != deferredDestroyBuffers_.end()) {
            if (it->timelineValue <= done[static_cast<usize>(it->queue)]) {
                readyToDestroy.push_back(it->handle);
                it = deferredDestroyBuffers_.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (const auto h : readyToDestroy) {
        destroyBuffer(h);
    }
    reclaimRetired(false);
}

DeviceMemoryStats VulkanDevice::memoryStats() const noexcept {
    DeviceMemoryStats out{};
    if (allocator_ == VK_NULL_HANDLE) {
        return out;
    }
    VmaTotalStatistics total{};
    vmaCalculateStatistics(allocator_, &total);
    out.allocationCount = total.total.statistics.allocationCount;
    out.allocationBytes = total.total.statistics.allocationBytes;
    out.blockCount = total.total.statistics.blockCount;
    out.blockBytes = total.total.statistics.blockBytes;
    return out;
}

StagingRingStats VulkanDevice::stagingRingStats() const noexcept {
    StagingRingStats s{};
    {
        std::lock_guard<std::mutex> lock(stagingMutex_);
        s.capacityBytes = stagingRingCapacity_;
        s.inFlightBytes = stagingRingUsed_;
        s.totalUploadedBytes = stagingRingTotalUploaded_;
        s.uploadSubmissions = stagingRingSubmissions_;
        s.deferredDestroysPending = static_cast<u64>(deferredDestroyBuffers_.size());
    }
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        s.deferredDestroysPending += static_cast<u64>(retiredObjects_.size());
    }
    return s;
}

// ---------------------------------------------------------------------------------------------
// GPU-safe retirement
// ---------------------------------------------------------------------------------------------

VulkanDevice::GpuTicket VulkanDevice::currentTicketLocked() const noexcept {
    GpuTicket t{};
    for (usize i = 0; i < queues_.size(); ++i) {
        t.values[i] = queues_[i].lastSubmittedValue.load(std::memory_order_acquire);
    }
    return t;
}

bool VulkanDevice::isTicketComplete(const GpuTicket& ticket) const noexcept {
    for (usize i = 0; i < queues_.size(); ++i) {
        if (ticket.values[i] == 0ull) {
            continue;
        }
        if (completedTimelineValue(static_cast<QueueType>(i)) < ticket.values[i]) {
            return false;
        }
    }
    return true;
}

void VulkanDevice::deferSlotReleaseLocked(BindlessSlotKind kind, u32 index,
                                          const GpuTicket& ticket) {
    if (index == kInvalidBindlessIndex) {
        return;
    }
    pendingSlotReleases_.push_back({ticket, kind, index});
}

void VulkanDevice::reclaimRetired(bool force) {
    std::array<u64, 3> done{};
    if (force) {
        done.fill(~0ull);
    } else {
        if (isDeviceLost()) {
            return;
        }
        for (usize i = 0; i < done.size(); ++i) {
            done[i] = completedTimelineValue(static_cast<QueueType>(i));
        }
    }
    auto ticketDone = [&](const GpuTicket& t) {
        for (usize i = 0; i < done.size(); ++i) {
            if (t.values[i] > done[i]) {
                return false;
            }
        }
        return true;
    };

    std::vector<std::function<void()>> destroys;
    std::vector<PendingSlotRelease> slots;
    {
        // Tickets are captured under retireMutex_, so both queues are ordered per component:
        // stop at the first entry that is not complete yet.
        std::lock_guard<std::mutex> lock(retireMutex_);
        while (!pendingSlotReleases_.empty() && ticketDone(pendingSlotReleases_.front().ticket)) {
            slots.push_back(pendingSlotReleases_.front());
            pendingSlotReleases_.pop_front();
        }
        while (!retiredObjects_.empty() && ticketDone(retiredObjects_.front().ticket)) {
            destroys.push_back(std::move(retiredObjects_.front().destroy));
            retiredObjects_.pop_front();
        }
    }
    // Slots first: they are rewritten to the fallback descriptor before the object goes away.
    for (const auto& s : slots) {
        bindlessHeap_.releaseSlot(s.kind, s.index);
    }
    for (auto& fn : destroys) {
        if (fn) {
            fn();
        }
    }
}

void VulkanDevice::retireNative(std::function<void()> destroy) {
    if (DeviceWork* work = openBatch(); work != nullptr && work->cmd != nullptr) {
        work->onSubmitted.push_back(
            [this, fn = std::move(destroy)]() mutable { retireNative(std::move(fn)); });
        return;
    }
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        retiredObjects_.push_back({currentTicketLocked(), std::move(destroy)});
    }
    reclaimRetired(false);
}

void VulkanDevice::retireBuffer(BufferHandle handle) {
    if (deferToOpenBatch([this, handle]() { retireBuffer(handle); })) {
        return;
    }
    VulkanBuffer removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!buffers_.remove(handle, &removed)) {
            return;
        }
    }
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        const GpuTicket ticket = currentTicketLocked();
        deferSlotReleaseLocked(BindlessSlotKind::StorageBuffer, removed.info.bindlessIndex, ticket);
        retiredObjects_.push_back(
            {ticket, [this, removed]() mutable { destroyBufferNative(removed); }});
    }
    reclaimRetired(false);
}

void VulkanDevice::retireTexture(TextureHandle handle) {
    if (deferToOpenBatch([this, handle]() { retireTexture(handle); })) {
        return;
    }
    VulkanTexture removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!textures_.remove(handle, &removed)) {
            return;
        }
    }
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        const GpuTicket ticket = currentTicketLocked();
        deferTextureSlotsLocked(removed, ticket);
        retiredObjects_.push_back(
            {ticket, [this, removed]() mutable { destroyTextureNative(removed); }});
    }
    reclaimRetired(false);
}

void VulkanDevice::retireSampler(SamplerHandle handle) {
    VulkanSampler removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!samplers_.remove(handle, &removed)) {
            return;
        }
    }
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        const GpuTicket ticket = currentTicketLocked();
        deferSlotReleaseLocked(BindlessSlotKind::Sampler, removed.bindlessIndex, ticket);
        const VkSampler sampler = removed.sampler;
        retiredObjects_.push_back({ticket, [this, sampler]() {
                                       if (sampler != VK_NULL_HANDLE) {
                                           vkDestroySampler(device_, sampler, allocationCallbacks());
                                       }
                                   }});
    }
    reclaimRetired(false);
}

void VulkanDevice::retireAccelerationStructure(AccelerationStructureHandle handle) {
    if (deferToOpenBatch([this, handle]() { retireAccelerationStructure(handle); })) {
        return;
    }
    VulkanAccelerationStructure removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!accelStructs_.remove(handle, &removed)) {
            return;
        }
    }
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        const GpuTicket ticket = currentTicketLocked();
        deferSlotReleaseLocked(BindlessSlotKind::AccelerationStructure, removed.bindlessIndex,
                               ticket);
        retiredObjects_.push_back(
            {ticket, [this, removed]() mutable { destroyAccelerationStructureNative(removed); }});
    }
    reclaimRetired(false);
}

void VulkanDevice::retirePipeline(PipelineHandle handle) {
    VulkanPipeline removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!pipelines_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.sbtBuffer.valid()) {
        retireBuffer(removed.sbtBuffer);
    }
    if (removed.pipeline != VK_NULL_HANDLE) {
        retireNative([this, pipeline = removed.pipeline]() {
            vkDestroyPipeline(device_, pipeline, allocationCallbacks());
        });
    }
}

void VulkanDevice::retireQueryPool(QueryPoolHandle handle) {
    VulkanQueryPool removed{};
    {
        ResourceWriteLock lock(resourceMutex_);
        if (!queryPools_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.pool != VK_NULL_HANDLE) {
        retireNative([this, pool = removed.pool]() {
            vkDestroyQueryPool(device_, pool, allocationCallbacks());
        });
    }
}

Result<u32> VulkanDevice::reserveSampledTextureSlot() {
    const u32 slot = bindlessHeap_.reserveSampledTexture();
    if (slot == kInvalidBindlessIndex) {
        return Result<u32>::error(StatusCode::AllocationFailed,
                                  "Bindless sampled-texture heap is full");
    }
    std::lock_guard<std::mutex> lock(retireMutex_);
    if (stableSampledSlots_.size() <= slot) {
        stableSampledSlots_.resize(static_cast<usize>(slot) + 1u, 0u);
    }
    stableSampledSlots_[slot] = 1u;
    return slot;
}

Status VulkanDevice::writeSampledTextureSlot(u32 slot, TextureHandle texture) {
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        if (slot >= stableSampledSlots_.size() || stableSampledSlots_[slot] == 0u) {
            return Status::error(StatusCode::InvalidArgument,
                                 "writeSampledTextureSlot: slot was not reserved through "
                                 "reserveSampledTextureSlot()");
        }
    }
    VkImageView view = VK_NULL_HANDLE;
    Format format = Format::Undefined;
    {
        ResourceReadLock lock(resourceMutex_);
        const VulkanTexture* t = textures_.get(texture);
        if (t == nullptr) {
            return Status::error(StatusCode::NotFound, "Invalid TextureHandle");
        }
        if (!hasAnyFlag(t->info.usage, TextureUsage::Sampled)) {
            return Status::error(StatusCode::InvalidArgument,
                                 "writeSampledTextureSlot: texture lacks TextureUsage::Sampled");
        }
        view = t->view;
        format = t->info.format;
    }
    const VkImageLayout layout = isDepthFormat(format)
                                     ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                     : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    for (;;) {
        VulkanBindlessHeap::QueueValues completed{};
        for (usize i = 0u; i < completed.size(); ++i) {
            completed[i] = completedTimelineValue(static_cast<QueueType>(i));
        }
        const auto busy = bindlessHeap_.writeSampledTexture(slot, view, layout, completed);
        if (!busy) {
            return Status::ok();
        }
        // Every copy of the bindless set is read by the GPU (more frames in flight than copies),
        // or a command list being recorded has bound the one in use.
        for (usize i = 0u; i < busy->size(); ++i) {
            Status st = waitTimeline(static_cast<QueueType>(i), (*busy)[i]);
            if (!st.isOk()) {
                return st;
            }
        }
    }
}

VkDescriptorSet VulkanDevice::bindGlobalDescriptorSet(CommandBatch& batch) {
    return batch.bindlessSet == ~0u ? bindlessHeap_.bindSet(batch.bindlessSet)
                                    : bindlessHeap_.set(batch.bindlessSet);
}

void VulkanDevice::releaseSampledTextureSlot(u32 slot) {
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        if (slot >= stableSampledSlots_.size() || stableSampledSlots_[slot] == 0u) {
            return;
        }
        stableSampledSlots_[slot] = 0u;
        deferSlotReleaseLocked(BindlessSlotKind::SampledTexture, slot, currentTicketLocked());
    }
    reclaimRetired(false);
}

Status VulkanDevice::createFallbackResources() {
    // Best effort: a missing fallback only means the released slot keeps its stale descriptor
    // (still never recycled before the GPU is done with it).
    auto warn = [](const char* what, const Status& st) {
        cyveyl::detail::log(LogLevel::Warning, "Bindless fallback %s unavailable: %s", what,
                            st.message.c_str());
    };

    VkBuffer fbBuffer = VK_NULL_HANDLE;
    {
        BufferDesc bd{};
        bd.size = 256ull;
        bd.usage = BufferUsage::Storage | BufferUsage::TransferDst;
        bd.memory = MemoryUsage::GpuOnly;
        bd.registerBindless = false;
        bd.debugName = "Cyveyl.BindlessFallbackBuffer";
        auto res = createBuffer(bd);
        if (res) {
            fallbackBuffer_ = res.value();
            const u8 zeros[256]{};
            Status up = uploadBuffer(fallbackBuffer_, zeros, sizeof(zeros));
            if (!up.isOk()) {
                warn("storage buffer", up);
            }
            if (const VulkanBuffer* b = getBuffer(fallbackBuffer_)) {
                fbBuffer = b->buffer;
            }
        } else {
            warn("storage buffer", res.status());
        }
    }

    VkImageView fbView = VK_NULL_HANDLE;
    {
        TextureDesc td{};
        td.extent = {1u, 1u, 1u};
        td.format = Format::RGBA8_UNORM;
        td.usage = TextureUsage::Sampled | TextureUsage::Storage | TextureUsage::TransferDst;
        td.registerBindless = false;
        td.debugName = "Cyveyl.BindlessFallbackTexture";
        auto res = createTexture(td);
        if (res) {
            fallbackTexture_ = res.value();
            Status st = Status::ok();
            auto cmdRes = beginCommandList(QueueType::Graphics);
            if (cmdRes) {
                auto cmd = cmdRes.takeValue();
                BarrierBatch toGeneral{};
                TextureBarrierDesc b0{};
                b0.texture = fallbackTexture_;
                b0.srcStage = PipelineStage::TopOfPipe;
                b0.dstStage = PipelineStage::Transfer;
                b0.dstAccess = AccessFlags::TransferWrite;
                b0.oldLayout = TextureLayout::Undefined;
                b0.newLayout = TextureLayout::General;
                toGeneral.textureBarriers.push_back(b0);
                cmd->pipelineBarrier(toGeneral);
                ClearColorValue zero{};
                zero.rgba = {0.0f, 0.0f, 0.0f, 0.0f};
                cmd->clearColorTexture(fallbackTexture_, TextureLayout::General, zero);
                BarrierBatch toShaders{};
                TextureBarrierDesc b1{};
                b1.texture = fallbackTexture_;
                b1.srcStage = PipelineStage::Transfer;
                b1.srcAccess = AccessFlags::TransferWrite;
                b1.dstStage = PipelineStage::AllCommands;
                b1.dstAccess = AccessFlags::ShaderRead | AccessFlags::ShaderWrite;
                b1.oldLayout = TextureLayout::General;
                b1.newLayout = TextureLayout::General;
                toShaders.textureBarriers.push_back(b1);
                cmd->pipelineBarrier(toShaders);
                st = submitAndWait(std::move(cmd));
            } else {
                st = cmdRes.status();
            }
            if (!st.isOk()) {
                warn("texture", st);
            } else if (const VulkanTexture* t = getTexture(fallbackTexture_)) {
                fbView = t->view;
            }
        } else {
            warn("texture", res.status());
        }
    }

    VkSampler fbSampler = VK_NULL_HANDLE;
    {
        SamplerDesc sd{};
        sd.minFilter = FilterMode::Nearest;
        sd.magFilter = FilterMode::Nearest;
        sd.mipFilter = FilterMode::Nearest;
        sd.debugName = "Cyveyl.BindlessFallbackSampler";
        auto res = createSampler(sd);
        if (res) {
            fallbackSampler_ = res.value();
            ResourceReadLock lock(resourceMutex_);
            if (const VulkanSampler* s = samplers_.get(fallbackSampler_)) {
                fbSampler = s->sampler;
            }
        } else {
            warn("sampler", res.status());
        }
    }

    VkAccelerationStructureKHR fbTlas = VK_NULL_HANDLE;
    if (bindlessHeap_.hasAccelerationStructureBinding()) {
        TlasDesc tdesc{};
        tdesc.debugName = "Cyveyl.BindlessFallbackTlas";
        auto res = createTlas(tdesc);
        if (res) {
            fallbackTlas_ = res.value();
            ResourceReadLock lock(resourceMutex_);
            if (const VulkanAccelerationStructure* as = accelStructs_.get(fallbackTlas_)) {
                fbTlas = as->handle;
            }
        } else {
            warn("TLAS", res.status());
        }
    }

    bindlessHeap_.setFallbackDescriptors(fbBuffer, 256ull, fbView, VK_IMAGE_LAYOUT_GENERAL, fbView,
                                         fbSampler, fbTlas);
    return Status::ok();
}

void VulkanDevice::destroyFallbackResources() {
    if (fallbackTlas_.valid()) {
        destroyAccelerationStructure(fallbackTlas_);
        fallbackTlas_ = {};
    }
    if (fallbackSampler_.valid()) {
        destroySampler(fallbackSampler_);
        fallbackSampler_ = {};
    }
    if (fallbackTexture_.valid()) {
        destroyTexture(fallbackTexture_);
        fallbackTexture_ = {};
    }
    if (fallbackBuffer_.valid()) {
        destroyBuffer(fallbackBuffer_);
        fallbackBuffer_ = {};
    }
}

// ---------------------------------------------------------------------------------------------
// Device lost & breadcrumbs
// ---------------------------------------------------------------------------------------------

void VulkanDevice::setDeviceLostCallback(DeviceLostCallback callback) {
    std::lock_guard<std::mutex> lock(deviceLostMutex_);
    deviceLostCallback_ = std::move(callback);
}

DeviceLostInfo VulkanDevice::lastDeviceLostInfo() const {
    std::lock_guard<std::mutex> lock(deviceLostMutex_);
    return deviceLostInfo_;
}

u32 VulkanDevice::readLastGpuBreadcrumb() const noexcept {
    return readLastGpuBreadcrumb(QueueType::Graphics);
}

u32 VulkanDevice::readLastGpuBreadcrumb(QueueType queue) const noexcept {
    if (breadcrumbMapped_ == nullptr || allocator_ == VK_NULL_HANDLE) {
        return 0u;
    }
    const u64 slotOffset = static_cast<u64>(queue) * kBreadcrumbSlotStrideBytes;
    // GpuToCpu memory may be non-coherent: invalidate before the host read.
    (void)vmaInvalidateAllocation(allocator_, breadcrumbAllocation_, slotOffset, sizeof(u32));
    const volatile u32* slot =
        breadcrumbMapped_ + static_cast<usize>(slotOffset / sizeof(u32));
    return *slot;
}

void VulkanDevice::registerBreadcrumbLabel(u32 markerId, std::string_view label) {
    std::lock_guard<std::mutex> lock(breadcrumbMutex_);
    // Called for every pass of every frame: no scan, and nothing is written (no allocation) while
    // the pass keeps its name.
    const auto [it, inserted] = breadcrumbLabels_.try_emplace(markerId);
    if (inserted || it->second != label) {
        it->second.assign(label);
    }
}

std::string VulkanDevice::breadcrumbLabel(u32 markerId) const {
    std::lock_guard<std::mutex> lock(breadcrumbMutex_);
    const auto it = breadcrumbLabels_.find(markerId);
    return it != breadcrumbLabels_.end() ? it->second : std::string{};
}

void VulkanDevice::notifyDeviceLost(std::string_view context) {
    const bool alreadyLost = deviceLost_.exchange(true, std::memory_order_acq_rel);
    if (alreadyLost) {
        return;
    }
    if (tlsDeviceLostDeferDepth > 0u &&
        (tlsDeviceLostPendingDevice == nullptr || tlsDeviceLostPendingDevice == this)) {
        // Internal locks are held further up the stack: publish when the outermost
        // DeviceLostNotifyScope exits.
        tlsDeviceLostPendingDevice = this;
        tlsDeviceLostPendingContext = std::string(context);
        return;
    }
    publishDeviceLost(context);
}

void VulkanDevice::publishDeviceLost(std::string_view context) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VulkanDevice.deviceLost");
    CYVEYL_TRACE_LOG(Error, "Cyveyl.Vulkan.DeviceLost", std::string(context).c_str());
    // Called without any queue / staging / retire lock held: the user callback may re-enter the
    // device freely.
    DeviceLostInfo info{};
    info.context = std::string(context);
    info.lastCompletedBreadcrumb = readLastGpuBreadcrumb(QueueType::Graphics);
    info.lastCompletedPassName = breadcrumbLabel(info.lastCompletedBreadcrumb);
    info.lastGraphicsTimeline = queueTimelineValue(QueueType::Graphics);
    info.lastComputeTimeline = queueTimelineValue(QueueType::AsyncCompute);
    info.lastTransferTimeline = queueTimelineValue(QueueType::Transfer);
    const VkQueue gfxQueue = queueState(QueueType::Graphics).queue;
    if (capabilities_.hasDiagnosticCheckpoints && vkGetQueueCheckpointDataNV != nullptr &&
        gfxQueue != VK_NULL_HANDLE) {
        u32 cpCount = 0u;
        vkGetQueueCheckpointDataNV(gfxQueue, &cpCount, nullptr);
        if (cpCount > 0u) {
            std::vector<VkCheckpointDataNV> cps(
                cpCount, VkCheckpointDataNV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
            vkGetQueueCheckpointDataNV(gfxQueue, &cpCount, cps.data());
            for (const auto& cp : cps) {
                const u32 id = static_cast<u32>(reinterpret_cast<uintptr_t>(cp.pCheckpointMarker));
                const std::string lbl = breadcrumbLabel(id);
                info.activeCheckpoints.push_back(lbl.empty() ? ("Marker#" + std::to_string(id))
                                                             : lbl);
            }
        }
    }
    DeviceLostCallback cb{};
    {
        std::lock_guard<std::mutex> lock(deviceLostMutex_);
        deviceLostInfo_ = info;
        cb = deviceLostCallback_;
    }
    if (cb) {
        cb(info);
    }
}

void VulkanDevice::simulateDeviceLostForTesting(std::string_view reason) {
    notifyDeviceLost(reason.empty() ? "SimulatedDeviceLost" : reason);
}

Result<std::unique_ptr<Swapchain>> VulkanDevice::createSwapchain(const SwapchainDesc& desc) {
    if (headless_) {
        return Result<std::unique_ptr<Swapchain>>::error(
            StatusCode::UnsupportedFeature,
            "Cannot create a Swapchain on a Device initialized with headless=true");
    }
    auto sc = std::make_unique<VulkanSwapchain>(*this);
    Status st = sc->initialize(desc);
    if (!st.isOk()) {
        return st;
    }
    return std::unique_ptr<Swapchain>(std::move(sc));
}

} // namespace cyveyl::rhi::vk

namespace cyveyl::rhi {

Result<std::unique_ptr<Device>> createVulkanDevice(const DeviceDesc& desc) {
    auto dev = std::make_unique<vk::VulkanDevice>();
    Status st = dev->initialize(desc);
    if (!st.isOk()) {
        return st;
    }
    return std::unique_ptr<Device>(std::move(dev));
}

} // namespace cyveyl::rhi
