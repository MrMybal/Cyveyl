#include "rhi/vulkan/VulkanDevice.h"
#include "rhi/vulkan/VulkanCommandList.h"
#include "rhi/vulkan/VulkanSwapchain.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>

namespace cyveyl::rhi::vk {

namespace {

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

VkImageCreateInfo makeVkImageCreateInfo(const TextureDesc& desc, bool aliased) {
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
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = toVkImageUsage(desc.usage);
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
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

} // namespace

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

    if (self != nullptr && self->validationCallback_) {
        self->validationCallback_(sev, msg);
    } else if (sev != ValidationSeverity::Info) {
        std::fprintf(stderr, "[Vulkan %s] %s\n",
                     sev == ValidationSeverity::Error ? "ERROR" : "WARN", msg);
    }
    return VK_FALSE;
}

VulkanDevice::~VulkanDevice() {
    shutdown();
}

Status VulkanDevice::initialize(const DeviceDesc& desc) {
    shutdown();
    headless_ = desc.headless;
    validationCallback_ = desc.validationCallback;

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
    }

    const u32 requestedApiVersion =
        (loaderApiVersion >= VK_API_VERSION_1_4) ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3;

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = desc.applicationName.c_str();
    appInfo.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    appInfo.pEngineName = "Cyveyl";
    appInfo.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    appInfo.apiVersion = requestedApiVersion;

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

    VkValidationFeaturesEXT validationFeatures{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    VkValidationFeatureEnableEXT gpuAssisted = VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT;
    if (hasDebugUtils && (validationEnabled_ || desc.enableValidation)) {
        instanceInfo.pNext = &messengerInfo;
        if (validationEnabled_ && desc.enableGpuAssistedValidation &&
            hasExtension(availableExts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)) {
            validationFeatures.enabledValidationFeatureCount = 1u;
            validationFeatures.pEnabledValidationFeatures = &gpuAssisted;
            messengerInfo.pNext = &validationFeatures;
        }
    }

    VkResult res = vkCreateInstance(&instanceInfo, nullptr, &instance_);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res, "vkCreateInstance");
    }
    volkLoadInstance(instance_);

    if (hasDebugUtils && vkCreateDebugUtilsMessengerEXT != nullptr &&
        (validationEnabled_ || desc.enableValidation)) {
        vkCreateDebugUtilsMessengerEXT(instance_, &messengerInfo, nullptr, &debugMessenger_);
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
        physicalDevice_ = physicalDevices[static_cast<usize>(desc.preferredDeviceIndex)];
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
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &props12;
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
    const bool extSer =
        extRayQuery &&
        hasExtension(devExts, VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
    const bool extDescBuffer = hasExtension(devExts, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
    const bool extSwapchain =
        !headless_ && hasExtension(devExts, VK_KHR_SWAPCHAIN_EXTENSION_NAME);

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
    VkPhysicalDeviceDescriptorBufferFeaturesEXT queryDescBuffer{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT};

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
    if (extDescBuffer) {
        appendQuery(&queryDescBuffer, queryDescBuffer.pNext);
    }

    vkGetPhysicalDeviceFeatures2(physicalDevice_, &query2);

    // Populate capabilities
    capabilities_.apiVersionMajor = VK_API_VERSION_MAJOR(props2.properties.apiVersion);
    capabilities_.apiVersionMinor = VK_API_VERSION_MINOR(props2.properties.apiVersion);
    capabilities_.apiVersionPatch = VK_API_VERSION_PATCH(props2.properties.apiVersion);
    capabilities_.vendorId = props2.properties.vendorID;
    capabilities_.deviceId = props2.properties.deviceID;
    capabilities_.driverVersion = props2.properties.driverVersion;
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
    capabilities_.hasMeshShaders =
        extMeshShader && queryMesh.meshShader == VK_TRUE && queryMesh.taskShader == VK_TRUE;
    capabilities_.hasClusterAccelerationStructure =
        extClas && capabilities_.hasRayQuery &&
        queryClas.clusterAccelerationStructure == VK_TRUE;
    capabilities_.hasShaderExecutionReordering =
        extSer && capabilities_.hasRayQuery &&
        querySer.rayTracingInvocationReorder == VK_TRUE;
    capabilities_.hasDescriptorBuffer =
        extDescBuffer && queryDescBuffer.descriptorBuffer == VK_TRUE;
    capabilities_.hasTextureCompressionBc = (query2.features.textureCompressionBC == VK_TRUE);
    capabilities_.hasTextureCompressionAstc =
        (query2.features.textureCompressionASTC_LDR == VK_TRUE);

    capabilities_.timestampPeriodNs = props2.properties.limits.timestampPeriod;
    capabilities_.maxPushConstantsSize = props2.properties.limits.maxPushConstantsSize;
    capabilities_.maxBindlessSampledImages =
        props12.maxDescriptorSetUpdateAfterBindSampledImages;
    capabilities_.maxBindlessStorageImages =
        props12.maxDescriptorSetUpdateAfterBindStorageImages;
    capabilities_.maxBindlessStorageBuffers =
        props12.maxDescriptorSetUpdateAfterBindStorageBuffers;
    capabilities_.maxBindlessSamplers = props12.maxDescriptorSetUpdateAfterBindSamplers;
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

    std::set<u32> uniqueFamilies = {graphicsFamily, computeFamily, transferFamily};
    std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
    const f32 queuePriority = 1.0f;
    for (const u32 fam : uniqueFamilies) {
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = fam;
        qci.queueCount = 1u;
        qci.pQueuePriorities = &queuePriority;
        queueCreateInfos.push_back(qci);
    }

    // Build enabled device extensions & feature chain
    std::vector<const char*> enabledDeviceExts;
    if (extSwapchain) {
        enabledDeviceExts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }

    VkPhysicalDeviceFeatures2 enable2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    enable2.features.geometryShader = query2.features.geometryShader;
    enable2.features.shaderInt64 = query2.features.shaderInt64;
    enable2.features.shaderInt16 = query2.features.shaderInt16;
    enable2.features.fragmentStoresAndAtomics = query2.features.fragmentStoresAndAtomics;
    enable2.features.shaderStorageImageWriteWithoutFormat =
        query2.features.shaderStorageImageWriteWithoutFormat;
    enable2.features.samplerAnisotropy = query2.features.samplerAnisotropy;
    enable2.features.multiDrawIndirect = query2.features.multiDrawIndirect;
    enable2.features.drawIndirectFirstInstance = query2.features.drawIndirectFirstInstance;
    enable2.features.textureCompressionBC = query2.features.textureCompressionBC;
    enable2.features.textureCompressionASTC_LDR = query2.features.textureCompressionASTC_LDR;

    VkPhysicalDeviceVulkan11Features enable11{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    enable11.storageBuffer16BitAccess = query11.storageBuffer16BitAccess;
    enable11.shaderDrawParameters = query11.shaderDrawParameters;

    VkPhysicalDeviceVulkan12Features enable12{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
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
    enable12.descriptorBindingPartiallyBound = VK_TRUE;
    enable12.runtimeDescriptorArray = VK_TRUE;
    enable12.scalarBlockLayout = VK_TRUE;
    enable12.timelineSemaphore = VK_TRUE;
    enable12.bufferDeviceAddress = VK_TRUE;
    enable12.drawIndirectCount = query12.drawIndirectCount;

    VkPhysicalDeviceVulkan13Features enable13{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    enable13.synchronization2 = VK_TRUE;
    enable13.dynamicRendering = VK_TRUE;
    enable13.maintenance4 = query13.maintenance4;

    enable2.pNext = &enable11;
    enable11.pNext = &enable12;
    enable12.pNext = &enable13;

    void** enableTail = &enable13.pNext;
    auto appendEnable = [&](void* featStruct, void*& nextField) {
        *enableTail = featStruct;
        nextField = nullptr;
        enableTail = &nextField;
    };

    VkPhysicalDeviceRayQueryFeaturesKHR enableRayQuery{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR enableAccel{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR enableRtPipeline{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    VkPhysicalDeviceMeshShaderFeaturesEXT enableMesh{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceClusterAccelerationStructureFeaturesNV enableClas{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV};
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV enableSer{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV};

    if (capabilities_.hasRayQuery) {
        enabledDeviceExts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        enabledDeviceExts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        enabledDeviceExts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        enableRayQuery.rayQuery = VK_TRUE;
        enableAccel.accelerationStructure = VK_TRUE;
        enableAccel.descriptorBindingAccelerationStructureUpdateAfterBind =
            queryAccel.descriptorBindingAccelerationStructureUpdateAfterBind;
        appendEnable(&enableRayQuery, enableRayQuery.pNext);
        appendEnable(&enableAccel, enableAccel.pNext);
    }
    if (capabilities_.hasRayTracingPipeline) {
        enabledDeviceExts.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        enableRtPipeline.rayTracingPipeline = VK_TRUE;
        appendEnable(&enableRtPipeline, enableRtPipeline.pNext);
    }
    if (capabilities_.hasMeshShaders) {
        enabledDeviceExts.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
        enableMesh.meshShader = VK_TRUE;
        enableMesh.taskShader = VK_TRUE;
        appendEnable(&enableMesh, enableMesh.pNext);
    }
    if (capabilities_.hasClusterAccelerationStructure) {
        enabledDeviceExts.push_back(VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        enableClas.clusterAccelerationStructure = VK_TRUE;
        appendEnable(&enableClas, enableClas.pNext);
    }
    if (capabilities_.hasShaderExecutionReordering) {
        enabledDeviceExts.push_back(VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
        enableSer.rayTracingInvocationReorder = VK_TRUE;
        appendEnable(&enableSer, enableSer.pNext);
    }

    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = &enable2;
    deviceInfo.queueCreateInfoCount = static_cast<u32>(queueCreateInfos.size());
    deviceInfo.pQueueCreateInfos = queueCreateInfos.data();
    deviceInfo.enabledExtensionCount = static_cast<u32>(enabledDeviceExts.size());
    deviceInfo.ppEnabledExtensionNames =
        enabledDeviceExts.empty() ? nullptr : enabledDeviceExts.data();

    res = vkCreateDevice(physicalDevice_, &deviceInfo, nullptr, &device_);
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

        VkSemaphoreTypeCreateInfo typeInfo{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        typeInfo.initialValue = 0ull;

        VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        semInfo.pNext = &typeInfo;
        res = vkCreateSemaphore(device_, &semInfo, nullptr, &queues_[i].timelineSemaphore);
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
    vmaInfo.vulkanApiVersion = VK_API_VERSION_1_3;

    res = vmaCreateAllocator(&vmaInfo, &allocator_);
    if (res != VK_SUCCESS) {
        shutdown();
        return vkErrorStatus(StatusCode::DeviceCreationFailed, res, "vmaCreateAllocator");
    }

    // Initialize global BindlessHeap
    const bool enableBindlessTlas =
        capabilities_.hasRayQuery &&
        (queryAccel.descriptorBindingAccelerationStructureUpdateAfterBind == VK_TRUE);
    Status bindlessStatus = bindlessHeap_.initialize(
        device_, desc.bindlessConfig, props12, enableBindlessTlas, false);
    if (!bindlessStatus.isOk()) {
        shutdown();
        return bindlessStatus;
    }

    return Status::ok();
}

void VulkanDevice::shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
    }

    // Destroy all remaining tracked resources cleanly
    pipelines_.forEachAlive([&](PipelineHandle, VulkanPipeline& p) {
        if (p.pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, p.pipeline, nullptr);
        }
    });
    pipelines_.clear();

    shaders_.forEachAlive([&](ShaderHandle, VulkanShader& s) {
        if (s.module != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device_, s.module, nullptr);
        }
    });
    shaders_.clear();

    queryPools_.forEachAlive([&](QueryPoolHandle, VulkanQueryPool& qp) {
        if (qp.pool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(device_, qp.pool, nullptr);
        }
    });
    queryPools_.clear();

    accelStructs_.forEachAlive([&](AccelerationStructureHandle, VulkanAccelerationStructure& as) {
        if (as.handle != VK_NULL_HANDLE && vkDestroyAccelerationStructureKHR != nullptr) {
            vkDestroyAccelerationStructureKHR(device_, as.handle, nullptr);
        }
    });
    accelStructs_.clear();

    samplers_.forEachAlive([&](SamplerHandle, VulkanSampler& s) {
        if (s.sampler != VK_NULL_HANDLE) {
            vkDestroySampler(device_, s.sampler, nullptr);
        }
    });
    samplers_.clear();

    textures_.forEachAlive([&](TextureHandle, VulkanTexture& t) {
        for (VkImageView mv : t.mipViews) {
            if (mv != VK_NULL_HANDLE) {
                vkDestroyImageView(device_, mv, nullptr);
            }
        }
        if (t.view != VK_NULL_HANDLE) {
            vkDestroyImageView(device_, t.view, nullptr);
        }
        if (t.ownsImage && t.image != VK_NULL_HANDLE) {
            if (t.aliased) {
                vkDestroyImage(device_, t.image, nullptr);
            } else {
                vmaDestroyImage(allocator_, t.image, t.allocation);
            }
        }
    });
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
        for (auto& b : q.freeBatches) {
            if (b.pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device_, b.pool, nullptr);
            }
        }
        q.freeBatches.clear();
        for (auto& b : q.inFlightBatches) {
            if (b.pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device_, b.pool, nullptr);
            }
        }
        q.inFlightBatches.clear();
        if (q.timelineSemaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(device_, q.timelineSemaphore, nullptr);
            q.timelineSemaphore = VK_NULL_HANDLE;
        }
        q.queue = VK_NULL_HANDLE;
        q.familyIndex = kInvalidIndex;
        q.lastSubmittedValue = 0ull;
    }

    if (allocator_ != VK_NULL_HANDLE) {
        vmaDestroyAllocator(allocator_);
        allocator_ = VK_NULL_HANDLE;
    }
    if (device_ != VK_NULL_HANDLE) {
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (debugMessenger_ != VK_NULL_HANDLE && vkDestroyDebugUtilsMessengerEXT != nullptr) {
        vkDestroyDebugUtilsMessengerEXT(instance_, debugMessenger_, nullptr);
        debugMessenger_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    physicalDevice_ = VK_NULL_HANDLE;
    validationEnabled_ = false;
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

const VulkanBuffer* VulkanDevice::getBuffer(BufferHandle handle) const noexcept {
    std::lock_guard<std::mutex> lock(resourceMutex_);
    return buffers_.get(handle);
}

const VulkanTexture* VulkanDevice::getTexture(TextureHandle handle) const noexcept {
    std::lock_guard<std::mutex> lock(resourceMutex_);
    return textures_.get(handle);
}

const VulkanPipeline* VulkanDevice::getPipeline(PipelineHandle handle) const noexcept {
    std::lock_guard<std::mutex> lock(resourceMutex_);
    return pipelines_.get(handle);
}

const VulkanQueryPool* VulkanDevice::getQueryPool(QueryPoolHandle handle) const noexcept {
    std::lock_guard<std::mutex> lock(resourceMutex_);
    return queryPools_.get(handle);
}

Result<BufferHandle> VulkanDevice::createBuffer(const BufferDesc& desc) {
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
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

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
    }

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return buffers_.insert(vkBuf);
}

void VulkanDevice::destroyBuffer(BufferHandle handle) {
    VulkanBuffer removed{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
        if (!buffers_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.info.bindlessIndex != kInvalidBindlessIndex) {
        bindlessHeap_.unregisterStorageBuffer(removed.info.bindlessIndex);
    }
    if (removed.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator_, removed.buffer, removed.allocation);
    }
}

Result<BufferInfo> VulkanDevice::bufferInfo(BufferHandle handle) const {
    std::lock_guard<std::mutex> lock(resourceMutex_);
    const VulkanBuffer* b = buffers_.get(handle);
    if (b == nullptr) {
        return Result<BufferInfo>::error(StatusCode::NotFound, "Invalid BufferHandle");
    }
    return b->info;
}

u64 VulkanDevice::getBufferDeviceAddress(BufferHandle handle) const noexcept {
    std::lock_guard<std::mutex> lock(resourceMutex_);
    const VulkanBuffer* b = buffers_.get(handle);
    return (b != nullptr) ? b->info.deviceAddress : kInvalidDeviceAddress;
}

Result<void*> VulkanDevice::mapBuffer(BufferHandle handle) {
    VulkanBuffer buf{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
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
        std::lock_guard<std::mutex> lock(resourceMutex_);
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
    if (data == nullptr || sizeBytes == 0ull) {
        return Status::error(StatusCode::InvalidArgument, "Invalid readback data or size");
    }
    VulkanBuffer src{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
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

Status VulkanDevice::uploadBuffer(BufferHandle handle, const void* data, u64 sizeBytes,
                                  u64 dstOffset) {
    if (data == nullptr || sizeBytes == 0ull) {
        return Status::error(StatusCode::InvalidArgument, "Invalid upload data or size");
    }
    VulkanBuffer dst{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
        const VulkanBuffer* b = buffers_.get(handle);
        if (b == nullptr) {
            return Status::error(StatusCode::NotFound, "Invalid BufferHandle");
        }
        dst = *b;
    }
    if (dstOffset + sizeBytes > dst.info.size) {
        return Status::error(StatusCode::OutOfBounds, "Buffer upload exceeds buffer size");
    }

    // Fast path: host-visible persistently mapped buffer
    if (dst.info.mappedData != nullptr) {
        std::memcpy(static_cast<u8*>(dst.info.mappedData) + dstOffset, data,
                    static_cast<usize>(sizeBytes));
        vmaFlushAllocation(allocator_, dst.allocation, dstOffset, sizeBytes);
        return Status::ok();
    }

    // Staging path for GPU-only buffers
    BufferDesc stagingDesc{};
    stagingDesc.size = sizeBytes;
    stagingDesc.usage = BufferUsage::TransferSrc;
    stagingDesc.memory = MemoryUsage::CpuToGpu;
    stagingDesc.registerBindless = false;
    stagingDesc.debugName = "Cyveyl.UploadStaging";

    auto stagingRes = createBuffer(stagingDesc);
    if (!stagingRes) {
        return stagingRes.status();
    }
    const BufferHandle staging = stagingRes.value();

    auto stagingInfo = bufferInfo(staging);
    std::memcpy(stagingInfo.value().mappedData, data, static_cast<usize>(sizeBytes));

    auto cmdRes = beginCommandList(QueueType::Graphics);
    if (!cmdRes) {
        destroyBuffer(staging);
        return cmdRes.status();
    }
    cmdRes.value()->copyBuffer(staging, handle, sizeBytes, 0ull, dstOffset);
    Status submitSt = submitAndWait(cmdRes.takeValue());
    destroyBuffer(staging);
    return submitSt;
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

    VkImageView view = VK_NULL_HANDLE;
    const VkResult res = vkCreateImageView(device_, &viewInfo, nullptr, &view);
    if (res != VK_SUCCESS) {
        if (aliased) {
            vkDestroyImage(device_, image, nullptr);
        } else {
            vmaDestroyImage(allocator_, image, allocation);
        }
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vkCreateImageView");
    }

    setVkObjectName(device_, VK_OBJECT_TYPE_IMAGE, reinterpret_cast<u64>(image), desc.debugName);
    if (!desc.debugName.empty()) {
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

    if (desc.registerBindless) {
        if (hasAnyFlag(desc.usage, TextureUsage::Sampled)) {
            const VkImageLayout sampledLayout = isDepthFormat(desc.format)
                                                    ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                    : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            tex.info.bindlessSampledIndex =
                bindlessHeap_.registerSampledTexture(view, sampledLayout);
        }
        if (hasAnyFlag(desc.usage, TextureUsage::Storage)) {
            if (tex.info.mipLevels == 1u) {
                tex.info.bindlessStorageIndex = bindlessHeap_.registerStorageTexture(view);
                tex.info.bindlessMipStorageIndices.push_back(tex.info.bindlessStorageIndex);
            } else {
                tex.mipViews.reserve(tex.info.mipLevels);
                tex.info.bindlessMipStorageIndices.reserve(tex.info.mipLevels);
                for (u32 mip = 0u; mip < tex.info.mipLevels; ++mip) {
                    VkImageViewCreateInfo mvInfo = viewInfo;
                    mvInfo.subresourceRange.baseMipLevel = mip;
                    mvInfo.subresourceRange.levelCount = 1u;
                    VkImageView mv = VK_NULL_HANDLE;
                    if (vkCreateImageView(device_, &mvInfo, nullptr, &mv) == VK_SUCCESS) {
                        tex.mipViews.push_back(mv);
                        const u32 slot = bindlessHeap_.registerStorageTexture(mv);
                        tex.info.bindlessMipStorageIndices.push_back(slot);
                        if (mip == 0u) {
                            tex.info.bindlessStorageIndex = slot;
                        }
                    }
                }
            }
        }
    }

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return textures_.insert(tex);
}

Result<TextureHandle> VulkanDevice::createTexture(const TextureDesc& desc) {
    if (desc.format == Format::Undefined || desc.extent.width == 0u || desc.extent.height == 0u) {
        return Result<TextureHandle>::error(StatusCode::InvalidArgument,
                                            "Invalid texture format or zero extent");
    }

    const VkImageCreateInfo imgInfo = makeVkImageCreateInfo(desc, false);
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

    const VkImageCreateInfo imgInfo = makeVkImageCreateInfo(desc, true);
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

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return memoryBlocks_.insert(block);
}

void VulkanDevice::freeTransientMemoryBlock(MemoryBlockHandle block) {
    VulkanMemoryBlock removed{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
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
        std::lock_guard<std::mutex> lock(resourceMutex_);
        const VulkanMemoryBlock* found = memoryBlocks_.get(block);
        if (found == nullptr) {
            return Result<TextureHandle>::error(StatusCode::NotFound,
                                                "Invalid MemoryBlockHandle");
        }
        mb = *found;
    }

    const VkImageCreateInfo imgInfo = makeVkImageCreateInfo(desc, true);
    VkImage image = VK_NULL_HANDLE;
    VkResult res = vkCreateImage(device_, &imgInfo, nullptr, &image);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vkCreateImage(Aliased)");
    }

    VkMemoryRequirements memReq{};
    vkGetImageMemoryRequirements(device_, image, &memReq);
    if (offsetBytes + memReq.size > mb.size || (offsetBytes % memReq.alignment) != 0ull) {
        vkDestroyImage(device_, image, nullptr);
        return Result<TextureHandle>::error(StatusCode::OutOfBounds,
                                            "Aliased texture offset/size invalid for memory block");
    }

    res = vmaBindImageMemory2(allocator_, mb.allocation, offsetBytes, image, nullptr);
    if (res != VK_SUCCESS) {
        vkDestroyImage(device_, image, nullptr);
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vmaBindImageMemory2");
    }

    return finalizeTextureCreation(image, VK_NULL_HANDLE, desc, true);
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

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return textures_.insert(tex);
}

void VulkanDevice::destroyTexture(TextureHandle handle) {
    VulkanTexture removed{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
        if (!textures_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.info.bindlessSampledIndex != kInvalidBindlessIndex) {
        bindlessHeap_.unregisterSampledTexture(removed.info.bindlessSampledIndex);
    }
    if (!removed.info.bindlessMipStorageIndices.empty()) {
        for (const u32 slot : removed.info.bindlessMipStorageIndices) {
            if (slot != kInvalidBindlessIndex) {
                bindlessHeap_.unregisterStorageTexture(slot);
            }
        }
    } else if (removed.info.bindlessStorageIndex != kInvalidBindlessIndex) {
        bindlessHeap_.unregisterStorageTexture(removed.info.bindlessStorageIndex);
    }
    for (VkImageView mv : removed.mipViews) {
        if (mv != VK_NULL_HANDLE) {
            vkDestroyImageView(device_, mv, nullptr);
        }
    }
    if (removed.view != VK_NULL_HANDLE) {
        vkDestroyImageView(device_, removed.view, nullptr);
    }
    if (removed.ownsImage && removed.image != VK_NULL_HANDLE) {
        if (removed.aliased) {
            vkDestroyImage(device_, removed.image, nullptr);
        } else {
            vmaDestroyImage(allocator_, removed.image, removed.allocation);
        }
    }
}

Result<TextureInfo> VulkanDevice::textureInfo(TextureHandle handle) const {
    std::lock_guard<std::mutex> lock(resourceMutex_);
    const VulkanTexture* t = textures_.get(handle);
    if (t == nullptr) {
        return Result<TextureInfo>::error(StatusCode::NotFound, "Invalid TextureHandle");
    }
    return t->info;
}

Status VulkanDevice::uploadTextureMips(TextureHandle handle, std::span<const TextureMipUpload> mips,
                                       TextureLayout finalLayout) {
    if (mips.empty()) {
        return Status::ok();
    }
    auto infoRes = textureInfo(handle);
    if (!infoRes) {
        return infoRes.status();
    }
    const TextureInfo info = infoRes.value();

    // Calculate total aligned staging buffer size across all mip uploads
    std::vector<u64> offsets(mips.size(), 0ull);
    u64 totalBytes = 0ull;
    for (usize i = 0; i < mips.size(); ++i) {
        if (mips[i].mipLevel >= info.mipLevels || mips[i].arrayLayer >= info.arrayLayers) {
            return Status::error(StatusCode::OutOfBounds,
                                 "uploadTextureMips mipLevel or arrayLayer out of range");
        }
        totalBytes = alignUp(totalBytes, 16ull);
        offsets[i] = totalBytes;
        totalBytes += mips[i].data.size();
    }
    if (totalBytes == 0ull) {
        return Status::ok();
    }

    BufferDesc stgDesc{};
    stgDesc.size = alignUp(totalBytes, 16ull);
    stgDesc.usage = BufferUsage::TransferSrc;
    stgDesc.memory = MemoryUsage::CpuToGpu;
    stgDesc.registerBindless = false;
    stgDesc.debugName = "Cyveyl.TextureUploadStaging";
    auto stgRes = createBuffer(stgDesc);
    if (!stgRes) {
        return stgRes.status();
    }
    const BufferHandle staging = stgRes.value();

    auto stgInfo = bufferInfo(staging);
    if (!stgInfo || stgInfo.value().mappedData == nullptr) {
        destroyBuffer(staging);
        return Status::error(StatusCode::InternalError, "Staging buffer not host-mapped");
    }
    u8* dstPtr = static_cast<u8*>(stgInfo.value().mappedData);
    for (usize i = 0; i < mips.size(); ++i) {
        if (!mips[i].data.empty()) {
            std::memcpy(dstPtr + offsets[i], mips[i].data.data(), mips[i].data.size());
        }
    }

    auto cmdRes = beginCommandList(QueueType::Graphics);
    if (!cmdRes) {
        destroyBuffer(staging);
        return cmdRes.status();
    }
    auto cmd = cmdRes.takeValue();

    // Transition entire image Undefined -> TransferDst
    BarrierBatch toTransfer{};
    TextureBarrierDesc tb0{};
    tb0.texture = handle;
    tb0.srcStage = PipelineStage::TopOfPipe;
    tb0.srcAccess = AccessFlags::None;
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
        reg.bufferOffset = offsets[i];
        reg.mipLevel = mip;
        reg.baseArrayLayer = mips[i].arrayLayer;
        reg.layerCount = 1u;
        reg.textureExtent = {mw, mh, md};
        cmd->copyBufferToTexture(staging, handle, TextureLayout::TransferDst, reg);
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

    Status st = submitAndWait(std::move(cmd));
    destroyBuffer(staging);
    return st;
}

Result<SamplerHandle> VulkanDevice::createSampler(const SamplerDesc& desc) {
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = toVkFilter(desc.magFilter);
    info.minFilter = toVkFilter(desc.minFilter);
    info.mipmapMode = toVkMipmapMode(desc.mipFilter);
    info.addressModeU = toVkAddressMode(desc.addressU);
    info.addressModeV = toVkAddressMode(desc.addressV);
    info.addressModeW = toVkAddressMode(desc.addressW);
    info.anisotropyEnable = (desc.maxAnisotropy > 1.0f) ? VK_TRUE : VK_FALSE;
    info.maxAnisotropy = desc.maxAnisotropy;
    info.minLod = desc.minLod;
    info.maxLod = desc.maxLod;
    info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;

    VulkanSampler s{};
    const VkResult res = vkCreateSampler(device_, &info, nullptr, &s.sampler);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vkCreateSampler");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_SAMPLER, reinterpret_cast<u64>(s.sampler),
                    desc.debugName);
    s.bindlessIndex = bindlessHeap_.registerSampler(s.sampler);

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return samplers_.insert(s);
}

void VulkanDevice::destroySampler(SamplerHandle handle) {
    VulkanSampler removed{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
        if (!samplers_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.bindlessIndex != kInvalidBindlessIndex) {
        bindlessHeap_.unregisterSampler(removed.bindlessIndex);
    }
    if (removed.sampler != VK_NULL_HANDLE) {
        vkDestroySampler(device_, removed.sampler, nullptr);
    }
}

u32 VulkanDevice::getSamplerBindlessIndex(SamplerHandle handle) const noexcept {
    std::lock_guard<std::mutex> lock(resourceMutex_);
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

    VulkanShader s{};
    s.stage = desc.stage;
    s.entryPoint = desc.entryPoint.empty() ? "main" : desc.entryPoint;
    const VkResult res = vkCreateShaderModule(device_, &info, nullptr, &s.module);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::InvalidSpirv, res, "vkCreateShaderModule");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_SHADER_MODULE, reinterpret_cast<u64>(s.module),
                    desc.debugName);

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return shaders_.insert(std::move(s));
}

void VulkanDevice::destroyShader(ShaderHandle handle) {
    VulkanShader removed{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
        if (!shaders_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.module != VK_NULL_HANDLE) {
        vkDestroyShaderModule(device_, removed.module, nullptr);
    }
}

Result<PipelineHandle> VulkanDevice::createComputePipeline(const ComputePipelineDesc& desc) {
    VulkanShader shader{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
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

    VkComputePipelineCreateInfo pipeInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeInfo.stage = stageInfo;
    pipeInfo.layout = bindlessHeap_.pipelineLayout();

    VulkanPipeline p{};
    p.bindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
    const VkResult res =
        vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1u, &pipeInfo, nullptr, &p.pipeline);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::PipelineCreationFailed, res, "vkCreateComputePipelines");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_PIPELINE, reinterpret_cast<u64>(p.pipeline),
                    desc.debugName);

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return pipelines_.insert(p);
}

Result<PipelineHandle> VulkanDevice::createGraphicsPipeline(const GraphicsPipelineDesc& desc) {
    const bool isMeshPipeline = desc.meshShader.valid();
    VulkanShader vs{};
    VulkanShader ts{};
    VulkanShader ms{};
    VulkanShader fs{};
    bool hasTs = false;
    bool hasFs = false;
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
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
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depthStencil.depthTestEnable = desc.depthTestEnable ? VK_TRUE : VK_FALSE;
    depthStencil.depthWriteEnable = desc.depthWriteEnable ? VK_TRUE : VK_FALSE;
    depthStencil.depthCompareOp = toVkCompareOp(desc.depthCompareOp);

    std::vector<VkPipelineColorBlendAttachmentState> blendAttachments(desc.colorFormats.size());
    for (auto& ba : blendAttachments) {
        ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        if (desc.blendMode == BlendMode::AlphaBlend) {
            ba.blendEnable = VK_TRUE;
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.colorBlendOp = VK_BLEND_OP_ADD;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.alphaBlendOp = VK_BLEND_OP_ADD;
        } else if (desc.blendMode == BlendMode::Additive) {
            ba.blendEnable = VK_TRUE;
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.colorBlendOp = VK_BLEND_OP_ADD;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.alphaBlendOp = VK_BLEND_OP_ADD;
        }
    }

    VkPipelineColorBlendStateCreateInfo colorBlend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    colorBlend.attachmentCount = static_cast<u32>(blendAttachments.size());
    colorBlend.pAttachments = blendAttachments.empty() ? nullptr : blendAttachments.data();

    const std::array<VkDynamicState, 2> dynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };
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
        vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1u, &pipeInfo, nullptr, &p.pipeline);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::PipelineCreationFailed, res, "vkCreateGraphicsPipelines");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_PIPELINE, reinterpret_cast<u64>(p.pipeline),
                    desc.debugName);

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return pipelines_.insert(p);
}

void VulkanDevice::destroyPipeline(PipelineHandle handle) {
    VulkanPipeline removed{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
        if (!pipelines_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device_, removed.pipeline, nullptr);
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
    const VkResult res = vkCreateQueryPool(device_, &info, nullptr, &qp.pool);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::AllocationFailed, res, "vkCreateQueryPool");
    }

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return queryPools_.insert(qp);
}

void VulkanDevice::destroyQueryPool(QueryPoolHandle handle) {
    VulkanQueryPool removed{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
        if (!queryPools_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.pool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device_, removed.pool, nullptr);
    }
}

Result<std::vector<u64>> VulkanDevice::resolveTimestampQueries(QueryPoolHandle handle,
                                                               u32 firstQuery, u32 queryCount) {
    VulkanQueryPool qp{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
        const VulkanQueryPool* found = queryPools_.get(handle);
        if (found == nullptr) {
            return Result<std::vector<u64>>::error(StatusCode::NotFound,
                                                   "Invalid QueryPoolHandle");
        }
        qp = *found;
    }
    if (queryCount == 0u || firstQuery + queryCount > qp.queryCount) {
        return Result<std::vector<u64>>::error(StatusCode::OutOfBounds,
                                               "Timestamp query range out of bounds");
    }

    std::vector<u64> timestamps(queryCount, 0ull);
    const VkResult res = vkGetQueryPoolResults(
        device_, qp.pool, firstQuery, queryCount, timestamps.size() * sizeof(u64),
        timestamps.data(), sizeof(u64), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::InternalError, res, "vkGetQueryPoolResults");
    }
    return timestamps;
}

Result<AccelerationStructureHandle> VulkanDevice::createBlas(const BlasDesc& desc) {
    if (!capabilities_.hasRayQuery || vkCreateAccelerationStructureKHR == nullptr) {
        return Result<AccelerationStructureHandle>::error(
            StatusCode::UnsupportedFeature,
            "VK_KHR_acceleration_structure / VK_KHR_ray_query not supported on this GPU");
    }
    if (desc.geometries.empty()) {
        return Result<AccelerationStructureHandle>::error(StatusCode::InvalidArgument,
                                                          "BLAS requires at least one geometry");
    }

    std::vector<VkAccelerationStructureGeometryKHR> vkGeoms;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    std::vector<u32> primCounts;
    vkGeoms.reserve(desc.geometries.size());
    ranges.reserve(desc.geometries.size());
    primCounts.reserve(desc.geometries.size());

    for (const auto& g : desc.geometries) {
        const u64 vAddr = getBufferDeviceAddress(g.vertexBuffer);
        const u64 iAddr = getBufferDeviceAddress(g.indexBuffer);
        if (vAddr == 0ull || iAddr == 0ull || g.vertexCount == 0u || g.triangleCount == 0u) {
            return Result<AccelerationStructureHandle>::error(
                StatusCode::InvalidArgument, "Invalid vertex/index buffer in BlasGeometryInput");
        }
        VkAccelerationStructureGeometryKHR vg{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        vg.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        vg.flags = g.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0u;
        vg.geometry.triangles.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        vg.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        vg.geometry.triangles.vertexData.deviceAddress = vAddr + g.vertexOffset;
        vg.geometry.triangles.vertexStride = g.vertexStride;
        vg.geometry.triangles.maxVertex = g.vertexCount - 1u;
        vg.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
        vg.geometry.triangles.indexData.deviceAddress = iAddr + g.indexOffset;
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

    const VulkanBuffer* storageVk = getBuffer(storageRes.value());
    VkAccelerationStructureCreateInfoKHR createInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    createInfo.buffer = storageVk->buffer;
    createInfo.offset = 0ull;
    createInfo.size = sizeInfo.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

    VkAccelerationStructureKHR vkAs = VK_NULL_HANDLE;
    const VkResult res = vkCreateAccelerationStructureKHR(device_, &createInfo, nullptr, &vkAs);
    if (res != VK_SUCCESS) {
        destroyBuffer(storageRes.value());
        return vkErrorStatus(StatusCode::AllocationFailed, res,
                             "vkCreateAccelerationStructureKHR(BLAS)");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR,
                    reinterpret_cast<u64>(vkAs), desc.debugName);

    BufferDesc scratchDesc{};
    scratchDesc.size = alignUp(std::max<u64>(256ull, sizeInfo.buildScratchSize) + 256ull, 256ull);
    scratchDesc.usage = BufferUsage::Storage | BufferUsage::ShaderDeviceAddress;
    scratchDesc.memory = MemoryUsage::GpuOnly;
    scratchDesc.registerBindless = false;
    scratchDesc.debugName = "Cyveyl.BlasScratch";
    auto scratchRes = createBuffer(scratchDesc);
    if (!scratchRes) {
        vkDestroyAccelerationStructureKHR(device_, vkAs, nullptr);
        destroyBuffer(storageRes.value());
        return scratchRes.status();
    }

    const u64 scratchAddr = alignUp(getBufferDeviceAddress(scratchRes.value()), 256ull);
    buildInfo.dstAccelerationStructure = vkAs;
    buildInfo.scratchData.deviceAddress = scratchAddr;

    auto cmdRes = beginCommandList(QueueType::Graphics);
    if (!cmdRes) {
        destroyBuffer(scratchRes.value());
        vkDestroyAccelerationStructureKHR(device_, vkAs, nullptr);
        destroyBuffer(storageRes.value());
        return cmdRes.status();
    }
    auto* vkCmd = static_cast<VulkanCommandList*>(cmdRes.value().get());
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = ranges.data();
    vkCmdBuildAccelerationStructuresKHR(vkCmd->vkCommandBuffer(), 1u, &buildInfo, &pRange);

    Status st = submitAndWait(cmdRes.takeValue());
    destroyBuffer(scratchRes.value());
    if (!st.isOk()) {
        vkDestroyAccelerationStructureKHR(device_, vkAs, nullptr);
        destroyBuffer(storageRes.value());
        return st;
    }

    VkAccelerationStructureDeviceAddressInfoKHR addrInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    addrInfo.accelerationStructure = vkAs;
    const u64 asAddr = vkGetAccelerationStructureDeviceAddressKHR(device_, &addrInfo);

    VulkanAccelerationStructure out{};
    out.handle = vkAs;
    out.storageBuffer = storageRes.value();
    out.deviceAddress = asAddr;
    out.isTlas = false;
    out.allowUpdate = desc.allowUpdate;

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return accelStructs_.insert(out);
}

Status VulkanDevice::refitBlas(AccelerationStructureHandle blas, const BlasDesc& desc) {
    if (!capabilities_.hasRayQuery || vkCmdBuildAccelerationStructuresKHR == nullptr) {
        return Status::error(StatusCode::UnsupportedFeature, "RT not supported");
    }
    VulkanAccelerationStructure target{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
        const auto* found = accelStructs_.get(blas);
        if (found == nullptr || found->isTlas) {
            return Status::error(StatusCode::NotFound, "Invalid BLAS handle");
        }
        if (!found->allowUpdate) {
            return Status::error(StatusCode::InvalidArgument,
                                 "BLAS was not created with allowUpdate=true");
        }
        target = *found;
    }

    std::vector<VkAccelerationStructureGeometryKHR> vkGeoms;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    std::vector<u32> primCounts;
    for (const auto& g : desc.geometries) {
        VkAccelerationStructureGeometryKHR vg{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        vg.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        vg.flags = g.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0u;
        vg.geometry.triangles.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        vg.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        vg.geometry.triangles.vertexData.deviceAddress =
            getBufferDeviceAddress(g.vertexBuffer) + g.vertexOffset;
        vg.geometry.triangles.vertexStride = g.vertexStride;
        vg.geometry.triangles.maxVertex = g.vertexCount - 1u;
        vg.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
        vg.geometry.triangles.indexData.deviceAddress =
            getBufferDeviceAddress(g.indexBuffer) + g.indexOffset;
        vkGeoms.push_back(vg);

        VkAccelerationStructureBuildRangeInfoKHR r{};
        r.primitiveCount = g.triangleCount;
        ranges.push_back(r);
        primCounts.push_back(g.triangleCount);
    }

    VkBuildAccelerationStructureFlagsKHR flags =
        (desc.preferFastTrace ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                              : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR) |
        VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags = flags;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    buildInfo.srcAccelerationStructure = target.handle;
    buildInfo.dstAccelerationStructure = target.handle;
    buildInfo.geometryCount = static_cast<u32>(vkGeoms.size());
    buildInfo.pGeometries = vkGeoms.data();

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &buildInfo, primCounts.data(), &sizeInfo);

    BufferDesc scratchDesc{};
    scratchDesc.size = alignUp(std::max<u64>(256ull, sizeInfo.updateScratchSize) + 256ull, 256ull);
    scratchDesc.usage = BufferUsage::Storage | BufferUsage::ShaderDeviceAddress;
    scratchDesc.memory = MemoryUsage::GpuOnly;
    scratchDesc.registerBindless = false;
    scratchDesc.debugName = "Cyveyl.BlasRefitScratch";
    auto scratchRes = createBuffer(scratchDesc);
    if (!scratchRes) {
        return scratchRes.status();
    }

    buildInfo.scratchData.deviceAddress =
        alignUp(getBufferDeviceAddress(scratchRes.value()), 256ull);

    auto cmdRes = beginCommandList(QueueType::Graphics);
    if (!cmdRes) {
        destroyBuffer(scratchRes.value());
        return cmdRes.status();
    }
    auto* vkCmd = static_cast<VulkanCommandList*>(cmdRes.value().get());
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = ranges.data();
    vkCmdBuildAccelerationStructuresKHR(vkCmd->vkCommandBuffer(), 1u, &buildInfo, &pRange);
    Status st = submitAndWait(cmdRes.takeValue());
    destroyBuffer(scratchRes.value());
    return st;
}

Result<AccelerationStructureHandle> VulkanDevice::createTlas(const TlasDesc& desc) {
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
                   (inst.forceOpaque ? VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR : 0u);
        vi.accelerationStructureReference = blasAddr;
        vkInstances.push_back(vi);
    }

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
    if (!vkInstances.empty()) {
        (void)uploadBuffer(instBufRes.value(), vkInstances.data(),
                           vkInstances.size() * sizeof(VkAccelerationStructureInstanceKHR));
    }

    VkAccelerationStructureGeometryKHR geom{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geom.geometry.instances.arrayOfPointers = VK_FALSE;
    geom.geometry.instances.data.deviceAddress = getBufferDeviceAddress(instBufRes.value());

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      (desc.allowUpdate ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0u);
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
        destroyBuffer(instBufRes.value());
        return storageRes.status();
    }

    const VulkanBuffer* storageVk = getBuffer(storageRes.value());
    VkAccelerationStructureCreateInfoKHR createInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    createInfo.buffer = storageVk->buffer;
    createInfo.offset = 0ull;
    createInfo.size = sizeInfo.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

    VkAccelerationStructureKHR vkAs = VK_NULL_HANDLE;
    const VkResult res = vkCreateAccelerationStructureKHR(device_, &createInfo, nullptr, &vkAs);
    if (res != VK_SUCCESS) {
        destroyBuffer(storageRes.value());
        destroyBuffer(instBufRes.value());
        return vkErrorStatus(StatusCode::AllocationFailed, res,
                             "vkCreateAccelerationStructureKHR(TLAS)");
    }
    setVkObjectName(device_, VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR,
                    reinterpret_cast<u64>(vkAs), desc.debugName);

    BufferDesc scratchDesc{};
    scratchDesc.size = alignUp(std::max<u64>(256ull, sizeInfo.buildScratchSize) + 256ull, 256ull);
    scratchDesc.usage = BufferUsage::Storage | BufferUsage::ShaderDeviceAddress;
    scratchDesc.memory = MemoryUsage::GpuOnly;
    scratchDesc.registerBindless = false;
    scratchDesc.debugName = "Cyveyl.TlasScratch";
    auto scratchRes = createBuffer(scratchDesc);
    if (!scratchRes) {
        vkDestroyAccelerationStructureKHR(device_, vkAs, nullptr);
        destroyBuffer(storageRes.value());
        destroyBuffer(instBufRes.value());
        return scratchRes.status();
    }

    buildInfo.dstAccelerationStructure = vkAs;
    buildInfo.scratchData.deviceAddress =
        alignUp(getBufferDeviceAddress(scratchRes.value()), 256ull);

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = instCount;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    auto cmdRes = beginCommandList(QueueType::Graphics);
    if (!cmdRes) {
        destroyBuffer(scratchRes.value());
        vkDestroyAccelerationStructureKHR(device_, vkAs, nullptr);
        destroyBuffer(storageRes.value());
        destroyBuffer(instBufRes.value());
        return cmdRes.status();
    }
    auto* vkCmd = static_cast<VulkanCommandList*>(cmdRes.value().get());
    vkCmdBuildAccelerationStructuresKHR(vkCmd->vkCommandBuffer(), 1u, &buildInfo, &pRange);

    Status st = submitAndWait(cmdRes.takeValue());
    destroyBuffer(scratchRes.value());
    destroyBuffer(instBufRes.value());
    if (!st.isOk()) {
        vkDestroyAccelerationStructureKHR(device_, vkAs, nullptr);
        destroyBuffer(storageRes.value());
        return st;
    }

    VkAccelerationStructureDeviceAddressInfoKHR addrInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    addrInfo.accelerationStructure = vkAs;

    VulkanAccelerationStructure out{};
    out.handle = vkAs;
    out.storageBuffer = storageRes.value();
    out.deviceAddress = vkGetAccelerationStructureDeviceAddressKHR(device_, &addrInfo);
    out.bindlessIndex = bindlessHeap_.registerAccelerationStructure(vkAs);
    out.isTlas = true;
    out.allowUpdate = desc.allowUpdate;

    std::lock_guard<std::mutex> lock(resourceMutex_);
    return accelStructs_.insert(out);
}

void VulkanDevice::destroyAccelerationStructure(AccelerationStructureHandle handle) {
    VulkanAccelerationStructure removed{};
    {
        std::lock_guard<std::mutex> lock(resourceMutex_);
        if (!accelStructs_.remove(handle, &removed)) {
            return;
        }
    }
    if (removed.bindlessIndex != kInvalidBindlessIndex) {
        bindlessHeap_.unregisterAccelerationStructure(removed.bindlessIndex);
    }
    if (removed.handle != VK_NULL_HANDLE && vkDestroyAccelerationStructureKHR != nullptr) {
        vkDestroyAccelerationStructureKHR(device_, removed.handle, nullptr);
    }
    if (removed.storageBuffer.valid()) {
        destroyBuffer(removed.storageBuffer);
    }
}

u32 VulkanDevice::getAccelerationStructureBindlessIndex(
    AccelerationStructureHandle handle) const noexcept {
    std::lock_guard<std::mutex> lock(resourceMutex_);
    const auto* as = accelStructs_.get(handle);
    return (as != nullptr) ? as->bindlessIndex : kInvalidBindlessIndex;
}

u64 VulkanDevice::getAccelerationStructureDeviceAddress(
    AccelerationStructureHandle handle) const noexcept {
    std::lock_guard<std::mutex> lock(resourceMutex_);
    const auto* as = accelStructs_.get(handle);
    return (as != nullptr) ? as->deviceAddress : 0ull;
}

void VulkanDevice::recycleCompletedBatchesLocked(QueueState& q) {
    if (q.inFlightBatches.empty()) {
        return;
    }
    u64 completed = 0ull;
    if (vkGetSemaphoreCounterValue(device_, q.timelineSemaphore, &completed) != VK_SUCCESS) {
        return;
    }
    while (!q.inFlightBatches.empty() && q.inFlightBatches.front().signalValue <= completed) {
        CommandBatch b = q.inFlightBatches.front();
        q.inFlightBatches.pop_front();
        vkResetCommandPool(device_, b.pool, 0u);
        b.signalValue = 0ull;
        q.freeBatches.push_back(b);
    }
}

void VulkanDevice::releaseCommandBatch(CommandBatch batch) {
    std::lock_guard<std::mutex> lock(queueMutex_);
    QueueState& q = queueState(batch.queueType);
    vkResetCommandPool(device_, batch.pool, 0u);
    batch.signalValue = 0ull;
    q.freeBatches.push_back(batch);
}

Result<std::unique_ptr<CommandList>> VulkanDevice::beginCommandList(QueueType queue) {
    CommandBatch batch{};
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        QueueState& q = queueState(queue);
        recycleCompletedBatchesLocked(q);

        if (!q.freeBatches.empty()) {
            batch = q.freeBatches.back();
            q.freeBatches.pop_back();
        } else {
            batch.queueType = queue;
            VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            poolInfo.queueFamilyIndex = q.familyIndex;
            VkResult res = vkCreateCommandPool(device_, &poolInfo, nullptr, &batch.pool);
            if (res != VK_SUCCESS) {
                return vkErrorStatus(StatusCode::AllocationFailed, res, "vkCreateCommandPool");
            }

            VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            allocInfo.commandPool = batch.pool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = 1u;
            res = vkAllocateCommandBuffers(device_, &allocInfo, &batch.cmd);
            if (res != VK_SUCCESS) {
                vkDestroyCommandPool(device_, batch.pool, nullptr);
                return vkErrorStatus(StatusCode::AllocationFailed, res,
                                     "vkAllocateCommandBuffers");
            }
        }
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
    if (!cmd) {
        return Result<u64>::error(StatusCode::InvalidArgument, "CommandList is null");
    }
    auto* vkCmd = static_cast<VulkanCommandList*>(cmd.get());
    Status endSt = vkCmd->endRecording();
    if (!endSt.isOk()) {
        return endSt;
    }

    CommandBatch batch = vkCmd->takeBatch();
    cmd.reset();

    std::lock_guard<std::mutex> lock(queueMutex_);
    QueueState& q = queueState(batch.queueType);
    const u64 signalValue = ++q.lastSubmittedValue;
    batch.signalValue = signalValue;

    std::vector<VkSemaphoreSubmitInfo> waitInfos;
    waitInfos.reserve(submitInfo.waits.size());
    for (const auto& w : submitInfo.waits) {
        VkSemaphoreSubmitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        wi.semaphore = queueState(w.queue).timelineSemaphore;
        wi.value = w.value;
        wi.stageMask = toVkStage2(w.stage);
        waitInfos.push_back(wi);
    }

    VkCommandBufferSubmitInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmdInfo.commandBuffer = batch.cmd;

    VkSemaphoreSubmitInfo signalInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signalInfo.semaphore = q.timelineSemaphore;
    signalInfo.value = signalValue;
    signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkSubmitInfo2 vkSubmit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    vkSubmit.waitSemaphoreInfoCount = static_cast<u32>(waitInfos.size());
    vkSubmit.pWaitSemaphoreInfos = waitInfos.empty() ? nullptr : waitInfos.data();
    vkSubmit.commandBufferInfoCount = 1u;
    vkSubmit.pCommandBufferInfos = &cmdInfo;
    vkSubmit.signalSemaphoreInfoCount = 1u;
    vkSubmit.pSignalSemaphoreInfos = &signalInfo;

    const VkResult res = vkQueueSubmit2(q.queue, 1u, &vkSubmit, VK_NULL_HANDLE);
    if (res != VK_SUCCESS) {
        vkResetCommandPool(device_, batch.pool, 0u);
        batch.signalValue = 0ull;
        q.freeBatches.push_back(batch);
        return vkErrorStatus(StatusCode::InternalError, res, "vkQueueSubmit2");
    }

    q.inFlightBatches.push_back(batch);
    return signalValue;
}

Status VulkanDevice::submitAndWait(std::unique_ptr<CommandList> cmd) {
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
    std::lock_guard<std::mutex> lock(queueMutex_);
    return queueState(queue).lastSubmittedValue;
}

Status VulkanDevice::waitTimeline(QueueType queue, u64 value, u64 timeoutNs) {
    if (value == 0ull) {
        return Status::ok();
    }
    VkSemaphore sem = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        sem = queueState(queue).timelineSemaphore;
    }

    VkSemaphoreWaitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    waitInfo.semaphoreCount = 1u;
    waitInfo.pSemaphores = &sem;
    waitInfo.pValues = &value;

    const VkResult res = vkWaitSemaphores(device_, &waitInfo, timeoutNs);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::InternalError, res, "vkWaitSemaphores");
    }

    std::lock_guard<std::mutex> lock(queueMutex_);
    recycleCompletedBatchesLocked(queueState(queue));
    return Status::ok();
}

Status VulkanDevice::waitIdle() {
    if (device_ == VK_NULL_HANDLE) {
        return Status::ok();
    }
    const VkResult res = vkDeviceWaitIdle(device_);
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::InternalError, res, "vkDeviceWaitIdle");
    }
    std::lock_guard<std::mutex> lock(queueMutex_);
    for (auto& q : queues_) {
        recycleCompletedBatchesLocked(q);
    }
    return Status::ok();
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
