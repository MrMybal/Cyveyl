#include "rhi/vulkan/VulkanFeatureChain.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace cyveyl::rhi::vk {

namespace {

constexpr usize kHeaderSize = sizeof(VkBaseOutStructure);

// Counts the tail padding of a structure with an odd number of members as one more member. Only
// for two complete structures of the same type: the padding of one then lands in the other's.
usize boolCount(usize structSize) noexcept {
    return structSize > kHeaderSize ? (structSize - kHeaderSize) / sizeof(VkBool32) : 0u;
}

VkBool32* boolsOf(void* s) noexcept {
    return reinterpret_cast<VkBool32*>(static_cast<u8*>(s) + kHeaderSize);
}

const VkBool32* boolsOf(const void* s) noexcept {
    return reinterpret_cast<const VkBool32*>(static_cast<const u8*>(s) + kHeaderSize);
}

// A structure promoted into Vulkan 1.1 / 1.2 / 1.3: its members are a contiguous run, in the same
// order, of the aggregate's (a chain must not hold both, so it is folded into the aggregate).
enum class Aggregate : u8 { Vulkan11, Vulkan12, Vulkan13 };

struct PromotedStruct {
    VkStructureType sType;
    // VkBool32 members. Not derived from sizeof: a structure with an odd number of them ends with
    // padding, and the run is written inside the aggregate, where that padding is the next member
    // (or, for the last one, whatever follows the aggregate).
    usize boolCount;
    Aggregate aggregate;
    usize offset; // of the first member in the aggregate
};

// Member count of the run [first, last], 0 when the aggregate does not hold the same run.
constexpr usize promotedBoolCount(usize typeFirst, usize typeLast, usize aggFirst,
                                  usize aggLast) noexcept {
    return (typeFirst == kHeaderSize && typeLast >= typeFirst &&
            typeLast - typeFirst == aggLast - aggFirst)
               ? (typeLast - typeFirst) / sizeof(VkBool32) + 1u
               : 0u;
}

#define CYVEYL_PROMOTED(sTypeName, Type, Agg, AggType, firstMember, lastMember)                    \
    PromotedStruct {                                                                               \
        sTypeName,                                                                                 \
            promotedBoolCount(offsetof(Type, firstMember), offsetof(Type, lastMember),             \
                              offsetof(AggType, firstMember), offsetof(AggType, lastMember)),      \
            Aggregate::Agg, offsetof(AggType, firstMember)                                         \
    }

constexpr PromotedStruct kPromoted[] = {
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                    VkPhysicalDevice16BitStorageFeatures, Vulkan11,
                    VkPhysicalDeviceVulkan11Features, storageBuffer16BitAccess,
                    storageInputOutput16),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES,
                    VkPhysicalDeviceMultiviewFeatures, Vulkan11, VkPhysicalDeviceVulkan11Features,
                    multiview,
                    multiviewTessellationShader),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES,
                    VkPhysicalDeviceVariablePointersFeatures, Vulkan11,
                    VkPhysicalDeviceVulkan11Features, variablePointersStorageBuffer,
                    variablePointers),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES,
                    VkPhysicalDeviceProtectedMemoryFeatures, Vulkan11,
                    VkPhysicalDeviceVulkan11Features, protectedMemory,
                    protectedMemory),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES,
                    VkPhysicalDeviceSamplerYcbcrConversionFeatures, Vulkan11,
                    VkPhysicalDeviceVulkan11Features, samplerYcbcrConversion,
                    samplerYcbcrConversion),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES,
                    VkPhysicalDeviceShaderDrawParametersFeatures, Vulkan11,
                    VkPhysicalDeviceVulkan11Features, shaderDrawParameters,
                    shaderDrawParameters),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
                    VkPhysicalDevice8BitStorageFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, storageBuffer8BitAccess,
                    storagePushConstant8),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
                    VkPhysicalDeviceShaderAtomicInt64Features, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, shaderBufferInt64Atomics,
                    shaderSharedInt64Atomics),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                    VkPhysicalDeviceShaderFloat16Int8Features, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, shaderFloat16,
                    shaderInt8),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
                    VkPhysicalDeviceDescriptorIndexingFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, shaderInputAttachmentArrayDynamicIndexing,
                    runtimeDescriptorArray),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES,
                    VkPhysicalDeviceScalarBlockLayoutFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, scalarBlockLayout,
                    scalarBlockLayout),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES,
                    VkPhysicalDeviceImagelessFramebufferFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, imagelessFramebuffer,
                    imagelessFramebuffer),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES,
                    VkPhysicalDeviceUniformBufferStandardLayoutFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, uniformBufferStandardLayout,
                    uniformBufferStandardLayout),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES,
                    VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, shaderSubgroupExtendedTypes,
                    shaderSubgroupExtendedTypes),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES,
                    VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, separateDepthStencilLayouts,
                    separateDepthStencilLayouts),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES,
                    VkPhysicalDeviceHostQueryResetFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, hostQueryReset,
                    hostQueryReset),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
                    VkPhysicalDeviceTimelineSemaphoreFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, timelineSemaphore,
                    timelineSemaphore),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
                    VkPhysicalDeviceBufferDeviceAddressFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, bufferDeviceAddress,
                    bufferDeviceAddressMultiDevice),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES,
                    VkPhysicalDeviceVulkanMemoryModelFeatures, Vulkan12,
                    VkPhysicalDeviceVulkan12Features, vulkanMemoryModel,
                    vulkanMemoryModelAvailabilityVisibilityChains),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES,
                    VkPhysicalDeviceImageRobustnessFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, robustImageAccess,
                    robustImageAccess),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES,
                    VkPhysicalDeviceInlineUniformBlockFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, inlineUniformBlock,
                    descriptorBindingInlineUniformBlockUpdateAfterBind),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES,
                    VkPhysicalDevicePipelineCreationCacheControlFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, pipelineCreationCacheControl,
                    pipelineCreationCacheControl),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES,
                    VkPhysicalDevicePrivateDataFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, privateData,
                    privateData),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES,
                    VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, shaderDemoteToHelperInvocation,
                    shaderDemoteToHelperInvocation),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES,
                    VkPhysicalDeviceShaderTerminateInvocationFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, shaderTerminateInvocation,
                    shaderTerminateInvocation),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
                    VkPhysicalDeviceSubgroupSizeControlFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, subgroupSizeControl,
                    computeFullSubgroups),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
                    VkPhysicalDeviceSynchronization2Features, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, synchronization2,
                    synchronization2),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES,
                    VkPhysicalDeviceTextureCompressionASTCHDRFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, textureCompressionASTC_HDR,
                    textureCompressionASTC_HDR),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES,
                    VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, shaderZeroInitializeWorkgroupMemory,
                    shaderZeroInitializeWorkgroupMemory),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
                    VkPhysicalDeviceDynamicRenderingFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, dynamicRendering,
                    dynamicRendering),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
                    VkPhysicalDeviceShaderIntegerDotProductFeatures, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, shaderIntegerDotProduct,
                    shaderIntegerDotProduct),
    CYVEYL_PROMOTED(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES,
                    VkPhysicalDeviceMaintenance4Features, Vulkan13,
                    VkPhysicalDeviceVulkan13Features, maintenance4,
                    maintenance4),
};

#undef CYVEYL_PROMOTED

static_assert(std::none_of(std::begin(kPromoted), std::end(kPromoted),
                           [](const PromotedStruct& p) { return p.boolCount == 0u; }),
              "a promoted structure's members are not a contiguous run of its aggregate");

// Extension feature structures Cyveyl copies out of a host chain.
struct ExtensionStruct {
    VkStructureType sType;
    usize size;
    const char* extension;
};

const ExtensionStruct kExtensionStructs[] = {
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR,
     sizeof(VkPhysicalDevicePresentIdFeaturesKHR), VK_KHR_PRESENT_ID_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR,
     sizeof(VkPhysicalDevicePresentWaitFeaturesKHR), VK_KHR_PRESENT_WAIT_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
     sizeof(VkPhysicalDeviceCooperativeMatrixFeaturesKHR), VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV,
     sizeof(VkPhysicalDeviceCooperativeVectorFeaturesNV), VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
     sizeof(VkPhysicalDeviceShaderAtomicFloatFeaturesEXT), VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT,
     sizeof(VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT),
     VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
     sizeof(VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT),
     VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
     sizeof(VkPhysicalDeviceRayQueryFeaturesKHR), VK_KHR_RAY_QUERY_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
     sizeof(VkPhysicalDeviceAccelerationStructureFeaturesKHR),
     VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
     sizeof(VkPhysicalDeviceRayTracingPipelineFeaturesKHR),
     VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
     sizeof(VkPhysicalDeviceMeshShaderFeaturesEXT), VK_EXT_MESH_SHADER_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV,
     sizeof(VkPhysicalDeviceClusterAccelerationStructureFeaturesNV),
     VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV,
     sizeof(VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV),
     VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT,
     sizeof(VkPhysicalDeviceOpacityMicromapFeaturesEXT), VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME},
    {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR,
     sizeof(VkPhysicalDeviceFragmentShadingRateFeaturesKHR),
     VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME},
};

bool deviceHasExtension(const std::vector<VkExtensionProperties>& exts, const std::string& name) {
    return std::any_of(exts.begin(), exts.end(), [&](const VkExtensionProperties& e) {
        return name == e.extensionName;
    });
}

// Limits a feature structure to what the device supports.
void limitToSupport(VkPhysicalDevice pd, VkBaseOutStructure* s, usize size) {
    std::unique_ptr<u8[]> query(new u8[size]());
    auto* q = reinterpret_cast<VkBaseOutStructure*>(query.get());
    q->sType = s->sType;
    q->pNext = nullptr;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = q;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    andFeatureBools(s, query.get(), size);
}

} // namespace

void EnabledDeviceFeatures::beginChain() noexcept {
    features2.pNext = &vulkan11;
    vulkan11.pNext = &vulkan12;
    vulkan12.pNext = &vulkan13;
    vulkan13.pNext = nullptr;
    tail_ = &vulkan13.pNext;
    linked.clear();
}

void EnabledDeviceFeatures::append(void* structure, usize size) {
    auto* s = static_cast<VkBaseOutStructure*>(structure);
    s->pNext = nullptr;
    *tail_ = s;
    tail_ = reinterpret_cast<void**>(&s->pNext);
    linked.push_back({s, size});
}

VkBaseOutStructure* EnabledDeviceFeatures::find(VkStructureType sType) const noexcept {
    auto* s = reinterpret_cast<VkBaseOutStructure*>(const_cast<VkPhysicalDeviceFeatures2*>(&features2));
    for (; s != nullptr; s = s->pNext) {
        if (s->sType == sType) {
            return s;
        }
    }
    return nullptr;
}

bool EnabledDeviceFeatures::extensionEnabled(const char* name) const noexcept {
    return std::any_of(extensionNames.begin(), extensionNames.end(),
                       [&](const char* e) { return std::strcmp(e, name) == 0; });
}

void orFeatureBools(void* dst, const void* src, usize structSize) noexcept {
    VkBool32* d = boolsOf(dst);
    const VkBool32* s = boolsOf(src);
    for (usize i = 0u, n = boolCount(structSize); i < n; ++i) {
        d[i] = (d[i] != VK_FALSE || s[i] != VK_FALSE) ? VK_TRUE : VK_FALSE;
    }
}

void andFeatureBools(void* dst, const void* mask, usize structSize) noexcept {
    VkBool32* d = boolsOf(dst);
    const VkBool32* m = boolsOf(mask);
    for (usize i = 0u, n = boolCount(structSize); i < n; ++i) {
        d[i] = (d[i] != VK_FALSE && m[i] != VK_FALSE) ? VK_TRUE : VK_FALSE;
    }
}

HostMergeReport mergeHostDeviceRequest(const HostDeviceRequest& request, const HostMergeContext& ctx,
                                       EnabledDeviceFeatures& f) {
    HostMergeReport report;

    // 1. Extensions: the ones the device has, except VK_NV_cooperative_vector when it is refused.
    for (const std::string& name : request.extensions) {
        if (name.empty() || f.extensionEnabled(name.c_str())) {
            continue;
        }
        if (!deviceHasExtension(*ctx.deviceExtensions, name)) {
            report.missingExtensions.push_back(name);
            continue;
        }
        if (ctx.disableCooperativeVector && name == VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME) {
            report.refusedExtensions.push_back(name);
            continue;
        }
        // Presentation extensions need VK_KHR_swapchain (not enabled on a headless device);
        // present_wait also needs present_id.
        const bool presentExt = name == VK_KHR_PRESENT_ID_EXTENSION_NAME ||
                                name == VK_KHR_PRESENT_WAIT_EXTENSION_NAME;
        if (presentExt && !f.extensionEnabled(VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
            report.refusedExtensions.push_back(name);
            continue;
        }
        if (name == VK_KHR_PRESENT_WAIT_EXTENSION_NAME &&
            (std::find(request.extensions.begin(), request.extensions.end(),
                       std::string(VK_KHR_PRESENT_ID_EXTENSION_NAME)) == request.extensions.end() ||
             !deviceHasExtension(*ctx.deviceExtensions, VK_KHR_PRESENT_ID_EXTENSION_NAME))) {
            report.refusedExtensions.push_back(name);
            continue;
        }
        f.extensionStorage.push_back(name);
        f.extensionNames.push_back(f.extensionStorage.back().c_str());
    }

    // 2. Feature structures
    mergeHostFeatureStructures(request, ctx, f, report);

    // 3. Limit every known structure to the device's support (Cyveyl's own choices already are).
    VkPhysicalDeviceVulkan11Features q11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features q13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 q2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    q2.pNext = &q11;
    q11.pNext = &q12;
    q12.pNext = &q13;
    vkGetPhysicalDeviceFeatures2(ctx.physicalDevice, &q2);
    andFeatureBools(&f.features2, &q2, sizeof(q2));
    andFeatureBools(&f.vulkan11, &q11, sizeof(q11));
    andFeatureBools(&f.vulkan12, &q12, sizeof(q12));
    andFeatureBools(&f.vulkan13, &q13, sizeof(q13));
    for (const EnabledDeviceFeatures::Linked& l : f.linked) {
        if (l.size != 0u) {
            limitToSupport(ctx.physicalDevice, l.structure, l.size);
        }
    }
    return report;
}

void mergeHostFeatureStructures(const HostDeviceRequest& request, const HostMergeContext& ctx,
                                EnabledDeviceFeatures& f, HostMergeReport& report) {
    std::vector<VkStructureType> seen;
    auto* s = static_cast<VkBaseOutStructure*>(request.featureChain);
    while (s != nullptr) {
        VkBaseOutStructure* const next = s->pNext; // read before an unknown structure is relinked
        const VkStructureType sType = s->sType;
        if (std::find(seen.begin(), seen.end(), sType) != seen.end()) {
            s = next;
            continue;
        }
        seen.push_back(sType);

        switch (sType) {
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2:
            orFeatureBools(&f.features2, s, sizeof(VkPhysicalDeviceFeatures2));
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES:
            orFeatureBools(&f.vulkan11, s, sizeof(VkPhysicalDeviceVulkan11Features));
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
            orFeatureBools(&f.vulkan12, s, sizeof(VkPhysicalDeviceVulkan12Features));
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
            orFeatureBools(&f.vulkan13, s, sizeof(VkPhysicalDeviceVulkan13Features));
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES:
            if (!ctx.allowVulkan14) {
                report.droppedStructures.push_back("VkPhysicalDeviceVulkan14Features (Vulkan 1.3)");
                break;
            }
            if (f.find(sType) == nullptr) {
                f.append(&f.vulkan14, sizeof(VkPhysicalDeviceVulkan14Features));
            }
            orFeatureBools(&f.vulkan14, s, sizeof(VkPhysicalDeviceVulkan14Features));
            break;
        default: {
            const auto promoted = std::find_if(std::begin(kPromoted), std::end(kPromoted),
                                               [&](const PromotedStruct& p) { return p.sType == sType; });
            if (promoted != std::end(kPromoted)) {
                u8* aggregate = promoted->aggregate == Aggregate::Vulkan11
                                    ? reinterpret_cast<u8*>(&f.vulkan11)
                                    : promoted->aggregate == Aggregate::Vulkan12
                                          ? reinterpret_cast<u8*>(&f.vulkan12)
                                          : reinterpret_cast<u8*>(&f.vulkan13);
                auto* dst = reinterpret_cast<VkBool32*>(aggregate + promoted->offset);
                const VkBool32* src = boolsOf(static_cast<const void*>(s));
                for (usize i = 0u, n = promoted->boolCount; i < n; ++i) {
                    dst[i] = (dst[i] != VK_FALSE || src[i] != VK_FALSE) ? VK_TRUE : VK_FALSE;
                }
                break;
            }
            const auto ext =
                std::find_if(std::begin(kExtensionStructs), std::end(kExtensionStructs),
                             [&](const ExtensionStruct& e) { return e.sType == sType; });
            if (ext != std::end(kExtensionStructs)) {
                if (VkBaseOutStructure* mine = f.find(sType)) {
                    orFeatureBools(mine, s, ext->size);
                } else if (f.extensionEnabled(ext->extension)) {
                    std::unique_ptr<u8[]> copy(new u8[ext->size]());
                    std::memcpy(copy.get(), s, ext->size);
                    f.append(copy.get(), ext->size);
                    f.ownedCopies.push_back(std::move(copy));
                } else {
                    report.droppedStructures.push_back(std::string(ext->extension) +
                                                       " feature structure (extension not enabled)");
                }
                break;
            }
            // Unknown: linked as it is, owned by the host.
            f.append(s, 0u);
            ++report.unknownStructures;
            break;
        }
        }
        s = next;
    }
}

} // namespace cyveyl::rhi::vk
