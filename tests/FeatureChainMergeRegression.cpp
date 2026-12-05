// Host feature chain merge (DeviceDesc::hostDeviceRequest, rhi/vulkan/VulkanFeatureChain): a
// structure promoted into Vulkan 1.1 / 1.2 / 1.3 is ORed into Cyveyl's aggregate member by
// member. Its tail padding is not a member: counted as one, it enabled the aggregate's next
// feature, or overwrote the sType of the structure after the aggregate.
// CPU only: the merge step under test makes no Vulkan call.

#include "rhi/vulkan/VulkanFeatureChain.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line, const char* what = "") {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] FeatureChainMergeRegression.cpp:%d: %s %s\n", line, expr, what);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)
#define CYVEYL_CHECK_FOR(expr, what) check((expr), #expr, __LINE__, what)

using namespace cyveyl;
using namespace cyveyl::rhi::vk;

constexpr usize kHeaderSize = sizeof(VkBaseOutStructure);
constexpr u8 kDirty = 0xA5u; // what a host leaves in padding it never wrote

// The VkBool32 members of a structure, up to and including the one at lastMemberOffset.
struct BoolRun {
    usize enabled = 0u;
    bool onlyTrueOrFalse = true;
};

BoolRun readBools(const void* structure, usize lastMemberOffset) {
    BoolRun run;
    const u8* bytes = static_cast<const u8*>(structure);
    for (usize offset = kHeaderSize; offset <= lastMemberOffset; offset += sizeof(VkBool32)) {
        VkBool32 value = VK_FALSE;
        std::memcpy(&value, bytes + offset, sizeof(value));
        if (value == VK_TRUE) {
            ++run.enabled;
        } else if (value != VK_FALSE) {
            run.onlyTrueOrFalse = false;
        }
    }
    return run;
}

struct Enabled {
    usize count = 0u;
    bool clean = true;
};

Enabled enabledInAggregates(const EnabledDeviceFeatures& f) {
    const BoolRun r11 =
        readBools(&f.vulkan11, offsetof(VkPhysicalDeviceVulkan11Features, shaderDrawParameters));
    const BoolRun r12 = readBools(
        &f.vulkan12, offsetof(VkPhysicalDeviceVulkan12Features, subgroupBroadcastDynamicId));
    const BoolRun r13 =
        readBools(&f.vulkan13, offsetof(VkPhysicalDeviceVulkan13Features, maintenance4));
    return {r11.enabled + r12.enabled + r13.enabled,
            r11.onlyTrueOrFalse && r12.onlyTrueOrFalse && r13.onlyTrueOrFalse};
}

bool chainIntact(const EnabledDeviceFeatures& f) {
    return f.features2.sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 &&
           f.features2.pNext == &f.vulkan11 &&
           f.vulkan11.sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES &&
           f.vulkan11.pNext == &f.vulkan12 &&
           f.vulkan12.sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES &&
           f.vulkan12.pNext == &f.vulkan13 &&
           f.vulkan13.sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES &&
           f.vulkan13.pNext == nullptr;
}

// A host structure whose every byte the test did not set (the padding) is kDirty.
struct HostStruct {
    std::vector<u8> bytes;

    HostStruct(VkStructureType sType, usize size, usize boolCount, VkBool32 value)
        : bytes(size, kDirty) {
        VkBaseOutStructure header{};
        header.sType = sType;
        header.pNext = nullptr;
        std::memcpy(bytes.data(), &header, sizeof(header));
        for (usize i = 0u; i < boolCount; ++i) {
            std::memcpy(bytes.data() + kHeaderSize + i * sizeof(VkBool32), &value, sizeof(value));
        }
    }
    void set(usize memberOffset, VkBool32 value) {
        std::memcpy(bytes.data() + memberOffset, &value, sizeof(value));
    }
};

void merge(HostStruct& host, EnabledDeviceFeatures& f) {
    f.beginChain();
    rhi::HostDeviceRequest request;
    request.featureChain = host.bytes.data();
    HostMergeContext ctx{};
    HostMergeReport report;
    mergeHostFeatureStructures(request, ctx, f, report);
    CYVEYL_CHECK(report.unknownStructures == 0u);
    CYVEYL_CHECK(report.droppedStructures.empty());
}

struct PromotedCase {
    const char* name;
    VkStructureType sType;
    usize size;
    usize boolCount; // written out here, not derived the way the merge derives it
};

#define CYVEYL_CASE(Type, sTypeName, boolCount)                                                    \
    PromotedCase {                                                                                 \
        #Type, sTypeName, sizeof(Type), boolCount                                                  \
    }

const PromotedCase kCases[] = {
    CYVEYL_CASE(VkPhysicalDevice16BitStorageFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, 4u),
    CYVEYL_CASE(VkPhysicalDeviceMultiviewFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES, 3u),
    CYVEYL_CASE(VkPhysicalDeviceVariablePointersFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES, 2u),
    CYVEYL_CASE(VkPhysicalDeviceProtectedMemoryFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceSamplerYcbcrConversionFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceShaderDrawParametersFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDevice8BitStorageFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, 3u),
    CYVEYL_CASE(VkPhysicalDeviceShaderAtomicInt64Features,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES, 2u),
    CYVEYL_CASE(VkPhysicalDeviceShaderFloat16Int8Features,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, 2u),
    CYVEYL_CASE(VkPhysicalDeviceDescriptorIndexingFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES, 20u),
    CYVEYL_CASE(VkPhysicalDeviceScalarBlockLayoutFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceImagelessFramebufferFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceUniformBufferStandardLayoutFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceHostQueryResetFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceTimelineSemaphoreFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceBufferDeviceAddressFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, 3u),
    CYVEYL_CASE(VkPhysicalDeviceVulkanMemoryModelFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, 3u),
    CYVEYL_CASE(VkPhysicalDeviceImageRobustnessFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceInlineUniformBlockFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES, 2u),
    CYVEYL_CASE(VkPhysicalDevicePipelineCreationCacheControlFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDevicePrivateDataFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceShaderTerminateInvocationFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceSubgroupSizeControlFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, 2u),
    CYVEYL_CASE(VkPhysicalDeviceSynchronization2Features,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceTextureCompressionASTCHDRFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceDynamicRenderingFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceShaderIntegerDotProductFeatures,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, 1u),
    CYVEYL_CASE(VkPhysicalDeviceMaintenance4Features,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES, 1u),
};

#undef CYVEYL_CASE

// Every promoted structure: nothing enabled when its members are off (whatever its padding
// holds), exactly its own members when they are on.
void testEveryPromotedStructure() {
    for (const PromotedCase& c : kCases) {
        CYVEYL_CHECK_FOR(kHeaderSize + c.boolCount * sizeof(VkBool32) <= c.size, c.name);
        {
            HostStruct host(c.sType, c.size, c.boolCount, VK_FALSE);
            EnabledDeviceFeatures f;
            merge(host, f);
            const Enabled e = enabledInAggregates(f);
            CYVEYL_CHECK_FOR(e.count == 0u, c.name);
            CYVEYL_CHECK_FOR(e.clean, c.name);
            CYVEYL_CHECK_FOR(chainIntact(f), c.name);
        }
        {
            HostStruct host(c.sType, c.size, c.boolCount, VK_TRUE);
            EnabledDeviceFeatures f;
            merge(host, f);
            const Enabled e = enabledInAggregates(f);
            CYVEYL_CHECK_FOR(e.count == c.boolCount, c.name);
            CYVEYL_CHECK_FOR(e.clean, c.name);
            CYVEYL_CHECK_FOR(chainIntact(f), c.name);
        }
    }
}

// The last member of the Vulkan 1.1 aggregate: one member too many is vulkan12.sType.
void testShaderDrawParameters() {
    HostStruct host(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES,
                    sizeof(VkPhysicalDeviceShaderDrawParametersFeatures), 1u, VK_TRUE);
    EnabledDeviceFeatures f;
    merge(host, f);
    CYVEYL_CHECK(f.vulkan11.shaderDrawParameters == VK_TRUE);
    CYVEYL_CHECK(f.vulkan12.sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    CYVEYL_CHECK(chainIntact(f));
    CYVEYL_CHECK(enabledInAggregates(f).count == 1u);
}

// Three members and a dirty padding: variablePointersStorageBuffer follows them in the aggregate.
void testMultiview() {
    HostStruct host(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES,
                    sizeof(VkPhysicalDeviceMultiviewFeatures), 3u, VK_FALSE);
    host.set(offsetof(VkPhysicalDeviceMultiviewFeatures, multiview), VK_TRUE);
    EnabledDeviceFeatures f;
    merge(host, f);
    CYVEYL_CHECK(f.vulkan11.multiview == VK_TRUE);
    CYVEYL_CHECK(f.vulkan11.multiviewGeometryShader == VK_FALSE);
    CYVEYL_CHECK(f.vulkan11.multiviewTessellationShader == VK_FALSE);
    CYVEYL_CHECK(f.vulkan11.variablePointersStorageBuffer == VK_FALSE);
    CYVEYL_CHECK(enabledInAggregates(f).count == 1u);
}

// A promoted structure lands on the members of the same name, and what Cyveyl enabled stays.
void testMembersLandWhereTheyBelong() {
    {
        HostStruct host(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                        sizeof(VkPhysicalDeviceShaderFloat16Int8Features), 2u, VK_FALSE);
        host.set(offsetof(VkPhysicalDeviceShaderFloat16Int8Features, shaderInt8), VK_TRUE);
        EnabledDeviceFeatures f;
        f.vulkan12.descriptorIndexing = VK_TRUE; // Cyveyl's own, right after shaderInt8
        merge(host, f);
        CYVEYL_CHECK(f.vulkan12.shaderFloat16 == VK_FALSE);
        CYVEYL_CHECK(f.vulkan12.shaderInt8 == VK_TRUE);
        CYVEYL_CHECK(f.vulkan12.descriptorIndexing == VK_TRUE);
        CYVEYL_CHECK(enabledInAggregates(f).count == 2u);
    }
    {
        HostStruct host(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
                        sizeof(VkPhysicalDeviceBufferDeviceAddressFeatures), 3u, VK_FALSE);
        host.set(offsetof(VkPhysicalDeviceBufferDeviceAddressFeatures, bufferDeviceAddress),
                 VK_TRUE);
        EnabledDeviceFeatures f;
        merge(host, f);
        CYVEYL_CHECK(f.vulkan12.bufferDeviceAddress == VK_TRUE);
        CYVEYL_CHECK(f.vulkan12.bufferDeviceAddressCaptureReplay == VK_FALSE);
        CYVEYL_CHECK(f.vulkan12.bufferDeviceAddressMultiDevice == VK_FALSE);
        CYVEYL_CHECK(f.vulkan12.vulkanMemoryModel == VK_FALSE); // the member after the run
        CYVEYL_CHECK(enabledInAggregates(f).count == 1u);
    }
    {
        HostStruct host(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
                        sizeof(VkPhysicalDeviceShaderIntegerDotProductFeatures), 1u, VK_TRUE);
        EnabledDeviceFeatures f;
        merge(host, f);
        CYVEYL_CHECK(f.vulkan13.shaderIntegerDotProduct == VK_TRUE);
        CYVEYL_CHECK(f.vulkan13.maintenance4 == VK_FALSE);
        CYVEYL_CHECK(enabledInAggregates(f).count == 1u);
    }
}

} // namespace

int main() {
    testEveryPromotedStructure();
    testShaderDrawParameters();
    testMultiview();
    testMembersLandWhereTheyBelong();

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl FeatureChainMergeRegression FAILED (%d failures)\n",
                     gFailures);
        return 1;
    }
    std::printf("Cyveyl FeatureChainMergeRegression PASSED\n");
    return 0;
}
