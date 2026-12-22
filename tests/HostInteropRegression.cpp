// Cyngine neural-rendering host contract (handoff B1-B4), checked the way a host such as CyNNL
// uses it: extensions and feature structures added to the device, merged with Cyveyl's own.

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan_core.h>

#include "cyveyl/Cyveyl.h"
#include "cyveyl/interop/VulkanInterop.h"
#include "TestSupport.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] HostInteropRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

using namespace cyveyl;

constexpr const char* kMissingExtension = "VK_CYVEYL_extension_that_does_not_exist";

// What the device offers, read through the host's own function pointers (as CyNNL does).
struct DeviceOffer {
    std::vector<std::string> extensions;
    bool coopVec = false;
    bool atomicFloatAdd = false;
    bool replicatedComposites = false;
    bool integerDotProduct = false;
    bool shaderClock = false;

    [[nodiscard]] bool has(const char* name) const {
        return std::find(extensions.begin(), extensions.end(), name) != extensions.end();
    }
};

DeviceOffer queryOffer(const rhi::HostDeviceQuery& q) {
    DeviceOffer offer;
    const auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(q.getInstanceProcAddr);
    const auto instance = static_cast<VkInstance>(q.instance);
    const auto pd = static_cast<VkPhysicalDevice>(q.physicalDevice);
    const auto enumerateExts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        gipa(instance, "vkEnumerateDeviceExtensionProperties"));
    const auto getFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        gipa(instance, "vkGetPhysicalDeviceFeatures2"));
    u32 count = 0u;
    enumerateExts(pd, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> props(count);
    enumerateExts(pd, nullptr, &count, props.data());
    for (const auto& p : props) {
        offer.extensions.emplace_back(p.extensionName);
    }

    VkPhysicalDeviceCooperativeVectorFeaturesNV coopVec{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFloat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicated{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT};
    VkPhysicalDeviceShaderClockFeaturesKHR clock{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    void** tail = &f2.pNext;
    auto link = [&](auto& s) {
        *tail = &s;
        tail = &s.pNext;
    };
    link(v13);
    if (offer.has(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME)) {
        link(coopVec);
    }
    if (offer.has(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
        link(atomicFloat);
    }
    if (offer.has(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME)) {
        link(replicated);
    }
    if (offer.has(VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) {
        link(clock);
    }
    getFeatures2(pd, &f2);
    offer.coopVec = coopVec.cooperativeVector == VK_TRUE;
    offer.atomicFloatAdd = atomicFloat.shaderBufferFloat32AtomicAdd == VK_TRUE;
    offer.replicatedComposites = replicated.shaderReplicatedComposites == VK_TRUE;
    offer.integerDotProduct = v13.shaderIntegerDotProduct == VK_TRUE;
    offer.shaderClock = clock.shaderSubgroupClock == VK_TRUE;
    return offer;
}

// The structures of a CyNNL-like request (cynnl::vk::DeviceRequirements), kept alive by the test.
struct NeuralRequest {
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFloat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicated{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT};
    VkPhysicalDeviceCooperativeVectorFeaturesNV coopVec{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
    // Unknown to Cyveyl: linked as it is (only when the device has VK_KHR_shader_clock).
    VkPhysicalDeviceShaderClockFeaturesKHR clock{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    // Promoted into Vulkan 1.3 / 1.1: folded into Cyveyl's aggregates (promoted-only request).
    VkPhysicalDeviceShaderIntegerDotProductFeatures dot{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    VkPhysicalDevice16BitStorageFeatures storage16{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    bool clockLinked = false;
    rhi::HostDeviceQuery seen{};
    DeviceOffer offer;
    int calls = 0;
};

rhi::HostDeviceRequest buildNeuralRequest(NeuralRequest& r, const rhi::HostDeviceQuery& q) {
    ++r.calls;
    r.seen = q;
    r.offer = queryOffer(q);
    rhi::HostDeviceRequest req;
    req.extensions = {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
                      VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME,
                      VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME, kMissingExtension};
    r.f2.features.shaderInt16 = VK_TRUE;
    r.v11.storageBuffer16BitAccess = VK_TRUE;
    r.v11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    r.v12.shaderFloat16 = VK_TRUE;
    r.v12.vulkanMemoryModel = VK_TRUE;
    r.v12.vulkanMemoryModelDeviceScope = VK_TRUE;
    r.v13.subgroupSizeControl = VK_TRUE;
    r.v13.computeFullSubgroups = VK_TRUE;
    r.v13.shaderIntegerDotProduct = VK_TRUE;
    r.atomicFloat.shaderBufferFloat32AtomicAdd = VK_TRUE;
    r.replicated.shaderReplicatedComposites = VK_TRUE;
    r.coopVec.cooperativeVector = VK_TRUE;
    // Structures whose extension is missing are still passed: Cyveyl drops them.
    r.f2.pNext = &r.v11;
    r.v11.pNext = &r.v12;
    r.v12.pNext = &r.v13;
    r.v13.pNext = &r.atomicFloat;
    r.atomicFloat.pNext = &r.replicated;
    r.replicated.pNext = &r.coopVec;
    r.coopVec.pNext = nullptr;
    r.clockLinked = r.offer.has(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    if (r.clockLinked) {
        req.extensions.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
        r.clock.shaderSubgroupClock = r.offer.shaderClock ? VK_TRUE : VK_FALSE;
        r.coopVec.pNext = &r.clock;
        r.clock.pNext = nullptr;
    }
    req.featureChain = &r.f2;
    return req;
}

bool enabled(const rhi::Device& d, const char* name) {
    const auto exts = d.enabledDeviceExtensions();
    return std::any_of(exts.begin(), exts.end(),
                       [&](const char* e) { return std::strcmp(e, name) == 0; });
}

rhi::DeviceDesc baseDesc(const char* name) {
    rhi::DeviceDesc desc{};
    desc.applicationName = name;
    desc.headless = true;
    desc.preferDiscreteGpu = true;
    cyveyl::test::applyValidationPolicy(desc);
    return desc;
}

// The device must still record and submit work after the merge.
void checkDeviceWorks(rhi::Device& device) {
    auto cmd = device.beginCommandList(rhi::QueueType::Graphics);
    CYVEYL_CHECK(cmd.isOk());
    if (cmd) {
        CYVEYL_CHECK(device.submitAndWait(cmd.takeValue()).isOk());
    }
    auto computeCmd = device.beginCommandList(rhi::QueueType::AsyncCompute);
    CYVEYL_CHECK(computeCmd.isOk());
    if (computeCmd) {
        CYVEYL_CHECK(device.submitAndWait(computeCmd.takeValue()).isOk());
    }
}

// B2: Vulkan objects handed to the host.
void checkInterop(rhi::Device& device, const NeuralRequest& request) {
    const interop::VulkanDeviceInfo info = interop::vulkanDeviceInfo(device);
    CYVEYL_CHECK(info.instance == static_cast<VkInstance>(request.seen.instance));
    CYVEYL_CHECK(info.physicalDevice == static_cast<VkPhysicalDevice>(request.seen.physicalDevice));
    CYVEYL_CHECK(info.device != VK_NULL_HANDLE);
    CYVEYL_CHECK(info.getInstanceProcAddr != nullptr && info.getDeviceProcAddr != nullptr);
    CYVEYL_CHECK(info.instanceApiVersion >= VK_API_VERSION_1_3);
    CYVEYL_CHECK(info.graphics.queue != VK_NULL_HANDLE && info.compute.queue != VK_NULL_HANDLE &&
                 info.transfer.queue != VK_NULL_HANDLE);
    CYVEYL_CHECK(info.pipelineCache != VK_NULL_HANDLE);
    CYVEYL_CHECK(info.enabledExtensionCount == device.enabledDeviceExtensions().size());
    CYVEYL_CHECK(info.enabledExtensionNames == device.enabledDeviceExtensions().data());
    if (info.getInstanceProcAddr == nullptr || info.getDeviceProcAddr == nullptr) {
        return;
    }

    // The feature chain: VkPhysicalDeviceFeatures2 first, no sType twice, the host's structures.
    const auto* head = static_cast<const VkBaseInStructure*>(info.enabledFeatureChain);
    CYVEYL_CHECK(head != nullptr && head->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    std::vector<VkStructureType> types;
    bool coopVecOn = false;
    bool clockFound = false;
    bool v13DotProduct = false;
    for (const VkBaseInStructure* s = head; s != nullptr; s = s->pNext) {
        CYVEYL_CHECK(std::find(types.begin(), types.end(), s->sType) == types.end());
        types.push_back(s->sType);
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV) {
            coopVecOn = reinterpret_cast<const VkPhysicalDeviceCooperativeVectorFeaturesNV*>(s)
                            ->cooperativeVector == VK_TRUE;
        }
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR) {
            clockFound = (s == reinterpret_cast<const VkBaseInStructure*>(&request.clock));
        }
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) {
            v13DotProduct = reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(s)
                                ->shaderIntegerDotProduct == VK_TRUE;
        }
    }
    CYVEYL_CHECK(coopVecOn == device.capabilities().hasCooperativeVectorNv);
    CYVEYL_CHECK(clockFound == request.clockLinked);
    CYVEYL_CHECK(v13DotProduct == device.capabilities().hasShaderIntegerDotProduct);

    const auto fillBuffer = reinterpret_cast<PFN_vkCmdFillBuffer>(
        info.getDeviceProcAddr(info.device, "vkCmdFillBuffer"));
    const auto queueWaitIdle = reinterpret_cast<PFN_vkQueueWaitIdle>(
        info.getDeviceProcAddr(info.device, "vkQueueWaitIdle"));
    CYVEYL_CHECK(fillBuffer != nullptr && queueWaitIdle != nullptr);
    if (fillBuffer == nullptr || queueWaitIdle == nullptr) {
        return;
    }

    // Buffers: the VkBuffer of a Cyveyl buffer, written by the host's own commands.
    constexpr u64 kWords = 1024u;
    rhi::BufferDesc bd{};
    bd.size = kWords * 4u;
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
               rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc;
    bd.memory = rhi::MemoryUsage::GpuToCpu;
    bd.debugName = "HostInterop.Buffer";
    auto buf = device.createBuffer(bd);
    CYVEYL_CHECK(buf.isOk());
    if (!buf) {
        return;
    }
    const rhi::BufferHandle bh = buf.value();
    auto vb = interop::vulkanBuffer(device, bh);
    CYVEYL_CHECK(vb.isOk());
    if (vb) {
        CYVEYL_CHECK(vb.value().buffer != VK_NULL_HANDLE);
        CYVEYL_CHECK(vb.value().offset == 0u && vb.value().size == bd.size);
        CYVEYL_CHECK(vb.value().deviceAddress == device.getBufferDeviceAddress(bh));
        CYVEYL_CHECK(vb.value().deviceAddress != 0u);

        // runOnQueue on the compute queue (synchronous, as CyNNL's uploads and readbacks).
        CYVEYL_CHECK(interop::runOnQueue(device, rhi::QueueType::AsyncCompute,
                                         [&](VkCommandBuffer cb) {
                                             fillBuffer(cb, vb.value().buffer, 0u, VK_WHOLE_SIZE,
                                                        0xC0FFEEu);
                                         })
                         .isOk());
        std::vector<u32> words(kWords, 0u);
        CYVEYL_CHECK(device.readBuffer(bh, words.data(), bd.size).isOk());
        CYVEYL_CHECK(std::all_of(words.begin(), words.end(), [](u32 w) { return w == 0xC0FFEEu; }));

        // Native commands inside a Cyveyl command list, then Cyveyl's own commands again.
        auto cmd = device.beginCommandList(rhi::QueueType::Graphics);
        CYVEYL_CHECK(cmd.isOk());
        if (cmd) {
            auto list = cmd.takeValue();
            const VkCommandBuffer cb = interop::vulkanCommandBuffer(*list);
            CYVEYL_CHECK(cb != VK_NULL_HANDLE);
            fillBuffer(cb, vb.value().buffer, 0u, bd.size / 2u, 0x1234u);
            interop::invalidateCommandListState(*list);
            rhi::BarrierBatch barrier;
            barrier.memoryBarriers.push_back(rhi::MemoryBarrierDesc{
                rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
                rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite});
            list->pipelineBarrier(barrier);
            list->fillBuffer(bh, bd.size / 2u, bd.size / 2u, 0x5678u);
            CYVEYL_CHECK(device.submitAndWait(std::move(list)).isOk());
            CYVEYL_CHECK(device.readBuffer(bh, words.data(), bd.size).isOk());
            CYVEYL_CHECK(words.front() == 0x1234u && words[kWords / 2u - 1u] == 0x1234u);
            CYVEYL_CHECK(words[kWords / 2u] == 0x5678u && words.back() == 0x5678u);
        }
    }
    device.destroyBuffer(bh);

    // Textures: image, view, format.
    rhi::TextureDesc td{};
    td.extent = {64u, 32u, 1u};
    td.format = rhi::Format::RGBA16_FLOAT;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    auto tex = device.createTexture(td);
    CYVEYL_CHECK(tex.isOk());
    if (tex) {
        auto vt = interop::vulkanTexture(device, tex.value());
        CYVEYL_CHECK(vt.isOk());
        if (vt) {
            CYVEYL_CHECK(vt.value().image != VK_NULL_HANDLE && vt.value().view != VK_NULL_HANDLE);
            CYVEYL_CHECK(vt.value().format == VK_FORMAT_R16G16B16A16_SFLOAT);
            CYVEYL_CHECK(vt.value().format == interop::vulkanFormat(td.format));
            CYVEYL_CHECK(vt.value().extent.width == 64u && vt.value().extent.height == 32u);
            CYVEYL_CHECK((vt.value().usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u);
        }
        device.destroyTexture(tex.value());
    }
    CYVEYL_CHECK(!interop::vulkanTexture(device, rhi::TextureHandle{}).isOk());
    CYVEYL_CHECK(!interop::vulkanBuffer(device, rhi::BufferHandle{}).isOk());
    CYVEYL_CHECK(interop::vulkanImageLayout(rhi::TextureLayout::General) == VK_IMAGE_LAYOUT_GENERAL);

    // The host's own submission on Cyveyl's queue, under Cyveyl's lock.
    bool ran = false;
    interop::withQueueLock(device, rhi::QueueType::AsyncCompute, [&](VkQueue q) {
        ran = (q == info.compute.queue) && queueWaitIdle(q) == VK_SUCCESS;
    });
    CYVEYL_CHECK(ran);
}

// B3 + B4: texture -> flat buffer -> native pass (compute queue) -> flat buffer -> texture.
void checkGraphPasses(rhi::Device& device) {
    const std::filesystem::path srcShaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
    shader::ShaderSystem shaderSys(&device);
    shaderSys.addDefaultIncludeDir(srcShaders);
    renderer::FlatBufferPasses flat;
    const Status init =
        flat.initialize(device, shaderSys, srcShaders, std::filesystem::path(CYVEYL_SHADER_BINARY_DIR));
    CYVEYL_CHECK(init.isOk());
    if (!init.isOk()) {
        std::fprintf(stderr, "[FAIL] FlatBufferPasses: %s\n", init.message.c_str());
        return;
    }
    const interop::VulkanDeviceInfo info = interop::vulkanDeviceInfo(device);
    const auto copyBuffer = reinterpret_cast<PFN_vkCmdCopyBuffer>(
        info.getDeviceProcAddr(info.device, "vkCmdCopyBuffer"));

    constexpr u32 kW = 37u; // not a multiple of the 8x8 groups
    constexpr u32 kH = 21u;
    constexpr usize kPixels = static_cast<usize>(kW) * kH;
    std::vector<f32> source(kPixels * 4u);
    for (usize i = 0; i < kPixels; ++i) {
        source[i * 4u + 0u] = 0.25f * static_cast<f32>(i % 17u);
        source[i * 4u + 1u] = -0.5f + static_cast<f32>(i % 5u);
        source[i * 4u + 2u] = 100.0f * static_cast<f32>(i % 7u);
        source[i * 4u + 3u] = (i % 3u == 0u) ? 0.0f : 0.125f * static_cast<f32>(1u + i % 9u);
    }
    rhi::TextureDesc srcDesc{};
    srcDesc.extent = {kW, kH, 1u};
    srcDesc.format = rhi::Format::RGBA32_FLOAT;
    srcDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
    srcDesc.debugName = "HostInterop.Source";
    auto srcTex = device.createTexture(srcDesc);
    rhi::TextureDesc dstDesc = srcDesc;
    dstDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    dstDesc.debugName = "HostInterop.Destination";
    auto dstTex = device.createTexture(dstDesc);
    rhi::BufferDesc rbDesc{};
    rbDesc.size = kPixels * 16u;
    rbDesc.usage = rhi::BufferUsage::TransferDst | rhi::BufferUsage::Storage;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.debugName = "HostInterop.Readback";
    auto readback = device.createBuffer(rbDesc);
    CYVEYL_CHECK(srcTex.isOk() && dstTex.isOk() && readback.isOk());
    if (!srcTex || !dstTex || !readback) {
        return;
    }
    const rhi::TextureMipUpload mip{0u, 0u,
                                    std::span<const u8>(reinterpret_cast<const u8*>(source.data()),
                                                        source.size() * sizeof(f32))};
    CYVEYL_CHECK(device.uploadTextureMips(srcTex.value(), std::span(&mip, 1u)).isOk());

    // texture -> buffer conversions: x2, sign flip, cm -> m, reciprocal (0 -> bias).
    renderer::TextureToBufferDesc toBuffer{};
    toBuffer.components = 4u;
    toBuffer.map = {renderer::FlatComponent::channel(0, 2.0f),
                    renderer::FlatComponent::channel(1, -1.0f),
                    renderer::FlatComponent::channel(2, 0.01f),
                    renderer::FlatComponent::reciprocal(3, 10.0f, -1.0f)};
    toBuffer.extent = {kW, kH};
    renderer::BufferToTextureDesc toTexture{};
    toTexture.components = 4u;
    toTexture.extent = {kW, kH};
    toTexture.map = {renderer::FlatComponent::channel(0), renderer::FlatComponent::channel(1),
                     renderer::FlatComponent::channel(2), renderer::FlatComponent::channel(3)};

    graph::RenderGraph rg;
    rg.setFrameSlot(2u);
    const auto gSrc = rg.importTexture("Source", srcTex.value(), srcDesc,
                                       rhi::TextureLayout::ShaderReadOnly,
                                       rhi::TextureLayout::ShaderReadOnly);
    const auto gDst = rg.importTexture("Destination", dstTex.value(), dstDesc,
                                       rhi::TextureLayout::Undefined, rhi::TextureLayout::TransferSrc);
    rhi::BufferDesc flatDesc{};
    flatDesc.size = kPixels * 16u;
    flatDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc |
                     rhi::BufferUsage::TransferDst;
    const auto gFlatA = rg.createBuffer("FlatA", flatDesc);
    const auto gFlatB = rg.createBuffer("FlatB", flatDesc);
    const auto gReadback = rg.importBuffer("Readback", readback.value(), rbDesc);
    toBuffer.texture = gSrc;
    toBuffer.buffer = gFlatA;
    toTexture.buffer = gFlatB;
    toTexture.texture = gDst;

    flat.addTextureToBuffer(rg, "HostInterop.TextureToBuffer", toBuffer);
    u32 nativeRuns = 0u;
    u32 seenSlot = ~0u;
    rhi::TextureLayout seenLayout = rhi::TextureLayout::Undefined;
    rhi::QueueType seenQueue = rhi::QueueType::Graphics;
    rg.addNativePass(
        "HostInterop.Native", rhi::QueueType::AsyncCompute,
        [&](graph::PassBuilder& b) {
            b.readBuffer(gFlatA, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead);
            b.writeBuffer(gFlatB, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
            b.readTexture(gSrc, rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderRead,
                          rhi::TextureLayout::ShaderReadOnly);
        },
        [&](const graph::NativePassContext& ctx) {
            ++nativeRuns;
            seenSlot = ctx.frameSlot;
            seenQueue = ctx.queue;
            seenLayout = ctx.textureLayout(gSrc);
            auto a = interop::vulkanBuffer(device, ctx.resources.buffer(gFlatA));
            auto b = interop::vulkanBuffer(device, ctx.resources.buffer(gFlatB));
            if (a && b && copyBuffer != nullptr) {
                VkBufferCopy region{0u, 0u, kPixels * 16u};
                copyBuffer(interop::vulkanCommandBuffer(ctx.commandList), a.value().buffer,
                           b.value().buffer, 1u, &region);
            }
        });
    flat.addBufferToTexture(rg, "HostInterop.BufferToTexture", toTexture);
    rg.addPass(
        "HostInterop.Readback", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readTransferTexture(gDst);
            b.writeBuffer(gReadback, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
            b.setSideEffect();
        },
        [&](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            rhi::BufferTextureCopyRegion region{};
            region.textureExtent = {kW, kH, 1u};
            cmd.copyTextureToBuffer(ctx.texture(gDst), rhi::TextureLayout::TransferSrc,
                                    ctx.buffer(gReadback), region);
        });

    CYVEYL_CHECK(rg.compile(&device).isOk());
    auto receipt = rg.executeMultiQueue(device);
    CYVEYL_CHECK(receipt.isOk());
    if (!receipt) {
        std::fprintf(stderr, "[FAIL] executeMultiQueue: %s\n", receipt.status().message.c_str());
    } else {
        CYVEYL_CHECK(receipt.value().waitAll(device).isOk());
        receipt.value().transients.release(device);
        std::vector<f32> out(kPixels * 4u, -7.0f);
        CYVEYL_CHECK(device.readBuffer(readback.value(), out.data(), rbDesc.size).isOk());
        usize bad = 0u;
        for (usize i = 0; i < kPixels; ++i) {
            const f32* s = &source[i * 4u];
            const f32 expect[4] = {2.0f * s[0], -s[1], 0.01f * s[2],
                                   s[3] != 0.0f ? 10.0f / s[3] - 1.0f : -1.0f};
            for (usize c = 0; c < 4u; ++c) {
                if (std::fabs(out[i * 4u + c] - expect[c]) > 1e-5f * (1.0f + std::fabs(expect[c]))) {
                    if (bad < 4u) {
                        std::fprintf(stderr, "[FAIL] pixel %zu channel %zu: %f, expected %f\n", i, c,
                                     static_cast<double>(out[i * 4u + c]),
                                     static_cast<double>(expect[c]));
                    }
                    ++bad;
                }
            }
        }
        CYVEYL_CHECK(bad == 0u);
        CYVEYL_CHECK(nativeRuns == 1u);
        CYVEYL_CHECK(seenSlot == 2u);
        CYVEYL_CHECK(seenQueue == rhi::QueueType::AsyncCompute);
        CYVEYL_CHECK(seenLayout == rhi::TextureLayout::ShaderReadOnly);
        std::printf("[INFO] graph: texture -> buffer -> native copy (%s queue) -> buffer -> texture, "
                    "%zu values checked, %u submissions\n",
                    device.capabilities().hasDedicatedComputeQueue ? "dedicated compute" : "shared",
                    kPixels * 4u, receipt.value().submissionCount);
    }
    device.destroyBuffer(readback.value());
    device.destroyTexture(dstTex.value());
    device.destroyTexture(srcTex.value());
    flat.shutdown();
}

} // namespace

int main() {
    // 1. Without a host request: what Cyveyl enables by itself.
    std::vector<std::string> baseline;
    {
        auto res = rhi::createVulkanDevice(baseDesc("CyveylHostInterop.Baseline"));
        if (cyveyl::test::isMissingMandatoryValidation(res)) {
            return cyveyl::test::kSkipExitCode;
        }
        if (!res) {
            std::fprintf(stderr, "[FAIL] createVulkanDevice: %s\n", res.status().message.c_str());
            return 1;
        }
        auto device = res.takeValue();
        for (const char* e : device->enabledDeviceExtensions()) {
            baseline.emplace_back(e);
        }
        const auto& caps = device->capabilities();
        std::printf("[INFO] GPU: %s, %zu extensions enabled by Cyveyl\n", caps.deviceName.c_str(),
                    baseline.size());
        CYVEYL_CHECK(!caps.hasCooperativeVectorNv);
        CYVEYL_CHECK(!caps.hasPushDescriptor);
        CYVEYL_CHECK(!caps.hasShaderAtomicFloat);
        CYVEYL_CHECK(!caps.hasReplicatedComposites);
        CYVEYL_CHECK(!enabled(*device, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME));
        checkDeviceWorks(*device);
        CYVEYL_CHECK(device->validationErrorCount() == 0u);
    }

    // 2. A CyNNL-like request: extensions, aggregates, extension structures, an unknown one.
    for (const bool refuseCoopVec : {false, true}) {
        NeuralRequest request;
        auto desc = baseDesc("CyveylHostInterop.Neural");
        desc.disableCooperativeVector = refuseCoopVec;
        desc.hostDeviceRequest = [&](const rhi::HostDeviceQuery& q) {
            return buildNeuralRequest(request, q);
        };
        auto res = rhi::createVulkanDevice(desc);
        CYVEYL_CHECK(res.isOk());
        if (!res) {
            std::fprintf(stderr, "[FAIL] createVulkanDevice (host request): %s\n",
                         res.status().message.c_str());
            continue;
        }
        auto device = res.takeValue();
        const auto& caps = device->capabilities();
        const DeviceOffer& offer = request.offer;
        CYVEYL_CHECK(request.calls == 1);
        CYVEYL_CHECK(request.seen.instance != nullptr);
        CYVEYL_CHECK(request.seen.physicalDevice != nullptr);
        CYVEYL_CHECK(request.seen.getInstanceProcAddr != nullptr);

        for (const std::string& e : baseline) {
            CYVEYL_CHECK(enabled(*device, e.c_str()));
        }
        CYVEYL_CHECK(!enabled(*device, kMissingExtension));
        const bool coopVecExt = offer.has(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
        CYVEYL_CHECK(enabled(*device, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) ==
                     offer.has(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME));
        CYVEYL_CHECK(enabled(*device, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) ==
                     offer.has(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME));
        CYVEYL_CHECK(enabled(*device, VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME) ==
                     (coopVecExt && !refuseCoopVec));
        CYVEYL_CHECK(caps.hasCooperativeVectorNv == (coopVecExt && offer.coopVec && !refuseCoopVec));
        CYVEYL_CHECK(caps.hasPushDescriptor == offer.has(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME));
        CYVEYL_CHECK(caps.hasShaderAtomicFloat ==
                     (offer.has(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) && offer.atomicFloatAdd));
        CYVEYL_CHECK(caps.hasReplicatedComposites ==
                     (offer.has(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME) &&
                      offer.replicatedComposites));
        CYVEYL_CHECK(caps.hasShaderIntegerDotProduct == offer.integerDotProduct);
        std::printf("[INFO] host request (refuse coopvec %d): %zu extensions, coopvec %d, push "
                    "descriptor %d, atomic float %d, replicated composites %d, dot product %d, "
                    "shader clock (unknown structure) %d\n",
                    static_cast<int>(refuseCoopVec), device->enabledDeviceExtensions().size(),
                    static_cast<int>(caps.hasCooperativeVectorNv),
                    static_cast<int>(caps.hasPushDescriptor),
                    static_cast<int>(caps.hasShaderAtomicFloat),
                    static_cast<int>(caps.hasReplicatedComposites),
                    static_cast<int>(caps.hasShaderIntegerDotProduct),
                    static_cast<int>(request.clockLinked));
        checkDeviceWorks(*device);
        checkInterop(*device, request);
        if (!refuseCoopVec) {
            checkGraphPasses(*device);
        }
        CYVEYL_CHECK(device->validationErrorCount() == 0u);
    }

    // 3. Structures promoted into Vulkan 1.1 / 1.3, given on their own.
    {
        NeuralRequest request;
        auto desc = baseDesc("CyveylHostInterop.Promoted");
        desc.hostDeviceRequest = [&](const rhi::HostDeviceQuery& q) {
            request.offer = queryOffer(q);
            request.dot.shaderIntegerDotProduct = VK_TRUE;
            request.storage16.storageBuffer16BitAccess = VK_TRUE;
            request.storage16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
            request.dot.pNext = &request.storage16;
            request.storage16.pNext = nullptr;
            rhi::HostDeviceRequest req;
            req.featureChain = &request.dot;
            return req;
        };
        auto res = rhi::createVulkanDevice(desc);
        CYVEYL_CHECK(res.isOk());
        if (res) {
            auto device = res.takeValue();
            CYVEYL_CHECK(device->capabilities().hasShaderIntegerDotProduct ==
                         request.offer.integerDotProduct);
            checkDeviceWorks(*device);
            CYVEYL_CHECK(device->validationErrorCount() == 0u);
        }
    }

    // 4. RHI B9: a texture of the host still imported when the device goes: its view is not Cyveyl's.
    {
        u32 messages = 0u;
        auto desc = baseDesc("CyveylHostInterop.ImportedAtShutdown");
        desc.validationCallback = [&messages](rhi::ValidationSeverity severity,
                                              std::string_view text) {
            if (severity != rhi::ValidationSeverity::Info) {
                ++messages;
                std::fprintf(stderr, "[INFO] %.*s\n", static_cast<int>(text.size()), text.data());
            }
        };
        auto res = rhi::createVulkanDevice(desc);
        CYVEYL_CHECK(res.isOk());
        if (res) {
            auto device = res.takeValue();
            rhi::TextureDesc td{};
            td.extent = {16u, 16u, 1u};
            td.format = rhi::Format::RGBA8_UNORM;
            td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
            td.debugName = "HostInterop.HostImage";
            const auto owner = device->createTexture(td).takeValue();
            const auto native = interop::vulkanTexture(*device, owner).takeValue();
            const auto info = interop::vulkanDeviceInfo(*device);
            const auto createView = reinterpret_cast<PFN_vkCreateImageView>(
                info.getDeviceProcAddr(info.device, "vkCreateImageView"));
            const auto destroyView = reinterpret_cast<PFN_vkDestroyImageView>(
                info.getDeviceProcAddr(info.device, "vkDestroyImageView"));
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = native.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = native.format;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            VkImageView view = VK_NULL_HANDLE;
            CYVEYL_CHECK(createView(info.device, &vi, nullptr, &view) == VK_SUCCESS);
            interop::HostTextureImport import{};
            import.image = native.image;
            import.view = view;
            import.format = native.format;
            import.extent = native.extent;
            CYVEYL_CHECK(interop::importHostTexture(*device, import).hasValue());
            CYVEYL_CHECK(device->waitIdle().isOk());
            // The device belongs to Cyveyl: the host destroys what it made before it goes
            destroyView(info.device, view, nullptr);
            device.reset();
            CYVEYL_CHECK(messages == 0u);
        }
    }

    if (gFailures != 0) {
        std::fprintf(stderr, "[FAIL] %d check(s) failed\n", gFailures);
        return 1;
    }
    std::printf("[PASS] host interop\n");
    return 0;
}
