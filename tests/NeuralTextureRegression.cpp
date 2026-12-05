// B9 (Cyngine neural rendering, CyNTC): what neural textures need from Cyveyl.
//   1. Block-compressed textures filled from a buffer at a given mip and region (BC1-BC7, ASTC
//      4x4 / 6x6 / 8x8 when the device has them): copyBufferToTexture then copyTextureToBuffer
//      give back the same blocks.
//   2. A host-owned VkImage (its own memory and view) imported into the bindless heap
//      (interop::importHostTexture): Cyveyl's command lists copy it, a material samples it (the
//      sphere is drawn in the image's colour), and releasing it never destroys the host's objects
//      (validation would report a double destroy / leak).
//   3. A streamable texture whose mips come from a host TextureMipProvider (BC7 blocks copied from
//      a buffer when BC is available, RGBA8 otherwise): created at its pinned tail, promoted to
//      mip 0 by the streaming, each rebuild asking the provider for exactly the resident mips.
//   4. A host submission on Cyveyl's graphics queue (interop::withQueueLock, the host's own
//      VkCommandPool) between two frames.

#include <vulkan/vulkan_core.h>

#include "cyveyl/Cyveyl.h"
#include "cyveyl/interop/VulkanInterop.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] NeuralTextureRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

using namespace cyveyl;

constexpr u32 kW = 96u;
constexpr u32 kH = 64u;

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float phi = static_cast<float>(i) / static_cast<float>(stacks) * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            const float sx = -cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float sy = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float sz = cyskalyr::cos(phi);
            m.positions.push_back({sx * radius, sy * radius, sz * radius});
            m.normals.push_back({sx, sy, sz});
            m.uv0.push_back({u, static_cast<float>(i) / static_cast<float>(stacks)});
        }
    }
    const int ring = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            const cyprisme::u32 a = static_cast<cyprisme::u32>(i * ring + j);
            const cyprisme::u32 b = static_cast<cyprisme::u32>((i + 1) * ring + j);
            const cyprisme::u32 c = static_cast<cyprisme::u32>((i + 1) * ring + j + 1);
            const cyprisme::u32 d = static_cast<cyprisme::u32>(i * ring + j + 1);
            for (cyprisme::u32 v : {a, b, c, a, c, d}) {
                m.indices.push_back(v);
            }
        }
    }
    m.materials.push_back({"SphereMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

void transition(rhi::CommandList& cmd, rhi::TextureHandle tex, rhi::TextureLayout from,
                rhi::TextureLayout to, u32 baseMip, u32 mipCount) {
    rhi::BarrierBatch b{};
    rhi::TextureBarrierDesc tb{};
    tb.texture = tex;
    tb.srcStage = rhi::PipelineStage::AllCommands;
    tb.srcAccess = rhi::AccessFlags::TransferWrite | rhi::AccessFlags::ShaderWrite;
    tb.dstStage = rhi::PipelineStage::AllCommands;
    tb.dstAccess = rhi::AccessFlags::TransferRead | rhi::AccessFlags::TransferWrite |
                   rhi::AccessFlags::ShaderRead;
    tb.oldLayout = from;
    tb.newLayout = to;
    tb.baseMipLevel = baseMip;
    tb.mipLevelCount = mipCount;
    b.textureBarriers.push_back(tb);
    cmd.pipelineBarrier(b);
}

// ---- 3. A TextureMipProvider writing blocks / texels from a host buffer
class TestMipProvider final : public scene::TextureMipProvider {
public:
    struct Call {
        u32 topMip;
        u32 mipCount;
        u64 userData;
    };
    std::vector<Call> calls;
    bool fail = false;

    Status provideMips(rhi::Device& device, const scene::TextureMipRequest& req) override {
        calls.push_back({req.topMip, req.mipCount, req.userData});
        if (fail) {
            return Status::error(StatusCode::NotFound, "test provider failure");
        }
        // One staging buffer with every resident mip; texel / block value = source mip index.
        std::vector<u64> offsets;
        u64 total = 0ull;
        for (u32 i = 0u; i < req.mipCount; ++i) {
            offsets.push_back(total);
            const u32 mw = std::max(1u, req.width >> (req.topMip + i));
            const u32 mh = std::max(1u, req.height >> (req.topMip + i));
            total += (rhi::computeTextureMipBytes(req.format, mw, mh) + 15ull) & ~15ull;
        }
        rhi::BufferDesc bd{};
        bd.size = total;
        bd.usage = rhi::BufferUsage::TransferSrc;
        bd.memory = rhi::MemoryUsage::CpuToGpu;
        bd.registerBindless = false;
        bd.debugName = "TestProviderStaging";
        auto staging = device.createBuffer(bd);
        if (!staging) {
            return staging.status();
        }
        u8* dst = static_cast<u8*>(device.bufferInfo(staging.value()).value().mappedData);
        for (u32 i = 0u; i < req.mipCount; ++i) {
            const u32 mw = std::max(1u, req.width >> (req.topMip + i));
            const u32 mh = std::max(1u, req.height >> (req.topMip + i));
            std::memset(dst + offsets[i], static_cast<int>(0x10u + req.topMip + i),
                        static_cast<size_t>(rhi::computeTextureMipBytes(req.format, mw, mh)));
        }
        auto cmdRes = device.beginCommandList(rhi::QueueType::Graphics);
        if (!cmdRes) {
            device.destroyBuffer(staging.value());
            return cmdRes.status();
        }
        auto cmd = cmdRes.takeValue();
        transition(*cmd, req.texture, rhi::TextureLayout::Undefined, rhi::TextureLayout::TransferDst,
                   0u, req.mipCount);
        for (u32 i = 0u; i < req.mipCount; ++i) {
            rhi::BufferTextureCopyRegion reg{};
            reg.bufferOffset = offsets[i];
            reg.mipLevel = i;
            reg.textureExtent = {std::max(1u, req.width >> (req.topMip + i)),
                                 std::max(1u, req.height >> (req.topMip + i)), 1u};
            cmd->copyBufferToTexture(staging.value(), req.texture, rhi::TextureLayout::TransferDst,
                                     reg);
        }
        transition(*cmd, req.texture, rhi::TextureLayout::TransferDst,
                   rhi::TextureLayout::ShaderReadOnly, 0u, req.mipCount);
        const Status st = device.submitAndWait(std::move(cmd));
        device.destroyBuffer(staging.value());
        return st;
    }
};

// ---- Raw Vulkan of the "host" (CyNTC's own images, command pool and submissions)
struct HostVk {
    PFN_vkGetPhysicalDeviceMemoryProperties getMemoryProperties = nullptr;
    PFN_vkCreateImage createImage = nullptr;
    PFN_vkDestroyImage destroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements getImageMemoryRequirements = nullptr;
    PFN_vkAllocateMemory allocateMemory = nullptr;
    PFN_vkFreeMemory freeMemory = nullptr;
    PFN_vkBindImageMemory bindImageMemory = nullptr;
    PFN_vkCreateImageView createImageView = nullptr;
    PFN_vkDestroyImageView destroyImageView = nullptr;
    PFN_vkCreateCommandPool createCommandPool = nullptr;
    PFN_vkDestroyCommandPool destroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers allocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer beginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer endCommandBuffer = nullptr;
    PFN_vkCmdPipelineBarrier cmdPipelineBarrier = nullptr;
    PFN_vkCmdClearColorImage cmdClearColorImage = nullptr;
    PFN_vkCreateFence createFence = nullptr;
    PFN_vkDestroyFence destroyFence = nullptr;
    PFN_vkWaitForFences waitForFences = nullptr;
    PFN_vkQueueSubmit queueSubmit = nullptr;

    bool load(const interop::VulkanDeviceInfo& info) {
        const auto gipa = info.getInstanceProcAddr;
        const auto gdpa = info.getDeviceProcAddr;
        getMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa(info.instance, "vkGetPhysicalDeviceMemoryProperties"));
#define CYV_LOAD(member, name) member = reinterpret_cast<PFN_##name>(gdpa(info.device, #name))
        CYV_LOAD(createImage, vkCreateImage);
        CYV_LOAD(destroyImage, vkDestroyImage);
        CYV_LOAD(getImageMemoryRequirements, vkGetImageMemoryRequirements);
        CYV_LOAD(allocateMemory, vkAllocateMemory);
        CYV_LOAD(freeMemory, vkFreeMemory);
        CYV_LOAD(bindImageMemory, vkBindImageMemory);
        CYV_LOAD(createImageView, vkCreateImageView);
        CYV_LOAD(destroyImageView, vkDestroyImageView);
        CYV_LOAD(createCommandPool, vkCreateCommandPool);
        CYV_LOAD(destroyCommandPool, vkDestroyCommandPool);
        CYV_LOAD(allocateCommandBuffers, vkAllocateCommandBuffers);
        CYV_LOAD(beginCommandBuffer, vkBeginCommandBuffer);
        CYV_LOAD(endCommandBuffer, vkEndCommandBuffer);
        CYV_LOAD(cmdPipelineBarrier, vkCmdPipelineBarrier);
        CYV_LOAD(cmdClearColorImage, vkCmdClearColorImage);
        CYV_LOAD(createFence, vkCreateFence);
        CYV_LOAD(destroyFence, vkDestroyFence);
        CYV_LOAD(waitForFences, vkWaitForFences);
        CYV_LOAD(queueSubmit, vkQueueSubmit);
#undef CYV_LOAD
        return getMemoryProperties && createImage && destroyImage && getImageMemoryRequirements &&
               allocateMemory && freeMemory && bindImageMemory && createImageView &&
               destroyImageView && createCommandPool && destroyCommandPool &&
               allocateCommandBuffers && beginCommandBuffer && endCommandBuffer &&
               cmdPipelineBarrier && cmdClearColorImage && createFence && destroyFence &&
               waitForFences && queueSubmit;
    }
};

// Records `record` into a command buffer of the host's own VkCommandPool (Cyveyl's graphics queue
// family) and submits it on Cyveyl's graphics queue under interop::withQueueLock, then waits.
template <typename Record>
bool submitHost(rhi::Device& device, const HostVk& vk, const interop::VulkanDeviceInfo& info,
                Record&& record) {
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = info.graphics.familyIndex;
    VkCommandPool pool = VK_NULL_HANDLE;
    if (vk.createCommandPool(info.device, &pci, nullptr, &pool) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1u;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool ok = vk.allocateCommandBuffers(info.device, &cai, &cb) == VK_SUCCESS;
    VkFence fence = VK_NULL_HANDLE;
    if (ok) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk.beginCommandBuffer(cb, &bi);
        record(cb);
        vk.endCommandBuffer(cb);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        ok = vk.createFence(info.device, &fci, nullptr, &fence) == VK_SUCCESS;
    }
    if (ok) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cb;
        VkResult res = VK_ERROR_UNKNOWN;
        interop::withQueueLock(device, rhi::QueueType::Graphics,
                               [&](VkQueue q) { res = vk.queueSubmit(q, 1u, &si, fence); });
        ok = res == VK_SUCCESS &&
             vk.waitForFences(info.device, 1u, &fence, VK_TRUE, ~0ull) == VK_SUCCESS;
    }
    if (fence != VK_NULL_HANDLE) {
        vk.destroyFence(info.device, fence, nullptr);
    }
    vk.destroyCommandPool(info.device, pool, nullptr);
    return ok;
}

// Host-side image: RGBA8, device-local, its own memory and view, cleared to `colour` and left in
// SHADER_READ_ONLY_OPTIMAL.
struct HostImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

bool createHostImage(rhi::Device& device, const HostVk& vk, const interop::VulkanDeviceInfo& info,
                     u32 size, const float colour[4], HostImage& out) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {size, size, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vk.createImage(info.device, &ici, nullptr, &out.image) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req{};
    vk.getImageMemoryRequirements(info.device, out.image, &req);
    VkPhysicalDeviceMemoryProperties props{};
    vk.getMemoryProperties(info.physicalDevice, &props);
    u32 type = ~0u;
    for (u32 i = 0u; i < props.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) != 0u &&
            (props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
            type = i;
            break;
        }
    }
    if (type == ~0u) {
        return false;
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    if (vk.allocateMemory(info.device, &mai, nullptr, &out.memory) != VK_SUCCESS ||
        vk.bindImageMemory(info.device, out.image, out.memory, 0u) != VK_SUCCESS) {
        return false;
    }
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = out.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_R8G8B8A8_UNORM;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    if (vk.createImageView(info.device, &vci, nullptr, &out.view) != VK_SUCCESS) {
        return false;
    }
    return submitHost(device, vk, info, [&](VkCommandBuffer cb) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = 0u;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = out.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0u, 0u, nullptr, 0u, nullptr, 1u, &b);
        VkClearColorValue cv{};
        std::memcpy(cv.float32, colour, sizeof(float) * 4u);
        vk.cmdClearColorImage(cb, out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1u,
                              &b.subresourceRange);
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                              0u, 0u, nullptr, 0u, nullptr, 1u, &b);
    });
}

void destroyHostImage(const HostVk& vk, const interop::VulkanDeviceInfo& info, HostImage& img) {
    if (img.view != VK_NULL_HANDLE) {
        vk.destroyImageView(info.device, img.view, nullptr);
    }
    if (img.image != VK_NULL_HANDLE) {
        vk.destroyImage(info.device, img.image, nullptr);
    }
    if (img.memory != VK_NULL_HANDLE) {
        vk.freeMemory(info.device, img.memory, nullptr);
    }
    img = {};
}

// ---- 1. Compressed blocks: buffer -> texture (mip 1, a region) -> buffer
void checkCompressedRoundTrip(rhi::Device& device, rhi::Format format, const char* name) {
    const u32 be = rhi::formatBlockExtent(format);
    const u32 bb = rhi::formatBlockSizeBytes(format);
    CYVEYL_CHECK(be >= 4u && (bb == 8u || bb == 16u));
    const u32 size = be * 16u; // mip 1 = 8 x 8 blocks
    rhi::TextureDesc td{};
    td.extent = {size, size, 1u};
    td.mipLevels = 3u;
    td.format = format;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst |
               rhi::TextureUsage::TransferSrc;
    td.debugName = name;
    auto texRes = device.createTexture(td);
    CYVEYL_CHECK(texRes.hasValue());
    if (!texRes) return;
    const rhi::TextureHandle tex = texRes.value();
    CYVEYL_CHECK(device.textureInfo(tex).value().bindlessSampledIndex != kInvalidBindlessIndex);

    // Region of mip 1: blocks (1, 2) .. (1 + 3, 2 + 2), i.e. 3 x 2 blocks
    const u32 blocksX = 3u;
    const u32 blocksY = 2u;
    const u64 bytes = u64(blocksX) * blocksY * bb;
    CYVEYL_CHECK(rhi::computeTextureMipBytes(format, blocksX * be, blocksY * be) == bytes);
    rhi::BufferDesc bd{};
    bd.size = bytes;
    bd.usage = rhi::BufferUsage::TransferSrc | rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::CpuToGpu;
    bd.registerBindless = false;
    auto src = device.createBuffer(bd).takeValue();
    bd.memory = rhi::MemoryUsage::GpuToCpu;
    auto dst = device.createBuffer(bd).takeValue();
    u8* srcBytes = static_cast<u8*>(device.bufferInfo(src).value().mappedData);
    for (u64 i = 0u; i < bytes; ++i) {
        srcBytes[i] = static_cast<u8>((i * 131u + 7u) ^ (i >> 3u));
    }
    std::memset(device.bufferInfo(dst).value().mappedData, 0, static_cast<size_t>(bytes));

    rhi::BufferTextureCopyRegion reg{};
    reg.mipLevel = 1u;
    reg.textureOffset = {static_cast<i32>(be), static_cast<i32>(2u * be), 0};
    reg.textureExtent = {blocksX * be, blocksY * be, 1u};
    auto cmd = device.beginCommandList(rhi::QueueType::Graphics).takeValue();
    transition(*cmd, tex, rhi::TextureLayout::Undefined, rhi::TextureLayout::TransferDst, 0u, 3u);
    cmd->copyBufferToTexture(src, tex, rhi::TextureLayout::TransferDst, reg);
    transition(*cmd, tex, rhi::TextureLayout::TransferDst, rhi::TextureLayout::TransferSrc, 1u, 1u);
    cmd->copyTextureToBuffer(tex, rhi::TextureLayout::TransferSrc, dst, reg);
    CYVEYL_CHECK(device.submitAndWait(std::move(cmd)).isOk());
    const bool same = std::memcmp(device.bufferInfo(dst).value().mappedData, srcBytes,
                                  static_cast<size_t>(bytes)) == 0;
    CYVEYL_CHECK(same);
    std::printf("[INFO] %s: %u x %u blocks at mip 1 %s\n", name, blocksX, blocksY,
                same ? "round-trip exact" : "MISMATCH");
    device.destroyBuffer(src);
    device.destroyBuffer(dst);
    device.destroyTexture(tex);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylNeuralTextureRegression";
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) return 1;
    auto device = devRes.takeValue();
    const rhi::DeviceCapabilities caps = device->capabilities();
    std::printf("[INFO] textureCompressionBC %s, textureCompressionASTC_LDR %s\n",
                caps.hasTextureCompressionBc ? "on" : "off",
                caps.hasTextureCompressionAstc ? "on" : "off");

    // ---- Format helpers
    CYVEYL_CHECK(rhi::formatBlockSizeBytes(rhi::Format::BC1_UNORM) == 8u);
    CYVEYL_CHECK(rhi::formatBlockSizeBytes(rhi::Format::BC4_UNORM) == 8u);
    CYVEYL_CHECK(rhi::formatBlockSizeBytes(rhi::Format::BC6H_UFLOAT) == 16u);
    CYVEYL_CHECK(rhi::formatBlockExtent(rhi::Format::ASTC_8x8_SRGB) == 8u);
    CYVEYL_CHECK(rhi::computeTextureMipBytes(rhi::Format::ASTC_6x6_UNORM, 13u, 7u) == 3u * 2u * 16u);
    CYVEYL_CHECK(rhi::computeTextureMipBytes(rhi::Format::BC1_SRGB, 1u, 1u) == 8u);
    CYVEYL_CHECK(!rhi::isCompressedFormat(rhi::Format::RGBA8_UNORM));
    CYVEYL_CHECK(rhi::formatBlockExtent(rhi::Format::RGBA8_UNORM) == 1u);

    // ---- 1. Compressed textures from a buffer
    struct NamedFormat {
        rhi::Format format;
        const char* name;
    };
    const NamedFormat bcFormats[] = {
        {rhi::Format::BC1_UNORM, "BC1"},     {rhi::Format::BC2_SRGB, "BC2"},
        {rhi::Format::BC3_UNORM, "BC3"},     {rhi::Format::BC4_UNORM, "BC4"},
        {rhi::Format::BC5_SNORM, "BC5s"},    {rhi::Format::BC6H_UFLOAT, "BC6H"},
        {rhi::Format::BC7_SRGB, "BC7"},
    };
    const NamedFormat astcFormats[] = {
        {rhi::Format::ASTC_4x4_UNORM, "ASTC4x4"},
        {rhi::Format::ASTC_6x6_SRGB, "ASTC6x6"},
        {rhi::Format::ASTC_8x8_UNORM, "ASTC8x8"},
    };
    if (caps.hasTextureCompressionBc) {
        for (const auto& f : bcFormats) {
            checkCompressedRoundTrip(*device, f.format, f.name);
        }
    }
    if (caps.hasTextureCompressionAstc) {
        for (const auto& f : astcFormats) {
            checkCompressedRoundTrip(*device, f.format, f.name);
        }
    }

    // ---- 2. A host image in the bindless heap
    const interop::VulkanDeviceInfo info = interop::vulkanDeviceInfo(*device);
    HostVk vk;
    CYVEYL_CHECK(vk.load(info));
    const float green[4] = {0.05f, 0.85f, 0.10f, 1.0f};
    HostImage hostImg;
    CYVEYL_CHECK(createHostImage(*device, vk, info, 16u, green, hostImg));

    interop::HostTextureImport imp{};
    imp.image = hostImg.image;
    imp.view = hostImg.view;
    imp.format = VK_FORMAT_R8G8B8A8_UNORM;
    imp.extent = {16u, 16u, 1u};
    imp.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    auto importedRes = interop::importHostTexture(*device, imp);
    CYVEYL_CHECK(importedRes.hasValue());
    if (!importedRes) return 1;
    const rhi::TextureHandle imported = importedRes.value();
    const rhi::TextureInfo impInfo = device->textureInfo(imported).value();
    CYVEYL_CHECK(impInfo.bindlessSampledIndex != kInvalidBindlessIndex);
    CYVEYL_CHECK(impInfo.bindlessStorageIndex == kInvalidBindlessIndex);
    CYVEYL_CHECK(impInfo.format == rhi::Format::RGBA8_UNORM && impInfo.extent.width == 16u);
    {
        auto back = interop::vulkanTexture(*device, imported);
        CYVEYL_CHECK(back.hasValue() && back.value().image == hostImg.image &&
                     back.value().view == hostImg.view);
    }
    // Cyveyl's command list copies it (and puts it back in the layout the host keeps)
    {
        rhi::BufferDesc bd{};
        bd.size = 16ull * 16ull * 4ull;
        bd.usage = rhi::BufferUsage::TransferDst;
        bd.memory = rhi::MemoryUsage::GpuToCpu;
        bd.registerBindless = false;
        auto rb = device->createBuffer(bd).takeValue();
        auto cmd = device->beginCommandList(rhi::QueueType::Graphics).takeValue();
        transition(*cmd, imported, rhi::TextureLayout::ShaderReadOnly,
                   rhi::TextureLayout::TransferSrc, 0u, 1u);
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {16u, 16u, 1u};
        cmd->copyTextureToBuffer(imported, rhi::TextureLayout::TransferSrc, rb, reg);
        transition(*cmd, imported, rhi::TextureLayout::TransferSrc,
                   rhi::TextureLayout::ShaderReadOnly, 0u, 1u);
        CYVEYL_CHECK(device->submitAndWait(std::move(cmd)).isOk());
        const u8* px = static_cast<const u8*>(device->bufferInfo(rb).value().mappedData);
        std::printf("[INFO] host image read by Cyveyl: (%u, %u, %u, %u)\n", px[0], px[1], px[2],
                    px[3]);
        // UNORM conversion of (0.05, 0.85, 0.10, 1): +-1 for the rounding of the clear
        CYVEYL_CHECK(std::abs(int(px[0]) - 13) <= 1 && std::abs(int(px[1]) - 217) <= 1 &&
                     std::abs(int(px[2]) - 26) <= 1 && px[3] == 255u);
        CYVEYL_CHECK(px[(16u * 16u - 1u) * 4u + 1u] == 217u);
        device->destroyBuffer(rb);
    }

    // A material samples it: the sphere is green; the TextureManager's provided texture is used
    // by a second sphere.
    scene::TextureManager texMgr(*device);
    CYVEYL_CHECK(texMgr.initialize().isOk());
    const u32 samp = texMgr.defaultPbrSamplerIndex();

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));
    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcRoot / "shaders";
    rDesc.precompiledSpvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
    CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;
    auto ball = cyprisme::cookMesh(makeSphere(120.0f, 16, 24), cookCfg).takeValue().asset;
    scene::GpuScene gpuScene(*device);
    auto mBall = gpuScene.uploadAsset(ball, "Ball").takeValue();
    const u32 matHost = gpuScene.addMaterial(scene::MaterialBuilder{}
                                                 .baseColor(1.0f, 1.0f, 1.0f)
                                                 .roughness(1.0f)
                                                 .albedoTexture(impInfo.bindlessSampledIndex, samp)
                                                 .build());
    (void)gpuScene.addInstance({mBall, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, matHost});
    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-1.0f, 0.0f, 0.3f};
    sun.intensity = 2.0f;
    gpuScene.addLight(sun);
    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-500.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto outTex = device->createTexture(outDesc).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;
    rhi::BufferDesc ldrDesc{};
    ldrDesc.size = u64(kW) * kH * 4ull;
    ldrDesc.usage = rhi::BufferUsage::TransferDst;
    ldrDesc.memory = rhi::MemoryUsage::GpuToCpu;
    ldrDesc.registerBindless = false;
    auto ldrBuf = device->createBuffer(ldrDesc).takeValue();
    renderer::RenderSettings settings{};
    settings.mode = renderer::RenderMode::RasterPure;
    settings.enableAutoExposure = false;
    settings.enableBloom = false;
    settings.enableGtao = false;
    settings.enableTaa = false;
    settings.framesInFlight = 1u;

    auto renderCentre = [&]() {
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, settings).isOk());
        CYVEYL_CHECK(device->waitIdle().isOk());
        auto cmd = device->beginCommandList(rhi::QueueType::Graphics).takeValue();
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmd->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, ldrBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(std::move(cmd)).isOk());
        const u8* px = static_cast<const u8*>(device->bufferInfo(ldrBuf).value().mappedData);
        const u32 c = ((kH / 2u) * kW + kW / 2u) * 4u;
        return std::array<u8, 3>{px[c], px[c + 1u], px[c + 2u]};
    };
    {
        const auto c = renderCentre();
        std::printf("[INFO] sphere sampled from the host image: centre (%u, %u, %u)\n", c[0], c[1],
                    c[2]);
        // Tone mapping (AgX) desaturates: green clearly dominant is enough
        CYVEYL_CHECK(c[1] > 60u && c[1] > c[0] + 40u && c[1] > c[2] + 40u);
    }

    // ---- 4. A host submission on Cyveyl's graphics queue between two frames
    CYVEYL_CHECK(submitHost(*device, vk, info, [&](VkCommandBuffer cb) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = hostImg.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                              VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u,
                              &b);
    }));
    {
        const auto c = renderCentre();
        CYVEYL_CHECK(c[1] > 60u && c[1] > c[0] + 40u);
    }

    // ---- 3. Mips provided by the host
    {
        TestMipProvider provider;
        const bool bc = caps.hasTextureCompressionBc;
        scene::ProvidedTextureDesc pd{};
        pd.format = bc ? rhi::Format::BC7_UNORM : rhi::Format::RGBA8_UNORM;
        pd.width = 256u;
        pd.height = 128u;
        pd.mipLevels = 9u;
        pd.userData = 0xC0FFEEull;
        auto h = texMgr.createProvidedTexture(pd, provider, true, "TestNeuralTexture");
        CYVEYL_CHECK(h.hasValue());
        if (h) {
            const u32 pinned = texMgr.currentTopMip(h.value());
            CYVEYL_CHECK(provider.calls.size() == 1u);
            CYVEYL_CHECK(pinned == 3u); // 256 >> 3 = 32 = pinnedTailMaxExtent
            CYVEYL_CHECK(provider.calls[0].topMip == pinned &&
                         provider.calls[0].mipCount == 9u - pinned &&
                         provider.calls[0].userData == 0xC0FFEEull);
            CYVEYL_CHECK(texMgr.bindlessIndex(h.value()) != kInvalidBindlessIndex);
            CYVEYL_CHECK(texMgr.totalMipCount(h.value()) == 9u);

            texMgr.requestTargetTopMip(h.value(), 0u, 1u);
            auto up = texMgr.updateMipStreaming(1u);
            CYVEYL_CHECK(up.hasValue() && up.value() >= 1u);
            CYVEYL_CHECK(texMgr.currentTopMip(h.value()) == 0u);
            CYVEYL_CHECK(provider.calls.size() == 2u && provider.calls[1].topMip == 0u &&
                         provider.calls[1].mipCount == 9u);
            u64 expected = 0ull;
            for (u32 m = 0u; m < 9u; ++m) {
                expected += rhi::computeTextureMipBytes(pd.format, std::max(1u, 256u >> m),
                                                        std::max(1u, 128u >> m));
            }
            CYVEYL_CHECK(texMgr.residentBytes(h.value()) == expected);

            // A failing provider keeps the resident mips
            provider.fail = true;
            texMgr.requestTargetTopMip(h.value(), 2u, 2u);
            (void)texMgr.updateMipStreaming(2u);
            CYVEYL_CHECK(provider.calls.size() >= 3u);
            CYVEYL_CHECK(texMgr.currentTopMip(h.value()) == 0u);
            provider.fail = false;
            std::printf("[INFO] provided %s texture: %zu provider calls, %llu bytes resident\n",
                        bc ? "BC7" : "RGBA8", provider.calls.size(),
                        static_cast<unsigned long long>(texMgr.residentBytes(h.value())));
        }
        // Invalid descriptions
        scene::ProvidedTextureDesc bad = pd;
        bad.mipLevels = 10u;
        CYVEYL_CHECK(!texMgr.createProvidedTexture(bad, provider).hasValue());
        bad = pd;
        bad.width = 0u;
        CYVEYL_CHECK(!texMgr.createProvidedTexture(bad, provider).hasValue());
    }

    // ---- Release: Cyveyl's handle goes, the host's image and view stay the host's
    CYVEYL_CHECK(device->waitIdle().isOk());
    device->destroyTexture(imported);
    CYVEYL_CHECK(!device->textureInfo(imported).hasValue());
    CYVEYL_CHECK(device->waitIdle().isOk());
    renderer.shutdown();
    texMgr.shutdown();
    device->destroyBuffer(ldrBuf);
    device->destroyTexture(outTex);
    destroyHostImage(vk, info, hostImg); // validation reports a double destroy if Cyveyl did it
    CYVEYL_CHECK(device->waitIdle().isOk());
    const u64 valErr = device->validationErrorCount();
    const u64 valWarn = device->validationWarningCount();
    std::printf("[INFO] Vulkan Validation summary: enabled=%d errors=%llu warnings=%llu\n",
                static_cast<int>(device->validationEnabled()),
                static_cast<unsigned long long>(valErr), static_cast<unsigned long long>(valWarn));
    CYVEYL_CHECK(valErr == 0ull);
    CYVEYL_CHECK(valWarn == 0ull);

    if (gFailures != 0) {
        std::printf("[FAIL] NeuralTextureRegression: %d check(s) failed\n", gFailures);
        return 1;
    }
    std::printf("[PASS] NeuralTextureRegression\n");
    return 0;
}
