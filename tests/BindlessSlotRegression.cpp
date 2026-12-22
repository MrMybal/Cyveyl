// RHI B18: a stable bindless slot (Device::writeSampledTextureSlot, the mips of TextureManager) is
// given another texture while command lists that read it are in flight. Vulkan only allows a
// descriptor to be written while no pending command buffer uses it.
//
// The test watches the descriptor writes and the submissions through volk's function pointers,
// and makes the GPU look late: the timeline values it reports stay where the test holds them.
//  * no write ever goes to a set that a submission still running has bound;
//  * nothing waits as long as there is a free copy of the set, and the wait, when there is none, is
//    for the oldest submission;
//  * every submission reads the textures its slots had when it was submitted.
#include <volk.h>

#include "RenderFixture.h"

#include <map>
#include <set>
#include <vector>

using namespace cyveyl;

namespace {

struct Submission {
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkSemaphore timeline = VK_NULL_HANDLE;
    u64 value = 0ull;
};
struct Watch {
    PFN_vkCmdBindDescriptorSets bind = nullptr;
    PFN_vkQueueSubmit2 submit = nullptr;
    PFN_vkUpdateDescriptorSets update = nullptr;
    PFN_vkGetSemaphoreCounterValue counter = nullptr;
    PFN_vkWaitSemaphores wait = nullptr;

    std::map<VkCommandBuffer, VkDescriptorSet> bound;
    std::vector<Submission> submissions;
    std::set<u32> slots; // the stable slots watched
    bool hold = false;
    std::map<VkSemaphore, u64> held; // what each timeline reports at most while `hold`
    std::vector<u64> waits;
    u32 badWrites = 0u;
    u32 writes = 0u;
} gWatch;

u64 reported(VkDevice device, VkSemaphore timeline) {
    u64 value = 0ull;
    (void)gWatch.counter(device, timeline, &value);
    const auto it = gWatch.held.find(timeline);
    return gWatch.hold && it != gWatch.held.end() ? std::min(value, it->second) : value;
}

VKAPI_ATTR void VKAPI_CALL watchBind(VkCommandBuffer cmd, VkPipelineBindPoint point,
                                     VkPipelineLayout layout, uint32_t first, uint32_t count,
                                     const VkDescriptorSet* sets, uint32_t dynamicCount,
                                     const uint32_t* dynamic) {
    gWatch.bound[cmd] = sets[0];
    gWatch.bind(cmd, point, layout, first, count, sets, dynamicCount, dynamic);
}
VKAPI_ATTR VkResult VKAPI_CALL watchSubmit(VkQueue queue, uint32_t count,
                                           const VkSubmitInfo2* submits, VkFence fence) {
    for (uint32_t i = 0u; i < count; ++i) {
        for (uint32_t c = 0u; c < submits[i].commandBufferInfoCount; ++c) {
            const auto it = gWatch.bound.find(submits[i].pCommandBufferInfos[c].commandBuffer);
            if (it == gWatch.bound.end()) {
                continue;
            }
            const VkSemaphoreSubmitInfo& signal = submits[i].pSignalSemaphoreInfos[0];
            gWatch.submissions.push_back({it->second, signal.semaphore, signal.value});
            gWatch.bound.erase(it);
        }
    }
    return gWatch.submit(queue, count, submits, fence);
}
VKAPI_ATTR void VKAPI_CALL watchUpdate(VkDevice device, uint32_t writeCount,
                                       const VkWriteDescriptorSet* writes, uint32_t copyCount,
                                       const VkCopyDescriptorSet* copies) {
    for (uint32_t i = 0u; i < writeCount; ++i) {
        const VkWriteDescriptorSet& w = writes[i];
        if (w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
            gWatch.slots.count(w.dstArrayElement) == 0u) {
            continue;
        }
        ++gWatch.writes;
        for (const Submission& s : gWatch.submissions) {
            gWatch.badWrites +=
                s.set == w.dstSet && s.value > reported(device, s.timeline) ? 1u : 0u;
        }
    }
    gWatch.update(device, writeCount, writes, copyCount, copies);
}
VKAPI_ATTR VkResult VKAPI_CALL watchCounter(VkDevice device, VkSemaphore timeline,
                                            uint64_t* value) {
    const VkResult res = gWatch.counter(device, timeline, value);
    *value = res == VK_SUCCESS ? reported(device, timeline) : *value;
    return res;
}
VKAPI_ATTR VkResult VKAPI_CALL watchWait(VkDevice device, const VkSemaphoreWaitInfo* info,
                                         uint64_t timeout) {
    const VkResult res = gWatch.wait(device, info, timeout);
    for (uint32_t i = 0u; i < info->semaphoreCount; ++i) {
        gWatch.waits.push_back(info->pValues[i]);
        u64& held = gWatch.held[info->pSemaphores[i]];
        held = std::max(held, info->pValues[i]);
    }
    return res;
}

void watchVulkan() {
    gWatch.bind = vkCmdBindDescriptorSets;
    gWatch.submit = vkQueueSubmit2;
    gWatch.update = vkUpdateDescriptorSets;
    gWatch.counter = vkGetSemaphoreCounterValue;
    gWatch.wait = vkWaitSemaphores;
    vkCmdBindDescriptorSets = watchBind;
    vkQueueSubmit2 = watchSubmit;
    vkUpdateDescriptorSets = watchUpdate;
    vkGetSemaphoreCounterValue = watchCounter;
    vkWaitSemaphores = watchWait;
}

constexpr u32 kSize = 4u;

class SlotTest {
  public:
    explicit SlotTest(test::RenderFixture& fx) : fx_(fx), device_(fx.device()) {
        shader::ShaderCompileRequest req{};
        req.sourcePath = std::filesystem::path(CYVEYL_SOURCE_DIR) /
                         "tests/shaders/cyveyl/tests/OpaqueLightingTest.slang";
        req.entryPoint = "csCaptureFrame";
        req.stage = rhi::ShaderStage::Compute;
        req.precompiledSpirvPath =
            std::filesystem::path(CYVEYL_SHADER_BINARY_DIR) / "OpaqueLightingCapture.cs.spv";
        auto cs = fx.shaders().registerShader("BindlessSlot.ReadCS", req).takeValue();
        pipeline_ = device_.createComputePipeline({cs, "BindlessSlot.Read"}).takeValue();
    }
    ~SlotTest() {
        (void)device_.waitIdle();
        device_.destroyPipeline(pipeline_);
        for (const Read& r : reads_) {
            device_.destroyBuffer(r.buffer);
        }
    }

    // A small texture of one level of red, `level` / 255.
    [[nodiscard]] rhi::TextureHandle texture(u32 level) {
        rhi::TextureDesc td{};
        td.extent = {kSize, kSize, 1u};
        td.format = rhi::Format::RGBA8_UNORM;
        td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
        td.registerBindless = false;
        td.debugName = "BindlessSlot." + std::to_string(level);
        const rhi::TextureHandle tex = device_.createTexture(td).takeValue();
        const std::vector<u8> pixels = image(level);
        const rhi::TextureMipUpload up{0u, 0u, pixels};
        fx_.check(device_.uploadTextureMips(tex, {&up, 1u}).isOk(), "uploadTextureMips");
        return tex;
    }
    [[nodiscard]] static std::vector<u8> image(u32 level) {
        std::vector<u8> pixels(static_cast<usize>(kSize) * kSize * 4u, 255u);
        for (usize i = 0u; i < pixels.size(); i += 4u) {
            pixels[i] = static_cast<u8>(level);
        }
        return pixels;
    }

    // A command list that reads the slot; submit() it, the level read is checked by verify().
    [[nodiscard]] std::unique_ptr<rhi::CommandList> recordRead(u32 slot, u32 expected) {
        rhi::BufferDesc bd{};
        bd.size = sizeof(test::HdrPixel) * kSize * kSize;
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress;
        bd.memory = rhi::MemoryUsage::GpuToCpu;
        bd.registerBindless = false;
        bd.debugName = "BindlessSlot.Pixels";
        const rhi::BufferHandle buffer = device_.createBuffer(bd).takeValue();
        reads_.push_back({buffer, expected});
        struct Push {
            u64 outPixels = 0ull;
            u32 hdrIndex = kInvalidBindlessIndex;
            u32 motionIndex = kInvalidBindlessIndex;
            u32 visIndex = kInvalidBindlessIndex;
            u32 width = kSize;
            u32 height = kSize;
            u32 pad0 = 0u;
            std::array<f32, 4> color{};
        } pc;
        pc.outPixels = device_.getBufferDeviceAddress(buffer);
        pc.hdrIndex = slot;
        auto cmd = device_.beginCommandList(rhi::QueueType::Graphics).takeValue();
        cmd->bindComputePipeline(pipeline_);
        cmd->pushConstants(pc);
        cmd->dispatch(1u, 1u, 1u);
        return cmd;
    }
    void submit(std::unique_ptr<rhi::CommandList> cmd) {
        fx_.check(device_.submit(std::move(cmd)).hasValue(), "submit");
    }
    void verify(const char* what) {
        gWatch.hold = false;
        fx_.check(device_.waitIdle().isOk(), "waitIdle");
        for (const Read& r : reads_) {
            std::vector<test::HdrPixel> px(static_cast<usize>(kSize) * kSize);
            fx_.check(
                device_.readBuffer(r.buffer, px.data(), sizeof(test::HdrPixel) * px.size()).isOk(),
                "readBuffer");
            const u32 level = static_cast<u32>(std::lround(px[5].r * 255.0f));
            fx_.check(level == r.expected, std::string(what) + ": read level " +
                                               std::to_string(level) + " instead of " +
                                               std::to_string(r.expected));
            device_.destroyBuffer(r.buffer);
        }
        reads_.clear();
        gWatch.submissions.clear();
    }

    // From now on the GPU seems not to go past what it has completed.
    void holdGpu() {
        fx_.check(device_.waitIdle().isOk(), "waitIdle");
        gWatch.held.clear();
        gWatch.submissions.clear();
        gWatch.waits.clear();
        // The Graphics timeline is the one of the next submission.
        submit(recordRead(*gWatch.slots.begin(), 0u));
        fx_.check(device_.waitIdle().isOk(), "waitIdle");
        const Submission& s = gWatch.submissions.back();
        gWatch.held[s.timeline] = s.value;
        device_.destroyBuffer(reads_.back().buffer);
        reads_.pop_back();
        gWatch.waits.clear();
        gWatch.hold = true;
    }

    void direct();
    void whileRecording();
    void hostMips();

  private:
    struct Read {
        rhi::BufferHandle buffer{};
        u32 expected = 0u;
    };
    test::RenderFixture& fx_;
    rhi::Device& device_;
    rhi::PipelineHandle pipeline_{};
    std::vector<Read> reads_;
};

// Two slots rewritten in turn, a submission reading both after each write, none completing.
void SlotTest::direct() {
    constexpr u32 kChanges = 8u;
    std::vector<rhi::TextureHandle> textures;
    for (u32 i = 0u; i < kChanges + 2u; ++i) {
        textures.push_back(texture(10u + i));
    }
    u32 slots[2] = {device_.reserveSampledTextureSlot().value(),
                    device_.reserveSampledTextureSlot().value()};
    gWatch.slots = {slots[0], slots[1]};
    u32 level[2] = {10u, 11u};
    for (u32 i = 0u; i < 2u; ++i) {
        fx_.check(device_.writeSampledTextureSlot(slots[i], textures[i]).isOk(), "first write");
        submit(recordRead(slots[i], level[i]));
    }
    holdGpu();
    gWatch.badWrites = 0u;
    usize waitedAt = 0u;
    u32 later = 0u; // a slot reserved while there are several sets
    for (u32 c = 0u; c < kChanges; ++c) {
        submit(recordRead(slots[0], level[0]));
        submit(recordRead(slots[1], level[1]));
        const usize waits = gWatch.waits.size();
        fx_.check(device_.writeSampledTextureSlot(slots[c % 2u], textures[2u + c]).isOk(),
                  "writeSampledTextureSlot");
        level[c % 2u] = 12u + c;
        if (waitedAt == 0u && gWatch.waits.size() > waits) {
            waitedAt = c + 1u;
            // For the oldest use of a set only, not for all that is submitted
            fx_.check(gWatch.waits.back() < device_.queueTimelineValue(rhi::QueueType::Graphics),
                      "the wait is for every submission");
        }
        if (c == 1u) {
            later = device_.reserveSampledTextureSlot().value();
            fx_.check(device_.writeSampledTextureSlot(later, textures[0]).isOk(), "later slot");
        }
        if (c >= 1u) {
            submit(recordRead(later, 10u));
        }
    }
    std::printf("[BindlessSlot] %u changes in flight: %u descriptor writes, %u to a set in use, "
                "first wait at change %zu\n",
                kChanges, gWatch.writes, gWatch.badWrites, waitedAt);
    fx_.check(gWatch.badWrites == 0u, "a descriptor in use by the GPU was written");
    // Three submissions in flight never wait (three frames in flight)
    fx_.check(waitedAt == 0u || waitedAt > 3u, "a change waited for the GPU too early");
    verify("direct");
    for (const u32 slot : {slots[0], slots[1], later}) {
        device_.releaseSampledTextureSlot(slot);
    }
    for (const rhi::TextureHandle t : textures) {
        device_.destroyTexture(t);
    }
}

// A command list being recorded reads what the slot has when it is submitted: the previous
// texture may be retired as soon as the slot is written.
void SlotTest::whileRecording() {
    const rhi::TextureHandle before = texture(100u);
    const rhi::TextureHandle after = texture(101u);
    const u32 slot = device_.reserveSampledTextureSlot().value();
    gWatch.slots = {slot};
    fx_.check(device_.writeSampledTextureSlot(slot, before).isOk(), "first write");
    holdGpu();
    gWatch.badWrites = 0u;
    submit(recordRead(slot, 100u));
    auto recorded = recordRead(slot, 101u);
    fx_.check(device_.writeSampledTextureSlot(slot, after).isOk(), "writeSampledTextureSlot");
    device_.retireTexture(before);
    submit(std::move(recorded));
    // Recorded, then thrown away: its set is free again
    recordRead(slot, 101u).reset();
    device_.destroyBuffer(reads_.back().buffer);
    reads_.pop_back();
    fx_.check(gWatch.badWrites == 0u, "a descriptor in use by the GPU was written (recording)");
    verify("while recording");
    device_.releaseSampledTextureSlot(slot);
    device_.destroyTexture(after);
}

// The mips a host loads: installed by a poll while the frames before read the slot.
void SlotTest::hostMips() {
    scene::TextureManager textures(device_);
    fx_.check(textures.initialize().isOk(), "TextureManager");
    scene::HostMipTextureDesc desc{};
    desc.width = kSize * 2u;
    desc.height = kSize * 2u;
    desc.mipLevels = 4u;
    desc.firstMip = 1u;
    const std::vector<u8> tail = image(50u);
    desc.mips = {tail, {tail.data(), 16u}, {tail.data(), 4u}};
    const auto handle = textures.createTextureTail(desc).takeValue();
    fx_.check(device_.waitIdle().isOk() && textures.isTextureReady(handle), "tail");
    const u32 slot = textures.bindlessIndex(handle);
    gWatch.slots = {slot};
    holdGpu();
    gWatch.badWrites = 0u;

    std::vector<u8> fine;
    for (u32 i = 0u; i < 4u; ++i) {
        const std::vector<u8> quarter = image(60u);
        fine.insert(fine.end(), quarter.begin(), quarter.end());
    }
    const std::span<const u8> mips[1] = {fine};
    fx_.check(textures.addFinerMips(handle, 0u, mips).isOk(), "addFinerMips");
    const u64 uploaded = device_.queueTimelineValue(rhi::QueueType::Graphics);
    submit(recordRead(slot, 50u));
    // The upload completed, the frame after it did not
    fx_.check(device_.waitTimeline(rhi::QueueType::Graphics, uploaded).isOk(), "upload");
    gWatch.waits.clear();
    fx_.check(textures.pollTextureUploads() == 1u, "the finer mips are not installed");
    fx_.check(gWatch.waits.empty(), "installing the mips waited for the GPU");
    fx_.check(gWatch.badWrites == 0u, "a descriptor in use by the GPU was written (host mips)");
    fx_.check(textures.bindlessIndex(handle) == slot, "the bindless index changed");
    submit(recordRead(slot, 60u));
    verify("host mips");
    textures.shutdown();
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("BindlessSlot", 64u, 64u);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    watchVulkan();
    {
        SlotTest t(fx);
        t.direct();
        t.whileRecording();
        t.hostMips();
    }
    gWatch.hold = false;
    return fx.finish();
}
