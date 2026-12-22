// Error paths of the Vulkan RHI that used to crash, block or corrupt silently:
//  - a command recorded with an invalid handle (asserts only, so a null dereference in Release);
//  - a full bindless heap (the object was created with an invalid index);
//  - resolveTimestampQueries(): u32 overflow of its range check, and a wait without end on a
//    query that was never written;
//  - waitTimeline(): a timeout reported as an internal error;
//  - createAliasedTexture(): u64 overflow of its range check.
#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] RhiErrorPathsRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

using namespace cyveyl;

// 0 = device created, 1 = failure, kSkipExitCode = no mandatory validation layer.
int createDevice(const rhi::BindlessHeapConfig& bindless, std::unique_ptr<rhi::Device>& out) {
    rhi::DeviceDesc desc{};
    desc.applicationName = "CyveylRhiErrorPathsRegression";
    desc.headless = true;
    desc.preferDiscreteGpu = true;
    desc.bindlessConfig = bindless;
    cyveyl::test::applyValidationPolicy(desc);
    auto res = rhi::createVulkanDevice(desc);
    if (cyveyl::test::isMissingMandatoryValidation(res)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!res) {
        std::fprintf(stderr, "[FAIL] createVulkanDevice failed: %s (%s)\n",
                     statusCodeName(res.code()), res.status().message.c_str());
        return 1;
    }
    out = res.takeValue();
    return 0;
}

void checkNoValidationMessage(rhi::Device& device, const char* what) {
    CYVEYL_CHECK(device.waitIdle().isOk());
    std::printf("[INFO] %s: validation errors=%llu warnings=%llu\n", what,
                static_cast<unsigned long long>(device.validationErrorCount()),
                static_cast<unsigned long long>(device.validationWarningCount()));
    CYVEYL_CHECK(device.validationErrorCount() == 0ull);
    CYVEYL_CHECK(device.validationWarningCount() == 0ull);
}

// 1. Invalid handles in a command list: nothing is recorded for them, submit() says so, and the
//    device keeps working.
void testInvalidHandlesInCommandList(rhi::Device& device) {
    rhi::BufferDesc bufDesc{};
    bufDesc.size = 256ull;
    bufDesc.usage = rhi::BufferUsage::TransferSrc | rhi::BufferUsage::TransferDst;
    bufDesc.memory = rhi::MemoryUsage::GpuOnly;
    bufDesc.registerBindless = false;
    bufDesc.debugName = "Cyveyl.ErrorPaths.Live";
    auto liveRes = device.createBuffer(bufDesc);
    auto staleRes = device.createBuffer(bufDesc);
    CYVEYL_CHECK(liveRes.hasValue() && staleRes.hasValue());
    if (!liveRes || !staleRes) {
        return;
    }
    const rhi::BufferHandle live = liveRes.value();
    const rhi::BufferHandle stale = staleRes.value();
    device.destroyBuffer(stale);

    // Each command has at least one handle that names nothing: its list is refused by submit().
    using Record = void (*)(rhi::CommandList&, rhi::BufferHandle live, rhi::BufferHandle stale);
    const Record records[] = {
        [](rhi::CommandList& c, rhi::BufferHandle l, rhi::BufferHandle s) {
            c.copyBuffer(s, l, 16ull);
        },
        [](rhi::CommandList& c, rhi::BufferHandle l, rhi::BufferHandle) {
            c.copyBuffer(l, rhi::BufferHandle{}, 16ull);
        },
        [](rhi::CommandList& c, rhi::BufferHandle, rhi::BufferHandle s) {
            c.fillBuffer(s, 0ull, 16ull, 0u);
        },
        [](rhi::CommandList& c, rhi::BufferHandle, rhi::BufferHandle) {
            c.bindComputePipeline(rhi::PipelineHandle{});
        },
        [](rhi::CommandList& c, rhi::BufferHandle, rhi::BufferHandle) {
            c.bindGraphicsPipeline(rhi::PipelineHandle{});
        },
        [](rhi::CommandList& c, rhi::BufferHandle, rhi::BufferHandle s) {
            c.dispatchIndirect(s);
        },
        [](rhi::CommandList& c, rhi::BufferHandle, rhi::BufferHandle s) {
            c.bindIndexBuffer(s);
        },
        [](rhi::CommandList& c, rhi::BufferHandle, rhi::BufferHandle) {
            c.resetQueryPool(rhi::QueryPoolHandle{}, 0u, 1u);
        },
        [](rhi::CommandList& c, rhi::BufferHandle, rhi::BufferHandle) {
            c.writeTimestamp(rhi::QueryPoolHandle{}, rhi::PipelineStage::TopOfPipe, 0u);
        },
        [](rhi::CommandList& c, rhi::BufferHandle l, rhi::BufferHandle) {
            rhi::BufferTextureCopyRegion region{};
            region.textureExtent = {1u, 1u, 1u};
            c.copyBufferToTexture(l, rhi::TextureHandle{}, rhi::TextureLayout::TransferDst,
                                  region);
        },
        [](rhi::CommandList& c, rhi::BufferHandle, rhi::BufferHandle) {
            rhi::RenderingAttachment color{};
            color.layout = rhi::TextureLayout::ColorAttachment;
            rhi::RenderingInfo ri{};
            ri.renderArea = {{0, 0}, {4u, 4u}};
            ri.colorAttachments = {color};
            c.beginRendering(ri);
        },
    };
    for (const Record record : records) {
        auto cmdRes = device.beginCommandList(rhi::QueueType::Graphics);
        CYVEYL_CHECK(cmdRes.hasValue());
        if (!cmdRes) {
            continue;
        }
        auto cmd = cmdRes.takeValue();
        record(*cmd, live, stale);
        auto subRes = device.submit(std::move(cmd));
        CYVEYL_CHECK(!subRes.hasValue());
        CYVEYL_CHECK(subRes.code() == StatusCode::NotFound);
    }

    // A barrier on a stale buffer is an error too: dropping it alone would leave the commands
    // after it unsynchronized.
    {
        auto cmdRes = device.beginCommandList(rhi::QueueType::Graphics);
        CYVEYL_CHECK(cmdRes.hasValue());
        if (cmdRes) {
            auto cmd = cmdRes.takeValue();
            rhi::BarrierBatch batch{};
            rhi::BufferBarrierDesc bb{};
            bb.buffer = stale;
            bb.srcStage = rhi::PipelineStage::Transfer;
            bb.srcAccess = rhi::AccessFlags::TransferWrite;
            bb.dstStage = rhi::PipelineStage::Transfer;
            bb.dstAccess = rhi::AccessFlags::TransferRead;
            batch.bufferBarriers.push_back(bb);
            cmd->pipelineBarrier(batch);
            cmd->fillBuffer(live, 0ull, 16ull, 7u); // valid, but after the failure: not recorded
            Status st = device.submitAndWait(std::move(cmd));
            CYVEYL_CHECK(st.code == StatusCode::NotFound);
        }
    }

    // The command buffers of the failed lists were recycled: a valid list still runs.
    {
        auto cmdRes = device.beginCommandList(rhi::QueueType::Graphics);
        CYVEYL_CHECK(cmdRes.hasValue());
        if (cmdRes) {
            auto cmd = cmdRes.takeValue();
            cmd->fillBuffer(live, 0ull, bufDesc.size, 0x01020304u);
            CYVEYL_CHECK(device.submitAndWait(std::move(cmd)).isOk());
        }
    }
    device.destroyBuffer(live);
}

// 2. Timestamp queries: range check without u32 overflow, and no wait for a query without result.
void testTimestampQueries(rhi::Device& device) {
    auto poolRes = device.createTimestampQueryPool(4u);
    CYVEYL_CHECK(poolRes.hasValue());
    if (!poolRes) {
        return;
    }
    const rhi::QueryPoolHandle pool = poolRes.value();

    // 0xFFFFFFFF + 2 wraps to 1, which the old check accepted.
    CYVEYL_CHECK(device.resolveTimestampQueries(pool, 0xFFFFFFFFu, 2u).code() ==
                 StatusCode::OutOfBounds);
    CYVEYL_CHECK(device.resolveTimestampQueries(pool, 3u, 2u).code() == StatusCode::OutOfBounds);
    CYVEYL_CHECK(device.resolveTimestampQueries(pool, 4u, 1u).code() == StatusCode::OutOfBounds);

    // Query 0 is written, queries 1..3 are only reset: they have no result and never will.
    auto cmdRes = device.beginCommandList(rhi::QueueType::Graphics);
    CYVEYL_CHECK(cmdRes.hasValue());
    if (cmdRes) {
        auto cmd = cmdRes.takeValue();
        cmd->resetQueryPool(pool, 0u, 4u);
        cmd->writeTimestamp(pool, rhi::PipelineStage::BottomOfPipe, 0u);
        CYVEYL_CHECK(device.submitAndWait(std::move(cmd)).isOk());
        auto res = device.resolveTimestampQueries(pool, 0u, 4u); // returned at once
        CYVEYL_CHECK(res.hasValue());
        if (res) {
            CYVEYL_CHECK(res.value().size() == 4u);
            if (res.value().size() == 4u) {
                CYVEYL_CHECK(res.value()[0] != rhi::kUnavailableTimestamp);
                CYVEYL_CHECK(res.value()[1] == rhi::kUnavailableTimestamp);
                CYVEYL_CHECK(res.value()[2] == rhi::kUnavailableTimestamp);
                CYVEYL_CHECK(res.value()[3] == rhi::kUnavailableTimestamp);
            }
        }
    }
    device.destroyQueryPool(pool);

    // GpuProfiler: a pass recorded into a command list that is never submitted (a frame that
    // failed) is left out of resolve(), which does not wait for it.
    graph::GpuProfiler profiler;
    CYVEYL_CHECK(profiler.initialize(device, 8u).isOk());
    profiler.beginFrameDeferredReset();
    const u32 submittedScope = profiler.reserveScope("Submitted", rhi::QueueType::Graphics);
    const u32 droppedScope = profiler.reserveScope("NeverSubmitted", rhi::QueueType::Graphics);
    auto cmdARes = device.beginCommandList(rhi::QueueType::Graphics);
    auto cmdBRes = device.beginCommandList(rhi::QueueType::Graphics);
    CYVEYL_CHECK(cmdARes.hasValue() && cmdBRes.hasValue());
    if (cmdARes && cmdBRes) {
        auto cmdA = cmdARes.takeValue();
        auto cmdB = cmdBRes.takeValue();
        profiler.recordReset(*cmdA);
        profiler.beginReservedScope(*cmdA, submittedScope, "Submitted");
        profiler.endReservedScope(*cmdA, submittedScope);
        profiler.beginReservedScope(*cmdB, droppedScope, "NeverSubmitted");
        profiler.endReservedScope(*cmdB, droppedScope);
        CYVEYL_CHECK(device.submitAndWait(std::move(cmdA)).isOk());
        cmdB.reset(); // dropped without being submitted
        auto timings = profiler.resolve();
        CYVEYL_CHECK(timings.hasValue());
        if (timings) {
            CYVEYL_CHECK(timings.value().size() == 1u);
            if (timings.value().size() == 1u) {
                CYVEYL_CHECK(timings.value()[0].name == "Submitted");
            }
        }
    }
    profiler.shutdown();
}

// 3. waitTimeline(): a bounded wait that ends first is StatusCode::Timeout, not an internal error.
void testWaitTimelineTimeout(rhi::Device& device) {
    rhi::BufferDesc bufDesc{};
    bufDesc.size = 64ull * 1024ull * 1024ull;
    bufDesc.usage = rhi::BufferUsage::TransferSrc | rhi::BufferUsage::TransferDst;
    bufDesc.memory = rhi::MemoryUsage::GpuOnly;
    bufDesc.registerBindless = false;
    bufDesc.debugName = "Cyveyl.ErrorPaths.TimelineA";
    auto aRes = device.createBuffer(bufDesc);
    bufDesc.debugName = "Cyveyl.ErrorPaths.TimelineB";
    auto bRes = device.createBuffer(bufDesc);
    CYVEYL_CHECK(aRes.hasValue() && bRes.hasValue());
    if (!aRes || !bRes) {
        return;
    }

    // Copies of 64 MiB take the GPU far longer than the zero-length wait that follows the submit.
    // The work doubles on the (theoretical) attempt where it completed first.
    bool sawTimeout = false;
    for (u32 attempt = 0u; attempt < 3u && !sawTimeout; ++attempt) {
        auto cmdRes = device.beginCommandList(rhi::QueueType::Graphics);
        CYVEYL_CHECK(cmdRes.hasValue());
        if (!cmdRes) {
            break;
        }
        auto cmd = cmdRes.takeValue();
        cmd->fillBuffer(aRes.value(), 0ull, bufDesc.size, 0x5A5A5A5Au);
        const u32 copies = 8u << attempt;
        for (u32 i = 0u; i < copies; ++i) {
            const bool forward = (i % 2u) == 0u;
            rhi::BarrierBatch batch{};
            rhi::MemoryBarrierDesc mb{};
            mb.srcStage = rhi::PipelineStage::Transfer;
            mb.srcAccess = rhi::AccessFlags::TransferWrite;
            mb.dstStage = rhi::PipelineStage::Transfer;
            mb.dstAccess = rhi::AccessFlags::TransferRead | rhi::AccessFlags::TransferWrite;
            batch.memoryBarriers.push_back(mb);
            cmd->pipelineBarrier(batch);
            cmd->copyBuffer(forward ? aRes.value() : bRes.value(),
                            forward ? bRes.value() : aRes.value(), bufDesc.size);
        }
        auto subRes = device.submit(std::move(cmd));
        CYVEYL_CHECK(subRes.hasValue());
        if (!subRes) {
            break;
        }
        const Status bounded = device.waitTimeline(rhi::QueueType::Graphics, subRes.value(), 0ull);
        CYVEYL_CHECK(bounded.isOk() || bounded.code == StatusCode::Timeout);
        sawTimeout = (bounded.code == StatusCode::Timeout);
        // The timeout left the device and the submission as they were.
        CYVEYL_CHECK(!device.isDeviceLost());
        CYVEYL_CHECK(device.waitTimeline(rhi::QueueType::Graphics, subRes.value()).isOk());
    }
    CYVEYL_CHECK(sawTimeout);
    device.destroyBuffer(aRes.value());
    device.destroyBuffer(bRes.value());
}

// 4. createAliasedTexture(): offsetBytes + size must not wrap around 2^64.
void testAliasedTextureBounds(rhi::Device& device) {
    rhi::TextureDesc texDesc{};
    texDesc.extent = {64u, 64u, 1u};
    texDesc.format = rhi::Format::RGBA8_UNORM;
    texDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::ColorAttachment;
    texDesc.debugName = "Cyveyl.ErrorPaths.Aliased";
    auto reqRes = device.queryTextureMemoryRequirements(texDesc);
    CYVEYL_CHECK(reqRes.hasValue());
    if (!reqRes) {
        return;
    }
    const rhi::MemoryRequirements req = reqRes.value();
    rhi::TransientMemoryBlockDesc blockDesc{};
    blockDesc.size = req.size * 2ull;
    blockDesc.alignment = req.alignment;
    blockDesc.memoryTypeBits = req.memoryTypeBits;
    blockDesc.debugName = "Cyveyl.ErrorPaths.Block";
    auto blockRes = device.allocateTransientMemoryBlock(blockDesc);
    CYVEYL_CHECK(blockRes.hasValue());
    if (!blockRes) {
        return;
    }

    auto okRes = device.createAliasedTexture(texDesc, blockRes.value(), 0ull);
    CYVEYL_CHECK(okRes.hasValue());
    if (okRes) {
        device.destroyTexture(okRes.value());
    }
    CYVEYL_CHECK(device.createAliasedTexture(texDesc, blockRes.value(), req.size * 2ull).code() ==
                 StatusCode::OutOfBounds);
    // Aligned, and offset + size wraps to a small value that the old check accepted.
    const u64 wrappingOffset = 0ull - req.alignment;
    CYVEYL_CHECK(device.createAliasedTexture(texDesc, blockRes.value(), wrappingOffset).code() ==
                 StatusCode::OutOfBounds);
    CYVEYL_CHECK(device.waitIdle().isOk());
    device.freeTransientMemoryBlock(blockRes.value());
}

// 5. A full bindless heap is an error of the creation, not an object with an invalid index.
void testBindlessExhaustion(rhi::Device& device, const rhi::BindlessHeapConfig& config) {
    // Samplers.
    {
        std::vector<rhi::SamplerHandle> made;
        StatusCode failure = StatusCode::Ok;
        for (u32 i = 0u; i < config.maxSamplers + 4u; ++i) {
            rhi::SamplerDesc desc{};
            desc.debugName = "Cyveyl.ErrorPaths.Sampler";
            auto res = device.createSampler(desc);
            if (!res) {
                failure = res.code();
                break;
            }
            CYVEYL_CHECK(device.getSamplerBindlessIndex(res.value()) != kInvalidBindlessIndex);
            made.push_back(res.value());
        }
        CYVEYL_CHECK(failure == StatusCode::OutOfBounds);
        CYVEYL_CHECK(!made.empty() && made.size() <= config.maxSamplers);
        // The failed creation kept nothing: one slot given back is one sampler more.
        if (!made.empty()) {
            device.destroySampler(made.back());
            made.pop_back();
            CYVEYL_CHECK(device.waitIdle().isOk());
            rhi::SamplerDesc desc{};
            auto res = device.createSampler(desc);
            CYVEYL_CHECK(res.hasValue());
            if (res) {
                CYVEYL_CHECK(device.getSamplerBindlessIndex(res.value()) != kInvalidBindlessIndex);
                made.push_back(res.value());
            }
        }
        for (const auto h : made) {
            device.destroySampler(h);
        }
    }

    // Storage buffers.
    {
        std::vector<rhi::BufferHandle> made;
        StatusCode failure = StatusCode::Ok;
        for (u32 i = 0u; i < config.maxStorageBuffers + 4u; ++i) {
            rhi::BufferDesc desc{};
            desc.size = 256ull;
            desc.usage = rhi::BufferUsage::Storage;
            desc.memory = rhi::MemoryUsage::GpuOnly;
            desc.debugName = "Cyveyl.ErrorPaths.StorageBuffer";
            auto res = device.createBuffer(desc);
            if (!res) {
                failure = res.code();
                break;
            }
            auto info = device.bufferInfo(res.value());
            CYVEYL_CHECK(info.hasValue() && info.value().bindlessIndex != kInvalidBindlessIndex);
            made.push_back(res.value());
        }
        CYVEYL_CHECK(failure == StatusCode::OutOfBounds);
        CYVEYL_CHECK(!made.empty() && made.size() <= config.maxStorageBuffers);
        for (const auto h : made) {
            device.destroyBuffer(h);
        }
    }

    // Sampled textures.
    {
        std::vector<rhi::TextureHandle> made;
        StatusCode failure = StatusCode::Ok;
        for (u32 i = 0u; i < config.maxSampledTextures + 4u; ++i) {
            rhi::TextureDesc desc{};
            desc.extent = {4u, 4u, 1u};
            desc.format = rhi::Format::RGBA8_UNORM;
            desc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
            desc.debugName = "Cyveyl.ErrorPaths.SampledTexture";
            auto res = device.createTexture(desc);
            if (!res) {
                failure = res.code();
                break;
            }
            auto info = device.textureInfo(res.value());
            CYVEYL_CHECK(info.hasValue() &&
                         info.value().bindlessSampledIndex != kInvalidBindlessIndex);
            made.push_back(res.value());
        }
        CYVEYL_CHECK(failure == StatusCode::OutOfBounds);
        CYVEYL_CHECK(!made.empty() && made.size() <= config.maxSampledTextures);
        for (const auto h : made) {
            device.destroyTexture(h);
        }
    }
}

// 6. RHI B13: a texture beyond what the GPU can do is refused, by Cyveyl and not by the layer.
void testTextureLimits(rhi::Device& device) {
    rhi::TextureDesc base{};
    base.extent = {16u, 16u, 1u};
    base.format = rhi::Format::RGBA8_UNORM;
    base.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
    base.registerBindless = false;
    base.debugName = "Cyveyl.ErrorPaths.Limits";
    struct Case {
        const char* name;
        rhi::TextureDesc desc;
    };
    std::vector<Case> cases;
    const auto add = [&](const char* name, auto&& change) {
        cases.push_back({name, base});
        change(cases.back().desc);
    };
    add("too wide", [](rhi::TextureDesc& d) { d.extent.width = 1u << 20u; });
    add("too high", [](rhi::TextureDesc& d) { d.extent.height = 1u << 20u; });
    add("too many mips", [](rhi::TextureDesc& d) { d.mipLevels = 6u; }); // 16: five
    add("too many layers", [](rhi::TextureDesc& d) { d.arrayLayers = 1u << 20u; });
    add("too deep", [](rhi::TextureDesc& d) {
        d.dimension = rhi::TextureDimension::Tex3D;
        d.extent.depth = 1u << 20u;
    });
    add("a volume with layers", [](rhi::TextureDesc& d) {
        d.dimension = rhi::TextureDimension::Tex3D;
        d.arrayLayers = 2u;
    });
    add("a cube of four faces", [](rhi::TextureDesc& d) {
        d.dimension = rhi::TextureDimension::TexCube;
        d.arrayLayers = 4u;
    });
    add("a cube that is not square", [](rhi::TextureDesc& d) {
        d.dimension = rhi::TextureDimension::TexCube;
        d.arrayLayers = 6u;
        d.extent.width = 32u;
    });
    add("a sample count of 3", [](rhi::TextureDesc& d) {
        d.sampleCount = 3u;
        d.usage = rhi::TextureUsage::ColorAttachment;
    });
    add("more samples than the GPU", [](rhi::TextureDesc& d) {
        d.sampleCount = 64u;
        d.usage = rhi::TextureUsage::ColorAttachment;
    });
    add("samples and mips", [](rhi::TextureDesc& d) {
        d.sampleCount = 4u;
        d.mipLevels = 2u;
        d.usage = rhi::TextureUsage::ColorAttachment;
    });
    const u64 before = device.validationErrorCount();
    for (const Case& c : cases) {
        const auto texture = device.createTexture(c.desc);
        const u64 errors = device.validationErrorCount();
        if (texture.hasValue() || errors != before) {
            std::printf("[INFO] texture %s: %s, %llu validation errors\n", c.name,
                        texture.hasValue() ? "created" : "refused",
                        static_cast<unsigned long long>(errors - before));
        }
        CYVEYL_CHECK(!texture.hasValue());
        CYVEYL_CHECK(!device.queryTextureMemoryRequirements(c.desc).hasValue());
        if (texture.hasValue()) {
            device.destroyTexture(texture.value());
        }
    }
    CYVEYL_CHECK(device.validationErrorCount() == before);

    // At the limits: the full chain, a volume and its mips, a cube array
    std::vector<rhi::TextureDesc> good(3u, base);
    good[0].mipLevels = 5u;
    good[1].dimension = rhi::TextureDimension::Tex3D;
    good[1].extent = {4u, 4u, 16u};
    good[1].mipLevels = 5u;
    good[2].dimension = rhi::TextureDimension::TexCube;
    good[2].arrayLayers = 6u;
    good[2].mipLevels = 5u;
    for (const rhi::TextureDesc& d : good) {
        const auto texture = device.createTexture(d);
        CYVEYL_CHECK(texture.hasValue());
        if (texture) {
            device.destroyTexture(texture.value());
        }
    }

    // Through TextureManager: more mips than the image has
    scene::TextureManager textures(device);
    CYVEYL_CHECK(textures.initialize().isOk());
    scene::Ktx2ImageData img{};
    img.format = rhi::Format::RGBA8_UNORM;
    img.width = img.height = 2u;
    img.mips = {std::vector<u8>(16u), std::vector<u8>(4u), std::vector<u8>(4u)};
    img.mipLevels = 3u;
    CYVEYL_CHECK(textures.createTextureFromMips(img, true, "TooManyMips").code() ==
                 StatusCode::InvalidArgument);
    img.mips.pop_back();
    img.mipLevels = 2u;
    CYVEYL_CHECK(textures.createTextureFromMips(img, false, "FullChain").hasValue());
    CYVEYL_CHECK(device.waitIdle().isOk());
    textures.shutdown();
}

} // namespace

int main() {
    {
        std::unique_ptr<rhi::Device> device;
        if (const int rc = createDevice(rhi::BindlessHeapConfig{}, device); rc != 0) {
            return rc;
        }
        std::printf("[INFO] GPU: %s\n", device->capabilities().deviceName.c_str());
        testInvalidHandlesInCommandList(*device);
        testTimestampQueries(*device);
        testWaitTimelineTimeout(*device);
        testAliasedTextureBounds(*device);
        testTextureLimits(*device);
        checkNoValidationMessage(*device, "default heap");
    }
    {
        // A heap small enough to be filled by a handful of objects.
        rhi::BindlessHeapConfig small{};
        small.maxStorageBuffers = 24u;
        small.maxSampledTextures = 24u;
        small.maxStorageTextures = 24u;
        small.maxSamplers = 12u;
        std::unique_ptr<rhi::Device> device;
        if (const int rc = createDevice(small, device); rc != 0) {
            return rc;
        }
        testBindlessExhaustion(*device, small);
        checkNoValidationMessage(*device, "small heap");
    }

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl RhiErrorPathsRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl RhiErrorPathsRegression PASSED\n");
    return 0;
}
