#include "OrderedUpload.h"

#include <string>

namespace cyveyl::scene::detail {

OrderedUpload::~OrderedUpload() {
    // Never submitted (an error on the way): nothing of it reached the GPU.
    for (const rhi::BufferHandle b : buffers_) {
        device_.destroyBuffer(b);
    }
}

Status OrderedUpload::begin() {
    auto cmdRes = device_.beginCommandList(rhi::QueueType::Graphics);
    if (!cmdRes) {
        return cmdRes.status();
    }
    cmd_ = std::move(cmdRes.value());
    // After every graphics command submitted before this list (reads of the frames in flight,
    // earlier uploads), before any copy of this one.
    rhi::BarrierBatch batch{};
    batch.memoryBarriers.push_back(rhi::MemoryBarrierDesc{
        rhi::PipelineStage::AllCommands, rhi::AccessFlags::MemoryWrite,
        rhi::PipelineStage::Transfer,
        rhi::AccessFlags::TransferRead | rhi::AccessFlags::TransferWrite});
    cmd_->pipelineBarrier(batch);
    return Status::ok();
}

Result<rhi::BufferHandle> OrderedUpload::createStaging(u64 sizeBytes, std::string_view name) {
    rhi::BufferDesc desc{};
    desc.size = sizeBytes > 0ull ? sizeBytes : 16ull;
    desc.usage = rhi::BufferUsage::TransferSrc;
    desc.memory = rhi::MemoryUsage::CpuToGpu;
    desc.registerBindless = false;
    desc.debugName = std::string(name);
    auto res = device_.createBuffer(desc);
    if (res) {
        buffers_.push_back(res.value());
    }
    return res;
}

Result<rhi::BufferHandle> OrderedUpload::createScratch(u64 sizeBytes, std::string_view name) {
    rhi::BufferDesc desc{};
    desc.size = sizeBytes > 0ull ? sizeBytes : 16ull;
    desc.usage = rhi::BufferUsage::TransferSrc | rhi::BufferUsage::TransferDst;
    desc.memory = rhi::MemoryUsage::GpuOnly;
    desc.registerBindless = false;
    desc.debugName = std::string(name);
    auto res = device_.createBuffer(desc);
    if (res) {
        buffers_.push_back(res.value());
    }
    return res;
}

Result<u64> OrderedUpload::submit() {
    // The frames submitted after this list read what it wrote.
    rhi::BarrierBatch batch{};
    batch.memoryBarriers.push_back(rhi::MemoryBarrierDesc{
        rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
        rhi::PipelineStage::AllCommands,
        rhi::AccessFlags::MemoryRead | rhi::AccessFlags::MemoryWrite});
    cmd_->pipelineBarrier(batch);

    rhi::SubmitInfo info{};
    if (device_.capabilities().hasDedicatedComputeQueue) {
        const u64 compute = device_.queueTimelineValue(rhi::QueueType::AsyncCompute);
        if (compute > 0ull) {
            info.waits.push_back(rhi::TimelineWait{rhi::QueueType::AsyncCompute, compute,
                                                   rhi::PipelineStage::AllCommands});
        }
    }
    auto res = device_.submit(std::move(cmd_), info);
    if (!res) {
        return res;
    }
    for (const rhi::BufferHandle b : buffers_) {
        device_.retireBuffer(b);
    }
    buffers_.clear();
    return res;
}

void copyTextureMipThroughBuffer(rhi::CommandList& cmd, rhi::TextureHandle src, u32 srcMip,
                                 rhi::TextureHandle dst, u32 dstMip, rhi::BufferHandle scratch,
                                 u32 width, u32 height) {
    rhi::BufferTextureCopyRegion region{};
    region.textureExtent = {width, height, 1u};
    region.mipLevel = srcMip;
    cmd.copyTextureToBuffer(src, rhi::TextureLayout::TransferSrc, scratch, region);
    rhi::BarrierBatch batch{};
    batch.bufferBarriers.push_back(rhi::BufferBarrierDesc{
        scratch, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
        rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead});
    cmd.pipelineBarrier(batch);
    region.mipLevel = dstMip;
    cmd.copyBufferToTexture(scratch, dst, rhi::TextureLayout::TransferDst, region);
    // The next mip reuses the scratch buffer.
    batch.bufferBarriers.front() = rhi::BufferBarrierDesc{
        scratch, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead,
        rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite};
    cmd.pipelineBarrier(batch);
}

rhi::TextureBarrierDesc wholeTextureBarrier(rhi::TextureHandle texture, u32 mipCount,
                                            rhi::TextureLayout oldLayout,
                                            rhi::TextureLayout newLayout) {
    rhi::TextureBarrierDesc b{};
    b.texture = texture;
    const bool toTransfer = newLayout == rhi::TextureLayout::TransferDst ||
                            newLayout == rhi::TextureLayout::TransferSrc;
    if (toTransfer) {
        b.srcStage = rhi::PipelineStage::AllCommands;
        b.srcAccess = rhi::AccessFlags::None;
        b.dstStage = rhi::PipelineStage::Transfer;
        b.dstAccess = newLayout == rhi::TextureLayout::TransferDst
                          ? rhi::AccessFlags::TransferWrite
                          : rhi::AccessFlags::TransferRead;
    } else {
        b.srcStage = rhi::PipelineStage::Transfer;
        b.srcAccess = rhi::AccessFlags::TransferWrite;
        b.dstStage = rhi::PipelineStage::AllCommands;
        b.dstAccess = rhi::AccessFlags::ShaderRead;
    }
    b.oldLayout = oldLayout;
    b.newLayout = newLayout;
    b.baseMipLevel = 0u;
    b.mipLevelCount = mipCount;
    return b;
}

} // namespace cyveyl::scene::detail
