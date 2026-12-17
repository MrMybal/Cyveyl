#include "cyveyl/scene/VirtualTextures.h"

#include "OrderedUpload.h"
#include "debug/Trace.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace cyveyl::scene {

namespace {

// What the shaders read (shaders/cyveyl/material/VirtualTexture.slang): the record of a virtual
// texture, in a bindless storage buffer.
struct alignas(16) GpuVirtualTextureRecord {
    svt::GpuSvtTextureDesc desc{};
    u32 cacheTextureIndex = 0u;
    u32 tailTextureIndex = 0u;
    u32 cacheSamplerIndex = 0u;
    u32 tailSamplerIndex = 0u;
    u32 feedbackSlot = 0u;
    u32 flags = 0u; // bit 0: repeat
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    std::array<svt::GpuSvtMipInfo, svt::kMaxMips> mipInfos{};
};
static_assert(sizeof(GpuVirtualTextureRecord) == 352u);
static_assert(offsetof(GpuVirtualTextureRecord, cacheTextureIndex) == 64u);
static_assert(offsetof(GpuVirtualTextureRecord, mipInfos) == 96u);
constexpr u64 kRecordEntriesOffset = sizeof(GpuVirtualTextureRecord);
constexpr u32 kRecordFlagRepeat = 1u;

constexpr u64 alignUp16(u64 v) noexcept {
    return (v + 15ull) & ~15ull;
}

u64 mipBytes(rhi::Format format, u32 w, u32 h) noexcept {
    return rhi::computeTextureMipBytes(format, std::max(1u, w), std::max(1u, h));
}

Status invalid(const char* what) {
    return Status::error(StatusCode::InvalidArgument, what);
}

Status checkDesc(const rhi::DeviceCapabilities& caps, const VirtualTextureDesc& vt) {
    const svt::GpuSvtTextureDesc& d = vt.desc;
    if (d.virtualWidth == 0u || d.virtualHeight == 0u || d.tileSize == 0u) {
        return invalid("createVirtualTexture: empty texture or tile");
    }
    if (d.mipCount == 0u || d.mipCount > svt::kMaxMips || d.tiledMipCount == 0u ||
        d.tiledMipCount >= d.mipCount) {
        return invalid("createVirtualTexture: 1 to 15 tiled mips and a tail of at least one mip "
                       "(16 mips at most)");
    }
    if (d.borderSize == 0u || d.tilePayloadSize != d.tileSize + 2u * d.borderSize) {
        return invalid("createVirtualTexture: tilePayloadSize is tileSize + 2 * borderSize, with "
                       "a border of at least one texel");
    }
    if (d.physicalTilesX == 0u || d.physicalTilesY == 0u || d.physicalTilesX > 4096u ||
        d.physicalTilesY > 4096u || d.physicalWidth != d.physicalTilesX * d.tilePayloadSize ||
        d.physicalHeight != d.physicalTilesY * d.tilePayloadSize) {
        return invalid("createVirtualTexture: the physical cache is physicalTiles * "
                       "tilePayloadSize texels");
    }
    if (d.tailWidth != std::max(1u, d.virtualWidth >> d.tiledMipCount) ||
        d.tailHeight != std::max(1u, d.virtualHeight >> d.tiledMipCount)) {
        return invalid("createVirtualTexture: the tail starts at mip tiledMipCount");
    }
    if (vt.mipInfos.size() != d.tiledMipCount) {
        return invalid("createVirtualTexture: one GpuSvtMipInfo per tiled mip");
    }
    u32 entries = 0u;
    for (u32 m = 0u; m < d.tiledMipCount; ++m) {
        const svt::GpuSvtMipInfo& mi = vt.mipInfos[m];
        const u32 w = std::max(1u, d.virtualWidth >> m);
        const u32 h = std::max(1u, d.virtualHeight >> m);
        if (mi.tilesX != (w + d.tileSize - 1u) / d.tileSize ||
            mi.tilesY != (h + d.tileSize - 1u) / d.tileSize || mi.entryOffset != entries) {
            return invalid("createVirtualTexture: GpuSvtMipInfo does not match the texture");
        }
        entries += mi.tilesX * mi.tilesY;
    }
    if (d.pageEntryCount != entries ||
        (!vt.pageEntries.empty() && vt.pageEntries.size() != entries)) {
        return invalid("createVirtualTexture: pageEntryCount is the tiles of every tiled mip");
    }
    if (vt.format == rhi::Format::Undefined || rhi::isDepthFormat(vt.format)) {
        return invalid("createVirtualTexture: invalid format");
    }
    if (rhi::isCompressedFormat(vt.format) &&
        d.tilePayloadSize % rhi::formatBlockExtent(vt.format) != 0u) {
        return invalid("createVirtualTexture: the payload side is a multiple of the block side");
    }
    if (rhi::isBcFormat(vt.format) && !caps.hasTextureCompressionBc) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "GPU does not support BCn texture compression");
    }
    if (rhi::isAstcFormat(vt.format) && !caps.hasTextureCompressionAstc) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "GPU does not support ASTC texture compression");
    }
    if (vt.tailMips.size() != d.mipCount - d.tiledMipCount) {
        return invalid("createVirtualTexture: one tail mip per mip from tiledMipCount");
    }
    for (u32 i = 0u; i < static_cast<u32>(vt.tailMips.size()); ++i) {
        if (vt.tailMips[i].size() !=
            mipBytes(vt.format, d.tailWidth >> i, d.tailHeight >> i)) {
            return invalid("createVirtualTexture: a tail mip does not have the bytes of its level");
        }
    }
    return Status::ok();
}

} // namespace

VirtualTextureManager::VirtualTextureManager(rhi::Device& device) : device_(device) {}

VirtualTextureManager::~VirtualTextureManager() {
    shutdown();
}

Status VirtualTextureManager::initialize() {
    shutdown();
    rhi::SamplerDesc sd{};
    sd.minFilter = rhi::FilterMode::Linear;
    sd.magFilter = rhi::FilterMode::Linear;
    sd.mipFilter = rhi::FilterMode::Nearest;
    sd.maxLod = 0.0f;
    sd.debugName = "Cyveyl.VirtualTextureCacheSampler";
    auto cache = device_.createSampler(sd);
    if (!cache) {
        return cache.status();
    }
    cacheSampler_ = cache.value();
    sd.mipFilter = rhi::FilterMode::Linear;
    sd.maxLod = 1000.0f;
    sd.debugName = "Cyveyl.VirtualTextureTailClampSampler";
    auto clamp = device_.createSampler(sd);
    if (!clamp) {
        shutdown();
        return clamp.status();
    }
    tailClampSampler_ = clamp.value();
    sd.addressU = rhi::SamplerAddressMode::Repeat;
    sd.addressV = rhi::SamplerAddressMode::Repeat;
    sd.addressW = rhi::SamplerAddressMode::Repeat;
    sd.debugName = "Cyveyl.VirtualTextureTailRepeatSampler";
    auto repeat = device_.createSampler(sd);
    if (!repeat) {
        shutdown();
        return repeat.status();
    }
    tailRepeatSampler_ = repeat.value();
    return Status::ok();
}

void VirtualTextureManager::shutdown() {
    for (Entry& e : entries_) {
        if (e.alive) {
            release(e);
        }
    }
    entries_.clear();
    freeEntries_.clear();
    feedbackSlotUsed_ = {};
    for (rhi::SamplerHandle* s : {&cacheSampler_, &tailClampSampler_, &tailRepeatSampler_}) {
        if (s->valid()) {
            device_.retireSampler(*s);
            *s = {};
        }
    }
}

void VirtualTextureManager::release(Entry& e) {
    // GPU-safe: frames in flight may still sample them.
    if (e.record.valid()) {
        device_.retireBuffer(e.record);
    }
    if (e.cache.valid()) {
        device_.retireTexture(e.cache);
    }
    if (e.tail.valid()) {
        device_.retireTexture(e.tail);
    }
    if (e.feedbackSlot < kMaxFeedbackSlots) {
        feedbackSlotUsed_[e.feedbackSlot] = false;
    }
    const u32 generation = e.generation;
    e = Entry{};
    e.generation = generation + 1u == 0u ? 1u : generation + 1u;
}

VirtualTextureManager::Entry* VirtualTextureManager::find(VirtualTextureHandle handle) noexcept {
    if (!handle.valid() || handle.index >= entries_.size()) {
        return nullptr;
    }
    Entry& e = entries_[handle.index];
    return e.alive && e.generation == handle.generation ? &e : nullptr;
}

const VirtualTextureManager::Entry* VirtualTextureManager::find(
    VirtualTextureHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= entries_.size()) {
        return nullptr;
    }
    const Entry& e = entries_[handle.index];
    return e.alive && e.generation == handle.generation ? &e : nullptr;
}

bool VirtualTextureManager::isVirtualTextureAlive(VirtualTextureHandle handle) const noexcept {
    return find(handle) != nullptr;
}

Result<VirtualTextureHandle> VirtualTextureManager::createVirtualTexture(
    const VirtualTextureDesc& vt, std::string_view debugName) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VirtualTextureManager.createVirtualTexture");
    if (!cacheSampler_.valid()) {
        return Status::error(StatusCode::GraphInvalidState,
                             "VirtualTextureManager: initialize() first");
    }
    if (Status st = checkDesc(device_.capabilities(), vt); !st.isOk()) {
        return st;
    }
    Entry e{};
    e.desc = vt.desc;
    e.desc.invPhysicalWidth = 1.0f / static_cast<f32>(vt.desc.physicalWidth);
    e.desc.invPhysicalHeight = 1.0f / static_cast<f32>(vt.desc.physicalHeight);
    e.format = vt.format;
    e.debugName = std::string(debugName);
    if (vt.feedback) {
        for (u32 s = 0u; s < kMaxFeedbackSlots; ++s) {
            if (!feedbackSlotUsed_[s]) {
                e.feedbackSlot = s;
                break;
            }
        }
        if (e.feedbackSlot == kNoFeedbackSlot) {
            return Status::error(StatusCode::OutOfBounds,
                                 "createVirtualTexture: the 16 feedback slots are taken (create "
                                 "it with feedback = false)");
        }
    }

    const auto failWith = [&](Status st) {
        // Nothing was submitted: the objects can go at once.
        if (e.record.valid()) {
            device_.destroyBuffer(e.record);
        }
        if (e.cache.valid()) {
            device_.destroyTexture(e.cache);
        }
        if (e.tail.valid()) {
            device_.destroyTexture(e.tail);
        }
        return st;
    };

    const u32 tailMipCount = vt.desc.mipCount - vt.desc.tiledMipCount;
    rhi::TextureDesc td{};
    td.extent = {vt.desc.physicalWidth, vt.desc.physicalHeight, 1u};
    td.mipLevels = 1u;
    td.format = vt.format;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
    td.debugName = e.debugName + ".Cache";
    auto cache = device_.createTexture(td);
    if (!cache) {
        return failWith(cache.status());
    }
    e.cache = cache.value();
    td.extent = {vt.desc.tailWidth, vt.desc.tailHeight, 1u};
    td.mipLevels = tailMipCount;
    td.debugName = e.debugName + ".Tail";
    auto tail = device_.createTexture(td);
    if (!tail) {
        return failWith(tail.status());
    }
    e.tail = tail.value();

    const u64 entriesBytes = static_cast<u64>(vt.desc.pageEntryCount) * sizeof(u32);
    rhi::BufferDesc bd{};
    bd.size = kRecordEntriesOffset + entriesBytes;
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::GpuOnly;
    bd.registerBindless = true;
    bd.debugName = e.debugName + ".PageTable";
    auto record = device_.createBuffer(bd);
    if (!record) {
        return failWith(record.status());
    }
    e.record = record.value();
    auto recordInfo = device_.bufferInfo(e.record);
    auto cacheInfo = device_.textureInfo(e.cache);
    auto tailInfo = device_.textureInfo(e.tail);
    if (!recordInfo || !cacheInfo || !tailInfo ||
        recordInfo.value().bindlessIndex == kInvalidBindlessIndex ||
        recordInfo.value().bindlessIndex >= kMaterialIndexBit ||
        cacheInfo.value().bindlessSampledIndex == kInvalidBindlessIndex ||
        tailInfo.value().bindlessSampledIndex == kInvalidBindlessIndex) {
        return failWith(Status::error(StatusCode::AllocationFailed,
                                      "createVirtualTexture: no bindless slot"));
    }
    e.recordIndex = recordInfo.value().bindlessIndex;

    GpuVirtualTextureRecord rec{};
    rec.desc = e.desc;
    rec.cacheTextureIndex = cacheInfo.value().bindlessSampledIndex;
    rec.tailTextureIndex = tailInfo.value().bindlessSampledIndex;
    rec.cacheSamplerIndex = device_.getSamplerBindlessIndex(cacheSampler_);
    rec.tailSamplerIndex =
        device_.getSamplerBindlessIndex(vt.repeat ? tailRepeatSampler_ : tailClampSampler_);
    rec.feedbackSlot = e.feedbackSlot;
    rec.flags = vt.repeat ? kRecordFlagRepeat : 0u;
    std::copy(vt.mipInfos.begin(), vt.mipInfos.end(), rec.mipInfos.begin());

    detail::OrderedUpload up(device_);
    if (Status st = up.begin(); !st.isOk()) {
        return failWith(st);
    }
    std::vector<u64> tailOffsets(tailMipCount, 0ull);
    u64 stagingBytes = alignUp16(kRecordEntriesOffset + entriesBytes);
    for (u32 i = 0u; i < tailMipCount; ++i) {
        tailOffsets[i] = stagingBytes;
        stagingBytes = alignUp16(stagingBytes + vt.tailMips[i].size());
    }
    auto staging = up.createStaging(stagingBytes, e.debugName + ".Staging");
    if (!staging) {
        return failWith(staging.status());
    }
    Status st = device_.uploadBuffer(staging.value(), &rec, sizeof(rec), 0ull);
    if (st.isOk()) {
        if (vt.pageEntries.empty()) {
            const std::vector<u32> none(vt.desc.pageEntryCount, 0u);
            st = device_.uploadBuffer(staging.value(), none.data(), entriesBytes,
                                      kRecordEntriesOffset);
        } else {
            st = device_.uploadBuffer(staging.value(), vt.pageEntries.data(), entriesBytes,
                                      kRecordEntriesOffset);
        }
    }
    for (u32 i = 0u; i < tailMipCount && st.isOk(); ++i) {
        st = device_.uploadBuffer(staging.value(), vt.tailMips[i].data(), vt.tailMips[i].size(),
                                  tailOffsets[i]);
    }
    if (!st.isOk()) {
        return failWith(st);
    }

    rhi::CommandList& cmd = up.cmd();
    cmd.copyBuffer(staging.value(), e.record, kRecordEntriesOffset + entriesBytes);
    rhi::BarrierBatch toTransfer{};
    toTransfer.textureBarriers.push_back(detail::wholeTextureBarrier(
        e.cache, 1u, rhi::TextureLayout::Undefined, rhi::TextureLayout::TransferDst));
    toTransfer.textureBarriers.push_back(detail::wholeTextureBarrier(
        e.tail, tailMipCount, rhi::TextureLayout::Undefined, rhi::TextureLayout::TransferDst));
    cmd.pipelineBarrier(toTransfer);
    if (!rhi::isCompressedFormat(vt.format)) {
        // A slot never written reads black, not the memory's previous content.
        cmd.clearColorTexture(e.cache, rhi::TextureLayout::TransferDst,
                              rhi::ClearColorValue{{0.0f, 0.0f, 0.0f, 0.0f}});
    }
    for (u32 i = 0u; i < tailMipCount; ++i) {
        rhi::BufferTextureCopyRegion region{};
        region.bufferOffset = tailOffsets[i];
        region.mipLevel = i;
        region.textureExtent = {std::max(1u, vt.desc.tailWidth >> i),
                                std::max(1u, vt.desc.tailHeight >> i), 1u};
        cmd.copyBufferToTexture(staging.value(), e.tail, rhi::TextureLayout::TransferDst, region);
    }
    rhi::BarrierBatch toRead{};
    toRead.textureBarriers.push_back(detail::wholeTextureBarrier(
        e.cache, 1u, rhi::TextureLayout::TransferDst, rhi::TextureLayout::ShaderReadOnly));
    toRead.textureBarriers.push_back(detail::wholeTextureBarrier(
        e.tail, tailMipCount, rhi::TextureLayout::TransferDst, rhi::TextureLayout::ShaderReadOnly));
    cmd.pipelineBarrier(toRead);
    if (auto ticket = up.submit(); !ticket) {
        return failWith(ticket.status());
    }
    ++uploadSubmissions_;

    e.gpuBytes = mipBytes(vt.format, vt.desc.physicalWidth, vt.desc.physicalHeight) + bd.size;
    for (u32 i = 0u; i < tailMipCount; ++i) {
        e.gpuBytes += vt.tailMips[i].size();
    }
    e.alive = true;
    if (e.feedbackSlot < kMaxFeedbackSlots) {
        feedbackSlotUsed_[e.feedbackSlot] = true;
    }
    u32 index = 0u;
    if (!freeEntries_.empty()) {
        index = freeEntries_.back();
        freeEntries_.pop_back();
        e.generation = entries_[index].generation;
        entries_[index] = std::move(e);
    } else {
        index = static_cast<u32>(entries_.size());
        entries_.push_back(std::move(e));
    }
    return VirtualTextureHandle{index, entries_[index].generation};
}

bool VirtualTextureManager::destroyVirtualTexture(VirtualTextureHandle handle) {
    Entry* e = find(handle);
    if (e == nullptr) {
        return false;
    }
    release(*e);
    freeEntries_.push_back(handle.index);
    return true;
}

Status VirtualTextureManager::uploadTiles(VirtualTextureHandle handle,
                                          std::span<const VirtualTextureTile> tiles) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VirtualTextureManager.uploadTiles");
    Entry* e = find(handle);
    if (e == nullptr) {
        return Status::error(StatusCode::NotFound, "uploadTiles: not a live virtual texture");
    }
    if (tiles.empty()) {
        return Status::ok();
    }
    const u32 payload = e->desc.tilePayloadSize;
    const u64 tileBytes = mipBytes(e->format, payload, payload);
    for (const VirtualTextureTile& t : tiles) {
        if (t.slotX >= e->desc.physicalTilesX || t.slotY >= e->desc.physicalTilesY) {
            return Status::error(StatusCode::OutOfBounds, "uploadTiles: slot outside the cache");
        }
        if (t.payload.size() != tileBytes) {
            return invalid("uploadTiles: a tile is tilePayloadSize^2 texels of the format");
        }
    }
    detail::OrderedUpload up(device_);
    if (Status st = up.begin(); !st.isOk()) {
        return st;
    }
    const u64 stride = alignUp16(tileBytes);
    auto staging = up.createStaging(stride * tiles.size(), e->debugName + ".TileStaging");
    if (!staging) {
        return staging.status();
    }
    for (usize i = 0u; i < tiles.size(); ++i) {
        if (Status st = device_.uploadBuffer(staging.value(), tiles[i].payload.data(), tileBytes,
                                             stride * i);
            !st.isOk()) {
            return st;
        }
    }
    rhi::CommandList& cmd = up.cmd();
    rhi::BarrierBatch toTransfer{};
    toTransfer.textureBarriers.push_back(detail::wholeTextureBarrier(
        e->cache, 1u, rhi::TextureLayout::ShaderReadOnly, rhi::TextureLayout::TransferDst));
    cmd.pipelineBarrier(toTransfer);
    for (usize i = 0u; i < tiles.size(); ++i) {
        rhi::BufferTextureCopyRegion region{};
        region.bufferOffset = stride * i;
        region.textureOffset = {static_cast<i32>(tiles[i].slotX * payload),
                                static_cast<i32>(tiles[i].slotY * payload), 0};
        region.textureExtent = {payload, payload, 1u};
        cmd.copyBufferToTexture(staging.value(), e->cache, rhi::TextureLayout::TransferDst, region);
    }
    rhi::BarrierBatch toRead{};
    toRead.textureBarriers.push_back(detail::wholeTextureBarrier(
        e->cache, 1u, rhi::TextureLayout::TransferDst, rhi::TextureLayout::ShaderReadOnly));
    cmd.pipelineBarrier(toRead);
    if (auto ticket = up.submit(); !ticket) {
        return ticket.status();
    }
    ++uploadSubmissions_;
    uploadedTiles_ += tiles.size();
    return Status::ok();
}

Status VirtualTextureManager::updatePageEntries(VirtualTextureHandle handle,
                                                std::span<const VirtualTexturePageEntry> entries) {
    CYVEYL_TRACE_SCOPE("Cyveyl.VirtualTextureManager.updatePageEntries");
    Entry* e = find(handle);
    if (e == nullptr) {
        return Status::error(StatusCode::NotFound, "updatePageEntries: not a live virtual texture");
    }
    if (entries.empty()) {
        return Status::ok();
    }
    // Later words of one index win, as if applied one at a time; runs of consecutive indices
    // become one copy.
    std::vector<VirtualTexturePageEntry> sorted(entries.begin(), entries.end());
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const VirtualTexturePageEntry& a, const VirtualTexturePageEntry& b) {
                         return a.index < b.index;
                     });
    std::vector<VirtualTexturePageEntry> unique;
    unique.reserve(sorted.size());
    for (const VirtualTexturePageEntry& p : sorted) {
        if (p.index >= e->desc.pageEntryCount) {
            return Status::error(StatusCode::OutOfBounds,
                                 "updatePageEntries: index beyond pageEntryCount");
        }
        if (!unique.empty() && unique.back().index == p.index) {
            unique.back() = p;
        } else {
            unique.push_back(p);
        }
    }
    std::vector<u32> words(unique.size());
    for (usize i = 0u; i < unique.size(); ++i) {
        words[i] = unique[i].entry;
    }
    detail::OrderedUpload up(device_);
    if (Status st = up.begin(); !st.isOk()) {
        return st;
    }
    auto staging = up.createStaging(words.size() * sizeof(u32), e->debugName + ".EntryStaging");
    if (!staging) {
        return staging.status();
    }
    if (Status st = device_.uploadBuffer(staging.value(), words.data(), words.size() * sizeof(u32));
        !st.isOk()) {
        return st;
    }
    rhi::CommandList& cmd = up.cmd();
    usize runStart = 0u;
    for (usize i = 1u; i <= unique.size(); ++i) {
        if (i == unique.size() || unique[i].index != unique[i - 1u].index + 1u) {
            const u64 count = i - runStart;
            cmd.copyBuffer(staging.value(), e->record, count * sizeof(u32), runStart * sizeof(u32),
                           kRecordEntriesOffset + static_cast<u64>(unique[runStart].index) * 4u);
            runStart = i;
        }
    }
    if (auto ticket = up.submit(); !ticket) {
        return ticket.status();
    }
    ++uploadSubmissions_;
    updatedPageEntries_ += unique.size();
    return Status::ok();
}

u32 VirtualTextureManager::materialTextureIndex(VirtualTextureHandle handle) const noexcept {
    const Entry* e = find(handle);
    return e != nullptr ? (kMaterialIndexBit | e->recordIndex) : kInvalidBindlessIndex;
}

u32 VirtualTextureManager::feedbackSlot(VirtualTextureHandle handle) const noexcept {
    const Entry* e = find(handle);
    return e != nullptr ? e->feedbackSlot : kNoFeedbackSlot;
}

const svt::GpuSvtTextureDesc* VirtualTextureManager::gpuDesc(
    VirtualTextureHandle handle) const noexcept {
    const Entry* e = find(handle);
    return e != nullptr ? &e->desc : nullptr;
}

u64 VirtualTextureManager::gpuBytes(VirtualTextureHandle handle) const noexcept {
    const Entry* e = find(handle);
    return e != nullptr ? e->gpuBytes : 0ull;
}

VirtualTextureStats VirtualTextureManager::stats() const noexcept {
    VirtualTextureStats s{};
    for (const Entry& e : entries_) {
        if (e.alive) {
            ++s.liveTextures;
            s.gpuBytes += e.gpuBytes;
        }
    }
    s.uploadedTiles = uploadedTiles_;
    s.updatedPageEntries = updatedPageEntries_;
    s.uploadSubmissions = uploadSubmissions_;
    return s;
}

} // namespace cyveyl::scene
