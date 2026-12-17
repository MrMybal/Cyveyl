#pragma once

// Sparse virtual textures driven by the host. The host decides what is resident (for example
// with CyTexyr's SvtPageTable): it gives the tiles and the page table entries, Cyveyl keeps them
// on the GPU, samples them in every render path that reads a material texture, and reports the
// tiles a frame wanted (RenderSettings::enableVirtualTextureFeedback,
// Renderer::readVirtualTextureFeedback). Cyveyl creates no thread, opens no file and never
// waits for the GPU here.

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cyveyl::scene {

// The GPU layouts of CyTexyr's sparse virtual texturing (cytexyr/shared/GpuSvtDesc.h), copied so
// that Cyveyl does not depend on CyTexyr: a host using CyTexyr passes its structs and words as
// they are (same sizes, same fields, same bits).
namespace svt {

// Page table entry, one 32-bit word per virtual tile:
//   bits  0..11  physical slot X, bits 12..23 physical slot Y,
//   bits 24..28  mip whose data the slot holds (may be coarser than the entry's mip),
//   bit  31      resident; 0 = sample the mip tail.
inline constexpr u32 kPageResidentBit = 0x80000000u;
inline constexpr u32 kMaxMips = 16u;
// Feedback word: bits 0..11 tile X, 12..23 tile Y, 24..27 mip, 28..31 feedback slot.
inline constexpr u32 kFeedbackEmpty = 0xFFFFFFFFu;

[[nodiscard]] constexpr u32 packPageEntry(u32 slotX, u32 slotY, u32 mip, bool resident) noexcept {
    return (slotX & 0xFFFu) | ((slotY & 0xFFFu) << 12u) | ((mip & 0x1Fu) << 24u) |
           (resident ? kPageResidentBit : 0u);
}
[[nodiscard]] constexpr u32 packFeedback(u32 tileX, u32 tileY, u32 mip, u32 slot) noexcept {
    return (tileX & 0xFFFu) | ((tileY & 0xFFFu) << 12u) | ((mip & 0xFu) << 24u) |
           ((slot & 0xFu) << 28u);
}
[[nodiscard]] constexpr u32 feedbackTileX(u32 word) noexcept {
    return word & 0xFFFu;
}
[[nodiscard]] constexpr u32 feedbackTileY(u32 word) noexcept {
    return (word >> 12u) & 0xFFFu;
}
[[nodiscard]] constexpr u32 feedbackMip(u32 word) noexcept {
    return (word >> 24u) & 0xFu;
}
[[nodiscard]] constexpr u32 feedbackSlot(u32 word) noexcept {
    return (word >> 28u) & 0xFu;
}

// Per-mip layout of the page table (CyTexyr GpuSvtMipInfo).
struct alignas(16) GpuSvtMipInfo {
    u32 tilesX = 0u;
    u32 tilesY = 0u;
    u32 entryOffset = 0u; // index of the entry of tile (0, 0) of this mip
    u32 mipWidth = 0u;
};

// Virtual texture and physical cache (CyTexyr GpuSvtTextureDesc).
struct alignas(16) GpuSvtTextureDesc {
    u32 virtualWidth = 0u;
    u32 virtualHeight = 0u;
    u32 mipCount = 0u;      // tiled mips and tail
    u32 tiledMipCount = 0u; // mips [0, tiledMipCount) are paged, the others are the tail

    u32 tileSize = 0u;        // useful texels per tile side
    u32 borderSize = 0u;      // border texels on each side (at least 1: bilinear filtering)
    u32 tilePayloadSize = 0u; // tileSize + 2 * borderSize
    u32 pageEntryCount = 0u;

    u32 physicalTilesX = 0u; // slots of the physical cache
    u32 physicalTilesY = 0u;
    u32 physicalWidth = 0u;  // physicalTilesX * tilePayloadSize
    u32 physicalHeight = 0u;

    f32 invPhysicalWidth = 0.0f;
    f32 invPhysicalHeight = 0.0f;
    u32 tailWidth = 0u; // mip tiledMipCount
    u32 tailHeight = 0u;
};

static_assert(sizeof(GpuSvtMipInfo) == 16u && alignof(GpuSvtMipInfo) == 16u);
static_assert(sizeof(GpuSvtTextureDesc) == 64u && alignof(GpuSvtTextureDesc) == 16u);

} // namespace svt

struct VirtualTextureTag {};
using VirtualTextureHandle = Handle<VirtualTextureTag>;

struct VirtualTextureDesc {
    svt::GpuSvtTextureDesc desc{};
    std::vector<svt::GpuSvtMipInfo> mipInfos; // desc.tiledMipCount entries
    // Format of the tiles and of the tail (RGBA8, BC1-BC7, ASTC; a block-compressed payload
    // side is a multiple of the block side).
    rhi::Format format = rhi::Format::RGBA8_UNORM;
    // The tail: mips [tiledMipCount, mipCount), finest first (tailWidth x tailHeight first).
    std::vector<std::span<const u8>> tailMips;
    // Initial page table (desc.pageEntryCount words); empty: no tile resident.
    std::span<const u32> pageEntries;
    // The tile borders were baked wrapping (CyTexyr SvtBaker wrapBorders): UVs repeat. Otherwise
    // they clamp, like CyTexyr.
    bool repeat = false;
    // Reported by the feedback pass under one of the 16 feedback slots (feedbackSlot()).
    bool feedback = true;
};

// One tile written into the physical slot (slotX, slotY): tilePayloadSize^2 texels, border
// included, in the texture's format.
struct VirtualTextureTile {
    u32 slotX = 0u;
    u32 slotY = 0u;
    std::span<const u8> payload;
};

// One page table word (CyTexyr SvtPageTable: an index of takeDirtyEntries() and the word
// pageEntries()[index]).
struct VirtualTexturePageEntry {
    u32 index = 0u;
    u32 entry = 0u;
};

struct VirtualTextureStats {
    u32 liveTextures = 0u;
    u64 gpuBytes = 0ull;          // caches, tails and page tables
    u64 uploadedTiles = 0ull;
    u64 updatedPageEntries = 0ull;
    u64 uploadSubmissions = 0ull;
};

class VirtualTextureManager {
public:
    static constexpr u32 kMaxFeedbackSlots = 16u;
    static constexpr u32 kNoFeedbackSlot = 0xFFFFFFFFu;
    // Material texture index of a virtual texture: this bit, then the slot of its record.
    static constexpr u32 kMaterialIndexBit = 0x80000000u;

    explicit VirtualTextureManager(rhi::Device& device);
    ~VirtualTextureManager();

    VirtualTextureManager(const VirtualTextureManager&) = delete;
    VirtualTextureManager& operator=(const VirtualTextureManager&) = delete;

    [[nodiscard]] Status initialize();
    // GPU-safe: frames in flight may still sample the textures.
    void shutdown();

    // Creates the physical cache (physicalWidth x physicalHeight), the tail texture and the page
    // table on the GPU. The commands run after the frames already submitted and before the ones
    // submitted later: a material may name the texture at once.
    [[nodiscard]] Result<VirtualTextureHandle> createVirtualTexture(
        const VirtualTextureDesc& desc, std::string_view debugName = "VirtualTexture");
    // GPU-safe. Change the materials that name it first: a material still naming it samples
    // whatever the slot of its record holds next.
    bool destroyVirtualTexture(VirtualTextureHandle handle);
    [[nodiscard]] bool isVirtualTextureAlive(VirtualTextureHandle handle) const noexcept;

    // Writes tiles into their slots. The bytes are copied before the call returns; the copy runs
    // on the GPU after every frame already submitted, so a slot may be reused as soon as the page
    // entries that named it were changed by an earlier call (updatePageEntries), as CyTexyr's
    // order gives: evictions, then tiles, then the entries of the tiles loaded.
    [[nodiscard]] Status uploadTiles(VirtualTextureHandle handle,
                                     std::span<const VirtualTextureTile> tiles);
    // Changes page table words, after every frame already submitted and every earlier call:
    // frames submitted later see them, frames submitted before see the previous words.
    [[nodiscard]] Status updatePageEntries(VirtualTextureHandle handle,
                                           std::span<const VirtualTexturePageEntry> entries);

    // The value for a material texture field (albedo, normal, ORM, emissive): any field may name a
    // virtual texture, the others ordinary textures.
    [[nodiscard]] u32 materialTextureIndex(VirtualTextureHandle handle) const noexcept;
    // Slot of its words in Renderer::readVirtualTextureFeedback() (CyTexyr
    // SvtPageTableConfig::textureSlot), or kNoFeedbackSlot.
    [[nodiscard]] u32 feedbackSlot(VirtualTextureHandle handle) const noexcept;
    [[nodiscard]] const svt::GpuSvtTextureDesc* gpuDesc(VirtualTextureHandle handle) const noexcept;
    [[nodiscard]] u64 gpuBytes(VirtualTextureHandle handle) const noexcept;
    [[nodiscard]] VirtualTextureStats stats() const noexcept;

private:
    struct Entry {
        svt::GpuSvtTextureDesc desc{};
        rhi::Format format = rhi::Format::Undefined;
        rhi::TextureHandle cache{};
        rhi::TextureHandle tail{};
        rhi::BufferHandle record{};
        u32 recordIndex = kInvalidBindlessIndex;
        u32 feedbackSlot = kNoFeedbackSlot;
        u64 gpuBytes = 0ull;
        u32 generation = 1u;
        bool alive = false;
        std::string debugName;
    };

    [[nodiscard]] Entry* find(VirtualTextureHandle handle) noexcept;
    [[nodiscard]] const Entry* find(VirtualTextureHandle handle) const noexcept;
    void release(Entry& entry);

    rhi::Device& device_;
    rhi::SamplerHandle cacheSampler_{};
    rhi::SamplerHandle tailClampSampler_{};
    rhi::SamplerHandle tailRepeatSampler_{};
    std::vector<Entry> entries_;
    std::vector<u32> freeEntries_;
    std::array<bool, kMaxFeedbackSlots> feedbackSlotUsed_{};
    u64 uploadedTiles_ = 0ull;
    u64 updatedPageEntries_ = 0ull;
    u64 uploadSubmissions_ = 0ull;
};

} // namespace cyveyl::scene
