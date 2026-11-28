#include "cyveyl/scene/TextureManager.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace cyveyl::scene {

namespace {

constexpr u8 kKtx2Identifier[12] = {
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
};

// Subset of VkFormat numeric constants used in KTX2 v2.0 headers (zero Vulkan header dependency!)
constexpr u32 kVkFmtR8G8B8A8Unorm = 37u;
constexpr u32 kVkFmtR8G8B8A8Srgb = 43u;
constexpr u32 kVkFmtBc5UnormBlock = 141u;
constexpr u32 kVkFmtBc7UnormBlock = 145u;
constexpr u32 kVkFmtBc7SrgbBlock = 146u;
constexpr u32 kVkFmtAstc4x4UnormBlock = 157u;
constexpr u32 kVkFmtAstc4x4SrgbBlock = 158u;

rhi::Format ktx2VkFormatToRhi(u32 vkFmt) noexcept {
    switch (vkFmt) {
    case kVkFmtR8G8B8A8Unorm:
        return rhi::Format::RGBA8_UNORM;
    case kVkFmtR8G8B8A8Srgb:
        return rhi::Format::RGBA8_SRGB;
    case kVkFmtBc5UnormBlock:
        return rhi::Format::BC5_UNORM;
    case kVkFmtBc7UnormBlock:
        return rhi::Format::BC7_UNORM;
    case kVkFmtBc7SrgbBlock:
        return rhi::Format::BC7_SRGB;
    case kVkFmtAstc4x4UnormBlock:
        return rhi::Format::ASTC_4x4_UNORM;
    case kVkFmtAstc4x4SrgbBlock:
        return rhi::Format::ASTC_4x4_SRGB;
    default:
        return rhi::Format::Undefined;
    }
}

u32 rhiToKtx2VkFormat(rhi::Format fmt) noexcept {
    switch (fmt) {
    case rhi::Format::RGBA8_UNORM:
        return kVkFmtR8G8B8A8Unorm;
    case rhi::Format::RGBA8_SRGB:
        return kVkFmtR8G8B8A8Srgb;
    case rhi::Format::BC5_UNORM:
        return kVkFmtBc5UnormBlock;
    case rhi::Format::BC7_UNORM:
        return kVkFmtBc7UnormBlock;
    case rhi::Format::BC7_SRGB:
        return kVkFmtBc7SrgbBlock;
    case rhi::Format::ASTC_4x4_UNORM:
        return kVkFmtAstc4x4UnormBlock;
    case rhi::Format::ASTC_4x4_SRGB:
        return kVkFmtAstc4x4SrgbBlock;
    default:
        return 0u;
    }
}

u32 readU32Le(const u8* p) noexcept {
    return static_cast<u32>(p[0]) | (static_cast<u32>(p[1]) << 8u) |
           (static_cast<u32>(p[2]) << 16u) | (static_cast<u32>(p[3]) << 24u);
}

u64 readU64Le(const u8* p) noexcept {
    return static_cast<u64>(readU32Le(p)) | (static_cast<u64>(readU32Le(p + 4)) << 32ull);
}

void writeU32Le(u8* p, u32 v) noexcept {
    p[0] = static_cast<u8>(v & 0xFFu);
    p[1] = static_cast<u8>((v >> 8u) & 0xFFu);
    p[2] = static_cast<u8>((v >> 16u) & 0xFFu);
    p[3] = static_cast<u8>((v >> 24u) & 0xFFu);
}

void writeU64Le(u8* p, u64 v) noexcept {
    writeU32Le(p, static_cast<u32>(v & 0xFFFFFFFFull));
    writeU32Le(p + 4, static_cast<u32>((v >> 32ull) & 0xFFFFFFFFull));
}

u32 calcFullMipCount(u32 w, u32 h) noexcept {
    u32 m = std::max(1u, std::max(w, h));
    u32 levels = 1u;
    while (m > 1u) {
        m >>= 1u;
        ++levels;
    }
    return levels;
}

std::vector<u8> downsampleRgba8Box(const std::vector<u8>& src, u32 sw, u32 sh, u32 dw, u32 dh) {
    std::vector<u8> dst(static_cast<usize>(dw) * dh * 4u, 0u);
    for (u32 y = 0u; y < dh; ++y) {
        const u32 sy0 = std::min(y * 2u, sh - 1u);
        const u32 sy1 = std::min(y * 2u + 1u, sh - 1u);
        for (u32 x = 0u; x < dw; ++x) {
            const u32 sx0 = std::min(x * 2u, sw - 1u);
            const u32 sx1 = std::min(x * 2u + 1u, sw - 1u);
            const usize i00 = (static_cast<usize>(sy0) * sw + sx0) * 4u;
            const usize i10 = (static_cast<usize>(sy0) * sw + sx1) * 4u;
            const usize i01 = (static_cast<usize>(sy1) * sw + sx0) * 4u;
            const usize i11 = (static_cast<usize>(sy1) * sw + sx1) * 4u;
            const usize o = (static_cast<usize>(y) * dw + x) * 4u;
            for (int c = 0; c < 4; ++c) {
                const u32 sum = static_cast<u32>(src[i00 + c]) + static_cast<u32>(src[i10 + c]) +
                                static_cast<u32>(src[i01 + c]) + static_cast<u32>(src[i11 + c]);
                dst[o + c] = static_cast<u8>((sum + 2u) >> 2u);
            }
        }
    }
    return dst;
}

} // namespace

TextureManager::TextureManager(rhi::Device& device) : device_(device) {}

TextureManager::~TextureManager() {
    shutdown();
}

Status TextureManager::initialize(const MipStreamingConfig& config) {
    shutdown();
    config_ = config;

    rhi::SamplerDesc sd{};
    sd.minFilter = rhi::FilterMode::Linear;
    sd.magFilter = rhi::FilterMode::Linear;
    sd.mipFilter = rhi::FilterMode::Linear;
    sd.addressU = rhi::SamplerAddressMode::Repeat;
    sd.addressV = rhi::SamplerAddressMode::Repeat;
    sd.addressW = rhi::SamplerAddressMode::Repeat;
    sd.maxAnisotropy = 8.0f;
    sd.debugName = "Cyveyl.PbrAnisoRepeatSampler";

    auto sampRes = device_.createSampler(sd);
    if (!sampRes) {
        return sampRes.status();
    }
    defaultSampler_ = sampRes.value();
    defaultSamplerIndex_ = device_.getSamplerBindlessIndex(defaultSampler_);
    return Status::ok();
}

void TextureManager::shutdown() {
    for (auto& t : textures_) {
        device_.destroyTexture(t.gpuTexture);
        t.gpuTexture = {};
        t.bindlessSampledIndex = kInvalidBindlessIndex;
    }
    textures_.clear();
    if (defaultSampler_.valid()) {
        device_.destroySampler(defaultSampler_);
        defaultSampler_ = {};
    }
    defaultSamplerIndex_ = kInvalidBindlessIndex;
    totalPromotions_ = 0u;
    totalEvictions_ = 0u;
}

Result<Ktx2ImageData> TextureManager::parseKtx2(std::span<const u8> bytes) {
    if (bytes.size() < 80u) {
        return Result<Ktx2ImageData>::error(StatusCode::InvalidArgument,
                                            "KTX2 buffer too small (< 80 byte header)");
    }
    if (std::memcmp(bytes.data(), kKtx2Identifier, 12u) != 0) {
        return Result<Ktx2ImageData>::error(StatusCode::InvalidArgument,
                                            "Invalid KTX2 magic identifier");
    }

    const u32 vkFormat = readU32Le(bytes.data() + 12u);
    const u32 pixelWidth = readU32Le(bytes.data() + 20u);
    const u32 pixelHeight = std::max(1u, readU32Le(bytes.data() + 24u));
    const u32 levelCount = std::max(1u, readU32Le(bytes.data() + 40u));
    const u32 supercompressionScheme = readU32Le(bytes.data() + 44u);

    if (supercompressionScheme != 0u) {
        return Result<Ktx2ImageData>::error(
            StatusCode::UnsupportedFeature,
            "KTX2 supercompression != 0 is not supported (expected GPU-ready KTX2)");
    }

    const rhi::Format fmt = ktx2VkFormatToRhi(vkFormat);
    if (fmt == rhi::Format::Undefined) {
        return Result<Ktx2ImageData>::error(
            StatusCode::UnsupportedFeature,
            "Unsupported KTX2 VkFormat: " + std::to_string(vkFormat));
    }
    if (pixelWidth == 0u) {
        return Result<Ktx2ImageData>::error(StatusCode::InvalidArgument,
                                            "KTX2 pixelWidth must be > 0");
    }

    const usize levelIndexEnd = 80u + static_cast<usize>(levelCount) * 24u;
    if (bytes.size() < levelIndexEnd) {
        return Result<Ktx2ImageData>::error(StatusCode::InvalidArgument,
                                            "Truncated KTX2 level index");
    }

    Ktx2ImageData out{};
    out.format = fmt;
    out.width = pixelWidth;
    out.height = pixelHeight;
    out.mipLevels = levelCount;
    out.mips.resize(levelCount);

    for (u32 mip = 0u; mip < levelCount; ++mip) {
        const u8* entry = bytes.data() + 80u + static_cast<usize>(mip) * 24u;
        const u64 byteOffset = readU64Le(entry + 0u);
        const u64 byteLength = readU64Le(entry + 8u);
        if (byteOffset + byteLength > bytes.size()) {
            return Result<Ktx2ImageData>::error(StatusCode::OutOfBounds,
                                                "KTX2 mip level data exceeds buffer size");
        }
        out.mips[mip].assign(bytes.data() + byteOffset, bytes.data() + byteOffset + byteLength);
    }

    return out;
}

Result<std::vector<u8>> TextureManager::writeKtx2ToMemory(const Ktx2ImageData& img) {
    const u32 vkFormat = rhiToKtx2VkFormat(img.format);
    if (vkFormat == 0u || img.width == 0u || img.height == 0u || img.mips.empty()) {
        return Result<std::vector<u8>>::error(StatusCode::InvalidArgument,
                                              "Invalid Ktx2ImageData for serialization");
    }

    const u32 levelCount = static_cast<u32>(img.mips.size());
    const u64 headerAndIndexBytes = 80ull + static_cast<u64>(levelCount) * 24ull;
    u64 cursor = alignUp(headerAndIndexBytes, 16ull);

    std::vector<u64> offsets(levelCount, 0ull);
    for (u32 mip = 0u; mip < levelCount; ++mip) {
        cursor = alignUp(cursor, 16ull);
        offsets[mip] = cursor;
        cursor += img.mips[mip].size();
    }

    std::vector<u8> out(static_cast<usize>(cursor), 0u);
    std::memcpy(out.data(), kKtx2Identifier, 12u);
    writeU32Le(out.data() + 12u, vkFormat);
    writeU32Le(out.data() + 16u, rhi::isCompressedFormat(img.format) ? 1u : 1u); // typeSize
    writeU32Le(out.data() + 20u, img.width);
    writeU32Le(out.data() + 24u, img.height);
    writeU32Le(out.data() + 28u, 0u); // pixelDepth (2D)
    writeU32Le(out.data() + 32u, 0u); // layerCount
    writeU32Le(out.data() + 36u, 1u); // faceCount
    writeU32Le(out.data() + 40u, levelCount);
    writeU32Le(out.data() + 44u, 0u); // supercompressionScheme = None

    for (u32 mip = 0u; mip < levelCount; ++mip) {
        u8* entry = out.data() + 80u + static_cast<usize>(mip) * 24u;
        const u64 len = img.mips[mip].size();
        writeU64Le(entry + 0u, offsets[mip]);
        writeU64Le(entry + 8u, len);
        writeU64Le(entry + 16u, len);
        if (len > 0ull) {
            std::memcpy(out.data() + offsets[mip], img.mips[mip].data(), static_cast<usize>(len));
        }
    }
    return out;
}

u64 TextureManager::computeBytesFromTopMip(const Ktx2ImageData& src, u32 topMip) const noexcept {
    u64 sum = 0ull;
    const u32 start = std::min(topMip, src.mipLevels > 0u ? src.mipLevels - 1u : 0u);
    for (u32 m = start; m < src.mipLevels; ++m) {
        const u32 mw = std::max(1u, src.width >> m);
        const u32 mh = std::max(1u, src.height >> m);
        sum += rhi::computeTextureMipBytes(src.format, mw, mh);
    }
    return sum;
}

u32 TextureManager::computePinnedTailTopMip(const Ktx2ImageData& src) const noexcept {
    if (src.mipLevels <= 1u) {
        return 0u;
    }
    for (u32 m = 0u; m < src.mipLevels; ++m) {
        const u32 mw = std::max(1u, src.width >> m);
        const u32 mh = std::max(1u, src.height >> m);
        if (std::max(mw, mh) <= std::max(1u, config_.pinnedTailMaxExtent)) {
            return m;
        }
    }
    return src.mipLevels - 1u;
}

Status TextureManager::rebuildTextureAtTopMip(ManagedTexture& tex, u32 newTopMip) {
    const u32 clampedTop =
        std::min(newTopMip, tex.source.mipLevels > 0u ? tex.source.mipLevels - 1u : 0u);
    const u32 resMips = tex.source.mipLevels - clampedTop;
    const u32 topW = std::max(1u, tex.source.width >> clampedTop);
    const u32 topH = std::max(1u, tex.source.height >> clampedTop);

    rhi::TextureDesc td{};
    td.extent = {topW, topH, 1u};
    td.mipLevels = resMips;
    td.arrayLayers = 1u;
    td.format = tex.source.format;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
    td.registerBindless = true;
    td.debugName = tex.debugName + ".Mip" + std::to_string(clampedTop);

    auto newTexRes = device_.createTexture(td);
    if (!newTexRes) {
        return newTexRes.status();
    }
    const rhi::TextureHandle newTex = newTexRes.value();

    std::vector<rhi::TextureMipUpload> uploads;
    uploads.reserve(resMips);
    for (u32 i = 0u; i < resMips; ++i) {
        const u32 srcMip = clampedTop + i;
        uploads.push_back(rhi::TextureMipUpload{i, 0u, tex.source.mips[srcMip]});
    }

    Status upSt = device_.uploadTextureMips(newTex, uploads, rhi::TextureLayout::ShaderReadOnly);
    if (!upSt.isOk()) {
        device_.destroyTexture(newTex);
        return upSt;
    }

    if (tex.gpuTexture.valid()) {
        (void)device_.waitIdle();
        device_.destroyTexture(tex.gpuTexture);
    }

    tex.gpuTexture = newTex;
    tex.bindlessSampledIndex = device_.textureInfo(newTex).value().bindlessSampledIndex;
    tex.currentTopMip = clampedTop;
    tex.residentBytes = computeBytesFromTopMip(tex.source, clampedTop);
    return Status::ok();
}

Result<TextureAssetHandle> TextureManager::createTextureRgba8(u32 width, u32 height,
                                                              std::span<const u8> rgba8Pixels,
                                                              bool srgb, bool generateMips,
                                                              bool streamable,
                                                              std::string_view debugName) {
    const usize expected = static_cast<usize>(width) * height * 4u;
    if (width == 0u || height == 0u || rgba8Pixels.size() < expected) {
        return Result<TextureAssetHandle>::error(StatusCode::InvalidArgument,
                                                 "Invalid RGBA8 texture dimensions or data size");
    }

    Ktx2ImageData img{};
    img.format = srgb ? rhi::Format::RGBA8_SRGB : rhi::Format::RGBA8_UNORM;
    img.width = width;
    img.height = height;
    img.mipLevels = generateMips ? calcFullMipCount(width, height) : 1u;
    img.mips.resize(img.mipLevels);
    img.mips[0].assign(rgba8Pixels.begin(), rgba8Pixels.begin() + static_cast<std::ptrdiff_t>(expected));

    u32 cw = width;
    u32 ch = height;
    for (u32 m = 1u; m < img.mipLevels; ++m) {
        const u32 nw = std::max(1u, cw >> 1u);
        const u32 nh = std::max(1u, ch >> 1u);
        img.mips[m] = downsampleRgba8Box(img.mips[m - 1u], cw, ch, nw, nh);
        cw = nw;
        ch = nh;
    }

    ManagedTexture entry{};
    entry.source = std::move(img);
    entry.streamable = streamable;
    entry.pinnedTailTopMip = streamable ? computePinnedTailTopMip(entry.source) : 0u;
    entry.debugName = std::string(debugName);

    // Streamable textures start with their coarse pinned tail resident so VRAM stays bounded immediately
    const u32 initialTopMip = streamable ? entry.pinnedTailTopMip : 0u;
    entry.requestedTopMip = initialTopMip;

    Status st = rebuildTextureAtTopMip(entry, initialTopMip);
    if (!st.isOk()) {
        return st;
    }

    const u32 idx = static_cast<u32>(textures_.size());
    textures_.push_back(std::move(entry));
    return TextureAssetHandle{idx, 1u};
}

Result<TextureAssetHandle> TextureManager::loadKtx2FromMemory(std::span<const u8> ktx2Bytes,
                                                              bool streamable,
                                                              std::string_view debugName) {
    auto parsed = parseKtx2(ktx2Bytes);
    if (!parsed) {
        return parsed.status();
    }
    auto img = parsed.takeValue();

    // Verify GPU format support for compressed formats
    const auto& caps = device_.capabilities();
    if ((img.format == rhi::Format::BC5_UNORM || img.format == rhi::Format::BC7_UNORM ||
         img.format == rhi::Format::BC7_SRGB) &&
        !caps.hasTextureCompressionBc) {
        return Result<TextureAssetHandle>::error(StatusCode::UnsupportedFeature,
                                                 "GPU does not support BCn texture compression");
    }
    if ((img.format == rhi::Format::ASTC_4x4_UNORM || img.format == rhi::Format::ASTC_4x4_SRGB) &&
        !caps.hasTextureCompressionAstc) {
        return Result<TextureAssetHandle>::error(StatusCode::UnsupportedFeature,
                                                 "GPU does not support ASTC texture compression");
    }

    ManagedTexture entry{};
    entry.source = std::move(img);
    entry.streamable = streamable;
    entry.pinnedTailTopMip = streamable ? computePinnedTailTopMip(entry.source) : 0u;
    entry.debugName = std::string(debugName);

    const u32 initialTopMip = streamable ? entry.pinnedTailTopMip : 0u;
    entry.requestedTopMip = initialTopMip;

    Status st = rebuildTextureAtTopMip(entry, initialTopMip);
    if (!st.isOk()) {
        return st;
    }

    const u32 idx = static_cast<u32>(textures_.size());
    textures_.push_back(std::move(entry));
    return TextureAssetHandle{idx, 1u};
}

Result<TextureAssetHandle> TextureManager::loadKtx2FromFile(const std::filesystem::path& path,
                                                            bool streamable) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return Result<TextureAssetHandle>::error(StatusCode::IoError,
                                                 "Failed to open KTX2 file: " + path.string());
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        return Result<TextureAssetHandle>::error(StatusCode::IoError,
                                                 "Empty KTX2 file: " + path.string());
    }
    std::vector<u8> bytes(static_cast<usize>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(bytes.data()), sz);
    return loadKtx2FromMemory(bytes, streamable, path.filename().string());
}

void TextureManager::requestTargetTopMip(TextureAssetHandle handle, u32 targetTopMip,
                                         u64 frameIndex) {
    if (!handle.valid() || handle.index >= textures_.size()) {
        return;
    }
    auto& t = textures_[handle.index];
    if (!t.streamable) {
        return;
    }
    t.requestedTopMip = std::min(targetTopMip, t.pinnedTailTopMip);
    t.lastUsedFrame = frameIndex;
}

Result<u32> TextureManager::updateMipStreaming(u64 frameIndex) {
    u64 currentStreamBytes = 0ull;
    for (const auto& t : textures_) {
        if (t.streamable) {
            currentStreamBytes += t.residentBytes;
        }
    }

    u32 updates = 0u;

    // 1. Apply any explicit demotions first (freeing VRAM before promotions)
    for (auto& t : textures_) {
        if (!t.streamable || updates >= config_.maxUpdatesPerFrame) {
            continue;
        }
        if (t.requestedTopMip > t.currentTopMip) {
            const u64 oldBytes = t.residentBytes;
            Status st = rebuildTextureAtTopMip(t, t.requestedTopMip);
            if (!st.isOk()) return st;
            currentStreamBytes = (currentStreamBytes - oldBytes) + t.residentBytes;
            ++totalEvictions_;
            ++updates;
        }
    }

    // 2. Promote recently requested textures toward finer mips, evicting LRU peers if over budget
    std::vector<u32> promoteOrder;
    for (u32 i = 0u; i < static_cast<u32>(textures_.size()); ++i) {
        if (textures_[i].streamable && textures_[i].requestedTopMip < textures_[i].currentTopMip) {
            promoteOrder.push_back(i);
        }
    }
    std::sort(promoteOrder.begin(), promoteOrder.end(), [&](u32 a, u32 b) {
        return textures_[a].lastUsedFrame > textures_[b].lastUsedFrame;
    });

    for (const u32 idx : promoteOrder) {
        if (updates >= config_.maxUpdatesPerFrame) {
            break;
        }
        auto& t = textures_[idx];
        const u64 targetBytes = computeBytesFromTopMip(t.source, t.requestedTopMip);
        const u64 deltaBytes = (targetBytes > t.residentBytes) ? (targetBytes - t.residentBytes) : 0ull;

        // Evict LRU streamable textures down toward their pinned tail until budget fits
        while (currentStreamBytes + deltaBytes > config_.budgetBytes) {
            u32 victimIdx = kInvalidIndex;
            u64 oldestFrame = ~0ull;
            for (u32 j = 0u; j < static_cast<u32>(textures_.size()); ++j) {
                if (j == idx || !textures_[j].streamable) {
                    continue;
                }
                if (textures_[j].currentTopMip < textures_[j].pinnedTailTopMip &&
                    textures_[j].lastUsedFrame < oldestFrame) {
                    oldestFrame = textures_[j].lastUsedFrame;
                    victimIdx = j;
                }
            }
            if (victimIdx == kInvalidIndex) {
                break; // No more evictable high-res mips
            }
            auto& v = textures_[victimIdx];
            const u64 vOld = v.residentBytes;
            Status evSt = rebuildTextureAtTopMip(v, v.pinnedTailTopMip);
            if (!evSt.isOk()) return evSt;
            v.requestedTopMip = v.pinnedTailTopMip;
            currentStreamBytes = (currentStreamBytes - vOld) + v.residentBytes;
            ++totalEvictions_;
            ++updates;
            if (updates >= config_.maxUpdatesPerFrame) {
                break;
            }
        }

        if (updates >= config_.maxUpdatesPerFrame) {
            break;
        }
        if (currentStreamBytes + deltaBytes <= config_.budgetBytes) {
            const u64 oldBytes = t.residentBytes;
            Status prSt = rebuildTextureAtTopMip(t, t.requestedTopMip);
            if (!prSt.isOk()) return prSt;
            t.lastUsedFrame = std::max(t.lastUsedFrame, frameIndex);
            currentStreamBytes = (currentStreamBytes - oldBytes) + t.residentBytes;
            ++totalPromotions_;
            ++updates;
        }
    }

    return updates;
}

u32 TextureManager::bindlessIndex(TextureAssetHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= textures_.size()) {
        return kInvalidBindlessIndex;
    }
    return textures_[handle.index].bindlessSampledIndex;
}

u32 TextureManager::currentTopMip(TextureAssetHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= textures_.size()) {
        return 0u;
    }
    return textures_[handle.index].currentTopMip;
}

u32 TextureManager::totalMipCount(TextureAssetHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= textures_.size()) {
        return 0u;
    }
    return textures_[handle.index].source.mipLevels;
}

u64 TextureManager::residentBytes(TextureAssetHandle handle) const noexcept {
    if (!handle.valid() || handle.index >= textures_.size()) {
        return 0ull;
    }
    return textures_[handle.index].residentBytes;
}

TextureStreamingStats TextureManager::streamingStats() const noexcept {
    TextureStreamingStats s{};
    s.totalTextures = static_cast<u32>(textures_.size());
    s.budgetBytes = config_.budgetBytes;
    s.totalPromotions = totalPromotions_;
    s.totalEvictions = totalEvictions_;
    for (const auto& t : textures_) {
        if (t.streamable) {
            ++s.streamableTextures;
            s.residentBytes += t.residentBytes;
        }
    }
    return s;
}

Result<TextureAssetHandle> TextureManager::createCheckerboardAlbedo(u32 size, u32 cells,
                                                                    std::array<u8, 4> colorA,
                                                                    std::array<u8, 4> colorB,
                                                                    bool streamable) {
    std::vector<u8> px(static_cast<usize>(size) * size * 4u);
    const u32 cellPx = std::max(1u, size / std::max(1u, cells));
    for (u32 y = 0u; y < size; ++y) {
        for (u32 x = 0u; x < size; ++x) {
            const bool odd = (((x / cellPx) + (y / cellPx)) & 1u) != 0u;
            const auto& c = odd ? colorB : colorA;
            const usize o = (static_cast<usize>(y) * size + x) * 4u;
            px[o + 0u] = c[0];
            px[o + 1u] = c[1];
            px[o + 2u] = c[2];
            px[o + 3u] = c[3];
        }
    }
    return createTextureRgba8(size, size, px, true, true, streamable, "ProceduralCheckerAlbedo");
}

Result<TextureAssetHandle> TextureManager::createProceduralNormalMap(u32 size, f32 bumpStrength,
                                                                     bool streamable) {
    std::vector<u8> px(static_cast<usize>(size) * size * 4u);
    const f32 kTwoPi = 6.28318530717958647692f;
    for (u32 y = 0u; y < size; ++y) {
        const f32 v = static_cast<f32>(y) / static_cast<f32>(size);
        for (u32 x = 0u; x < size; ++x) {
            const f32 u = static_cast<f32>(x) / static_cast<f32>(size);
            // Smooth procedural tiled hemisphere dimples -> tangent-space normal
            const f32 dhdu = std::cos(u * 4.0f * kTwoPi) * std::sin(v * 4.0f * kTwoPi) * bumpStrength;
            const f32 dhdv = std::sin(u * 4.0f * kTwoPi) * std::cos(v * 4.0f * kTwoPi) * bumpStrength;
            const f32 invLen = 1.0f / std::sqrt(dhdu * dhdu + dhdv * dhdv + 1.0f);
            const f32 nx = -dhdu * invLen;
            const f32 ny = -dhdv * invLen;
            const f32 nz = invLen;
            const usize o = (static_cast<usize>(y) * size + x) * 4u;
            px[o + 0u] = static_cast<u8>(std::clamp(nx * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f);
            px[o + 1u] = static_cast<u8>(std::clamp(ny * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f);
            px[o + 2u] = static_cast<u8>(std::clamp(nz * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f);
            px[o + 3u] = 255u;
        }
    }
    return createTextureRgba8(size, size, px, false, true, streamable, "ProceduralNormalMap");
}

Result<TextureAssetHandle> TextureManager::createProceduralOrmMap(u32 size, f32 baseRoughness,
                                                                  f32 baseMetallic,
                                                                  bool streamable) {
    std::vector<u8> px(static_cast<usize>(size) * size * 4u);
    const f32 kTwoPi = 6.28318530717958647692f;
    for (u32 y = 0u; y < size; ++y) {
        const f32 v = static_cast<f32>(y) / static_cast<f32>(size);
        for (u32 x = 0u; x < size; ++x) {
            const f32 u = static_cast<f32>(x) / static_cast<f32>(size);
            const f32 pat = 0.5f + 0.5f * std::sin(u * 4.0f * kTwoPi) * std::sin(v * 4.0f * kTwoPi);
            const f32 ao = 0.70f + 0.30f * pat;
            const f32 rough = std::clamp(baseRoughness * (0.65f + 0.70f * pat), 0.05f, 1.0f);
            const f32 metal = std::clamp(baseMetallic, 0.0f, 1.0f);
            const usize o = (static_cast<usize>(y) * size + x) * 4u;
            px[o + 0u] = static_cast<u8>(ao * 255.0f);    // R = AO
            px[o + 1u] = static_cast<u8>(rough * 255.0f); // G = Roughness
            px[o + 2u] = static_cast<u8>(metal * 255.0f); // B = Metallic
            px[o + 3u] = 255u;
        }
    }
    return createTextureRgba8(size, size, px, false, true, streamable, "ProceduralOrmMap");
}

Result<TextureAssetHandle> TextureManager::createAlphaCutoutMask(u32 size,
                                                                 std::array<u8, 3> leafRgb,
                                                                 bool streamable) {
    std::vector<u8> px(static_cast<usize>(size) * size * 4u);
    for (u32 y = 0u; y < size; ++y) {
        const f32 dy = (static_cast<f32>(y) + 0.5f) / static_cast<f32>(size) * 2.0f - 1.0f;
        for (u32 x = 0u; x < size; ++x) {
            const f32 dx = (static_cast<f32>(x) + 0.5f) / static_cast<f32>(size) * 2.0f - 1.0f;
            const bool inside = (dx * dx + dy * dy) <= 0.60f;
            const usize o = (static_cast<usize>(y) * size + x) * 4u;
            px[o + 0u] = leafRgb[0];
            px[o + 1u] = leafRgb[1];
            px[o + 2u] = leafRgb[2];
            px[o + 3u] = inside ? 255u : 0u;
        }
    }
    return createTextureRgba8(size, size, px, true, true, streamable, "AlphaCutoutMask");
}

} // namespace cyveyl::scene
