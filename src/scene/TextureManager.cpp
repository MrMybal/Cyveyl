#include "debug/Trace.h"
#include "cyveyl/scene/TextureManager.h"
#include "cyveyl/core/Path.h"

#include "cyveyl/core/Log.h"
#include "OrderedUpload.h"

#include <cyskalyr/core/Math.h>
#include <cyskalyr/extra/Half.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <locale>
#include <sstream>

namespace cyveyl::scene {

namespace {

constexpr u8 kKtx2Identifier[12] = {
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
};

// KTX2 vkFormat values (VkFormat numbers, no Vulkan header here) of the formats Cyveyl uploads
// as they are, and their colour model in the format descriptor of the file (Khronos Data Format).
struct Ktx2FormatEntry {
    u32 vkFormat;
    rhi::Format format;
    u8 colorModel;
    u8 blockSize; // texels, both ways
    bool srgb = false;
};
constexpr Ktx2FormatEntry kKtx2Formats[] = {
    {37u, rhi::Format::RGBA8_UNORM, 1u, 1u},      {43u, rhi::Format::RGBA8_SRGB, 1u, 1u, true},
    {133u, rhi::Format::BC1_UNORM, 128u, 4u},     {134u, rhi::Format::BC1_SRGB, 128u, 4u, true},
    {135u, rhi::Format::BC2_UNORM, 129u, 4u},     {136u, rhi::Format::BC2_SRGB, 129u, 4u, true},
    {137u, rhi::Format::BC3_UNORM, 130u, 4u},     {138u, rhi::Format::BC3_SRGB, 130u, 4u, true},
    {139u, rhi::Format::BC4_UNORM, 131u, 4u},     {140u, rhi::Format::BC4_SNORM, 131u, 4u},
    {141u, rhi::Format::BC5_UNORM, 132u, 4u},     {142u, rhi::Format::BC5_SNORM, 132u, 4u},
    {143u, rhi::Format::BC6H_UFLOAT, 133u, 4u},   {144u, rhi::Format::BC6H_SFLOAT, 133u, 4u},
    {145u, rhi::Format::BC7_UNORM, 134u, 4u},     {146u, rhi::Format::BC7_SRGB, 134u, 4u, true},
    {157u, rhi::Format::ASTC_4x4_UNORM, 162u, 4u}, {158u, rhi::Format::ASTC_4x4_SRGB, 162u, 4u, true},
    {165u, rhi::Format::ASTC_6x6_UNORM, 162u, 6u}, {166u, rhi::Format::ASTC_6x6_SRGB, 162u, 6u, true},
    {171u, rhi::Format::ASTC_8x8_UNORM, 162u, 8u}, {172u, rhi::Format::ASTC_8x8_SRGB, 162u, 8u, true},
};

rhi::Format ktx2VkFormatToRhi(u32 vkFmt) noexcept {
    for (const Ktx2FormatEntry& e : kKtx2Formats) {
        if (e.vkFormat == vkFmt) {
            return e.format;
        }
    }
    return rhi::Format::Undefined;
}

const Ktx2FormatEntry* findKtx2Format(rhi::Format fmt) noexcept {
    for (const Ktx2FormatEntry& e : kKtx2Formats) {
        if (e.format == fmt) {
            return &e;
        }
    }
    return nullptr;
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

// The format descriptor of a KTX2 file: a basic block of the Khronos Data Format, version 2.
std::vector<u8> ktx2FormatDescriptor(const Ktx2FormatEntry& e, u32 blockBytes) {
    struct Sample {
        u32 offset, bits, channel, lower, upper;
    };
    constexpr u32 kAlpha = 15u;
    constexpr u32 kLinear = 0x10u; // alpha of an sRGB format
    constexpr u32 kSigned = 0x40u;
    constexpr u32 kFloat = 0x80u;
    const u32 alpha = kAlpha | (e.srgb ? kLinear : 0u);
    std::vector<Sample> samples;
    switch (e.format) {
    case rhi::Format::RGBA8_UNORM:
    case rhi::Format::RGBA8_SRGB:
        samples = {{0u, 8u, 0u, 0u, 255u}, {8u, 8u, 1u, 0u, 255u}, {16u, 8u, 2u, 0u, 255u},
                   {24u, 8u, alpha, 0u, 255u}};
        break;
    case rhi::Format::BC2_UNORM:
    case rhi::Format::BC2_SRGB:
    case rhi::Format::BC3_UNORM:
    case rhi::Format::BC3_SRGB:
        samples = {{0u, 64u, alpha, 0u, 0xFFFFFFFFu}, {64u, 64u, 0u, 0u, 0xFFFFFFFFu}};
        break;
    case rhi::Format::BC4_SNORM:
        samples = {{0u, 64u, kSigned, 0x80000000u, 0x7FFFFFFFu}};
        break;
    case rhi::Format::BC5_UNORM:
        samples = {{0u, 64u, 0u, 0u, 0xFFFFFFFFu}, {64u, 64u, 1u, 0u, 0xFFFFFFFFu}};
        break;
    case rhi::Format::BC5_SNORM:
        samples = {{0u, 64u, kSigned, 0x80000000u, 0x7FFFFFFFu},
                   {64u, 64u, 1u | kSigned, 0x80000000u, 0x7FFFFFFFu}};
        break;
    case rhi::Format::BC6H_UFLOAT: // bounds: the bits of 0.0f and 1.0f
        samples = {{0u, 128u, kFloat, 0u, 0x3F800000u}};
        break;
    case rhi::Format::BC6H_SFLOAT: // -1.0f and 1.0f
        samples = {{0u, 128u, kFloat | kSigned, 0xBF800000u, 0x3F800000u}};
        break;
    default: // BC1, BC4, BC7, ASTC: one value for the block
        samples = {{0u, blockBytes * 8u, 0u, 0u, 0xFFFFFFFFu}};
        break;
    }
    const u32 blockSize = 24u + 16u * static_cast<u32>(samples.size());
    std::vector<u8> out(4u + blockSize, 0u);
    writeU32Le(out.data(), 4u + blockSize);
    writeU32Le(out.data() + 8u, 2u | (blockSize << 16u));
    out[12] = e.colorModel;
    out[13] = 1u;                // BT.709 primaries
    out[14] = e.srgb ? 2u : 1u;  // transfer function
    out[16] = static_cast<u8>(e.blockSize - 1u);
    out[17] = static_cast<u8>(e.blockSize - 1u);
    out[20] = static_cast<u8>(blockBytes);
    for (usize i = 0u; i < samples.size(); ++i) {
        u8* const at = out.data() + 28u + i * 16u;
        const Sample& s = samples[i];
        writeU32Le(at, s.offset | ((s.bits - 1u) << 16u) | (s.channel << 24u));
        writeU32Le(at + 8u, s.lower);
        writeU32Le(at + 12u, s.upper);
    }
    return out;
}

// Largest accepted .cube LUT size: the LUT is stored as an (N*N) x N strip, so N*N must stay well
// inside the max 2D texture dimension.
constexpr u32 kMaxCubeLutSize = 64u;

// Largest accepted KTX2 dimension (matches the minimum maxImageDimension2D of desktop GPUs).
constexpr u32 kMaxKtx2Dimension = 16384u;

u32 calcFullMipCount(u32 w, u32 h) noexcept {
    u32 m = std::max(1u, std::max(w, h));
    u32 levels = 1u;
    while (m > 1u) {
        m >>= 1u;
        ++levels;
    }
    return levels;
}

// sRGB bytes to linear light on 16 bits, and back. Two neighbouring sRGB bytes are at least 19
// linear steps apart: a byte that goes through both tables is unchanged.
struct SrgbTables {
    std::array<u16, 256> toLinear{};
    std::array<u8, 65536> toSrgb{};
    SrgbTables() {
        for (u32 i = 0u; i < 256u; ++i) {
            const f64 s = static_cast<f64>(i) / 255.0;
            const f64 l = s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4);
            toLinear[i] = static_cast<u16>(std::lround(l * 65535.0));
        }
        for (u32 i = 0u; i < 65536u; ++i) {
            const f64 l = static_cast<f64>(i) / 65535.0;
            const f64 s = l <= 0.0031308 ? l * 12.92 : 1.055 * std::pow(l, 1.0 / 2.4) - 0.055;
            toSrgb[i] = static_cast<u8>(std::lround(s * 255.0));
        }
    }
};

const SrgbTables& srgbTables() {
    static const SrgbTables tables;
    return tables;
}

// The source texels under one texel of the next mip, along one axis, and their weights. An odd size
// 2n + 1 has n texels in the next mip, each 2 + 1/n wide: three source texels, or the last one
// would count nowhere and the image would move at every level.
struct MipTaps {
    std::array<u32, 3> texel{};
    std::array<u64, 3> weight{};
    u64 total = 0ull;
};
MipTaps mipTaps(u32 x, u32 srcSize, u32 dstSize) {
    if (srcSize == 1u) {
        return {{0u, 0u, 0u}, {1ull, 0ull, 0ull}, 1ull};
    }
    const u32 first = x * 2u;
    if ((srcSize & 1u) == 0u) {
        return {{first, first + 1u, first}, {1ull, 1ull, 0ull}, 2ull};
    }
    return {{first, first + 1u, first + 2u},
            {static_cast<u64>(dstSize) - x, dstSize, static_cast<u64>(x) + 1ull},
            srcSize};
}

// Half-size average. `srgb`: the colour is averaged as light, not as sRGB bytes; alpha never is.
std::vector<u8> downsampleRgba8Box(const std::vector<u8>& src, u32 sw, u32 sh, u32 dw, u32 dh,
                                   bool srgb) {
    const SrgbTables* tables = srgb ? &srgbTables() : nullptr;
    std::vector<u8> dst(static_cast<usize>(dw) * dh * 4u, 0u);
    std::vector<MipTaps> columns(dw);
    for (u32 x = 0u; x < dw; ++x) {
        columns[x] = mipTaps(x, sw, dw);
    }
    for (u32 y = 0u; y < dh; ++y) {
        const MipTaps row = mipTaps(y, sh, dh);
        for (u32 x = 0u; x < dw; ++x) {
            const MipTaps& column = columns[x];
            std::array<u64, 4> sum{};
            for (usize j = 0u; j < 3u; ++j) {
                for (usize i = 0u; i < 3u; ++i) {
                    const u64 weight = row.weight[j] * column.weight[i];
                    if (weight == 0ull) {
                        continue;
                    }
                    const u8* const texel =
                        &src[(static_cast<usize>(row.texel[j]) * sw + column.texel[i]) * 4u];
                    for (usize c = 0u; c < 4u; ++c) {
                        const bool light = tables != nullptr && c < 3u;
                        sum[c] += weight * (light ? tables->toLinear[texel[c]] : texel[c]);
                    }
                }
            }
            const u64 total = row.total * column.total;
            u8* const out = &dst[(static_cast<usize>(y) * dw + x) * 4u];
            for (usize c = 0u; c < 4u; ++c) {
                const u64 mean = (sum[c] + total / 2ull) / total;
                out[c] = (tables != nullptr && c < 3u) ? tables->toSrgb[static_cast<usize>(mean)]
                                                       : static_cast<u8>(mean);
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
    // GPU-safe: frames still in flight may sample these textures / the default sampler.
    for (auto& t : textures_) {
        releaseManagedTexture(t);
    }
    textures_.clear();
    freeSlots_.clear();
    if (defaultSampler_.valid()) {
        device_.retireSampler(defaultSampler_);
        defaultSampler_ = {};
    }
    defaultSamplerIndex_ = kInvalidBindlessIndex;
    stableSlotsUnsupported_ = false;
    totalPromotions_ = 0u;
    totalEvictions_ = 0u;
}

Result<Ktx2ImageData> TextureManager::parseKtx2(std::span<const u8> bytes) {
    CYVEYL_TRACE_SCOPE("Cyveyl.TextureManager.parseKtx2");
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
    const u32 rawPixelHeight = readU32Le(bytes.data() + 24u);
    const u32 pixelDepth = readU32Le(bytes.data() + 28u);
    const u32 layerCount = readU32Le(bytes.data() + 32u);
    const u32 faceCount = readU32Le(bytes.data() + 36u);
    const u32 rawLevelCount = readU32Le(bytes.data() + 40u);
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
    // Only plain 2D textures are supported: reject 3D volumes, texture arrays and cube maps.
    if (pixelDepth > 1u) {
        return Result<Ktx2ImageData>::error(
            StatusCode::UnsupportedFeature,
            "KTX2 3D textures (pixelDepth = " + std::to_string(pixelDepth) +
                ") are not supported; only 2D textures can be loaded");
    }
    if (layerCount > 1u) {
        return Result<Ktx2ImageData>::error(
            StatusCode::UnsupportedFeature,
            "KTX2 texture arrays (layerCount = " + std::to_string(layerCount) +
                ") are not supported; only 2D textures can be loaded");
    }
    if (faceCount != 1u) {
        return Result<Ktx2ImageData>::error(
            StatusCode::UnsupportedFeature,
            "KTX2 cube maps / faceCount = " + std::to_string(faceCount) +
                " are not supported; only 2D textures (faceCount = 1) can be loaded");
    }

    const u32 pixelHeight = std::max(1u, rawPixelHeight);
    if (pixelWidth > kMaxKtx2Dimension || pixelHeight > kMaxKtx2Dimension) {
        return Result<Ktx2ImageData>::error(
            StatusCode::InvalidArgument,
            "KTX2 dimensions " + std::to_string(pixelWidth) + "x" + std::to_string(pixelHeight) +
                " exceed the supported maximum of " + std::to_string(kMaxKtx2Dimension));
    }

    // levelCount == 0 means "generate mips at load time" in KTX2; we load the single base level.
    const u32 levelCount = std::max(1u, rawLevelCount);
    const u32 maxLevels = calcFullMipCount(pixelWidth, pixelHeight);
    if (levelCount > maxLevels) {
        return Result<Ktx2ImageData>::error(
            StatusCode::InvalidArgument,
            "KTX2 levelCount " + std::to_string(levelCount) + " exceeds the full mip chain (" +
                std::to_string(maxLevels) + ") for " + std::to_string(pixelWidth) + "x" +
                std::to_string(pixelHeight));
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

    const u64 totalSize = static_cast<u64>(bytes.size());
    for (u32 mip = 0u; mip < levelCount; ++mip) {
        const u8* entry = bytes.data() + 80u + static_cast<usize>(mip) * 24u;
        const u64 byteOffset = readU64Le(entry + 0u);
        const u64 byteLength = readU64Le(entry + 8u);
        // Overflow-safe bounds check (byteOffset + byteLength may wrap around in u64).
        if (byteOffset > totalSize || byteLength > totalSize - byteOffset) {
            return Result<Ktx2ImageData>::error(StatusCode::OutOfBounds,
                                                "KTX2 mip level data exceeds buffer size");
        }
        const u32 mw = std::max(1u, pixelWidth >> mip);
        const u32 mh = std::max(1u, pixelHeight >> mip);
        const u64 expectedBytes = rhi::computeTextureMipBytes(fmt, mw, mh);
        if (byteLength != expectedBytes) {
            return Result<Ktx2ImageData>::error(
                StatusCode::InvalidArgument,
                "KTX2 mip " + std::to_string(mip) + " byteLength " + std::to_string(byteLength) +
                    " does not match the expected " + std::to_string(expectedBytes) +
                    " bytes for " + std::to_string(mw) + "x" + std::to_string(mh));
        }
        const usize off = static_cast<usize>(byteOffset);
        const usize len = static_cast<usize>(byteLength);
        out.mips[mip].assign(bytes.data() + off, bytes.data() + off + len);
    }

    return out;
}

Result<std::vector<u8>> TextureManager::writeKtx2ToMemory(const Ktx2ImageData& img) {
    const Ktx2FormatEntry* const format = findKtx2Format(img.format);
    if (format == nullptr || img.width == 0u || img.height == 0u || img.mips.empty()) {
        return Result<std::vector<u8>>::error(StatusCode::InvalidArgument,
                                              "Invalid Ktx2ImageData for serialization");
    }

    const u32 levelCount = static_cast<u32>(img.mips.size());
    if (img.width > kMaxKtx2Dimension || img.height > kMaxKtx2Dimension ||
        levelCount > calcFullMipCount(img.width, img.height)) {
        return Result<std::vector<u8>>::error(StatusCode::InvalidArgument,
                                              "Ktx2ImageData dimensions / mip count out of range");
    }
    // Never produce a container that parseKtx2() would reject.
    for (u32 mip = 0u; mip < levelCount; ++mip) {
        const u64 expected = rhi::computeTextureMipBytes(img.format, std::max(1u, img.width >> mip),
                                                         std::max(1u, img.height >> mip));
        if (img.mips[mip].size() != expected) {
            return Result<std::vector<u8>>::error(
                StatusCode::InvalidArgument,
                "Ktx2ImageData mip " + std::to_string(mip) + " holds " +
                    std::to_string(img.mips[mip].size()) + " bytes, expected " +
                    std::to_string(expected));
        }
    }
    // Header, level index, format descriptor, key/value data, then the mips, the smallest first
    // (KTX 2.0 specification, sections 3 and 4). No supercompression.
    const u32 blockBytes =
        static_cast<u32>(rhi::computeTextureMipBytes(img.format, format->blockSize, format->blockSize));
    const std::vector<u8> descriptor = ktx2FormatDescriptor(*format, blockBytes);
    constexpr char kWriter[] = "KTXwriter\0Cyveyl"; // key and value, each with its final zero
    const u64 descriptorOffset = 80ull + static_cast<u64>(levelCount) * 24ull;
    const u64 keyValueOffset = descriptorOffset + descriptor.size();
    const u64 keyValueBytes = alignUp(4ull + sizeof(kWriter), 4ull);

    std::vector<u64> offsets(levelCount, 0ull);
    u64 cursor = keyValueOffset + keyValueBytes;
    for (u32 mip = levelCount; mip-- > 0u;) {
        cursor = alignUp(cursor, static_cast<u64>(blockBytes)); // 4, 8 or 16
        offsets[mip] = cursor;
        cursor += img.mips[mip].size();
    }

    std::vector<u8> out(static_cast<usize>(cursor), 0u);
    std::memcpy(out.data(), kKtx2Identifier, 12u);
    writeU32Le(out.data() + 12u, format->vkFormat);
    writeU32Le(out.data() + 16u, 1u); // typeSize: bytes, or blocks
    writeU32Le(out.data() + 20u, img.width);
    writeU32Le(out.data() + 24u, img.height);
    writeU32Le(out.data() + 28u, 0u); // pixelDepth (2D)
    writeU32Le(out.data() + 32u, 0u); // layerCount
    writeU32Le(out.data() + 36u, 1u); // faceCount
    writeU32Le(out.data() + 40u, levelCount);
    writeU32Le(out.data() + 44u, 0u); // supercompressionScheme = None
    writeU32Le(out.data() + 48u, static_cast<u32>(descriptorOffset));
    writeU32Le(out.data() + 52u, static_cast<u32>(descriptor.size()));
    writeU32Le(out.data() + 56u, static_cast<u32>(keyValueOffset));
    writeU32Le(out.data() + 60u, static_cast<u32>(keyValueBytes));
    std::memcpy(out.data() + descriptorOffset, descriptor.data(), descriptor.size());
    writeU32Le(out.data() + keyValueOffset, static_cast<u32>(sizeof(kWriter)));
    std::memcpy(out.data() + keyValueOffset + 4u, kWriter, sizeof(kWriter));

    for (u32 mip = 0u; mip < levelCount; ++mip) {
        u8* entry = out.data() + 80u + static_cast<usize>(mip) * 24u;
        const u64 len = img.mips[mip].size();
        writeU64Le(entry + 0u, offsets[mip]);
        writeU64Le(entry + 8u, len);
        writeU64Le(entry + 16u, len);
        std::memcpy(out.data() + offsets[mip], img.mips[mip].data(), static_cast<usize>(len));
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

// A texture that is not streamable is never rebuilt from its source (only replaceTextureMips()
// gives it other mips, from the caller's bytes): once on the GPU, its pixels are not kept.
static void dropPixelsUnlessStreamable(bool streamable, Ktx2ImageData& source) {
    if (!streamable) {
        source.mips = {}; // format, extent and mip count stay
    }
}

Status TextureManager::rebuildTextureAtTopMip(ManagedTexture& tex, u32 newTopMip) {
    CYVEYL_TRACE_SCOPE("Cyveyl.TextureManager.rebuildTextureAtTopMip");
    const u32 clampedTop =
        std::min(newTopMip, tex.source.mipLevels > 0u ? tex.source.mipLevels - 1u : 0u);
    const u32 resMips = tex.source.mipLevels - clampedTop;
    const u32 topW = std::max(1u, tex.source.width >> clampedTop);
    const u32 topH = std::max(1u, tex.source.height >> clampedTop);

    // Reserve a STABLE bindless sampled slot once per texture asset. Every promotion/eviction
    // rewrites the same slot, so material indices and GPU mip feedback stay valid (C9).
    if (tex.bindlessSampledIndex == kInvalidBindlessIndex && !tex.ownsReservedSlot &&
        !stableSlotsUnsupported_) {
        auto slotRes = device_.reserveSampledTextureSlot();
        if (slotRes) {
            tex.bindlessSampledIndex = slotRes.value();
            tex.ownsReservedSlot = true;
        } else {
            stableSlotsUnsupported_ = true;
        }
    }

    rhi::TextureDesc td{};
    td.extent = {topW, topH, 1u};
    td.mipLevels = resMips;
    td.arrayLayers = 1u;
    td.format = tex.source.format;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
    // With a reserved stable slot the texture does not need its own (transient) bindless slot.
    td.registerBindless = !tex.ownsReservedSlot;
    td.debugName = tex.debugName + ".Mip" + std::to_string(clampedTop);

    auto newTexRes = device_.createTexture(td);
    if (!newTexRes) {
        return newTexRes.status();
    }
    const rhi::TextureHandle newTex = newTexRes.value();

    Status upSt = Status::ok();
    if (tex.provider != nullptr) {
        TextureMipRequest req{};
        req.texture = newTex;
        req.topMip = clampedTop;
        req.mipCount = resMips;
        req.format = tex.source.format;
        req.width = tex.source.width;
        req.height = tex.source.height;
        req.userData = tex.providerUserData;
        upSt = tex.provider->provideMips(device_, req);
    } else {
        std::vector<rhi::TextureMipUpload> uploads;
        uploads.reserve(resMips);
        for (u32 i = 0u; i < resMips; ++i) {
            const u32 srcMip = clampedTop + i;
            uploads.push_back(rhi::TextureMipUpload{i, 0u, tex.source.mips[srcMip]});
        }
        upSt = device_.uploadTextureMips(newTex, uploads, rhi::TextureLayout::ShaderReadOnly);
    }
    if (!upSt.isOk()) {
        device_.destroyTexture(newTex);
        return upSt;
    }

    if (tex.ownsReservedSlot) {
        Status wrSt = device_.writeSampledTextureSlot(tex.bindlessSampledIndex, newTex);
        if (!wrSt.isOk()) {
            device_.destroyTexture(newTex);
            if (tex.gpuTexture.valid()) {
                return wrSt; // keep the current (valid) texture bound behind the stable slot
            }
            // First build and the device cannot write reserved slots: fall back to per-texture
            // bindless registration (index then follows each rebuild, as before).
            device_.releaseSampledTextureSlot(tex.bindlessSampledIndex);
            tex.bindlessSampledIndex = kInvalidBindlessIndex;
            tex.ownsReservedSlot = false;
            stableSlotsUnsupported_ = true;
            return rebuildTextureAtTopMip(tex, newTopMip);
        }
    }

    // Frames in flight may still sample the previous texture through the stable slot (or its own
    // slot in the fallback path): retire it GPU-safely instead of waitIdle() + destroy.
    if (tex.gpuTexture.valid()) {
        device_.retireTexture(tex.gpuTexture);
    }

    tex.gpuTexture = newTex;
    if (!tex.ownsReservedSlot) {
        // Fallback when the device cannot reserve stable slots: index follows the new texture.
        tex.bindlessSampledIndex = device_.textureInfo(newTex).value().bindlessSampledIndex;
    }
    tex.currentTopMip = clampedTop;
    tex.residentBytes = computeBytesFromTopMip(tex.source, clampedTop);
    return Status::ok();
}

void TextureManager::releaseManagedTexture(ManagedTexture& tex) {
    for (const auto& change : tex.hostChanges) {
        device_.retireTexture(change.texture); // GPU-safe: its upload may still run
    }
    tex.hostChanges.clear();
    if (tex.gpuTexture.valid()) {
        device_.retireTexture(tex.gpuTexture);
        tex.gpuTexture = {};
    }
    if (tex.ownsReservedSlot && tex.bindlessSampledIndex != kInvalidBindlessIndex) {
        device_.releaseSampledTextureSlot(tex.bindlessSampledIndex);
    }
    tex.ownsReservedSlot = false;
    tex.bindlessSampledIndex = kInvalidBindlessIndex;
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
        img.mips[m] = downsampleRgba8Box(img.mips[m - 1u], cw, ch, nw, nh, srgb);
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
        releaseManagedTexture(entry);
        return st;
    }
    dropPixelsUnlessStreamable(entry.streamable, entry.source);

    return insertTexture(std::move(entry));
}

Result<TextureAssetHandle> TextureManager::loadKtx2FromMemory(std::span<const u8> ktx2Bytes,
                                                              bool streamable,
                                                              std::string_view debugName) {
    auto parsed = parseKtx2(ktx2Bytes);
    if (!parsed) {
        return parsed.status();
    }
    return createTextureFromMips(parsed.takeValue(), streamable, debugName);
}

// What a set of ready mips must be before it goes to the GPU.
static Status checkMipImage(const rhi::DeviceCapabilities& caps, const Ktx2ImageData& img) {
    if (img.width == 0u || img.height == 0u || img.mipLevels == 0u ||
        img.format == rhi::Format::Undefined || rhi::isDepthFormat(img.format) ||
        img.mips.size() != img.mipLevels) {
        return Status::error(StatusCode::InvalidArgument, "Texture mips: invalid description");
    }
    if (img.mipLevels > calcFullMipCount(img.width, img.height)) {
        return Status::error(StatusCode::InvalidArgument, "Texture mips: more mips than the image has");
    }
    for (const auto& mip : img.mips) {
        if (mip.empty()) {
            return Status::error(StatusCode::InvalidArgument, "Texture mips: an empty mip");
        }
    }
    // Verify GPU format support for compressed formats
    if (rhi::isBcFormat(img.format) && !caps.hasTextureCompressionBc) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "GPU does not support BCn texture compression");
    }
    if (rhi::isAstcFormat(img.format) && !caps.hasTextureCompressionAstc) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "GPU does not support ASTC texture compression");
    }
    return Status::ok();
}

Result<TextureAssetHandle> TextureManager::createTextureFromMips(Ktx2ImageData image,
                                                                 bool streamable,
                                                                 std::string_view debugName) {
    Status valid = checkMipImage(device_.capabilities(), image);
    if (!valid.isOk()) {
        return valid;
    }

    ManagedTexture entry{};
    entry.source = std::move(image);
    entry.streamable = streamable;
    entry.pinnedTailTopMip = streamable ? computePinnedTailTopMip(entry.source) : 0u;
    entry.debugName = std::string(debugName);

    const u32 initialTopMip = streamable ? entry.pinnedTailTopMip : 0u;
    entry.requestedTopMip = initialTopMip;

    Status st = rebuildTextureAtTopMip(entry, initialTopMip);
    if (!st.isOk()) {
        releaseManagedTexture(entry);
        return st;
    }
    dropPixelsUnlessStreamable(entry.streamable, entry.source);

    return insertTexture(std::move(entry));
}

Status TextureManager::replaceTextureMips(TextureAssetHandle handle, Ktx2ImageData image) {
    if (!isTextureAlive(handle)) {
        return Status::error(StatusCode::NotFound, "Invalid handle for replaceTextureMips");
    }
    ManagedTexture& tex = textures_[handle.index];
    if (tex.provider != nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "replaceTextureMips: the mips of this texture come from a provider");
    }
    if (tex.hostMips) {
        return Status::error(StatusCode::InvalidArgument,
                             "replaceTextureMips: the host loads the mips of this texture "
                             "(addFinerMips / dropFinerMips)");
    }
    Status valid = checkMipImage(device_.capabilities(), image);
    if (!valid.isOk()) {
        return valid;
    }
    // The new GPU texture is built beside the one in use: a failure leaves the texture as it was.
    Ktx2ImageData previous = std::move(tex.source);
    const u32 previousPinned = tex.pinnedTailTopMip;
    tex.source = std::move(image);
    tex.pinnedTailTopMip = tex.streamable ? computePinnedTailTopMip(tex.source) : 0u;
    const u32 topMip = tex.streamable ? tex.pinnedTailTopMip : 0u;
    Status st = rebuildTextureAtTopMip(tex, topMip);
    if (!st.isOk()) {
        tex.source = std::move(previous);
        tex.pinnedTailTopMip = previousPinned;
        return st;
    }
    dropPixelsUnlessStreamable(tex.streamable, tex.source);
    tex.requestedTopMip = topMip;
    tex.demotionDeferred = false;
    return Status::ok();
}

bool TextureManager::isTextureAlive(TextureAssetHandle handle) const noexcept {
    return handle.valid() && handle.index < textures_.size() &&
           !textures_[handle.index].destroyed &&
           textures_[handle.index].generation == handle.generation;
}

bool TextureManager::destroyTexture(TextureAssetHandle handle) {
    if (!isTextureAlive(handle)) {
        return false;
    }
    ManagedTexture& tex = textures_[handle.index];
    // GPU-safe: frames still in flight may sample it.
    releaseManagedTexture(tex);
    u32 generation = tex.generation + 1u;
    if (generation == 0u) {
        generation = 1u; // 0 marks an invalid handle
    }
    // An empty entry is not streamable and holds nothing: the streaming passes skip it.
    tex = ManagedTexture{};
    tex.generation = generation;
    tex.destroyed = true;
    freeSlots_.push_back(handle.index);
    return true;
}

TextureAssetHandle TextureManager::insertTexture(ManagedTexture&& entry) {
    if (!freeSlots_.empty()) {
        const u32 idx = freeSlots_.back();
        freeSlots_.pop_back();
        const u32 generation = textures_[idx].generation;
        textures_[idx] = std::move(entry);
        textures_[idx].generation = generation;
        textures_[idx].destroyed = false;
        return TextureAssetHandle{idx, generation};
    }
    const u32 idx = static_cast<u32>(textures_.size());
    textures_.push_back(std::move(entry));
    return TextureAssetHandle{idx, textures_[idx].generation};
}

// ---------------------------------------------------------------------------------------------
// Mips loaded on demand by the host
// ---------------------------------------------------------------------------------------------

namespace {

Status checkHostMipFormat(const rhi::DeviceCapabilities& caps, rhi::Format format) {
    if (format == rhi::Format::Undefined || rhi::isDepthFormat(format)) {
        return Status::error(StatusCode::InvalidArgument, "Host mips: invalid format");
    }
    if (rhi::isBcFormat(format) && !caps.hasTextureCompressionBc) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "GPU does not support BCn texture compression");
    }
    if (rhi::isAstcFormat(format) && !caps.hasTextureCompressionAstc) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "GPU does not support ASTC texture compression");
    }
    return Status::ok();
}

u64 hostMipBytes(const Ktx2ImageData& src, u32 mip) noexcept {
    return rhi::computeTextureMipBytes(src.format, std::max(1u, src.width >> mip),
                                       std::max(1u, src.height >> mip));
}

constexpr u64 alignUp16(u64 v) noexcept {
    return (v + 15ull) & ~15ull;
}

} // namespace

Status TextureManager::recordHostMipChange(ManagedTexture& tex, u32 newTopMip,
                                           std::span<const std::span<const u8>> newMips) {
    CYVEYL_TRACE_SCOPE("Cyveyl.TextureManager.recordHostMipChange");
    const Ktx2ImageData& src = tex.source; // format, extent and mip count only
    const bool pending = !tex.hostChanges.empty();
    const rhi::TextureHandle latest = pending ? tex.hostChanges.back().texture : tex.gpuTexture;
    const u32 latestTop = pending ? tex.hostChanges.back().topMip : tex.currentTopMip;
    const u32 givenEnd = newTopMip + static_cast<u32>(newMips.size());
    if (newTopMip >= src.mipLevels || givenEnd > src.mipLevels) {
        return Status::error(StatusCode::OutOfBounds, "Host mips: mip beyond the chain");
    }
    for (u32 i = 0u; i < static_cast<u32>(newMips.size()); ++i) {
        if (newMips[i].size() != hostMipBytes(src, newTopMip + i)) {
            return Status::error(StatusCode::InvalidArgument,
                                 "Host mips: a mip does not have the bytes of its level");
        }
    }
    // The mips not given come from the texture the GPU will hold before this change.
    const u32 copyFrom = givenEnd;
    if (copyFrom < src.mipLevels && (!latest.valid() || copyFrom < latestTop)) {
        return Status::error(StatusCode::InvalidArgument,
                             "Host mips: the mips between the given ones and the ones held are "
                             "missing");
    }

    rhi::TextureDesc td{};
    td.extent = {std::max(1u, src.width >> newTopMip), std::max(1u, src.height >> newTopMip), 1u};
    td.mipLevels = src.mipLevels - newTopMip;
    td.format = src.format;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst |
               rhi::TextureUsage::TransferSrc;
    td.registerBindless = false; // sampled through the texture's reserved slot
    td.debugName = tex.debugName + ".Mip" + std::to_string(newTopMip);
    auto texRes = device_.createTexture(td);
    if (!texRes) {
        return texRes.status();
    }
    const rhi::TextureHandle newTex = texRes.value();

    const auto fail = [&](Status st) {
        device_.destroyTexture(newTex); // never submitted
        return st;
    };

    detail::OrderedUpload up(device_);
    if (Status st = up.begin(); !st.isOk()) {
        return fail(st);
    }
    std::vector<u64> offsets(newMips.size(), 0ull);
    u64 stagingBytes = 0ull;
    for (usize i = 0u; i < newMips.size(); ++i) {
        offsets[i] = stagingBytes;
        stagingBytes = alignUp16(stagingBytes + newMips[i].size());
    }
    rhi::BufferHandle staging{};
    if (!newMips.empty()) {
        auto stRes = up.createStaging(stagingBytes, tex.debugName + ".Staging");
        if (!stRes) {
            return fail(stRes.status());
        }
        staging = stRes.value();
        for (usize i = 0u; i < newMips.size(); ++i) {
            if (Status st = device_.uploadBuffer(staging, newMips[i].data(), newMips[i].size(),
                                                 offsets[i]);
                !st.isOk()) {
                return fail(st);
            }
        }
    }
    rhi::BufferHandle scratch{};
    const bool copyHeld = copyFrom < src.mipLevels;
    if (copyHeld) {
        auto scRes = up.createScratch(hostMipBytes(src, copyFrom), tex.debugName + ".Scratch");
        if (!scRes) {
            return fail(scRes.status());
        }
        scratch = scRes.value();
    }

    rhi::CommandList& cmd = up.cmd();
    rhi::BarrierBatch toTransfer{};
    toTransfer.textureBarriers.push_back(detail::wholeTextureBarrier(
        newTex, td.mipLevels, rhi::TextureLayout::Undefined, rhi::TextureLayout::TransferDst));
    if (copyHeld) {
        toTransfer.textureBarriers.push_back(detail::wholeTextureBarrier(
            latest, src.mipLevels - latestTop, rhi::TextureLayout::ShaderReadOnly,
            rhi::TextureLayout::TransferSrc));
    }
    cmd.pipelineBarrier(toTransfer);
    for (u32 i = 0u; i < static_cast<u32>(newMips.size()); ++i) {
        const u32 m = newTopMip + i;
        rhi::BufferTextureCopyRegion region{};
        region.bufferOffset = offsets[i];
        region.mipLevel = i;
        region.textureExtent = {std::max(1u, src.width >> m), std::max(1u, src.height >> m), 1u};
        cmd.copyBufferToTexture(staging, newTex, rhi::TextureLayout::TransferDst, region);
    }
    for (u32 m = copyFrom; m < src.mipLevels; ++m) {
        detail::copyTextureMipThroughBuffer(cmd, latest, m - latestTop, newTex, m - newTopMip,
                                            scratch, std::max(1u, src.width >> m),
                                            std::max(1u, src.height >> m));
    }
    rhi::BarrierBatch toRead{};
    toRead.textureBarriers.push_back(detail::wholeTextureBarrier(
        newTex, td.mipLevels, rhi::TextureLayout::TransferDst, rhi::TextureLayout::ShaderReadOnly));
    if (copyHeld) {
        rhi::TextureBarrierDesc back = detail::wholeTextureBarrier(
            latest, src.mipLevels - latestTop, rhi::TextureLayout::TransferSrc,
            rhi::TextureLayout::ShaderReadOnly);
        back.srcAccess = rhi::AccessFlags::TransferRead;
        toRead.textureBarriers.push_back(back);
    }
    cmd.pipelineBarrier(toRead);

    auto ticket = up.submit();
    if (!ticket) {
        return fail(ticket.status());
    }
    tex.hostChanges.push_back(ManagedTexture::HostMipChange{newTex, newTopMip, ticket.value()});
    return Status::ok();
}

bool TextureManager::pollHostMipChanges(ManagedTexture& tex) {
    // The changes run in submission order on one queue: the newest completed one holds the
    // result of all the ones before it.
    usize done = 0u;
    for (usize i = 0u; i < tex.hostChanges.size(); ++i) {
        if (device_.isTimelineComplete(rhi::QueueType::Graphics,
                                       tex.hostChanges[i].graphicsTimeline)) {
            done = i + 1u;
        }
    }
    if (done == 0u) {
        return false;
    }
    const ManagedTexture::HostMipChange installed = tex.hostChanges[done - 1u];
    if (!device_.writeSampledTextureSlot(tex.bindlessSampledIndex, installed.texture).isOk()) {
        return false; // keeps sampling the previous texture; tried again at the next poll
    }
    if (tex.gpuTexture.valid()) {
        device_.retireTexture(tex.gpuTexture); // frames in flight may still sample it
    }
    for (usize i = 0u; i + 1u < done; ++i) {
        device_.retireTexture(tex.hostChanges[i].texture);
    }
    tex.hostChanges.erase(tex.hostChanges.begin(),
                          tex.hostChanges.begin() + static_cast<std::ptrdiff_t>(done));
    tex.gpuTexture = installed.texture;
    tex.currentTopMip = installed.topMip;
    tex.residentBytes = computeBytesFromTopMip(tex.source, installed.topMip);
    return true;
}

Result<TextureAssetHandle> TextureManager::createTextureTail(const HostMipTextureDesc& desc,
                                                              std::string_view debugName) {
    if (desc.width == 0u || desc.height == 0u || desc.mipLevels == 0u ||
        desc.mipLevels > calcFullMipCount(desc.width, desc.height) ||
        desc.firstMip >= desc.mipLevels || desc.mips.size() != desc.mipLevels - desc.firstMip) {
        return Status::error(StatusCode::InvalidArgument,
                             "createTextureTail: invalid description (the mips given are "
                             "[firstMip, mipLevels))");
    }
    if (Status st = checkHostMipFormat(device_.capabilities(), desc.format); !st.isOk()) {
        return st;
    }
    ManagedTexture entry{};
    entry.source.format = desc.format;
    entry.source.width = desc.width;
    entry.source.height = desc.height;
    entry.source.mipLevels = desc.mipLevels;
    entry.streamable = false;
    entry.hostMips = true;
    entry.currentTopMip = desc.mipLevels; // nothing on the GPU yet
    entry.debugName = std::string(debugName);
    auto slotRes = device_.reserveSampledTextureSlot();
    if (!slotRes) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "createTextureTail: the device cannot reserve a stable sampled slot");
    }
    entry.bindlessSampledIndex = slotRes.value();
    entry.ownsReservedSlot = true;
    if (Status st = recordHostMipChange(entry, desc.firstMip, desc.mips); !st.isOk()) {
        releaseManagedTexture(entry);
        return st;
    }
    return insertTexture(std::move(entry));
}

Status TextureManager::addFinerMips(TextureAssetHandle handle, u32 firstMip,
                                    std::span<const std::span<const u8>> mips) {
    if (!isTextureAlive(handle) || !textures_[handle.index].hostMips) {
        return Status::error(StatusCode::NotFound,
                             "addFinerMips: not a texture made by createTextureTail");
    }
    ManagedTexture& tex = textures_[handle.index];
    const u32 held = targetTopMip(handle);
    if (firstMip >= held || mips.size() != held - firstMip) {
        return Status::error(StatusCode::InvalidArgument,
                             "addFinerMips: give the mips [firstMip, finest mip held)");
    }
    return recordHostMipChange(tex, firstMip, mips);
}

Status TextureManager::dropFinerMips(TextureAssetHandle handle, u32 keepFromMip) {
    if (!isTextureAlive(handle) || !textures_[handle.index].hostMips) {
        return Status::error(StatusCode::NotFound,
                             "dropFinerMips: not a texture made by createTextureTail");
    }
    ManagedTexture& tex = textures_[handle.index];
    if (keepFromMip >= tex.source.mipLevels) {
        return Status::error(StatusCode::InvalidArgument,
                             "dropFinerMips: a texture keeps at least its coarsest mip");
    }
    if (keepFromMip <= targetTopMip(handle)) {
        return Status::ok(); // nothing finer than keepFromMip is held
    }
    return recordHostMipChange(tex, keepFromMip, {});
}

bool TextureManager::isTextureReady(TextureAssetHandle handle) {
    if (!isTextureAlive(handle)) {
        return false;
    }
    ManagedTexture& tex = textures_[handle.index];
    (void)pollHostMipChanges(tex);
    return tex.hostChanges.empty() && tex.gpuTexture.valid();
}

u32 TextureManager::targetTopMip(TextureAssetHandle handle) const noexcept {
    if (!isTextureAlive(handle)) {
        return 0u;
    }
    const ManagedTexture& tex = textures_[handle.index];
    return tex.hostChanges.empty() ? tex.currentTopMip : tex.hostChanges.back().topMip;
}

u32 TextureManager::pollTextureUploads() {
    u32 changed = 0u;
    for (auto& tex : textures_) {
        if (tex.hostMips && !tex.hostChanges.empty() && pollHostMipChanges(tex)) {
            ++changed;
        }
    }
    return changed;
}

Result<TextureAssetHandle> TextureManager::createProvidedTexture(const ProvidedTextureDesc& desc,
                                                                TextureMipProvider& provider,
                                                                bool streamable,
                                                                std::string_view debugName) {
    CYVEYL_TRACE_SCOPE("Cyveyl.TextureManager.createProvidedTexture");
    if (desc.width == 0u || desc.height == 0u || desc.mipLevels == 0u ||
        desc.format == rhi::Format::Undefined || rhi::isDepthFormat(desc.format)) {
        return Result<TextureAssetHandle>::error(StatusCode::InvalidArgument,
                                                 "createProvidedTexture: invalid description");
    }
    if (desc.mipLevels > calcFullMipCount(desc.width, desc.height)) {
        return Result<TextureAssetHandle>::error(StatusCode::InvalidArgument,
                                                 "createProvidedTexture: too many mip levels");
    }
    const auto& caps = device_.capabilities();
    if ((rhi::isBcFormat(desc.format) && !caps.hasTextureCompressionBc) ||
        (rhi::isAstcFormat(desc.format) && !caps.hasTextureCompressionAstc)) {
        return Result<TextureAssetHandle>::error(StatusCode::UnsupportedFeature,
                                                 "createProvidedTexture: compressed format unsupported");
    }

    ManagedTexture entry{};
    entry.source.format = desc.format;
    entry.source.width = desc.width;
    entry.source.height = desc.height;
    entry.source.mipLevels = desc.mipLevels;
    entry.provider = &provider;
    entry.providerUserData = desc.userData;
    entry.streamable = streamable;
    entry.pinnedTailTopMip = streamable ? computePinnedTailTopMip(entry.source) : 0u;
    entry.debugName = std::string(debugName);
    const u32 initialTopMip = streamable ? entry.pinnedTailTopMip : 0u;
    entry.requestedTopMip = initialTopMip;

    Status st = rebuildTextureAtTopMip(entry, initialTopMip);
    if (!st.isOk()) {
        releaseManagedTexture(entry);
        return st;
    }
    return insertTexture(std::move(entry));
}

Result<TextureAssetHandle> TextureManager::loadKtx2FromFile(const std::filesystem::path& path,
                                                            bool streamable) {
    CYVEYL_TRACE_SCOPE("Cyveyl.TextureManager.loadKtx2FromFile");
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return Result<TextureAssetHandle>::error(StatusCode::IoError,
                                                 "Failed to open KTX2 file: " + pathToUtf8(path));
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        return Result<TextureAssetHandle>::error(StatusCode::IoError,
                                                 "Empty KTX2 file: " + pathToUtf8(path));
    }
    std::vector<u8> bytes(static_cast<usize>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(bytes.data()), sz);
    return loadKtx2FromMemory(bytes, streamable, pathToUtf8(path.filename()));
}

void TextureManager::requestTargetTopMip(TextureAssetHandle handle, u32 targetTopMip,
                                         u64 frameIndex) {
    if (!isTextureAlive(handle)) {
        return;
    }
    auto& t = textures_[handle.index];
    if (!t.streamable) {
        return;
    }
    t.requestedTopMip = std::min(targetTopMip, t.pinnedTailTopMip);
    t.lastUsedFrame = frameIndex;
    t.demotionDeferred = false; // an explicit request is applied as it is
}

u32 TextureManager::applyGpuMipFeedback(std::span<const u32> minMipPerBindlessSlot,
                                        u64 frameIndex) {
    // Keyed by the STABLE bindless slot of each texture asset, so feedback recorded by any of the
    // frames in flight maps to the right asset even after streaming swapped its GPU texture.
    u32 touched = 0u;
    for (u32 i = 0u; i < static_cast<u32>(textures_.size()); ++i) {
        auto& t = textures_[i];
        if (!t.streamable || t.bindlessSampledIndex == kInvalidBindlessIndex) {
            continue;
        }
        if (t.bindlessSampledIndex < minMipPerBindlessSlot.size()) {
            const u32 reqMip = minMipPerBindlessSlot[t.bindlessSampledIndex];
            if (reqMip != 0xFFFFFFFFu) {
                const u32 wanted = std::min(reqMip, t.pinnedTailTopMip);
                if (wanted <= t.currentTopMip) {
                    t.requestedTopMip = wanted;
                    t.demotionDeferred = false;
                } else if (!t.demotionDeferred) {
                    // The feedback of one frame is noisy (camera cuts, a surface crossing a mip
                    // boundary): drop the finer mips only if it keeps asking for less.
                    t.requestedTopMip = wanted;
                    t.demotionDeferred = true;
                    t.demotionFrame = frameIndex + config_.hysteresisFrames;
                } else {
                    t.requestedTopMip = std::min(t.requestedTopMip, wanted);
                }
                t.lastUsedFrame = frameIndex;
                ++touched;
            }
        } else if (!feedbackSpanWarned_ && !minMipPerBindlessSlot.empty()) {
            feedbackSpanWarned_ = true;
            cyveyl::detail::log(LogLevel::Warning,
                                "TextureManager: streamable texture '%s' uses bindless slot %u, "
                                "beyond the %zu slots of the mip feedback: it stays at its "
                                "current mips",
                                t.debugName.c_str(), t.bindlessSampledIndex,
                                minMipPerBindlessSlot.size());
        }
    }
    return touched;
}

Result<u32> TextureManager::processMipFeedbackFrame(std::span<const u32> minMipPerBindlessSlot,
                                                    u64 frameIndex) {
    (void)pollTextureUploads();
    if (!minMipPerBindlessSlot.empty()) {
        (void)applyGpuMipFeedback(minMipPerBindlessSlot, frameIndex);
    }
    return updateMipStreaming(frameIndex);
}

Result<u32> TextureManager::updateMipStreaming(u64 frameIndex) {
    CYVEYL_TRACE_SCOPE("Cyveyl.TextureManager.updateMipStreaming");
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
            if (t.demotionDeferred && frameIndex < t.demotionFrame) {
                continue; // feedback-driven: wait for the hysteresis (applyGpuMipFeedback)
            }
            const u64 oldBytes = t.residentBytes;
            Status st = rebuildTextureAtTopMip(t, t.requestedTopMip);
            if (!st.isOk()) return st;
            t.demotionDeferred = false;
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
                // A texture requested (or promoted) this frame or the few before is in use:
                // evicting it would only make the two textures swap their mips every frame.
                if (textures_[j].lastUsedFrame + config_.hysteresisFrames >= frameIndex) {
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
            v.demotionDeferred = false;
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
        // No room for the mip asked for: take the finest one that fits rather than nothing. The
        // request stands, so the rest follows when room appears.
        u32 targetTopMip = t.requestedTopMip;
        while (targetTopMip < t.currentTopMip &&
               (currentStreamBytes - t.residentBytes) +
                       computeBytesFromTopMip(t.source, targetTopMip) >
                   config_.budgetBytes) {
            ++targetTopMip;
        }
        if (targetTopMip < t.currentTopMip) {
            const u64 oldBytes = t.residentBytes;
            Status prSt = rebuildTextureAtTopMip(t, targetTopMip);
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
    if (!isTextureAlive(handle)) {
        return kInvalidBindlessIndex;
    }
    return textures_[handle.index].bindlessSampledIndex;
}

u32 TextureManager::currentTopMip(TextureAssetHandle handle) const noexcept {
    if (!isTextureAlive(handle)) {
        return 0u;
    }
    return textures_[handle.index].currentTopMip;
}

u32 TextureManager::totalMipCount(TextureAssetHandle handle) const noexcept {
    if (!isTextureAlive(handle)) {
        return 0u;
    }
    return textures_[handle.index].source.mipLevels;
}

u64 TextureManager::residentBytes(TextureAssetHandle handle) const noexcept {
    if (!isTextureAlive(handle)) {
        return 0ull;
    }
    return textures_[handle.index].residentBytes;
}

TextureStreamingStats TextureManager::streamingStats() const noexcept {
    TextureStreamingStats s{};
    s.totalTextures = static_cast<u32>(textures_.size() - freeSlots_.size());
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
            const f32 dhdu = cyskalyr::cos(u * 4.0f * kTwoPi) * cyskalyr::sin(v * 4.0f * kTwoPi) * bumpStrength;
            const f32 dhdv = cyskalyr::sin(u * 4.0f * kTwoPi) * cyskalyr::cos(v * 4.0f * kTwoPi) * bumpStrength;
            const f32 invLen = 1.0f / cyskalyr::sqrt(dhdu * dhdu + dhdv * dhdv + 1.0f);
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
            const f32 pat = 0.5f + 0.5f * cyskalyr::sin(u * 4.0f * kTwoPi) * cyskalyr::sin(v * 4.0f * kTwoPi);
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

namespace {

// RGBA16F export: rounded to the nearest half, saturated to the largest finite half instead of
// overflowing to infinity (cyskalyr::clamp sends a NaN to the low bound).
u16 f32ToF16(f32 val) noexcept {
    return cyskalyr::floatToHalfBits(cyskalyr::clamp(val, -65504.0f, 65504.0f));
}

void rgbeToRgb(u8 r, u8 g, u8 b, u8 e, f32& outR, f32& outG, f32& outB) noexcept {
    if (e == 0u) {
        outR = outG = outB = 0.0f;
        return;
    }
    const f32 f = cyskalyr::ldexp(1.0f, static_cast<int>(e) - (128 + 8));
    outR = (static_cast<f32>(r) + 0.5f) * f;
    outG = (static_cast<f32>(g) + 0.5f) * f;
    outB = (static_cast<f32>(b) + 0.5f) * f;
}

void rgbToRgbe(f32 r, f32 g, f32 b, u8 out[4]) noexcept {
    const f32 v = std::max({r, g, b, 0.0f});
    if (v < 1e-32f) {
        out[0] = out[1] = out[2] = out[3] = 0u;
        return;
    }
    const cyskalyr::FrexpResult<f32> parts = cyskalyr::frexp(v);
    const int e = parts.exponent;
    const f32 scale = parts.mantissa * 256.0f / v;
    out[0] = static_cast<u8>(std::clamp(r * scale, 0.0f, 255.0f));
    out[1] = static_cast<u8>(std::clamp(g * scale, 0.0f, 255.0f));
    out[2] = static_cast<u8>(std::clamp(b * scale, 0.0f, 255.0f));
    out[3] = static_cast<u8>(std::clamp(e + 128, 0, 255));
}

} // namespace

Result<HdrImageData> TextureManager::parseRadianceHdr(std::span<const u8> bytes) {
    if (bytes.size() < 16u) {
        return Result<HdrImageData>::error(StatusCode::InvalidArgument,
                                           "Radiance HDR buffer too small");
    }
    usize pos = 0u;
    auto readLine = [&](std::string& line) -> bool {
        line.clear();
        if (pos >= bytes.size()) return false;
        while (pos < bytes.size()) {
            const char c = static_cast<char>(bytes[pos++]);
            if (c == '\n') break;
            if (c != '\r') line.push_back(c);
        }
        return true;
    };

    std::string line;
    if (!readLine(line) || (line.rfind("#?RADIANCE", 0) != 0 && line.rfind("#?RGBE", 0) != 0)) {
        return Result<HdrImageData>::error(StatusCode::InvalidArgument,
                                           "Invalid Radiance HDR magic header");
    }
    // Skip header lines until empty line
    while (readLine(line)) {
        if (line.empty()) break;
    }
    // Read resolution line: "-Y <height> +X <width>"
    if (!readLine(line)) {
        return Result<HdrImageData>::error(StatusCode::InvalidArgument,
                                           "Missing Radiance HDR resolution line");
    }
    u32 w = 0u;
    u32 h = 0u;
    {
        std::istringstream ls(line);
        ls.imbue(std::locale::classic()); // not the host's global locale (digit grouping)
        std::string tokY, tokX;
        if (!(ls >> tokY >> h >> tokX >> w) || (tokY != "-Y" && tokY != "+Y") || tokX != "+X") {
            return Result<HdrImageData>::error(
                StatusCode::InvalidArgument,
                "Unsupported Radiance HDR resolution string: " + line);
        }
    }
    if (w == 0u || h == 0u || w > 16384u || h > 8192u) {
        return Result<HdrImageData>::error(StatusCode::InvalidArgument,
                                           "Invalid Radiance HDR dimensions");
    }

    // The header alone must not size the allocation (up to 2 GiB for a few bytes of file): every
    // scanline takes at least 4 bytes per pixel flat, or 4 bytes + 2 bytes per run of at most 127
    // pixels in each of the 4 channels when run-length encoded.
    const usize minRowBytes =
        std::min(static_cast<usize>(w) * 4u, 4u + 8u * ((static_cast<usize>(w) + 126u) / 127u));
    if ((bytes.size() - pos) / minRowBytes < h) {
        return Result<HdrImageData>::error(StatusCode::InvalidArgument,
                                           "Truncated Radiance HDR pixel data");
    }

    HdrImageData out{};
    out.width = w;
    out.height = h;
    out.rgba32f.resize(static_cast<usize>(w) * h * 4u, 1.0f);
    std::vector<u8> scanline(static_cast<usize>(w) * 4u);

    for (u32 y = 0u; y < h; ++y) {
        if (pos + 4u > bytes.size()) {
            return Result<HdrImageData>::error(StatusCode::InvalidArgument,
                                               "Truncated Radiance HDR scanline");
        }
        const u8 b0 = bytes[pos];
        const u8 b1 = bytes[pos + 1u];
        const u8 b2 = bytes[pos + 2u];
        const u8 b3 = bytes[pos + 3u];
        const bool isNewRle = (b0 == 2u && b1 == 2u && ((b2 & 0x80u) == 0u) &&
                               (static_cast<u32>(b2) << 8u | b3) == w);
        if (isNewRle) {
            pos += 4u;
            for (u32 c = 0u; c < 4u; ++c) {
                u32 x = 0u;
                while (x < w) {
                    if (pos >= bytes.size()) {
                        return Result<HdrImageData>::error(StatusCode::InvalidArgument,
                                                           "Truncated HDR RLE channel");
                    }
                    const u8 code = bytes[pos++];
                    if (code > 128u) {
                        const u32 count = code - 128u;
                        if (pos >= bytes.size() || x + count > w) {
                            return Result<HdrImageData>::error(StatusCode::InvalidArgument,
                                                               "Corrupt HDR RLE run");
                        }
                        const u8 val = bytes[pos++];
                        for (u32 k = 0u; k < count; ++k) {
                            scanline[(x++) * 4u + c] = val;
                        }
                    } else {
                        const u32 count = code;
                        if (pos + count > bytes.size() || x + count > w) {
                            return Result<HdrImageData>::error(StatusCode::InvalidArgument,
                                                               "Corrupt HDR RLE literal");
                        }
                        for (u32 k = 0u; k < count; ++k) {
                            scanline[(x++) * 4u + c] = bytes[pos++];
                        }
                    }
                }
            }
        } else {
            // Flat uncompressed RGBE scanline
            const usize rawBytes = static_cast<usize>(w) * 4u;
            if (pos + rawBytes > bytes.size()) {
                return Result<HdrImageData>::error(StatusCode::InvalidArgument,
                                                   "Truncated flat Radiance HDR scanline");
            }
            std::memcpy(scanline.data(), bytes.data() + pos, rawBytes);
            pos += rawBytes;
        }

        for (u32 x = 0u; x < w; ++x) {
            const usize o = (static_cast<usize>(y) * w + x) * 4u;
            rgbeToRgb(scanline[x * 4u + 0u], scanline[x * 4u + 1u], scanline[x * 4u + 2u],
                      scanline[x * 4u + 3u], out.rgba32f[o + 0u], out.rgba32f[o + 1u],
                      out.rgba32f[o + 2u]);
            out.rgba32f[o + 3u] = 1.0f;
        }
    }
    return out;
}

Result<std::vector<u8>> TextureManager::writeRadianceHdrToMemory(const HdrImageData& img) {
    if (img.width == 0u || img.height == 0u ||
        img.rgba32f.size() < static_cast<usize>(img.width) * img.height * 4u) {
        return Result<std::vector<u8>>::error(StatusCode::InvalidArgument,
                                              "Invalid HdrImageData for writing");
    }
    std::ostringstream hdr;
    hdr.imbue(std::locale::classic()); // no digit grouping in the resolution
    hdr << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " << img.height << " +X " << img.width
        << "\n";
    const std::string headerStr = hdr.str();
    const usize pixelBytes = static_cast<usize>(img.width) * img.height * 4u;
    std::vector<u8> out(headerStr.size() + pixelBytes);
    std::memcpy(out.data(), headerStr.data(), headerStr.size());
    u8* dst = out.data() + headerStr.size();
    // usize: width * height wraps in 32 bits from 65536 x 65536
    const usize pixelCount = static_cast<usize>(img.width) * img.height;
    for (usize i = 0u; i < pixelCount; ++i) {
        rgbToRgbe(img.rgba32f[i * 4u + 0u], img.rgba32f[i * 4u + 1u], img.rgba32f[i * 4u + 2u],
                  dst + i * 4u);
    }
    return out;
}

Result<TextureAssetHandle> TextureManager::loadHdrEnvironmentFromMemory(
    std::span<const u8> hdrBytes, std::string_view debugName) {
    auto parsed = parseRadianceHdr(hdrBytes);
    if (!parsed) {
        return parsed.status();
    }
    const auto& img = parsed.value();

    // Full mip chain, built here: the IBL prefilter reads the mip whose texel solid angle
    // matches each of its samples (IblPrefilter.slang). With a single level every sample falls
    // back to mip 0 and a small bright sun leaves blotches in the irradiance and specular maps.
    // Each level is the average of the level above weighted by the solid angle of its rows
    // (lat-long image: the rows shrink towards the poles), so the energy is preserved.
    const u32 mipLevels = calcFullMipCount(img.width, img.height);
    std::vector<std::vector<u8>> mipData(mipLevels);
    usize totalBytes = 0u;
    {
        const f64 kPi = 3.14159265358979323846;
        std::vector<f32> cur(img.rgba32f.begin(),
                             img.rgba32f.begin() +
                                 static_cast<std::ptrdiff_t>(static_cast<usize>(img.width) *
                                                             img.height * 4u));
        u32 w = img.width;
        u32 h = img.height;
        for (u32 level = 0u; level < mipLevels; ++level) {
            const usize pxCount = static_cast<usize>(w) * h;
            std::vector<u8>& rgba16f = mipData[level];
            rgba16f.resize(pxCount * 8u);
            for (usize i = 0u; i < pxCount; ++i) {
                const u16 texel[4] = {f32ToF16(cur[i * 4u + 0u]), f32ToF16(cur[i * 4u + 1u]),
                                      f32ToF16(cur[i * 4u + 2u]), f32ToF16(1.0f)};
                std::memcpy(rgba16f.data() + i * 8u, texel, sizeof(texel));
            }
            totalBytes += rgba16f.size();
            if (level + 1u == mipLevels) {
                break;
            }
            const u32 nw = std::max(1u, w >> 1u);
            const u32 nh = std::max(1u, h >> 1u);
            std::vector<f32> next(static_cast<usize>(nw) * nh * 4u, 1.0f);
            // Source rows / columns of a destination texel: its 2 children, or every remaining
            // one on the last texel of an odd-sized level
            auto srcEnd = [](u32 dst, u32 dstSize, u32 srcSize) {
                return (dst + 1u == dstSize) ? srcSize : std::min(srcSize, 2u * dst + 2u);
            };
            for (u32 y = 0u; y < nh; ++y) {
                const u32 y0 = std::min(2u * y, h - 1u);
                const u32 y1 = srcEnd(y, nh, h);
                for (u32 x = 0u; x < nw; ++x) {
                    const u32 x0 = std::min(2u * x, w - 1u);
                    const u32 x1 = srcEnd(x, nw, w);
                    f64 sum[3] = {0.0, 0.0, 0.0};
                    f64 weightSum = 0.0;
                    for (u32 sy = y0; sy < y1; ++sy) {
                        const f64 rowWeight =
                            std::cos(kPi * static_cast<f64>(sy) / static_cast<f64>(h)) -
                            std::cos(kPi * static_cast<f64>(sy + 1u) / static_cast<f64>(h));
                        for (u32 sx = x0; sx < x1; ++sx) {
                            const usize o = (static_cast<usize>(sy) * w + sx) * 4u;
                            sum[0] += rowWeight * static_cast<f64>(cur[o + 0u]);
                            sum[1] += rowWeight * static_cast<f64>(cur[o + 1u]);
                            sum[2] += rowWeight * static_cast<f64>(cur[o + 2u]);
                            weightSum += rowWeight;
                        }
                    }
                    const usize o = (static_cast<usize>(y) * nw + x) * 4u;
                    const f64 inv = weightSum > 0.0 ? 1.0 / weightSum : 0.0;
                    next[o + 0u] = static_cast<f32>(sum[0] * inv);
                    next[o + 1u] = static_cast<f32>(sum[1] * inv);
                    next[o + 2u] = static_cast<f32>(sum[2] * inv);
                }
            }
            cur = std::move(next);
            w = nw;
            h = nh;
        }
    }

    rhi::TextureDesc td{};
    td.extent = {img.width, img.height, 1u};
    td.mipLevels = mipLevels;
    td.format = rhi::Format::RGBA16_FLOAT;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
    td.debugName = std::string(debugName);
    auto texRes = device_.createTexture(td);
    if (!texRes) {
        return texRes.status();
    }
    std::vector<rhi::TextureMipUpload> uploads(mipLevels);
    for (u32 level = 0u; level < mipLevels; ++level) {
        uploads[level].mipLevel = level;
        uploads[level].arrayLayer = 0u;
        uploads[level].data = mipData[level];
    }
    Status upSt = device_.uploadTextureMips(texRes.value(), uploads);
    if (!upSt.isOk()) {
        device_.destroyTexture(texRes.value());
        return upSt;
    }

    ManagedTexture mt{};
    mt.source.format = rhi::Format::RGBA16_FLOAT;
    mt.source.width = img.width;
    mt.source.height = img.height;
    mt.source.mipLevels = mipLevels;
    mt.gpuTexture = texRes.value();
    mt.bindlessSampledIndex = device_.textureInfo(texRes.value()).value().bindlessSampledIndex;
    mt.residentBytes = totalBytes;
    mt.streamable = false;
    mt.debugName = std::string(debugName);

    return insertTexture(std::move(mt));
}

Result<TextureAssetHandle> TextureManager::loadHdrEnvironmentFromFile(
    const std::filesystem::path& path) {
    CYVEYL_TRACE_SCOPE("Cyveyl.TextureManager.loadHdrEnvironmentFromFile");
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return Result<TextureAssetHandle>::error(StatusCode::IoError,
                                                 "Failed to open HDR file: " + pathToUtf8(path));
    }
    const auto end = ifs.tellg();
    if (end < 0) { // -1 on failure: not a size to allocate
        return Result<TextureAssetHandle>::error(StatusCode::IoError,
                                                 "Failed to size HDR file: " + pathToUtf8(path));
    }
    const auto sz = static_cast<usize>(end);
    ifs.seekg(0, std::ios::beg);
    std::vector<u8> bytes(sz);
    if (sz > 0u && !ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz))) {
        return Result<TextureAssetHandle>::error(StatusCode::IoError,
                                                 "Failed to read HDR file: " + pathToUtf8(path));
    }
    return loadHdrEnvironmentFromMemory(bytes, pathToUtf8(path.filename()));
}

Result<TextureAssetHandle> TextureManager::createProceduralHdrEnvironment(
    u32 width, u32 height, std::array<f32, 3> sunDirIn, std::array<f32, 3> sunColor,
    std::array<f32, 3> skyColor, std::array<f32, 3> groundColor) {
    const f32 kPi = 3.14159265358979323846f;
    const f32 sunLen = std::max(
        1e-5f, cyskalyr::sqrt(sunDirIn[0] * sunDirIn[0] + sunDirIn[1] * sunDirIn[1] +
                         sunDirIn[2] * sunDirIn[2]));
    // The image is a standard latitude-longitude map (+Y up in image space): a Cyngine direction
    // (forward, right, up) is (right, up, -forward) there.
    const f32 sx = sunDirIn[1] / sunLen;
    const f32 sy = sunDirIn[2] / sunLen;
    const f32 sz = -sunDirIn[0] / sunLen;

    HdrImageData hdr{};
    hdr.width = std::max(16u, width);
    hdr.height = std::max(8u, height);
    hdr.rgba32f.resize(static_cast<usize>(hdr.width) * hdr.height * 4u, 1.0f);

    for (u32 y = 0u; y < hdr.height; ++y) {
        const f32 v = (static_cast<f32>(y) + 0.5f) / static_cast<f32>(hdr.height);
        const f32 theta = v * kPi;
        const f32 sinT = cyskalyr::sin(theta);
        const f32 cosT = cyskalyr::cos(theta);
        for (u32 x = 0u; x < hdr.width; ++x) {
            const f32 u = (static_cast<f32>(x) + 0.5f) / static_cast<f32>(hdr.width);
            const f32 phi = (u - 0.5f) * 2.0f * kPi;
            const f32 dx = sinT * cyskalyr::cos(phi);
            const f32 dy = cosT;
            const f32 dz = sinT * cyskalyr::sin(phi);

            const f32 sunDot = std::max(0.0f, dx * sx + dy * sy + dz * sz);
            const f32 sunLobe = cyskalyr::pow(sunDot, 48.0f) + 0.25f * cyskalyr::pow(sunDot, 6.0f);
            const f32 upT = std::clamp(dy, 0.0f, 1.0f);
            const f32 horiz = cyskalyr::pow(1.0f - upT, 2.5f);

            f32 r = 0.0f;
            f32 g = 0.0f;
            f32 b = 0.0f;
            if (dy >= 0.0f) {
                r = skyColor[0] * (1.0f - 0.35f * horiz) + sunColor[0] * sunLobe;
                g = skyColor[1] * (1.0f - 0.25f * horiz) + sunColor[1] * sunLobe;
                b = skyColor[2] * (1.0f - 0.15f * horiz) + sunColor[2] * sunLobe;
            } else {
                const f32 gt = std::clamp(-dy * 3.0f, 0.0f, 1.0f);
                r = groundColor[0] * (0.6f + 0.4f * (1.0f - gt));
                g = groundColor[1] * (0.6f + 0.4f * (1.0f - gt));
                b = groundColor[2] * (0.6f + 0.4f * (1.0f - gt));
            }
            const usize o = (static_cast<usize>(y) * hdr.width + x) * 4u;
            hdr.rgba32f[o + 0u] = std::max(0.0f, r);
            hdr.rgba32f[o + 1u] = std::max(0.0f, g);
            hdr.rgba32f[o + 2u] = std::max(0.0f, b);
            hdr.rgba32f[o + 3u] = 1.0f;
        }
    }
    auto bytesRes = writeRadianceHdrToMemory(hdr);
    if (!bytesRes) {
        return bytesRes.status();
    }
    return loadHdrEnvironmentFromMemory(bytesRes.value(), "ProceduralHdrEnvironment");
}

Result<TextureAssetHandle> TextureManager::createColorGradingLut(u32 lutSize,
                                                                 ColorGradingPreset preset) {
    const u32 N = std::clamp(lutSize, 4u, 32u);
    const u32 stripW = N * N;
    const u32 stripH = N;
    std::vector<u8> px(static_cast<usize>(stripW) * stripH * 4u, 255u);

    for (u32 b = 0u; b < N; ++b) {
        const f32 bf = static_cast<f32>(b) / static_cast<f32>(N - 1u);
        for (u32 g = 0u; g < N; ++g) {
            const f32 gf = static_cast<f32>(g) / static_cast<f32>(N - 1u);
            for (u32 r = 0u; r < N; ++r) {
                const f32 rf = static_cast<f32>(r) / static_cast<f32>(N - 1u);
                f32 or_ = rf;
                f32 og = gf;
                f32 ob = bf;
                if (preset == ColorGradingPreset::WarmFilmic) {
                    or_ = std::clamp(cyskalyr::pow(rf, 0.90f) * 1.12f, 0.0f, 1.0f);
                    og = std::clamp(cyskalyr::pow(gf, 0.98f) * 1.02f, 0.0f, 1.0f);
                    ob = std::clamp(cyskalyr::pow(bf, 1.18f) * 0.82f, 0.0f, 1.0f);
                } else if (preset == ColorGradingPreset::CoolTealOrange) {
                    const f32 lum = 0.2126f * rf + 0.7152f * gf + 0.0722f * bf;
                    or_ = std::clamp(rf * (0.85f + 0.35f * lum), 0.0f, 1.0f);
                    og = std::clamp(gf * 1.02f, 0.0f, 1.0f);
                    ob = std::clamp(bf * (1.20f - 0.35f * lum), 0.0f, 1.0f);
                } else if (preset == ColorGradingPreset::HighContrast) {
                    auto sCurve = [](f32 x) { return x * x * (3.0f - 2.0f * x); };
                    or_ = sCurve(rf);
                    og = sCurve(gf);
                    ob = sCurve(bf);
                }
                const u32 x = b * N + r;
                const usize o = (static_cast<usize>(g) * stripW + x) * 4u;
                px[o + 0u] = static_cast<u8>(std::clamp(or_, 0.0f, 1.0f) * 255.0f + 0.5f);
                px[o + 1u] = static_cast<u8>(std::clamp(og, 0.0f, 1.0f) * 255.0f + 0.5f);
                px[o + 2u] = static_cast<u8>(std::clamp(ob, 0.0f, 1.0f) * 255.0f + 0.5f);
                px[o + 3u] = 255u;
            }
        }
    }
    return createTextureRgba8(stripW, stripH, px, false, false, false, "ColorGradingLut3D");
}

Result<TextureAssetHandle> TextureManager::loadCubeLutFromMemory(std::span<const u8> cubeTextBytes,
                                                                 u32& outLutSize,
                                                                 std::string_view debugName) {
    std::string text(reinterpret_cast<const char*>(cubeTextBytes.data()), cubeTextBytes.size());
    std::istringstream iss(text);
    std::string line;
    u32 N = 0u;
    std::vector<std::array<f32, 3>> entries;
    bool customDomain = false;
    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        ls.imbue(std::locale::classic()); // "0.5" whatever the host's global locale
        if (line.rfind("DOMAIN_MIN", 0) == 0 || line.rfind("DOMAIN_MAX", 0) == 0) {
            const f32 expected = line.rfind("DOMAIN_MIN", 0) == 0 ? 0.0f : 1.0f;
            std::string kw;
            f32 d[3] = {expected, expected, expected};
            ls >> kw >> d[0] >> d[1] >> d[2];
            customDomain = customDomain || d[0] != expected || d[1] != expected || d[2] != expected;
            continue;
        }
        if (line.rfind("LUT_3D_SIZE", 0) == 0) {
            std::string kw;
            u32 parsedN = 0u;
            if (!(ls >> kw >> parsedN) || parsedN < 2u || parsedN > kMaxCubeLutSize) {
                return Result<TextureAssetHandle>::error(
                    StatusCode::InvalidArgument,
                    "Invalid .cube LUT_3D_SIZE (expected 2.." + std::to_string(kMaxCubeLutSize) +
                        ")");
            }
            N = parsedN;
            entries.reserve(static_cast<usize>(N) * N * N);
            continue;
        }
        f32 r = 0.0f, g = 0.0f, b = 0.0f;
        if (ls >> r >> g >> b) {
            if (N != 0u && entries.size() >= static_cast<usize>(N) * N * N) {
                continue; // ignore trailing data beyond N^3 entries
            }
            entries.push_back({r, g, b});
        }
    }
    if (N < 2u || N > kMaxCubeLutSize || entries.size() < static_cast<usize>(N) * N * N) {
        return Result<TextureAssetHandle>::error(StatusCode::InvalidArgument,
                                                 "Invalid .cube 3D LUT file");
    }
    if (customDomain) {
        // The grading pass indexes the LUT with colours in [0, 1]: another input domain would
        // need a remap there. Loaded as it is, the grade is stretched.
        cyveyl::detail::log(LogLevel::Warning,
                            "TextureManager: .cube LUT '%.*s' declares a DOMAIN_MIN/DOMAIN_MAX "
                            "other than [0, 1], which is not applied",
                            static_cast<int>(debugName.size()), debugName.data());
    }
    outLutSize = N;
    const u32 stripW = N * N;
    const u32 stripH = N;
    std::vector<u8> px(static_cast<usize>(stripW) * stripH * 4u, 255u);
    usize idx = 0u;
    // Standard Adobe .cube ordering: R fastest, then G, then B
    for (u32 b = 0u; b < N; ++b) {
        for (u32 g = 0u; g < N; ++g) {
            for (u32 r = 0u; r < N; ++r) {
                const auto& c = entries[idx++];
                const u32 x = b * N + r;
                const usize o = (static_cast<usize>(g) * stripW + x) * 4u;
                px[o + 0u] = static_cast<u8>(std::clamp(c[0], 0.0f, 1.0f) * 255.0f + 0.5f);
                px[o + 1u] = static_cast<u8>(std::clamp(c[1], 0.0f, 1.0f) * 255.0f + 0.5f);
                px[o + 2u] = static_cast<u8>(std::clamp(c[2], 0.0f, 1.0f) * 255.0f + 0.5f);
                px[o + 3u] = 255u;
            }
        }
    }
    return createTextureRgba8(stripW, stripH, px, false, false, false, debugName);
}

} // namespace cyveyl::scene
