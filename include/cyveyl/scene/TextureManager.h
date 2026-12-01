#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"

#include <array>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cyveyl::scene {

struct TextureAssetTag {};
using TextureAssetHandle = Handle<TextureAssetTag>;

struct Ktx2ImageData {
    rhi::Format format = rhi::Format::Undefined;
    u32 width = 0u;
    u32 height = 0u;
    u32 mipLevels = 1u;
    // Mip levels ordered from finest (mip 0) to coarsest (mip N-1).
    std::vector<std::vector<u8>> mips;
};

struct HdrImageData {
    u32 width = 0u;
    u32 height = 0u;
    std::vector<f32> rgba32f; // width * height * 4 floats (linear HDR radiance)
};

enum class ColorGradingPreset : u8 {
    Neutral = 0,
    WarmFilmic,
    CoolTealOrange,
    HighContrast,
};

struct MipStreamingConfig {
    // Maximum VRAM budget for streamable textures (coarse tail mips remain permanently pinned).
    u64 budgetBytes = 128ull * 1024ull * 1024ull;
    // Maximum mip promotions/rebuilds executed per frame.
    u32 maxUpdatesPerFrame = 8u;
    // Coarsest tail resolution (in pixels, max dimension) always kept resident.
    u32 pinnedTailMaxExtent = 32u;
};

struct TextureStreamingStats {
    u32 totalTextures = 0u;
    u32 streamableTextures = 0u;
    u64 residentBytes = 0ull;
    u64 budgetBytes = 0ull;
    u32 totalPromotions = 0u;
    u32 totalEvictions = 0u;
};

// Bindless PBR Texture Manager with automatic mip generation, native KTX2 v2.0 loading
// (RGBA8 / BC5 / BC7 / ASTC_4x4), and strict-budget LRU Mip Streaming.
class TextureManager {
public:
    explicit TextureManager(rhi::Device& device);
    ~TextureManager();

    TextureManager(const TextureManager&) = delete;
    TextureManager& operator=(const TextureManager&) = delete;

    [[nodiscard]] Status initialize(const MipStreamingConfig& config = {});
    void shutdown();

    void setStreamingConfig(const MipStreamingConfig& config) noexcept {
        config_ = config;
    }

    // Default anisotropic trilinear repeat sampler registered in BindlessHeap.
    [[nodiscard]] u32 defaultPbrSamplerIndex() const noexcept {
        return defaultSamplerIndex_;
    }

    // Uploads an RGBA8 image (sRGB for albedo/emissive, UNORM for normal/ORM) with optional mip chain.
    [[nodiscard]] Result<TextureAssetHandle> createTextureRgba8(
        u32 width, u32 height, std::span<const u8> rgba8Pixels, bool srgb = true,
        bool generateMips = true, bool streamable = true,
        std::string_view debugName = "PbrTexture");

    // Loads a GPU-ready KTX2 v2.0 container (RGBA8, BC5, BC7, ASTC_4x4; supercompression = None).
    [[nodiscard]] Result<TextureAssetHandle> loadKtx2FromMemory(
        std::span<const u8> ktx2Bytes, bool streamable = true,
        std::string_view debugName = "Ktx2Texture");
    [[nodiscard]] Result<TextureAssetHandle> loadKtx2FromFile(
        const std::filesystem::path& path, bool streamable = true);

    // Pure CPU KTX2 v2.0 container helpers (zero external dependencies; usable offline & in tests).
    [[nodiscard]] static Result<Ktx2ImageData> parseKtx2(std::span<const u8> bytes);
    [[nodiscard]] static Result<std::vector<u8>> writeKtx2ToMemory(const Ktx2ImageData& img);

    // Radiance `.hdr` (RGBE) environment map loader/writer & GPU RGBA16F equirectangular upload (v0.5)
    [[nodiscard]] static Result<HdrImageData> parseRadianceHdr(std::span<const u8> bytes);
    [[nodiscard]] static Result<std::vector<u8>> writeRadianceHdrToMemory(const HdrImageData& img);
    [[nodiscard]] Result<TextureAssetHandle> loadHdrEnvironmentFromMemory(
        std::span<const u8> hdrBytes, std::string_view debugName = "HdrEnvironment");
    [[nodiscard]] Result<TextureAssetHandle> loadHdrEnvironmentFromFile(
        const std::filesystem::path& path);
    [[nodiscard]] Result<TextureAssetHandle> createProceduralHdrEnvironment(
        u32 width = 256u, u32 height = 128u, std::array<f32, 3> sunDir = {-0.4f, 0.4f, 0.72f}, // Cyngine axes (+Z up)
        std::array<f32, 3> sunColor = {12.0f, 10.5f, 8.5f},
        std::array<f32, 3> skyColor = {0.35f, 0.65f, 1.35f},
        std::array<f32, 3> groundColor = {0.18f, 0.14f, 0.11f});

    // 3D Color Grading LUT (stored as (N*N) x N RGBA8_UNORM 2D strip for universal bindless sampling)
    [[nodiscard]] Result<TextureAssetHandle> createColorGradingLut(
        u32 lutSize = 16u, ColorGradingPreset preset = ColorGradingPreset::WarmFilmic);
    [[nodiscard]] Result<TextureAssetHandle> loadCubeLutFromMemory(
        std::span<const u8> cubeTextBytes, u32& outLutSize,
        std::string_view debugName = "ColorGradingLut");

    // Requests a desired top mip level (0 = full resolution, larger = coarser) for a streamable texture.
    void requestTargetTopMip(TextureAssetHandle handle, u32 targetTopMip, u64 frameIndex);

    // Consumes GPU Mip-Feedback buffer (indexed by bindless sampled texture slot, 0xFFFFFFFF = unseen)
    // and updates streaming requests for all matching streamable textures. Returns count of textures updated.
    // The slot index is the stable bindlessIndex() of the texture asset (it never changes across
    // streaming promotions/evictions), so feedback written by any in-flight frame stays valid.
    [[nodiscard]] u32 applyGpuMipFeedback(std::span<const u32> minMipPerBindlessSlot,
                                          u64 frameIndex);

    // Single per-frame entry point for the renderer: applies the GPU mip-feedback readback (may be
    // empty when no readback is available this frame) then runs updateMipStreaming(frameIndex).
    // Returns the number of GPU residency updates performed. Never blocks on the GPU: replaced
    // textures are retired (GPU-safe deferred destruction) behind the stable bindless slot.
    [[nodiscard]] Result<u32> processMipFeedbackFrame(std::span<const u32> minMipPerBindlessSlot,
                                                      u64 frameIndex);

    // Enforces strict VRAM budget via LRU eviction of high-res mips and promotes requested mips.
    // Returns number of GPU texture residency updates performed this frame.
    [[nodiscard]] Result<u32> updateMipStreaming(u64 frameIndex);

    // Query the bindless sampled texture index. The index is STABLE for the lifetime of the
    // texture asset: mip streaming promotions/evictions swap the texture bound behind the same
    // bindless slot, so materials may cache it once.
    [[nodiscard]] u32 bindlessIndex(TextureAssetHandle handle) const noexcept;
    [[nodiscard]] u32 currentTopMip(TextureAssetHandle handle) const noexcept;
    [[nodiscard]] u32 totalMipCount(TextureAssetHandle handle) const noexcept;
    [[nodiscard]] u64 residentBytes(TextureAssetHandle handle) const noexcept;
    [[nodiscard]] TextureStreamingStats streamingStats() const noexcept;

    // Built-in procedural PBR texture generators (useful for tests, fallbacks & sandbox showcase).
    [[nodiscard]] Result<TextureAssetHandle> createCheckerboardAlbedo(
        u32 size = 256u, u32 cells = 8u, std::array<u8, 4> colorA = {230, 230, 235, 255},
        std::array<u8, 4> colorB = {48, 82, 168, 255}, bool streamable = true);
    [[nodiscard]] Result<TextureAssetHandle> createProceduralNormalMap(
        u32 size = 256u, f32 bumpStrength = 2.0f, bool streamable = true);
    [[nodiscard]] Result<TextureAssetHandle> createProceduralOrmMap(
        u32 size = 256u, f32 baseRoughness = 0.35f, f32 baseMetallic = 0.0f,
        bool streamable = true);
    [[nodiscard]] Result<TextureAssetHandle> createAlphaCutoutMask(
        u32 size = 128u, std::array<u8, 3> leafRgb = {56, 148, 48}, bool streamable = false);

private:
    struct ManagedTexture {
        Ktx2ImageData source;
        rhi::TextureHandle gpuTexture{};
        // Stable bindless sampled slot (reserved via Device::reserveSampledTextureSlot()).
        u32 bindlessSampledIndex = kInvalidBindlessIndex;
        bool ownsReservedSlot = false;
        u32 currentTopMip = 0u;
        u32 requestedTopMip = 0u;
        u32 pinnedTailTopMip = 0u;
        u64 residentBytes = 0ull;
        u64 lastUsedFrame = 0ull;
        bool streamable = false;
        std::string debugName;
    };

    [[nodiscard]] Status rebuildTextureAtTopMip(ManagedTexture& tex, u32 newTopMip);
    void releaseManagedTexture(ManagedTexture& tex);
    [[nodiscard]] u64 computeBytesFromTopMip(const Ktx2ImageData& src, u32 topMip) const noexcept;
    [[nodiscard]] u32 computePinnedTailTopMip(const Ktx2ImageData& src) const noexcept;

    rhi::Device& device_;
    MipStreamingConfig config_{};
    rhi::SamplerHandle defaultSampler_{};
    u32 defaultSamplerIndex_ = kInvalidBindlessIndex;
    std::vector<ManagedTexture> textures_;
    u32 totalPromotions_ = 0u;
    u32 totalEvictions_ = 0u;
    // Set when the device cannot reserve / write stable sampled slots (fallback path).
    bool stableSlotsUnsupported_ = false;
};

} // namespace cyveyl::scene
