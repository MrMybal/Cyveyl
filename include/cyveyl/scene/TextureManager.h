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
    // Hysteresis, in frames, so that textures competing for the budget do not swap their mips
    // every frame: a texture requested within this many frames is never evicted to make room for
    // another one, and the GPU feedback has to keep asking for a coarser mip for this many frames
    // before the finer ones are dropped. Needs frame indices that advance.
    u32 hysteresisFrames = 8u;
};

// Cyngine (CyNTC neural textures): the mips of a texture produced by the host (neural decoding,
// transcoding to BCn / ASTC) instead of uploaded from CPU data. The streaming calls it whenever it
// (re)builds the texture at a new top mip.
struct TextureMipRequest {
    // A new texture (Sampled | TransferDst, every mip in TextureLayout::Undefined) holding the
    // resident mips: its mip i is the source mip (topMip + i), for i < mipCount.
    rhi::TextureHandle texture{};
    u32 topMip = 0u;
    u32 mipCount = 0u;
    rhi::Format format = rhi::Format::Undefined;
    u32 width = 0u;  // source mip 0
    u32 height = 0u;
    u64 userData = 0ull; // ProvidedTextureDesc::userData
};

class TextureMipProvider {
public:
    virtual ~TextureMipProvider() = default;
    // Writes every mip of `request.texture` and leaves it in TextureLayout::ShaderReadOnly before
    // returning, its work complete (e.g. interop::runOnQueue: a decode into a buffer then
    // copyBufferToTexture, or a copy from the host's own image). Called on the thread calling
    // TextureManager (creation, updateMipStreaming / processMipFeedbackFrame). An error keeps the
    // previous resident mips.
    [[nodiscard]] virtual Status provideMips(rhi::Device& device,
                                             const TextureMipRequest& request) = 0;
};

struct ProvidedTextureDesc {
    rhi::Format format = rhi::Format::RGBA8_UNORM;
    u32 width = 0u;
    u32 height = 0u;
    u32 mipLevels = 1u; // full chain: 1 + floor(log2(max(width, height)))
    u64 userData = 0ull;
};

// A texture whose mips the host loads on demand (createTextureTail): it starts with its coarse
// mips only, the host adds finer ones (addFinerMips) and drops them (dropFinerMips).
struct HostMipTextureDesc {
    rhi::Format format = rhi::Format::RGBA8_UNORM;
    u32 width = 0u;  // mip 0
    u32 height = 0u;
    u32 mipLevels = 1u; // the full chain, mip 0 included
    u32 firstMip = 0u;  // the finest mip given
    // Mips [firstMip, mipLevels), finest first, each exactly the bytes of its level.
    std::vector<std::span<const u8>> mips;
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
// (RGBA8, BC1-BC7, ASTC 4x4 / 6x6 / 8x8), and strict-budget LRU Mip Streaming. The mips of a
// streamable texture come from its CPU source, or from a host TextureMipProvider.
// CPU memory: a streamable texture keeps its source (every mip, it is rebuilt from it at another
// top mip); a texture created with streamable = false keeps nothing of its pixels once they are
// on the GPU. A host that keeps the bytes itself passes streamable = false, or provides the mips
// (createProvidedTexture).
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

    // Loads a GPU-ready KTX2 v2.0 container (RGBA8, BC1-BC7, ASTC 4x4 / 6x6 / 8x8;
    // supercompression = None).
    [[nodiscard]] Result<TextureAssetHandle> loadKtx2FromMemory(
        std::span<const u8> ktx2Bytes, bool streamable = true,
        std::string_view debugName = "Ktx2Texture");
    [[nodiscard]] Result<TextureAssetHandle> loadKtx2FromFile(
        const std::filesystem::path& path, bool streamable = true);

    // A texture from GPU-ready mips, finest first (RGBA8, BC1-BC7, ASTC): what
    // loadKtx2FromMemory() makes once the container is parsed.
    [[nodiscard]] Result<TextureAssetHandle> createTextureFromMips(
        Ktx2ImageData image, bool streamable = true, std::string_view debugName = "MipTexture");

    // Gives a texture other mips (its file changed). Size, format and mip count may
    // differ. The handle stays, and bindlessIndex() too wherever the device reserves stable
    // slots; elsewhere the index follows the new texture and has to be read again. The previous
    // GPU texture is retired: frames in flight may still sample it. On error the texture keeps
    // what it had. Not for a texture whose mips come from a TextureMipProvider.
    [[nodiscard]] Status replaceTextureMips(TextureAssetHandle handle, Ktx2ImageData image);

    // Destroys one texture. Its GPU texture is retired, its bindless slot released, its
    // CPU source freed. The handle, and every copy of it, is refused from now on; its place
    // serves a later texture under another generation. A material that still names the bindless
    // index samples the device's fallback texture (black) until another texture takes the slot,
    // then that texture: change the materials first. Returns false for a handle that is not (or
    // no longer) a texture of this manager.
    bool destroyTexture(TextureAssetHandle handle);
    [[nodiscard]] bool isTextureAlive(TextureAssetHandle handle) const noexcept;

    // Mips loaded on demand by the host. Cyveyl keeps none of their bytes, never streams these
    // textures itself (budget, feedback, hysteresis are the host's) and never waits for the GPU:
    // each call copies its bytes to a staging buffer and records the GPU work, which runs after
    // the frames already submitted. The texture keeps its bindless index; it samples the device's
    // fallback (black) until its first mips are on the GPU (isTextureReady), then the mips the
    // last completed call left. readTextureMipFeedback() (Renderer) gives the mip each slot wants.
    //
    // Creates the texture from its coarse mips [desc.firstMip, desc.mipLevels).
    [[nodiscard]] Result<TextureAssetHandle> createTextureTail(
        const HostMipTextureDesc& desc, std::string_view debugName = "HostMipTexture");
    // Adds the mips [firstMip, finest mip held): `mips` holds them, finest first. The GPU keeps
    // the mips it has (copied on the GPU into the new texture).
    [[nodiscard]] Status addFinerMips(TextureAssetHandle handle, u32 firstMip,
                                      std::span<const std::span<const u8>> mips);
    // Keeps only the mips [keepFromMip, mipLevels); the memory of the others comes back once
    // the frames that sampled them completed.
    [[nodiscard]] Status dropFinerMips(TextureAssetHandle handle, u32 keepFromMip);
    // True when the GPU work of every call on this texture completed and its result is what the
    // texture samples (checks it first, like pollTextureUploads()).
    [[nodiscard]] bool isTextureReady(TextureAssetHandle handle);
    // The finest mip the texture will hold once its calls completed (currentTopMip() is the one
    // it samples now).
    [[nodiscard]] u32 targetTopMip(TextureAssetHandle handle) const noexcept;
    // Makes the textures whose GPU work completed the ones sampled, retires the ones they
    // replace. processMipFeedbackFrame() calls it; returns how many textures changed.
    u32 pollTextureUploads();

    // Pure CPU KTX2 v2.0 container helpers (zero external dependencies; usable offline & in tests).
    // A texture whose mips the host provides (TextureMipProvider, not owned: it outlives the
    // texture). Streamed like the others under the same budget when `streamable`.
    [[nodiscard]] Result<TextureAssetHandle> createProvidedTexture(
        const ProvidedTextureDesc& desc, TextureMipProvider& provider, bool streamable = true,
        std::string_view debugName = "ProvidedTexture");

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
    // A coarser request is applied by the next updateMipStreaming() (no hysteresis: the host
    // decided, unlike the per-frame GPU feedback).
    void requestTargetTopMip(TextureAssetHandle handle, u32 targetTopMip, u64 frameIndex);

    // Consumes GPU Mip-Feedback buffer (indexed by bindless sampled texture slot, 0xFFFFFFFF = unseen)
    // and updates streaming requests for all matching streamable textures. Returns count of textures updated.
    // The slot index is the stable bindlessIndex() of the texture asset (it never changes across
    // streaming promotions/evictions), so feedback written by any in-flight frame stays valid.
    // The span has to cover the slots of every streamable texture (a texture beyond it gets no
    // feedback: warned once). A finer mip is requested at once, a coarser one after
    // MipStreamingConfig::hysteresisFrames frames of coarser feedback.
    [[nodiscard]] u32 applyGpuMipFeedback(std::span<const u32> minMipPerBindlessSlot,
                                          u64 frameIndex);

    // Single per-frame entry point for the renderer: applies the GPU mip-feedback readback (may be
    // empty when no readback is available this frame) then runs updateMipStreaming(frameIndex).
    // Returns the number of GPU residency updates performed. Never blocks on the GPU: replaced
    // textures are retired (GPU-safe deferred destruction) behind the stable bindless slot.
    [[nodiscard]] Result<u32> processMipFeedbackFrame(std::span<const u32> minMipPerBindlessSlot,
                                                      u64 frameIndex);

    // Enforces strict VRAM budget via LRU eviction of high-res mips and promotes requested mips.
    // Only textures left unrequested for MipStreamingConfig::hysteresisFrames frames are evicted;
    // a request that still does not fit gets the finest mip that does.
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
        Ktx2ImageData source; // with a provider: format, extent and mip count only
        TextureMipProvider* provider = nullptr;
        u64 providerUserData = 0ull;
        rhi::TextureHandle gpuTexture{};
        // Stable bindless sampled slot (reserved via Device::reserveSampledTextureSlot()).
        u32 bindlessSampledIndex = kInvalidBindlessIndex;
        bool ownsReservedSlot = false;
        u32 currentTopMip = 0u;
        u32 requestedTopMip = 0u;
        u32 pinnedTailTopMip = 0u;
        u64 residentBytes = 0ull;
        u64 lastUsedFrame = 0ull;
        // The GPU feedback asks for a coarser mip than the resident one: the demotion waits for
        // demotionFrame and goes to the finest mip asked for meanwhile (requestedTopMip).
        bool demotionDeferred = false;
        u64 demotionFrame = 0ull;
        bool streamable = false;
        std::string debugName;
        // The handle of the texture in this place; another one after destroyTexture().
        u32 generation = 1u;
        bool destroyed = false;
        // createTextureTail(): GPU textures recorded by the host calls, oldest first, each
        // sampled once its timeline value completed (gpuTexture is the one sampled now).
        struct HostMipChange {
            rhi::TextureHandle texture{};
            u32 topMip = 0u;
            u64 graphicsTimeline = 0ull;
        };
        bool hostMips = false;
        std::vector<HostMipChange> hostChanges;
    };

    [[nodiscard]] Status recordHostMipChange(ManagedTexture& tex, u32 newTopMip,
                                             std::span<const std::span<const u8>> newMips);
    bool pollHostMipChanges(ManagedTexture& tex);

    // Puts a texture in a place left by destroyTexture(), or in a new one.
    [[nodiscard]] TextureAssetHandle insertTexture(ManagedTexture&& entry);

    [[nodiscard]] Status rebuildTextureAtTopMip(ManagedTexture& tex, u32 newTopMip);
    void releaseManagedTexture(ManagedTexture& tex);
    [[nodiscard]] u64 computeBytesFromTopMip(const Ktx2ImageData& src, u32 topMip) const noexcept;
    [[nodiscard]] u32 computePinnedTailTopMip(const Ktx2ImageData& src) const noexcept;

    rhi::Device& device_;
    MipStreamingConfig config_{};
    rhi::SamplerHandle defaultSampler_{};
    u32 defaultSamplerIndex_ = kInvalidBindlessIndex;
    std::vector<ManagedTexture> textures_;
    std::vector<u32> freeSlots_; // places of destroyed textures
    u32 totalPromotions_ = 0u;
    u32 totalEvictions_ = 0u;
    // Set when the device cannot reserve / write stable sampled slots (fallback path).
    bool stableSlotsUnsupported_ = false;
    bool feedbackSpanWarned_ = false;
};

} // namespace cyveyl::scene
