#pragma once

#include "cyveyl/core/Types.h"

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cyveyl::rhi {

struct BufferTag {};
struct TextureTag {};
struct SamplerTag {};
struct ShaderTag {};
struct PipelineTag {};
struct AccelerationStructureTag {};
struct QueryPoolTag {};
struct MemoryBlockTag {};

using BufferHandle = Handle<BufferTag>;
using TextureHandle = Handle<TextureTag>;
using SamplerHandle = Handle<SamplerTag>;
using ShaderHandle = Handle<ShaderTag>;
using PipelineHandle = Handle<PipelineTag>;
using AccelerationStructureHandle = Handle<AccelerationStructureTag>;
using QueryPoolHandle = Handle<QueryPoolTag>;
using MemoryBlockHandle = Handle<MemoryBlockTag>;

enum class QueueType : u8 {
    Graphics = 0,
    AsyncCompute = 1,
    Transfer = 2,
};

enum class Format : u32 {
    Undefined = 0,
    R8_UNORM,
    RG8_UNORM,
    RGBA8_UNORM,
    RGBA8_SRGB,
    BGRA8_UNORM,
    BGRA8_SRGB,
    R16_FLOAT,
    RG16_FLOAT,
    RGBA16_FLOAT,
    R32_FLOAT,
    RG32_FLOAT,
    RGBA32_FLOAT,
    R32_UINT,
    RG32_UINT,
    RGBA32_UINT,
    R16_UINT,
    A2B10G10R10_UNORM,
    B10G11R11_UFLOAT,
    BC5_UNORM,
    BC7_UNORM,
    BC7_SRGB,
    ASTC_4x4_UNORM,
    ASTC_4x4_SRGB,
    D32_FLOAT,
    D32_FLOAT_S8_UINT,
    // Block-compressed formats added for Cyngine's neural textures (CyNTC transcoding). BC1 is the
    // RGBA variant (1-bit alpha). Appended: the values above are unchanged.
    BC1_UNORM,
    BC1_SRGB,
    BC2_UNORM,
    BC2_SRGB,
    BC3_UNORM,
    BC3_SRGB,
    BC4_UNORM,
    BC4_SNORM,
    BC5_SNORM,
    BC6H_UFLOAT,
    BC6H_SFLOAT,
    ASTC_6x6_UNORM,
    ASTC_6x6_SRGB,
    ASTC_8x8_UNORM,
    ASTC_8x8_SRGB,
};

// textureCompressionBC (DeviceCapabilities::hasTextureCompressionBc)
[[nodiscard]] constexpr bool isBcFormat(Format format) noexcept {
    switch (format) {
    case Format::BC1_UNORM:
    case Format::BC1_SRGB:
    case Format::BC2_UNORM:
    case Format::BC2_SRGB:
    case Format::BC3_UNORM:
    case Format::BC3_SRGB:
    case Format::BC4_UNORM:
    case Format::BC4_SNORM:
    case Format::BC5_UNORM:
    case Format::BC5_SNORM:
    case Format::BC6H_UFLOAT:
    case Format::BC6H_SFLOAT:
    case Format::BC7_UNORM:
    case Format::BC7_SRGB:
        return true;
    default:
        return false;
    }
}

// textureCompressionASTC_LDR (DeviceCapabilities::hasTextureCompressionAstc)
[[nodiscard]] constexpr bool isAstcFormat(Format format) noexcept {
    switch (format) {
    case Format::ASTC_4x4_UNORM:
    case Format::ASTC_4x4_SRGB:
    case Format::ASTC_6x6_UNORM:
    case Format::ASTC_6x6_SRGB:
    case Format::ASTC_8x8_UNORM:
    case Format::ASTC_8x8_SRGB:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] constexpr bool isCompressedFormat(Format format) noexcept {
    return isBcFormat(format) || isAstcFormat(format);
}

// Texels per block side (square blocks); 1 for uncompressed formats.
[[nodiscard]] constexpr u32 formatBlockExtent(Format format) noexcept {
    switch (format) {
    case Format::ASTC_6x6_UNORM:
    case Format::ASTC_6x6_SRGB:
        return 6u;
    case Format::ASTC_8x8_UNORM:
    case Format::ASTC_8x8_SRGB:
        return 8u;
    default:
        return isCompressedFormat(format) ? 4u : 1u;
    }
}

// Bytes per block; 0 for uncompressed formats.
[[nodiscard]] constexpr u32 formatBlockSizeBytes(Format format) noexcept {
    switch (format) {
    case Format::BC1_UNORM:
    case Format::BC1_SRGB:
    case Format::BC4_UNORM:
    case Format::BC4_SNORM:
        return 8u;
    default:
        return isCompressedFormat(format) ? 16u : 0u;
    }
}

[[nodiscard]] constexpr bool isDepthFormat(Format format) noexcept {
    return format == Format::D32_FLOAT || format == Format::D32_FLOAT_S8_UINT;
}

[[nodiscard]] constexpr bool hasStencilFormat(Format format) noexcept {
    return format == Format::D32_FLOAT_S8_UINT;
}

[[nodiscard]] constexpr u32 formatBytesPerPixel(Format format) noexcept {
    switch (format) {
    case Format::R8_UNORM:
        return 1u;
    case Format::RG8_UNORM:
    case Format::R16_FLOAT:
    case Format::R16_UINT:
        return 2u;
    case Format::RGBA8_UNORM:
    case Format::RGBA8_SRGB:
    case Format::BGRA8_UNORM:
    case Format::BGRA8_SRGB:
    case Format::RG16_FLOAT:
    case Format::R32_FLOAT:
    case Format::R32_UINT:
    case Format::A2B10G10R10_UNORM:
    case Format::B10G11R11_UFLOAT:
    case Format::D32_FLOAT:
        return 4u;
    case Format::D32_FLOAT_S8_UINT:
        return 5u;
    case Format::RGBA16_FLOAT:
    case Format::RG32_FLOAT:
    case Format::RG32_UINT:
        return 8u;
    case Format::RGBA32_FLOAT:
    case Format::RGBA32_UINT:
        return 16u;
    case Format::BC5_UNORM:
    case Format::BC7_UNORM:
    case Format::BC7_SRGB:
    case Format::ASTC_4x4_UNORM:
    case Format::ASTC_4x4_SRGB:
    case Format::BC1_UNORM:
    case Format::BC1_SRGB:
    case Format::BC2_UNORM:
    case Format::BC2_SRGB:
    case Format::BC3_UNORM:
    case Format::BC3_SRGB:
    case Format::BC4_UNORM:
    case Format::BC4_SNORM:
    case Format::BC5_SNORM:
    case Format::BC6H_UFLOAT:
    case Format::BC6H_SFLOAT:
    case Format::ASTC_6x6_UNORM:
    case Format::ASTC_6x6_SRGB:
    case Format::ASTC_8x8_UNORM:
    case Format::ASTC_8x8_SRGB:
    case Format::Undefined:
        return 0u;
    }
    return 0u;
}

[[nodiscard]] constexpr u64 computeTextureMipBytes(Format format, u32 width, u32 height,
                                                   u32 depth = 1u) noexcept {
    const u64 w = width > 0u ? width : 1u;
    const u64 h = height > 0u ? height : 1u;
    const u64 d = depth > 0u ? depth : 1u;
    if (isCompressedFormat(format)) {
        const u64 be = formatBlockExtent(format);
        const u64 blocksX = (w + be - 1ull) / be;
        const u64 blocksY = (h + be - 1ull) / be;
        return blocksX * blocksY * d * static_cast<u64>(formatBlockSizeBytes(format));
    }
    return w * h * d * static_cast<u64>(formatBytesPerPixel(format));
}

enum class MemoryUsage : u8 {
    GpuOnly = 0,
    CpuToGpu,
    GpuToCpu,
};

enum class BufferUsage : u32 {
    None = 0u,
    TransferSrc = 1u << 0,
    TransferDst = 1u << 1,
    Uniform = 1u << 2,
    Storage = 1u << 3,
    Index = 1u << 4,
    Vertex = 1u << 5,
    Indirect = 1u << 6,
    ShaderDeviceAddress = 1u << 7,
    AccelerationStructureBuildInput = 1u << 8,
    AccelerationStructureStorage = 1u << 9,
    MicromapBuildInput = 1u << 10,
    MicromapStorage = 1u << 11,
    ShaderBindingTable = 1u << 12,
};

enum class TextureDimension : u8 {
    Tex2D = 0,
    Tex3D,
    TexCube,
};

enum class TextureUsage : u32 {
    None = 0u,
    TransferSrc = 1u << 0,
    TransferDst = 1u << 1,
    Sampled = 1u << 2,
    Storage = 1u << 3,
    ColorAttachment = 1u << 4,
    DepthStencilAttachment = 1u << 5,
};

enum class TextureLayout : u32 {
    Undefined = 0,
    General,
    ColorAttachment,
    DepthStencilAttachment,
    DepthStencilReadOnly,
    ShaderReadOnly,
    TransferSrc,
    TransferDst,
    PresentSrc,
};

enum class PipelineStage : u64 {
    None = 0ull,
    TopOfPipe = 1ull << 0,
    DrawIndirect = 1ull << 1,
    VertexInput = 1ull << 2,
    VertexShader = 1ull << 3,
    FragmentShader = 1ull << 4,
    EarlyFragmentTests = 1ull << 5,
    LateFragmentTests = 1ull << 6,
    ColorAttachmentOutput = 1ull << 7,
    ComputeShader = 1ull << 8,
    Transfer = 1ull << 9,
    BottomOfPipe = 1ull << 10,
    AllGraphics = 1ull << 11,
    AllCommands = 1ull << 12,
    AccelerationStructureBuild = 1ull << 13,
    RayTracingShader = 1ull << 14,
    TaskShader = 1ull << 15,
    MeshShader = 1ull << 16,
    Host = 1ull << 17,
};

enum class AccessFlags : u64 {
    None = 0ull,
    IndirectCommandRead = 1ull << 0,
    IndexRead = 1ull << 1,
    VertexAttributeRead = 1ull << 2,
    UniformRead = 1ull << 3,
    ShaderRead = 1ull << 4,
    ShaderWrite = 1ull << 5,
    ColorAttachmentRead = 1ull << 6,
    ColorAttachmentWrite = 1ull << 7,
    DepthStencilRead = 1ull << 8,
    DepthStencilWrite = 1ull << 9,
    TransferRead = 1ull << 10,
    TransferWrite = 1ull << 11,
    HostRead = 1ull << 12,
    HostWrite = 1ull << 13,
    MemoryRead = 1ull << 14,
    MemoryWrite = 1ull << 15,
    AccelerationStructureRead = 1ull << 16,
    AccelerationStructureWrite = 1ull << 17,
};

enum class ShaderStage : u32 {
    None = 0u,
    Vertex = 1u << 0,
    Fragment = 1u << 1,
    Compute = 1u << 2,
    Task = 1u << 3,
    Mesh = 1u << 4,
    RayGen = 1u << 5,
    AnyHit = 1u << 6,
    ClosestHit = 1u << 7,
    Miss = 1u << 8,
};

enum class LoadOp : u8 {
    Load = 0,
    Clear,
    DontCare,
};

enum class StoreOp : u8 {
    Store = 0,
    DontCare,
};

enum class CompareOp : u8 {
    Never = 0,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
};

enum class CullMode : u8 {
    None = 0,
    Front,
    Back,
};

enum class FrontFace : u8 {
    CounterClockwise = 0,
    Clockwise,
};

enum class PrimitiveTopology : u8 {
    TriangleList = 0,
    TriangleStrip,
    LineList,
    PointList,
};

enum class FilterMode : u8 {
    Nearest = 0,
    Linear,
};

enum class SamplerAddressMode : u8 {
    Repeat = 0,
    MirroredRepeat,
    ClampToEdge,
};

enum class BlendMode : u8 {
    Opaque = 0,
    AlphaBlend,
    Additive,
    WboitRevealage, // Multiplicative revealage: dst * (1 - src) for McGuire & Bavoil WBOIT
};

} // namespace cyveyl::rhi

namespace cyveyl {

template <>
struct EnableBitmaskOperators<rhi::BufferUsage> : std::true_type {};
template <>
struct EnableBitmaskOperators<rhi::TextureUsage> : std::true_type {};
template <>
struct EnableBitmaskOperators<rhi::PipelineStage> : std::true_type {};
template <>
struct EnableBitmaskOperators<rhi::AccessFlags> : std::true_type {};
template <>
struct EnableBitmaskOperators<rhi::ShaderStage> : std::true_type {};

} // namespace cyveyl

namespace cyveyl::rhi {

CYVEYL_DEFINE_BITMASK_OPS(BufferUsage)
CYVEYL_DEFINE_BITMASK_OPS(TextureUsage)
CYVEYL_DEFINE_BITMASK_OPS(PipelineStage)
CYVEYL_DEFINE_BITMASK_OPS(AccessFlags)
CYVEYL_DEFINE_BITMASK_OPS(ShaderStage)
using ::cyveyl::hasAllFlags;
using ::cyveyl::hasAnyFlag;

struct BufferDesc {
    u64 size = 0ull;
    BufferUsage usage = BufferUsage::Storage | BufferUsage::ShaderDeviceAddress;
    MemoryUsage memory = MemoryUsage::GpuOnly;
    bool registerBindless = true;
    std::string debugName;
};

struct BufferInfo {
    u64 size = 0ull;
    u64 deviceAddress = kInvalidDeviceAddress;
    void* mappedData = nullptr;
    u32 bindlessIndex = kInvalidBindlessIndex;
    BufferUsage usage = BufferUsage::None;
    MemoryUsage memory = MemoryUsage::GpuOnly;
};

struct TextureDesc {
    Extent3D extent{1u, 1u, 1u};
    u32 mipLevels = 1u;
    u32 arrayLayers = 1u;
    Format format = Format::RGBA8_UNORM;
    TextureDimension dimension = TextureDimension::Tex2D;
    TextureUsage usage = TextureUsage::Sampled | TextureUsage::ColorAttachment;
    bool registerBindless = true;
    // MSAA sample count (1, 2, 4 or 8; one of DeviceCapabilities::msaaSampleCounts). A
    // multisampled texture is an attachment only: it never receives a bindless slot.
    u32 sampleCount = 1u;
    std::string debugName;
};

struct TextureInfo {
    Extent3D extent{1u, 1u, 1u};
    u32 mipLevels = 1u;
    u32 arrayLayers = 1u;
    Format format = Format::Undefined;
    TextureDimension dimension = TextureDimension::Tex2D;
    TextureUsage usage = TextureUsage::None;
    u32 sampleCount = 1u;
    u32 bindlessSampledIndex = kInvalidBindlessIndex;
    u32 bindlessStorageIndex = kInvalidBindlessIndex;
    std::vector<u32> bindlessMipStorageIndices;
};

struct SamplerDesc {
    FilterMode minFilter = FilterMode::Linear;
    FilterMode magFilter = FilterMode::Linear;
    FilterMode mipFilter = FilterMode::Linear;
    SamplerAddressMode addressU = SamplerAddressMode::ClampToEdge;
    SamplerAddressMode addressV = SamplerAddressMode::ClampToEdge;
    SamplerAddressMode addressW = SamplerAddressMode::ClampToEdge;
    f32 maxAnisotropy = 1.0f;
    f32 minLod = 0.0f;
    f32 maxLod = 1000.0f;
    std::string debugName;
};

struct ShaderDesc {
    ShaderStage stage = ShaderStage::Compute;
    std::span<const u32> spirv;
    std::string entryPoint = "main";
    std::string debugName;
};

struct ComputePipelineDesc {
    ShaderHandle computeShader{};
    std::string debugName;
    // 0 = driver default. Otherwise requires DeviceCapabilities::hasSubgroupSizeControl and a
    // value in [minSubgroupSize, maxSubgroupSize]; pipeline creation fails explicitly if not.
    u32 requiredSubgroupSize = 0u;
    // VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT (needs hasSubgroupSizeControl).
    bool requireFullSubgroups = false;
};

struct GraphicsPipelineDesc {
    ShaderHandle vertexShader{};
    ShaderHandle taskShader{};
    ShaderHandle meshShader{};
    ShaderHandle fragmentShader{};
    std::vector<Format> colorFormats;
    Format depthFormat = Format::Undefined;
    PrimitiveTopology topology = PrimitiveTopology::TriangleList;
    CullMode cullMode = CullMode::None;
    // Cyngine: a front face shows its vertices clockwise (cross(b - a, c - a) points out of the
    // surface), with Vulkan's native clip space (+Y down).
    FrontFace frontFace = FrontFace::Clockwise;
    bool depthTestEnable = false;
    bool depthWriteEnable = false;
    CompareOp depthCompareOp = CompareOp::GreaterOrEqual; // Reversed-Z default
    BlendMode blendMode = BlendMode::Opaque;
    std::vector<BlendMode> attachmentBlendModes; // Optional per-attachment blend override (requires independentBlend)
    u32 viewMask = 0u;                           // Non-zero enables VK_KHR_multiview (e.g. 0x3u for stereo 2 eyes)
    bool enableFragmentShadingRate = false;      // Enables dynamic VRS (VK_KHR_fragment_shading_rate) when supported
    u32 sampleCount = 1u;                        // MSAA rasterization samples (matches the attachments)
    std::string debugName;
};

struct RayTracingHitGroupDesc {
    ShaderHandle closestHitShader{};
    ShaderHandle anyHitShader{};
};

struct RayTracingPipelineDesc {
    ShaderHandle rayGenShader{};
    std::vector<ShaderHandle> missShaders;
    std::vector<RayTracingHitGroupDesc> hitGroups;
    u32 maxRecursionDepth = 2u;
    std::string debugName;
};

struct MemoryRequirements {
    u64 size = 0ull;
    u64 alignment = 1ull;
    u32 memoryTypeBits = 0u;
};

struct TransientMemoryBlockDesc {
    u64 size = 0ull;
    u64 alignment = 256ull;
    u32 memoryTypeBits = 0u;
    std::string debugName;
};

struct ClearColorValue {
    std::array<f32, 4> rgba{0.0f, 0.0f, 0.0f, 1.0f};
};

struct ClearDepthStencilValue {
    f32 depth = 0.0f; // Reversed-Z clear value
    u32 stencil = 0u;
};

struct OmmEntryInput {
    u32 dataOffset = 0u;
    u16 subdivisionLevel = 0u;
    u16 format = 1u; // 1 = 2-state, 2 = 4-state
};

struct OmmInputDesc {
    bool enabled = false;
    u32 stateMode = 2u; // 2 or 4
    std::vector<u8> micromapArrayData;
    std::vector<OmmEntryInput> entries;
    std::vector<i32> triangleOmmIndices;
};

struct BlasGeometryInput {
    BufferHandle vertexBuffer{};
    u64 vertexOffset = 0ull;
    u32 vertexCount = 0u;
    u32 vertexStride = 12u; // float3 packed positions
    BufferHandle indexBuffer{};
    u64 indexOffset = 0ull;
    u32 triangleCount = 0u;
    bool opaque = true;
    OmmInputDesc omm{};
};

struct BlasDesc {
    std::vector<BlasGeometryInput> geometries;
    bool allowUpdate = false;
    bool preferFastTrace = true;
    std::string debugName;
};

struct ClasClusterInput {
    u32 clusterId = 0u;
    u32 vertexOffset = 0u;   // vertex index offset into vertexBuffer
    u32 vertexCount = 0u;    // vertices in this cluster
    u32 triangleOffset = 0u; // index element offset into indexBuffer (triangleOffset * 3 or byte offset)
    u32 triangleCount = 0u;  // triangles in this cluster
    bool opaque = true;
};

struct ClasBlasDesc {
    BufferHandle vertexBuffer{};
    u32 vertexStride = 16u;
    BufferHandle indexBuffer{};
    u32 indexStrideBytes = 1u; // 1 = 8-bit, 2 = 16-bit, 4 = 32-bit
    std::vector<ClasClusterInput> clusters;
    bool preferFastTrace = true;
    std::string debugName;
};

struct TlasInstanceDesc {
    // 3x4 row-major transform matrix (camera-relative on GPU!)
    std::array<f32, 12> transformRowMajor{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
    };
    u32 instanceCustomIndex = 0u;
    u8 mask = 0xFFu;
    bool forceOpaque = false;
    AccelerationStructureHandle blas{};
};

struct TlasDesc {
    std::vector<TlasInstanceDesc> instances;
    bool allowUpdate = false;
    std::string debugName;
};

} // namespace cyveyl::rhi
