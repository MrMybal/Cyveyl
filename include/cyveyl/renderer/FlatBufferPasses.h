#pragma once

// Cyngine (neural rendering): render-graph passes between Cyveyl's textures and flat FP32
// buffers, the form the neural libraries read and write (one element of 1 to 4 floats per pixel).
//
// Flat buffer layout: `components` 32-bit floats per pixel, pixels row-major, top row first
// (pixel (x, y) at bufferOffsetBytes + (y * width + x) * components * 4). The buffer is a
// storage buffer of the bindless heap (BufferDesc::registerBindless, the default).
//
// Each output component is computed from ONE input value (FlatComponent):
//   texture -> buffer: input = the texel (r, g, b, a), output = the buffer element;
//   buffer -> texture: input = the buffer element, output = the texel (r, g, b, a).
// Conversions of conventions (signs, UV <-> pixels, centimetres -> metres, reversed-Z depth ->
// linear depth) are scale / bias / reciprocal settings of these components; the conventions of
// Cyveyl's own images are written where those images are exposed (FrameBlackboard).
//
// Textures are 2D, mip 0. The texture -> buffer pass reads the texture as a sampled image
// (ShaderReadOnly layout, DepthStencilReadOnly for a depth format: the format is the one of the
// description given to the render graph); the buffer -> texture pass writes it as a storage image
// (General layout; formats the shader can write without a declared format: RGBA16F, RG16F, R32F,
// RGBA32F, R16F, RG32F...). Integer formats are refused (texels are floats), and so is a
// converted range ending beyond 4 GiB in the buffer. Both run on the Graphics or the
// AsyncCompute queue.

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/graph/RenderGraph.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <array>
#include <filesystem>
#include <string>

namespace cyveyl::renderer {

enum class FlatOp : u8 {
    Affine = 0,     // v * scale + bias
    Reciprocal = 1, // scale / v + bias; v == 0 gives bias
};

struct FlatComponent {
    static constexpr u8 kZero = 4u; // source: the value 0 (with Affine: the constant `bias`)

    u8 source = 0u; // input component 0..3, or kZero
    FlatOp op = FlatOp::Affine;
    f32 scale = 1.0f;
    f32 bias = 0.0f;

    [[nodiscard]] static constexpr FlatComponent channel(u8 c, f32 scale = 1.0f,
                                                         f32 bias = 0.0f) noexcept {
        return {c, FlatOp::Affine, scale, bias};
    }
    [[nodiscard]] static constexpr FlatComponent constant(f32 value) noexcept {
        return {kZero, FlatOp::Affine, 1.0f, value};
    }
    [[nodiscard]] static constexpr FlatComponent reciprocal(u8 c, f32 numerator,
                                                            f32 bias = 0.0f) noexcept {
        return {c, FlatOp::Reciprocal, numerator, bias};
    }
};

using FlatMap = std::array<FlatComponent, 4>;

// Output component i = input component i.
[[nodiscard]] constexpr FlatMap flatIdentity() noexcept {
    return {FlatComponent::channel(0), FlatComponent::channel(1), FlatComponent::channel(2),
            FlatComponent::channel(3)};
}

struct TextureToBufferDesc {
    graph::RgTextureHandle texture{};
    graph::RgBufferHandle buffer{};
    u64 bufferOffsetBytes = 0ull; // multiple of 4
    u32 components = 4u;          // floats per pixel in the buffer: 1, 2, 3 or 4
    FlatMap map = flatIdentity(); // the first `components` entries are used
    Extent2D extent{};            // pixels converted, from the top-left corner
};

struct BufferToTextureDesc {
    graph::RgBufferHandle buffer{};
    u64 bufferOffsetBytes = 0ull;
    u32 components = 4u;          // floats per pixel in the buffer: 1, 2, 3 or 4
    graph::RgTextureHandle texture{};
    FlatMap map = flatIdentity(); // texel channel c = map[c] of the buffer element
    Extent2D extent{};
};

class FlatBufferPasses {
public:
    // Loads the two compute pipelines (precompiled SPIR-V FlatBufferToBuffer/ToTexture.cs.spv,
    // compiled at build time). The ShaderSystem and the device must outlive this object.
    [[nodiscard]] Status initialize(rhi::Device& device, shader::ShaderSystem& shaderSystem,
                                    const std::filesystem::path& shaderSourceRoot,
                                    const std::filesystem::path& precompiledSpvDir);
    void shutdown() noexcept;
    [[nodiscard]] bool isInitialized() const noexcept {
        return device_ != nullptr;
    }

    // Each returns the pass index; the pass declares its reads and writes (compute stage).
    // The description is checked when the pass runs: an invalid one records nothing.
    u32 addTextureToBuffer(graph::RenderGraph& rg, std::string name, const TextureToBufferDesc& desc,
                           rhi::QueueType queue = rhi::QueueType::Graphics) const;
    u32 addBufferToTexture(graph::RenderGraph& rg, std::string name, const BufferToTextureDesc& desc,
                           rhi::QueueType queue = rhi::QueueType::Graphics) const;

    FlatBufferPasses() = default;
    ~FlatBufferPasses();
    FlatBufferPasses(const FlatBufferPasses&) = delete;
    FlatBufferPasses& operator=(const FlatBufferPasses&) = delete;

private:
    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle toBuffer_{};
    rhi::PipelineHandle toTexture_{};
};

} // namespace cyveyl::renderer
