#include "cyveyl/renderer/FlatBufferPasses.h"

#include "cyveyl/core/Log.h"

#include <cstring>

namespace cyveyl::renderer {

namespace {

struct FlatComponentGpu {
    u32 source = 0u;
    u32 op = 0u;
    f32 scale = 1.0f;
    f32 bias = 0.0f;
};

// Matches FlatConvertPush in shaders/cyveyl/interop/FlatBuffer.slang.
struct FlatConvertPushGpu {
    u32 textureIndex = 0u;
    u32 bufferIndex = 0u;
    u32 bufferOffsetBytes = 0u;
    u32 components = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    FlatComponentGpu map[4]{};
};
static_assert(sizeof(FlatConvertPushGpu) == 96u);
static_assert(sizeof(FlatConvertPushGpu) <= rhi::kMaxPushConstantBytes);

void fillMap(FlatConvertPushGpu& pc, const FlatMap& map) noexcept {
    for (usize i = 0u; i < 4u; ++i) {
        pc.map[i].source = map[i].source <= FlatComponent::kZero ? map[i].source : FlatComponent::kZero;
        pc.map[i].op = static_cast<u32>(map[i].op);
        pc.map[i].scale = map[i].scale;
        pc.map[i].bias = map[i].bias;
    }
}

// The shaders read and write the texture as float4: integer formats are refused.
constexpr bool isIntegerFormat(rhi::Format format) noexcept {
    return format == rhi::Format::R32_UINT || format == rhi::Format::RG32_UINT ||
           format == rhi::Format::RGBA32_UINT || format == rhi::Format::R16_UINT;
}

// Layout a texture is sampled with: depth textures are registered in the bindless heap with the
// depth read-only layout, every other one with ShaderReadOnly.
constexpr rhi::TextureLayout sampledLayout(rhi::Format format) noexcept {
    return rhi::isDepthFormat(format) ? rhi::TextureLayout::DepthStencilReadOnly
                                      : rhi::TextureLayout::ShaderReadOnly;
}

// Checks what the pass needs once the graph resolved the resources; false records nothing.
// `declaredFormat` is the format the graph knew when the pass declared its accesses.
bool resolve(rhi::Device& device, const char* what, rhi::TextureHandle texture, bool storage,
             rhi::Format declaredFormat, rhi::BufferHandle buffer, u64 offset, u32 components,
             Extent2D extent, FlatConvertPushGpu& pc) {
    auto fail = [&](const char* why) {
        cyveyl::detail::log(LogLevel::Error, "%s: %s, nothing recorded", what, why);
        return false;
    };
    if (components < 1u || components > 4u) {
        return fail("components must be 1 to 4");
    }
    if ((offset & 3ull) != 0ull || offset > 0xFFFFFFFFull) {
        return fail("bufferOffsetBytes must be a multiple of 4 below 4 GiB");
    }
    if (extent.width == 0u || extent.height == 0u) {
        return fail("empty extent");
    }
    auto ti = device.textureInfo(texture);
    auto bi = device.bufferInfo(buffer);
    if (!ti || !bi) {
        return fail("invalid texture or buffer");
    }
    if (ti.value().extent.width < extent.width || ti.value().extent.height < extent.height) {
        return fail("extent larger than the texture");
    }
    if (isIntegerFormat(ti.value().format)) {
        return fail("integer texture formats are not supported (texels are read as floats)");
    }
    if (!storage && sampledLayout(ti.value().format) != sampledLayout(declaredFormat)) {
        // The read layout was chosen from the description given to the graph
        return fail("texture format differs from the one given to the render graph");
    }
    const u64 needed = offset + u64(extent.width) * extent.height * components * 4ull;
    if (bi.value().size < needed) {
        return fail("buffer too small for the extent");
    }
    if (needed > (1ull << 32u)) {
        return fail("the converted range must end below 4 GiB (32-bit offsets in the shader)");
    }
    pc.textureIndex = storage ? ti.value().bindlessStorageIndex : ti.value().bindlessSampledIndex;
    pc.bufferIndex = bi.value().bindlessIndex;
    if (pc.textureIndex == kInvalidBindlessIndex || pc.bufferIndex == kInvalidBindlessIndex) {
        return fail(storage ? "texture without Storage usage or buffer not in the bindless heap"
                            : "texture without Sampled usage or buffer not in the bindless heap");
    }
    pc.bufferOffsetBytes = static_cast<u32>(offset);
    pc.components = components;
    pc.width = extent.width;
    pc.height = extent.height;
    return true;
}

} // namespace

FlatBufferPasses::~FlatBufferPasses() {
    shutdown();
}

Status FlatBufferPasses::initialize(rhi::Device& device, shader::ShaderSystem& shaderSystem,
                                    const std::filesystem::path& shaderSourceRoot,
                                    const std::filesystem::path& precompiledSpvDir) {
    shutdown();
    auto load = [&](const char* key, const char* entry, const char* spv) {
        shader::ShaderCompileRequest req{};
        req.sourcePath = shaderSourceRoot / "cyveyl/interop/FlatBuffer.slang";
        req.entryPoint = entry;
        req.stage = rhi::ShaderStage::Compute;
        req.precompiledSpirvPath = precompiledSpvDir / spv;
        return shaderSystem.registerShader(key, req);
    };
    auto csToBuffer = load("Cyveyl.FlatBufferToBufferCS", "csTextureToFlatBuffer",
                           "FlatBufferToBuffer.cs.spv");
    auto csToTexture = load("Cyveyl.FlatBufferToTextureCS", "csFlatBufferToTexture",
                            "FlatBufferToTexture.cs.spv");
    if (!csToBuffer || !csToTexture) {
        return Status::error(StatusCode::ShaderCompileFailed,
                             "FlatBufferPasses: cannot load FlatBuffer.slang");
    }
    auto pToBuffer = device.createComputePipeline({csToBuffer.value(), "Cyveyl.Pipeline.FlatToBuffer"});
    auto pToTexture =
        device.createComputePipeline({csToTexture.value(), "Cyveyl.Pipeline.FlatToTexture"});
    if (!pToBuffer || !pToTexture) {
        if (pToBuffer) {
            device.destroyPipeline(pToBuffer.value());
        }
        if (pToTexture) {
            device.destroyPipeline(pToTexture.value());
        }
        return Status::error(StatusCode::PipelineCreationFailed,
                             "FlatBufferPasses: compute pipeline creation failed");
    }
    device_ = &device;
    toBuffer_ = pToBuffer.value();
    toTexture_ = pToTexture.value();
    return Status::ok();
}

void FlatBufferPasses::shutdown() noexcept {
    if (device_ != nullptr) {
        device_->destroyPipeline(toBuffer_);
        device_->destroyPipeline(toTexture_);
    }
    device_ = nullptr;
    toBuffer_ = {};
    toTexture_ = {};
}

u32 FlatBufferPasses::addTextureToBuffer(graph::RenderGraph& rg, std::string name,
                                         const TextureToBufferDesc& desc,
                                         rhi::QueueType queue) const {
    rhi::Device* device = device_;
    const rhi::PipelineHandle pipeline = toBuffer_;
    const rhi::Format format = rg.textureFormat(desc.texture);
    return rg.addPass(
        std::move(name), queue,
        [&desc, format](graph::PassBuilder& b) {
            b.readTexture(desc.texture, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderRead, sampledLayout(format));
            b.writeBuffer(desc.buffer, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
        },
        [device, pipeline, desc, format](const graph::RenderGraphContext& ctx,
                                         rhi::CommandList& cmd) {
            FlatConvertPushGpu pc{};
            if (device == nullptr ||
                !resolve(*device, "FlatBufferPasses::addTextureToBuffer", ctx.texture(desc.texture),
                         false, format, ctx.buffer(desc.buffer), desc.bufferOffsetBytes,
                         desc.components, desc.extent, pc)) {
                return;
            }
            fillMap(pc, desc.map);
            cmd.bindComputePipeline(pipeline);
            cmd.pushConstants(pc);
            cmd.dispatch((desc.extent.width + 7u) / 8u, (desc.extent.height + 7u) / 8u, 1u);
        });
}

u32 FlatBufferPasses::addBufferToTexture(graph::RenderGraph& rg, std::string name,
                                         const BufferToTextureDesc& desc,
                                         rhi::QueueType queue) const {
    rhi::Device* device = device_;
    const rhi::PipelineHandle pipeline = toTexture_;
    return rg.addPass(
        std::move(name), queue,
        [&desc](graph::PassBuilder& b) {
            b.readBuffer(desc.buffer, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeTexture(desc.texture, rhi::PipelineStage::ComputeShader,
                           rhi::AccessFlags::ShaderWrite, rhi::TextureLayout::General);
        },
        [device, pipeline, desc](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            FlatConvertPushGpu pc{};
            if (device == nullptr ||
                !resolve(*device, "FlatBufferPasses::addBufferToTexture", ctx.texture(desc.texture),
                         true, rhi::Format::Undefined, ctx.buffer(desc.buffer),
                         desc.bufferOffsetBytes, desc.components, desc.extent, pc)) {
                return;
            }
            fillMap(pc, desc.map);
            cmd.bindComputePipeline(pipeline);
            cmd.pushConstants(pc);
            cmd.dispatch((desc.extent.width + 7u) / 8u, (desc.extent.height + 7u) / 8u, 1u);
        });
}

} // namespace cyveyl::renderer
