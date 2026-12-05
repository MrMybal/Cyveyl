#pragma once

#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Resources.h"

#include <string_view>
#include <type_traits>
#include <vector>

namespace cyveyl::rhi {

struct MemoryBarrierDesc {
    PipelineStage srcStage = PipelineStage::None;
    AccessFlags srcAccess = AccessFlags::None;
    PipelineStage dstStage = PipelineStage::None;
    AccessFlags dstAccess = AccessFlags::None;
};

struct BufferBarrierDesc {
    BufferHandle buffer{};
    PipelineStage srcStage = PipelineStage::None;
    AccessFlags srcAccess = AccessFlags::None;
    PipelineStage dstStage = PipelineStage::None;
    AccessFlags dstAccess = AccessFlags::None;
    u64 offset = 0ull;
    u64 size = ~0ull;
};

struct TextureBarrierDesc {
    TextureHandle texture{};
    PipelineStage srcStage = PipelineStage::None;
    AccessFlags srcAccess = AccessFlags::None;
    PipelineStage dstStage = PipelineStage::None;
    AccessFlags dstAccess = AccessFlags::None;
    TextureLayout oldLayout = TextureLayout::Undefined;
    TextureLayout newLayout = TextureLayout::General;
    u32 baseMipLevel = 0u;
    u32 mipLevelCount = 1u;
    u32 baseArrayLayer = 0u;
    u32 arrayLayerCount = 1u;
};

struct BarrierBatch {
    std::vector<MemoryBarrierDesc> memoryBarriers;
    std::vector<BufferBarrierDesc> bufferBarriers;
    std::vector<TextureBarrierDesc> textureBarriers;

    [[nodiscard]] bool empty() const noexcept {
        return memoryBarriers.empty() && bufferBarriers.empty() && textureBarriers.empty();
    }

    void clear() noexcept {
        memoryBarriers.clear();
        bufferBarriers.clear();
        textureBarriers.clear();
    }
};

struct RenderingAttachment {
    TextureHandle texture{};
    TextureLayout layout = TextureLayout::ColorAttachment;
    LoadOp loadOp = LoadOp::Clear;
    StoreOp storeOp = StoreOp::Store;
    ClearColorValue clearColor{};
    ClearDepthStencilValue clearDepthStencil{};
    // Multisampled attachment only: single-sampled texture resolved at the end of the rendering.
    // Color: average of the samples (declared to the graph as a color attachment write). Depth:
    // sample 0 (declared with writeTexture(ColorAttachmentOutput, ColorAttachmentWrite,
    // DepthStencilAttachment): Vulkan runs every resolve in the color attachment output stage).
    TextureHandle resolveTexture{};
};

struct RenderingInfo {
    Rect2D renderArea{};
    std::vector<RenderingAttachment> colorAttachments;
    bool hasDepthAttachment = false;
    RenderingAttachment depthAttachment{};
    u32 viewMask = 0u; // Non-zero enables VK_KHR_multiview (e.g. 0x3u for stereo rendering)
};

struct BufferTextureCopyRegion {
    u64 bufferOffset = 0ull;
    u32 bufferRowLength = 0u;
    u32 bufferImageHeight = 0u;
    u32 mipLevel = 0u;
    u32 baseArrayLayer = 0u;
    u32 layerCount = 1u;
    Offset3D textureOffset{};
    Extent3D textureExtent{};
};

class CommandList {
public:
    virtual ~CommandList() = default;

    [[nodiscard]] virtual QueueType queueType() const noexcept = 0;

    virtual void pipelineBarrier(const BarrierBatch& batch) = 0;

    virtual void beginRendering(const RenderingInfo& info) = 0;
    virtual void endRendering() = 0;

    virtual void setViewport(const Viewport& viewport) = 0;
    virtual void setScissor(const Rect2D& scissor) = 0;
    virtual void setFragmentShadingRate(u32 fragmentWidth, u32 fragmentHeight) = 0;

    virtual void bindGraphicsPipeline(PipelineHandle pipeline) = 0;
    virtual void bindComputePipeline(PipelineHandle pipeline) = 0;
    virtual void bindRayTracingPipeline(PipelineHandle pipeline) = 0;

    virtual void pushConstants(const void* data, u32 sizeBytes, u32 offsetBytes = 0u) = 0;

    // Pushes a whole struct. Pointers are excluded so that pushConstants(&pc, sizeof(pc)) selects
    // the (data, size) overload above instead of silently pushing the pointer value at offset
    // sizeof(pc).
    template <typename T>
        requires(!std::is_pointer_v<T>)
    void pushConstants(const T& value, u32 offsetBytes = 0u) {
        pushConstants(&value, static_cast<u32>(sizeof(T)), offsetBytes);
    }

    virtual void draw(u32 vertexCount, u32 instanceCount = 1u, u32 firstVertex = 0u,
                      u32 firstInstance = 0u) = 0;
    virtual void drawIndexed(u32 indexCount, u32 instanceCount = 1u, u32 firstIndex = 0u,
                             i32 vertexOffset = 0, u32 firstInstance = 0u) = 0;
    virtual void drawIndirect(BufferHandle argsBuffer, u64 offset, u32 drawCount,
                              u32 stride = 16u) = 0;
    virtual void drawIndirectCount(BufferHandle argsBuffer, u64 argsOffset,
                                   BufferHandle countBuffer, u64 countOffset, u32 maxDrawCount,
                                   u32 stride = 16u) = 0;
    virtual void drawMeshTasks(u32 groupCountX, u32 groupCountY = 1u, u32 groupCountZ = 1u) = 0;
    virtual void drawMeshTasksIndirectCount(BufferHandle argsBuffer, u64 argsOffset,
                                            BufferHandle countBuffer, u64 countOffset,
                                            u32 maxDrawCount, u32 stride = 12u) = 0;
    virtual void bindIndexBuffer(BufferHandle buffer, u64 offset = 0ull,
                                 bool indexType16 = false) = 0;

    virtual void dispatch(u32 groupCountX, u32 groupCountY = 1u, u32 groupCountZ = 1u) = 0;
    virtual void dispatchIndirect(BufferHandle buffer, u64 offset = 0ull) = 0;
    virtual void traceRays(PipelineHandle pipeline, u32 width, u32 height, u32 depth = 1u) = 0;

    virtual void fillBuffer(BufferHandle dst, u64 offset, u64 sizeBytes, u32 value) = 0;
    virtual void copyBuffer(BufferHandle src, BufferHandle dst, u64 sizeBytes,
                            u64 srcOffset = 0ull, u64 dstOffset = 0ull) = 0;
    virtual void copyBufferToTexture(BufferHandle src, TextureHandle dst,
                                     TextureLayout dstLayout,
                                     const BufferTextureCopyRegion& region) = 0;
    virtual void copyTextureToBuffer(TextureHandle src, TextureLayout srcLayout,
                                     BufferHandle dst,
                                     const BufferTextureCopyRegion& region) = 0;
    virtual void clearColorTexture(TextureHandle texture, TextureLayout layout,
                                   const ClearColorValue& color) = 0;

    virtual void resetQueryPool(QueryPoolHandle pool, u32 firstQuery, u32 queryCount) = 0;
    virtual void writeTimestamp(QueryPoolHandle pool, PipelineStage stage, u32 queryIndex) = 0;

    virtual void beginDebugLabel(std::string_view label,
                                 const std::array<f32, 4>& color = {0.2f, 0.6f, 1.0f, 1.0f}) = 0;
    virtual void endDebugLabel() = 0;
    virtual void writeBreadcrumb(u32 markerId) = 0;

    // Commands recorded into this command list behind Cyveyl's back (Cyngine: native render-graph
    // passes, cyveyl/interop/VulkanInterop.h): forget the pipelines and descriptor sets Cyveyl
    // bound, so that its next commands bind them again.
    virtual void invalidateBoundState() noexcept = 0;
};

} // namespace cyveyl::rhi
