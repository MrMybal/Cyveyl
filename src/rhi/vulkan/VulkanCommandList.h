#pragma once

#include "cyveyl/rhi/CommandList.h"
#include "rhi/vulkan/VulkanDevice.h"

namespace cyveyl::rhi::vk {

class VulkanCommandList final : public CommandList {
public:
    VulkanCommandList(VulkanDevice& device, CommandBatch batch);
    ~VulkanCommandList() override;

    [[nodiscard]] QueueType queueType() const noexcept override {
        return batch_.queueType;
    }

    [[nodiscard]] VkCommandBuffer vkCommandBuffer() const noexcept {
        return batch_.cmd;
    }

    [[nodiscard]] CommandBatch takeBatch() noexcept {
        CommandBatch out = batch_;
        batch_ = CommandBatch{};
        ended_ = true;
        return out;
    }

    [[nodiscard]] Status endRecording();

    void pipelineBarrier(const BarrierBatch& batch) override;
    void beginRendering(const RenderingInfo& info) override;
    void endRendering() override;

    void setViewport(const Viewport& viewport) override;
    void setScissor(const Rect2D& scissor) override;

    void bindGraphicsPipeline(PipelineHandle pipeline) override;
    void bindComputePipeline(PipelineHandle pipeline) override;

    void pushConstants(const void* data, u32 sizeBytes, u32 offsetBytes = 0u) override;

    void draw(u32 vertexCount, u32 instanceCount = 1u, u32 firstVertex = 0u,
              u32 firstInstance = 0u) override;
    void drawIndexed(u32 indexCount, u32 instanceCount = 1u, u32 firstIndex = 0u,
                     i32 vertexOffset = 0, u32 firstInstance = 0u) override;
    void drawIndirect(BufferHandle argsBuffer, u64 offset, u32 drawCount,
                      u32 stride = 16u) override;
    void drawIndirectCount(BufferHandle argsBuffer, u64 argsOffset, BufferHandle countBuffer,
                           u64 countOffset, u32 maxDrawCount, u32 stride = 16u) override;
    void drawMeshTasks(u32 groupCountX, u32 groupCountY = 1u, u32 groupCountZ = 1u) override;
    void drawMeshTasksIndirectCount(BufferHandle argsBuffer, u64 argsOffset,
                                    BufferHandle countBuffer, u64 countOffset, u32 maxDrawCount,
                                    u32 stride = 12u) override;
    void bindIndexBuffer(BufferHandle buffer, u64 offset = 0ull,
                         bool indexType16 = false) override;

    void dispatch(u32 groupCountX, u32 groupCountY = 1u, u32 groupCountZ = 1u) override;
    void dispatchIndirect(BufferHandle buffer, u64 offset = 0ull) override;

    void fillBuffer(BufferHandle dst, u64 offset, u64 sizeBytes, u32 value) override;
    void copyBuffer(BufferHandle src, BufferHandle dst, u64 sizeBytes,
                    u64 srcOffset = 0ull, u64 dstOffset = 0ull) override;
    void copyBufferToTexture(BufferHandle src, TextureHandle dst, TextureLayout dstLayout,
                             const BufferTextureCopyRegion& region) override;
    void copyTextureToBuffer(TextureHandle src, TextureLayout srcLayout, BufferHandle dst,
                             const BufferTextureCopyRegion& region) override;
    void clearColorTexture(TextureHandle texture, TextureLayout layout,
                           const ClearColorValue& color) override;

    void resetQueryPool(QueryPoolHandle pool, u32 firstQuery, u32 queryCount) override;
    void writeTimestamp(QueryPoolHandle pool, PipelineStage stage, u32 queryIndex) override;

    void beginDebugLabel(std::string_view label,
                         const std::array<f32, 4>& color = {0.2f, 0.6f, 1.0f, 1.0f}) override;
    void endDebugLabel() override;

private:
    VulkanDevice& device_;
    CommandBatch batch_{};
    bool ended_ = false;
    bool graphicsBindlessBound_ = false;
    bool computeBindlessBound_ = false;
};

} // namespace cyveyl::rhi::vk
