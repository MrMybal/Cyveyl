#pragma once

#include "cyveyl/rhi/CommandList.h"
#include "rhi/vulkan/VulkanDevice.h"

#include <vector>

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

    // The first recording error (invalid handle, command the device cannot run), Ok without one.
    // From then on the list records nothing, and Device::submit() returns the error instead of
    // submitting a list that lacks a draw, a copy or a barrier.
    [[nodiscard]] const Status& recordingError() const noexcept {
        return recordingError_;
    }

    // The host recorded into vkCommandBuffer(): what Cyveyl had bound is unknown now.
    void invalidateBoundState() noexcept override {
        graphicsBindlessBound_ = false;
        computeBindlessBound_ = false;
        rtBindlessBound_ = false;
    }

    void pipelineBarrier(const BarrierBatch& batch) override;
    void beginRendering(const RenderingInfo& info) override;
    void endRendering() override;

    void setViewport(const Viewport& viewport) override;
    void setScissor(const Rect2D& scissor) override;
    void setFragmentShadingRate(u32 fragmentWidth, u32 fragmentHeight) override;

    void bindGraphicsPipeline(PipelineHandle pipeline) override;
    void bindComputePipeline(PipelineHandle pipeline) override;
    void bindRayTracingPipeline(PipelineHandle pipeline) override;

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
    void traceRays(PipelineHandle pipeline, u32 width, u32 height, u32 depth = 1u) override;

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
    void writeBreadcrumb(u32 markerId) override;

private:
    void writeBreadcrumbValue(u32 markerId, bool afterAllPriorWork);
    void finalizeBreadcrumbs();
    // Keeps the first error and logs it once.
    void fail(StatusCode code, const char* command, const char* what);
    [[nodiscard]] bool failed() const noexcept {
        return recordingError_.code != StatusCode::Ok;
    }

    VulkanDevice& device_;
    CommandBatch batch_{};
    bool ended_ = false;
    Status recordingError_{};
    // Last marker passed to writeBreadcrumb() in this command list (0 = none).
    u32 lastBreadcrumb_ = 0u;
    // Reused per-call scratch storage (no heap allocation per barrier / beginRendering once warm).
    std::vector<VkMemoryBarrier2> scratchMemoryBarriers_;
    std::vector<VkBufferMemoryBarrier2> scratchBufferBarriers_;
    std::vector<VkImageMemoryBarrier2> scratchImageBarriers_;
    std::vector<VkRenderingAttachmentInfo> scratchColorAttachments_;
    bool graphicsBindlessBound_ = false;
    bool computeBindlessBound_ = false;
    bool rtBindlessBound_ = false;
};

} // namespace cyveyl::rhi::vk
