#include "rhi/vulkan/VulkanCommandList.h"

#include "cyveyl/core/Log.h"

#include <algorithm>
#include <string>

namespace cyveyl::rhi::vk {

VulkanCommandList::VulkanCommandList(VulkanDevice& device, CommandBatch batch)
    : device_(device), batch_(batch) {}

VulkanCommandList::~VulkanCommandList() {
    if (batch_.pool != VK_NULL_HANDLE) {
        // A failed list may have stopped inside a render pass: it is reset without being ended.
        if (!ended_ && !failed()) {
            vkEndCommandBuffer(batch_.cmd);
            ended_ = true;
        }
        device_.releaseCommandBatch(batch_);
        batch_ = CommandBatch{};
    }
}

void VulkanCommandList::fail(StatusCode code, const char* command, const char* what) {
    if (failed()) {
        return;
    }
    recordingError_ = Status::error(code, std::string("CommandList::") + command + ": " + what);
    cyveyl::detail::log(LogLevel::Error, "%s (the command list will not be submitted)",
                        recordingError_.message.c_str());
}

Status VulkanCommandList::endRecording() {
    if (ended_) {
        return Status::ok();
    }
    finalizeBreadcrumbs();
    const VkResult res = vkEndCommandBuffer(batch_.cmd);
    ended_ = true;
    if (res != VK_SUCCESS) {
        return vkErrorStatus(StatusCode::InternalError, res, "vkEndCommandBuffer");
    }
    return Status::ok();
}

void VulkanCommandList::pipelineBarrier(const BarrierBatch& batch) {
    if (failed()) {
        return;
    }
    if (batch.empty()) {
        return;
    }

    auto& memBarriers = scratchMemoryBarriers_;
    auto& bufBarriers = scratchBufferBarriers_;
    auto& imgBarriers = scratchImageBarriers_;
    memBarriers.clear();
    bufBarriers.clear();
    imgBarriers.clear();
    for (const auto& mb : batch.memoryBarriers) {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        b.srcStageMask = toVkStage2(mb.srcStage);
        b.srcAccessMask = toVkAccess2(mb.srcAccess);
        b.dstStageMask = toVkStage2(mb.dstStage);
        b.dstAccessMask = toVkAccess2(mb.dstAccess);
        memBarriers.push_back(b);
    }

    for (const auto& bb : batch.bufferBarriers) {
        const VulkanBuffer* buf = device_.getBuffer(bb.buffer);
        // Dropping the barrier alone would leave what follows unsynchronized.
        if (buf == nullptr) {
            fail(StatusCode::NotFound, "pipelineBarrier", "invalid BufferHandle");
            return;
        }
        VkBufferMemoryBarrier2 b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        b.srcStageMask = toVkStage2(bb.srcStage);
        b.srcAccessMask = toVkAccess2(bb.srcAccess);
        b.dstStageMask = toVkStage2(bb.dstStage);
        b.dstAccessMask = toVkAccess2(bb.dstAccess);
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.buffer = buf->buffer;
        b.offset = bb.offset;
        b.size = (bb.size == ~0ull) ? VK_WHOLE_SIZE : bb.size;
        bufBarriers.push_back(b);
    }

    for (const auto& tb : batch.textureBarriers) {
        const VulkanTexture* tex = device_.getTexture(tb.texture);
        if (tex == nullptr) {
            fail(StatusCode::NotFound, "pipelineBarrier", "invalid TextureHandle");
            return;
        }
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = toVkStage2(tb.srcStage);
        b.srcAccessMask = toVkAccess2(tb.srcAccess);
        b.dstStageMask = toVkStage2(tb.dstStage);
        b.dstAccessMask = toVkAccess2(tb.dstAccess);
        b.oldLayout = toVkImageLayout(tb.oldLayout);
        b.newLayout = toVkImageLayout(tb.newLayout);
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = tex->image;
        b.subresourceRange.aspectMask = toVkAspectMask(tex->info.format, true);
        b.subresourceRange.baseMipLevel = tb.baseMipLevel;
        b.subresourceRange.levelCount = tb.mipLevelCount;
        b.subresourceRange.baseArrayLayer = tb.baseArrayLayer;
        b.subresourceRange.layerCount = tb.arrayLayerCount;
        imgBarriers.push_back(b);
    }

    VkDependencyInfo depInfo{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    depInfo.memoryBarrierCount = static_cast<u32>(memBarriers.size());
    depInfo.pMemoryBarriers = memBarriers.empty() ? nullptr : memBarriers.data();
    depInfo.bufferMemoryBarrierCount = static_cast<u32>(bufBarriers.size());
    depInfo.pBufferMemoryBarriers = bufBarriers.empty() ? nullptr : bufBarriers.data();
    depInfo.imageMemoryBarrierCount = static_cast<u32>(imgBarriers.size());
    depInfo.pImageMemoryBarriers = imgBarriers.empty() ? nullptr : imgBarriers.data();

    vkCmdPipelineBarrier2(batch_.cmd, &depInfo);
}

void VulkanCommandList::beginRendering(const RenderingInfo& info) {
    if (failed()) {
        return;
    }
    if (info.viewMask != 0u && !device_.capabilities().hasMultiview) {
        fail(StatusCode::UnsupportedFeature, "beginRendering", "viewMask needs multiview");
        return;
    }
    auto& colorAttachments = scratchColorAttachments_;
    colorAttachments.clear();
    for (const auto& ca : info.colorAttachments) {
        const VulkanTexture* tex = device_.getTexture(ca.texture);
        if (tex == nullptr) {
            fail(StatusCode::NotFound, "beginRendering", "invalid color attachment TextureHandle");
            return;
        }
        VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        att.imageView = tex->view;
        att.imageLayout = toVkImageLayout(ca.layout);
        att.loadOp = toVkLoadOp(ca.loadOp);
        att.storeOp = toVkStoreOp(ca.storeOp);
        att.clearValue.color.float32[0] = ca.clearColor.rgba[0];
        att.clearValue.color.float32[1] = ca.clearColor.rgba[1];
        att.clearValue.color.float32[2] = ca.clearColor.rgba[2];
        att.clearValue.color.float32[3] = ca.clearColor.rgba[3];
        if (ca.resolveTexture.valid()) {
            const VulkanTexture* resolveTex = device_.getTexture(ca.resolveTexture);
            if (resolveTex == nullptr) {
                fail(StatusCode::NotFound, "beginRendering", "invalid color resolve TextureHandle");
                return;
            }
            att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            att.resolveImageView = resolveTex->view;
            att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        colorAttachments.push_back(att);
    }

    VkRenderingAttachmentInfo depthAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    const VkRenderingAttachmentInfo* pDepth = nullptr;
    const VkRenderingAttachmentInfo* pStencil = nullptr;
    if (info.hasDepthAttachment) {
        const VulkanTexture* tex = device_.getTexture(info.depthAttachment.texture);
        if (tex == nullptr) {
            fail(StatusCode::NotFound, "beginRendering", "invalid depth attachment TextureHandle");
            return;
        }
        depthAttachment.imageView = tex->view;
        depthAttachment.imageLayout = toVkImageLayout(info.depthAttachment.layout);
        depthAttachment.loadOp = toVkLoadOp(info.depthAttachment.loadOp);
        depthAttachment.storeOp = toVkStoreOp(info.depthAttachment.storeOp);
        depthAttachment.clearValue.depthStencil.depth =
            info.depthAttachment.clearDepthStencil.depth;
        depthAttachment.clearValue.depthStencil.stencil =
            info.depthAttachment.clearDepthStencil.stencil;
        if (info.depthAttachment.resolveTexture.valid()) {
            const VulkanTexture* resolveTex = device_.getTexture(info.depthAttachment.resolveTexture);
            if (resolveTex == nullptr) {
                fail(StatusCode::NotFound, "beginRendering", "invalid depth resolve TextureHandle");
                return;
            }
            // SAMPLE_ZERO: the only depth resolve mode every Vulkan 1.2 device supports
            depthAttachment.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            depthAttachment.resolveImageView = resolveTex->view;
            depthAttachment.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        }
        pDepth = &depthAttachment;
        // Combined depth/stencil formats (D32S8): graphics pipelines declare
        // stencilAttachmentFormat, so the stencil aspect must be bound too (same view & ops).
        if (hasStencilFormat(tex->info.format)) {
            pStencil = &depthAttachment;
        }
    }

    VkRenderingInfo renderInfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
    renderInfo.renderArea.offset.x = info.renderArea.offset.x;
    renderInfo.renderArea.offset.y = info.renderArea.offset.y;
    renderInfo.renderArea.extent.width = info.renderArea.extent.width;
    renderInfo.renderArea.extent.height = info.renderArea.extent.height;
    renderInfo.layerCount = 1u;
    renderInfo.viewMask = info.viewMask;
    renderInfo.colorAttachmentCount = static_cast<u32>(colorAttachments.size());
    renderInfo.pColorAttachments = colorAttachments.empty() ? nullptr : colorAttachments.data();
    renderInfo.pDepthAttachment = pDepth;
    renderInfo.pStencilAttachment = pStencil;

    vkCmdBeginRendering(batch_.cmd, &renderInfo);
}

void VulkanCommandList::endRendering() {
    if (failed()) {
        return;
    }
    vkCmdEndRendering(batch_.cmd);
}

void VulkanCommandList::setViewport(const Viewport& viewport) {
    if (failed()) {
        return;
    }
    VkViewport vp{};
    vp.x = viewport.x;
    vp.y = viewport.y;
    vp.width = viewport.width;
    vp.height = viewport.height;
    vp.minDepth = viewport.minDepth;
    vp.maxDepth = viewport.maxDepth;
    vkCmdSetViewport(batch_.cmd, 0u, 1u, &vp);
}

void VulkanCommandList::setScissor(const Rect2D& scissor) {
    if (failed()) {
        return;
    }
    VkRect2D rect{};
    rect.offset.x = scissor.offset.x;
    rect.offset.y = scissor.offset.y;
    rect.extent.width = scissor.extent.width;
    rect.extent.height = scissor.extent.height;
    vkCmdSetScissor(batch_.cmd, 0u, 1u, &rect);
}

void VulkanCommandList::setFragmentShadingRate(u32 fragmentWidth, u32 fragmentHeight) {
    if (failed()) {
        return;
    }
    if (!device_.capabilities().hasFragmentShadingRate || vkCmdSetFragmentShadingRateKHR == nullptr) {
        return;
    }
    VkExtent2D fragSize{};
    fragSize.width = (fragmentWidth >= 4u) ? 4u : ((fragmentWidth >= 2u) ? 2u : 1u);
    fragSize.height = (fragmentHeight >= 4u) ? 4u : ((fragmentHeight >= 2u) ? 2u : 1u);
    if (fragSize.width == 4u && fragSize.height == 1u) fragSize.width = 2u;
    if (fragSize.height == 4u && fragSize.width == 1u) fragSize.height = 2u;
    const VkFragmentShadingRateCombinerOpKHR ops[2] = {
        VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
        VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
    };
    vkCmdSetFragmentShadingRateKHR(batch_.cmd, &fragSize, ops);
}

void VulkanCommandList::bindGraphicsPipeline(PipelineHandle pipeline) {
    if (failed()) {
        return;
    }
    const VulkanPipeline* p = device_.getPipeline(pipeline);
    if (p == nullptr) {
        fail(StatusCode::NotFound, "bindGraphicsPipeline", "invalid PipelineHandle");
        return;
    }
    if (p->bindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        fail(StatusCode::InvalidArgument, "bindGraphicsPipeline", "not a graphics pipeline");
        return;
    }
    vkCmdBindPipeline(batch_.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeline);
    if (!graphicsBindlessBound_) {
        const VkDescriptorSet set = device_.bindGlobalDescriptorSet(batch_);
        vkCmdBindDescriptorSets(batch_.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                device_.globalPipelineLayout(), kBindlessDescriptorSetIndex, 1u,
                                &set, 0u, nullptr);
        graphicsBindlessBound_ = true;
    }
}

void VulkanCommandList::bindComputePipeline(PipelineHandle pipeline) {
    if (failed()) {
        return;
    }
    const VulkanPipeline* p = device_.getPipeline(pipeline);
    if (p == nullptr) {
        fail(StatusCode::NotFound, "bindComputePipeline", "invalid PipelineHandle");
        return;
    }
    if (p->bindPoint != VK_PIPELINE_BIND_POINT_COMPUTE) {
        fail(StatusCode::InvalidArgument, "bindComputePipeline", "not a compute pipeline");
        return;
    }
    vkCmdBindPipeline(batch_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    if (!computeBindlessBound_) {
        const VkDescriptorSet set = device_.bindGlobalDescriptorSet(batch_);
        vkCmdBindDescriptorSets(batch_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                device_.globalPipelineLayout(), kBindlessDescriptorSetIndex, 1u,
                                &set, 0u, nullptr);
        computeBindlessBound_ = true;
    }
}

void VulkanCommandList::bindRayTracingPipeline(PipelineHandle pipeline) {
    if (failed()) {
        return;
    }
    const VulkanPipeline* p = device_.getPipeline(pipeline);
    if (p == nullptr) {
        fail(StatusCode::NotFound, "bindRayTracingPipeline", "invalid PipelineHandle");
        return;
    }
    if (p->bindPoint != VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
        fail(StatusCode::InvalidArgument, "bindRayTracingPipeline", "not a ray tracing pipeline");
        return;
    }
    vkCmdBindPipeline(batch_.cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, p->pipeline);
    if (!rtBindlessBound_) {
        const VkDescriptorSet set = device_.bindGlobalDescriptorSet(batch_);
        vkCmdBindDescriptorSets(batch_.cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                                device_.globalPipelineLayout(), kBindlessDescriptorSetIndex, 1u,
                                &set, 0u, nullptr);
        rtBindlessBound_ = true;
    }
}

void VulkanCommandList::pushConstants(const void* data, u32 sizeBytes, u32 offsetBytes) {
    if (failed()) {
        return;
    }
    if (data == nullptr || offsetBytes > kMaxPushConstantBytes ||
        sizeBytes > kMaxPushConstantBytes - offsetBytes) {
        fail(StatusCode::InvalidArgument, "pushConstants",
             "null data or range beyond kMaxPushConstantBytes");
        return;
    }
    vkCmdPushConstants(batch_.cmd, device_.globalPipelineLayout(), VK_SHADER_STAGE_ALL, offsetBytes,
                       sizeBytes, data);
}

void VulkanCommandList::draw(u32 vertexCount, u32 instanceCount, u32 firstVertex,
                             u32 firstInstance) {
    if (failed()) {
        return;
    }
    vkCmdDraw(batch_.cmd, vertexCount, instanceCount, firstVertex, firstInstance);
}

void VulkanCommandList::drawIndexed(u32 indexCount, u32 instanceCount, u32 firstIndex,
                                    i32 vertexOffset, u32 firstInstance) {
    if (failed()) {
        return;
    }
    vkCmdDrawIndexed(batch_.cmd, indexCount, instanceCount, firstIndex, vertexOffset,
                     firstInstance);
}

void VulkanCommandList::drawIndirect(BufferHandle argsBuffer, u64 offset, u32 drawCount,
                                     u32 stride) {
    if (failed()) {
        return;
    }
    const VulkanBuffer* buf = device_.getBuffer(argsBuffer);
    if (buf == nullptr) {
        fail(StatusCode::NotFound, "drawIndirect", "invalid BufferHandle");
        return;
    }
    vkCmdDrawIndirect(batch_.cmd, buf->buffer, offset, drawCount, stride);
}

void VulkanCommandList::drawIndirectCount(BufferHandle argsBuffer, u64 argsOffset,
                                          BufferHandle countBuffer, u64 countOffset,
                                          u32 maxDrawCount, u32 stride) {
    if (failed()) {
        return;
    }
    const VulkanBuffer* args = device_.getBuffer(argsBuffer);
    const VulkanBuffer* cnt = device_.getBuffer(countBuffer);
    if (args == nullptr || cnt == nullptr) {
        fail(StatusCode::NotFound, "drawIndirectCount", "invalid BufferHandle");
        return;
    }
    vkCmdDrawIndirectCount(batch_.cmd, args->buffer, argsOffset, cnt->buffer, countOffset,
                           maxDrawCount, stride);
}

void VulkanCommandList::drawMeshTasks(u32 groupCountX, u32 groupCountY, u32 groupCountZ) {
    if (failed()) {
        return;
    }
    if (vkCmdDrawMeshTasksEXT == nullptr) {
        fail(StatusCode::UnsupportedFeature, "drawMeshTasks", "VK_EXT_mesh_shader is not enabled");
        return;
    }
    vkCmdDrawMeshTasksEXT(batch_.cmd, groupCountX, groupCountY, groupCountZ);
}

void VulkanCommandList::drawMeshTasksIndirectCount(BufferHandle argsBuffer, u64 argsOffset,
                                                   BufferHandle countBuffer, u64 countOffset,
                                                   u32 maxDrawCount, u32 stride) {
    if (failed()) {
        return;
    }
    if (vkCmdDrawMeshTasksIndirectCountEXT == nullptr) {
        fail(StatusCode::UnsupportedFeature, "drawMeshTasksIndirectCount",
             "VK_EXT_mesh_shader is not enabled");
        return;
    }
    const VulkanBuffer* args = device_.getBuffer(argsBuffer);
    const VulkanBuffer* cnt = device_.getBuffer(countBuffer);
    if (args == nullptr || cnt == nullptr) {
        fail(StatusCode::NotFound, "drawMeshTasksIndirectCount", "invalid BufferHandle");
        return;
    }
    vkCmdDrawMeshTasksIndirectCountEXT(batch_.cmd, args->buffer, argsOffset, cnt->buffer,
                                       countOffset, maxDrawCount, stride);
}

void VulkanCommandList::bindIndexBuffer(BufferHandle buffer, u64 offset, bool indexType16) {
    if (failed()) {
        return;
    }
    const VulkanBuffer* buf = device_.getBuffer(buffer);
    if (buf == nullptr) {
        fail(StatusCode::NotFound, "bindIndexBuffer", "invalid BufferHandle");
        return;
    }
    vkCmdBindIndexBuffer(batch_.cmd, buf->buffer, offset,
                         indexType16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
}

void VulkanCommandList::dispatch(u32 groupCountX, u32 groupCountY, u32 groupCountZ) {
    if (failed()) {
        return;
    }
    vkCmdDispatch(batch_.cmd, groupCountX, groupCountY, groupCountZ);
}

void VulkanCommandList::dispatchIndirect(BufferHandle buffer, u64 offset) {
    if (failed()) {
        return;
    }
    const VulkanBuffer* buf = device_.getBuffer(buffer);
    if (buf == nullptr) {
        fail(StatusCode::NotFound, "dispatchIndirect", "invalid BufferHandle");
        return;
    }
    vkCmdDispatchIndirect(batch_.cmd, buf->buffer, offset);
}

void VulkanCommandList::traceRays(PipelineHandle pipeline, u32 width, u32 height, u32 depth) {
    if (failed()) {
        return;
    }
    if (vkCmdTraceRaysKHR == nullptr) {
        fail(StatusCode::UnsupportedFeature, "traceRays",
             "VK_KHR_ray_tracing_pipeline is not enabled");
        return;
    }
    const VulkanPipeline* p = device_.getPipeline(pipeline);
    if (p == nullptr) {
        fail(StatusCode::NotFound, "traceRays", "invalid PipelineHandle");
        return;
    }
    if (p->bindPoint != VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
        fail(StatusCode::InvalidArgument, "traceRays", "not a ray tracing pipeline");
        return;
    }
    vkCmdTraceRaysKHR(batch_.cmd, &p->sbtRayGen, &p->sbtMiss, &p->sbtHit, &p->sbtCallable, width,
                      height, depth);
}

void VulkanCommandList::fillBuffer(BufferHandle dst, u64 offset, u64 sizeBytes, u32 value) {
    if (failed()) {
        return;
    }
    const VulkanBuffer* d = device_.getBuffer(dst);
    if (d == nullptr) {
        fail(StatusCode::NotFound, "fillBuffer", "invalid BufferHandle");
        return;
    }
    vkCmdFillBuffer(batch_.cmd, d->buffer, offset, (sizeBytes == ~0ull) ? VK_WHOLE_SIZE : sizeBytes,
                    value);
}

void VulkanCommandList::copyBuffer(BufferHandle src, BufferHandle dst, u64 sizeBytes,
                                   u64 srcOffset, u64 dstOffset) {
    if (failed()) {
        return;
    }
    const VulkanBuffer* s = device_.getBuffer(src);
    const VulkanBuffer* d = device_.getBuffer(dst);
    if (s == nullptr || d == nullptr) {
        fail(StatusCode::NotFound, "copyBuffer", "invalid BufferHandle");
        return;
    }
    VkBufferCopy2 region{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
    region.srcOffset = srcOffset;
    region.dstOffset = dstOffset;
    region.size = sizeBytes;

    VkCopyBufferInfo2 info{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
    info.srcBuffer = s->buffer;
    info.dstBuffer = d->buffer;
    info.regionCount = 1u;
    info.pRegions = &region;
    vkCmdCopyBuffer2(batch_.cmd, &info);
}

void VulkanCommandList::copyBufferToTexture(BufferHandle src, TextureHandle dst,
                                            TextureLayout dstLayout,
                                            const BufferTextureCopyRegion& region) {
    if (failed()) {
        return;
    }
    const VulkanBuffer* s = device_.getBuffer(src);
    const VulkanTexture* d = device_.getTexture(dst);
    if (s == nullptr || d == nullptr) {
        fail(StatusCode::NotFound, "copyBufferToTexture", "invalid BufferHandle or TextureHandle");
        return;
    }

    VkBufferImageCopy2 copy{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
    copy.bufferOffset = region.bufferOffset;
    copy.bufferRowLength = region.bufferRowLength;
    copy.bufferImageHeight = region.bufferImageHeight;
    copy.imageSubresource.aspectMask = toVkAspectMask(d->info.format, false);
    copy.imageSubresource.mipLevel = region.mipLevel;
    copy.imageSubresource.baseArrayLayer = region.baseArrayLayer;
    copy.imageSubresource.layerCount = region.layerCount;
    copy.imageOffset = {region.textureOffset.x, region.textureOffset.y, region.textureOffset.z};
    copy.imageExtent = {
        region.textureExtent.width > 0u ? region.textureExtent.width : d->info.extent.width,
        region.textureExtent.height > 0u ? region.textureExtent.height : d->info.extent.height,
        region.textureExtent.depth > 0u ? region.textureExtent.depth : d->info.extent.depth,
    };

    VkCopyBufferToImageInfo2 info{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
    info.srcBuffer = s->buffer;
    info.dstImage = d->image;
    info.dstImageLayout = toVkImageLayout(dstLayout);
    info.regionCount = 1u;
    info.pRegions = &copy;
    vkCmdCopyBufferToImage2(batch_.cmd, &info);
}

void VulkanCommandList::copyTextureToBuffer(TextureHandle src, TextureLayout srcLayout,
                                            BufferHandle dst,
                                            const BufferTextureCopyRegion& region) {
    if (failed()) {
        return;
    }
    const VulkanTexture* s = device_.getTexture(src);
    const VulkanBuffer* d = device_.getBuffer(dst);
    if (s == nullptr || d == nullptr) {
        fail(StatusCode::NotFound, "copyTextureToBuffer", "invalid TextureHandle or BufferHandle");
        return;
    }

    VkBufferImageCopy2 copy{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
    copy.bufferOffset = region.bufferOffset;
    copy.bufferRowLength = region.bufferRowLength;
    copy.bufferImageHeight = region.bufferImageHeight;
    copy.imageSubresource.aspectMask = toVkAspectMask(s->info.format, false);
    copy.imageSubresource.mipLevel = region.mipLevel;
    copy.imageSubresource.baseArrayLayer = region.baseArrayLayer;
    copy.imageSubresource.layerCount = region.layerCount;
    copy.imageOffset = {region.textureOffset.x, region.textureOffset.y, region.textureOffset.z};
    copy.imageExtent = {
        region.textureExtent.width > 0u ? region.textureExtent.width : s->info.extent.width,
        region.textureExtent.height > 0u ? region.textureExtent.height : s->info.extent.height,
        region.textureExtent.depth > 0u ? region.textureExtent.depth : s->info.extent.depth,
    };

    VkCopyImageToBufferInfo2 info{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
    info.srcImage = s->image;
    info.srcImageLayout = toVkImageLayout(srcLayout);
    info.dstBuffer = d->buffer;
    info.regionCount = 1u;
    info.pRegions = &copy;
    vkCmdCopyImageToBuffer2(batch_.cmd, &info);
}

void VulkanCommandList::clearColorTexture(TextureHandle texture, TextureLayout layout,
                                          const ClearColorValue& color) {
    if (failed()) {
        return;
    }
    const VulkanTexture* tex = device_.getTexture(texture);
    if (tex == nullptr) {
        fail(StatusCode::NotFound, "clearColorTexture", "invalid TextureHandle");
        return;
    }
    VkClearColorValue cv{};
    cv.float32[0] = color.rgba[0];
    cv.float32[1] = color.rgba[1];
    cv.float32[2] = color.rgba[2];
    cv.float32[3] = color.rgba[3];

    VkImageSubresourceRange range{};
    range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    range.baseMipLevel = 0u;
    range.levelCount = tex->info.mipLevels;
    range.baseArrayLayer = 0u;
    range.layerCount = tex->info.arrayLayers;

    vkCmdClearColorImage(batch_.cmd, tex->image, toVkImageLayout(layout), &cv, 1u, &range);
}

void VulkanCommandList::resetQueryPool(QueryPoolHandle pool, u32 firstQuery, u32 queryCount) {
    if (failed()) {
        return;
    }
    const VulkanQueryPool* qp = device_.getQueryPool(pool);
    if (qp == nullptr) {
        fail(StatusCode::NotFound, "resetQueryPool", "invalid QueryPoolHandle");
        return;
    }
    vkCmdResetQueryPool(batch_.cmd, qp->pool, firstQuery, queryCount);
}

void VulkanCommandList::writeTimestamp(QueryPoolHandle pool, PipelineStage stage, u32 queryIndex) {
    if (failed()) {
        return;
    }
    const VulkanQueryPool* qp = device_.getQueryPool(pool);
    if (qp == nullptr) {
        fail(StatusCode::NotFound, "writeTimestamp", "invalid QueryPoolHandle");
        return;
    }
    vkCmdWriteTimestamp2(batch_.cmd, toVkStage2(stage), qp->pool, queryIndex);
}

void VulkanCommandList::beginDebugLabel(std::string_view label, const std::array<f32, 4>& color) {
    if (vkCmdBeginDebugUtilsLabelEXT == nullptr || label.empty()) {
        return;
    }
    std::string terminated(label);
    VkDebugUtilsLabelEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
    info.pLabelName = terminated.c_str();
    info.color[0] = color[0];
    info.color[1] = color[1];
    info.color[2] = color[2];
    info.color[3] = color[3];
    vkCmdBeginDebugUtilsLabelEXT(batch_.cmd, &info);
}

void VulkanCommandList::endDebugLabel() {
    if (vkCmdEndDebugUtilsLabelEXT == nullptr) {
        return;
    }
    vkCmdEndDebugUtilsLabelEXT(batch_.cmd);
}

void VulkanCommandList::writeBreadcrumb(u32 markerId) {
    if (device_.capabilities().hasDiagnosticCheckpoints && vkCmdSetCheckpointNV != nullptr) {
        vkCmdSetCheckpointNV(batch_.cmd,
                             reinterpret_cast<const void*>(static_cast<uintptr_t>(markerId)));
    }
    if (device_.breadcrumbVkBuffer() == VK_NULL_HANDLE) {
        return;
    }
    if (device_.hasBufferMarker() && vkCmdWriteBufferMarkerAMD != nullptr) {
        // Completion semantics: the previous pass's marker is written once all prior commands
        // reached BOTTOM_OF_PIPE (no pipeline stall).
        if (lastBreadcrumb_ != 0u) {
            writeBreadcrumbValue(lastBreadcrumb_, true);
        }
    } else {
        // Portable path: "pass reached" marker. A TRANSFER->TRANSFER barrier orders consecutive
        // fills of the same slot (WAW) without serializing the passes themselves.
        writeBreadcrumbValue(markerId, false);
    }
    lastBreadcrumb_ = markerId;
}

void VulkanCommandList::writeBreadcrumbValue(u32 markerId, bool afterAllPriorWork) {
    const VkBuffer buf = device_.breadcrumbVkBuffer();
    const u64 slotOffset = static_cast<u64>(batch_.queueType) * 16ull;
    if (device_.hasBufferMarker() && vkCmdWriteBufferMarkerAMD != nullptr) {
        vkCmdWriteBufferMarkerAMD(batch_.cmd,
                                  afterAllPriorWork ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
                                                    : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  buf, slotOffset, markerId);
        return;
    }
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    if (afterAllPriorWork) {
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    } else {
        mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(batch_.cmd, &dep);
    vkCmdFillBuffer(batch_.cmd, buf, slotOffset, 4ull, markerId);
}

void VulkanCommandList::finalizeBreadcrumbs() {
    if (lastBreadcrumb_ == 0u || device_.breadcrumbVkBuffer() == VK_NULL_HANDLE ||
        batch_.cmd == VK_NULL_HANDLE) {
        return;
    }
    // Once every command of the list completed, the slot holds the last pass of the list; then
    // make the write available to the host (readLastGpuBreadcrumb also invalidates the mapping).
    writeBreadcrumbValue(lastBreadcrumb_, true);
    VkMemoryBarrier2 toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    toHost.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &toHost;
    vkCmdPipelineBarrier2(batch_.cmd, &dep);
    lastBreadcrumb_ = 0u;
}

} // namespace cyveyl::rhi::vk
