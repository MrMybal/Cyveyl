#include "cyveyl/graph/RenderGraph.h"

#include <algorithm>
#include <queue>
#include <unordered_set>

namespace cyveyl::graph {

namespace {

u64 estimateTextureBytes(const rhi::TextureDesc& desc) {
    const u64 bpp = std::max<u64>(1ull, rhi::formatBytesPerPixel(desc.format));
    const u64 w = std::max<u64>(1ull, desc.extent.width);
    const u64 h = std::max<u64>(1ull, desc.extent.height);
    const u64 d = std::max<u64>(1ull, desc.extent.depth);
    const u64 layers = std::max<u64>(1ull, desc.arrayLayers);
    u64 total = w * h * d * bpp * layers;
    if (desc.mipLevels > 1u) {
        total = (total * 4ull) / 3ull;
    }
    return alignUp(total, 65536ull);
}

bool rangesOverlap(u64 aBegin, u64 aEnd, u64 bBegin, u64 bEnd) noexcept {
    return aBegin < bEnd && bBegin < aEnd;
}

bool lifetimesOverlap(u32 aFirst, u32 aLast, u32 bFirst, u32 bLast) noexcept {
    return aFirst <= bLast && bFirst <= aLast;
}

} // namespace

void TransientAllocationSet::release(rhi::Device& device) {
    for (const auto t : textures) {
        device.destroyTexture(t);
    }
    textures.clear();
    for (const auto b : buffers) {
        device.destroyBuffer(b);
    }
    buffers.clear();
    for (const auto mb : memoryBlocks) {
        device.freeTransientMemoryBlock(mb);
    }
    memoryBlocks.clear();
}

void PassBuilder::readTexture(RgTextureHandle texture, rhi::PipelineStage stage,
                              rhi::AccessFlags access, rhi::TextureLayout layout) {
    graph_.passes_[passIndex_].textureAccesses.push_back(
        RenderGraph::TextureAccess{texture, stage, access, layout, false});
}

void PassBuilder::writeTexture(RgTextureHandle texture, rhi::PipelineStage stage,
                               rhi::AccessFlags access, rhi::TextureLayout layout) {
    graph_.passes_[passIndex_].textureAccesses.push_back(
        RenderGraph::TextureAccess{texture, stage, access, layout, true});
}

void PassBuilder::readSampledTexture(RgTextureHandle texture, rhi::PipelineStage stage) {
    readTexture(texture, stage, rhi::AccessFlags::ShaderRead, rhi::TextureLayout::ShaderReadOnly);
}

void PassBuilder::writeStorageTexture(RgTextureHandle texture, rhi::PipelineStage stage) {
    writeTexture(texture, stage, rhi::AccessFlags::ShaderWrite, rhi::TextureLayout::General);
}

void PassBuilder::writeColorAttachment(RgTextureHandle texture) {
    writeTexture(texture, rhi::PipelineStage::ColorAttachmentOutput,
                 rhi::AccessFlags::ColorAttachmentWrite, rhi::TextureLayout::ColorAttachment);
}

void PassBuilder::writeDepthAttachment(RgTextureHandle texture) {
    writeTexture(texture,
                 rhi::PipelineStage::EarlyFragmentTests | rhi::PipelineStage::LateFragmentTests,
                 rhi::AccessFlags::DepthStencilWrite | rhi::AccessFlags::DepthStencilRead,
                 rhi::TextureLayout::DepthStencilAttachment);
}

void PassBuilder::readTransferTexture(RgTextureHandle texture) {
    readTexture(texture, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead,
                rhi::TextureLayout::TransferSrc);
}

void PassBuilder::writeTransferTexture(RgTextureHandle texture) {
    writeTexture(texture, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
                 rhi::TextureLayout::TransferDst);
}

void PassBuilder::readBuffer(RgBufferHandle buffer, rhi::PipelineStage stage,
                             rhi::AccessFlags access) {
    graph_.passes_[passIndex_].bufferAccesses.push_back(
        RenderGraph::BufferAccess{buffer, stage, access, false});
}

void PassBuilder::writeBuffer(RgBufferHandle buffer, rhi::PipelineStage stage,
                              rhi::AccessFlags access) {
    graph_.passes_[passIndex_].bufferAccesses.push_back(
        RenderGraph::BufferAccess{buffer, stage, access, true});
}

void PassBuilder::dependsOn(u32 producerPassIndex) {
    graph_.passes_[passIndex_].explicitDeps.push_back(producerPassIndex);
}

void PassBuilder::setSideEffect(bool enabled) {
    graph_.passes_[passIndex_].sideEffect = enabled;
}

void RenderGraph::clear() {
    textures_.clear();
    buffers_.clear();
    passes_.clear();
    compiled_ = false;
    report_ = CompiledGraphReport{};
    texturePlacementIndex_.clear();
    bufferUsed_.clear();
}

RgTextureHandle RenderGraph::createTexture(std::string name, const rhi::TextureDesc& desc) {
    compiled_ = false;
    const u32 idx = static_cast<u32>(textures_.size());
    TextureNode node{};
    node.name = std::move(name);
    node.desc = desc;
    if (node.desc.debugName.empty()) {
        node.desc.debugName = node.name;
    }
    node.imported = false;
    textures_.push_back(std::move(node));
    return RgTextureHandle{idx, 1u};
}

RgTextureHandle RenderGraph::importTexture(std::string name, rhi::TextureHandle handle,
                                           const rhi::TextureDesc& desc,
                                           rhi::TextureLayout initialLayout,
                                           rhi::TextureLayout finalLayout) {
    compiled_ = false;
    const u32 idx = static_cast<u32>(textures_.size());
    TextureNode node{};
    node.name = std::move(name);
    node.desc = desc;
    node.imported = true;
    node.externalHandle = handle;
    node.initialLayout = initialLayout;
    node.finalLayout = finalLayout;
    textures_.push_back(std::move(node));
    return RgTextureHandle{idx, 1u};
}

RgBufferHandle RenderGraph::createBuffer(std::string name, const rhi::BufferDesc& desc) {
    compiled_ = false;
    const u32 idx = static_cast<u32>(buffers_.size());
    BufferNode node{};
    node.name = std::move(name);
    node.desc = desc;
    if (node.desc.debugName.empty()) {
        node.desc.debugName = node.name;
    }
    node.imported = false;
    buffers_.push_back(std::move(node));
    return RgBufferHandle{idx, 1u};
}

RgBufferHandle RenderGraph::importBuffer(std::string name, rhi::BufferHandle handle,
                                         const rhi::BufferDesc& desc,
                                         rhi::PipelineStage initialStage,
                                         rhi::AccessFlags initialAccess) {
    compiled_ = false;
    const u32 idx = static_cast<u32>(buffers_.size());
    BufferNode node{};
    node.name = std::move(name);
    node.desc = desc;
    node.imported = true;
    node.externalHandle = handle;
    node.initialStage = initialStage;
    node.initialAccess = initialAccess;
    buffers_.push_back(std::move(node));
    return RgBufferHandle{idx, 1u};
}

u32 RenderGraph::addPass(std::string name, rhi::QueueType queue, const SetupFn& setup,
                         ExecuteFn execute) {
    compiled_ = false;
    const u32 idx = static_cast<u32>(passes_.size());
    PassNode node{};
    node.name = std::move(name);
    node.queue = queue;
    node.execute = std::move(execute);
    passes_.push_back(std::move(node));
    if (setup) {
        PassBuilder builder(*this, idx);
        setup(builder);
    }
    return idx;
}

Status RenderGraph::compile(const rhi::Device* device) {
    compiled_ = false;
    report_ = CompiledGraphReport{};
    const u32 passCount = static_cast<u32>(passes_.size());
    const u32 texCount = static_cast<u32>(textures_.size());
    const u32 bufCount = static_cast<u32>(buffers_.size());

    texturePlacementIndex_.assign(texCount, kInvalidIndex);
    bufferUsed_.assign(bufCount, false);

    if (passCount == 0u) {
        compiled_ = true;
        return Status::ok();
    }

    // 1. Build dependency DAG edges: u -> v means pass u must execute before pass v.
    std::vector<std::vector<u32>> adj(passCount);
    std::vector<std::vector<u32>> revAdj(passCount);
    std::vector<u32> inDegree(passCount, 0u);
    std::vector<std::unordered_set<u32>> edgeSet(passCount);

    auto addEdge = [&](u32 from, u32 to) -> Status {
        if (from >= passCount || to >= passCount) {
            return Status::error(StatusCode::OutOfBounds, "Pass dependency index out of bounds");
        }
        if (from == to) {
            return Status::error(StatusCode::GraphCycle,
                                 "Self-dependency cycle in pass: " + passes_[from].name);
        }
        if (edgeSet[from].insert(to).second) {
            adj[from].push_back(to);
            revAdj[to].push_back(from);
            ++inDegree[to];
        }
        return Status::ok();
    };

    // Track last writer and readers-since-last-writer for each resource
    std::vector<u32> texLastWriter(texCount, kInvalidIndex);
    std::vector<std::vector<u32>> texReadersSinceWrite(texCount);
    std::vector<u32> bufLastWriter(bufCount, kInvalidIndex);
    std::vector<std::vector<u32>> bufReadersSinceWrite(bufCount);

    for (u32 p = 0u; p < passCount; ++p) {
        for (const u32 dep : passes_[p].explicitDeps) {
            Status st = addEdge(dep, p);
            if (!st.isOk()) {
                return st;
            }
        }

        for (const auto& ta : passes_[p].textureAccesses) {
            if (!ta.handle.valid() || ta.handle.index >= texCount) {
                return Status::error(StatusCode::OutOfBounds, "Invalid RgTextureHandle in pass");
            }
            const u32 tid = ta.handle.index;
            if (ta.isWrite) {
                if (texLastWriter[tid] != kInvalidIndex && texLastWriter[tid] != p) {
                    Status st = addEdge(texLastWriter[tid], p); // WAW
                    if (!st.isOk()) {
                        return st;
                    }
                }
                for (const u32 r : texReadersSinceWrite[tid]) {
                    if (r != p) {
                        Status st = addEdge(r, p); // WAR
                        if (!st.isOk()) {
                            return st;
                        }
                    }
                }
                texLastWriter[tid] = p;
                texReadersSinceWrite[tid].clear();
            } else {
                if (texLastWriter[tid] != kInvalidIndex && texLastWriter[tid] != p) {
                    Status st = addEdge(texLastWriter[tid], p); // RAW
                    if (!st.isOk()) {
                        return st;
                    }
                }
                texReadersSinceWrite[tid].push_back(p);
            }
        }

        for (const auto& ba : passes_[p].bufferAccesses) {
            if (!ba.handle.valid() || ba.handle.index >= bufCount) {
                return Status::error(StatusCode::OutOfBounds, "Invalid RgBufferHandle in pass");
            }
            const u32 bid = ba.handle.index;
            if (ba.isWrite) {
                if (bufLastWriter[bid] != kInvalidIndex && bufLastWriter[bid] != p) {
                    Status st = addEdge(bufLastWriter[bid], p);
                    if (!st.isOk()) {
                        return st;
                    }
                }
                for (const u32 r : bufReadersSinceWrite[bid]) {
                    if (r != p) {
                        Status st = addEdge(r, p);
                        if (!st.isOk()) {
                            return st;
                        }
                    }
                }
                bufLastWriter[bid] = p;
                bufReadersSinceWrite[bid].clear();
            } else {
                if (bufLastWriter[bid] != kInvalidIndex && bufLastWriter[bid] != p) {
                    Status st = addEdge(bufLastWriter[bid], p);
                    if (!st.isOk()) {
                        return st;
                    }
                }
                bufReadersSinceWrite[bid].push_back(p);
            }
        }
    }

    // 2. Topological sort with deterministic min-heap (Kahn's algorithm) + cycle detection
    std::priority_queue<u32, std::vector<u32>, std::greater<u32>> ready;
    for (u32 p = 0u; p < passCount; ++p) {
        if (inDegree[p] == 0u) {
            ready.push(p);
        }
    }

    std::vector<u32> topoOrder;
    topoOrder.reserve(passCount);
    while (!ready.empty()) {
        const u32 u = ready.top();
        ready.pop();
        topoOrder.push_back(u);
        for (const u32 v : adj[u]) {
            if (--inDegree[v] == 0u) {
                ready.push(v);
            }
        }
    }

    if (topoOrder.size() != passCount) {
        return Status::error(StatusCode::GraphCycle,
                             "RenderGraph contains a cyclic pass dependency");
    }

    // 3. Dead-pass culling: mark root passes (side effects or writes to imported resources),
    // then traverse backwards to keep all transitive dependencies.
    std::vector<bool> alive(passCount, false);
    std::queue<u32> work;
    for (u32 p = 0u; p < passCount; ++p) {
        bool isRoot = passes_[p].sideEffect;
        if (!isRoot) {
            for (const auto& ta : passes_[p].textureAccesses) {
                if (ta.isWrite && textures_[ta.handle.index].imported) {
                    isRoot = true;
                    break;
                }
            }
        }
        if (!isRoot) {
            for (const auto& ba : passes_[p].bufferAccesses) {
                if (ba.isWrite && buffers_[ba.handle.index].imported) {
                    isRoot = true;
                    break;
                }
            }
        }
        if (isRoot) {
            alive[p] = true;
            work.push(p);
        }
    }

    while (!work.empty()) {
        const u32 cur = work.front();
        work.pop();
        for (const u32 dep : revAdj[cur]) {
            if (!alive[dep]) {
                alive[dep] = true;
                work.push(dep);
            }
        }
    }

    for (const u32 p : topoOrder) {
        if (alive[p]) {
            report_.executionOrder.push_back(p);
        } else {
            report_.culledPasses.push_back(p);
        }
    }

    // 4. Compute transient resource lifetimes over executed passes
    const u32 execCount = static_cast<u32>(report_.executionOrder.size());
    std::vector<u32> texFirstExec(texCount, kInvalidIndex);
    std::vector<u32> texLastExec(texCount, 0u);
    for (u32 execIdx = 0u; execIdx < execCount; ++execIdx) {
        const auto& pass = passes_[report_.executionOrder[execIdx]];
        for (const auto& ta : pass.textureAccesses) {
            const u32 tid = ta.handle.index;
            if (texFirstExec[tid] == kInvalidIndex) {
                texFirstExec[tid] = execIdx;
            }
            texLastExec[tid] = execIdx;
        }
        for (const auto& ba : pass.bufferAccesses) {
            bufferUsed_[ba.handle.index] = true;
        }
    }

    // 5. Transient VRAM aliasing planner (first-fit decreasing interval packing per memoryTypeBits)
    struct TransientTexReq {
        u32 texIndex = 0u;
        u64 size = 0ull;
        u64 alignment = 256ull;
        u32 memoryTypeBits = 0u;
        u32 firstExec = 0u;
        u32 lastExec = 0u;
    };
    std::vector<TransientTexReq> transientReqs;
    for (u32 tid = 0u; tid < texCount; ++tid) {
        if (textures_[tid].imported || texFirstExec[tid] == kInvalidIndex) {
            continue;
        }
        TransientTexReq req{};
        req.texIndex = tid;
        req.firstExec = texFirstExec[tid];
        req.lastExec = texLastExec[tid];
        if (device != nullptr) {
            auto memRes = device->queryTextureMemoryRequirements(textures_[tid].desc);
            if (!memRes) {
                return memRes.status();
            }
            req.size = memRes.value().size;
            req.alignment = std::max<u64>(256ull, memRes.value().alignment);
            req.memoryTypeBits = memRes.value().memoryTypeBits;
        } else {
            req.size = estimateTextureBytes(textures_[tid].desc);
            req.alignment = 65536ull;
            req.memoryTypeBits = 0xFFFFFFFFu;
        }
        report_.aliasing.unaliasedBytes += req.size;
        transientReqs.push_back(req);
    }

    std::sort(transientReqs.begin(), transientReqs.end(),
              [](const TransientTexReq& a, const TransientTexReq& b) {
                  if (a.size != b.size) {
                      return a.size > b.size;
                  }
                  return a.texIndex < b.texIndex;
              });

    struct PlacedSpan {
        u32 texIndex = 0u;
        u64 begin = 0ull;
        u64 end = 0ull;
        u32 firstExec = 0u;
        u32 lastExec = 0u;
    };
    std::vector<std::vector<PlacedSpan>> blockSpans;
    // Track textures that alias over an earlier texture in the same memory block so we emit a
    // memory aliasing barrier before their first use.
    std::vector<bool> texNeedsAliasBarrier(texCount, false);

    for (const auto& req : transientReqs) {
        u32 chosenBlock = kInvalidIndex;
        u64 chosenOffset = 0ull;
        bool reusedEarlierRange = false;

        for (u32 bi = 0u; bi < static_cast<u32>(report_.aliasing.blocks.size()); ++bi) {
            auto& blk = report_.aliasing.blocks[bi];
            const u32 commonMask = blk.memoryTypeBits & req.memoryTypeBits;
            if (commonMask == 0u) {
                continue;
            }

            // Collect forbidden offset intervals from placements whose lifetimes overlap req
            std::vector<std::pair<u64, u64>> forbidden;
            for (const auto& span : blockSpans[bi]) {
                if (lifetimesOverlap(span.firstExec, span.lastExec, req.firstExec, req.lastExec)) {
                    forbidden.emplace_back(span.begin, span.end);
                }
            }
            std::sort(forbidden.begin(), forbidden.end());

            u64 candidate = 0ull;
            for (const auto& [fbBegin, fbEnd] : forbidden) {
                candidate = alignUp(candidate, req.alignment);
                if (candidate + req.size <= fbBegin) {
                    break;
                }
                if (rangesOverlap(candidate, candidate + req.size, fbBegin, fbEnd)) {
                    candidate = fbEnd;
                }
            }
            candidate = alignUp(candidate, req.alignment);

            // Check if this candidate overlaps any non-concurrent earlier span
            for (const auto& span : blockSpans[bi]) {
                if (!lifetimesOverlap(span.firstExec, span.lastExec, req.firstExec, req.lastExec) &&
                    rangesOverlap(candidate, candidate + req.size, span.begin, span.end)) {
                    reusedEarlierRange = true;
                    break;
                }
            }

            chosenBlock = bi;
            chosenOffset = candidate;
            blk.memoryTypeBits = commonMask;
            blk.alignmentBytes = std::max(blk.alignmentBytes, req.alignment);
            blk.sizeBytes = std::max(blk.sizeBytes, candidate + req.size);
            break;
        }

        if (chosenBlock == kInvalidIndex) {
            chosenBlock = static_cast<u32>(report_.aliasing.blocks.size());
            chosenOffset = 0ull;
            AliasingBlockPlan blk{};
            blk.sizeBytes = req.size;
            blk.alignmentBytes = req.alignment;
            blk.memoryTypeBits = req.memoryTypeBits;
            report_.aliasing.blocks.push_back(blk);
            blockSpans.emplace_back();
        }

        blockSpans[chosenBlock].push_back(PlacedSpan{
            req.texIndex,
            chosenOffset,
            chosenOffset + req.size,
            req.firstExec,
            req.lastExec,
        });
        if (reusedEarlierRange) {
            texNeedsAliasBarrier[req.texIndex] = true;
        }

        const u32 placementIdx = static_cast<u32>(report_.aliasing.placements.size());
        texturePlacementIndex_[req.texIndex] = placementIdx;
        report_.aliasing.placements.push_back(AliasedPlacement{
            RgTextureHandle{req.texIndex, 1u},
            textures_[req.texIndex].name,
            chosenBlock,
            chosenOffset,
            req.size,
            req.alignment,
            req.firstExec,
            req.lastExec,
        });
    }

    for (const auto& blk : report_.aliasing.blocks) {
        report_.aliasing.aliasedBytes += blk.sizeBytes;
    }
    report_.aliasing.savedBytes =
        (report_.aliasing.unaliasedBytes >= report_.aliasing.aliasedBytes)
            ? (report_.aliasing.unaliasedBytes - report_.aliasing.aliasedBytes)
            : 0ull;

    // 6. Synthesize minimal Synchronization2 barriers across execution order
    struct TexState {
        rhi::PipelineStage stage = rhi::PipelineStage::None;
        rhi::AccessFlags access = rhi::AccessFlags::None;
        rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
        bool lastWasWrite = false;
        bool initialized = false;
    };
    struct BufState {
        rhi::PipelineStage stage = rhi::PipelineStage::None;
        rhi::AccessFlags access = rhi::AccessFlags::None;
        bool lastWasWrite = false;
    };

    std::vector<TexState> texStates(texCount);
    for (u32 tid = 0u; tid < texCount; ++tid) {
        if (textures_[tid].imported) {
            texStates[tid].layout = textures_[tid].initialLayout;
            texStates[tid].initialized = (textures_[tid].initialLayout != rhi::TextureLayout::Undefined);
        }
    }

    std::vector<BufState> bufStates(bufCount);
    for (u32 bid = 0u; bid < bufCount; ++bid) {
        if (buffers_[bid].imported) {
            bufStates[bid].stage = buffers_[bid].initialStage;
            bufStates[bid].access = buffers_[bid].initialAccess;
            bufStates[bid].lastWasWrite =
                hasAnyFlag(buffers_[bid].initialAccess,
                           rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::TransferWrite |
                               rhi::AccessFlags::HostWrite | rhi::AccessFlags::MemoryWrite);
        }
    }

    report_.passBarriers.reserve(execCount);
    for (u32 execIdx = 0u; execIdx < execCount; ++execIdx) {
        const u32 p = report_.executionOrder[execIdx];
        const auto& pass = passes_[p];

        CompiledPassBarrierPlan plan{};
        plan.passIndex = p;
        plan.passName = pass.name;
        plan.queue = pass.queue;

        bool emittedAliasMemoryBarrier = false;

        for (const auto& ta : pass.textureAccesses) {
            const u32 tid = ta.handle.index;
            auto& st = texStates[tid];

            if (!st.initialized && texNeedsAliasBarrier[tid] && !emittedAliasMemoryBarrier) {
                rhi::MemoryBarrierDesc mb{};
                mb.srcStage = rhi::PipelineStage::AllCommands;
                mb.srcAccess = rhi::AccessFlags::MemoryWrite;
                mb.dstStage = rhi::PipelineStage::AllCommands;
                mb.dstAccess = rhi::AccessFlags::MemoryRead | rhi::AccessFlags::MemoryWrite;
                plan.barriers.memoryBarriers.push_back(mb);
                emittedAliasMemoryBarrier = true;
            }

            const bool layoutChanged = (st.layout != ta.layout);
            const bool hazard = st.lastWasWrite || ta.isWrite;
            if (layoutChanged || (hazard && st.stage != rhi::PipelineStage::None)) {
                rhi::TextureBarrierDesc tb{};
                // Temporarily store RgTextureHandle index/gen; resolved to live rhi::TextureHandle on execute()
                tb.texture = rhi::TextureHandle{tid, 1u};
                tb.srcStage = (st.stage == rhi::PipelineStage::None) ? rhi::PipelineStage::TopOfPipe
                                                                     : st.stage;
                tb.srcAccess = st.lastWasWrite ? st.access : rhi::AccessFlags::None;
                tb.dstStage = ta.stage;
                tb.dstAccess = ta.access;
                tb.oldLayout = st.layout;
                tb.newLayout = ta.layout;
                tb.baseMipLevel = 0u;
                tb.mipLevelCount = std::max(1u, textures_[tid].desc.mipLevels);
                tb.baseArrayLayer = 0u;
                tb.arrayLayerCount = std::max(1u, textures_[tid].desc.arrayLayers);
                plan.barriers.textureBarriers.push_back(tb);
            }

            st.stage = ta.stage;
            st.access = ta.access;
            st.layout = ta.layout;
            st.lastWasWrite = ta.isWrite;
            st.initialized = true;
        }

        for (const auto& ba : pass.bufferAccesses) {
            const u32 bid = ba.handle.index;
            auto& st = bufStates[bid];

            const bool hazard = st.lastWasWrite || ba.isWrite;
            if (hazard && st.stage != rhi::PipelineStage::None) {
                rhi::BufferBarrierDesc bb{};
                bb.buffer = rhi::BufferHandle{bid, 1u};
                bb.srcStage = st.stage;
                bb.srcAccess = st.lastWasWrite ? st.access : rhi::AccessFlags::None;
                bb.dstStage = ba.stage;
                bb.dstAccess = ba.access;
                bb.offset = 0ull;
                bb.size = ~0ull;
                plan.barriers.bufferBarriers.push_back(bb);
            }

            st.stage = ba.stage;
            st.access = ba.access;
            st.lastWasWrite = ba.isWrite;
        }

        report_.passBarriers.push_back(std::move(plan));
    }

    // Epilogue barriers for imported textures requesting a specific final layout
    for (u32 tid = 0u; tid < texCount; ++tid) {
        if (!textures_[tid].imported ||
            textures_[tid].finalLayout == rhi::TextureLayout::Undefined) {
            continue;
        }
        const auto& st = texStates[tid];
        if (st.layout != textures_[tid].finalLayout) {
            rhi::TextureBarrierDesc tb{};
            tb.texture = rhi::TextureHandle{tid, 1u};
            tb.srcStage = (st.stage == rhi::PipelineStage::None) ? rhi::PipelineStage::TopOfPipe
                                                                 : st.stage;
            tb.srcAccess = st.lastWasWrite ? st.access : rhi::AccessFlags::None;
            tb.dstStage = rhi::PipelineStage::BottomOfPipe;
            tb.dstAccess = rhi::AccessFlags::None;
            tb.oldLayout = st.layout;
            tb.newLayout = textures_[tid].finalLayout;
            tb.baseMipLevel = 0u;
            tb.mipLevelCount = std::max(1u, textures_[tid].desc.mipLevels);
            tb.baseArrayLayer = 0u;
            tb.arrayLayerCount = std::max(1u, textures_[tid].desc.arrayLayers);
            report_.epilogueBarriers.textureBarriers.push_back(tb);
        }
    }

    compiled_ = true;
    return Status::ok();
}

Result<TransientAllocationSet> RenderGraph::execute(rhi::Device& device, rhi::CommandList& cmd,
                                                    GpuProfiler* profiler) const {
    if (!compiled_) {
        return Result<TransientAllocationSet>::error(
            StatusCode::GraphInvalidState, "RenderGraph::compile() must be called before execute()");
    }

    TransientAllocationSet allocs{};
    std::vector<rhi::TextureHandle> liveTextures(textures_.size());
    std::vector<rhi::BufferHandle> liveBuffers(buffers_.size());

    // 1. Allocate transient memory blocks for aliased textures
    allocs.memoryBlocks.reserve(report_.aliasing.blocks.size());
    for (u32 bi = 0u; bi < static_cast<u32>(report_.aliasing.blocks.size()); ++bi) {
        const auto& plan = report_.aliasing.blocks[bi];
        rhi::TransientMemoryBlockDesc blockDesc{};
        blockDesc.size = plan.sizeBytes;
        blockDesc.alignment = plan.alignmentBytes;
        blockDesc.memoryTypeBits = plan.memoryTypeBits;
        blockDesc.debugName = "Cyveyl.RgTransientBlock." + std::to_string(bi);

        auto mbRes = device.allocateTransientMemoryBlock(blockDesc);
        if (!mbRes) {
            allocs.release(device);
            return mbRes.status();
        }
        allocs.memoryBlocks.push_back(mbRes.value());
    }

    // 2. Bind imported textures and create aliased transient textures
    for (u32 tid = 0u; tid < static_cast<u32>(textures_.size()); ++tid) {
        if (textures_[tid].imported) {
            liveTextures[tid] = textures_[tid].externalHandle;
        } else if (texturePlacementIndex_[tid] != kInvalidIndex) {
            const auto& placement = report_.aliasing.placements[texturePlacementIndex_[tid]];
            auto texRes = device.createAliasedTexture(
                textures_[tid].desc, allocs.memoryBlocks[placement.blockIndex],
                placement.offsetBytes);
            if (!texRes) {
                allocs.release(device);
                return texRes.status();
            }
            liveTextures[tid] = texRes.value();
            allocs.textures.push_back(texRes.value());
        }
    }

    // 3. Bind imported buffers and create transient buffers
    for (u32 bid = 0u; bid < static_cast<u32>(buffers_.size()); ++bid) {
        if (buffers_[bid].imported) {
            liveBuffers[bid] = buffers_[bid].externalHandle;
        } else if (bufferUsed_[bid]) {
            auto bufRes = device.createBuffer(buffers_[bid].desc);
            if (!bufRes) {
                allocs.release(device);
                return bufRes.status();
            }
            liveBuffers[bid] = bufRes.value();
            allocs.buffers.push_back(bufRes.value());
        }
    }

    auto resolveBarrierBatch = [&](const rhi::BarrierBatch& compiledBatch) -> rhi::BarrierBatch {
        rhi::BarrierBatch resolved{};
        resolved.memoryBarriers = compiledBatch.memoryBarriers;
        resolved.bufferBarriers.reserve(compiledBatch.bufferBarriers.size());
        for (auto bb : compiledBatch.bufferBarriers) {
            bb.buffer = liveBuffers[bb.buffer.index];
            resolved.bufferBarriers.push_back(bb);
        }
        resolved.textureBarriers.reserve(compiledBatch.textureBarriers.size());
        for (auto tb : compiledBatch.textureBarriers) {
            tb.texture = liveTextures[tb.texture.index];
            resolved.textureBarriers.push_back(tb);
        }
        return resolved;
    };

    RenderGraphContext ctx(liveTextures, liveBuffers);

    if (profiler != nullptr) {
        profiler->beginFrame(cmd);
    }

    // 4. Emit barriers & execute alive passes in compiled order
    for (usize i = 0; i < report_.executionOrder.size(); ++i) {
        const u32 p = report_.executionOrder[i];
        const auto& pass = passes_[p];
        const auto& barrierPlan = report_.passBarriers[i];

        if (!barrierPlan.barriers.empty()) {
            cmd.pipelineBarrier(resolveBarrierBatch(barrierPlan.barriers));
        }

        if (profiler != nullptr) {
            profiler->beginPass(cmd, pass.name, pass.queue);
        }
        if (pass.execute) {
            pass.execute(ctx, cmd);
        }
        if (profiler != nullptr) {
            profiler->endPass(cmd);
        }
    }

    if (!report_.epilogueBarriers.empty()) {
        cmd.pipelineBarrier(resolveBarrierBatch(report_.epilogueBarriers));
    }

    return allocs;
}

} // namespace cyveyl::graph
