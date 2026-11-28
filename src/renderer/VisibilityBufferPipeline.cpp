#include "cyveyl/renderer/VisibilityBufferPipeline.h"

#include <algorithm>
#include <cmath>

namespace cyveyl::renderer {

namespace {

struct ClusterCullPushConstants {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 tasksAddr = 0ull;
    u64 outVisibleClustersAddr = 0ull;
    u64 outDrawArgsAddr = 0ull;
    u64 outMeshArgsAddr = 0ull;
    u64 outVisibleCountAddr = 0ull;
    u32 taskCount = 0u;
    u32 hizSampledIndex = kInvalidBindlessIndex;
    u32 hizSamplerIndex = kInvalidBindlessIndex;
    u32 cullFlags = 0u;
};

struct HizDownsamplePushConstants {
    u32 srcSampledIndex = 0u;
    u32 dstStorageIndex = 0u;
    u32 srcWidth = 0u;
    u32 srcHeight = 0u;
    u32 dstWidth = 0u;
    u32 dstHeight = 0u;
    u32 srcMip = 0u;
    u32 pad0 = 0u;
};

struct VisBufferPushConstants {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
};

struct alignas(16) GpuPickResultData {
    f32 posCamRelAndDepth[4]{0.0f, 0.0f, 0.0f, 0.0f};
    u32 hit = 0u;
    u32 instanceIndex = 0xFFFFFFFFu;
    u32 meshIndex = 0xFFFFFFFFu;
    u32 meshletIndex = 0xFFFFFFFFu;
    u32 triangleIndex = 0xFFFFFFFFu;
    u32 materialIndex = 0xFFFFFFFFu;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};
static_assert(sizeof(GpuPickResultData) == 48, "GpuPickResultData must be 48 bytes");

struct PickPushConstants {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 outResultAddr = 0ull;
    u32 visBufferSampledIndex = 0u;
    u32 pixelX = 0u;
    u32 pixelY = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 pad0 = 0u;
};

struct DebugVisPushConstants {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u32 visBufferSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 outColorStorageIndex = 0u;
    u32 debugMode = 1u;
    u32 width = 0u;
    u32 height = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

u32 computeMipCount(Extent2D ext) noexcept {
    u32 m = std::max(ext.width, ext.height);
    u32 levels = 1u;
    while (m > 1u) {
        m >>= 1u;
        ++levels;
    }
    return levels;
}

} // namespace

VisibilityBufferPipeline::~VisibilityBufferPipeline() {
    shutdown();
}

Status VisibilityBufferPipeline::initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                            const std::filesystem::path& shaderSourceRoot,
                                            const std::filesystem::path& precompiledSpvDir,
                                            const VisibilityBufferSettings& settings) {
    shutdown();
    device_ = &device;
    maxClusters_ = std::max(1024u, settings.maxClusters);

    auto loadStage = [&](std::string key, std::string relSlang, std::string entry,
                         rhi::ShaderStage stage, std::string spvName) -> Result<rhi::ShaderHandle> {
        shader::ShaderCompileRequest req{};
        req.sourcePath = shaderSourceRoot / relSlang;
        req.entryPoint = std::move(entry);
        req.stage = stage;
        req.precompiledSpirvPath = precompiledSpvDir / spvName;
        return shaderSys.registerShader(std::move(key), req);
    };

    auto csCull = loadStage("Cyveyl.ClusterCull", "cyveyl/geometry/ClusterCull.slang",
                            "csClusterCull", rhi::ShaderStage::Compute, "ClusterCull.cs.spv");
    if (!csCull) {
        return csCull.status();
    }
    auto csHiz = loadStage("Cyveyl.HizDownsample", "cyveyl/geometry/ClusterCull.slang",
                           "csHizDownsample", rhi::ShaderStage::Compute, "HizDownsample.cs.spv");
    if (!csHiz) {
        return csHiz.status();
    }
    auto vsVis = loadStage("Cyveyl.VisBufferVS", "cyveyl/geometry/VisibilityBuffer.slang",
                           "vsVisBuffer", rhi::ShaderStage::Vertex, "VisibilityBuffer.vs.spv");
    if (!vsVis) {
        return vsVis.status();
    }
    auto fsVis = loadStage("Cyveyl.VisBufferFS", "cyveyl/geometry/VisibilityBuffer.slang",
                           "fsVisBuffer", rhi::ShaderStage::Fragment, "VisibilityBuffer.fs.spv");
    if (!fsVis) {
        return fsVis.status();
    }
    auto csDbg =
        loadStage("Cyveyl.DebugVisualize", "cyveyl/geometry/VisibilityBuffer.slang",
                  "csDebugVisualize", rhi::ShaderStage::Compute, "DebugVisualize.cs.spv");
    if (!csDbg) {
        return csDbg.status();
    }
    auto csPick =
        loadStage("Cyveyl.PickPixel", "cyveyl/geometry/VisibilityBuffer.slang",
                  "csPickPixel", rhi::ShaderStage::Compute, "PickPixel.cs.spv");
    if (!csPick) {
        return csPick.status();
    }

    auto cpCull = device_->createComputePipeline({csCull.value(), "Cyveyl.Pipeline.ClusterCull"});
    if (!cpCull) {
        return cpCull.status();
    }
    cullPipeline_ = cpCull.value();

    auto cpHiz = device_->createComputePipeline({csHiz.value(), "Cyveyl.Pipeline.HizDownsample"});
    if (!cpHiz) {
        shutdown();
        return cpHiz.status();
    }
    hizPipeline_ = cpHiz.value();

    auto cpDbg = device_->createComputePipeline({csDbg.value(), "Cyveyl.Pipeline.DebugVisualize"});
    if (!cpDbg) {
        shutdown();
        return cpDbg.status();
    }
    debugVisPipeline_ = cpDbg.value();

    auto cpPick = device_->createComputePipeline({csPick.value(), "Cyveyl.Pipeline.PickPixel"});
    if (!cpPick) {
        shutdown();
        return cpPick.status();
    }
    pickPipeline_ = cpPick.value();

    rhi::GraphicsPipelineDesc gfxDesc{};
    gfxDesc.vertexShader = vsVis.value();
    gfxDesc.fragmentShader = fsVis.value();
    gfxDesc.colorFormats = {rhi::Format::R32_UINT};
    gfxDesc.depthFormat = rhi::Format::D32_FLOAT;
    gfxDesc.cullMode = rhi::CullMode::None;
    gfxDesc.depthTestEnable = true;
    gfxDesc.depthWriteEnable = true;
    gfxDesc.depthCompareOp = rhi::CompareOp::GreaterOrEqual; // Reversed-Z!
    gfxDesc.debugName = "Cyveyl.Pipeline.VisBufferIndirect";

    auto gpInd = device_->createGraphicsPipeline(gfxDesc);
    if (!gpInd) {
        shutdown();
        return gpInd.status();
    }
    indirectVisPipeline_ = gpInd.value();

    // Optional VK_EXT_mesh_shader pipeline when supported by GPU
    if (device_->capabilities().hasMeshShaders) {
        auto msVis = loadStage("Cyveyl.VisBufferMS", "cyveyl/geometry/VisibilityBuffer.slang",
                               "msVisBuffer", rhi::ShaderStage::Mesh, "VisibilityBuffer.ms.spv");
        auto fsMesh =
            loadStage("Cyveyl.VisBufferMeshFS", "cyveyl/geometry/VisibilityBuffer.slang",
                      "fsVisBufferMesh", rhi::ShaderStage::Fragment, "VisibilityBufferMesh.fs.spv");
        if (msVis && fsMesh) {
            rhi::GraphicsPipelineDesc meshDesc = gfxDesc;
            meshDesc.vertexShader = {};
            meshDesc.meshShader = msVis.value();
            meshDesc.fragmentShader = fsMesh.value();
            meshDesc.debugName = "Cyveyl.Pipeline.VisBufferMesh";
            auto gpMesh = device_->createGraphicsPipeline(meshDesc);
            if (gpMesh) {
                meshVisPipeline_ = gpMesh.value();
                meshPipeline_ = meshVisPipeline_;
            }
        }
    }

    rhi::SamplerDesc sampDesc{};
    sampDesc.minFilter = rhi::FilterMode::Nearest;
    sampDesc.magFilter = rhi::FilterMode::Nearest;
    sampDesc.mipFilter = rhi::FilterMode::Nearest;
    sampDesc.addressU = rhi::SamplerAddressMode::ClampToEdge;
    sampDesc.addressV = rhi::SamplerAddressMode::ClampToEdge;
    sampDesc.debugName = "Cyveyl.HizSampler";
    auto sampRes = device_->createSampler(sampDesc);
    if (!sampRes) {
        shutdown();
        return sampRes.status();
    }
    hizSampler_ = sampRes.value();

    // Allocate GPU-driven indirect culling & draw buffers
    auto makeBuf = [&](u64 bytes, rhi::BufferUsage usage, rhi::MemoryUsage mem,
                       const char* name) -> Result<rhi::BufferHandle> {
        rhi::BufferDesc bd{};
        bd.size = bytes;
        bd.usage = usage;
        bd.memory = mem;
        bd.debugName = name;
        return device_->createBuffer(bd);
    };

    auto bVis = makeBuf(static_cast<u64>(maxClusters_) * sizeof(scene::GpuVisibleCluster),
                        rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                            rhi::BufferUsage::TransferDst,
                        rhi::MemoryUsage::GpuOnly, "Cyveyl.VisibleClusters");
    auto bDraw = makeBuf(static_cast<u64>(maxClusters_) * 16ull,
                         rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                             rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst,
                         rhi::MemoryUsage::GpuOnly, "Cyveyl.IndirectDrawArgs");
    auto bMesh = makeBuf(64ull,
                         rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                             rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst,
                         rhi::MemoryUsage::GpuOnly, "Cyveyl.IndirectMeshArgs");
    auto bCnt = makeBuf(64ull,
                        rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                            rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst |
                            rhi::BufferUsage::TransferSrc,
                        rhi::MemoryUsage::GpuOnly, "Cyveyl.VisibleCount");
    auto bOne = makeBuf(16ull,
                        rhi::BufferUsage::Indirect | rhi::BufferUsage::TransferDst,
                        rhi::MemoryUsage::CpuToGpu, "Cyveyl.MeshDispatchCountOne");
    auto bPick = makeBuf(sizeof(GpuPickResultData),
                         rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                             rhi::BufferUsage::TransferSrc,
                         rhi::MemoryUsage::GpuToCpu, "Cyveyl.PickResult");

    if (!bVis || !bDraw || !bMesh || !bCnt || !bOne || !bPick) {
        shutdown();
        return Status::error(StatusCode::AllocationFailed,
                             "Failed to allocate VisibilityBuffer indirect buffers");
    }
    visibleClustersBuf_ = bVis.value();
    indirectDrawArgsBuf_ = bDraw.value();
    indirectMeshArgsBuf_ = bMesh.value();
    visibleCountBuf_ = bCnt.value();
    meshCountOneBuf_ = bOne.value();
    pickResultBuf_ = bPick.value();

    const u32 one = 1u;
    (void)device_->uploadBuffer(meshCountOneBuf_, &one, sizeof(one));

    return Status::ok();
}

void VisibilityBufferPipeline::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    device_->destroyPipeline(cullPipeline_);
    device_->destroyPipeline(hizPipeline_);
    device_->destroyPipeline(indirectVisPipeline_);
    device_->destroyPipeline(meshVisPipeline_);
    device_->destroyPipeline(debugVisPipeline_);
    device_->destroyPipeline(pickPipeline_);
    device_->destroySampler(hizSampler_);
    device_->destroyBuffer(visibleClustersBuf_);
    device_->destroyBuffer(indirectDrawArgsBuf_);
    device_->destroyBuffer(indirectMeshArgsBuf_);
    device_->destroyBuffer(visibleCountBuf_);
    device_->destroyBuffer(meshCountOneBuf_);
    device_->destroyBuffer(pickResultBuf_);
    device_->destroyTexture(hizTex_);

    cullPipeline_ = {};
    hizPipeline_ = {};
    indirectVisPipeline_ = {};
    meshVisPipeline_ = {};
    meshPipeline_ = {};
    debugVisPipeline_ = {};
    pickPipeline_ = {};
    hizSampler_ = {};
    visibleClustersBuf_ = {};
    indirectDrawArgsBuf_ = {};
    indirectMeshArgsBuf_ = {};
    visibleCountBuf_ = {};
    meshCountOneBuf_ = {};
    pickResultBuf_ = {};
    hizTex_ = {};
    hizExtent_ = {0u, 0u};
    hizMipCount_ = 1u;
    hizHistoryValid_ = false;
    device_ = nullptr;
}

Status VisibilityBufferPipeline::ensureHizTexture(Extent2D viewport) {
    if (hizTex_.valid() && hizExtent_ == viewport) {
        return Status::ok();
    }
    if (hizTex_.valid()) {
        (void)device_->waitIdle();
        device_->destroyTexture(hizTex_);
        hizTex_ = {};
    }

    hizExtent_ = viewport;
    hizMipCount_ = computeMipCount(viewport);
    hizHistoryValid_ = false;

    rhi::TextureDesc td{};
    td.extent = {viewport.width, viewport.height, 1u};
    td.mipLevels = hizMipCount_;
    td.format = rhi::Format::R32_FLOAT;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage |
               rhi::TextureUsage::TransferDst;
    td.debugName = "Cyveyl.HiZPyramid";

    auto res = device_->createTexture(td);
    if (!res) {
        return res.status();
    }
    hizTex_ = res.value();
    return Status::ok();
}

Status VisibilityBufferPipeline::addPasses(graph::RenderGraph& rg, const scene::GpuScene& scene,
                                           Extent2D viewport,
                                           const VisibilityBufferSettings& settings,
                                           VisibilityPassOutputs& out) {
    if (device_ == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "VisibilityBufferPipeline is not initialized");
    }
    Status st = ensureHizTexture(viewport);
    if (!st.isOk()) {
        return st;
    }

    const bool useMesh = settings.preferMeshShaders && meshVisPipeline_.valid();
    out.usedMeshShaders = useMesh;

    rhi::TextureDesc visDesc{};
    visDesc.extent = {viewport.width, viewport.height, 1u};
    visDesc.format = rhi::Format::R32_UINT;
    visDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled |
                    rhi::TextureUsage::TransferSrc;
    out.visBuffer = rg.createTexture("VisibilityBuffer", visDesc);

    rhi::TextureDesc depthDesc{};
    depthDesc.extent = {viewport.width, viewport.height, 1u};
    depthDesc.format = rhi::Format::D32_FLOAT;
    depthDesc.usage = rhi::TextureUsage::DepthStencilAttachment | rhi::TextureUsage::Sampled |
                      rhi::TextureUsage::TransferSrc;
    out.depthBuffer = rg.createTexture("DepthReversedZ", depthDesc);

    rhi::TextureDesc hizDesc{};
    hizDesc.extent = {viewport.width, viewport.height, 1u};
    hizDesc.mipLevels = hizMipCount_;
    hizDesc.format = rhi::Format::R32_FLOAT;
    hizDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    out.hizPyramid = rg.importTexture(
        "HiZPyramid", hizTex_, hizDesc,
        hizHistoryValid_ ? rhi::TextureLayout::ShaderReadOnly : rhi::TextureLayout::Undefined,
        rhi::TextureLayout::ShaderReadOnly);

    rhi::BufferDesc dummyDesc{};
    out.visibleClusters = rg.importBuffer("VisibleClusters", visibleClustersBuf_, dummyDesc);
    out.visibleCount = rg.importBuffer("VisibleCount", visibleCountBuf_, dummyDesc);
    const auto rgDrawArgs = rg.importBuffer("IndirectDrawArgs", indirectDrawArgsBuf_, dummyDesc);
    const auto rgMeshArgs = rg.importBuffer("IndirectMeshArgs", indirectMeshArgsBuf_, dummyDesc);

    const auto sceneBufs = scene.gpuBuffers();
    const bool useHizThisFrame = settings.enableHizOcclusionCull && hizHistoryValid_;

    // Pass 1: Clear indirect counters
    rg.addPass(
        "ClearClusterCounters", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.writeBuffer(out.visibleCount, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
            b.writeBuffer(rgMeshArgs, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
        },
        [visCnt = out.visibleCount, rgMeshArgs](const graph::RenderGraphContext& ctx,
                                                rhi::CommandList& cmd) {
            cmd.fillBuffer(ctx.buffer(visCnt), 0ull, 16ull, 0u);
            cmd.fillBuffer(ctx.buffer(rgMeshArgs), 0ull, 16ull, 0u);
        });

    // Pass 2: GPU Cluster Culling (Frustum + Normal Cone + optional Hi-Z)
    rg.addPass(
        "ClusterCull", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            if (useHizThisFrame) {
                b.readSampledTexture(out.hizPyramid, rhi::PipelineStage::ComputeShader);
            }
            b.writeBuffer(out.visibleClusters, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            b.writeBuffer(out.visibleCount, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            b.writeBuffer(rgDrawArgs, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            b.writeBuffer(rgMeshArgs, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
        },
        [this, sceneBufs, settings, useHizThisFrame](const graph::RenderGraphContext&,
                                                     rhi::CommandList& cmd) {
            if (sceneBufs.totalClusterTasks == 0u) {
                return;
            }
            u32 flags = 0u;
            if (settings.enableFrustumCull) {
                flags |= 1u;
            }
            if (settings.enableNormalConeCull) {
                flags |= 2u;
            }
            if (useHizThisFrame) {
                flags |= 4u;
            }

            ClusterCullPushConstants pc{};
            pc.cameraAddr = sceneBufs.cameraAddr;
            pc.meshesAddr = sceneBufs.meshesAddr;
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.tasksAddr = sceneBufs.clusterTasksAddr;
            pc.outVisibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
            pc.outDrawArgsAddr = device_->getBufferDeviceAddress(indirectDrawArgsBuf_);
            pc.outMeshArgsAddr = device_->getBufferDeviceAddress(indirectMeshArgsBuf_);
            pc.outVisibleCountAddr = device_->getBufferDeviceAddress(visibleCountBuf_);
            pc.taskCount = std::min(sceneBufs.totalClusterTasks, maxClusters_);
            pc.hizSampledIndex =
                useHizThisFrame ? device_->textureInfo(hizTex_).value().bindlessSampledIndex
                                : kInvalidBindlessIndex;
            pc.hizSamplerIndex = device_->getSamplerBindlessIndex(hizSampler_);
            pc.cullFlags = flags;

            cmd.bindComputePipeline(cullPipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch((pc.taskCount + 63u) / 64u, 1u, 1u);
        });

    // Pass 3: Visibility Buffer Rasterization (VK_EXT_mesh_shader or Compute/Indirect fallback)
    rg.addPass(
        useMesh ? "VisibilityBuffer_MeshShader" : "VisibilityBuffer_Indirect",
        rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            const auto shaderStage =
                useMesh ? rhi::PipelineStage::MeshShader : rhi::PipelineStage::VertexShader;
            b.readBuffer(out.visibleClusters, shaderStage, rhi::AccessFlags::ShaderRead);
            b.readBuffer(out.visibleCount, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            b.readBuffer(rgDrawArgs, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            b.readBuffer(rgMeshArgs, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            b.writeColorAttachment(out.visBuffer);
            b.writeDepthAttachment(out.depthBuffer);
        },
        [this, sceneBufs, viewport, useMesh, visHandle = out.visBuffer,
         depthHandle = out.depthBuffer](const graph::RenderGraphContext& ctx,
                                        rhi::CommandList& cmd) {
            rhi::RenderingAttachment colorAtt{};
            colorAtt.texture = ctx.texture(visHandle);
            colorAtt.layout = rhi::TextureLayout::ColorAttachment;
            colorAtt.loadOp = rhi::LoadOp::Clear;
            colorAtt.storeOp = rhi::StoreOp::Store;
            colorAtt.clearColor = {{0.0f, 0.0f, 0.0f, 0.0f}};

            rhi::RenderingAttachment depthAtt{};
            depthAtt.texture = ctx.texture(depthHandle);
            depthAtt.layout = rhi::TextureLayout::DepthStencilAttachment;
            depthAtt.loadOp = rhi::LoadOp::Clear;
            depthAtt.storeOp = rhi::StoreOp::Store;
            depthAtt.clearDepthStencil = {0.0f, 0u}; // Reversed-Z far = 0.0

            rhi::RenderingInfo ri{};
            ri.renderArea = {{0, 0}, viewport};
            ri.colorAttachments = {colorAtt};
            ri.hasDepthAttachment = true;
            ri.depthAttachment = depthAtt;

            cmd.beginRendering(ri);
            cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(viewport.width),
                                     static_cast<f32>(viewport.height), 0.0f, 1.0f});
            cmd.setScissor(Rect2D{{0, 0}, viewport});

            VisBufferPushConstants pc{};
            pc.cameraAddr = sceneBufs.cameraAddr;
            pc.meshesAddr = sceneBufs.meshesAddr;
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.visibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
            pc.materialsAddr = sceneBufs.materialsAddr;

            if (useMesh) {
                cmd.bindGraphicsPipeline(meshVisPipeline_);
                cmd.pushConstants(pc);
                cmd.drawMeshTasksIndirectCount(indirectMeshArgsBuf_, 0ull, meshCountOneBuf_, 0ull,
                                               1u, 12u);
            } else {
                cmd.bindGraphicsPipeline(indirectVisPipeline_);
                cmd.pushConstants(pc);
                cmd.drawIndirectCount(indirectDrawArgsBuf_, 0ull, visibleCountBuf_, 0ull,
                                      maxClusters_, 16u);
            }

            cmd.endRendering();
        });

    // Pass 4: Build Hi-Z Pyramid from Reversed-Z Depth Buffer (feeds next frame / 2-pass Hi-Z)
    rg.addPass(
        "BuildHiZPyramid", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readTexture(out.depthBuffer, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderRead, rhi::TextureLayout::DepthStencilReadOnly);
            b.writeStorageTexture(out.hizPyramid, rhi::PipelineStage::ComputeShader);
        },
        [this, viewport, depthHandle = out.depthBuffer,
         hizHandle = out.hizPyramid](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            const auto depthInfo = device_->textureInfo(ctx.texture(depthHandle)).value();
            const auto hizInfo = device_->textureInfo(ctx.texture(hizHandle)).value();

            cmd.bindComputePipeline(hizPipeline_);

            // Mip 0: copy Reversed-Z depth -> Hi-Z mip 0
            HizDownsamplePushConstants pc0{};
            pc0.srcSampledIndex = depthInfo.bindlessSampledIndex;
            pc0.dstStorageIndex = hizInfo.bindlessMipStorageIndices[0];
            pc0.srcWidth = viewport.width;
            pc0.srcHeight = viewport.height;
            pc0.dstWidth = viewport.width;
            pc0.dstHeight = viewport.height;
            pc0.srcMip = 0u;
            cmd.pushConstants(pc0);
            cmd.dispatch((viewport.width + 7u) / 8u, (viewport.height + 7u) / 8u, 1u);

            // Downsample mip i-1 -> mip i with per-mip Sync2 layout barriers
            u32 srcW = viewport.width;
            u32 srcH = viewport.height;
            for (u32 mip = 1u; mip < hizMipCount_; ++mip) {
                const u32 dstW = std::max(1u, srcW >> 1u);
                const u32 dstH = std::max(1u, srcH >> 1u);

                // Transition previous mip (mip - 1) from General -> ShaderReadOnly for sampling
                rhi::BarrierBatch b{};
                rhi::TextureBarrierDesc tb{};
                tb.texture = ctx.texture(hizHandle);
                tb.srcStage = rhi::PipelineStage::ComputeShader;
                tb.srcAccess = rhi::AccessFlags::ShaderWrite;
                tb.dstStage = rhi::PipelineStage::ComputeShader;
                tb.dstAccess = rhi::AccessFlags::ShaderRead;
                tb.oldLayout = rhi::TextureLayout::General;
                tb.newLayout = rhi::TextureLayout::ShaderReadOnly;
                tb.baseMipLevel = mip - 1u;
                tb.mipLevelCount = 1u;
                b.textureBarriers.push_back(tb);
                cmd.pipelineBarrier(b);

                HizDownsamplePushConstants pc{};
                pc.srcSampledIndex = hizInfo.bindlessSampledIndex;
                pc.dstStorageIndex = hizInfo.bindlessMipStorageIndices[mip];
                pc.srcWidth = srcW;
                pc.srcHeight = srcH;
                pc.dstWidth = dstW;
                pc.dstHeight = dstH;
                pc.srcMip = mip - 1u;
                cmd.pushConstants(pc);
                cmd.dispatch((dstW + 7u) / 8u, (dstH + 7u) / 8u, 1u);

                srcW = dstW;
                srcH = dstH;
            }

            // Bring all lower mips [0 .. hizMipCount_ - 2] back to General so the RenderGraph's
            // uniform per-resource state tracking (General -> ShaderReadOnly epilogue) matches 100%!
            if (hizMipCount_ > 1u) {
                rhi::BarrierBatch b{};
                rhi::TextureBarrierDesc tb{};
                tb.texture = ctx.texture(hizHandle);
                tb.srcStage = rhi::PipelineStage::ComputeShader;
                tb.srcAccess = rhi::AccessFlags::ShaderRead;
                tb.dstStage = rhi::PipelineStage::ComputeShader;
                tb.dstAccess = rhi::AccessFlags::ShaderWrite;
                tb.oldLayout = rhi::TextureLayout::ShaderReadOnly;
                tb.newLayout = rhi::TextureLayout::General;
                tb.baseMipLevel = 0u;
                tb.mipLevelCount = hizMipCount_ - 1u;
                b.textureBarriers.push_back(tb);
                cmd.pipelineBarrier(b);
            }
        });

    hizHistoryValid_ = true;
    return Status::ok();
}

void VisibilityBufferPipeline::addDebugViewPass(graph::RenderGraph& rg,
                                                const scene::GpuScene& scene,
                                                const VisibilityPassOutputs& visOut,
                                                graph::RgTextureHandle outColor, Extent2D viewport,
                                                debug::DebugViewMode mode) {
    const auto sceneBufs = scene.gpuBuffers();
    rg.addPass(
        std::string("DebugView_") + debug::debugViewName(mode), rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
            b.readTexture(visOut.depthBuffer, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderRead, rhi::TextureLayout::DepthStencilReadOnly);
            b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeStorageTexture(outColor, rhi::PipelineStage::ComputeShader);
        },
        [this, sceneBufs, viewport, mode, visHandle = visOut.visBuffer,
         depthHandle = visOut.depthBuffer,
         outHandle = outColor](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            const auto visInfo = device_->textureInfo(ctx.texture(visHandle)).value();
            const auto depthInfo = device_->textureInfo(ctx.texture(depthHandle)).value();
            const auto outInfo = device_->textureInfo(ctx.texture(outHandle)).value();

            DebugVisPushConstants pc{};
            pc.cameraAddr = sceneBufs.cameraAddr;
            pc.meshesAddr = sceneBufs.meshesAddr;
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.visibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
            pc.visBufferSampledIndex = visInfo.bindlessSampledIndex;
            pc.depthSampledIndex = depthInfo.bindlessSampledIndex;
            pc.outColorStorageIndex = outInfo.bindlessStorageIndex;
            pc.debugMode = static_cast<u32>(mode);
            pc.width = viewport.width;
            pc.height = viewport.height;

            cmd.bindComputePipeline(debugVisPipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch((viewport.width + 7u) / 8u, (viewport.height + 7u) / 8u, 1u);
        });
}

void VisibilityBufferPipeline::addPickPass(graph::RenderGraph& rg, const scene::GpuScene& scene,
                                           const VisibilityPassOutputs& visOut, Extent2D viewport,
                                           u32 pixelX, u32 pixelY) {
    const auto sceneBufs = scene.gpuBuffers();
    rhi::BufferDesc dummy{};
    const auto rgPick = rg.importBuffer("GpuPickResult", pickResultBuf_, dummy);
    rg.addPass(
        "VisibilityBuffer_GpuPick", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
            b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeBuffer(rgPick, rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderWrite);
            b.setSideEffect();
        },
        [this, sceneBufs, viewport, pixelX, pixelY,
         visHandle = visOut.visBuffer](const graph::RenderGraphContext& ctx,
                                       rhi::CommandList& cmd) {
            const auto visInfo = device_->textureInfo(ctx.texture(visHandle)).value();
            PickPushConstants pc{};
            pc.cameraAddr = sceneBufs.cameraAddr;
            pc.meshesAddr = sceneBufs.meshesAddr;
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.visibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
            pc.outResultAddr = device_->getBufferDeviceAddress(pickResultBuf_);
            pc.visBufferSampledIndex = visInfo.bindlessSampledIndex;
            pc.pixelX = pixelX;
            pc.pixelY = pixelY;
            pc.width = viewport.width;
            pc.height = viewport.height;

            cmd.bindComputePipeline(pickPipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch(1u, 1u, 1u);
        });
}

PickResult VisibilityBufferPipeline::readPickResult(
    const cyprisme::WorldPos& cameraWorldPos) const {
    PickResult out{};
    if (device_ == nullptr || !pickResultBuf_.valid()) {
        return out;
    }
    GpuPickResultData raw{};
    if (!device_->readBuffer(pickResultBuf_, &raw, sizeof(raw)).isOk()) {
        return out;
    }
    out.hit = (raw.hit != 0u);
    out.instanceIndex = raw.instanceIndex;
    out.meshIndex = raw.meshIndex;
    out.meshletIndex = raw.meshletIndex;
    out.triangleIndex = raw.triangleIndex;
    out.materialIndex = raw.materialIndex;
    out.posCamRel = {raw.posCamRelAndDepth[0], raw.posCamRelAndDepth[1], raw.posCamRelAndDepth[2]};
    out.linearDepth = raw.posCamRelAndDepth[3];
    if (out.hit) {
        out.worldPos = {
            cameraWorldPos.x + static_cast<f64>(out.posCamRel.x),
            cameraWorldPos.y + static_cast<f64>(out.posCamRel.y),
            cameraWorldPos.z + static_cast<f64>(out.posCamRel.z),
        };
    }
    return out;
}

} // namespace cyveyl::renderer
