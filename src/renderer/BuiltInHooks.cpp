#include "cyveyl/renderer/BuiltInHooks.h"

#include <algorithm>

namespace cyveyl::renderer {

namespace {

struct TemporalUpscalePushGpu {
    u32 inputHdrSampledIndex = 0u;
    u32 historyHdrSampledIndex = 0u;
    u32 motionSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 samplerIndex = 0u;
    u32 outUpscaledStorageIndex = 0u;
    u32 renderW = 0u;
    u32 renderH = 0u;
    u32 displayW = 0u;
    u32 displayH = 0u;
    f32 jitterNdcX = 0.0f;
    f32 jitterNdcY = 0.0f;
    u32 historyValid = 0u;
    f32 sharpness = 0.65f;
    u32 depthIsLinear = 0u; // 0 = reversed-Z depth, 1 = linear distance (0 = sky)
    u32 pad1 = 0u;
};

struct JointBilateralPushGpu {
    u32 noisyHdrSampledIndex = 0u;
    u32 albedoSampledIndex = 0u;
    u32 normalRoughSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 motionSampledIndex = 0u;
    u32 emissionSampledIndex = 0u;
    u32 prevDemodSampledIndex = 0u;
    u32 samplerIndex = 0u;
    u32 outStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 historyValid = 0u;
    u32 stepSize = 1u;
    u32 isFinalPass = 0u;
    f32 temporalAlpha = 0.2f;
    f32 pad0 = 0.0f;
};

} // namespace

// ============================================================================
// SpatialTemporalUpscalerHook (FSR-Style Catmull-Rom TAAU + RCAS Sharpening)
// ============================================================================

SpatialTemporalUpscalerHook::~SpatialTemporalUpscalerHook() {
    shutdown();
}

Status SpatialTemporalUpscalerHook::initialize(rhi::Device& device,
                                               shader::ShaderSystem& shaderSys,
                                               const std::filesystem::path& shaderSourceRoot,
                                               const std::filesystem::path& precompiledSpvDir) {
    shutdown();
    device_ = &device;

    auto loadCs = [&](std::string key, std::string entry,
                      std::string spv) -> Result<rhi::ShaderHandle> {
        shader::ShaderCompileRequest req{};
        req.sourcePath = shaderSourceRoot / "cyveyl/postprocess/FsrStyleUpscaler.slang";
        req.entryPoint = std::move(entry);
        req.stage = rhi::ShaderStage::Compute;
        req.precompiledSpirvPath = precompiledSpvDir / spv;
        return shaderSys.registerShader(std::move(key), req);
    };

    auto csUp = loadCs("Cyveyl.FsrUpscaleCS", "csTemporalSuperRes", "FsrTemporalUpscale.cs.spv");
    auto csRcas = loadCs("Cyveyl.FsrRcasCS", "csRcasSharpen", "FsrRcasSharpen.cs.spv");
    if (!csUp || !csRcas) {
        shutdown();
        return Status::error(StatusCode::ShaderCompileFailed,
                             "Failed to register SpatialTemporalUpscalerHook shaders");
    }

    auto pUp =
        device_->createComputePipeline({csUp.value(), "Cyveyl.Pipeline.FsrTemporalUpscale"});
    auto pRcas = device_->createComputePipeline({csRcas.value(), "Cyveyl.Pipeline.FsrRcasSharpen"});
    if (!pUp || !pRcas) {
        shutdown();
        return Status::error(StatusCode::PipelineCreationFailed,
                             "Failed to create SpatialTemporalUpscalerHook pipelines");
    }
    temporalUpscalePipeline_ = pUp.value();
    rcasPipeline_ = pRcas.value();

    rhi::SamplerDesc sd{};
    sd.minFilter = rhi::FilterMode::Linear;
    sd.magFilter = rhi::FilterMode::Linear;
    sd.mipFilter = rhi::FilterMode::Linear;
    sd.debugName = "Cyveyl.UpscalerLinearSampler";
    auto sRes = device_->createSampler(sd);
    if (!sRes) {
        shutdown();
        return sRes.status();
    }
    linearSampler_ = sRes.value();
    return Status::ok();
}

void SpatialTemporalUpscalerHook::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    // Frames still in flight may use these objects. The RHI has no deferred pipeline destruction:
    // wait for the GPU before destroying the pipelines; the sampler and the history are retired.
    if (temporalUpscalePipeline_.valid() || rcasPipeline_.valid()) {
        (void)device_->waitIdle();
    }
    device_->destroyPipeline(temporalUpscalePipeline_);
    device_->destroyPipeline(rcasPipeline_);
    device_->retireSampler(linearSampler_);
    device_->retireTexture(historyTex_);
    temporalUpscalePipeline_ = {};
    rcasPipeline_ = {};
    linearSampler_ = {};
    historyTex_ = {};
    historyExtent_ = {0u, 0u};
    historyValid_ = false;
    pendingCommit_ = false;
    device_ = nullptr;
}

Status SpatialTemporalUpscalerHook::ensureHistoryTexture(Extent2D displayExtent) {
    if (historyTex_.valid() && historyExtent_ == displayExtent) {
        return Status::ok();
    }
    if (historyTex_.valid()) {
        // GPU-safe deferred destruction (in-flight frames may still read the old history)
        device_->retireTexture(historyTex_);
        historyTex_ = {};
    }
    historyExtent_ = displayExtent;
    historyValid_ = false;
    pendingCommit_ = false;

    rhi::TextureDesc td{};
    td.extent = {displayExtent.width, displayExtent.height, 1u};
    td.format = rhi::Format::RGBA16_FLOAT;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    td.debugName = "Cyveyl.UpscalerHistory";
    auto res = device_->createTexture(td);
    if (!res) {
        return res.status();
    }
    historyTex_ = res.value();
    return Status::ok();
}

Status SpatialTemporalUpscalerHook::addUpscalePasses(graph::RenderGraph& rg,
                                                     const UpscalerInputs& inputs) {
    if (device_ == nullptr || !temporalUpscalePipeline_.valid() || !rcasPipeline_.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "SpatialTemporalUpscalerHook is not initialized");
    }
    Status st = ensureHistoryTexture(inputs.displayExtent);
    if (!st.isOk()) {
        return st;
    }

    const bool useHist = historyValid_ && !inputs.resetHistory;

    rhi::TextureDesc dispDesc{};
    dispDesc.extent = {inputs.displayExtent.width, inputs.displayExtent.height, 1u};
    dispDesc.format = rhi::Format::RGBA16_FLOAT;
    dispDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;

    const auto rgHistory = rg.importTexture(
        "UpscalerHistory", historyTex_, dispDesc,
        useHist ? rhi::TextureLayout::ShaderReadOnly : rhi::TextureLayout::Undefined,
        rhi::TextureLayout::ShaderReadOnly);
    const auto rgTempUp = rg.createTexture("UpscalerTemporalOut", dispDesc);

    // Pass 1: Catmull-Rom Temporal Super-Resolution (renderExtent -> displayExtent)
    rg.addPass(
        "Upscaler_TemporalSuperRes", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(inputs.inputHdr, rhi::PipelineStage::ComputeShader);
            b.readSampledTexture(inputs.motionVectors, rhi::PipelineStage::ComputeShader);
            if (inputs.depthIsReversedZAttachment) {
                b.readTexture(inputs.linearDepth, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead,
                              rhi::TextureLayout::DepthStencilReadOnly);
            } else {
                b.readSampledTexture(inputs.linearDepth, rhi::PipelineStage::ComputeShader);
            }
            if (useHist) {
                b.readSampledTexture(rgHistory, rhi::PipelineStage::ComputeShader);
            }
            b.writeStorageTexture(rgTempUp);
        },
        [this, inputs, useHist, rgHistory,
         rgTempUp](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            TemporalUpscalePushGpu pc{};
            pc.inputHdrSampledIndex =
                device_->textureInfo(ctx.texture(inputs.inputHdr)).value().bindlessSampledIndex;
            pc.historyHdrSampledIndex =
                device_->textureInfo(ctx.texture(rgHistory)).value().bindlessSampledIndex;
            pc.motionSampledIndex = device_->textureInfo(ctx.texture(inputs.motionVectors))
                                        .value()
                                        .bindlessSampledIndex;
            pc.depthSampledIndex =
                device_->textureInfo(ctx.texture(inputs.linearDepth)).value().bindlessSampledIndex;
            pc.samplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
            pc.outUpscaledStorageIndex =
                device_->textureInfo(ctx.texture(rgTempUp)).value().bindlessStorageIndex;
            pc.renderW = inputs.renderExtent.width;
            pc.renderH = inputs.renderExtent.height;
            pc.displayW = inputs.displayExtent.width;
            pc.displayH = inputs.displayExtent.height;
            pc.jitterNdcX = inputs.jitterNdcX;
            pc.jitterNdcY = inputs.jitterNdcY;
            pc.historyValid = useHist ? 1u : 0u;
            pc.sharpness = sharpness_;
            // The closest-depth motion-vector dilation depends on the depth convention
            pc.depthIsLinear = inputs.depthIsReversedZAttachment ? 0u : 1u;

            cmd.bindComputePipeline(temporalUpscalePipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch((inputs.displayExtent.width + 7u) / 8u,
                         (inputs.displayExtent.height + 7u) / 8u, 1u);
        });

    // Pass 2: Copy unsharpened temporal accumulation into persistent history
    rg.addPass(
        "Upscaler_UpdateHistory", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(rgTempUp, rhi::PipelineStage::ComputeShader);
            b.writeStorageTexture(rgHistory);
        },
        [this, inputs, rgTempUp, rgHistory](const graph::RenderGraphContext& ctx,
                                            rhi::CommandList& cmd) {
            TemporalUpscalePushGpu pc{};
            pc.inputHdrSampledIndex =
                device_->textureInfo(ctx.texture(rgTempUp)).value().bindlessSampledIndex;
            pc.outUpscaledStorageIndex =
                device_->textureInfo(ctx.texture(rgHistory)).value().bindlessStorageIndex;
            pc.displayW = inputs.displayExtent.width;
            pc.displayH = inputs.displayExtent.height;
            pc.sharpness = 0.0f; // 0 sharpness = lossless history copy
            cmd.bindComputePipeline(rcasPipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch((inputs.displayExtent.width + 7u) / 8u,
                         (inputs.displayExtent.height + 7u) / 8u, 1u);
        });

    // Pass 3: Robust Contrast-Adaptive Sharpening (RCAS) -> final upscaled HDR
    rg.addPass(
        "Upscaler_RCAS_Sharpen", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(rgTempUp, rhi::PipelineStage::ComputeShader);
            b.writeStorageTexture(inputs.outUpscaledHdr);
        },
        [this, inputs, rgTempUp](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            TemporalUpscalePushGpu pc{};
            pc.inputHdrSampledIndex =
                device_->textureInfo(ctx.texture(rgTempUp)).value().bindlessSampledIndex;
            pc.outUpscaledStorageIndex =
                device_->textureInfo(ctx.texture(inputs.outUpscaledHdr))
                    .value()
                    .bindlessStorageIndex;
            pc.displayW = inputs.displayExtent.width;
            pc.displayH = inputs.displayExtent.height;
            pc.sharpness = sharpness_;
            cmd.bindComputePipeline(rcasPipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch((inputs.displayExtent.width + 7u) / 8u,
                         (inputs.displayExtent.height + 7u) / 8u, 1u);
        });

    // History becomes valid only once the Renderer reports a successful execution
    pendingCommit_ = true;
    return Status::ok();
}

void SpatialTemporalUpscalerHook::onFrameCommitted() noexcept {
    if (pendingCommit_) {
        historyValid_ = true;
        ++frameCount_;
    }
    pendingCommit_ = false;
}

void SpatialTemporalUpscalerHook::onFrameDiscarded() noexcept {
    if (pendingCommit_) {
        historyValid_ = false; // history may have been partially overwritten
    }
    pendingCommit_ = false;
}

// ============================================================================
// JointBilateralDenoiserHook (Albedo-Demodulated Temporal + Edge-Stopping 5x5)
// ============================================================================

JointBilateralDenoiserHook::~JointBilateralDenoiserHook() {
    shutdown();
}

Status JointBilateralDenoiserHook::initialize(rhi::Device& device,
                                              shader::ShaderSystem& shaderSys,
                                              const std::filesystem::path& shaderSourceRoot,
                                              const std::filesystem::path& precompiledSpvDir) {
    shutdown();
    device_ = &device;

    auto loadCs = [&](std::string key, std::string entry,
                      std::string spv) -> Result<rhi::ShaderHandle> {
        shader::ShaderCompileRequest req{};
        req.sourcePath = shaderSourceRoot / "cyveyl/denoise/JointBilateralDenoiser.slang";
        req.entryPoint = std::move(entry);
        req.stage = rhi::ShaderStage::Compute;
        req.precompiledSpirvPath = precompiledSpvDir / spv;
        return shaderSys.registerShader(std::move(key), req);
    };

    auto csTemp =
        loadCs("Cyveyl.JbDenoiseTempCS", "csJointBilateralTemporal", "JointBilateralTemporal.cs.spv");
    auto csSpat =
        loadCs("Cyveyl.JbDenoiseSpatCS", "csJointBilateralSpatial", "JointBilateralSpatial.cs.spv");
    if (!csTemp || !csSpat) {
        shutdown();
        return Status::error(StatusCode::ShaderCompileFailed,
                             "Failed to register JointBilateralDenoiserHook shaders");
    }

    auto pTemp =
        device_->createComputePipeline({csTemp.value(), "Cyveyl.Pipeline.JointBilateralTemporal"});
    auto pSpat =
        device_->createComputePipeline({csSpat.value(), "Cyveyl.Pipeline.JointBilateralSpatial"});
    if (!pTemp || !pSpat) {
        shutdown();
        return Status::error(StatusCode::PipelineCreationFailed,
                             "Failed to create JointBilateralDenoiserHook pipelines");
    }
    temporalPipeline_ = pTemp.value();
    spatialPipeline_ = pSpat.value();

    rhi::SamplerDesc sd{};
    sd.minFilter = rhi::FilterMode::Linear;
    sd.magFilter = rhi::FilterMode::Linear;
    sd.mipFilter = rhi::FilterMode::Linear;
    sd.debugName = "Cyveyl.DenoiserLinearSampler";
    auto sRes = device_->createSampler(sd);
    if (!sRes) {
        shutdown();
        return sRes.status();
    }
    linearSampler_ = sRes.value();
    return Status::ok();
}

void JointBilateralDenoiserHook::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    // Same rule as SpatialTemporalUpscalerHook::shutdown(): frames may still be in flight
    if (temporalPipeline_.valid() || spatialPipeline_.valid()) {
        (void)device_->waitIdle();
    }
    device_->destroyPipeline(temporalPipeline_);
    device_->destroyPipeline(spatialPipeline_);
    device_->retireSampler(linearSampler_);
    device_->retireTexture(demodHistory_[0]);
    device_->retireTexture(demodHistory_[1]);
    temporalPipeline_ = {};
    spatialPipeline_ = {};
    linearSampler_ = {};
    demodHistory_[0] = {};
    demodHistory_[1] = {};
    historyExtent_ = {0u, 0u};
    historyValid_ = false;
    pendingCommit_ = false;
    pingPong_ = 0u;
    device_ = nullptr;
}

Status JointBilateralDenoiserHook::ensureHistoryTextures(Extent2D extent) {
    if (demodHistory_[0].valid() && demodHistory_[1].valid() && historyExtent_ == extent) {
        return Status::ok();
    }
    if (demodHistory_[0].valid() || demodHistory_[1].valid()) {
        // GPU-safe deferred destruction (in-flight frames may still read the old history)
        device_->retireTexture(demodHistory_[0]);
        device_->retireTexture(demodHistory_[1]);
        demodHistory_[0] = {};
        demodHistory_[1] = {};
    }
    historyExtent_ = extent;
    historyValid_ = false;
    pendingCommit_ = false;
    pingPong_ = 0u;

    rhi::TextureDesc td{};
    td.extent = {extent.width, extent.height, 1u};
    td.format = rhi::Format::RGBA16_FLOAT;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    for (int i = 0; i < 2; ++i) {
        td.debugName = i == 0 ? "Cyveyl.JbDemodHist0" : "Cyveyl.JbDemodHist1";
        auto res = device_->createTexture(td);
        if (!res) {
            return res.status();
        }
        demodHistory_[i] = res.value();
    }
    return Status::ok();
}

Status JointBilateralDenoiserHook::addDenoisePasses(graph::RenderGraph& rg,
                                                    const DenoiserInputs& inputs) {
    if (device_ == nullptr || !temporalPipeline_.valid() || !spatialPipeline_.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "JointBilateralDenoiserHook is not initialized");
    }
    Status st = ensureHistoryTextures(inputs.extent);
    if (!st.isOk()) {
        return st;
    }

    const u32 curSlot = pingPong_;
    const u32 prevSlot = pingPong_ ^ 1u;
    const bool useHist = historyValid_ && !inputs.resetHistory;

    rhi::TextureDesc td{};
    td.extent = {inputs.extent.width, inputs.extent.height, 1u};
    td.format = rhi::Format::RGBA16_FLOAT;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;

    const auto rgPrev = rg.importTexture(
        "JbDemodPrev", demodHistory_[prevSlot], td,
        useHist ? rhi::TextureLayout::ShaderReadOnly : rhi::TextureLayout::Undefined,
        rhi::TextureLayout::ShaderReadOnly);
    const auto rgCur = rg.importTexture("JbDemodCur", demodHistory_[curSlot], td,
                                        rhi::TextureLayout::Undefined,
                                        rhi::TextureLayout::ShaderReadOnly);
    const auto rgSpatialA = rg.createTexture("JbSpatialStep1", td);

    // Pass 1: Albedo-demodulated temporal accumulation
    rg.addPass(
        "JointBilateral_Temporal", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(inputs.noisyHdr, rhi::PipelineStage::ComputeShader);
            b.readSampledTexture(inputs.albedo, rhi::PipelineStage::ComputeShader);
            b.readSampledTexture(inputs.motionVectors, rhi::PipelineStage::ComputeShader);
            b.readSampledTexture(inputs.emission, rhi::PipelineStage::ComputeShader);
            b.readSampledTexture(inputs.linearDepth, rhi::PipelineStage::ComputeShader);
            b.readSampledTexture(inputs.normalRoughness, rhi::PipelineStage::ComputeShader);
            if (useHist) {
                b.readSampledTexture(rgPrev, rhi::PipelineStage::ComputeShader);
            }
            b.writeStorageTexture(rgCur);
        },
        [this, inputs, useHist, rgPrev, rgCur](const graph::RenderGraphContext& ctx,
                                               rhi::CommandList& cmd) {
            JointBilateralPushGpu pc{};
            pc.noisyHdrSampledIndex =
                device_->textureInfo(ctx.texture(inputs.noisyHdr)).value().bindlessSampledIndex;
            pc.albedoSampledIndex =
                device_->textureInfo(ctx.texture(inputs.albedo)).value().bindlessSampledIndex;
            pc.motionSampledIndex =
                device_->textureInfo(ctx.texture(inputs.motionVectors)).value().bindlessSampledIndex;
            pc.emissionSampledIndex =
                device_->textureInfo(ctx.texture(inputs.emission)).value().bindlessSampledIndex;
            pc.depthSampledIndex =
                device_->textureInfo(ctx.texture(inputs.linearDepth)).value().bindlessSampledIndex;
            pc.normalRoughSampledIndex = device_->textureInfo(ctx.texture(inputs.normalRoughness))
                                             .value()
                                             .bindlessSampledIndex;
            pc.pad0 = 1.0f; // guides bound: enable depth/normal disocclusion rejection
            pc.prevDemodSampledIndex =
                device_->textureInfo(ctx.texture(rgPrev)).value().bindlessSampledIndex;
            pc.samplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
            pc.outStorageIndex =
                device_->textureInfo(ctx.texture(rgCur)).value().bindlessStorageIndex;
            pc.width = inputs.extent.width;
            pc.height = inputs.extent.height;
            pc.historyValid = useHist ? 1u : 0u;
            pc.temporalAlpha = temporalAlpha_;
            cmd.bindComputePipeline(temporalPipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch((inputs.extent.width + 7u) / 8u, (inputs.extent.height + 7u) / 8u, 1u);
        });

    // Pass 2 & 3: 2-stage edge-stopping Joint Bilateral spatial filter + albedo remodulation
    auto addSpatial = [&](const char* passName, graph::RgTextureHandle srcH,
                          graph::RgTextureHandle dstH, u32 stepSize, bool isFinal) {
        rg.addPass(
            passName, rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(srcH, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(inputs.albedo, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(inputs.normalRoughness, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(inputs.linearDepth, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(inputs.emission, rhi::PipelineStage::ComputeShader);
                b.writeStorageTexture(dstH);
            },
            [this, inputs, srcH, dstH, stepSize, isFinal](const graph::RenderGraphContext& ctx,
                                                          rhi::CommandList& cmd) {
                JointBilateralPushGpu pc{};
                pc.noisyHdrSampledIndex =
                    device_->textureInfo(ctx.texture(srcH)).value().bindlessSampledIndex;
                pc.albedoSampledIndex =
                    device_->textureInfo(ctx.texture(inputs.albedo)).value().bindlessSampledIndex;
                pc.normalRoughSampledIndex = device_->textureInfo(ctx.texture(inputs.normalRoughness))
                                                 .value()
                                                 .bindlessSampledIndex;
                pc.depthSampledIndex =
                    device_->textureInfo(ctx.texture(inputs.linearDepth)).value().bindlessSampledIndex;
                pc.emissionSampledIndex =
                    device_->textureInfo(ctx.texture(inputs.emission)).value().bindlessSampledIndex;
                pc.outStorageIndex =
                    device_->textureInfo(ctx.texture(dstH)).value().bindlessStorageIndex;
                pc.width = inputs.extent.width;
                pc.height = inputs.extent.height;
                pc.stepSize = stepSize;
                pc.isFinalPass = isFinal ? 1u : 0u;
                cmd.bindComputePipeline(spatialPipeline_);
                cmd.pushConstants(pc);
                cmd.dispatch((inputs.extent.width + 7u) / 8u, (inputs.extent.height + 7u) / 8u, 1u);
            });
    };

    addSpatial("JointBilateral_Spatial_Step1", rgCur, rgSpatialA, 1u, false);
    addSpatial("JointBilateral_Spatial_Step2_Remod", rgSpatialA, inputs.outDenoisedHdr, 2u, true);

    // Ping-pong flip + history validity are committed in onFrameCommitted()
    pendingCommit_ = true;
    return Status::ok();
}

void JointBilateralDenoiserHook::onFrameCommitted() noexcept {
    if (pendingCommit_) {
        historyValid_ = true;
        pingPong_ ^= 1u;
        ++frameCount_;
    }
    pendingCommit_ = false;
}

void JointBilateralDenoiserHook::onFrameDiscarded() noexcept {
    if (pendingCommit_) {
        historyValid_ = false;
    }
    pendingCommit_ = false;
}

} // namespace cyveyl::renderer
