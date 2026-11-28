#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/graph/GpuProfiler.h"
#include "cyveyl/graph/RenderGraph.h"
#include "cyveyl/renderer/DenoiserHook.h"
#include "cyveyl/renderer/RenderSettings.h"
#include "cyveyl/renderer/UpscalerHook.h"
#include "cyveyl/renderer/VisibilityBufferPipeline.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/scene/Camera.h"
#include "cyveyl/scene/GpuScene.h"
#include "cyveyl/scene/RtScene.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <filesystem>
#include <memory>

namespace cyveyl::renderer {

struct RendererDesc {
    std::filesystem::path shaderSourceRoot;
    std::filesystem::path precompiledSpvDir;
    u32 shadowMapResolution = 1024u;
};

struct RenderTargetDesc {
    rhi::TextureHandle colorTarget{};
    Extent2D extent{1280u, 720u};
    rhi::Format format = rhi::Format::RGBA8_UNORM;
    rhi::TextureLayout initialLayout = rhi::TextureLayout::Undefined;
    rhi::TextureLayout finalLayout = rhi::TextureLayout::TransferSrc;
};

class Renderer {
public:
    Renderer() = default;
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    [[nodiscard]] Status initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                    const RendererDesc& desc);
    void shutdown();

    // Renders one complete frame in the active RenderMode into `target` (offscreen texture or
    // swapchain image). Synchronizes via timeline semaphores and optionally captures GPU timings.
    [[nodiscard]] Status renderFrame(scene::GpuScene& scene, scene::Camera& camera,
                                     const RenderTargetDesc& target,
                                     const RenderSettings& settings,
                                     graph::GpuProfiler* profiler = nullptr);

    void resetTemporalHistory() noexcept {
        taaHistoryValid_ = false;
        ptAccumSampleCount_ = 0u;
        rtPtHistoryValid_ = false;
        rtPtPingPong_ = 0u;
        visPipeline_.invalidateHizHistory();
    }

    // Optional external denoiser hook (e.g. NRD / OIDN); nullptr uses Cyveyl's native SVGF denoiser.
    void setDenoiserHook(DenoiserHook* hook) noexcept {
        denoiserHook_ = hook;
    }
    [[nodiscard]] DenoiserHook* denoiserHook() const noexcept {
        return denoiserHook_;
    }

    // Optional external upscaler hook (e.g. DLSS-RR / FSR / XeSS); nullptr uses native TAA.
    void setUpscalerHook(UpscalerHook* hook) noexcept {
        upscalerHook_ = hook;
    }
    [[nodiscard]] UpscalerHook* upscalerHook() const noexcept {
        return upscalerHook_;
    }

    [[nodiscard]] u32 pathTraceAccumulatedSamples() const noexcept {
        return ptAccumSampleCount_;
    }

    [[nodiscard]] const VisibilityBufferPipeline& visibilityPipeline() const noexcept {
        return visPipeline_;
    }

    // Last single-pixel GPU VisibilityBuffer pick result (valid after renderFrame with enablePick=true).
    [[nodiscard]] const PickResult& lastPickResult() const noexcept {
        return lastPickResult_;
    }

    [[nodiscard]] const scene::RtScene* rtScene() const noexcept {
        return rtScene_.get();
    }
    [[nodiscard]] scene::RtScene* rtScene() noexcept {
        return rtScene_.get();
    }

private:
    [[nodiscard]] Status ensureHistoryResources(Extent2D viewport);
    [[nodiscard]] Status ensureRealtimePtResources(Extent2D viewport);
    [[nodiscard]] cyprisme::Mat4 computeDirectionalShadowViewProj(
        const scene::GpuScene& scene) const noexcept;

    rhi::Device* device_ = nullptr;
    VisibilityBufferPipeline visPipeline_{};
    std::unique_ptr<scene::RtScene> rtScene_;
    DenoiserHook* denoiserHook_ = nullptr;
    UpscalerHook* upscalerHook_ = nullptr;

    rhi::PipelineHandle shadowPipeline_{};
    rhi::PipelineHandle gtaoPipeline_{};
    rhi::PipelineHandle resolvePipeline_{};
    rhi::PipelineHandle hybridPipeline_{};
    rhi::PipelineHandle offlinePtPipeline_{};
    rhi::PipelineHandle wfPrimaryPipeline_{};
    rhi::PipelineHandle wfBucketPrefixPipeline_{};
    rhi::PipelineHandle wfBucketScatterPipeline_{};
    rhi::PipelineHandle restirDiInitialPipeline_{};
    rhi::PipelineHandle restirDiReusePipeline_{};
    rhi::PipelineHandle wfTracePipeline_{};
    rhi::PipelineHandle restirGiReusePipeline_{};
    rhi::PipelineHandle svgfTemporalPipeline_{};
    rhi::PipelineHandle svgfAtrousPipeline_{};
    rhi::PipelineHandle taaPipeline_{};
    rhi::PipelineHandle autoExposurePipeline_{};
    rhi::PipelineHandle bloomPipeline_{};
    rhi::PipelineHandle toneMapPipeline_{};

    rhi::SamplerHandle linearSampler_{};
    rhi::BufferHandle resolveParamsBuf_{};
    rhi::BufferHandle hybridParamsBuf_{};
    rhi::BufferHandle ptParamsBuf_{};
    rhi::BufferHandle wfPrimaryParamsBuf_{};
    rhi::BufferHandle wfSortParamsBuf_{};
    rhi::BufferHandle restirDiParamsBuf_{};
    rhi::BufferHandle wfTraceParamsBuf_{};
    rhi::BufferHandle restirGiParamsBuf_{};
    rhi::BufferHandle exposureBuf_{};

    // Wavefront + ReSTIR DI/GI + SVGF persistent resources (resized on viewport change)
    rhi::BufferHandle wfSurfacesBuf_{};
    rhi::BufferHandle wfRayQueueBuf_{};
    rhi::BufferHandle wfSortedRayQueueBuf_{};
    rhi::BufferHandle wfQueueCounterBuf_{};
    rhi::BufferHandle wfBucketCountsBuf_{};
    rhi::BufferHandle wfBucketOffsetsBuf_{};
    rhi::BufferHandle restirDiCurBuf_{};
    rhi::BufferHandle restirDiHistoryBuf_[2]{};
    rhi::BufferHandle restirGiCurBuf_{};
    rhi::BufferHandle restirGiHistoryBuf_[2]{};
    rhi::TextureHandle svgfColorHistory_[2]{};
    rhi::TextureHandle svgfMomentsHistory_[2]{};
    rhi::TextureHandle svgfNormalDepthHistory_[2]{};
    Extent2D rtPtExtent_{0u, 0u};
    bool rtPtHistoryValid_ = false;
    u32 rtPtPingPong_ = 0u;

    rhi::TextureHandle taaHistoryTex_{};
    rhi::TextureHandle ptAccumTex_{};
    Extent2D historyExtent_{0u, 0u};
    bool taaHistoryValid_ = false;
    u32 ptAccumSampleCount_ = 0u;
    u32 shadowMapResolution_ = 1024u;
    u32 frameCounter_ = 0u;
    PickResult lastPickResult_{};
};

} // namespace cyveyl::renderer
