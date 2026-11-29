#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/renderer/DenoiserHook.h"
#include "cyveyl/renderer/UpscalerHook.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <filesystem>
#include <string_view>

namespace cyveyl::renderer {

// Concrete production Spatial-Temporal Super-Resolution Upscaler (FSR 2/3-inspired Catmull-Rom
// TAAU + YCoCg variance clipping + RCAS sharpening) plugging into Renderer::setUpscalerHook().
class SpatialTemporalUpscalerHook final : public UpscalerHook {
public:
    SpatialTemporalUpscalerHook() = default;
    ~SpatialTemporalUpscalerHook() override;

    SpatialTemporalUpscalerHook(const SpatialTemporalUpscalerHook&) = delete;
    SpatialTemporalUpscalerHook& operator=(const SpatialTemporalUpscalerHook&) = delete;

    [[nodiscard]] Status initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                    const std::filesystem::path& shaderSourceRoot,
                                    const std::filesystem::path& precompiledSpvDir);
    void shutdown();

    void setSharpness(f32 sharpness) noexcept {
        sharpness_ = sharpness;
    }
    [[nodiscard]] f32 sharpness() const noexcept {
        return sharpness_;
    }
    void resetHistory() noexcept {
        historyValid_ = false;
    }
    [[nodiscard]] u64 upscaledFrameCount() const noexcept {
        return frameCount_;
    }

    [[nodiscard]] std::string_view name() const noexcept override {
        return "Cyveyl.SpatialTemporalUpscaler(FSR-Style+RCAS)";
    }

    [[nodiscard]] Status addUpscalePasses(graph::RenderGraph& rg,
                                          const UpscalerInputs& inputs) override;
    void onFrameCommitted() noexcept override;
    void onFrameDiscarded() noexcept override;

private:
    [[nodiscard]] Status ensureHistoryTexture(Extent2D displayExtent);

    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle temporalUpscalePipeline_{};
    rhi::PipelineHandle rcasPipeline_{};
    rhi::SamplerHandle linearSampler_{};
    rhi::TextureHandle historyTex_{};
    Extent2D historyExtent_{0u, 0u};
    bool historyValid_ = false;
    bool pendingCommit_ = false; // passes recorded, waiting for onFrameCommitted()
    f32 sharpness_ = 0.65f;
    u64 frameCount_ = 0ull;
};

// Concrete production Albedo-Demodulated Spatio-Temporal Joint Bilateral Denoiser (OIDN/NRD-style)
// plugging into Renderer::setDenoiserHook().
class JointBilateralDenoiserHook final : public DenoiserHook {
public:
    JointBilateralDenoiserHook() = default;
    ~JointBilateralDenoiserHook() override;

    JointBilateralDenoiserHook(const JointBilateralDenoiserHook&) = delete;
    JointBilateralDenoiserHook& operator=(const JointBilateralDenoiserHook&) = delete;

    [[nodiscard]] Status initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                    const std::filesystem::path& shaderSourceRoot,
                                    const std::filesystem::path& precompiledSpvDir);
    void shutdown();

    void setTemporalAlpha(f32 alpha) noexcept {
        temporalAlpha_ = alpha;
    }
    void resetHistory() noexcept {
        historyValid_ = false;
    }
    [[nodiscard]] u64 denoisedFrameCount() const noexcept {
        return frameCount_;
    }

    [[nodiscard]] std::string_view name() const noexcept override {
        return "Cyveyl.JointBilateralDenoiser(AlbedoDemod+Temporal)";
    }

    [[nodiscard]] Status addDenoisePasses(graph::RenderGraph& rg,
                                          const DenoiserInputs& inputs) override;
    void onFrameCommitted() noexcept override;
    void onFrameDiscarded() noexcept override;

private:
    [[nodiscard]] Status ensureHistoryTextures(Extent2D extent);

    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle temporalPipeline_{};
    rhi::PipelineHandle spatialPipeline_{};
    rhi::SamplerHandle linearSampler_{};
    rhi::TextureHandle demodHistory_[2]{};
    Extent2D historyExtent_{0u, 0u};
    u32 pingPong_ = 0u;
    bool historyValid_ = false;
    bool pendingCommit_ = false; // passes recorded, waiting for onFrameCommitted()
    f32 temporalAlpha_ = 0.2f;
    u64 frameCount_ = 0ull;
};

} // namespace cyveyl::renderer
