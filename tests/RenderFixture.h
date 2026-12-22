#pragma once

// A device, a renderer and a small target for the tests that look at the HDR image of a scene:
// shoot() renders one frame and returns, per pixel, the scene colour before exposure and tone
// mapping (RenderStage::PostReconstruction), the motion vector, and whether a surface is visible.
// The programs are those of tests/shaders/cyveyl/tests/OpaqueLightingTest.slang.

#include "TestSupport.h"
#include "cyveyl/Cyveyl.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyveyl::test {

struct HdrPixel {
    f32 r, g, b, a;
    f32 motionX, motionY;
    f32 surface; // 1: a surface in the visibility buffer
    f32 pad;
};
static_assert(sizeof(HdrPixel) == 32u);

struct HdrImage {
    u32 width = 0u;
    u32 height = 0u;
    std::vector<HdrPixel> pixels;

    [[nodiscard]] const HdrPixel& at(u32 x, u32 y) const {
        return pixels[static_cast<usize>(std::min(y, height - 1u)) * width +
                      std::min(x, width - 1u)];
    }
    // Mean of the (2 r + 1)^2 pixels around (x, y)
    [[nodiscard]] HdrPixel mean(u32 x, u32 y, u32 r) const {
        HdrPixel m{};
        f32 n = 0.0f;
        for (u32 j = y - std::min(y, r); j <= std::min(y + r, height - 1u); ++j) {
            for (u32 i = x - std::min(x, r); i <= std::min(x + r, width - 1u); ++i) {
                const HdrPixel& p = at(i, j);
                m.r += p.r;
                m.g += p.g;
                m.b += p.b;
                m.a += p.a;
                m.motionX += p.motionX;
                m.motionY += p.motionY;
                m.surface += p.surface;
                n += 1.0f;
            }
        }
        for (f32* v : {&m.r, &m.g, &m.b, &m.a, &m.motionX, &m.motionY, &m.surface}) {
            *v /= n;
        }
        return m;
    }
};

// Pixels whose colour differs by more than `tolerance` (absolute, any channel)
[[nodiscard]] inline usize differingPixels(const HdrImage& a, const HdrImage& b, f32 tolerance) {
    usize n = 0u;
    for (usize i = 0u; i < a.pixels.size(); ++i) {
        const HdrPixel& p = a.pixels[i];
        const HdrPixel& q = b.pixels[i];
        // Written so that a NaN counts as a difference
        n += !(std::abs(p.r - q.r) <= tolerance && std::abs(p.g - q.g) <= tolerance &&
               std::abs(p.b - q.b) <= tolerance)
                 ? 1u
                 : 0u;
    }
    return n;
}

// Pixel of a point of the world in an image of `width` x `height`
[[nodiscard]] inline std::array<u32, 2> pixelOf(const scene::Camera& camera,
                                                const cyskalyr::DVec3& world, u32 width,
                                                u32 height) {
    const cyskalyr::Vec3 rel = cyskalyr::toCameraRelative(world, camera.worldPosition());
    const cyskalyr::Vec4 clip =
        camera.viewProjectionMatrix(false) * cyskalyr::Vec4{rel.x, rel.y, rel.z, 1.0f};
    const auto pixel = [](f32 ndc, u32 size) {
        const f32 at = (ndc * 0.5f + 0.5f) * static_cast<f32>(size);
        return static_cast<u32>(std::clamp(at, 0.0f, static_cast<f32>(size - 1u)));
    };
    return {pixel(clip.x / clip.w, width), pixel(clip.y / clip.w, height)};
}

// Axis-aligned box centred on the origin, half sizes in centimetres, UVs 0..1 on each face
[[nodiscard]] inline cyprisme::RawMesh makeBox(f32 hx, f32 hy, f32 hz) {
    cyprisme::RawMesh m;
    struct Face {
        cyskalyr::Vec3 n;
        cyskalyr::Vec3 p[4];
    };
    const Face faces[6] = {
        {{-1, 0, 0}, {{-hx, -hy, -hz}, {-hx, hy, -hz}, {-hx, hy, hz}, {-hx, -hy, hz}}},
        {{1, 0, 0}, {{hx, hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {hx, hy, hz}}},
        {{0, 1, 0}, {{-hx, hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}, {-hx, hy, hz}}},
        {{0, -1, 0}, {{hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, -hy, hz}, {hx, -hy, hz}}},
        {{0, 0, 1}, {{-hx, -hy, hz}, {-hx, hy, hz}, {hx, hy, hz}, {hx, -hy, hz}}},
        {{0, 0, -1}, {{hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz}, {-hx, -hy, -hz}}},
    };
    for (const Face& f : faces) {
        const u32 base = static_cast<u32>(m.positions.size());
        const cyskalyr::Vec2 uvs[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int i = 0; i < 4; ++i) {
            m.positions.push_back(f.p[i]);
            m.normals.push_back(f.n);
            m.uv0.push_back(uvs[i]);
        }
        for (u32 idx : {0u, 2u, 1u, 0u, 3u, 2u}) {
            m.indices.push_back(base + idx);
        }
    }
    m.materials.push_back({"Box", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<u32>(m.indices.size())});
    return m;
}

[[nodiscard]] inline cyprisme::CyprismeAsset cookBox(f32 hx, f32 hy, f32 hz) {
    cyprisme::CookSettings cfg{};
    cfg.buildClusterDag = false;
    cfg.buildRtMetadata = true;
    return cyprisme::cookMesh(makeBox(hx, hy, hz), cfg).takeValue().asset;
}

// One frame gives the final image: nothing temporal, no exposure change, no bloom.
[[nodiscard]] inline renderer::RenderSettings plainSettings(renderer::RenderMode mode) {
    renderer::RenderSettings s{};
    s.mode = mode;
    s.enableTaa = false;
    s.enableBloom = false;
    s.enableAutoExposure = false;
    s.enableGtao = false;
    s.enableHizOcclusionCull = false;
    return s;
}

[[nodiscard]] inline const char* modeName(renderer::RenderMode mode) {
    switch (mode) {
    case renderer::RenderMode::RasterPure:
        return "RasterPure";
    case renderer::RenderMode::RasterForward:
        return "RasterForward";
    case renderer::RenderMode::Hybrid:
        return "Hybrid";
    case renderer::RenderMode::PathTraceRealtime:
        return "PathTraceRealtime";
    default:
        return "PathTraceOffline";
    }
}

class RenderFixture {
  public:
    RenderFixture(std::string name, u32 width, u32 height)
        : name_(std::move(name)), width_(width), height_(height) {}
    RenderFixture(const RenderFixture&) = delete;
    RenderFixture& operator=(const RenderFixture&) = delete;
    ~RenderFixture() {
        shutdown();
    }

    // 0 when everything is ready, else the exit code of the test.
    [[nodiscard]] int init(const std::function<void(rhi::DeviceDesc&)>& tweakDevice = {},
                           const std::function<void(renderer::RendererDesc&)>& tweakRenderer = {}) {
        rhi::DeviceDesc dd{};
        dd.applicationName = name_;
        dd.headless = true;
        applyValidationPolicy(dd);
        if (tweakDevice) {
            tweakDevice(dd);
        }
        auto res = rhi::createVulkanDevice(dd);
        if (isMissingMandatoryValidation(res)) {
            return kSkipExitCode;
        }
        if (!res) {
            std::fprintf(stderr, "[%s] createVulkanDevice failed: %s\n", name_.c_str(),
                         res.status().message.c_str());
            return 1;
        }
        device_ = res.takeValue();

        const std::filesystem::path shaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
        shaders_.emplace(device_.get());
        shaders_->addDefaultIncludeDir(shaders);
        shaders_->addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
        shaders_->addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));
        renderer::RendererDesc rd{};
        rd.shaderSourceRoot = shaders;
        rd.precompiledSpvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
        rd.shadowMapResolution = 1024u;
        if (tweakRenderer) {
            tweakRenderer(rd);
        }
        renderer_.emplace();
        capture_.width = width_;
        capture_.height = height_;
        Status st = renderer_->initialize(*device_, *shaders_, rd);
        if (st.isOk()) {
            st = renderer_->registerExtension(&capture_);
        }
        if (!st.isOk()) {
            std::fprintf(stderr, "[%s] renderer: %s\n", name_.c_str(), st.message.c_str());
            return 1;
        }
        rhi::TextureDesc td{};
        td.extent = {width_, height_, 1u};
        td.format = rhi::Format::RGBA8_UNORM;
        td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc |
                   rhi::TextureUsage::ColorAttachment;
        td.debugName = "RenderFixture.Target";
        targetTexture_ = device_->createTexture(td).takeValue();
        target.colorTarget = targetTexture_;
        target.extent = {width_, height_};
        target.format = td.format;
        target.finalLayout = rhi::TextureLayout::TransferSrc;
        return 0;
    }

    [[nodiscard]] rhi::Device& device() {
        return *device_;
    }
    [[nodiscard]] renderer::Renderer& renderer() {
        return *renderer_;
    }
    [[nodiscard]] shader::ShaderSystem& shaders() {
        return *shaders_;
    }

    [[nodiscard]] HdrImage shoot(scene::GpuScene& scene, scene::Camera& camera,
                                 const renderer::RenderSettings& settings) {
        capture_.recorded = false;
        const Status st = renderer_->renderFrame(scene, camera, target, settings);
        check(st.isOk(), "renderFrame: " + st.message);
        check(capture_.recorded, "the frame gave no HDR image");
        HdrImage img{width_, height_, std::vector<HdrPixel>(static_cast<usize>(width_) * height_)};
        check(device_->waitIdle().isOk(), "waitIdle");
        check(device_
                  ->readBuffer(capture_.buffer, img.pixels.data(),
                               sizeof(HdrPixel) * img.pixels.size())
                  .isOk(),
              "readBuffer");
        return img;
    }

    void check(bool ok, const std::string& what) {
        if (!ok) {
            std::fprintf(stderr, "[%s] FAIL: %s\n", name_.c_str(), what.c_str());
            ++failures_;
        }
    }
    [[nodiscard]] int failures() const noexcept {
        return failures_;
    }

    // Exit code of the test: the failed checks, and the messages of the validation layer.
    [[nodiscard]] int finish() {
        check(device_->waitIdle().isOk(), "waitIdle");
        const u64 errors = device_->validationErrorCount();
        const u64 warnings = device_->validationWarningCount();
        check(errors == 0u && warnings == 0u, "messages of the validation layer");
        shutdown();
        std::printf("[%s] validation errors=%llu warnings=%llu -> %s\n", name_.c_str(),
                    static_cast<unsigned long long>(errors),
                    static_cast<unsigned long long>(warnings), failures_ == 0 ? "PASSED" : "FAILED");
        return failures_ == 0 ? 0 : 1;
    }

    renderer::RenderTargetDesc target{};

  private:
    class Capture final : public renderer::IRenderExtension {
      public:
        u32 width = 0u;
        u32 height = 0u;
        bool recorded = false;
        rhi::BufferHandle buffer{};

        [[nodiscard]] std::string_view getName() const noexcept override {
            return "RenderFixture.Capture";
        }
        [[nodiscard]] renderer::RenderStageMask getSupportedStages() const noexcept override {
            return renderer::RenderStageMask::PostReconstruction;
        }
        [[nodiscard]] Status onRegister(renderer::ExtensionContext& ctx) override {
            device_ = &ctx.device;
            shader::ShaderCompileRequest req{};
            req.sourcePath = std::filesystem::path(CYVEYL_SOURCE_DIR) /
                             "tests/shaders/cyveyl/tests/OpaqueLightingTest.slang";
            req.entryPoint = "csCaptureFrame";
            req.stage = rhi::ShaderStage::Compute;
            req.precompiledSpirvPath = ctx.precompiledSpvDir / "OpaqueLightingCapture.cs.spv";
            auto cs = ctx.shaderSystem.registerShader("RenderFixture.CaptureCS", req);
            if (!cs) {
                return cs.status();
            }
            auto pipeline =
                device_->createComputePipeline({cs.value(), "RenderFixture.Pipeline.Capture"});
            if (!pipeline) {
                return pipeline.status();
            }
            pipeline_ = pipeline.value();
            rhi::BufferDesc bd = bufferDesc();
            bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress;
            bd.memory = rhi::MemoryUsage::GpuToCpu;
            bd.debugName = "RenderFixture.Pixels";
            auto res = device_->createBuffer(bd);
            if (!res) {
                return res.status();
            }
            buffer = res.value();
            return Status::ok();
        }
        void onUnregister() override {
            if (device_ != nullptr) {
                device_->destroyPipeline(pipeline_);
                device_->destroyBuffer(buffer);
                device_ = nullptr;
            }
        }
        [[nodiscard]] Status recordPasses(renderer::RenderStage, graph::RenderGraph& rg,
                                          const renderer::FrameBlackboard& bb) override {
            const auto out = rg.importBuffer("RenderFixture_Pixels", buffer, bufferDesc());
            recorded = true;
            rg.addPass(
                "RenderFixture_Capture", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    for (const graph::RgTextureHandle t :
                         {bb.hdrColorTarget, bb.motionVectors, bb.visibilityBuffer}) {
                        if (t.valid()) {
                            b.readSampledTexture(t, rhi::PipelineStage::ComputeShader);
                        }
                    }
                    b.writeBuffer(out, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                },
                [this, hdr = bb.hdrColorTarget, motion = bb.motionVectors,
                 vis = bb.visibilityBuffer](const graph::RenderGraphContext& ctx,
                                            rhi::CommandList& cmd) {
                    struct Push {
                        u64 outPixels = 0ull;
                        u32 hdrIndex = kInvalidBindlessIndex;
                        u32 motionIndex = kInvalidBindlessIndex;
                        u32 visIndex = kInvalidBindlessIndex;
                        u32 width = 0u;
                        u32 height = 0u;
                        u32 pad0 = 0u;
                        std::array<f32, 4> color{};
                    } pc;
                    const auto sampled = [&](graph::RgTextureHandle h) {
                        return h.valid() ? device_->textureInfo(ctx.texture(h))
                                               .value()
                                               .bindlessSampledIndex
                                         : kInvalidBindlessIndex;
                    };
                    pc.outPixels = device_->getBufferDeviceAddress(buffer);
                    pc.hdrIndex = sampled(hdr);
                    pc.motionIndex = sampled(motion);
                    pc.visIndex = sampled(vis);
                    pc.width = width;
                    pc.height = height;
                    cmd.bindComputePipeline(pipeline_);
                    cmd.pushConstants(pc);
                    cmd.dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
                });
            return Status::ok();
        }

      private:
        [[nodiscard]] rhi::BufferDesc bufferDesc() const {
            rhi::BufferDesc bd{};
            bd.size = sizeof(HdrPixel) * static_cast<u64>(width) * height;
            return bd;
        }
        rhi::Device* device_ = nullptr;
        rhi::PipelineHandle pipeline_{};
    };

    void shutdown() {
        if (device_ == nullptr) {
            return;
        }
        (void)device_->waitIdle();
        if (renderer_) {
            renderer_->shutdown();
            renderer_.reset();
        }
        if (targetTexture_.valid()) {
            device_->destroyTexture(targetTexture_);
            targetTexture_ = {};
        }
        shaders_.reset();
        device_.reset();
    }

    std::string name_;
    u32 width_ = 0u;
    u32 height_ = 0u;
    int failures_ = 0;
    std::unique_ptr<rhi::Device> device_;
    std::optional<shader::ShaderSystem> shaders_;
    Capture capture_;
    std::optional<renderer::Renderer> renderer_;
    rhi::TextureHandle targetTexture_{};
};

} // namespace cyveyl::test
