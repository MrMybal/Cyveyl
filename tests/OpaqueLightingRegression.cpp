// RenderSettings::enableOpaqueLighting = false and RenderStage::OpaqueLighting: an extension lights
// the opaque surfaces itself. In RasterPure, RasterForward and Hybrid:
//  * sky and motion vectors are those of the lit frame, the surfaces are black (0, 0, 0, 1);
//  * the passes only the opaque lighting needs are not recorded;
//  * a colour written at OpaqueLighting is covered by the transparent surface in front of it
//  (WBOIT,
//    then screen-space refraction), and reaches the final HDR image elsewhere;
//  * the volumetric fog keeps the sun's shadows (cascades and virtual shadow maps).
// Also: enableRayScene gives the extensions a TLAS in RasterPure, an error of the extension fails
// the frame, the path-traced modes do not call the stage, stereo frames do.
#include "TestSupport.h"
#include "cyveyl/Cyveyl.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

using namespace cyveyl;
using renderer::RenderMode;
using renderer::RenderStage;
using renderer::RenderStageMask;

namespace {

constexpr u32 kW = 320u;
constexpr u32 kH = 240u;
constexpr std::array<f32, 4> kPaint{0.5f, 2.0f, 0.25f, 1.0f};

bool gOk = true;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "[OpaqueLighting] FAIL: %s\n", what.c_str());
        gOk = false;
    }
}

// Quad in the YZ plane facing -X (towards a camera looking down +X), sizes in centimetres
cyprisme::RawMesh makeQuad(float halfW, float halfH) {
    cyprisme::RawMesh m;
    m.positions = {
        {0.0f, -halfW, -halfH}, {0.0f, halfW, -halfH}, {0.0f, halfW, halfH}, {0.0f, -halfW, halfH}};
    m.normals.assign(4u, {-1.0f, 0.0f, 0.0f});
    m.uv0 = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    m.indices = {0u, 2u, 1u, 0u, 3u, 2u};
    m.materials.push_back({"QuadMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

struct Pixel {
    std::array<f32, 4> hdr;
    f32 motion[2];
    f32 surface; // 1: opaque surface in the visibility buffer
    f32 pad;
};
static_assert(sizeof(Pixel) == 32u);
using Image = std::vector<Pixel>;

struct PushGpu {
    u64 outPixels = 0ull;
    u32 hdrIndex = kInvalidBindlessIndex;
    u32 motionIndex = kInvalidBindlessIndex;
    u32 visIndex = kInvalidBindlessIndex;
    u32 width = kW;
    u32 height = kH;
    u32 pad0 = 0u;
    std::array<f32, 4> color{};
};

// Copies the opaque image at OpaqueLighting (then paints the surfaces when asked) and the final HDR
// image at PostReconstruction.
class LightingExtension final : public renderer::IRenderExtension {
  public:
    bool paint = false;
    bool capture = true;
    bool fail = false;
    // What the last frame gave at OpaqueLighting
    std::vector<RenderStage> stages;
    bool handlesValid = false;
    bool tlasValid = false;
    bool stereo = false;

    [[nodiscard]] std::string_view getName() const noexcept override {
        return "LightingExtension";
    }
    [[nodiscard]] RenderStageMask getSupportedStages() const noexcept override {
        return RenderStageMask::GeometryOpaque | RenderStageMask::OpaqueLighting |
               RenderStageMask::TransparentAndVolumetric | RenderStageMask::PostReconstruction;
    }

    [[nodiscard]] Status onRegister(renderer::ExtensionContext& ctx) override {
        device_ = &ctx.device;
        auto pipeline = [&](std::string name, std::string entry,
                            const char* spv) -> Result<rhi::PipelineHandle> {
            shader::ShaderCompileRequest req{};
            req.sourcePath = std::filesystem::path(CYVEYL_SOURCE_DIR) /
                             "tests/shaders/cyveyl/tests/OpaqueLightingTest.slang";
            req.entryPoint = std::move(entry);
            req.stage = rhi::ShaderStage::Compute;
            req.precompiledSpirvPath = ctx.precompiledSpvDir / spv;
            auto cs = ctx.shaderSystem.registerShader(name, req);
            if (!cs) {
                return cs.status();
            }
            return device_->createComputePipeline({cs.value(), std::move(name)});
        };
        auto cap = pipeline("OpaqueLightingTest.Capture", "csCaptureFrame",
                            "OpaqueLightingCapture.cs.spv");
        if (!cap) {
            return cap.status();
        }
        capturePipeline_ = cap.value();
        auto pnt =
            pipeline("OpaqueLightingTest.Paint", "csPaintSurfaces", "OpaqueLightingPaint.cs.spv");
        if (!pnt) {
            return pnt.status();
        }
        paintPipeline_ = pnt.value();
        for (rhi::BufferHandle& buffer : buffers_) {
            rhi::BufferDesc bd{};
            bd.size = sizeof(Pixel) * kW * kH;
            bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress;
            bd.memory = rhi::MemoryUsage::GpuToCpu;
            bd.debugName = "OpaqueLightingTest.Pixels";
            auto res = device_->createBuffer(bd);
            if (!res) {
                return res.status();
            }
            buffer = res.value();
        }
        return Status::ok();
    }

    void onUnregister() override {
        if (device_ != nullptr) {
            device_->destroyPipeline(capturePipeline_);
            device_->destroyPipeline(paintPipeline_);
            for (rhi::BufferHandle buffer : buffers_) {
                device_->destroyBuffer(buffer);
            }
            device_ = nullptr;
        }
    }

    [[nodiscard]] Status recordPasses(RenderStage stage, graph::RenderGraph& rg,
                                      const renderer::FrameBlackboard& bb) override {
        stages.push_back(stage);
        if (stage == RenderStage::OpaqueLighting) {
            stereo = bb.isStereo;
            handlesValid = bb.hdrColorTarget.valid() && bb.depthBuffer.valid() &&
                           bb.motionVectors.valid() && bb.visibilityBuffer.valid() &&
                           bb.visibleClusters.valid() && bb.hiZPyramid.valid();
            tlasValid = bb.tlasHandle.valid() && bb.tlasBindlessIndex != kInvalidBindlessIndex;
            if (fail) {
                return {StatusCode::InternalError, "asked by the test"};
            }
            if (handlesValid && capture) {
                addCapture(rg, bb, 0u);
            }
            if (handlesValid && paint) {
                addPaint(rg, bb);
            }
        } else if (stage == RenderStage::PostReconstruction && capture &&
                   bb.visibilityBuffer.valid()) {
            addCapture(rg, bb, 1u);
        }
        return Status::ok();
    }

    [[nodiscard]] Image read(u32 which) const {
        Image out(static_cast<usize>(kW) * kH);
        (void)device_->readBuffer(buffers_[which], out.data(), sizeof(Pixel) * out.size());
        return out;
    }

  private:
    void addCapture(graph::RenderGraph& rg, const renderer::FrameBlackboard& bb, u32 which) {
        rhi::BufferDesc bd{};
        bd.size = sizeof(Pixel) * kW * kH;
        const auto out = rg.importBuffer("OpaqueLightingTest_Pixels" + std::to_string(which),
                                         buffers_[which], bd);
        rg.addPass(
            "Test_Capture" + std::to_string(which), rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(bb.hdrColorTarget, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(bb.motionVectors, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(bb.visibilityBuffer, rhi::PipelineStage::ComputeShader);
                b.writeBuffer(out, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, which, hdr = bb.hdrColorTarget, motion = bb.motionVectors,
             vis = bb.visibilityBuffer](const graph::RenderGraphContext& ctx,
                                        rhi::CommandList& cmd) {
                PushGpu pc{};
                pc.outPixels = device_->getBufferDeviceAddress(buffers_[which]);
                pc.hdrIndex = sampled(ctx, hdr);
                pc.motionIndex = sampled(ctx, motion);
                pc.visIndex = sampled(ctx, vis);
                dispatch(cmd, capturePipeline_, pc);
            });
    }

    void addPaint(graph::RenderGraph& rg, const renderer::FrameBlackboard& bb) {
        rg.addPass(
            "Test_Paint", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(bb.visibilityBuffer, rhi::PipelineStage::ComputeShader);
                // Only the surfaces are written: the sky of the image is kept
                b.readTexture(bb.hdrColorTarget, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead, rhi::TextureLayout::General);
                b.writeStorageTexture(bb.hdrColorTarget);
            },
            [this, hdr = bb.hdrColorTarget, vis = bb.visibilityBuffer](
                const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                PushGpu pc{};
                pc.hdrIndex = device_->textureInfo(ctx.texture(hdr)).value().bindlessStorageIndex;
                pc.visIndex = sampled(ctx, vis);
                pc.color = kPaint;
                dispatch(cmd, paintPipeline_, pc);
            });
    }

    [[nodiscard]] u32 sampled(const graph::RenderGraphContext& ctx,
                              graph::RgTextureHandle h) const {
        return device_->textureInfo(ctx.texture(h)).value().bindlessSampledIndex;
    }
    static void dispatch(rhi::CommandList& cmd, rhi::PipelineHandle pipeline, const PushGpu& pc) {
        cmd.bindComputePipeline(pipeline);
        cmd.pushConstants(pc);
        cmd.dispatch((kW + 7u) / 8u, (kH + 7u) / 8u, 1u);
    }

    rhi::Device* device_ = nullptr;
    rhi::PipelineHandle capturePipeline_{};
    rhi::PipelineHandle paintPipeline_{};
    std::array<rhi::BufferHandle, 2> buffers_{};
};

struct Frame {
    Image opaque; // at OpaqueLighting, before the paint
    Image final;  // at PostReconstruction
    std::vector<std::string> passes;
    [[nodiscard]] bool has(std::string_view prefix) const {
        return std::any_of(passes.begin(), passes.end(), [&](const std::string& p) {
            return p.compare(0u, prefix.size(), prefix) == 0;
        });
    }
};

const char* modeName(RenderMode mode) {
    return mode == RenderMode::Hybrid          ? "Hybrid"
           : mode == RenderMode::RasterForward ? "RasterForward"
                                               : "RasterPure";
}

// Largest relative difference of the HDR colour over the sky pixels
f64 skyDifference(const Image& a, const Image& b, u32& skyPixels) {
    f64 worst = 0.0;
    skyPixels = 0u;
    for (usize i = 0u; i < a.size(); ++i) {
        if (a[i].surface != 0.0f) {
            continue;
        }
        ++skyPixels;
        for (usize c = 0u; c < 4u; ++c) {
            const f64 d = std::abs(static_cast<f64>(a[i].hdr[c]) - b[i].hdr[c]);
            worst = std::max(worst, d / std::max(1e-3, std::abs(static_cast<f64>(a[i].hdr[c]))));
        }
    }
    return worst;
}

const Pixel& at(const Image& img, u32 x, u32 y) {
    return img[static_cast<usize>(y) * kW + x];
}

} // namespace

int main() {
    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylOpaqueLightingRegression";
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[OpaqueLighting] createVulkanDevice failed: %s\n",
                     devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();
    const bool rayQuery = device->capabilities().hasRayQuery;

    const std::filesystem::path srcShaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
    shader::ShaderSystem shaderSys(device.get());
    shaderSys.addDefaultIncludeDir(srcShaders);
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcShaders;
    rDesc.precompiledSpvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
    rDesc.shadowMapResolution = 1024u;
    LightingExtension ext;
    graph::GpuProfiler profiler;
    if (!renderer.initialize(*device, shaderSys, rDesc).isOk() ||
        !renderer.registerExtension(&ext).isOk() || !profiler.initialize(*device).isOk()) {
        std::fprintf(stderr, "[OpaqueLighting] initialization failed\n");
        return 1;
    }

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc |
               rhi::TextureUsage::ColorAttachment;
    td.debugName = "OpaqueLightingTest.Target";
    const auto targetTex = device->createTexture(td).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = targetTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    const auto wallAsset = cyprisme::cookMesh(makeQuad(150.0f, 120.0f), cookCfg).takeValue().asset;
    const auto paneAsset = cyprisme::cookMesh(makeQuad(40.0f, 40.0f), cookCfg).takeValue().asset;

    // Wall in the middle of the view with sky all around, a transparent pane in front of its
    // centre. The sun is behind the wall, up and to the right: the wall's shadow crosses the fog on
    // the left.
    enum class Pane { None, Opacity, Glass };
    auto buildScene = [&](scene::GpuScene& scene, Pane pane) {
        const auto wallMesh = scene.uploadAsset(wallAsset, "Wall").takeValue();
        const u32 matWall = scene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.6f, 0.5f, 0.4f).roughness(0.5f).build());
        const scene::InstanceHandle wall =
            scene.addInstance({wallMesh, {400.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matWall})
                .takeValue();
        if (pane != Pane::None) {
            const auto paneMesh = scene.uploadAsset(paneAsset, "Pane").takeValue();
            const u32 matPane = pane == Pane::Opacity
                                    ? scene.addMaterial(scene::MaterialBuilder{}
                                                            .baseColor(0.9f, 0.1f, 0.1f)
                                                            .roughness(0.5f)
                                                            .opacity(0.5f)
                                                            .build())
                                    : scene.addMaterial(scene::MaterialBuilder{}
                                                            .baseColor(0.95f, 0.3f, 0.3f)
                                                            .roughness(0.1f)
                                                            .transmission(0.9f, 0.9f, 0.5f, 0.5f)
                                                            .build());
            (void)scene.addInstance({paneMesh, {200.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, matPane});
        }
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {0.6f, 0.6f, 0.4f};
        sun.intensity = 3.0f;
        scene.addLight(sun);
        scene::LightDesc spot{};
        spot.type = scene::LightType::Spot;
        spot.worldPos = {0.0, 100.0, 100.0};
        spot.direction = {0.9f, -0.2f, -0.2f};
        spot.intensity = 40.0f;
        spot.range = 1000.0f;
        spot.castShadows = true;
        scene.addLight(spot);
        return wall;
    };

    auto baseSettings = [](RenderMode mode) {
        renderer::RenderSettings s{};
        s.mode = mode;
        s.enableTaa = false;
        s.enableBloom = false;
        s.enableAutoExposure = false;
        s.deltaTime = 1.0f / 60.0f;
        return s;
    };

    // Two frames from fresh temporal state; the second one, after the camera and the wall moved,
    // is captured
    auto shoot = [&](Pane pane, const renderer::RenderSettings& settings) {
        Frame out;
        scene::GpuScene scene(*device);
        const auto wall = buildScene(scene, pane);
        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        renderer.resetTemporalHistory();
        for (u32 f = 0u; f < 2u; ++f) {
            const f64 t = f;
            cam.lookAt({-100.0, 2.0 * t, 1.0 * t}, {400.0, 8.0 * t, 0.0});
            scene.updateInstanceTransform(wall, {400.0, 0.0, 4.0 * t}, {}, {1.0f, 1.0f, 1.0f});
            ext.stages.clear();
            const Status st = renderer.renderFrame(scene, cam, rt, settings, &profiler);
            if (!st.isOk()) {
                check(false, std::string(modeName(settings.mode)) + " renderFrame: " + st.message);
                return out;
            }
        }
        auto timings = profiler.resolve();
        if (timings) {
            for (const auto& timing : timings.value()) {
                out.passes.push_back(timing.name);
            }
        }
        out.opaque = ext.read(0u);
        out.final = ext.read(1u);
        check(renderer.lastFrameGraphStats().effectiveMode == settings.mode, "effective mode");
        return out;
    };

    const std::initializer_list<const char*> kOpaqueOnlyPasses = {
        "VisibilityResolve_OpenPBR",       "ForwardPlus_",
        "HybridLighting_RayQuery_OpenPBR", "GTAO",
        "ClusteredLightCull_3D",           "LocalLightShadowAtlas",
        "DirectionalShadowMap_CSM4",       "VSM_"};

    std::vector<RenderMode> modes = {RenderMode::RasterPure, RenderMode::RasterForward};
    if (rayQuery) {
        modes.push_back(RenderMode::Hybrid);
    } else {
        std::printf("[OpaqueLighting] no ray query: Hybrid and enableRayScene not checked\n");
    }

    for (const RenderMode mode : modes) {
        const std::string name = modeName(mode);
        // --- 1. Sky, motion vectors, black surfaces, passes -------------------------------------
        for (const bool clouds : {false, true}) {
            renderer::RenderSettings s = baseSettings(mode);
            s.enableVolumetricClouds = clouds;
            s.enableMultiScaleAtmosphere = clouds;
            const Frame lit = shoot(Pane::Opacity, s);
            check(ext.handlesValid, name + ": blackboard handles at OpaqueLighting");
            const std::vector<RenderStage> order = {
                RenderStage::GeometryOpaque, RenderStage::OpaqueLighting,
                RenderStage::TransparentAndVolumetric, RenderStage::PostReconstruction};
            check(ext.stages == order, name + ": stage order");
            s.enableOpaqueLighting = false;
            const Frame dark = shoot(Pane::Opacity, s);
            check(ext.stages == order, name + ": stage order without the opaque lighting");
            if (lit.opaque.empty() || dark.opaque.empty()) {
                return 1;
            }

            u32 skyPixels = 0u;
            const f64 skyDiff = skyDifference(lit.opaque, dark.opaque, skyPixels);
            u32 surfaces = 0u, notBlack = 0u, litSurfaces = 0u, motionDiffers = 0u, moving = 0u;
            for (usize i = 0u; i < lit.opaque.size(); ++i) {
                const Pixel& a = lit.opaque[i];
                const Pixel& b = dark.opaque[i];
                motionDiffers += a.motion[0] != b.motion[0] || a.motion[1] != b.motion[1] ? 1u : 0u;
                moving += a.motion[0] != 0.0f || a.motion[1] != 0.0f ? 1u : 0u;
                if (b.surface != 0.0f) {
                    ++surfaces;
                    notBlack += b.hdr != std::array<f32, 4>{0.0f, 0.0f, 0.0f, 1.0f} ? 1u : 0u;
                    litSurfaces += a.hdr[0] > 0.0f ? 1u : 0u;
                }
            }
            std::printf("[OpaqueLighting] %-13s clouds=%d: sky max diff %.2g over %u px, motion "
                        "differs on %u px (%u moving), %u surface px (%u lit), %u not black\n",
                        name.c_str(), static_cast<int>(clouds), skyDiff, skyPixels, motionDiffers,
                        moving, surfaces, litSurfaces, notBlack);
            check(skyPixels > 10000u && skyDiff <= 1e-3, name + ": sky changed");
            check(motionDiffers == 0u && moving > 60000u, name + ": motion vectors changed");
            check(surfaces > 10000u && notBlack == 0u, name + ": surfaces not black");
            check(litSurfaces > surfaces / 2u, name + ": the lit frame does not light the wall");
            check(dark.has("VisibilitySkyMotion") && !lit.has("VisibilitySkyMotion"),
                  name + ": VisibilitySkyMotion pass");
            for (const char* pass : kOpaqueOnlyPasses) {
                check(!dark.has(pass), name + ": pass still recorded: " + pass);
            }
            check(lit.has(mode == RenderMode::Hybrid          ? "HybridLighting_RayQuery_OpenPBR"
                          : mode == RenderMode::RasterForward ? "ForwardPlus_Opaque"
                                                              : "VisibilityResolve_OpenPBR"),
                  name + ": opaque lighting pass missing by default");
            if (mode != RenderMode::Hybrid) {
                check(lit.has("GTAO") && lit.has("LocalLightShadowAtlas") &&
                          lit.has("DirectionalShadowMap_CSM4"),
                      name + ": GTAO / shadow passes missing by default");
            }
        }

        // --- 2. The extension's colour under a transparent surface ------------------------------
        for (const bool wboit : {true, false}) {
            if (!wboit && mode == RenderMode::Hybrid) {
                continue; // screen-space refraction belongs to the raster modes
            }
            renderer::RenderSettings s = baseSettings(mode);
            s.enableOpaqueLighting = false;
            s.enableWboit = wboit;
            const Pane pane = wboit ? Pane::Opacity : Pane::Glass;
            const Frame black = shoot(pane, s);
            ext.paint = true;
            const Frame painted = shoot(pane, s);
            // Same colour written over the lit image: enableOpaqueLighting does not matter
            s.enableOpaqueLighting = true;
            const Frame paintedLit = shoot(pane, s);
            ext.paint = false;
            const std::string label = name + (wboit ? " WBOIT" : " refraction");
            check(painted.has(wboit ? "WBOIT_Accumulate" : "ScreenSpaceRefraction_BeerLambert"),
                  label + ": transparency pass missing");
            if (black.final.empty() || painted.final.empty() || paintedLit.final.empty()) {
                return 1;
            }
            const Pixel& paneBlack = at(black.final, kW / 2u, kH / 2u);
            const Pixel& panePainted = at(painted.final, kW / 2u, kH / 2u);
            const Pixel& panePaintedLit = at(paintedLit.final, kW / 2u, kH / 2u);
            const Pixel& wallPainted = at(painted.final, kW / 2u + 45u, kH / 2u);
            // Share of the painted colour seen through the pane, and what the pane adds itself
            const f32 through = (panePainted.hdr[1] - paneBlack.hdr[1]) / kPaint[1];
            std::printf("[OpaqueLighting] %-24s: painted wall G=%.3f, through the pane %.3f of it, "
                        "pane alone RGB=(%.3f %.3f %.3f)\n",
                        label.c_str(), wallPainted.hdr[1], through, paneBlack.hdr[0],
                        paneBlack.hdr[1], paneBlack.hdr[2]);
            check(wallPainted.surface != 0.0f && wallPainted.hdr[0] == kPaint[0] &&
                      wallPainted.hdr[1] == kPaint[1] && wallPainted.hdr[2] == kPaint[2],
                  label + ": the painted wall does not reach the final image");
            check(through > 0.05f && through < 0.95f, label + ": pane not in front of the paint");
            check(paneBlack.hdr[0] > 1e-3f, label + ": pane not visible over black surfaces");
            check(std::abs(panePaintedLit.hdr[1] - panePainted.hdr[1]) < 0.02f * kPaint[1],
                  label + ": paint over the lit image differs");
        }

        // --- 3. The fog keeps the sun's shadows -------------------------------------------------
        for (const bool vsm : {false, true}) {
            if (vsm && mode == RenderMode::Hybrid) {
                continue; // Hybrid fog traces rays
            }
            renderer::RenderSettings s = baseSettings(mode);
            s.enableVolumetricFog = true;
            s.fogDensity = 0.002f;
            s.enableVirtualShadowMaps = vsm;
            const Frame lit = shoot(Pane::None, s);
            s.enableOpaqueLighting = false;
            const Frame dark = shoot(Pane::None, s);
            s.enableShadows = false;
            const Frame unshadowed = shoot(Pane::None, s);
            if (lit.final.empty() || dark.final.empty() || unshadowed.final.empty()) {
                return 1;
            }
            u32 skyPixels = 0u;
            const f64 diff = skyDifference(lit.final, dark.final, skyPixels);
            const f64 shadowDiff = skyDifference(lit.final, unshadowed.final, skyPixels);
            std::printf("[OpaqueLighting] %-13s fog (%s): max diff %.2g, without shadows %.2g\n",
                        name.c_str(), vsm ? "VSM" : "CSM or rays", diff, shadowDiff);
            check(diff <= 1e-3, name + ": fog changed without the opaque lighting");
            if (mode != RenderMode::Hybrid) {
                check(shadowDiff > 0.05, name + ": the fog shadow check sees no shadow");
                check(dark.has(vsm ? "VSM_RenderPhysicalPages" : "DirectionalShadowMap_CSM4"),
                      name + ": the fog's shadow map is not recorded");
            }
            check(!dark.has("LocalLightShadowAtlas") && !dark.has("GTAO"),
                  name + ": fog brings back opaque-only passes");
        }

        // --- 4. Every effect after the opaque image, on black surfaces: finite values -----------
        {
            renderer::RenderSettings s = baseSettings(mode);
            s.enableOpaqueLighting = false;
            s.enableSsr = true;
            s.enableDdgi = true;
            s.enableTaa = true;
            s.enableBloom = true;
            s.enableAutoExposure = true;
            const Frame all = shoot(Pane::Opacity, s);
            const bool finite = std::all_of(all.final.begin(), all.final.end(), [](const Pixel& p) {
                return std::isfinite(p.hdr[0]) && std::isfinite(p.hdr[1]) &&
                       std::isfinite(p.hdr[2]);
            });
            check(!all.final.empty() && finite, name + ": SSR + DDGI + TAA over black surfaces");
        }
    }

    // --- 5. Ray scene for the extensions, stages by mode, extension error -----------------------
    {
        renderer::RenderSettings s = baseSettings(RenderMode::RasterPure);
        (void)shoot(Pane::None, s);
        check(!ext.tlasValid, "RasterPure exposes a TLAS without enableRayScene");
        const Image without = ext.read(1u);
        if (rayQuery) {
            s.enableRayScene = true;
            const Frame withTlas = shoot(Pane::None, s);
            check(ext.tlasValid, "enableRayScene: no TLAS at OpaqueLighting in RasterPure");
            bool same = withTlas.final.size() == without.size();
            for (usize i = 0u; same && i < without.size(); ++i) {
                same = withTlas.final[i].hdr == without[i].hdr;
            }
            check(same, "enableRayScene changes the RasterPure image");
        }

        scene::GpuScene scene(*device);
        (void)buildScene(scene, Pane::None);
        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-100.0, 0.0, 0.0}, {400.0, 0.0, 0.0});
        auto calls = [&](RenderStage stage) {
            return std::count(ext.stages.begin(), ext.stages.end(), stage);
        };
        ext.capture = false;
        if (rayQuery) {
            for (const RenderMode mode :
                 {RenderMode::PathTraceRealtime, RenderMode::PathTraceOffline}) {
                s = baseSettings(mode);
                s.enableOpaqueLighting = false; // ignored
                ext.stages.clear();
                check(renderer.renderFrame(scene, cam, rt, s).isOk(), "path-traced frame");
                check(calls(RenderStage::OpaqueLighting) == 0 &&
                          calls(RenderStage::TransparentAndVolumetric) == 1,
                      "path-traced modes must not call OpaqueLighting");
            }
        }

        s = baseSettings(RenderMode::RasterPure);
        ext.fail = true;
        const Status failed = renderer.renderFrame(scene, cam, rt, s);
        ext.fail = false;
        check(!failed.isOk(), "the extension's error must fail the frame");
        check(renderer.renderFrame(scene, cam, rt, s).isOk(), "frame after an extension error");

        // Stereo: called once after the opaque pass, the setting is ignored
        if (device->capabilities().hasMultiview) {
            rhi::TextureDesc arr = td;
            arr.arrayLayers = 2u;
            arr.debugName = "OpaqueLightingTest.StereoArray";
            const auto stereoTex = device->createTexture(arr).takeValue();
            renderer::StereoRenderTargetDesc srt{};
            srt.colorTargetArray = stereoTex;
            srt.eyeExtent = {kW, kH};
            for (const RenderMode mode : {RenderMode::RasterPure, RenderMode::RasterForward}) {
                s = baseSettings(mode);
                s.enableOpaqueLighting = false;
                scene::Camera left = cam;
                scene::Camera right = cam;
                right.lookAt({-100.0, 6.0, 0.0}, {400.0, 6.0, 0.0});
                ext.stages.clear();
                ext.stereo = false;
                check(renderer.renderStereoFrame(scene, left, right, srt, s).isOk(),
                      "stereo frame");
                check(ext.stereo && calls(RenderStage::OpaqueLighting) == 1,
                      "stereo frames must call OpaqueLighting once");
            }
            device->destroyTexture(stereoTex);
        }
    }

    check(renderer.unregisterExtension(&ext), "unregisterExtension");
    device->destroyTexture(targetTex);
    profiler.shutdown();
    renderer.shutdown();
    shaderSys.clear();
    (void)device->waitIdle();

    const u64 valErrors = device->validationErrorCount();
    const u64 valWarns = device->validationWarningCount();
    const bool passed = gOk && valErrors == 0ull && valWarns == 0ull;
    std::printf("[OpaqueLighting] Validation errors=%llu warnings=%llu -> %s\n",
                static_cast<unsigned long long>(valErrors),
                static_cast<unsigned long long>(valWarns), passed ? "PASSED" : "FAILED");
    return passed ? 0 : 1;
}
