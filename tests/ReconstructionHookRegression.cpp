// B5 / B6 (Cyngine neural rendering): frame data images and parameters, the ReconstructionHook
// and RenderStage::PostReconstruction.
//
// A capturing reconstruction hook copies every frame data image to a host-visible flat buffer
// (FlatBufferPasses) and clears its display-resolution output to a constant colour; a render
// extension writes the reactive mask at TransparentAndVolumetric and watches PostReconstruction.
// Checked, per render mode:
//   - the render extent follows renderScale with the hook, the hook output is what is displayed;
//   - resetHistory on the first frame, on a render scale (dynamic resolution) or mode change;
//   - guides: unit normals, albedos >= 1e-3 on surfaces and 0 on the sky, metal class on the
//     metallic sphere, view depth = clip w of the unjittered projection, positions that
//     reproject to their pixel (+ the documented jitter), inside the scene bounds;
//   - PathTraceRealtime (ReSTIR DI/GI): diffuse x diffuseAlbedo + specular x specularAlbedo +
//     emission = the noisy HDR radiance, specular hit distances present;
//   - ReSTIR PT and PathTraceOffline expose what they document (no split / no frame data);
//   - without a hook, RenderSettings::frameData alone produces the guides at full resolution.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] ReconstructionHookRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

using namespace cyveyl;

cyprisme::RawMesh makeBox(float hx, float hy, float hz) {
    cyprisme::RawMesh m;
    const cyskalyr::Vec3 verts[8] = {
        {-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz},
        {-hx, -hy, hz},  {hx, -hy, hz},  {hx, hy, hz},  {-hx, hy, hz},
    };
    const int faces[6][4] = {
        {1, 2, 6, 5}, {3, 0, 4, 7}, {0, 1, 5, 4}, {2, 3, 7, 6}, {5, 6, 7, 4}, {0, 3, 2, 1},
    };
    const cyskalyr::Vec3 norms[6] = {
        {1, 0, 0}, {-1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, -1},
    };
    for (int f = 0; f < 6; ++f) {
        const cyprisme::u32 base = static_cast<cyprisme::u32>(m.positions.size());
        for (int k = 0; k < 4; ++k) {
            m.positions.push_back(verts[faces[f][k]]);
            m.normals.push_back(norms[f]);
            m.uv0.push_back({(k == 1 || k == 2) ? 1.0f : 0.0f, (k >= 2) ? 1.0f : 0.0f});
        }
        for (cyprisme::u32 i : {0u, 1u, 2u, 0u, 2u, 3u}) {
            m.indices.push_back(base + i);
        }
    }
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float phi = static_cast<float>(i) / static_cast<float>(stacks) * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            const float sx = -cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float sy = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float sz = cyskalyr::cos(phi);
            m.positions.push_back({sx * radius, sy * radius, sz * radius});
            m.normals.push_back({sx, sy, sz});
            m.uv0.push_back({u, static_cast<float>(i) / static_cast<float>(stacks)});
        }
    }
    const int ring = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            const cyprisme::u32 a = static_cast<cyprisme::u32>(i * ring + j);
            const cyprisme::u32 b = static_cast<cyprisme::u32>((i + 1) * ring + j);
            const cyprisme::u32 c = static_cast<cyprisme::u32>((i + 1) * ring + j + 1);
            const cyprisme::u32 d = static_cast<cyprisme::u32>(i * ring + j + 1);
            for (cyprisme::u32 v : {a, b, c, a, c, d}) {
                m.indices.push_back(v);
            }
        }
    }
    m.materials.push_back({"SphereMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// Capture slots (4 floats per pixel each) in the host-visible buffer
enum Slot : u32 {
    kColor = 0,
    kDiffAlb,
    kSpecAlb,
    kNormRough,
    kMaterial,
    kPosition,
    kViewDepth,
    kEmission,
    kDiffRad,
    kSpecRad,
    kReactive,
    kMotion,
    kSlotCount
};

constexpr u32 kDisplayW = 160u;
constexpr u32 kDisplayH = 128u;
constexpr u64 kSlotBytes = u64(kDisplayW) * kDisplayH * 16ull;
constexpr f32 kOutColor[4] = {0.25f, 0.5f, 0.75f, 1.0f};

class CapturingReconstructionHook final : public renderer::ReconstructionHook {
public:
    const renderer::FlatBufferPasses* flat = nullptr;
    rhi::BufferHandle capture{};
    renderer::FrameDataMask required = renderer::FrameDataMask::Guides |
                                       renderer::FrameDataMask::DiffuseSpecular |
                                       renderer::FrameDataMask::ReactiveMask;
    u32 calls = 0u;
    u32 committed = 0u;
    renderer::ReconstructionInputs last{};
    bool captured[kSlotCount]{};

    std::string_view name() const noexcept override { return "TestCapturingReconstruction"; }
    renderer::FrameDataMask requiredFrameData() const noexcept override { return required; }

    Status addReconstructionPasses(graph::RenderGraph& rg,
                                   const renderer::ReconstructionInputs& in) override {
        ++calls;
        last = in;
        const auto rgCapture = rg.importBuffer("TestReconCapture", capture, rhi::BufferDesc{});
        const graph::RgTextureHandle images[kSlotCount] = {
            in.colorHdr,           in.frameData.diffuseAlbedo,    in.frameData.specularAlbedo,
            in.frameData.normalRoughness, in.frameData.material,  in.frameData.worldPosition,
            in.frameData.viewDepth, in.frameData.emission,        in.frameData.diffuseRadiance,
            in.frameData.specularRadiance, in.frameData.reactiveMask, in.motionVectors};
        for (u32 s = 0u; s < kSlotCount; ++s) {
            captured[s] = images[s].valid();
            if (!captured[s]) {
                continue;
            }
            renderer::TextureToBufferDesc d{};
            d.texture = images[s];
            d.buffer = rgCapture;
            d.bufferOffsetBytes = s * kSlotBytes;
            d.components = 4u;
            d.extent = in.renderExtent;
            flat->addTextureToBuffer(rg, "TestReconCaptureSlot", d);
        }
        rg.addPass(
            "TestReconstructionOutput", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(in.colorHdr, rhi::PipelineStage::ComputeShader);
                b.writeTexture(in.outputHdr, rhi::PipelineStage::Transfer,
                               rhi::AccessFlags::TransferWrite, rhi::TextureLayout::TransferDst);
            },
            [dst = in.outputHdr](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                cmd.clearColorTexture(ctx.texture(dst), rhi::TextureLayout::TransferDst,
                                      {kOutColor[0], kOutColor[1], kOutColor[2], kOutColor[3]});
            });
        return Status::ok();
    }
    void onFrameCommitted() noexcept override { ++committed; }
};

// Writes 1 into the top-left 8 x 8 pixels of the reactive mask; watches PostReconstruction.
class TestFrameDataExtension final : public renderer::IRenderExtension {
public:
    const renderer::FlatBufferPasses* flat = nullptr;
    rhi::BufferHandle ones{};
    u32 postCalls = 0u;
    Extent2D postExtent{};
    bool postHdrValid = false;
    bool guidesAtTransparent = false;
    bool exposureValid = false;

    std::string_view getName() const noexcept override { return "TestFrameDataExtension"; }
    renderer::RenderStageMask getSupportedStages() const noexcept override {
        return renderer::RenderStageMask::TransparentAndVolumetric |
               renderer::RenderStageMask::PostReconstruction;
    }
    Status recordPasses(renderer::RenderStage stage, graph::RenderGraph& rg,
                        const renderer::FrameBlackboard& bb) override {
        if (stage == renderer::RenderStage::PostReconstruction) {
            ++postCalls;
            postExtent = bb.renderExtent;
            postHdrValid = bb.hdrColorTarget.valid();
            return Status::ok();
        }
        guidesAtTransparent = bb.frameData.diffuseAlbedo.valid();
        exposureValid = bb.frameParams.exposure.valid();
        if (bb.frameData.reactiveMask.valid()) {
            renderer::BufferToTextureDesc d{};
            d.buffer = rg.importBuffer("TestOnes", ones, rhi::BufferDesc{});
            d.components = 1u;
            d.texture = bb.frameData.reactiveMask;
            d.map = {renderer::FlatComponent::constant(1.0f), renderer::FlatComponent::constant(0.0f),
                     renderer::FlatComponent::constant(0.0f), renderer::FlatComponent::constant(1.0f)};
            d.extent = {8u, 8u};
            flat->addBufferToTexture(rg, "TestWriteReactive", d);
        }
        return Status::ok();
    }
};

struct Float4 {
    f32 v[4];
};

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylReconstructionHookRegression";
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) return 1;
    auto device = devRes.takeValue();
    const bool rayQuery = device->capabilities().hasRayQuery;

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcRoot / "shaders";
    rDesc.precompiledSpvDir = spvRoot;
    CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());

    renderer::FlatBufferPasses flat;
    CYVEYL_CHECK(flat.initialize(*device, shaderSys, srcRoot / "shaders", spvRoot).isOk());

    // Scene: an open room (walls 5 m, white floor / ceiling / back, red and green sides), a white
    // diffuse sphere and a chrome sphere, 8 point lights.
    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;
    auto slab = cyprisme::cookMesh(makeBox(250.0f, 250.0f, 10.0f), cookCfg).takeValue().asset;
    auto side = cyprisme::cookMesh(makeBox(250.0f, 10.0f, 250.0f), cookCfg).takeValue().asset;
    auto back = cyprisme::cookMesh(makeBox(10.0f, 250.0f, 250.0f), cookCfg).takeValue().asset;
    auto ball = cyprisme::cookMesh(makeSphere(75.0f, 16, 24), cookCfg).takeValue().asset;

    scene::GpuScene gpuScene(*device);
    auto mSlab = gpuScene.uploadAsset(slab, "Slab").takeValue();
    auto mSide = gpuScene.uploadAsset(side, "Side").takeValue();
    auto mBack = gpuScene.uploadAsset(back, "Back").takeValue();
    auto mBall = gpuScene.uploadAsset(ball, "Ball").takeValue();
    const u32 matWhite = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.76f, 0.76f, 0.76f).roughness(0.85f).build());
    const u32 matRed = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.80f, 0.14f, 0.12f).roughness(0.85f).build());
    const u32 matGreen = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.14f, 0.74f, 0.16f).roughness(0.85f).build());
    const u32 matChrome = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.95f, 0.80f, 0.40f).metallic(1.0f).roughness(0.22f).build());
    (void)gpuScene.addInstance({mSlab, {0.0, 0.0, -200.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mSlab, {0.0, 0.0, +200.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mBack, {250.0, 0.0, 0.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mSide, {0.0, -250.0, 0.0}, {}, {1, 1, 1}, matRed});
    (void)gpuScene.addInstance({mSide, {0.0, +250.0, 0.0}, {}, {1, 1, 1}, matGreen});
    (void)gpuScene.addInstance({mBall, {35.0, -85.0, -115.0}, {}, {1, 1, 1}, matWhite});
    (void)gpuScene.addInstance({mBall, {-25.0, +90.0, -115.0}, {}, {1, 1, 1}, matChrome});
    for (int i = 0; i < 8; ++i) {
        scene::LightDesc l{};
        l.type = scene::LightType::Point;
        l.worldPos = {120.0 - (i / 4) * 160.0, -150.0 + (i % 4) * 100.0, 160.0};
        l.color = {1.0f, 0.95f, 0.9f};
        l.intensity = 0.8f;
        l.range = 1400.0f;
        gpuScene.addLight(l);
    }

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kDisplayW, kDisplayH, 10.0f);
    cam.lookAt({-650.0, 0.0, 0.0}, {0.0, 0.0, -10.0}); // the open front shows some sky

    rhi::TextureDesc outDesc{};
    outDesc.extent = {kDisplayW, kDisplayH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto outTex = device->createTexture(outDesc).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kDisplayW, kDisplayH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    rhi::BufferDesc capDesc{};
    capDesc.size = kSlotBytes * kSlotCount;
    capDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress;
    capDesc.memory = rhi::MemoryUsage::GpuToCpu;
    capDesc.debugName = "TestReconCapture";
    auto capture = device->createBuffer(capDesc).takeValue();
    rhi::BufferDesc onesDesc{};
    onesDesc.size = 8ull * 8ull * 4ull;
    onesDesc.debugName = "TestOnes";
    auto ones = device->createBuffer(onesDesc).takeValue();
    rhi::BufferDesc ldrDesc{};
    ldrDesc.size = u64(kDisplayW) * kDisplayH * 4ull;
    ldrDesc.usage = rhi::BufferUsage::TransferDst;
    ldrDesc.memory = rhi::MemoryUsage::GpuToCpu;
    ldrDesc.registerBindless = false;
    auto ldrBuf = device->createBuffer(ldrDesc).takeValue();

    CapturingReconstructionHook hook;
    hook.flat = &flat;
    hook.capture = capture;
    TestFrameDataExtension ext;
    ext.flat = &flat;
    ext.ones = ones;
    CYVEYL_CHECK(renderer.registerExtension(&ext).isOk());

    renderer::RenderSettings base{};
    base.enableAutoExposure = false;
    base.enableBloom = false;
    base.enableGtao = false;
    base.enableAsyncCompute = false;
    base.framesInFlight = 1u;
    base.renderScale = 0.5f;

    auto readLdrUniform = [&]() {
        auto cmd = device->beginCommandList(rhi::QueueType::Graphics);
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kDisplayW, kDisplayH, 1u};
        cmd.value()->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, ldrBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(cmd.takeValue()).isOk());
        const u8* px = static_cast<const u8*>(device->bufferInfo(ldrBuf).value().mappedData);
        u32 differing = 0u;
        for (u32 i = 1u; i < kDisplayW * kDisplayH; ++i) {
            differing += (std::memcmp(px, px + i * 4u, 3u) != 0) ? 1u : 0u;
        }
        return differing == 0u && (px[0] != px[2]); // the hook colour, not grey / black
    };

    auto pixel = [&](u32 slot, u32 i) {
        const auto* base = static_cast<const u8*>(device->bufferInfo(capture).value().mappedData);
        Float4 f{};
        std::memcpy(f.v, base + slot * kSlotBytes + u64(i) * 16ull, 16u);
        return f;
    };

    struct FrameResult {
        u32 surfaces = 0u;
        u32 sky = 0u;
        u32 metal = 0u;
        u32 hitDistances = 0u;
        u32 remodChecked = 0u;
    };

    // Checks of the captured guides (and of the split when `split`)
    auto checkCapture = [&](const char* label, bool split) {
        FrameResult r{};
        const renderer::ReconstructionInputs& in = hook.last;
        const Extent2D ex = in.renderExtent;
        const renderer::FrameParameters& fp = in.params;
        CYVEYL_CHECK(hook.captured[kDiffAlb] && hook.captured[kNormRough] && hook.captured[kMaterial] &&
                     hook.captured[kPosition] && hook.captured[kViewDepth] && hook.captured[kEmission] &&
                     hook.captured[kSpecAlb] && hook.captured[kReactive]);
        CYVEYL_CHECK(hook.captured[kDiffRad] == split && hook.captured[kSpecRad] == split);
        double sumOffX = 0.0;
        double sumOffY = 0.0;
        u32 badNormal = 0u, badAlbedo = 0u, badSky = 0u, badDepth = 0u, badReproj = 0u;
        u32 badBounds = 0u, badMetal = 0u, badRemod = 0u, badReactive = 0u;
        const f32 eps = 1.0f; // cm
        for (u32 y = 0u; y < ex.height; ++y) {
            for (u32 x = 0u; x < ex.width; ++x) {
                const u32 i = y * ex.width + x;
                const Float4 da = pixel(kDiffAlb, i);
                const Float4 sa = pixel(kSpecAlb, i);
                const Float4 nr = pixel(kNormRough, i);
                const Float4 mat = pixel(kMaterial, i);
                const Float4 pos = pixel(kPosition, i);
                const Float4 vd = pixel(kViewDepth, i);
                const Float4 react = pixel(kReactive, i);
                const f32 expectReactive = (x < 8u && y < 8u) ? 1.0f : 0.0f;
                badReactive += (std::abs(react.v[0] - expectReactive) > 1e-3f) ? 1u : 0u;
                if (da.v[3] < 0.5f) {
                    ++r.sky;
                    badSky += (da.v[0] != 0.0f || sa.v[0] != 0.0f || mat.v[3] != 0.0f ||
                               pos.v[3] != 0.0f || vd.v[0] != 0.0f)
                                  ? 1u
                                  : 0u;
                    continue;
                }
                ++r.surfaces;
                const f32 nLen = std::sqrt(nr.v[0] * nr.v[0] + nr.v[1] * nr.v[1] + nr.v[2] * nr.v[2]);
                badNormal += (std::abs(nLen - 1.0f) > 2e-2f) ? 1u : 0u;
                for (int c = 0; c < 3; ++c) {
                    badAlbedo += (da.v[c] < 9.9e-4f || da.v[c] > 1.0f || sa.v[c] < 9.9e-4f ||
                                  sa.v[c] > 1.0f)
                                     ? 1u
                                     : 0u;
                }
                if (mat.v[0] > 0.5f) {
                    ++r.metal;
                    badMetal += (std::abs(mat.v[1] - 1.0f) > 1e-3f || da.v[0] > 1.1e-3f) ? 1u : 0u;
                } else {
                    badMetal += (std::abs(mat.v[1]) > 1e-3f) ? 1u : 0u;
                }
                // View depth = clip w of the unjittered projection
                const cyskalyr::Vec4 clip =
                    fp.viewProjNoJitter * cyskalyr::Vec4{pos.v[0], pos.v[1], pos.v[2], 1.0f};
                badDepth += (std::abs(vd.v[0] - clip.w) > 1e-3f * clip.w + 1e-2f) ? 1u : 0u;
                // Reprojection to the pixel centre + jitter
                const f32 px = (clip.x / clip.w * 0.5f + 0.5f) * static_cast<f32>(ex.width);
                const f32 py = (clip.y / clip.w * 0.5f + 0.5f) * static_cast<f32>(ex.height);
                const f32 offX = px - (static_cast<f32>(x) + 0.5f);
                const f32 offY = py - (static_cast<f32>(y) + 0.5f);
                badReproj += (std::abs(offX) > 1.0f || std::abs(offY) > 1.0f) ? 1u : 0u;
                sumOffX += offX;
                sumOffY += offY;
                if (fp.sceneBoundsValid) {
                    badBounds += (pos.v[0] < fp.sceneBoundsMin.x - eps || pos.v[0] > fp.sceneBoundsMax.x + eps ||
                                  pos.v[1] < fp.sceneBoundsMin.y - eps || pos.v[1] > fp.sceneBoundsMax.y + eps ||
                                  pos.v[2] < fp.sceneBoundsMin.z - eps || pos.v[2] > fp.sceneBoundsMax.z + eps)
                                     ? 1u
                                     : 0u;
                }
                if (split) {
                    const Float4 color = pixel(kColor, i);
                    const Float4 dr = pixel(kDiffRad, i);
                    const Float4 sr = pixel(kSpecRad, i);
                    const Float4 em = pixel(kEmission, i);
                    r.hitDistances += (sr.v[3] > 0.0f) ? 1u : 0u;
                    bool clamped = false;
                    for (int c = 0; c < 3; ++c) {
                        clamped = clamped || color.v[c] >= 63.9f;
                    }
                    if (!clamped) {
                        ++r.remodChecked;
                        for (int c = 0; c < 3; ++c) {
                            const f32 remod = dr.v[c] * da.v[c] + sr.v[c] * sa.v[c] + em.v[c];
                            badRemod += (std::abs(remod - color.v[c]) > 1e-2f * color.v[c] + 2e-3f) ? 1u : 0u;
                        }
                    }
                }
            }
        }
        const f32 meanOffX = r.surfaces ? static_cast<f32>(sumOffX / r.surfaces) : 0.0f;
        const f32 meanOffY = r.surfaces ? static_cast<f32>(sumOffY / r.surfaces) : 0.0f;
        std::printf("[INFO] %s: render %ux%u, surfaces %u, sky %u, metal %u, mean reprojection offset "
                    "(%.3f, %.3f) px, jitterPixels (%.3f, %.3f), hit distances %u, remod checked %u\n",
                    label, ex.width, ex.height, r.surfaces, r.sky, r.metal, meanOffX, meanOffY,
                    fp.jitterPixels.x, fp.jitterPixels.y, r.hitDistances, r.remodChecked);
        std::printf("[INFO] %s: bad normal %u albedo %u sky %u depth %u reproj %u bounds %u metal %u "
                    "remod %u reactive %u\n",
                    label, badNormal, badAlbedo, badSky, badDepth, badReproj, badBounds, badMetal,
                    badRemod, badReactive);
        CYVEYL_CHECK(r.surfaces > ex.width * ex.height / 2u);
        CYVEYL_CHECK(r.sky > 0u);
        CYVEYL_CHECK(r.metal > 20u);
        CYVEYL_CHECK(badNormal == 0u && badAlbedo == 0u && badSky == 0u && badDepth == 0u);
        CYVEYL_CHECK(badReproj == 0u && badBounds == 0u && badMetal == 0u && badReactive == 0u);
        CYVEYL_CHECK(fp.sceneBoundsValid);
        // Positions are the (jittered) sample points: they reproject to centre + jitterPixels
        CYVEYL_CHECK(std::abs(meanOffX - fp.jitterPixels.x) < 0.05f);
        CYVEYL_CHECK(std::abs(meanOffY - fp.jitterPixels.y) < 0.05f);
        if (split) {
            CYVEYL_CHECK(badRemod == 0u);
            CYVEYL_CHECK(r.remodChecked > r.surfaces * 9u / 10u);
            CYVEYL_CHECK(r.hitDistances > r.surfaces / 4u);
        }
        return r;
    };

    auto render = [&](const renderer::RenderSettings& s) {
        const Status st = renderer.renderFrame(gpuScene, cam, rt, s);
        CYVEYL_CHECK(st.isOk());
        CYVEYL_CHECK(device->waitIdle().isOk());
        return st.isOk();
    };

    // ---- 1. RasterPure with the hook: render scale, reset, guides, output, PostReconstruction
    renderer.setReconstructionHook(&hook);
    {
        renderer::RenderSettings s = base;
        s.mode = renderer::RenderMode::RasterPure;
        const u32 calls0 = hook.calls;
        render(s);
        CYVEYL_CHECK(hook.calls == calls0 + 1u);
        CYVEYL_CHECK(hook.committed == hook.calls);
        CYVEYL_CHECK(hook.last.renderExtent == (Extent2D{kDisplayW / 2u, kDisplayH / 2u}));
        CYVEYL_CHECK(hook.last.displayExtent == (Extent2D{kDisplayW, kDisplayH}));
        CYVEYL_CHECK(hook.last.resetHistory);
        CYVEYL_CHECK(hook.last.params.resetHistory);
        CYVEYL_CHECK(ext.postCalls > 0u && ext.postExtent == (Extent2D{kDisplayW, kDisplayH}));
        CYVEYL_CHECK(ext.postHdrValid && ext.guidesAtTransparent && ext.exposureValid);
        CYVEYL_CHECK(readLdrUniform());
        render(s);
        CYVEYL_CHECK(!hook.last.resetHistory);
        checkCapture("RasterPure", false);
        // Non-zero jitter in raster: the convention check above means something
        CYVEYL_CHECK(std::abs(hook.last.params.jitterPixels.x) + std::abs(hook.last.params.jitterPixels.y) > 1e-3f);

        // Dynamic resolution: a new render scale resets the history, the output stays
        s.renderScale = 0.75f;
        render(s);
        CYVEYL_CHECK(hook.last.renderExtent == (Extent2D{kDisplayW * 3u / 4u, kDisplayH * 3u / 4u}));
        CYVEYL_CHECK(hook.last.resetHistory);
        CYVEYL_CHECK(readLdrUniform());
        render(s);
        CYVEYL_CHECK(!hook.last.resetHistory);
        checkCapture("RasterPure scale 0.75", false);
    }

    // ---- 2. RasterForward: a mode change resets the history
    {
        renderer::RenderSettings s = base;
        s.mode = renderer::RenderMode::RasterForward;
        render(s);
        if (renderer.lastFrameGraphStats().effectiveMode == renderer::RenderMode::RasterForward) {
            CYVEYL_CHECK(hook.last.resetHistory);
            render(s);
            checkCapture("RasterForward", false);
            CYVEYL_CHECK(readLdrUniform());
        } else {
            std::printf("[INFO] RasterForward unavailable: skipped\n");
        }
    }

    if (rayQuery) {
        // ---- 3. Hybrid
        {
            renderer::RenderSettings s = base;
            s.mode = renderer::RenderMode::Hybrid;
            render(s);
            render(s);
            CYVEYL_CHECK(renderer.lastFrameGraphStats().effectiveMode == renderer::RenderMode::Hybrid);
            checkCapture("Hybrid", false);
        }
        // ---- 4. PathTraceRealtime, ReSTIR DI/GI: diffuse / specular split
        {
            renderer::RenderSettings s = base;
            s.mode = renderer::RenderMode::PathTraceRealtime;
            s.realtimePathTracer = renderer::RealtimePathTracer::RestirDiGi;
            render(s);
            CYVEYL_CHECK(hook.last.resetHistory);
            render(s);
            CYVEYL_CHECK(!hook.last.resetHistory);
            CYVEYL_CHECK(renderer.lastFrameGraphStats().effectiveMode ==
                         renderer::RenderMode::PathTraceRealtime);
            checkCapture("PathTraceRealtime DI/GI", true);
            CYVEYL_CHECK(readLdrUniform());
        }
        // ---- 5. PathTraceRealtime, ReSTIR PT: guides, no split
        {
            renderer::RenderSettings s = base;
            s.mode = renderer::RenderMode::PathTraceRealtime;
            s.realtimePathTracer = renderer::RealtimePathTracer::RestirPt;
            render(s);
            render(s);
            checkCapture("PathTraceRealtime ReSTIR PT", false);
        }
        // ---- 6. PathTraceOffline: no hook call, no frame data
        {
            renderer::RenderSettings s = base;
            s.mode = renderer::RenderMode::PathTraceOffline;
            const u32 calls0 = hook.calls;
            const u32 post0 = ext.postCalls;
            render(s);
            CYVEYL_CHECK(hook.calls == calls0);
            CYVEYL_CHECK(!ext.guidesAtTransparent);
            CYVEYL_CHECK(ext.postCalls == post0 + 1u);
        }
    } else {
        std::printf("[INFO] no ray query: Hybrid / path tracing parts skipped\n");
    }

    // ---- 7. Without the hook: settings.frameData alone, full resolution, TAA path
    renderer.setReconstructionHook(nullptr);
    {
        renderer::RenderSettings s = base;
        s.mode = renderer::RenderMode::RasterPure;
        s.frameData = renderer::FrameDataMask::Guides;
        const u32 calls0 = hook.calls;
        const u32 post0 = ext.postCalls;
        render(s);
        CYVEYL_CHECK(hook.calls == calls0);
        CYVEYL_CHECK(ext.guidesAtTransparent);
        CYVEYL_CHECK(ext.postCalls == post0 + 1u);
        CYVEYL_CHECK(ext.postExtent == (Extent2D{kDisplayW, kDisplayH}));
        s.frameData = renderer::FrameDataMask::None;
        render(s);
        CYVEYL_CHECK(!ext.guidesAtTransparent);
    }

    CYVEYL_CHECK(renderer.unregisterExtension(&ext));
    device->destroyBuffer(capture);
    device->destroyBuffer(ones);
    device->destroyBuffer(ldrBuf);
    device->destroyTexture(outTex);
    flat.shutdown();
    renderer.shutdown();
    gpuScene.clear();
    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());

    const u64 valErr = device->validationErrorCount();
    const u64 valWarn = device->validationWarningCount();
    std::printf("[INFO] Vulkan Validation summary: enabled=%d errors=%llu warnings=%llu\n",
                static_cast<int>(device->validationEnabled()),
                static_cast<unsigned long long>(valErr), static_cast<unsigned long long>(valWarn));
    CYVEYL_CHECK(valErr == 0ull);
    CYVEYL_CHECK(valWarn == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl ReconstructionHookRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl ReconstructionHookRegression PASSED\n");
    return 0;
}
