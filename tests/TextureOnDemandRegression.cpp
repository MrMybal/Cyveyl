// Texture mips loaded on demand by the host (TextureManager::createTextureTail, addFinerMips,
// dropFinerMips, pollTextureUploads):
//   * a 1024 x 1024 texture created from its 32 x 32 tail samples that tail;
//   * the finer mips added one level at a time change the image at each level, and the last image
//     is the same, byte for byte, as the one of the texture created whole;
//   * the finer mips dropped give their GPU memory back;
//   * the mip feedback asks mip 0 for a near box and a coarser mip for a far one, whatever mips
//     the texture holds;
//   * a texture destroyed while its upload runs leaves nothing behind;
//   * no call waits for the GPU: the texture changes once its upload completed.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <vector>

using namespace cyveyl;

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] TextureOnDemandRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

constexpr u32 kW = 320u;
constexpr u32 kH = 192u;
constexpr u32 kSize = 1024u;
constexpr u32 kMips = 11u;    // 1024 .. 1
constexpr u32 kTailMip = 5u;  // 32 x 32

cyprisme::RawMesh makeBox(float hx, float hy, float hz) {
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
    for (const auto& f : faces) {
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
    m.materials.push_back({"BoxMat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<u32>(m.indices.size())});
    return m;
}

// Every mip of a kSize x kSize RGBA8 texture of coloured noise, box-filtered down to 1 x 1.
std::vector<std::vector<u8>> noiseMips() {
    std::vector<std::vector<u8>> mips;
    std::vector<u8> top(static_cast<usize>(kSize) * kSize * 4u);
    u32 state = 0x9E3779B9u;
    for (usize i = 0u; i < top.size(); i += 4u) {
        for (usize c = 0u; c < 3u; ++c) {
            state ^= state << 13u;
            state ^= state >> 17u;
            state ^= state << 5u;
            top[i + c] = static_cast<u8>(40u + (state >> 24u) % 200u);
        }
        top[i + 3u] = 255u;
    }
    mips.push_back(std::move(top));
    for (u32 s = kSize / 2u; s >= 1u; s >>= 1u) {
        const std::vector<u8>& src = mips.back();
        const u32 ss = s * 2u;
        std::vector<u8> dst(static_cast<usize>(s) * s * 4u);
        for (u32 y = 0u; y < s; ++y) {
            for (u32 x = 0u; x < s; ++x) {
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 sum = 0u;
                    for (u32 dy = 0u; dy < 2u; ++dy) {
                        for (u32 dx = 0u; dx < 2u; ++dx) {
                            sum += src[((static_cast<usize>(y) * 2u + dy) * ss + x * 2u + dx) * 4u + c];
                        }
                    }
                    dst[(static_cast<usize>(y) * s + x) * 4u + c] = static_cast<u8>((sum + 2u) / 4u);
                }
            }
        }
        mips.push_back(std::move(dst));
    }
    return mips;
}

std::vector<std::span<const u8>> spansOf(const std::vector<std::vector<u8>>& mips, u32 first,
                                         u32 end) {
    std::vector<std::span<const u8>> out;
    for (u32 m = first; m < end; ++m) {
        out.emplace_back(mips[m]);
    }
    return out;
}

usize differingPixels(const std::vector<u8>& a, const std::vector<u8>& b) {
    if (a.size() != b.size()) {
        return ~usize{0};
    }
    usize n = 0u;
    for (usize i = 0u; i < a.size(); i += 4u) {
        if (a[i] != b[i] || a[i + 1u] != b[i + 1u] || a[i + 2u] != b[i + 2u]) {
            ++n;
        }
    }
    return n;
}

} // namespace

int main() {
    rhi::DeviceDesc devDesc{};
    devDesc.headless = true;
    devDesc.applicationName = "CyveylTextureOnDemandRegression";
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[OnDemand] createVulkanDevice failed: %s\n",
                     devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();

    const std::filesystem::path srcShaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
    shader::ShaderSystem shaderSys(device.get());
    shaderSys.addDefaultIncludeDir(srcShaders);
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    renderer::RendererDesc rDesc{};
    rDesc.shaderSourceRoot = srcShaders;
    rDesc.precompiledSpvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
    rDesc.shadowMapResolution = 512u;
    if (!renderer.initialize(*device, shaderSys, rDesc).isOk()) {
        std::fprintf(stderr, "[OnDemand] Renderer init failed\n");
        return 1;
    }

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    td.debugName = "OnDemand.Color";
    auto target = device->createTexture(td).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = target;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;

    renderer::RenderSettings rs{};
    rs.mode = renderer::RenderMode::RasterPure;
    rs.enableTaa = false;
    rs.enableBloom = false;
    rs.enableAutoExposure = false;
    rs.enableGtao = false;
    rs.enableShadows = false;
    rs.enableHizOcclusionCull = false;
    rs.enableTextureMipFeedback = true;

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({44.0, 0.0, 0.0}, {400.0, 0.0, 0.0});

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    const auto boxAsset = cyprisme::cookMesh(makeBox(80.0f, 80.0f, 80.0f), cookCfg).takeValue().asset;

    scene::GpuScene gpu(*device);
    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.9f, 0.2f, 0.4f};
    sun.color = {1.0f, 1.0f, 1.0f};
    sun.intensity = 3.0f;
    gpu.addLight(sun);
    const scene::MeshHandle box = gpu.uploadAsset(boxAsset, "OnDemand.Box").takeValue();

    scene::TextureManager textures(*device);
    CYVEYL_CHECK(textures.initialize().isOk());
    const auto textured = [&textures](u32 slot) {
        return scene::MaterialBuilder{}
            .baseColor(1.0f, 1.0f, 1.0f)
            .roughness(0.7f)
            .albedoTexture(slot, textures.defaultPbrSamplerIndex())
            .build();
    };

    auto shoot = [&]() {
        std::vector<u8> pixels;
        CYVEYL_CHECK(renderer.renderFrame(gpu, cam, rt, rs).isOk());
        CYVEYL_CHECK(renderer
                         .captureLdrTexture(target, {kW, kH}, rhi::TextureLayout::TransferSrc,
                                            pixels, rhi::TextureLayout::TransferSrc)
                         .isOk());
        return pixels;
    };
    auto settle = [&]() {
        CYVEYL_CHECK(device->waitIdle().isOk());
        device->collectGarbage();
        return device->memoryStats();
    };

    const std::vector<std::vector<u8>> mips = noiseMips();
    CYVEYL_CHECK(mips.size() == kMips);

    // Reference: the same texture created whole.
    scene::Ktx2ImageData whole{};
    whole.format = rhi::Format::RGBA8_UNORM;
    whole.width = kSize;
    whole.height = kSize;
    whole.mipLevels = kMips;
    whole.mips = mips;
    const auto reference = textures.createTextureFromMips(whole, false, "OnDemand.Whole").takeValue();
    const u32 material = gpu.addMaterial(textured(textures.bindlessIndex(reference)));
    const u32 farMaterial = gpu.addMaterial(textured(textures.bindlessIndex(reference)));
    // Near box (the -X face toward the camera, 26 cm away: one texel of mip 0 per pixel) and far
    // box (59 m away).
    CYVEYL_CHECK(gpu.addInstance({box, {150.0, -90.0, 0.0}, {}, {1, 1, 1}, material}).hasValue());
    CYVEYL_CHECK(gpu.addInstance({box, {6000.0, 2600.0, 0.0}, {}, {1, 1, 1}, farMaterial}).hasValue());
    const auto wholeImage = shoot();
    const auto wholeAgain = shoot();
    CYVEYL_CHECK(differingPixels(wholeImage, wholeAgain) == 0u); // raster frames are repeatable
    const auto memoryBefore = settle();

    // =========================================================================================
    // 1. The tail only: refused descriptions, then a texture that samples its 32 x 32 mip.
    // =========================================================================================
    scene::HostMipTextureDesc desc{};
    desc.format = rhi::Format::RGBA8_UNORM;
    desc.width = kSize;
    desc.height = kSize;
    desc.mipLevels = kMips;
    desc.firstMip = kTailMip;
    desc.mips = spansOf(mips, kTailMip, kMips);
    {
        scene::HostMipTextureDesc bad = desc;
        bad.mips.pop_back();
        CYVEYL_CHECK(!textures.createTextureTail(bad).hasValue());
        bad = desc;
        bad.mips[0] = std::span<const u8>(mips[kTailMip]).subspan(4u);
        CYVEYL_CHECK(!textures.createTextureTail(bad).hasValue());
        bad = desc;
        bad.mipLevels = kMips + 1u;
        CYVEYL_CHECK(!textures.createTextureTail(bad).hasValue());
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto made = textures.createTextureTail(desc, "OnDemand.Host");
    const double createMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CYVEYL_CHECK(made.hasValue());
    if (!made.hasValue()) {
        return 1;
    }
    const scene::TextureAssetHandle host = made.value();
    const u32 slot = textures.bindlessIndex(host);
    CYVEYL_CHECK(slot != kInvalidBindlessIndex);
    CYVEYL_CHECK(textures.targetTopMip(host) == kTailMip);
    CYVEYL_CHECK(textures.totalMipCount(host) == kMips);
    CYVEYL_CHECK(textures.streamingStats().streamableTextures == 0u); // never streamed by Cyveyl
    (void)settle();
    CYVEYL_CHECK(textures.isTextureReady(host));
    CYVEYL_CHECK(textures.currentTopMip(host) == kTailMip);
    const u64 tailBytes = textures.residentBytes(host);
    CYVEYL_CHECK(tailBytes == 32u * 32u * 4u + 16u * 16u * 4u + 8u * 8u * 4u + 4u * 4u * 4u +
                                  2u * 2u * 4u + 4u);
    gpu.updateMaterial(material, textured(slot));
    gpu.updateMaterial(farMaterial, textured(slot));
    std::vector<u8> previous = shoot();
    CYVEYL_CHECK(differingPixels(previous, wholeImage) > 2000u); // blurred tail
    const auto memoryTail = settle();

    // Feedback with only the tail held: the near box wants mip 0, the far one a coarser mip.
    for (int i = 0; i < 4; ++i) {
        (void)shoot();
    }
    (void)settle();
    {
        const std::vector<u32> feedback = renderer.readTextureMipFeedback();
        CYVEYL_CHECK(slot < feedback.size());
        if (slot < feedback.size()) {
            std::printf("[OnDemand] feedback with the tail: slot %u wants mip %u\n", slot,
                        feedback[slot]);
            CYVEYL_CHECK(feedback[slot] == 0u); // the near box: the finest of what it sees
        }
    }

    // =========================================================================================
    // 2. Finer mips one level at a time: the image changes at each level, never waits.
    // =========================================================================================
    double addMsMax = 0.0;
    for (u32 level = kTailMip; level-- > 0u;) {
        const auto mipSpans = spansOf(mips, level, level + 1u);
        const auto a0 = std::chrono::steady_clock::now();
        CYVEYL_CHECK(textures.addFinerMips(host, level, mipSpans).isOk());
        addMsMax = std::max(addMsMax, std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - a0)
                                          .count());
        CYVEYL_CHECK(textures.targetTopMip(host) == level);
        (void)settle();
        CYVEYL_CHECK(textures.pollTextureUploads() == 1u);
        CYVEYL_CHECK(textures.currentTopMip(host) == level);
        CYVEYL_CHECK(textures.isTextureReady(host));
        const auto image = shoot();
        const usize changed = differingPixels(previous, image);
        std::printf("[OnDemand] mip %u added: %zu pixels changed\n", level, changed);
        CYVEYL_CHECK(changed > 100u);
        previous = image;
    }
    CYVEYL_CHECK(differingPixels(previous, wholeImage) == 0u); // byte for byte
    CYVEYL_CHECK(textures.residentBytes(host) == textures.residentBytes(reference));
    // Mips that do not continue the ones held are refused.
    CYVEYL_CHECK(!textures.addFinerMips(host, 0u, spansOf(mips, 0u, 1u)).isOk());

    // Feedback with every mip held: the same request.
    for (int i = 0; i < 4; ++i) {
        (void)shoot();
    }
    (void)settle();
    {
        const std::vector<u32> feedback = renderer.readTextureMipFeedback();
        if (slot < feedback.size()) {
            CYVEYL_CHECK(feedback[slot] == 0u);
        }
    }
    // The far box alone: a coarser mip.
    gpu.updateMaterial(material, textured(textures.bindlessIndex(reference)));
    for (int i = 0; i < 4; ++i) {
        (void)shoot();
    }
    (void)settle();
    {
        const std::vector<u32> feedback = renderer.readTextureMipFeedback();
        if (slot < feedback.size()) {
            std::printf("[OnDemand] feedback, far box only: slot %u wants mip %u\n", slot,
                        feedback[slot]);
            CYVEYL_CHECK(feedback[slot] != 0xFFFFFFFFu);
            CYVEYL_CHECK(feedback[slot] >= 3u);
        }
    }
    gpu.updateMaterial(material, textured(slot));

    // Two changes in a row before the GPU ran them: the newest wins once both completed.
    CYVEYL_CHECK(textures.dropFinerMips(host, 3u).isOk());
    CYVEYL_CHECK(textures.addFinerMips(host, 1u, spansOf(mips, 1u, 3u)).isOk());
    CYVEYL_CHECK(textures.targetTopMip(host) == 1u);
    (void)settle();
    (void)textures.pollTextureUploads();
    CYVEYL_CHECK(textures.currentTopMip(host) == 1u);
    CYVEYL_CHECK(textures.isTextureReady(host));

    // =========================================================================================
    // 3. Dropped: the tail again, the same image as at the start, the memory back.
    // =========================================================================================
    CYVEYL_CHECK(textures.dropFinerMips(host, kTailMip).isOk());
    const auto memoryWhileDropping = device->memoryStats();
    (void)settle();
    CYVEYL_CHECK(textures.isTextureReady(host));
    CYVEYL_CHECK(textures.currentTopMip(host) == kTailMip);
    CYVEYL_CHECK(textures.residentBytes(host) == tailBytes);
    const auto tailAgain = shoot();
    const auto memoryDropped = settle();
    std::printf("[OnDemand] GPU memory: tail %llu B, while dropping %llu B, dropped %llu B\n",
                static_cast<unsigned long long>(memoryTail.allocationBytes),
                static_cast<unsigned long long>(memoryWhileDropping.allocationBytes),
                static_cast<unsigned long long>(memoryDropped.allocationBytes));
    CYVEYL_CHECK(memoryDropped.allocationBytes == memoryTail.allocationBytes);
    CYVEYL_CHECK(memoryDropped.allocationCount == memoryTail.allocationCount);
    CYVEYL_CHECK(!textures.dropFinerMips(host, kMips).isOk());

    // =========================================================================================
    // 4. Destroyed while an upload runs: nothing left once the GPU completed.
    // =========================================================================================
    gpu.updateMaterial(material, textured(textures.bindlessIndex(reference)));
    gpu.updateMaterial(farMaterial, textured(textures.bindlessIndex(reference)));
    CYVEYL_CHECK(textures.addFinerMips(host, 0u, spansOf(mips, 0u, kTailMip)).isOk());
    CYVEYL_CHECK(textures.destroyTexture(host));
    CYVEYL_CHECK(!textures.addFinerMips(host, 0u, spansOf(mips, 0u, 1u)).isOk());
    CYVEYL_CHECK(!textures.isTextureReady(host));
    CYVEYL_CHECK(textures.pollTextureUploads() == 0u);
    const auto memoryAfter = settle();
    CYVEYL_CHECK(memoryAfter.allocationBytes == memoryBefore.allocationBytes);
    CYVEYL_CHECK(memoryAfter.allocationCount == memoryBefore.allocationCount);
    CYVEYL_CHECK(differingPixels(shoot(), wholeImage) == 0u);
    CYVEYL_CHECK(differingPixels(tailAgain, wholeImage) > 2000u);

    std::printf("[OnDemand] createTextureTail %.3f ms, addFinerMips up to %.3f ms (CPU, no GPU "
                "wait)\n",
                createMs, addMsMax);

    textures.shutdown();
    renderer.shutdown();
    CYVEYL_CHECK(device->waitIdle().isOk());
    device->destroyTexture(target);

    const u64 validationErrors = device->validationErrorCount();
    std::printf("[OnDemand] validation errors %llu, warnings %llu\n",
                static_cast<unsigned long long>(validationErrors),
                static_cast<unsigned long long>(device->validationWarningCount()));
    CYVEYL_CHECK(validationErrors == 0u);
    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl TextureOnDemandRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl TextureOnDemandRegression PASSED\n");
    return 0;
}
