// B11 (Cyngine neural rendering): an integration test with a fake neural consumer, depending on
// no neural library. It is a ReconstructionHook (B6) that does what CyNKP / CyNNL do:
//   - B4: copies the noisy HDR colour and the view depth of the frame data (B5) to flat FP32
//     buffers (FlatBufferPasses);
//   - B3 + B2: a native pass, recorded with raw Vulkan in Cyveyl's VkCommandBuffer, reads those
//     buffers through their VkBuffer: the "inference" copies the colour buffer to an output
//     buffer (identity network), then writes a known value (1.0) over its first row, and copies
//     the depth buffer to a host-visible buffer;
//   - B4: the output buffer becomes the hook's display image.
// Checked: the displayed image is, texel for texel, the image of the same hook without the
// native pass (the flat colour buffer straight back, same camera jitter), except the first row
// (the known output); the depth read by the native pass is the sphere's view depth; removing the
// hook gives the image rendered without it back; no validation message.

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan_core.h>

#include "TestSupport.h"
#include "cyveyl/Cyveyl.h"
#include "cyveyl/interop/VulkanInterop.h"

#include <cyprisme/cook/Cooker.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] FakeNeuralConsumerRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

using namespace cyveyl;

constexpr u32 kW = 96u;
constexpr u32 kH = 64u;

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

rhi::BufferHandle makeBuffer(rhi::Device& device, u64 size, rhi::BufferUsage usage,
                             rhi::MemoryUsage memory) {
    rhi::BufferDesc bd{};
    bd.size = size;
    bd.usage = usage;
    bd.memory = memory;
    return device.createBuffer(bd).takeValue();
}

struct VkFns {
    PFN_vkCmdCopyBuffer cmdCopyBuffer = nullptr;
    PFN_vkCmdFillBuffer cmdFillBuffer = nullptr;
    PFN_vkCmdPipelineBarrier cmdPipelineBarrier = nullptr;
    bool load(const interop::VulkanDeviceInfo& info) {
        cmdCopyBuffer = reinterpret_cast<PFN_vkCmdCopyBuffer>(
            info.getDeviceProcAddr(info.device, "vkCmdCopyBuffer"));
        cmdFillBuffer = reinterpret_cast<PFN_vkCmdFillBuffer>(
            info.getDeviceProcAddr(info.device, "vkCmdFillBuffer"));
        cmdPipelineBarrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(
            info.getDeviceProcAddr(info.device, "vkCmdPipelineBarrier"));
        return cmdCopyBuffer != nullptr && cmdFillBuffer != nullptr &&
               cmdPipelineBarrier != nullptr;
    }
};

class FakeNeuralConsumer final : public renderer::ReconstructionHook {
  public:
    FakeNeuralConsumer(rhi::Device& device, const renderer::FlatBufferPasses& flat, const VkFns& vk)
        : device_(device), flat_(flat), vk_(vk) {
        const u64 colourBytes = u64(kW) * kH * 4ull * 4ull;
        const u64 depthBytes = u64(kW) * kH * 4ull;
        const rhi::BufferUsage flatUsage = rhi::BufferUsage::Storage |
                                           rhi::BufferUsage::TransferSrc |
                                           rhi::BufferUsage::TransferDst;
        colourIn_ = makeBuffer(device, colourBytes, flatUsage, rhi::MemoryUsage::GpuOnly);
        colourOut_ = makeBuffer(device, colourBytes, flatUsage, rhi::MemoryUsage::GpuOnly);
        depth_ = makeBuffer(device, depthBytes, flatUsage, rhi::MemoryUsage::GpuOnly);
        depthHost_ = makeBuffer(device, depthBytes, rhi::BufferUsage::TransferDst,
                                rhi::MemoryUsage::GpuToCpu);
    }
    void release() {
        for (rhi::BufferHandle b : {colourIn_, colourOut_, depth_, depthHost_}) {
            device_.destroyBuffer(b);
        }
    }
    const f32* depth() const {
        return static_cast<const f32*>(device_.bufferInfo(depthHost_).value().mappedData);
    }
    u32 frames = 0u;
    bool native = true; // false: the flat colour buffer goes straight back (reference)
    bool sawViewDepth = false;

    [[nodiscard]] std::string_view name() const noexcept override {
        return "FakeNeuralConsumer";
    }
    [[nodiscard]] Status
    addReconstructionPasses(graph::RenderGraph& rg,
                            const renderer::ReconstructionInputs& in) override {
        if (in.renderExtent != in.displayExtent || in.renderExtent.width != kW) {
            return Status::error(StatusCode::InvalidArgument, "fake consumer: 1:1 only");
        }
        sawViewDepth = in.frameData.viewDepth.valid();
        ++frames;
        auto import = [&](const char* n, rhi::BufferHandle h) {
            const rhi::BufferInfo bi = device_.bufferInfo(h).value();
            rhi::BufferDesc bd{};
            bd.size = bi.size;
            bd.usage = bi.usage;
            bd.memory = bi.memory;
            return rg.importBuffer(n, h, bd);
        };
        const auto rgColourIn = import("FakeColourIn", colourIn_);
        const auto rgColourOut = import("FakeColourOut", colourOut_);
        const auto rgDepth = import("FakeDepth", depth_);
        const auto rgDepthHost = import("FakeDepthHost", depthHost_);

        renderer::TextureToBufferDesc c{};
        c.texture = in.colorHdr;
        c.buffer = rgColourIn;
        c.components = 4u;
        c.extent = in.renderExtent;
        flat_.addTextureToBuffer(rg, "FakeColourToFlat", c);
        renderer::TextureToBufferDesc d{};
        d.texture = in.frameData.viewDepth;
        d.buffer = rgDepth;
        d.components = 1u;
        d.extent = in.renderExtent;
        flat_.addTextureToBuffer(rg, "FakeDepthToFlat", d);

        if (native) {
            const VkFns vk = vk_;
            rhi::Device* device = &device_;
            rg.addNativePass(
                "FakeInference", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgColourIn, rhi::PipelineStage::Transfer,
                                 rhi::AccessFlags::TransferRead);
                    b.readBuffer(rgDepth, rhi::PipelineStage::Transfer,
                                 rhi::AccessFlags::TransferRead);
                    b.writeBuffer(rgColourOut, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlags::TransferWrite);
                    b.writeBuffer(rgDepthHost, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlags::TransferWrite);
                },
                [=](const graph::NativePassContext& ctx) {
                    const VkCommandBuffer cb = interop::vulkanCommandBuffer(ctx.commandList);
                    auto vkBuf = [&](graph::RgBufferHandle h) {
                        return interop::vulkanBuffer(*device, ctx.resources.buffer(h))
                            .value()
                            .buffer;
                    };
                    const VkBuffer src = vkBuf(rgColourIn);
                    const VkBuffer dst = vkBuf(rgColourOut);
                    VkBufferCopy all{0u, 0u, VkDeviceSize(kW) * kH * 16u};
                    vk.cmdCopyBuffer(cb, src, dst, 1u, &all);
                    // The pass's own hazard (copy then fill of the same buffer)
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 1u, &mb, 0u, nullptr,
                                          0u, nullptr);
                    const u32 one = 0x3F800000u; // 1.0f
                    vk.cmdFillBuffer(cb, dst, 0u, VkDeviceSize(kW) * 16u, one);
                    VkBufferCopy depthAll{0u, 0u, VkDeviceSize(kW) * kH * 4u};
                    vk.cmdCopyBuffer(cb, vkBuf(rgDepth), vkBuf(rgDepthHost), 1u, &depthAll);
                });
        }

        renderer::BufferToTextureDesc o{};
        o.buffer = native ? rgColourOut : rgColourIn;
        o.components = 4u;
        o.texture = in.outputHdr;
        o.extent = in.displayExtent;
        flat_.addBufferToTexture(rg, "FakeFlatToOutput", o);
        return Status::ok();
    }

  private:
    rhi::Device& device_;
    const renderer::FlatBufferPasses& flat_;
    VkFns vk_;
    rhi::BufferHandle colourIn_{};
    rhi::BufferHandle colourOut_{};
    rhi::BufferHandle depth_{};
    rhi::BufferHandle depthHost_{};
};

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylFakeNeuralConsumerRegression";
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes)
        return 1;
    auto device = devRes.takeValue();
    const interop::VulkanDeviceInfo info = interop::vulkanDeviceInfo(*device);
    VkFns vk;
    CYVEYL_CHECK(vk.load(info));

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

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;
    auto ball = cyprisme::cookMesh(makeSphere(120.0f, 16, 24), cookCfg).takeValue().asset;
    scene::GpuScene gpuScene(*device);
    auto mBall = gpuScene.uploadAsset(ball, "Ball").takeValue();
    const u32 mat = gpuScene.addMaterial(
        scene::MaterialBuilder{}.baseColor(0.7f, 0.5f, 0.3f).roughness(0.5f).build());
    (void)gpuScene.addInstance({mBall, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, mat});
    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-1.0f, 0.2f, -0.5f};
    sun.intensity = 2.0f;
    gpuScene.addLight(sun);
    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-500.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto outTex = device->createTexture(outDesc).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::TransferSrc;
    auto outBuf = makeBuffer(*device, u64(kW) * kH * 4ull, rhi::BufferUsage::TransferDst,
                             rhi::MemoryUsage::GpuToCpu);

    renderer::RenderSettings settings{};
    settings.mode = renderer::RenderMode::RasterPure;
    settings.enableAutoExposure = false;
    settings.enableBloom = false;
    settings.enableGtao = false;
    settings.enableTaa = false;
    settings.enableFxaa = false;
    settings.framesInFlight = 1u;

    auto render = [&]() -> std::vector<u8> {
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, settings).isOk());
        CYVEYL_CHECK(device->waitIdle().isOk());
        auto cmd = device->beginCommandList(rhi::QueueType::Graphics).takeValue();
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmd->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, outBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(std::move(cmd)).isOk());
        const u8* px = static_cast<const u8*>(device->bufferInfo(outBuf).value().mappedData);
        return std::vector<u8>(px, px + kW * kH * 4u);
    };

    const std::vector<u8> ref = render();

    FakeNeuralConsumer consumer(*device, flat, vk);
    renderer.setReconstructionHook(&consumer);
    // The camera jitter (forced by a reconstruction hook) repeats every 16 frames: the reference
    // goes through the same hook without the native pass, 16 frames before the fake inference.
    consumer.native = false;
    const std::vector<u8> refHook = render();
    for (u32 i = 0u; i < 15u; ++i) {
        (void)render();
    }
    consumer.native = true;
    const std::vector<u8> hooked = render();
    CYVEYL_CHECK(consumer.frames == 17u);
    CYVEYL_CHECK(consumer.sawViewDepth);

    u32 diffBelow = 0u;
    for (u32 i = kW * 4u; i < kW * kH * 4u; ++i) {
        if ((i & 3u) != 3u && hooked[i] != refHook[i]) {
            ++diffBelow;
        }
    }
    std::printf("[INFO] texels differing below the first row: %u\n", diffBelow / 3u);
    CYVEYL_CHECK(diffBelow == 0u);
    // First row: the known output (HDR 1.0 tone mapped), the same on every pixel, not the scene
    bool rowConstant = true;
    for (u32 x = 1u; x < kW; ++x) {
        for (u32 c = 0u; c < 3u; ++c) {
            rowConstant = rowConstant && hooked[x * 4u + c] == hooked[c];
        }
    }
    std::printf("[INFO] first row: (%u, %u, %u), reference (%u, %u, %u)\n", hooked[0], hooked[1],
                hooked[2], refHook[0], refHook[1], refHook[2]);
    CYVEYL_CHECK(rowConstant);
    CYVEYL_CHECK(hooked[0] == hooked[1] && hooked[1] == hooked[2] && hooked[0] > 100u);
    CYVEYL_CHECK(hooked[0] != refHook[0] || hooked[1] != refHook[1] || hooked[2] != refHook[2]);

    // The depth the native pass read through its VkBuffer: sphere front at 500 - 120 cm, sky 0
    const f32 centre = consumer.depth()[(kH / 2u) * kW + kW / 2u];
    const f32 corner = consumer.depth()[0];
    std::printf("[INFO] view depth read by the native pass: centre %.2f cm, corner %.2f\n", centre,
                corner);
    CYVEYL_CHECK(std::fabs(centre - 380.0f) < 3.0f);
    CYVEYL_CHECK(corner == 0.0f);

    // Without the consumer: the reference image again
    renderer.setReconstructionHook(nullptr);
    const std::vector<u8> after = render();
    CYVEYL_CHECK(std::memcmp(after.data(), ref.data(), after.size()) == 0);

    CYVEYL_CHECK(device->waitIdle().isOk());
    renderer.shutdown();
    flat.shutdown();
    consumer.release();
    device->destroyBuffer(outBuf);
    device->destroyTexture(outTex);
    CYVEYL_CHECK(device->waitIdle().isOk());
    const u64 valErr = device->validationErrorCount();
    const u64 valWarn = device->validationWarningCount();
    std::printf("[INFO] Vulkan Validation summary: enabled=%d errors=%llu warnings=%llu\n",
                static_cast<int>(device->validationEnabled()),
                static_cast<unsigned long long>(valErr), static_cast<unsigned long long>(valWarn));
    CYVEYL_CHECK(valErr == 0ull);
    CYVEYL_CHECK(valWarn == 0ull);

    if (gFailures != 0) {
        std::printf("[FAIL] FakeNeuralConsumerRegression: %d check(s) failed\n", gFailures);
        return 1;
    }
    std::printf("[PASS] FakeNeuralConsumerRegression\n");
    return 0;
}
