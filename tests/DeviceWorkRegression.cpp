// RHI O1: uploads into GPU memory and acceleration structure builds return without waiting for the
// GPU, and a batch groups them in one submission.
//
// The test counts the waits and the submissions through volk's function pointers. It also checks
// that not waiting changes nothing for the caller:
//  * what was uploaded is there for whatever is submitted next, on any queue, in the order of the
//    calls, inside a batch or not;
//  * a buffer, a texture or a structure may be destroyed right after the call that used it
//    (validation layers);
//  * uploads never pile up without limit in CPU-visible memory;
//  * a build that reads CPU-visible geometry still waits, since the caller may write it again.
//
// RHI B11: a pipeline or a query pool given back while the GPU uses it is destroyed when it is done
// (Device::retirePipeline, retireQueryPool), without waiting; so are those of FlatBufferPasses and of
// GpuProfiler (validation layers).
#include <volk.h>

#include "RenderFixture.h"

#include "cyveyl/renderer/FlatBufferPasses.h"
#include "cyveyl/scene/RtScene.h"

#include <chrono>
#include <numeric>

using namespace cyveyl;

namespace {

struct Watch {
    PFN_vkWaitSemaphores wait = nullptr;
    PFN_vkQueueSubmit2 submit = nullptr;
    PFN_vkDeviceWaitIdle idle = nullptr;
    u32 waits = 0u;
    u32 submits = 0u;
} gWatch;

VKAPI_ATTR VkResult VKAPI_CALL watchWait(VkDevice device, const VkSemaphoreWaitInfo* info,
                                         uint64_t timeout) {
    ++gWatch.waits;
    return gWatch.wait(device, info, timeout);
}
VKAPI_ATTR VkResult VKAPI_CALL watchSubmit(VkQueue queue, uint32_t count,
                                           const VkSubmitInfo2* submits, VkFence fence) {
    ++gWatch.submits;
    return gWatch.submit(queue, count, submits, fence);
}
VKAPI_ATTR VkResult VKAPI_CALL watchIdle(VkDevice device) {
    ++gWatch.waits;
    return gWatch.idle(device);
}

class DeviceWork {
  public:
    explicit DeviceWork(test::RenderFixture& fx) : fx_(fx), device_(fx.device()) {}

    // Waits and submissions of `fn`.
    template <typename Fn> void expect(const char* what, u32 waits, u32 submits, Fn&& fn) {
        const u32 w = gWatch.waits;
        const u32 s = gWatch.submits;
        const auto start = std::chrono::steady_clock::now();
        fn();
        const std::chrono::duration<f64, std::milli> ms = std::chrono::steady_clock::now() - start;
        const u32 dw = gWatch.waits - w;
        const u32 ds = gWatch.submits - s;
        std::printf("[DeviceWork] %s: %u waits, %u submissions, %.2f ms\n", what, dw, ds,
                    ms.count());
        fx_.check(dw == waits, std::string(what) + ": " + std::to_string(dw) + " waits, expected " +
                                   std::to_string(waits));
        fx_.check(ds == submits, std::string(what) + ": " + std::to_string(ds) +
                                     " submissions, expected " + std::to_string(submits));
    }

    [[nodiscard]] rhi::BufferHandle buffer(u64 bytes, rhi::MemoryUsage memory,
                                           rhi::BufferUsage extra = rhi::BufferUsage::None) {
        rhi::BufferDesc d{};
        d.size = bytes;
        d.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                  rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc | extra;
        d.memory = memory;
        d.debugName = "DeviceWork";
        return device_.createBuffer(d).takeValue();
    }

    // The first word of `bytes / 4` in `b`, read by a list of `queue`; checks that they follow.
    [[nodiscard]] u32 readRamp(rhi::BufferHandle b, u64 bytes, rhi::QueueType queue) {
        const auto host = buffer(bytes, rhi::MemoryUsage::GpuToCpu);
        auto cmd = device_.beginCommandList(queue).takeValue();
        cmd->copyBuffer(b, host, bytes, 0ull, 0ull);
        fx_.check(device_.submitAndWait(std::move(cmd)).isOk(), "copy to the host");
        std::vector<u32> words(bytes / 4u);
        fx_.check(device_.readBuffer(host, words.data(), bytes).isOk(), "readBuffer");
        device_.destroyBuffer(host);
        for (usize i = 1; i < words.size(); ++i) {
            if (words[i] != words[0] + static_cast<u32>(i)) {
                return ~0u;
            }
        }
        return words[0];
    }

    void uploads() {
        constexpr u64 kBytes = 3ull * 1024ull * 1024ull; // more than one staging block
        const auto gpu = buffer(kBytes, rhi::MemoryUsage::GpuOnly);
        expect("three uploads", 0u, 3u, [&] {
            for (const u32 first : {1000u, 2000u, 3000u}) {
                const std::vector<u32> data = ramp(first, kBytes);
                fx_.check(device_.uploadBuffer(gpu, data.data(), kBytes).isOk(), "uploadBuffer");
            }
        });
        fx_.check(readRamp(gpu, kBytes, rhi::QueueType::Graphics) == 3000u,
                  "the last of three uploads is not what the Graphics queue reads");
        for (u32 i = 0u; i < 20u; ++i) {
            const std::vector<u32> data = ramp(5000u + i, kBytes);
            (void)device_.uploadBuffer(gpu, data.data(), kBytes);
            fx_.check(readRamp(gpu, kBytes, rhi::QueueType::AsyncCompute) == 5000u + i,
                      "an upload is not what the AsyncCompute queue reads after it");
        }

        // Destroyed at once: the copy still runs
        for (u32 i = 0u; i < 8u; ++i) {
            const auto b = buffer(kBytes, rhi::MemoryUsage::GpuOnly);
            const std::vector<u32> data = ramp(i, kBytes);
            (void)device_.uploadBuffer(b, data.data(), kBytes);
            device_.destroyBuffer(b);
        }

        // More than the device lets wait for the GPU
        constexpr u64 kLarge = 96ull * 1024ull * 1024ull;
        const auto large = buffer(kLarge, rhi::MemoryUsage::GpuOnly);
        const std::vector<u32> data = ramp(7u, kLarge);
        const u32 before = gWatch.waits;
        for (u32 i = 0u; i < 6u; ++i) {
            fx_.check(device_.uploadBuffer(large, data.data(), kLarge).isOk(), "large upload");
        }
        std::printf("[DeviceWork] 6 uploads of 96 MiB: %u waits\n", gWatch.waits - before);
        fx_.check(readRamp(large, kLarge, rhi::QueueType::Graphics) == 7u, "large upload");
        device_.destroyBuffer(large);
        device_.destroyBuffer(gpu);
    }

    void batches() {
        constexpr u64 kBytes = 64ull * 1024ull;
        const auto a = buffer(kBytes, rhi::MemoryUsage::GpuOnly);
        const auto b = buffer(kBytes, rhi::MemoryUsage::GpuOnly);
        expect("a batch of 200 uploads", 0u, 1u, [&] {
            rhi::UploadBatch batch(device_);
            for (u32 i = 0u; i < 100u; ++i) {
                const std::vector<u32> data = ramp(i, kBytes);
                (void)device_.uploadBuffer(a, data.data(), kBytes);
                (void)device_.uploadBuffer(b, data.data(), kBytes);
            }
            fx_.check(batch.submit().isOk(), "UploadBatch::submit");
        });
        fx_.check(readRamp(a, kBytes, rhi::QueueType::Graphics) == 99u &&
                      readRamp(b, kBytes, rhi::QueueType::Graphics) == 99u,
                  "uploads of a batch to one buffer are out of order");
        {
            // Nested, with a submission of the same thread and objects destroyed in the middle
            rhi::UploadBatch outer(device_);
            const std::vector<u32> data = ramp(400u, kBytes);
            {
                rhi::UploadBatch inner(device_);
                (void)device_.uploadBuffer(a, data.data(), kBytes);
            }
            const auto gone = buffer(kBytes, rhi::MemoryUsage::GpuOnly);
            (void)device_.uploadBuffer(gone, data.data(), kBytes);
            device_.destroyBuffer(gone);
            const auto retired = buffer(kBytes, rhi::MemoryUsage::GpuOnly);
            (void)device_.uploadBuffer(retired, data.data(), kBytes);
            device_.retireBuffer(retired);
            fx_.check(readRamp(a, kBytes, rhi::QueueType::Graphics) == 400u,
                      "a list submitted inside a batch does not see its uploads");
            const std::vector<u32> more = ramp(500u, kBytes);
            (void)device_.uploadBuffer(a, more.data(), kBytes);
        }
        fx_.check(readRamp(a, kBytes, rhi::QueueType::AsyncCompute) == 500u,
                  "the upload after it is lost");
        device_.destroyBuffer(a);
        device_.destroyBuffer(b);
    }

    void texture() {
        rhi::TextureDesc td{};
        td.extent = {256u, 256u, 1u};
        td.format = rhi::Format::RGBA8_UNORM;
        td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst |
                   rhi::TextureUsage::TransferSrc;
        td.debugName = "DeviceWork.Texture";
        const auto tex = device_.createTexture(td).takeValue();
        const u64 bytes = 256ull * 256ull * 4ull;
        expect("two uploads of a texture", 0u, 2u, [&] {
            for (const u32 first : {10u, 20u}) {
                const std::vector<u32> data = ramp(first, bytes);
                rhi::TextureMipUpload mip{};
                mip.data = {reinterpret_cast<const u8*>(data.data()), bytes};
                fx_.check(device_.uploadTextureMips(tex, std::span(&mip, 1u),
                                                    rhi::TextureLayout::TransferSrc)
                              .isOk(),
                          "uploadTextureMips");
            }
        });
        const auto host = buffer(bytes, rhi::MemoryUsage::GpuToCpu);
        auto cmd = device_.beginCommandList(rhi::QueueType::Graphics).takeValue();
        rhi::BufferTextureCopyRegion region{};
        region.textureExtent = {256u, 256u, 1u};
        cmd->copyTextureToBuffer(tex, rhi::TextureLayout::TransferSrc, host, region);
        fx_.check(device_.submitAndWait(std::move(cmd)).isOk(), "read the texture");
        std::vector<u32> words(bytes / 4u);
        (void)device_.readBuffer(host, words.data(), bytes);
        fx_.check(words == ramp(20u, bytes), "the texture does not have its last upload");
        device_.destroyBuffer(host);
        device_.destroyTexture(tex);
    }

    void accelerationStructures() {
        if (!device_.capabilities().hasRayQuery) {
            std::printf("[DeviceWork] no ray query: acceleration structures skipped\n");
            return;
        }
        const f32 triangle[] = {0.0f, 0.0f, 0.0f, 0.0f, 100.0f, 0.0f, 0.0f, 0.0f, 100.0f};
        const u32 indices[] = {0u, 1u, 2u};
        rhi::BlasDesc blas{};
        blas.allowUpdate = true;
        blas.geometries.resize(1u);
        rhi::BlasGeometryInput& g = blas.geometries[0];
        g.vertexCount = 3u;
        g.vertexStride = 12u;
        g.triangleCount = 1u;
        const auto input = rhi::BufferUsage::AccelerationStructureBuildInput;
        rhi::AccelerationStructureHandle bottom{};
        rhi::AccelerationStructureHandle top{};
        const auto build = [&](rhi::MemoryUsage memory) {
            g.vertexBuffer = buffer(sizeof(triangle), memory, input);
            g.indexBuffer = buffer(sizeof(indices), memory, input);
            (void)device_.uploadBuffer(g.vertexBuffer, triangle, sizeof(triangle));
            (void)device_.uploadBuffer(g.indexBuffer, indices, sizeof(indices));
            bottom = device_.createBlas(blas).takeValue();
        };
        const auto trace = [&] {
            rhi::TlasDesc tlas{};
            tlas.instances.resize(1u);
            tlas.instances[0].blas = bottom;
            tlas.instances[0].transformRowMajor = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                                                   0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
            top = device_.createTlas(tlas).takeValue();
        };
        const auto destroy = [&] {
            device_.destroyAccelerationStructure(top);
            device_.destroyAccelerationStructure(bottom);
            device_.destroyBuffer(g.vertexBuffer);
            device_.destroyBuffer(g.indexBuffer);
        };
        expect("geometry, BLAS, refit, TLAS", 0u, 5u, [&] {
            build(rhi::MemoryUsage::GpuOnly);
            fx_.check(device_.refitBlas(bottom, blas).isOk(), "refitBlas");
            trace();
            destroy();
        });
        expect("the same in a batch", 0u, 1u, [&] {
            rhi::UploadBatch batch(device_);
            build(rhi::MemoryUsage::GpuOnly);
            fx_.check(device_.refitBlas(bottom, blas).isOk(), "refitBlas");
            trace();
            destroy();
        });
        expect("BLAS from CPU-visible geometry", 1u, 1u, [&] { build(rhi::MemoryUsage::CpuToGpu); });
        trace();
        destroy();
    }

    // What a host calls to load a mesh and trace it
    void meshes() {
        const auto box = test::cookBox(50.0f, 50.0f, 50.0f);
        scene::GpuScene scene(device_);
        scene::MeshHandle first{};
        expect("GpuScene::uploadAsset", 0u, 1u,
               [&] { first = scene.uploadAsset(box, "A").takeValue(); });
        const auto second = scene.uploadAsset(box, "B").takeValue();
        const u32 grey = scene.addMaterial(scene::MaterialBuilder{}.build());
        (void)scene.addInstance({first, {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
        (void)scene.addInstance({second, {0.0, 200.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
        scene::Camera camera;
        camera.setPerspective(1.0f, 64u, 64u, 10.0f);
        camera.lookAt({-600.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
        fx_.check(scene.syncToGpu(camera, 1u, 0u).isOk(), "syncToGpu");
        if (device_.capabilities().hasRayQuery) {
            scene::RtScene rt(device_);
            expect("RtScene::syncFromScene, two BLAS and a TLAS", 0u, 1u,
                   [&] { fx_.check(rt.syncFromScene(scene, camera).isOk(), "syncFromScene"); });
        }
    }

    // Given back while the GPU has yet to reach it, behind long copies
    void retired() {
        constexpr u64 kLarge = 64ull * 1024ull * 1024ull;
        const auto from = buffer(kLarge, rhi::MemoryUsage::GpuOnly);
        const auto to = buffer(kLarge, rhi::MemoryUsage::GpuOnly);
        const std::filesystem::path shaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
        renderer::FlatBufferPasses flat;
        fx_.check(flat.initialize(device_, fx_.shaders(), shaders,
                                  std::filesystem::path(CYVEYL_SHADER_BINARY_DIR))
                      .isOk(),
                  "FlatBufferPasses::initialize");
        graph::GpuProfiler profiler;
        fx_.check(profiler.initialize(device_, 8u).isOk(), "GpuProfiler::initialize");
        rhi::BufferDesc bd{};
        bd.size = 64ull * 64ull * 16ull;
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress;
        const auto out = device_.createBuffer(bd).takeValue();
        rhi::TextureDesc td{};
        td.extent = {64u, 64u, 1u};
        td.format = rhi::Format::RGBA8_UNORM;
        td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage |
                   rhi::TextureUsage::TransferDst;
        const auto image = device_.createTexture(td).takeValue();

        graph::RenderGraph rg;
        const auto rgFrom = rg.importBuffer("From", from, {});
        const auto rgTo = rg.importBuffer("To", to, {});
        const auto rgImage = rg.importTexture("Image", image, td);
        const auto rgOut = rg.importBuffer("Out", out, bd);
        rg.addPass(
            "Busy", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readBuffer(rgFrom, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead);
                b.writeBuffer(rgTo, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
                b.writeTexture(rgImage, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
                               rhi::TextureLayout::TransferDst);
                b.setSideEffect();
            },
            [&](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                for (u32 i = 0u; i < 64u; ++i) {
                    cmd.copyBuffer(from, to, kLarge, 0ull, 0ull);
                    rhi::BarrierBatch again{};
                    again.memoryBarriers.push_back(
                        {rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
                         rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite});
                    cmd.pipelineBarrier(again);
                }
                cmd.clearColorTexture(image, rhi::TextureLayout::TransferDst, {});
            });
        renderer::TextureToBufferDesc desc{};
        desc.texture = rgImage;
        desc.buffer = rgOut;
        desc.components = 4u;
        desc.extent = {64u, 64u};
        flat.addTextureToBuffer(rg, "Flat", desc);
        fx_.check(rg.compile(&device_).isOk(), "RenderGraph::compile");
        auto cmd = device_.beginCommandList().takeValue();
        profiler.beginFrame(*cmd);
        fx_.check(rg.execute(device_, *cmd, &profiler).hasValue(), "RenderGraph::execute");
        const u64 value = device_.submit(std::move(cmd)).takeValue();
        expect("shutdown while the GPU works", 0u, 0u, [&] {
            flat.shutdown();
            profiler.shutdown();
        });
        fx_.check(device_.waitTimeline(rhi::QueueType::Graphics, value, 0ull).code ==
                      StatusCode::Timeout,
                  "the GPU was not busy: the test shows nothing");
        fx_.check(device_.waitIdle().isOk(), "waitIdle");
        device_.collectGarbage();
        device_.destroyBuffer(from);
        device_.destroyBuffer(to);
        device_.destroyBuffer(out);
        device_.destroyTexture(image);
    }

  private:
    [[nodiscard]] static std::vector<u32> ramp(u32 first, u64 bytes) {
        std::vector<u32> v(bytes / 4u);
        std::iota(v.begin(), v.end(), first);
        return v;
    }

    test::RenderFixture& fx_;
    rhi::Device& device_;
};

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("DeviceWork", 64u, 64u);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    gWatch.wait = vkWaitSemaphores;
    gWatch.submit = vkQueueSubmit2;
    gWatch.idle = vkDeviceWaitIdle;
    vkWaitSemaphores = watchWait;
    vkQueueSubmit2 = watchSubmit;
    vkDeviceWaitIdle = watchIdle;
    {
        DeviceWork t(fx);
        t.uploads();
        t.batches();
        t.texture();
        t.accelerationStructures();
        t.meshes();
        t.retired();
    }
    vkWaitSemaphores = gWatch.wait;
    vkQueueSubmit2 = gWatch.submit;
    vkDeviceWaitIdle = gWatch.idle;
    return fx.finish();
}
