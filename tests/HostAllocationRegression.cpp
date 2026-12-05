// A4 (Cyngine): the host's CPU allocation functions (rhi::DeviceDesc::hostAllocation) are given to
// Vulkan for every object Cyveyl creates and to VMA. Checked with a counting allocator:
//   - a partial set of functions is refused;
//   - the callbacks reach the host (interop::VulkanDeviceInfo::allocationCallbacks) and are
//     called while the device, the renderer and a frame are created;
//   - every alignment asked for is honoured;
//   - once the device is destroyed every allocation was freed (nothing kept at shutdown);
//   - the frame is the same image as with the default allocation (no behaviour change).

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan_core.h>

#include "TestSupport.h"
#include "cyveyl/Cyveyl.h"
#include "cyveyl/interop/VulkanInterop.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <new>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] HostAllocationRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

using namespace cyveyl;

constexpr u32 kW = 64u;
constexpr u32 kH = 48u;

// Counting allocator: a header in front of each block keeps its size and header length. The
// blocks handed out are also kept in a set, so a pointer given back that the allocator never
// returned (a driver bug) is counted as foreign instead of corrupting the heap.
struct Counters {
    std::atomic<i64> live{0};
    std::atomic<u64> allocations{0};
    std::atomic<u64> reallocations{0};
    std::atomic<u64> frees{0};
    std::atomic<u64> misaligned{0};
    std::atomic<u64> foreign{0};
    std::mutex mutex;
    std::unordered_set<void*> blocks;
};

// Name of the device the reference image was rendered on (no callbacks)
std::string gDeviceName;

bool track(Counters* c, void* block, bool insert) {
    std::lock_guard<std::mutex> lock(c->mutex);
    if (insert) {
        c->blocks.insert(block);
        return true;
    }
    return c->blocks.erase(block) != 0u;
}

struct BlockHeader {
    std::size_t size;
    std::size_t headerBytes; // multiple of align, >= sizeof(BlockHeader)
    std::size_t align;
};

BlockHeader headerOf(void* memory) {
    BlockHeader h{};
    std::memcpy(&h, static_cast<unsigned char*>(memory) - sizeof(BlockHeader), sizeof(BlockHeader));
    return h;
}

void* countingAllocate(void* user, std::size_t size, std::size_t alignment) {
    auto* c = static_cast<Counters*>(user);
    const std::size_t align = std::max<std::size_t>(alignment, alignof(std::max_align_t));
    const std::size_t headerBytes = (sizeof(BlockHeader) + align - 1u) / align * align;
    void* base = ::operator new(size + headerBytes, std::align_val_t(align), std::nothrow);
    if (base == nullptr) {
        return nullptr;
    }
    auto* block = static_cast<unsigned char*>(base) + headerBytes;
    const BlockHeader h{size, headerBytes, align};
    std::memcpy(block - sizeof(BlockHeader), &h, sizeof(BlockHeader));
    track(c, block, true);
    if ((reinterpret_cast<std::uintptr_t>(block) & (alignment - 1u)) != 0u) {
        c->misaligned.fetch_add(1u);
    }
    c->live.fetch_add(1);
    c->allocations.fetch_add(1u);
    return block;
}

void countingFree(void* user, void* memory) {
    auto* c = static_cast<Counters*>(user);
    if (!track(c, memory, false)) {
        c->foreign.fetch_add(1u);
        return; // not ours: left alone
    }
    const BlockHeader h = headerOf(memory);
    ::operator delete(static_cast<unsigned char*>(memory) - h.headerBytes,
                      std::align_val_t(h.align));
    c->live.fetch_sub(1);
    c->frees.fetch_add(1u);
}

void* countingReallocate(void* user, void* memory, std::size_t size, std::size_t alignment) {
    auto* c = static_cast<Counters*>(user);
    {
        std::lock_guard<std::mutex> lock(c->mutex);
        if (c->blocks.count(memory) == 0u) {
            c->foreign.fetch_add(1u);
            return nullptr; // not ours: its size is unknown
        }
    }
    void* fresh = countingAllocate(user, size, alignment);
    if (fresh == nullptr) {
        return nullptr;
    }
    std::memcpy(fresh, memory, std::min(size, headerOf(memory).size));
    countingFree(user, memory);
    c->reallocations.fetch_add(1u);
    return fresh;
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

// Renders one frame on a new device and returns the image (`skipped` when the mandatory
// validation layer is missing).
std::vector<u8> renderOnce(const rhi::DeviceDesc& desc, bool expectCallbacks, bool& skipped) {
    std::vector<u8> image;
    auto devRes = rhi::createVulkanDevice(desc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        skipped = true;
        return image;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) {
        return image;
    }
    auto device = devRes.takeValue();
    if (!expectCallbacks) {
        gDeviceName = device->capabilities().deviceName;
    }
    const interop::VulkanDeviceInfo info = interop::vulkanDeviceInfo(*device);
    CYVEYL_CHECK((info.allocationCallbacks != nullptr) == expectCallbacks);
    {
        shader::ShaderSystem shaderSys(device.get());
        const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
        shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
        shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
        shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));
        renderer::Renderer renderer;
        renderer::RendererDesc rDesc{};
        rDesc.shaderSourceRoot = srcRoot / "shaders";
        rDesc.precompiledSpvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
        CYVEYL_CHECK(renderer.initialize(*device, shaderSys, rDesc).isOk());

        cyprisme::CookSettings cookCfg{};
        cookCfg.buildClusterDag = true;
        cookCfg.buildRtMetadata = true;
        auto ball = cyprisme::cookMesh(makeSphere(120.0f, 12, 16), cookCfg).takeValue().asset;
        scene::GpuScene gpuScene(*device);
        auto mBall = gpuScene.uploadAsset(ball, "Ball").takeValue();
        const u32 mat = gpuScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.6f, 0.4f, 0.3f).roughness(0.5f).build());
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
        rhi::BufferDesc bd{};
        bd.size = u64(kW) * kH * 4ull;
        bd.usage = rhi::BufferUsage::TransferDst;
        bd.memory = rhi::MemoryUsage::GpuToCpu;
        bd.registerBindless = false;
        auto outBuf = device->createBuffer(bd).takeValue();
        renderer::RenderTargetDesc rt{};
        rt.colorTarget = outTex;
        rt.extent = {kW, kH};
        rt.format = rhi::Format::RGBA8_UNORM;
        rt.finalLayout = rhi::TextureLayout::TransferSrc;
        renderer::RenderSettings settings{};
        settings.mode = renderer::RenderMode::RasterPure;
        settings.enableAutoExposure = false;
        settings.enableTaa = false;
        settings.framesInFlight = 1u;
        CYVEYL_CHECK(renderer.renderFrame(gpuScene, cam, rt, settings).isOk());
        CYVEYL_CHECK(device->waitIdle().isOk());
        auto cmd = device->beginCommandList(rhi::QueueType::Graphics).takeValue();
        rhi::BufferTextureCopyRegion reg{};
        reg.textureExtent = {kW, kH, 1u};
        cmd->copyTextureToBuffer(outTex, rhi::TextureLayout::TransferSrc, outBuf, reg);
        CYVEYL_CHECK(device->submitAndWait(std::move(cmd)).isOk());
        const u8* px = static_cast<const u8*>(device->bufferInfo(outBuf).value().mappedData);
        image.assign(px, px + kW * kH * 4u);
        CYVEYL_CHECK(device->waitIdle().isOk());
        renderer.shutdown();
        device->destroyBuffer(outBuf);
        device->destroyTexture(outTex);
    }
    CYVEYL_CHECK(device->waitIdle().isOk());
    const u64 valErr = device->validationErrorCount();
    const u64 valWarn = device->validationWarningCount();
    std::printf("[INFO] validation (%s callbacks): errors=%llu warnings=%llu\n",
                expectCallbacks ? "host" : "default", static_cast<unsigned long long>(valErr),
                static_cast<unsigned long long>(valWarn));
    CYVEYL_CHECK(valErr == 0ull);
    CYVEYL_CHECK(valWarn == 0ull);
    return image;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc base{};
    base.applicationName = "CyveylHostAllocationRegression";
    base.headless = true;
    cyveyl::test::applyValidationPolicy(base);

    Counters counters;
    // A partial set is refused before anything is created
    {
        rhi::DeviceDesc partial = base;
        partial.hostAllocation.userData = &counters;
        partial.hostAllocation.allocate = countingAllocate;
        auto res = rhi::createVulkanDevice(partial);
        CYVEYL_CHECK(!res.hasValue() && res.code() == StatusCode::InvalidArgument);
        CYVEYL_CHECK(counters.allocations.load() == 0u);
    }

    bool skipped = false;
    const std::vector<u8> reference = renderOnce(base, false, skipped);
    if (skipped) {
        return cyveyl::test::kSkipExitCode;
    }

    rhi::DeviceDesc withHost = base;
    withHost.hostAllocation.userData = &counters;
    withHost.hostAllocation.allocate = countingAllocate;
    withHost.hostAllocation.reallocate = countingReallocate;
    withHost.hostAllocation.free = countingFree;
    const std::vector<u8> image = renderOnce(withHost, true, skipped);

    std::printf("[INFO] host allocations: %llu, reallocations %llu, frees %llu, live %lld, "
                "foreign %llu\n",
                static_cast<unsigned long long>(counters.allocations.load()),
                static_cast<unsigned long long>(counters.reallocations.load()),
                static_cast<unsigned long long>(counters.frees.load()),
                static_cast<long long>(counters.live.load()),
                static_cast<unsigned long long>(counters.foreign.load()));
    // Mesa lavapipe hands the allocator back a pointer it never got from it (seen with Mesa 25.2,
    // from vkCmdBuildAccelerationStructuresKHR, which works with the default allocator): a driver
    // bug, reported and tolerated on llvmpipe only.
    const bool lavapipe = gDeviceName.find("llvmpipe") != std::string::npos;
    if (counters.foreign.load() != 0u) {
        std::printf("[INFO] %s gave back %llu block(s) it did not allocate\n", gDeviceName.c_str(),
                    static_cast<unsigned long long>(counters.foreign.load()));
    }
    CYVEYL_CHECK(counters.foreign.load() == 0u || lavapipe);
    CYVEYL_CHECK(counters.allocations.load() > 100u);
    CYVEYL_CHECK(counters.misaligned.load() == 0u);
    // The block whose address lavapipe mangles before giving it back stays live: at most one per
    // foreign pointer.
    CYVEYL_CHECK(counters.live.load() == 0 ||
                 (lavapipe && counters.live.load() <= static_cast<i64>(counters.foreign.load())));
    CYVEYL_CHECK(!image.empty() && image == reference);

    if (gFailures != 0) {
        std::printf("[FAIL] HostAllocationRegression: %d check(s) failed\n", gFailures);
        return 1;
    }
    std::printf("[PASS] HostAllocationRegression\n");
    return 0;
}
