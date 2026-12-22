// Regression tests for audit 2026-11-29 findings that the original suite could not see:
//  1. Staging ring: one enqueueAsyncBufferUploads() batch with >= 6 uploads must land every
//     payload in its own buffer (C2: slices of a batch were all written at ring offset 0).
//  2. KTX2: overflowing / truncated / garbage level indices must be rejected (C4: u64
//     wrap-around in byteOffset + byteLength allowed out-of-bounds reads).
//  3. AgX: mid-grey and a few HDR values through the real ToneMapAgX compute shader must match
//     the reference AgX curve (pow 2.2 EOTF before the sRGB encode: C5 double gamma).
// Tests 1 and 2 may fail until the RHI / scene fixes land (they are owned by other agents).

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

using namespace cyveyl;

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] UploadAndFormatsRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

// ---------------------------------------------------------------------------------------------
// 1. Staging ring multi-upload batch
// ---------------------------------------------------------------------------------------------
void testStagingRingBatch(rhi::Device& device) {
    constexpr u32 kUploads = 8u;
    std::vector<rhi::BufferHandle> buffers;
    std::vector<std::vector<u8>> payloads;
    for (u32 i = 0u; i < kUploads; ++i) {
        const u64 size = 4096ull + 1237ull * i; // different, non-aligned sizes
        rhi::BufferDesc bd{};
        bd.size = size;
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                   rhi::BufferUsage::TransferSrc;
        // Host-readable destination (Device::readBuffer maps the buffer); the payload still goes
        // through the async staging ring + transfer queue copy.
        bd.memory = rhi::MemoryUsage::GpuToCpu;
        bd.registerBindless = false;
        bd.debugName = "UploadTest.Buffer";
        auto b = device.createBuffer(bd);
        CYVEYL_CHECK(b.hasValue());
        if (!b) {
            return;
        }
        buffers.push_back(b.value());
        std::vector<u8> data(static_cast<usize>(size));
        for (usize k = 0; k < data.size(); ++k) {
            data[k] = static_cast<u8>((k * 31u + i * 97u + (k >> 8u)) & 0xFFu);
        }
        payloads.push_back(std::move(data));
    }

    std::vector<rhi::AsyncBufferUpload> uploads;
    for (u32 i = 0u; i < kUploads; ++i) {
        rhi::AsyncBufferUpload up{};
        up.dstBuffer = buffers[i];
        up.dstOffset = 0ull;
        up.data = payloads[i].data();
        up.sizeBytes = payloads[i].size();
        uploads.push_back(up);
    }
    auto enq = device.enqueueAsyncBufferUploads(uploads);
    CYVEYL_CHECK(enq.hasValue());
    CYVEYL_CHECK(device.waitIdle().isOk());

    u32 mismatching = 0u;
    for (u32 i = 0u; i < kUploads; ++i) {
        std::vector<u8> back(payloads[i].size(), 0u);
        CYVEYL_CHECK(device.readBuffer(buffers[i], back.data(), back.size()).isOk());
        if (std::memcmp(back.data(), payloads[i].data(), back.size()) != 0) {
            ++mismatching;
            std::fprintf(stderr, "[FAIL] staging ring upload %u corrupted\n", i);
        }
    }
    std::printf("[INFO] Staging ring batch of %u uploads: %u corrupted\n", kUploads, mismatching);
    CYVEYL_CHECK(mismatching == 0u);
    for (auto b : buffers) {
        device.destroyBuffer(b);
    }
}

// ---------------------------------------------------------------------------------------------
// 2. KTX2 overflow / garbage rejection
// ---------------------------------------------------------------------------------------------
void writeU64Le(std::vector<u8>& bytes, usize offset, u64 v) {
    for (int b = 0; b < 8; ++b) {
        bytes[offset + static_cast<usize>(b)] = static_cast<u8>((v >> (8 * b)) & 0xFFu);
    }
}

u64 readLe(const std::vector<u8>& bytes, usize offset, u32 size) {
    u64 v = 0ull;
    for (u32 b = 0u; b < size; ++b) {
        v |= static_cast<u64>(bytes[offset + b]) << (8u * b);
    }
    return v;
}

// RHI B12: what the KTX 2.0 specification asks of a file, and a strict reader checks
void testKtx2Conformance() {
    struct Case {
        rhi::Format format;
        u32 blockBytes, blockSize;
        u32 model, transfer; // of the format descriptor
        u32 samples;
    };
    const Case cases[] = {
        {rhi::Format::RGBA8_UNORM, 4u, 1u, 1u, 1u, 4u}, {rhi::Format::RGBA8_SRGB, 4u, 1u, 1u, 2u, 4u},
        {rhi::Format::BC1_SRGB, 8u, 4u, 128u, 2u, 1u},  {rhi::Format::BC2_UNORM, 16u, 4u, 129u, 1u, 2u},
        {rhi::Format::BC3_SRGB, 16u, 4u, 130u, 2u, 2u}, {rhi::Format::BC4_SNORM, 8u, 4u, 131u, 1u, 1u},
        {rhi::Format::BC5_UNORM, 16u, 4u, 132u, 1u, 2u},
        {rhi::Format::BC6H_SFLOAT, 16u, 4u, 133u, 1u, 1u},
        {rhi::Format::BC7_SRGB, 16u, 4u, 134u, 2u, 1u},
        {rhi::Format::ASTC_6x6_UNORM, 16u, 6u, 162u, 1u, 1u}};
    for (const Case& c : cases) {
        scene::Ktx2ImageData img{};
        img.format = c.format;
        img.width = 20u;
        img.height = 12u;
        for (u32 w = img.width, h = img.height;; w = std::max(1u, w / 2u), h = std::max(1u, h / 2u)) {
            img.mips.emplace_back(static_cast<usize>(rhi::computeTextureMipBytes(c.format, w, h)),
                                  static_cast<u8>(img.mips.size() + 1u));
            if (w == 1u && h == 1u) {
                break;
            }
        }
        img.mipLevels = static_cast<u32>(img.mips.size());
        const std::vector<u8> file = scene::TextureManager::writeKtx2ToMemory(img).takeValue();
        CYVEYL_CHECK(readLe(file, 16u, 4u) == 1ull); // typeSize

        // Format descriptor, right after the level index
        const u64 dfd = readLe(file, 48u, 4u);
        const u64 dfdBytes = readLe(file, 52u, 4u);
        CYVEYL_CHECK(dfd == 80ull + 24ull * img.mipLevels);
        CYVEYL_CHECK(dfdBytes == 28ull + 16ull * c.samples);
        const u64 kvd = readLe(file, 56u, 4u);
        const u64 kvdBytes = readLe(file, 60u, 4u);
        if (dfd != 0ull && dfd + dfdBytes <= file.size()) {
            const usize at = static_cast<usize>(dfd);
            CYVEYL_CHECK(readLe(file, at, 4u) == dfdBytes);
            CYVEYL_CHECK(readLe(file, at + 4u, 4u) == 0ull);
            CYVEYL_CHECK(readLe(file, at + 8u, 2u) == 2ull);
            CYVEYL_CHECK(readLe(file, at + 10u, 2u) == dfdBytes - 4ull);
            CYVEYL_CHECK(file[at + 12u] == c.model && file[at + 13u] == 1u);
            CYVEYL_CHECK(file[at + 14u] == c.transfer && file[at + 15u] == 0u);
            CYVEYL_CHECK(file[at + 16u] == c.blockSize - 1u && file[at + 17u] == c.blockSize - 1u);
            CYVEYL_CHECK(readLe(file, at + 20u, 4u) == c.blockBytes);
            u32 bits = 0u;
            for (u32 s = 0u; s < c.samples; ++s) {
                const usize sample = at + 28u + 16u * s;
                CYVEYL_CHECK(readLe(file, sample, 2u) == bits); // one after the other
                bits += file[sample + 2u] + 1u;
                CYVEYL_CHECK(readLe(file, sample + 8u, 4u) != readLe(file, sample + 12u, 4u));
                // Alpha is never sRGB
                const u32 channel = file[sample + 3u];
                CYVEYL_CHECK((channel & 15u) != 15u || ((channel & 16u) != 0u) == (c.transfer == 2u));
            }
            CYVEYL_CHECK(bits == c.blockBytes * 8u);
        }
        CYVEYL_CHECK(kvd == dfd + dfdBytes);
        CYVEYL_CHECK(kvdBytes > 4ull && kvdBytes % 4ull == 0ull);

        // The smallest mip first, each one aligned on its block and right after the previous one
        u64 end = kvd + kvdBytes;
        for (u32 mip = img.mipLevels; mip-- > 0u;) {
            const u64 offset = readLe(file, 80u + 24u * mip, 8u);
            CYVEYL_CHECK(offset == (end + c.blockBytes - 1ull) / c.blockBytes * c.blockBytes);
            end = offset + readLe(file, 88u + 24u * mip, 8u);
        }
        CYVEYL_CHECK(end == file.size());
        const auto back = scene::TextureManager::parseKtx2(file);
        CYVEYL_CHECK(back.hasValue() && back.value().mips == img.mips &&
                     back.value().format == img.format);
    }
}

void testKtx2Rejection(scene::TextureManager& texMgr) {
    scene::Ktx2ImageData img{};
    img.format = rhi::Format::RGBA8_UNORM;
    img.width = 4u;
    img.height = 4u;
    img.mipLevels = 1u;
    img.mips.push_back(std::vector<u8>(4u * 4u * 4u, 0x7Fu));
    auto encoded = scene::TextureManager::writeKtx2ToMemory(img);
    CYVEYL_CHECK(encoded.hasValue());
    if (!encoded) {
        return;
    }
    const std::vector<u8> good = encoded.value();
    CYVEYL_CHECK(scene::TextureManager::parseKtx2(good).hasValue());

    // Level index entry 0 sits at byte 80: {u64 byteOffset, u64 byteLength, u64 uncompressed}
    {
        // byteOffset + byteLength wraps around in u64 to a value smaller than the file size
        std::vector<u8> evil = good;
        writeU64Le(evil, 80u, 0xFFFFFFFFFFFFFF00ull);
        writeU64Le(evil, 88u, 0x0000000000000140ull);
        CYVEYL_CHECK(!scene::TextureManager::parseKtx2(evil).hasValue());
        CYVEYL_CHECK(!texMgr.loadKtx2FromMemory(evil, false, "Ktx2OverflowTest").hasValue());
    }
    {
        // byteLength larger than the file
        std::vector<u8> evil = good;
        writeU64Le(evil, 88u, 0x0000000100000000ull);
        CYVEYL_CHECK(!scene::TextureManager::parseKtx2(evil).hasValue());
    }
    {
        // Truncated payload
        std::vector<u8> truncated(good.begin(), good.end() - 16);
        CYVEYL_CHECK(!scene::TextureManager::parseKtx2(truncated).hasValue());
    }
    {
        // Garbage: valid identifier, random header/index
        std::vector<u8> garbage = good;
        u32 state = 0x12345u;
        for (usize i = 12u; i < garbage.size(); ++i) {
            state = state * 1664525u + 1013904223u;
            garbage[i] = static_cast<u8>(state >> 24u);
        }
        auto res = scene::TextureManager::parseKtx2(garbage);
        CYVEYL_CHECK(!res.hasValue());
        // Pure noise without the KTX2 identifier
        std::vector<u8> noise(256u);
        for (auto& b : noise) {
            state = state * 1664525u + 1013904223u;
            b = static_cast<u8>(state >> 24u);
        }
        CYVEYL_CHECK(!scene::TextureManager::parseKtx2(noise).hasValue());
    }
}

// ---------------------------------------------------------------------------------------------
// 3. AgX reference curve through the real tone-mapping shader
// ---------------------------------------------------------------------------------------------
struct ToneMapPushGpu {
    u64 exposureBufferAddr = 0ull;
    u32 hdrSampledIndex = 0u;
    u32 outLdrStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 toneMapOp = 0u; // AgX
    f32 manualExposure = 1.0f;
    u32 useAutoExposure = 0u;
    u32 lutSampledIndex = 0xFFFFFFFFu;
    u32 lutSamplerIndex = 0xFFFFFFFFu;
    u32 lutSize = 0u;
    f32 lutStrength = 0.0f;
};

double agxCurve(double x) {
    const double x2 = x * x;
    const double x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 +
           0.1191 * x - 0.00232;
}

double srgbEncode(double lin) {
    return (lin <= 0.0031308) ? lin * 12.92 : 1.055 * cyskalyr::pow(lin, 1.0 / 2.4) - 0.055;
}

// Reference AgX for a grey input (inset/outset rows of a grey value are ~identity)
void agxReferenceGrey(double v, double& correct, double& doubleGamma) {
    const double insetRow = 0.842479062253094 + 0.0784335999999992 + 0.0792237451477643;
    const double outsetRow = 1.19687900512017 - 0.0980208811401368 - 0.0990297440797205;
    const double minEv = -12.47393;
    const double maxEv = 4.026069;
    double lg = cyskalyr::log2(std::max(v * insetRow, 1e-10));
    lg = std::clamp(lg, minEv, maxEv);
    lg = (lg - minEv) / (maxEv - minEv);
    const double outset = std::clamp(agxCurve(lg) * outsetRow, 0.0, 1.0);
    correct = srgbEncode(std::clamp(cyskalyr::pow(outset, 2.2), 0.0, 1.0));
    doubleGamma = srgbEncode(outset);
}

void testAgxReference(rhi::Device& device, shader::ShaderSystem& shaderSys,
                      const std::filesystem::path& srcRoot, const std::filesystem::path& spvRoot) {
    shader::ShaderCompileRequest req{};
    req.sourcePath = srcRoot / "shaders/cyveyl/postprocess/ToneMapAgX.slang";
    req.entryPoint = "csToneMapAgX";
    req.stage = rhi::ShaderStage::Compute;
    req.precompiledSpirvPath = spvRoot / "ToneMapAgX.cs.spv";
    auto sh = shaderSys.registerShader("UploadTest.ToneMapAgX", req);
    CYVEYL_CHECK(sh.hasValue());
    if (!sh) {
        return;
    }
    auto pipe = device.createComputePipeline({sh.value(), "UploadTest.ToneMapAgX"});
    CYVEYL_CHECK(pipe.hasValue());
    if (!pipe) {
        return;
    }

    constexpr u32 kW = 4u;
    const std::array<f32, kW> greys = {0.18f, 0.02f, 1.0f, 4.0f};
    std::vector<f32> hdr;
    for (const f32 g : greys) {
        hdr.insert(hdr.end(), {g, g, g, 1.0f});
    }

    rhi::TextureDesc inDesc{};
    inDesc.extent = {kW, 1u, 1u};
    inDesc.format = rhi::Format::RGBA32_FLOAT;
    inDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
    inDesc.debugName = "UploadTest.AgxIn";
    auto inTex = device.createTexture(inDesc);
    CYVEYL_CHECK(inTex.hasValue());
    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, 1u, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    outDesc.debugName = "UploadTest.AgxOut";
    auto outTex = device.createTexture(outDesc);
    CYVEYL_CHECK(outTex.hasValue());
    if (!inTex || !outTex) {
        return;
    }

    const rhi::TextureMipUpload mip{0u, 0u,
                                    std::span<const u8>(reinterpret_cast<const u8*>(hdr.data()),
                                                        hdr.size() * sizeof(f32))};
    CYVEYL_CHECK(device.uploadTextureMips(inTex.value(), std::span<const rhi::TextureMipUpload>(&mip, 1u))
                     .isOk());

    rhi::BufferDesc rbDesc{};
    rbDesc.size = kW * 4ull;
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.registerBindless = false;
    rbDesc.debugName = "UploadTest.AgxReadback";
    auto rb = device.createBuffer(rbDesc);
    CYVEYL_CHECK(rb.hasValue());
    if (!rb) {
        return;
    }

    auto cmdRes = device.beginCommandList(rhi::QueueType::Graphics);
    CYVEYL_CHECK(cmdRes.hasValue());
    if (!cmdRes) {
        return;
    }
    auto& cmd = *cmdRes.value();
    rhi::BarrierBatch toGeneral{};
    rhi::TextureBarrierDesc tb{};
    tb.texture = outTex.value();
    tb.srcStage = rhi::PipelineStage::TopOfPipe;
    tb.dstStage = rhi::PipelineStage::ComputeShader;
    tb.dstAccess = rhi::AccessFlags::ShaderWrite;
    tb.oldLayout = rhi::TextureLayout::Undefined;
    tb.newLayout = rhi::TextureLayout::General;
    toGeneral.textureBarriers.push_back(tb);
    cmd.pipelineBarrier(toGeneral);

    ToneMapPushGpu pc{};
    pc.hdrSampledIndex = device.textureInfo(inTex.value()).value().bindlessSampledIndex;
    pc.outLdrStorageIndex = device.textureInfo(outTex.value()).value().bindlessStorageIndex;
    pc.width = kW;
    pc.height = 1u;
    cmd.bindComputePipeline(pipe.value());
    cmd.pushConstants(pc);
    cmd.dispatch(1u, 1u, 1u);

    rhi::BarrierBatch toSrc{};
    rhi::TextureBarrierDesc tb2{};
    tb2.texture = outTex.value();
    tb2.srcStage = rhi::PipelineStage::ComputeShader;
    tb2.srcAccess = rhi::AccessFlags::ShaderWrite;
    tb2.dstStage = rhi::PipelineStage::Transfer;
    tb2.dstAccess = rhi::AccessFlags::TransferRead;
    tb2.oldLayout = rhi::TextureLayout::General;
    tb2.newLayout = rhi::TextureLayout::TransferSrc;
    toSrc.textureBarriers.push_back(tb2);
    cmd.pipelineBarrier(toSrc);

    rhi::BufferTextureCopyRegion reg{};
    reg.textureExtent = {kW, 1u, 1u};
    cmd.copyTextureToBuffer(outTex.value(), rhi::TextureLayout::TransferSrc, rb.value(), reg);
    CYVEYL_CHECK(device.submitAndWait(cmdRes.takeValue()).isOk());

    std::array<u8, kW * 4u> px{};
    CYVEYL_CHECK(device.readBuffer(rb.value(), px.data(), px.size()).isOk());
    for (u32 i = 0u; i < kW; ++i) {
        double correct = 0.0;
        double doubleGamma = 0.0;
        agxReferenceGrey(greys[i], correct, doubleGamma);
        const double gpu = px[i * 4u] / 255.0;
        std::printf("[INFO] AgX(%.2f): GPU=%.4f reference=%.4f (double-gamma would be %.4f)\n",
                    greys[i], gpu, correct, doubleGamma);
        CYVEYL_CHECK(std::abs(gpu - correct) <= 2.5 / 255.0);
        CYVEYL_CHECK(px[i * 4u] == px[i * 4u + 1u] && px[i * 4u + 1u] == px[i * 4u + 2u]);
        if (std::abs(correct - doubleGamma) > 8.0 / 255.0) {
            CYVEYL_CHECK(std::abs(gpu - doubleGamma) > 4.0 / 255.0);
        }
    }

    device.destroyBuffer(rb.value());
    device.destroyTexture(inTex.value());
    device.destroyTexture(outTex.value());
    device.destroyPipeline(pipe.value());
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylUploadAndFormatsRegression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) {
        return 1;
    }
    auto device = devRes.takeValue();

    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    testStagingRingBatch(*device);

    // A texture used by copies alone: Vulkan allows no view of it (validation layer)
    rhi::TextureDesc copies{};
    copies.extent = {16u, 16u, 1u};
    copies.format = rhi::Format::RGBA8_UNORM;
    copies.usage = rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
    const auto forCopies = device->createTexture(copies);
    CYVEYL_CHECK(forCopies.hasValue());
    device->destroyTexture(forCopies.value());

    {
        scene::TextureManager texMgr(*device);
        CYVEYL_CHECK(texMgr.initialize().isOk());
        testKtx2Conformance();
        testKtx2Rejection(texMgr);
        texMgr.shutdown();
    }

    testAgxReference(*device, shaderSys, srcRoot, spvRoot);

    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());
    const u64 valErr = device->validationErrorCount();
    std::printf("[INFO] Vulkan Validation: enabled=%d errors=%llu warnings=%llu\n",
                static_cast<int>(device->validationEnabled()),
                static_cast<unsigned long long>(valErr),
                static_cast<unsigned long long>(device->validationWarningCount()));
    CYVEYL_CHECK(valErr == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl UploadAndFormatsRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl UploadAndFormatsRegression PASSED\n");
    return 0;
}
