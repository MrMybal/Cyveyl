#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"
#if defined(CYVEYL_HAS_GLTF) && CYVEYL_HAS_GLTF
#include "cyveyl/scene/GltfSceneLoader.h"
#endif

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] TexturedPbrAndPickingRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

cyprisme::RawMesh makeSphere(float radius, int stacks, int slices) {
    cyprisme::RawMesh m;
    const float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0f * kPi;
            // Poles along +Z; theta = 90 deg faces -X (towards a camera looking down +X).
            const float nx = -cyskalyr::sin(phi) * cyskalyr::sin(theta);
            const float ny = cyskalyr::sin(phi) * cyskalyr::cos(theta);
            const float nz = cyskalyr::cos(phi);
            m.positions.push_back({nx * radius, ny * radius, nz * radius});
            m.normals.push_back({nx, ny, nz});
            m.uv0.push_back({u * 2.0f, v * 2.0f});
        }
    }
    const int ring = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            const cyprisme::u32 a = static_cast<cyprisme::u32>(i * ring + j);
            const cyprisme::u32 b = static_cast<cyprisme::u32>((i + 1) * ring + j);
            const cyprisme::u32 c = static_cast<cyprisme::u32>((i + 1) * ring + j + 1);
            const cyprisme::u32 d = static_cast<cyprisme::u32>(i * ring + j + 1);
            // Clockwise seen from outside: cross(b - a, c - a) points outward.
            m.indices.push_back(a);
            m.indices.push_back(b);
            m.indices.push_back(c);
            m.indices.push_back(a);
            m.indices.push_back(c);
            m.indices.push_back(d);
        }
    }
    m.materials.push_back({"Mat", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(m.indices.size())});
    return m;
}

// Quad in the YZ plane facing -X (towards a camera looking down +X): halfW along Y (right),
// halfH along Z (up).
cyprisme::RawMesh makeQuadYZ(float halfW, float halfH, cyprisme::SurfaceFlags flags) {
    cyprisme::RawMesh m;
    m.positions = {
        {0.0f, -halfW, -halfH},
        {0.0f, +halfW, -halfH},
        {0.0f, +halfW, +halfH},
        {0.0f, -halfW, +halfH},
    };
    m.normals = {{-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}};
    m.uv0 = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    m.indices = {0, 2, 1, 0, 3, 2}; // clockwise seen from -X: cross(b - a, c - a) = -X
    m.materials.push_back({"Quad", flags, 0.5f, 0u});
    m.submeshes.push_back({0u, 0u, 6u});
    return m;
}

std::vector<cyveyl::u8> readbackRgba8(cyveyl::rhi::Device& device, cyveyl::rhi::TextureHandle tex,
                                      cyveyl::Extent2D ext) {
    const cyveyl::u64 bytes = static_cast<cyveyl::u64>(ext.width) * ext.height * 4ull;
    cyveyl::rhi::BufferDesc rbDesc{};
    rbDesc.size = bytes;
    rbDesc.usage = cyveyl::rhi::BufferUsage::TransferDst;
    rbDesc.memory = cyveyl::rhi::MemoryUsage::GpuToCpu;
    rbDesc.debugName = "TestReadbackRgba8";
    auto rb = device.createBuffer(rbDesc).takeValue();

    auto cmd = device.beginCommandList(cyveyl::rhi::QueueType::Graphics).takeValue();
    cyveyl::rhi::BarrierBatch b{};
    cyveyl::rhi::TextureBarrierDesc tb{};
    tb.texture = tex;
    tb.srcStage = cyveyl::rhi::PipelineStage::AllCommands;
    tb.srcAccess = cyveyl::rhi::AccessFlags::MemoryWrite;
    tb.dstStage = cyveyl::rhi::PipelineStage::Transfer;
    tb.dstAccess = cyveyl::rhi::AccessFlags::TransferRead;
    tb.oldLayout = cyveyl::rhi::TextureLayout::General;
    tb.newLayout = cyveyl::rhi::TextureLayout::TransferSrc;
    b.textureBarriers.push_back(tb);
    cmd->pipelineBarrier(b);

    cyveyl::rhi::BufferTextureCopyRegion region{};
    region.textureExtent = {ext.width, ext.height, 1u};
    cmd->copyTextureToBuffer(tex, cyveyl::rhi::TextureLayout::TransferSrc, rb, region);

    cyveyl::rhi::BarrierBatch b2{};
    tb.srcStage = cyveyl::rhi::PipelineStage::Transfer;
    tb.srcAccess = cyveyl::rhi::AccessFlags::TransferRead;
    tb.dstStage = cyveyl::rhi::PipelineStage::AllCommands;
    tb.dstAccess = cyveyl::rhi::AccessFlags::MemoryWrite;
    tb.oldLayout = cyveyl::rhi::TextureLayout::TransferSrc;
    tb.newLayout = cyveyl::rhi::TextureLayout::General;
    b2.textureBarriers.push_back(tb);
    cmd->pipelineBarrier(b2);

    (void)device.submitAndWait(std::move(cmd));

    std::vector<cyveyl::u8> pixels(static_cast<cyveyl::usize>(bytes));
    CYVEYL_CHECK(device.readBuffer(rb, pixels.data(), pixels.size()).isOk());
    device.destroyBuffer(rb);
    return pixels;
}

double computePsnr(const std::vector<cyveyl::u8>& a, const std::vector<cyveyl::u8>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double mse = 0.0;
    const cyveyl::usize pxCount = a.size() / 4u;
    for (cyveyl::usize i = 0; i < pxCount; ++i) {
        for (int c = 0; c < 3; ++c) {
            const double d =
                static_cast<double>(a[i * 4u + c]) - static_cast<double>(b[i * 4u + c]);
            mse += d * d;
        }
    }
    mse /= static_cast<double>(pxCount * 3u);
    if (mse < 1e-6) return 99.0;
    return 10.0 * cyskalyr::log10((255.0 * 255.0) / mse);
}

double computeStdDev(const std::vector<cyveyl::u8>& img) {
    const cyveyl::usize pxCount = img.size() / 4u;
    double sum = 0.0;
    double sumSq = 0.0;
    for (cyveyl::usize i = 0; i < pxCount; ++i) {
        const double lum = 0.2126 * img[i * 4u + 0u] + 0.7152 * img[i * 4u + 1u] +
                           0.0722 * img[i * 4u + 2u];
        sum += lum;
        sumSq += lum * lum;
    }
    const double mean = sum / std::max<double>(1.0, static_cast<double>(pxCount));
    const double var = std::max(0.0, sumSq / std::max<double>(1.0, static_cast<double>(pxCount)) -
                                         mean * mean);
    return cyskalyr::sqrt(var);
}

#if defined(CYVEYL_HAS_GLTF) && CYVEYL_HAS_GLTF
// Build a valid binary glTF 2.0 (.glb) in memory with 2 node instances of a quad/pyramid mesh.
std::vector<cyveyl::u8> buildSyntheticGlb() {
    // 4 vertices forming a front-facing quad in XY, in glTF's own frame (metres, +Y up, facing +Z):
    // the importer converts it to Cyngine's frame.
    const float positions[4 * 3] = {
        -0.75f, -0.75f, 0.0f,
        +0.75f, -0.75f, 0.0f,
        +0.75f, +0.75f, 0.0f,
        -0.75f, +0.75f, 0.0f,
    };
    const float normals[4 * 3] = {
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const float uvs[4 * 2] = {
        0.0f, 0.0f,
        1.0f, 0.0f,
        1.0f, 1.0f,
        0.0f, 1.0f,
    };
    const cyveyl::u16 indices[6] = {0, 1, 2, 0, 2, 3};

    std::vector<cyveyl::u8> bin;
    auto appendBin = [&](const void* ptr, cyveyl::usize bytes) -> cyveyl::u32 {
        while ((bin.size() & 3u) != 0u) bin.push_back(0u);
        const auto off = static_cast<cyveyl::u32>(bin.size());
        const auto* p = static_cast<const cyveyl::u8*>(ptr);
        bin.insert(bin.end(), p, p + bytes);
        return off;
    };
    const cyveyl::u32 posOff = appendBin(positions, sizeof(positions)); // 48 bytes
    const cyveyl::u32 normOff = appendBin(normals, sizeof(normals));    // 48 bytes
    const cyveyl::u32 uvOff = appendBin(uvs, sizeof(uvs));              // 32 bytes
    const cyveyl::u32 idxOff = appendBin(indices, sizeof(indices));     // 12 bytes
    while ((bin.size() & 3u) != 0u) bin.push_back(0u);

    std::string json =
        "{"
        "\"asset\":{\"version\":\"2.0\"},"
        "\"scene\":0,"
        "\"scenes\":[{\"nodes\":[0,1]}],"
        "\"nodes\":["
        "{\"name\":\"LeftCard\",\"mesh\":0,\"translation\":[-1.1,0.0,0.0]},"
        "{\"name\":\"RightCard\",\"mesh\":0,\"translation\":[1.1,0.0,0.0]}"
        "],"
        "\"meshes\":[{\"name\":\"QuadMesh\",\"primitives\":[{"
        "\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2},\"indices\":3,"
        "\"material\":0}]}],"
        "\"materials\":[{\"name\":\"Card\",\"pbrMetallicRoughness\":{"
        "\"baseColorFactor\":[0.8,0.6,0.4,1.0],\"metallicFactor\":0.5,"
        "\"roughnessFactor\":0.25}}],"
        "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],"
        "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":" + std::to_string(posOff) + ",\"byteLength\":48,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":" + std::to_string(normOff) + ",\"byteLength\":48,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":" + std::to_string(uvOff) + ",\"byteLength\":32,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":" + std::to_string(idxOff) + ",\"byteLength\":12,\"target\":34963}"
        "],"
        "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[-0.75,-0.75,0],\"max\":[0.75,0.75,0]},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},"
        "{\"bufferView\":2,\"componentType\":5126,\"count\":4,\"type\":\"VEC2\"},"
        "{\"bufferView\":3,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"}"
        "]}";
    while ((json.size() & 3u) != 0u) json.push_back(' ');

    const cyveyl::u32 totalLen =
        12u + 8u + static_cast<cyveyl::u32>(json.size()) + 8u + static_cast<cyveyl::u32>(bin.size());
    std::vector<cyveyl::u8> glb;
    glb.reserve(totalLen);
    auto writeU32 = [&](cyveyl::u32 v) {
        glb.push_back(static_cast<cyveyl::u8>(v & 0xFFu));
        glb.push_back(static_cast<cyveyl::u8>((v >> 8u) & 0xFFu));
        glb.push_back(static_cast<cyveyl::u8>((v >> 16u) & 0xFFu));
        glb.push_back(static_cast<cyveyl::u8>((v >> 24u) & 0xFFu));
    };

    // GLB header
    writeU32(0x46546C67u); // "glTF"
    writeU32(2u);          // version 2
    writeU32(totalLen);
    // JSON chunk
    writeU32(static_cast<cyveyl::u32>(json.size()));
    writeU32(0x4E4F534Au); // "JSON"
    glb.insert(glb.end(), json.begin(), json.end());
    // BIN chunk
    writeU32(static_cast<cyveyl::u32>(bin.size()));
    writeU32(0x004E4942u); // "BIN\0"
    glb.insert(glb.end(), bin.begin(), bin.end());
    return glb;
}
#endif

// Makes "0,5" the decimal notation of the C and C++ global locales (a host that called
// setlocale(LC_ALL, "") on a French or German system). False when no such locale is installed.
bool setCommaDecimalLocale() {
    for (const char* name : {"fr-FR", "fr_FR.UTF-8", "de-DE", "de_DE.UTF-8", "French_France.1252"}) {
        try {
            const std::locale loc(name);
            if (std::use_facet<std::numpunct<char>>(loc).decimal_point() == ',') {
                std::locale::global(loc); // named locale: sets the C locale as well
                return true;
            }
        } catch (const std::runtime_error&) {
        }
    }
    return false;
}

void restoreClassicLocale() {
    std::locale::global(std::locale::classic());
}

} // namespace

int main() {
    using namespace cyveyl;

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylTexturedPbrPickingRegression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) return 1;
    auto device = devRes.takeValue();

    // =========================================================================
    // PART A: Native KTX2 v2.0 (RGBA8 + BC7 + BC5) & Strict-Budget LRU Mip Streaming
    // =========================================================================
    {
        scene::TextureManager texMgr(*device);
        scene::MipStreamingConfig cfg{};
        cfg.budgetBytes = 320ull * 1024ull; // Tight 320 KiB budget (smaller than 1 full 256x256 mip chain!)
        cfg.maxUpdatesPerFrame = 8u;
        cfg.pinnedTailMaxExtent = 32u;
        CYVEYL_CHECK(texMgr.initialize(cfg).isOk());
        CYVEYL_CHECK(texMgr.defaultPbrSamplerIndex() != kInvalidBindlessIndex);

        // 1. KTX2 RGBA8_SRGB round-trip
        scene::Ktx2ImageData srcRgba{};
        srcRgba.format = rhi::Format::RGBA8_SRGB;
        srcRgba.width = 64u;
        srcRgba.height = 64u;
        srcRgba.mipLevels = 7u;
        for (u32 m = 0u; m < srcRgba.mipLevels; ++m) {
            const u32 mw = std::max(1u, 64u >> m);
            const u32 mh = std::max(1u, 64u >> m);
            std::vector<u8> data(static_cast<usize>(mw) * mh * 4u);
            for (u32 y = 0u; y < mh; ++y) {
                for (u32 x = 0u; x < mw; ++x) {
                    const usize off = (static_cast<usize>(y) * mw + x) * 4u;
                    data[off + 0u] = static_cast<u8>((x * 4u + m * 23u) & 0xFFu);
                    data[off + 1u] = static_cast<u8>((y * 4u + m * 17u) & 0xFFu);
                    data[off + 2u] = static_cast<u8>(128u + m * 15u);
                    data[off + 3u] = 255u;
                }
            }
            srcRgba.mips.push_back(std::move(data));
        }

        auto encoded = scene::TextureManager::writeKtx2ToMemory(srcRgba);
        CYVEYL_CHECK(encoded.hasValue());
        if (encoded) {
            auto parsed = scene::TextureManager::parseKtx2(encoded.value());
            CYVEYL_CHECK(parsed.hasValue());
            if (parsed) {
                CYVEYL_CHECK(parsed.value().format == rhi::Format::RGBA8_SRGB);
                CYVEYL_CHECK(parsed.value().width == 64u && parsed.value().height == 64u);
                CYVEYL_CHECK(parsed.value().mipLevels == 7u);
                CYVEYL_CHECK(parsed.value().mips[0] == srcRgba.mips[0]);
                CYVEYL_CHECK(parsed.value().mips[6] == srcRgba.mips[6]);
            }
            auto loadedTex = texMgr.loadKtx2FromMemory(encoded.value(), false, "Ktx2Rgba8Test");
            CYVEYL_CHECK(loadedTex.hasValue());
            if (loadedTex) {
                CYVEYL_CHECK(texMgr.bindlessIndex(loadedTex.value()) != kInvalidBindlessIndex);
            }
        }

        // 2. Compressed BC7_UNORM & BC5_UNORM KTX2 round-trip + GPU upload when supported
        if (device->capabilities().hasTextureCompressionBc) {
            for (rhi::Format fmt : {rhi::Format::BC7_UNORM, rhi::Format::BC5_UNORM}) {
                scene::Ktx2ImageData bcImg{};
                bcImg.format = fmt;
                bcImg.width = 64u;
                bcImg.height = 64u;
                bcImg.mipLevels = 5u; // 64, 32, 16, 8, 4
                for (u32 m = 0u; m < bcImg.mipLevels; ++m) {
                    // Per-mip extent (the 4th parameter is the DEPTH, not the mip index)
                    const u64 sz = rhi::computeTextureMipBytes(fmt, std::max(1u, bcImg.width >> m),
                                                               std::max(1u, bcImg.height >> m));
                    std::vector<u8> blocks(static_cast<usize>(sz), static_cast<u8>(0x55u + m));
                    bcImg.mips.push_back(std::move(blocks));
                }
                auto bcEncoded = scene::TextureManager::writeKtx2ToMemory(bcImg);
                CYVEYL_CHECK(bcEncoded.hasValue());
                if (bcEncoded) {
                    auto bcParsed = scene::TextureManager::parseKtx2(bcEncoded.value());
                    CYVEYL_CHECK(bcParsed.hasValue() && bcParsed.value().format == fmt);
                    auto bcHandle = texMgr.loadKtx2FromMemory(bcEncoded.value(), false, "Ktx2BcTest");
                    CYVEYL_CHECK(bcHandle.hasValue());
                    if (bcHandle) {
                        CYVEYL_CHECK(texMgr.bindlessIndex(bcHandle.value()) != kInvalidBindlessIndex);
                    }
                }
            }
        }

        // 3. Strict VRAM-budgeted LRU Mip Streaming (4 x 256x256 streamable textures > 320 KiB budget)
        std::vector<scene::TextureAssetHandle> streamTex;
        for (u32 i = 0u; i < 4u; ++i) {
            auto h = texMgr.createCheckerboardAlbedo(256u, 8u, {220, 220, 220, 255},
                                                     {static_cast<u8>(40 + i * 40), 80, 160, 255},
                                                     true);
            CYVEYL_CHECK(h.hasValue());
            if (h) streamTex.push_back(h.value());
        }
        // Textures start at their pinned tails. Four mip-1 requests (~341 KiB) exceed
        // the budget, while each individual request fits and can exercise LRU eviction.
        for (u32 i = 0u; i < 4u; ++i) {
            texMgr.requestTargetTopMip(streamTex[i], 1u, 10ull + i);
        }
        auto upd1 = texMgr.updateMipStreaming(20ull);
        CYVEYL_CHECK(upd1.hasValue());
        auto st1 = texMgr.streamingStats();
        CYVEYL_CHECK(st1.residentBytes <= st1.budgetBytes);
        // The four requests are recent: none loses its mips for another one (the first promoted
        // was evicted by the last in the very same update). The request that does not fit gets
        // the finest mip that does.
        CYVEYL_CHECK(st1.totalPromotions == 4u);
        CYVEYL_CHECK(st1.totalEvictions == 0u);
        u32 atMip1 = 0u;
        u32 atMip2 = 0u;
        for (auto h : streamTex) {
            atMip1 += texMgr.currentTopMip(h) == 1u ? 1u : 0u;
            atMip2 += texMgr.currentTopMip(h) == 2u ? 1u : 0u;
        }
        CYVEYL_CHECK(atMip1 == 3u && atMip2 == 1u);
        // Every texture stays bindless-valid with its coarse tail pinned
        for (auto h : streamTex) {
            CYVEYL_CHECK(texMgr.bindlessIndex(h) != kInvalidBindlessIndex);
            CYVEYL_CHECK(texMgr.residentBytes(h) > 0ull);
        }
        // Now promote texture 0 to mip 1 (newer frame -> evicts older textures and promotes 0!)
        texMgr.requestTargetTopMip(streamTex[0], 1u, 100ull);
        auto upd2 = texMgr.updateMipStreaming(100ull);
        CYVEYL_CHECK(upd2.hasValue());
        auto st2 = texMgr.streamingStats();
        CYVEYL_CHECK(st2.residentBytes <= st2.budgetBytes);
        CYVEYL_CHECK(st2.totalPromotions > 0u);
        // The other three were last requested 80 frames ago: one of them makes room.
        CYVEYL_CHECK(st2.totalEvictions == 1u);
        CYVEYL_CHECK(texMgr.currentTopMip(streamTex[0]) == 1u);

        std::printf("[TexturedPbrAndPicking] KTX2 + BC7/BC5 + LRU Mip Streaming: resident=%llu/%llu B, "
                    "evictions=%u, promotions=%u\n",
                    static_cast<unsigned long long>(st2.residentBytes),
                    static_cast<unsigned long long>(st2.budgetBytes), st2.totalEvictions,
                    st2.totalPromotions);

        // 4. Two textures in use every frame that do not fit together at full resolution: they
        //    must not evict each other frame after frame.
        {
            scene::TextureManager pingPong(*device);
            scene::MipStreamingConfig ppCfg{};
            ppCfg.budgetBytes = 400ull * 1024ull; // one full 256x256 chain (341 KiB) + a part
            ppCfg.maxUpdatesPerFrame = 8u;
            ppCfg.pinnedTailMaxExtent = 32u;
            CYVEYL_CHECK(pingPong.initialize(ppCfg).isOk());
            auto texA = pingPong.createCheckerboardAlbedo(256u, 8u).takeValue();
            auto texB = pingPong.createCheckerboardAlbedo(256u, 8u).takeValue();
            u32 updatesAfterFirstFrame = 0u;
            for (u64 frame = 1ull; frame <= 40ull; ++frame) {
                pingPong.requestTargetTopMip(texA, 0u, frame);
                pingPong.requestTargetTopMip(texB, 0u, frame);
                auto upd = pingPong.updateMipStreaming(frame);
                CYVEYL_CHECK(upd.hasValue());
                if (frame > 1ull && upd.hasValue()) {
                    updatesAfterFirstFrame += upd.value();
                }
            }
            const auto ppStats = pingPong.streamingStats();
            const u32 topA = pingPong.currentTopMip(texA);
            const u32 topB = pingPong.currentTopMip(texB);
            std::printf("[TexturedPbrAndPicking] Mip streaming over budget: topMips=%u/%u, "
                        "evictions=%u, promotions=%u, updates after frame 1=%u\n",
                        topA, topB, ppStats.totalEvictions, ppStats.totalPromotions,
                        updatesAfterFirstFrame);
            CYVEYL_CHECK(ppStats.totalEvictions == 0u);
            CYVEYL_CHECK(ppStats.totalPromotions == 2u);
            CYVEYL_CHECK(updatesAfterFirstFrame == 0u);
            CYVEYL_CHECK(ppStats.residentBytes <= ppStats.budgetBytes);
            CYVEYL_CHECK(std::min(topA, topB) == 0u && std::max(topA, topB) == 2u);
            pingPong.shutdown();
        }

        // 5. GPU feedback: a finer mip at once, a coarser one only when the feedback keeps
        //    asking for it (hysteresis); an explicit request stays immediate.
        {
            scene::TextureManager fbMgr(*device);
            CYVEYL_CHECK(fbMgr.initialize().isOk());
            auto tex = fbMgr.createCheckerboardAlbedo(256u, 8u).takeValue();
            const u32 slot = fbMgr.bindlessIndex(tex);
            std::vector<u32> feedback(static_cast<usize>(slot) + 1u, 0xFFFFFFFFu);
            auto feed = [&](u32 mip, u64 frame) {
                feedback[slot] = mip;
                CYVEYL_CHECK(fbMgr.applyGpuMipFeedback(feedback, frame) == 1u);
                CYVEYL_CHECK(fbMgr.updateMipStreaming(frame).hasValue());
                return fbMgr.currentTopMip(tex);
            };
            CYVEYL_CHECK(feed(0u, 1ull) == 0u);
            for (u64 frame = 2ull; frame <= 5ull; ++frame) {
                CYVEYL_CHECK(feed(2u, frame) == 0u); // a few coarser frames: nothing dropped
            }
            CYVEYL_CHECK(feed(0u, 6ull) == 0u);
            for (u64 frame = 7ull; frame <= 14ull; ++frame) {
                CYVEYL_CHECK(feed(frame == 9ull ? 1u : 2u, frame) == 0u);
            }
            // 8 frames of coarser feedback: down to the finest mip asked for meanwhile
            CYVEYL_CHECK(feed(2u, 15ull) == 1u);
            CYVEYL_CHECK(fbMgr.streamingStats().totalEvictions == 1u);
            fbMgr.requestTargetTopMip(tex, 3u, 16ull);
            CYVEYL_CHECK(fbMgr.updateMipStreaming(16ull).hasValue());
            CYVEYL_CHECK(fbMgr.currentTopMip(tex) == 3u);
            // A feedback buffer that does not reach the slot reports nothing for the texture.
            CYVEYL_CHECK(fbMgr.applyGpuMipFeedback(std::span<const u32>(feedback.data(), slot),
                                                   17ull) == 0u);
            fbMgr.shutdown();
        }

        // 6. Parsers: Radiance HDR sized by its data, .cube read whatever the host's locale
        {
            const std::string hugeHeader = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 8192 +X 16384\n";
            std::vector<u8> truncatedHdr(hugeHeader.begin(), hugeHeader.end());
            truncatedHdr.resize(truncatedHdr.size() + 64u, 0u);
            CYVEYL_CHECK(!scene::TextureManager::parseRadianceHdr(truncatedHdr).hasValue());

            scene::HdrImageData hdrImg{};
            hdrImg.width = 5u;
            hdrImg.height = 3u;
            for (u32 i = 0u; i < hdrImg.width * hdrImg.height; ++i) {
                hdrImg.rgba32f.insert(hdrImg.rgba32f.end(),
                                      {0.25f + static_cast<f32>(i), 1.5f,
                                       0.125f * static_cast<f32>(i + 1u), 1.0f});
            }
            const std::string cubeText =
                "TITLE \"Locale\"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n"
                "0.0 0.0 0.0\n1.0 0.0 0.0\n0.0 1.0 0.0\n1.0 1.0 0.0\n"
                "0.0 0.0 1.0\n1.0 0.0 1.0\n0.0 1.0 1.0\n0.5 0.25 0.75\n";
            const std::span<const u8> cubeBytes(reinterpret_cast<const u8*>(cubeText.data()),
                                                cubeText.size());

            const bool commaLocale = setCommaDecimalLocale();
            auto hdrBytes = scene::TextureManager::writeRadianceHdrToMemory(hdrImg);
            auto hdrBack = hdrBytes.hasValue()
                               ? scene::TextureManager::parseRadianceHdr(hdrBytes.value())
                               : Result<scene::HdrImageData>::error(StatusCode::InvalidArgument);
            u32 lutSize = 0u;
            auto lut = texMgr.loadCubeLutFromMemory(cubeBytes, lutSize, "LocaleLut");
            restoreClassicLocale();

            CYVEYL_CHECK(hdrBack.hasValue());
            if (hdrBack) {
                CYVEYL_CHECK(hdrBack.value().width == 5u && hdrBack.value().height == 3u);
                f32 maxRelErr = 0.0f;
                for (usize i = 0u; i < hdrImg.rgba32f.size(); ++i) {
                    if ((i & 3u) != 3u) {
                        maxRelErr = std::max(maxRelErr, std::abs(hdrBack.value().rgba32f[i] -
                                                                 hdrImg.rgba32f[i]) /
                                                            std::max(hdrImg.rgba32f[i], 1.0f));
                    }
                }
                CYVEYL_CHECK(maxRelErr < 0.05f); // RGBE: 8-bit mantissas shared by the channels
            }
            CYVEYL_CHECK(lut.hasValue() && lutSize == 2u);
            if (!commaLocale) {
                std::printf("[TexturedPbrAndPicking] no comma-decimal locale installed: the "
                            "locale-independence of the parsers was not exercised\n");
            }
        }
        texMgr.shutdown();
    }

    // =========================================================================
    // Initialize ShaderSystem & Renderer for Parts B, C, D
    // =========================================================================
    shader::ShaderSystem shaderSys(device.get());
    const std::filesystem::path srcRoot(CYVEYL_SOURCE_DIR);
    const std::filesystem::path spvRoot(CYVEYL_SHADER_BINARY_DIR);
    shaderSys.addDefaultIncludeDir(srcRoot / "shaders");
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHADERS_DIR));
    shaderSys.addDefaultIncludeDir(std::filesystem::path(CYPRISME_SHARED_HEADERS_DIR));

    renderer::Renderer renderer;
    CYVEYL_CHECK(renderer.initialize(*device, shaderSys, {srcRoot / "shaders", spvRoot, 512u}).isOk());

    constexpr u32 kW = 160u;
    constexpr u32 kH = 120u;
    rhi::TextureDesc outDesc{};
    outDesc.extent = {kW, kH, 1u};
    outDesc.format = rhi::Format::RGBA8_UNORM;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    auto outTex = device->createTexture(outDesc).takeValue();

    renderer::RenderTargetDesc rt{};
    rt.colorTarget = outTex;
    rt.extent = {kW, kH};
    rt.format = rhi::Format::RGBA8_UNORM;
    rt.finalLayout = rhi::TextureLayout::General;

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = true;
    cookCfg.buildRtMetadata = true;
    auto sphereAsset = cyprisme::cookMesh(makeSphere(75.0f, 20, 32), cookCfg).takeValue().asset;
    auto cutoutAsset =
        cyprisme::cookMesh(makeQuadYZ(85.0f, 85.0f, cyprisme::SurfaceFlags::AlphaMasked), cookCfg)
            .takeValue()
            .asset;
    auto wallAsset =
        cyprisme::cookMesh(makeQuadYZ(220.0f, 220.0f, cyprisme::SurfaceFlags::DefaultOpaque), cookCfg)
            .takeValue()
            .asset;

    // =========================================================================
    // PART B: Textured OpenPBR across all 4 Render Modes + Alpha-Mask Cutout
    // =========================================================================
    {
        scene::TextureManager texMgr(*device);
        CYVEYL_CHECK(texMgr.initialize().isOk());
        const u32 samp = texMgr.defaultPbrSamplerIndex();
        auto checkerTex =
            texMgr.createCheckerboardAlbedo(128u, 6u, {245, 240, 230, 255}, {20, 45, 195, 255})
                .takeValue();
        auto normalTex = texMgr.createProceduralNormalMap(128u, 2.5f).takeValue();
        auto ormTex = texMgr.createProceduralOrmMap(128u, 0.3f, 0.0f).takeValue();
        auto cutoutTex = texMgr.createAlphaCutoutMask(128u, {45, 185, 55}).takeValue();

        scene::GpuScene texScene(*device);
        auto mSphere = texScene.uploadAsset(sphereAsset, "TexSphere").takeValue();
        auto mCutout = texScene.uploadAsset(cutoutAsset, "AlphaCutoutCard").takeValue();
        auto mWall = texScene.uploadAsset(wallAsset, "BackWall").takeValue();

        const u32 matWall = texScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.85f, 0.12f, 0.10f).roughness(0.7f).build());
        const u32 matTexturedSphere = texScene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(1.0f, 1.0f, 1.0f)
                .roughness(1.0f)
                .albedoTexture(texMgr.bindlessIndex(checkerTex), samp)
                .normalTexture(texMgr.bindlessIndex(normalTex), 1.5f, samp)
                .ormTexture(texMgr.bindlessIndex(ormTex), samp)
                .build());
        const u32 matCutout = texScene.addMaterial(
            scene::MaterialBuilder{}
                .baseColor(1.0f, 1.0f, 1.0f)
                .roughness(0.5f)
                .flags(cyprisme::SurfaceFlags::AlphaMasked)
                .alphaCutoff(0.5f)
                .albedoTexture(texMgr.bindlessIndex(cutoutTex), samp)
                .build());

        (void)texScene.addInstance({mWall, {160.0, 0.0, 0.0}, {}, {1, 1, 1}, matWall});
        (void)texScene.addInstance({mSphere, {0.0, -105.0, 0.0}, {}, {1, 1, 1}, matTexturedSphere});
        (void)texScene.addInstance({mCutout, {-20.0, 105.0, 0.0}, {}, {1, 1, 1}, matCutout});

        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.80f, 0.35f, 0.65f};
        sun.color = {1.0f, 0.98f, 0.95f};
        sun.intensity = 3.2f;
        texScene.addLight(sun);

        scene::Camera cam;
        cam.setPerspective(0.95f, kW, kH, 10.0f);
        cam.lookAt({-380.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

        renderer::RenderSettings rs{};
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableBloom = false;
        rs.enableGtao = false;
        rs.enableShadows = false;
        rs.mode = renderer::RenderMode::RasterPure;

        CYVEYL_CHECK(renderer.renderFrame(texScene, cam, rt, rs).isOk());
        const auto imgRasterTex = readbackRgba8(*device, outTex, {kW, kH});
        CYVEYL_CHECK(computeStdDev(imgRasterTex) > 12.0);

        // Compare against untextured sphere to prove textures visibly modulate shading
        texScene.updateMaterial(
            matTexturedSphere,
            scene::MaterialBuilder{}.baseColor(0.5f, 0.5f, 0.5f).roughness(0.5f).build());
        CYVEYL_CHECK(renderer.renderFrame(texScene, cam, rt, rs).isOk());
        const auto imgRasterUntex = readbackRgba8(*device, outTex, {kW, kH});
        // The sphere is in the left half. Exclude the unchanged right-hand cutout
        // and background so they do not dilute the material-change measurement.
        auto sphereRegion = [&](const std::vector<u8>& image) {
            std::vector<u8> region;
            region.reserve(static_cast<usize>(kW / 2u) * kH * 4u);
            for (u32 y = 0u; y < kH; ++y) {
                const auto first = image.begin() + static_cast<usize>(y) * kW * 4u;
                region.insert(region.end(), first, first + (kW / 2u) * 4u);
            }
            return region;
        };
        const double texVsUntexPsnr = computePsnr(sphereRegion(imgRasterTex),
                                                 sphereRegion(imgRasterUntex));
        CYVEYL_CHECK(texVsUntexPsnr < 26.0);

        // Restore textured sphere & render across Hybrid, PathTraceRealtime, and PathTraceOffline
        texScene.updateMaterial(
            matTexturedSphere,
            scene::MaterialBuilder{}
                .baseColor(1.0f, 1.0f, 1.0f)
                .roughness(1.0f)
                .albedoTexture(texMgr.bindlessIndex(checkerTex), samp)
                .normalTexture(texMgr.bindlessIndex(normalTex), 1.5f, samp)
                .ormTexture(texMgr.bindlessIndex(ormTex), samp)
                .build());

        if (device->capabilities().hasRayQuery) {
            renderer.resetTemporalHistory();
            rs.mode = renderer::RenderMode::Hybrid;
            CYVEYL_CHECK(renderer.renderFrame(texScene, cam, rt, rs).isOk());
            const auto imgHybrid = readbackRgba8(*device, outTex, {kW, kH});
            CYVEYL_CHECK(computeStdDev(imgHybrid) > 12.0);

            renderer.resetTemporalHistory();
            rs.mode = renderer::RenderMode::PathTraceRealtime;
            for (u32 f = 0u; f < 4u; ++f) {
                CYVEYL_CHECK(renderer.renderFrame(texScene, cam, rt, rs).isOk());
            }
            const auto imgRtPt = readbackRgba8(*device, outTex, {kW, kH});
            CYVEYL_CHECK(computeStdDev(imgRtPt) > 12.0);

            renderer.resetTemporalHistory();
            rs.mode = renderer::RenderMode::PathTraceOffline;
            for (u32 s = 0u; s < 12u; ++s) {
                rs.resetAccumulation = (s == 0u);
                CYVEYL_CHECK(renderer.renderFrame(texScene, cam, rt, rs).isOk());
            }
            const auto imgOffline = readbackRgba8(*device, outTex, {kW, kH});
            CYVEYL_CHECK(computeStdDev(imgOffline) > 12.0);

            const double hybridVsOffline = computePsnr(imgHybrid, imgOffline);
            const double rtPtVsOffline = computePsnr(imgRtPt, imgOffline);
            std::printf("[TexturedPbrAndPicking] Textured OpenPBR: texVsUntex=%.2f dB, "
                        "HybridVsOffline=%.2f dB, RT-PTvsOffline=%.2f dB\n",
                        texVsUntexPsnr, hybridVsOffline, rtPtVsOffline);
            CYVEYL_CHECK(hybridVsOffline > 15.0);
            CYVEYL_CHECK(rtPtVsOffline > 14.0);
        }

        texMgr.shutdown();
        texScene.clear();
    }

    // =========================================================================
    // PART B2: GPU mip feedback of a texture whose bindless slot is beyond the first 2048
    // =========================================================================
    {
        // Take the free slots below 2100: the texture created next lands above them.
        std::vector<u32> fillerSlots;
        bool reachedHighSlots = false;
        if (device->bindlessHeap().stats().capacitySampledTextures >= 4096u) {
            while (fillerSlots.size() < 4000u && !reachedHighSlots) {
                auto slotRes = device->reserveSampledTextureSlot();
                if (!slotRes) {
                    break;
                }
                fillerSlots.push_back(slotRes.value());
                reachedHighSlots = slotRes.value() >= 2100u;
            }
        }
        scene::TextureManager texMgr(*device);
        CYVEYL_CHECK(texMgr.initialize().isOk());
        auto farTex = texMgr.createCheckerboardAlbedo(256u, 8u).takeValue();
        const u32 farSlot = texMgr.bindlessIndex(farTex);
        const u32 initialTopMip = texMgr.currentTopMip(farTex);
        if (reachedHighSlots && farSlot >= 2048u && farSlot != kInvalidBindlessIndex) {
            scene::GpuScene fbScene(*device);
            auto mSphere = fbScene.uploadAsset(sphereAsset, "FeedbackSphere").takeValue();
            const u32 mat = fbScene.addMaterial(
                scene::MaterialBuilder{}
                    .baseColor(1.0f, 1.0f, 1.0f)
                    .roughness(0.8f)
                    .albedoTexture(farSlot, texMgr.defaultPbrSamplerIndex())
                    .build());
            (void)fbScene.addInstance({mSphere, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, mat});
            scene::LightDesc sun{};
            sun.type = scene::LightType::Directional;
            sun.direction = {-0.80f, 0.35f, 0.65f};
            sun.intensity = 3.2f;
            fbScene.addLight(sun);

            scene::Camera cam;
            cam.setPerspective(0.95f, kW, kH, 10.0f);
            cam.lookAt({-240.0, 0.0, 0.0}, {0.0, 0.0, 0.0}); // 1.65 m from the surface: mip 0

            renderer::RenderSettings rs{};
            rs.mode = renderer::RenderMode::RasterPure;
            rs.enableTaa = false;
            rs.enableAutoExposure = false;
            rs.enableBloom = false;
            rs.enableGtao = false;
            rs.enableShadows = false;
            rs.enableTextureMipFeedback = true;
            renderer.resetTemporalHistory();
            for (u32 f = 0u; f < 3u; ++f) {
                CYVEYL_CHECK(renderer.renderFrame(fbScene, cam, rt, rs).isOk());
            }
            const auto fbSlots = renderer.readTextureMipFeedback();
            CYVEYL_CHECK(fbSlots.size() > farSlot);
            const u32 touched = texMgr.applyGpuMipFeedback(fbSlots, 1ull);
            CYVEYL_CHECK(touched == 1u);
            CYVEYL_CHECK(texMgr.updateMipStreaming(1ull).hasValue());
            const u32 promotedTopMip = texMgr.currentTopMip(farTex);
            std::printf("[TexturedPbrAndPicking] Mip feedback at bindless slot %u: touched=%u, "
                        "topMip %u->%u\n",
                        farSlot, touched, initialTopMip, promotedTopMip);
            CYVEYL_CHECK(promotedTopMip < initialTopMip);
            CYVEYL_CHECK(renderer.renderFrame(fbScene, cam, rt, rs).isOk());
            fbScene.clear();
        } else {
            std::printf("[TexturedPbrAndPicking] Mip feedback beyond slot 2048 not exercised "
                        "(texture slot %u)\n",
                        farSlot);
        }
        texMgr.shutdown();
        for (const u32 slot : fillerSlots) {
            device->releaseSampledTextureSlot(slot);
        }
    }

    // =========================================================================
    // PART C: GPU VisibilityBuffer Pixel Picking Accuracy (Left Sphere, Right Sphere, Sky)
    // =========================================================================
    {
        scene::GpuScene pickScene(*device);
        auto mSphere = pickScene.uploadAsset(sphereAsset, "PickSphere").takeValue();
        const u32 matA = pickScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.9f, 0.2f, 0.2f).roughness(0.4f).build());
        const u32 matB = pickScene.addMaterial(
            scene::MaterialBuilder{}.baseColor(0.2f, 0.8f, 0.3f).roughness(0.4f).build());

        (void)pickScene.addInstance({mSphere, {0.0, -135.0, 0.0}, {}, {1, 1, 1}, matA}); // inst 0
        (void)pickScene.addInstance({mSphere, {0.0, +135.0, 0.0}, {}, {1, 1, 1}, matB}); // inst 1

        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 10.0f);
        cam.lookAt({-450.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

        renderer::RenderSettings rs{};
        rs.mode = renderer::RenderMode::RasterPure;
        rs.enableTaa = false;
        rs.enableAutoExposure = false;
        rs.enableBloom = false;
        rs.enablePick = true;

        // Compute exact screen-space pixel of sphere front poles (-75, -135, 0) and (-75, +135, 0)
        // With fovY = 60 deg (tan(30)=0.57735), aspect = 160/120 = 4/3, depth = 450 - 75 = 375:
        // halfH = 375 * 0.57735 = 216.5, halfW = 216.5 * 4/3 = 288.7 -> y=135 -> ndcX = 0.4676
        const u32 pxLeft = static_cast<u32>((0.5 - 0.4676 * 0.5) * kW);
        const u32 pxRight = static_cast<u32>((0.5 + 0.4676 * 0.5) * kW);
        const u32 pyMid = kH / 2u;

        // 1. Pick Left Sphere (inst 0, matA)
        rs.pickPixelX = pxLeft;
        rs.pickPixelY = pyMid;
        CYVEYL_CHECK(renderer.renderFrame(pickScene, cam, rt, rs).isOk());
        const auto pkLeft = renderer.lastPickResult();
        CYVEYL_CHECK(pkLeft.hit);
        CYVEYL_CHECK(pkLeft.instanceIndex == 0u);
        CYVEYL_CHECK(pkLeft.materialIndex == matA);
        const double errLeft = cyskalyr::sqrt((pkLeft.worldPos.x - (-75.0)) * (pkLeft.worldPos.x - (-75.0)) +
                                         (pkLeft.worldPos.y - (-135.0)) * (pkLeft.worldPos.y - (-135.0)) +
                                         pkLeft.worldPos.z * pkLeft.worldPos.z);
        CYVEYL_CHECK(errLeft < 12.0);

        // 2. Pick Right Sphere (inst 1, matB)
        rs.pickPixelX = pxRight;
        rs.pickPixelY = pyMid;
        CYVEYL_CHECK(renderer.renderFrame(pickScene, cam, rt, rs).isOk());
        const auto pkRight = renderer.lastPickResult();
        CYVEYL_CHECK(pkRight.hit);
        CYVEYL_CHECK(pkRight.instanceIndex == 1u);
        CYVEYL_CHECK(pkRight.materialIndex == matB);
        const double errRight = cyskalyr::sqrt((pkRight.worldPos.x - (-75.0)) * (pkRight.worldPos.x - (-75.0)) +
                                          (pkRight.worldPos.y - 135.0) * (pkRight.worldPos.y - 135.0) +
                                          pkRight.worldPos.z * pkRight.worldPos.z);
        CYVEYL_CHECK(errRight < 12.0);

        // 3. Pick Sky corner (2, 2) -> must miss cleanly
        rs.pickPixelX = 2u;
        rs.pickPixelY = 2u;
        CYVEYL_CHECK(renderer.renderFrame(pickScene, cam, rt, rs).isOk());
        const auto pkSky = renderer.lastPickResult();
        CYVEYL_CHECK(!pkSky.hit);
        CYVEYL_CHECK(pkSky.instanceIndex == 0xFFFFFFFFu);

        std::printf("[TexturedPbrAndPicking] GPU Picking: Left(inst=%u, err=%.4f cm), "
                    "Right(inst=%u, err=%.4f cm), Sky(hit=%d)\n",
                    pkLeft.instanceIndex, errLeft, pkRight.instanceIndex, errRight,
                    static_cast<int>(pkSky.hit));
        pickScene.clear();
    }

    // =========================================================================
    // PART D: glTF 2.0 (.glb) Loading via Cyveyl::Gltf (Cyprisme::Gltf)
    // =========================================================================
#if defined(CYVEYL_HAS_GLTF) && CYVEYL_HAS_GLTF
    {
        const auto glbBytes = buildSyntheticGlb();
        scene::GpuScene gltfScene(*device);
        scene::GltfLoadOptions opts{};
        opts.mergeMeshes = false;
        auto loadRes = scene::GltfSceneLoader::loadFromMemory(glbBytes, gltfScene, opts);
        CYVEYL_CHECK(loadRes.hasValue());
        if (loadRes) {
            const auto& loaded = loadRes.value();
            CYVEYL_CHECK(loaded.meshes.size() == 2u);
            CYVEYL_CHECK(loaded.instances.size() == 2u);
            CYVEYL_CHECK(loaded.totalTriangles == 4u);
            CYVEYL_CHECK(loaded.totalMeshlets >= 2u);
            // Metallic-roughness factors of the glTF material (GpuMaterial::baseParams.xy)
            CYVEYL_CHECK(loaded.materials.size() == 1u);
            if (loaded.materials.size() == 1u) {
                const auto& mat = gltfScene.materials()[loaded.materials[0]];
                CYVEYL_CHECK(std::abs(mat.baseParams.x - 0.5f) < 1e-4f);
                CYVEYL_CHECK(std::abs(mat.baseParams.y - 0.25f) < 1e-4f);
            }

            // Cyprisme imports glTF into Cyngine's frame (glTF (x, y, z) m -> (z, -x, y) cm): the
            // cards face +X, LeftCard (glTF x = -1.1 m) lands at y = +110 cm and RightCard at
            // y = -110 cm. Sun and camera are placed in front of the cards (on +X).
            scene::LightDesc sun{};
            sun.type = scene::LightType::Directional;
            sun.direction = {0.9f, -0.2f, 0.4f};
            sun.intensity = 3.0f;
            gltfScene.addLight(sun);

            // Looking down -X, the screen's left is +Y: pixel kW / 3 hits LeftCard.
            scene::Camera cam;
            cam.setPerspective(1.04719755f, kW, kH, 10.0f);
            cam.lookAt({400.0, 0.0, 0.0}, loaded.boundsCenter);

            renderer::RenderSettings rs{};
            rs.mode = renderer::RenderMode::RasterPure;
            rs.enableTaa = false;
            rs.enableAutoExposure = false;
            rs.enableBloom = false;
            rs.enablePick = true;
            rs.pickPixelX = kW / 3u;
            rs.pickPixelY = kH / 2u;

            CYVEYL_CHECK(renderer.renderFrame(gltfScene, cam, rt, rs).isOk());
            const auto gltfImg = readbackRgba8(*device, outTex, {kW, kH});
            CYVEYL_CHECK(computeStdDev(gltfImg) > 5.0);
            CYVEYL_CHECK(renderer.lastPickResult().hit);
            std::printf("[TexturedPbrAndPicking] Cyveyl::Gltf GLB load & render: %zu instances, "
                        "boundsRadius=%.2f cm, pickHit=%d (inst=%u)\n",
                        loaded.instances.size(), loaded.boundsRadius,
                        static_cast<int>(renderer.lastPickResult().hit),
                        renderer.lastPickResult().instanceIndex);
        }
        gltfScene.clear();

        // The material factors do not depend on the host's locale ("0.25" read as 0 or refused
        // under a comma-decimal one).
        if (setCommaDecimalLocale()) {
            scene::GpuScene localeScene(*device);
            auto localeRes = scene::GltfSceneLoader::loadFromMemory(glbBytes, localeScene, opts);
            restoreClassicLocale();
            CYVEYL_CHECK(localeRes.hasValue());
            if (localeRes) {
                CYVEYL_CHECK(localeRes.value().materials.size() == 1u);
                if (localeRes.value().materials.size() == 1u) {
                    const auto& mat = localeScene.materials()[localeRes.value().materials[0]];
                    CYVEYL_CHECK(std::abs(mat.baseParams.x - 0.5f) < 1e-4f);
                    CYVEYL_CHECK(std::abs(mat.baseParams.y - 0.25f) < 1e-4f);
                }
            }
            localeScene.clear();
        }
    }
#endif

    device->destroyTexture(outTex);
    renderer.shutdown();
    shaderSys.clear();
    (void)device->waitIdle();

    CYVEYL_CHECK(device->validationErrorCount() == 0ull);
    CYVEYL_CHECK(device->validationWarningCount() == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl Textured PBR & Picking Regression FAILED (%d failures, "
                             "valErrors=%llu, valWarnings=%llu)\n",
                     gFailures, static_cast<unsigned long long>(device->validationErrorCount()),
                     static_cast<unsigned long long>(device->validationWarningCount()));
        return 1;
    }
    std::printf("Cyveyl Textured PBR & Picking Regression PASSED (0 validation errors, 0 warnings)\n");
    return 0;
}
