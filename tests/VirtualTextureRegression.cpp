// Sparse virtual textures driven by the host (scene/VirtualTextures.h). A small host page table
// in this file plays CyTexyr's SvtPageTable: tiles with clamped borders, every virtual tile
// pointing at its finest resident ancestor, evictions, then tiles, then the entries of the tiles
// loaded.
//   1. 4096 x 4096, tiles of 128 (border 4), a cache of 16 x 16 slots: with no tile the image is
//      the tail's; with the tiles of the left half, the left half sharpens, the right half stays.
//   2. 1024 x 1024 with all its 85 tiles, magnified (under one texel a pixel): the same image as
//      the same texture made ordinary, in the visibility-buffer raster and in Forward+; offline
//      path tracing reads the tiles too.
//   3. Feedback: a near view wants fine tiles, a far view coarse ones.
//   4. The host loop on feedback reaches a stable image in a bounded number of frames; all
//      evicted, then loaded again by the same loop, the image is the same, byte for byte.
//   5. Destroyed: its GPU memory comes back. No validation error.
// CYVEYL_VT_BENCH=1: no validation, 1280 x 720, frame times with and without virtual textures.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <set>
#include <span>
#include <string>
#include <vector>

using namespace cyveyl;
namespace svt = cyveyl::scene::svt;

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] VirtualTextureRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

u32 gW = 320u;
u32 gH = 192u;

cyprisme::RawMesh makeBox(float h) {
    cyprisme::RawMesh m;
    struct Face {
        cyskalyr::Vec3 n;
        cyskalyr::Vec3 p[4];
    };
    const Face faces[6] = {
        {{-1, 0, 0}, {{-h, -h, -h}, {-h, h, -h}, {-h, h, h}, {-h, -h, h}}},
        {{1, 0, 0}, {{h, h, -h}, {h, -h, -h}, {h, -h, h}, {h, h, h}}},
        {{0, 1, 0}, {{-h, h, -h}, {h, h, -h}, {h, h, h}, {-h, h, h}}},
        {{0, -1, 0}, {{h, -h, -h}, {-h, -h, -h}, {-h, -h, h}, {h, -h, h}}},
        {{0, 0, 1}, {{-h, -h, h}, {-h, h, h}, {h, h, h}, {h, -h, h}}},
        {{0, 0, -1}, {{h, -h, -h}, {h, h, -h}, {-h, h, -h}, {-h, -h, -h}}},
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

// Coloured noise smoothed over a few texels (visible at every level), box-filtered to 1 x 1.
std::vector<std::vector<u8>> makeMips(u32 size, u32 seed) {
    std::vector<std::vector<u8>> mips;
    std::vector<u8> top(static_cast<usize>(size) * size * 4u);
    u32 state = seed;
    const u32 cell = 4u;
    const u32 cells = size / cell;
    std::vector<u8> coarse(static_cast<usize>(cells) * cells * 3u);
    for (auto& c : coarse) {
        state ^= state << 13u;
        state ^= state >> 17u;
        state ^= state << 5u;
        c = static_cast<u8>(30u + (state >> 24u) % 210u);
    }
    for (u32 y = 0u; y < size; ++y) {
        for (u32 x = 0u; x < size; ++x) {
            const usize ci = (static_cast<usize>(y / cell) * cells + x / cell) * 3u;
            const usize i = (static_cast<usize>(y) * size + x) * 4u;
            top[i] = coarse[ci];
            top[i + 1u] = coarse[ci + 1u];
            top[i + 2u] = coarse[ci + 2u];
            top[i + 3u] = 255u;
        }
    }
    mips.push_back(std::move(top));
    for (u32 s = size / 2u; s >= 1u; s >>= 1u) {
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

// The host side: what CyTexyr's SvtPageTable and SvtBaker do, small.
struct HostVirtualTexture {
    static constexpr u32 kTile = 128u;
    static constexpr u32 kBorder = 4u;
    static constexpr u32 kPayload = kTile + 2u * kBorder;

    u32 size = 0u;
    // RGBA8 texels, or BC1 blocks (4 x 4 texels, 8 bytes): the tiles are cut in elements.
    rhi::Format format = rhi::Format::RGBA8_UNORM;
    u32 div = 1u;
    u32 elemBytes = 4u;
    u32 slotsX = 16u;
    u32 slotsY = 16u;
    std::vector<std::vector<u8>> mips;
    svt::GpuSvtTextureDesc desc{};
    std::vector<svt::GpuSvtMipInfo> infos;
    std::map<u32, u32> resident;         // tile key -> slot
    std::map<u32, u64> lastUse;          // tile key -> frame
    std::vector<u32> slotOwner;          // slot -> tile key
    std::vector<u32> entries;            // what the GPU holds
    scene::VirtualTextureHandle handle{};

    static u32 key(u32 mip, u32 tx, u32 ty) {
        return (mip << 24u) | (ty << 12u) | tx;
    }

    void build(u32 textureSize, u32 slots, u32 seed, bool bc1 = false) {
        size = textureSize;
        slotsX = slots;
        slotsY = slots;
        if (bc1) {
            // Any 8 bytes are a BC1 block: random blocks at every level.
            format = rhi::Format::BC1_UNORM;
            div = 4u;
            elemBytes = 8u;
            mips.clear();
            u32 state = seed;
            for (u32 m = size; m >= 1u; m >>= 1u) {
                const u32 blocks = std::max(1u, m / 4u);
                std::vector<u8> level(static_cast<usize>(blocks) * blocks * 8u);
                for (auto& b : level) {
                    state ^= state << 13u;
                    state ^= state >> 17u;
                    state ^= state << 5u;
                    b = static_cast<u8>(state >> 24u);
                }
                mips.push_back(std::move(level));
            }
        } else {
            mips = makeMips(size, seed);
        }
        u32 tiled = 0u;
        while (tiled < mips.size() && (size >> tiled) >= kTile) {
            ++tiled;
        }
        desc.virtualWidth = size;
        desc.virtualHeight = size;
        desc.mipCount = static_cast<u32>(mips.size());
        desc.tiledMipCount = tiled;
        desc.tileSize = kTile;
        desc.borderSize = kBorder;
        desc.tilePayloadSize = kPayload;
        desc.physicalTilesX = slotsX;
        desc.physicalTilesY = slotsY;
        desc.physicalWidth = slotsX * kPayload;
        desc.physicalHeight = slotsY * kPayload;
        desc.tailWidth = size >> tiled;
        desc.tailHeight = size >> tiled;
        u32 offset = 0u;
        infos.clear();
        for (u32 m = 0u; m < tiled; ++m) {
            const u32 t = std::max(1u, (size >> m) / kTile);
            infos.push_back({t, t, offset, size >> m});
            offset += t * t;
        }
        desc.pageEntryCount = offset;
        entries.assign(offset, 0u);
        slotOwner.assign(static_cast<usize>(slotsX) * slotsY, ~0u);
        resident.clear();
        lastUse.clear();
    }

    scene::VirtualTextureDesc gpuDesc() const {
        scene::VirtualTextureDesc d{};
        d.desc = desc;
        d.mipInfos = infos;
        d.format = format;
        for (u32 m = desc.tiledMipCount; m < desc.mipCount; ++m) {
            d.tailMips.emplace_back(mips[m]);
        }
        return d;
    }

    // The payload of a tile: its elements and a clamped border (in blocks for BC1).
    std::vector<u8> payload(u32 mip, u32 tx, u32 ty) const {
        const u32 w = std::max(1u, (size >> mip) / div);
        const u32 tile = kTile / div;
        const u32 border = kBorder / div;
        const u32 side = kPayload / div;
        std::vector<u8> out(static_cast<usize>(side) * side * elemBytes);
        for (u32 py = 0u; py < side; ++py) {
            const i32 sy = std::clamp(static_cast<i32>(ty * tile + py) - static_cast<i32>(border),
                                      0, static_cast<i32>(w) - 1);
            for (u32 px = 0u; px < side; ++px) {
                const i32 sx = std::clamp(static_cast<i32>(tx * tile + px) - static_cast<i32>(border),
                                          0, static_cast<i32>(w) - 1);
                const usize s = (static_cast<usize>(sy) * w + static_cast<usize>(sx)) * elemBytes;
                const usize d = (static_cast<usize>(py) * side + px) * elemBytes;
                for (u32 c = 0u; c < elemBytes; ++c) {
                    out[d + c] = mips[mip][s + c];
                }
            }
        }
        return out;
    }

    // Every virtual tile: its finest resident ancestor.
    std::vector<u32> wantedEntries() const {
        std::vector<u32> e(desc.pageEntryCount, 0u);
        for (u32 m = 0u; m < desc.tiledMipCount; ++m) {
            const svt::GpuSvtMipInfo& mi = infos[m];
            for (u32 ty = 0u; ty < mi.tilesY; ++ty) {
                for (u32 tx = 0u; tx < mi.tilesX; ++tx) {
                    for (u32 a = m; a < desc.tiledMipCount; ++a) {
                        const auto it = resident.find(key(a, tx >> (a - m), ty >> (a - m)));
                        if (it != resident.end()) {
                            e[mi.entryOffset + ty * mi.tilesX + tx] =
                                svt::packPageEntry(it->second % slotsX, it->second / slotsX, a, true);
                            break;
                        }
                    }
                }
            }
        }
        return e;
    }

    Status sendEntries(scene::VirtualTextureManager& vtm) {
        const std::vector<u32> want = wantedEntries();
        std::vector<scene::VirtualTexturePageEntry> changed;
        for (u32 i = 0u; i < want.size(); ++i) {
            if (want[i] != entries[i]) {
                changed.push_back({i, want[i]});
            }
        }
        entries = want;
        return vtm.updatePageEntries(handle, changed);
    }

    // Makes `tiles` (and their ancestors) resident, coarse first, at most `budget` loads;
    // evicts the least recently used tiles not wanted now. Returns the tiles loaded.
    u32 load(scene::VirtualTextureManager& vtm, std::set<u32> tiles, u64 frame, u32 budget) {
        std::set<u32> wanted;
        for (u32 k : tiles) {
            u32 mip = k >> 24u;
            u32 tx = k & 0xFFFu;
            u32 ty = (k >> 12u) & 0xFFFu;
            for (; mip < desc.tiledMipCount; ++mip, tx >>= 1u, ty >>= 1u) {
                wanted.insert(key(mip, tx, ty));
            }
        }
        for (u32 k : wanted) {
            lastUse[k] = frame;
        }
        std::vector<u32> missing;
        for (u32 k : wanted) {
            if (resident.find(k) == resident.end()) {
                missing.push_back(k);
            }
        }
        // Coarse first (the mip is the high byte), then by position: deterministic.
        std::sort(missing.begin(), missing.end(), [](u32 a, u32 b) {
            return (a >> 24u) != (b >> 24u) ? (a >> 24u) > (b >> 24u) : a < b;
        });
        if (missing.size() > budget) {
            missing.resize(budget);
        }
        std::vector<std::pair<u32, u32>> placed; // key, slot
        bool evicted = false;
        for (u32 k : missing) {
            u32 slot = ~0u;
            for (u32 s = 0u; s < slotOwner.size(); ++s) {
                if (slotOwner[s] == ~0u) {
                    slot = s;
                    break;
                }
            }
            if (slot == ~0u) {
                u64 oldest = ~0ull;
                for (u32 s = 0u; s < slotOwner.size(); ++s) {
                    const u32 owner = slotOwner[s];
                    if (owner == ~0u || wanted.count(owner) != 0u) {
                        continue;
                    }
                    if (lastUse[owner] < oldest) {
                        oldest = lastUse[owner];
                        slot = s;
                    }
                }
                if (slot == ~0u) {
                    break; // the cache holds only wanted tiles
                }
                resident.erase(slotOwner[slot]);
                evicted = true;
            }
            slotOwner[slot] = k;
            placed.emplace_back(k, slot);
        }
        if (placed.empty()) {
            return 0u;
        }
        // CyTexyr's order: the evictions, then the tiles, then the entries of the tiles loaded.
        if (evicted) {
            CYVEYL_CHECK(sendEntries(vtm).isOk());
        }
        std::vector<std::vector<u8>> bytes;
        std::vector<scene::VirtualTextureTile> uploads;
        bytes.reserve(placed.size());
        for (const auto& [k, slot] : placed) {
            bytes.push_back(payload(k >> 24u, k & 0xFFFu, (k >> 12u) & 0xFFFu));
        }
        for (usize i = 0u; i < placed.size(); ++i) {
            uploads.push_back({placed[i].second % slotsX, placed[i].second / slotsX, bytes[i]});
        }
        CYVEYL_CHECK(vtm.uploadTiles(handle, uploads).isOk());
        for (const auto& [k, slot] : placed) {
            resident[k] = slot;
        }
        CYVEYL_CHECK(sendEntries(vtm).isOk());
        return static_cast<u32>(placed.size());
    }

    void evictAll(scene::VirtualTextureManager& vtm) {
        resident.clear();
        std::fill(slotOwner.begin(), slotOwner.end(), ~0u);
        CYVEYL_CHECK(sendEntries(vtm).isOk());
    }

    std::set<u32> allTilesOfMip(u32 mip, bool leftHalfOnly) const {
        std::set<u32> out;
        const svt::GpuSvtMipInfo& mi = infos[mip];
        for (u32 ty = 0u; ty < mi.tilesY; ++ty) {
            for (u32 tx = 0u; tx < (leftHalfOnly ? mi.tilesX / 2u : mi.tilesX); ++tx) {
                out.insert(key(mip, tx, ty));
            }
        }
        return out;
    }
};

struct Diff {
    usize differing = 0u;
    u32 maxChannel = 0u;
    double mean = 0.0;
};

Diff compare(const std::vector<u8>& a, const std::vector<u8>& b, u32 x0, u32 x1) {
    Diff d{};
    if (a.size() != b.size() || a.empty()) {
        d.differing = ~usize{0};
        d.maxChannel = 255u;
        return d;
    }
    u64 sum = 0ull;
    u64 n = 0ull;
    for (u32 y = 0u; y < gH; ++y) {
        for (u32 x = x0; x < x1; ++x) {
            const usize i = (static_cast<usize>(y) * gW + x) * 4u;
            bool diff = false;
            for (usize c = 0u; c < 3u; ++c) {
                const u32 dc = static_cast<u32>(std::abs(static_cast<int>(a[i + c]) - static_cast<int>(b[i + c])));
                d.maxChannel = std::max(d.maxChannel, dc);
                sum += dc;
                diff = diff || dc != 0u;
            }
            n += 3u;
            d.differing += diff ? 1u : 0u;
        }
    }
    d.mean = n != 0u ? static_cast<double>(sum) / static_cast<double>(n) : 0.0;
    return d;
}

// CYVEYL_VT_BENCH=1 (read through _dupenv_s: clang-cl refuses std::getenv under /W4 /WX).
bool benchRequested() {
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0u;
    bool on = false;
    if (_dupenv_s(&buf, &len, "CYVEYL_VT_BENCH") == 0 && buf != nullptr) {
        on = buf[0] == '1';
    }
    std::free(buf);
    return on;
#else
    const char* v = std::getenv("CYVEYL_VT_BENCH");
    return v != nullptr && v[0] == '1';
#endif
}

} // namespace

int main() {
    const bool bench = benchRequested();
    if (bench) {
        gW = 1280u;
        gH = 720u;
    }

    rhi::DeviceDesc devDesc{};
    devDesc.headless = true;
    devDesc.applicationName = "CyveylVirtualTextureRegression";
    cyveyl::test::applyValidationPolicy(devDesc);
    if (bench) {
        devDesc.enableValidation = false;
        devDesc.requireValidationLayers = false;
    }
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (!bench && cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[VT] createVulkanDevice failed: %s\n", devRes.status().message.c_str());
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
        std::fprintf(stderr, "[VT] Renderer init failed\n");
        return 1;
    }

    rhi::TextureDesc td{};
    td.extent = {gW, gH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc |
               rhi::TextureUsage::ColorAttachment;
    td.debugName = "VT.Color";
    auto target = device->createTexture(td).takeValue();
    renderer::RenderTargetDesc rt{};
    rt.colorTarget = target;
    rt.extent = {gW, gH};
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

    // A box whose -X face (160 cm, UV 0..1, u to the right) faces the camera.
    scene::Camera cam;
    cam.setPerspective(1.04719755f, gW, gH, 5.0f);
    auto lookFrom = [&](double distanceCm) {
        cam.lookAt({-80.0 - distanceCm, 0.0, 0.0}, {400.0, 0.0, 0.0});
    };

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    const auto boxAsset = cyprisme::cookMesh(makeBox(80.0f), cookCfg).takeValue().asset;

    scene::GpuScene gpu(*device);
    scene::LightDesc sun{};
    sun.type = scene::LightType::Directional;
    sun.direction = {-0.9f, 0.25f, 0.35f};
    sun.color = {1.0f, 1.0f, 1.0f};
    sun.intensity = 3.0f;
    gpu.addLight(sun);
    const scene::MeshHandle box = gpu.uploadAsset(boxAsset, "VT.Box").takeValue();

    scene::TextureManager textures(*device);
    CYVEYL_CHECK(textures.initialize().isOk());
    scene::VirtualTextureManager vtm(*device);
    CYVEYL_CHECK(vtm.initialize().isOk());
    const u32 sampler = textures.defaultPbrSamplerIndex();
    auto textured = [sampler](u32 index) {
        return scene::MaterialBuilder{}.baseColor(1.0f, 1.0f, 1.0f).roughness(0.8f).albedoTexture(index, sampler).build();
    };
    const u32 material = gpu.addMaterial(scene::MaterialBuilder{}.baseColor(0.5f, 0.5f, 0.5f).build());
    CYVEYL_CHECK(gpu.addInstance({box, {0.0, 0.0, 0.0}, {}, {1, 1, 1}, material}).hasValue());

    auto shoot = [&](renderer::RenderMode mode = renderer::RenderMode::RasterPure) {
        renderer::RenderSettings settings = rs;
        settings.mode = mode;
        std::vector<u8> pixels;
        CYVEYL_CHECK(renderer.renderFrame(gpu, cam, rt, settings).isOk());
        CYVEYL_CHECK(renderer
                         .captureLdrTexture(target, {gW, gH}, rhi::TextureLayout::TransferSrc,
                                            pixels, rhi::TextureLayout::TransferSrc)
                         .isOk());
        return pixels;
    };
    auto settle = [&]() {
        CYVEYL_CHECK(device->waitIdle().isOk());
        device->collectGarbage();
        return device->memoryStats();
    };

    // The 1024 x 1024 texture, virtual (all its tiles) and ordinary.
    HostVirtualTexture small;
    small.build(1024u, 16u, 0x1234567u);
    CYVEYL_CHECK(small.desc.tiledMipCount == 4u && small.desc.pageEntryCount == 85u);
    small.handle = vtm.createVirtualTexture(small.gpuDesc(), "VT.Small").takeValue();
    std::set<u32> everyTile;
    for (u32 m = 0u; m < small.desc.tiledMipCount; ++m) {
        const auto t = small.allTilesOfMip(m, false);
        everyTile.insert(t.begin(), t.end());
    }
    CYVEYL_CHECK(small.load(vtm, everyTile, 0u, 1000u) == 85u);
    scene::Ktx2ImageData ordinaryImage{};
    ordinaryImage.format = rhi::Format::RGBA8_UNORM;
    ordinaryImage.width = 1024u;
    ordinaryImage.height = 1024u;
    ordinaryImage.mipLevels = static_cast<u32>(small.mips.size());
    ordinaryImage.mips = small.mips;
    const auto ordinary = textures.createTextureFromMips(ordinaryImage, false, "VT.Ordinary").takeValue();

    if (bench) {
        // GPU time of the same view (sum of the passes' timestamps, median of 200 frames) with
        // an ordinary texture, the virtual texture, and the virtual texture with its feedback.
        lookFrom(25.0);
        graph::GpuProfiler profiler;
        CYVEYL_CHECK(profiler.initialize(*device, 256u).isOk());
        struct Timing {
            double total = 0.0;
            double shading = 0.0;  // passes whose name holds "Resolve" (material sampling)
            double feedback = 0.0; // VirtualTextureFeedback_*
        };
        auto timeFrames = [&](u32 index, bool feedback) {
            gpu.updateMaterial(material, textured(index));
            renderer::RenderSettings settings = rs;
            settings.enableVirtualTextureFeedback = feedback;
            for (int i = 0; i < 20; ++i) {
                (void)renderer.renderFrame(gpu, cam, rt, settings);
            }
            (void)device->waitIdle();
            std::vector<double> total;
            std::vector<double> shading;
            std::vector<double> fb;
            for (int i = 0; i < 200; ++i) {
                (void)renderer.renderFrame(gpu, cam, rt, settings, &profiler);
                (void)device->waitIdle();
                auto res = profiler.resolve();
                if (!res) {
                    continue;
                }
                Timing t{};
                for (const auto& p : res.value()) {
                    t.total += p.durationMs;
                    if (p.name.find("Resolve") != std::string::npos) {
                        t.shading += p.durationMs;
                    }
                    if (p.name.rfind("VirtualTextureFeedback", 0) == 0) {
                        t.feedback += p.durationMs;
                    }
                }
                total.push_back(t.total);
                shading.push_back(t.shading);
                fb.push_back(t.feedback);
            }
            auto median = [](std::vector<double>& v) {
                if (v.empty()) {
                    return 0.0;
                }
                std::sort(v.begin(), v.end());
                return v[v.size() / 2u];
            };
            return Timing{median(total), median(shading), median(fb)};
        };
        for (int round = 0; round < 2; ++round) {
            const Timing plain = timeFrames(textures.bindlessIndex(ordinary), false);
            const Timing virt = timeFrames(vtm.materialTextureIndex(small.handle), false);
            const Timing virtFb = timeFrames(vtm.materialTextureIndex(small.handle), true);
            std::printf("[VT bench] %ux%u raster, GPU median: frame ordinary %.3f ms, virtual %.3f "
                        "ms, virtual + feedback %.3f ms; resolve passes %.3f / %.3f / %.3f ms; "
                        "feedback passes %.3f ms\n",
                        gW, gH, plain.total, virt.total, virtFb.total, plain.shading,
                        virt.shading, virtFb.shading, virtFb.feedback);
        }
        profiler.shutdown();
        vtm.shutdown();
        textures.shutdown();
        renderer.shutdown();
        (void)device->waitIdle();
        device->destroyTexture(target);
        return 0;
    }

    // =========================================================================================
    // 2. All tiles, magnified: the virtual texture reads as the ordinary one.
    // =========================================================================================
    lookFrom(25.0);
    gpu.updateMaterial(material, textured(textures.bindlessIndex(ordinary)));
    const auto ordinaryRaster = shoot();
    const auto ordinaryForward = shoot(renderer::RenderMode::RasterForward);
    gpu.updateMaterial(material, textured(vtm.materialTextureIndex(small.handle)));
    const auto virtualRaster = shoot();
    const auto virtualForward = shoot(renderer::RenderMode::RasterForward);
    const Diff raster = compare(virtualRaster, ordinaryRaster, 0u, gW);
    const Diff forward = compare(virtualForward, ordinaryForward, 0u, gW);
    std::printf("[VT] 1024^2, all tiles, magnified, against the ordinary texture: raster max %u/255 "
                "(%zu pixels differ), Forward+ max %u/255 (%zu pixels differ)\n",
                raster.maxChannel, raster.differing, forward.maxChannel, forward.differing);
    CYVEYL_CHECK(raster.maxChannel <= 1u);
    CYVEYL_CHECK(forward.maxChannel <= 1u);
    // The same with no tile: the tail, far from the ordinary texture.
    small.evictAll(vtm);
    const auto tailRaster = shoot();
    const auto tailForward = shoot(renderer::RenderMode::RasterForward);
    CYVEYL_CHECK(compare(tailRaster, ordinaryRaster, 0u, gW).mean > 4.0);
    CYVEYL_CHECK(compare(tailForward, ordinaryForward, 0u, gW).mean > 4.0);
    CYVEYL_CHECK(small.load(vtm, everyTile, 1u, 1000u) == 85u);
    CYVEYL_CHECK(compare(shoot(), virtualRaster, 0u, gW).differing == 0u); // same cache, same image

    // Offline path tracing reads the finest resident tile (mip 0 here).
    {
        gpu.updateMaterial(material, textured(textures.bindlessIndex(ordinary)));
        const auto ptOrdinary = shoot(renderer::RenderMode::PathTraceOffline);
        gpu.updateMaterial(material, textured(vtm.materialTextureIndex(small.handle)));
        const auto ptVirtual = shoot(renderer::RenderMode::PathTraceOffline);
        small.evictAll(vtm);
        gpu.updateMaterial(material, textured(vtm.materialTextureIndex(small.handle))); // restart
        const auto ptTail = shoot(renderer::RenderMode::PathTraceOffline);
        const Diff same = compare(ptVirtual, ptOrdinary, 0u, gW);
        const Diff tail = compare(ptTail, ptOrdinary, 0u, gW);
        std::printf("[VT] offline path tracing, first frame: virtual against ordinary mean %.3f "
                    "(max %u), tail only against ordinary mean %.3f\n",
                    same.mean, same.maxChannel, tail.mean);
        CYVEYL_CHECK(same.mean < 0.5);
        CYVEYL_CHECK(tail.mean > 2.0);
        CYVEYL_CHECK(small.load(vtm, everyTile, 2u, 1000u) == 85u);
    }

    // The same with BC1 tiles (cut along the blocks, borders of one block) of random blocks:
    // as the ordinary BC1 texture, within the filtering precision.
    if (device->capabilities().hasTextureCompressionBc) {
        HostVirtualTexture bc;
        bc.build(1024u, 16u, 0x5EED5u, true);
        bc.handle = vtm.createVirtualTexture(bc.gpuDesc(), "VT.Bc1").takeValue();
        CYVEYL_CHECK(bc.load(vtm, everyTile, 0u, 1000u) == 85u);
        scene::Ktx2ImageData bcImage{};
        bcImage.format = rhi::Format::BC1_UNORM;
        bcImage.width = 1024u;
        bcImage.height = 1024u;
        bcImage.mipLevels = static_cast<u32>(bc.mips.size());
        bcImage.mips = bc.mips;
        const auto bcOrdinary = textures.createTextureFromMips(bcImage, false, "VT.Bc1Ordinary").takeValue();
        gpu.updateMaterial(material, textured(textures.bindlessIndex(bcOrdinary)));
        const auto bcPlain = shoot();
        gpu.updateMaterial(material, textured(vtm.materialTextureIndex(bc.handle)));
        const auto bcVirtual = shoot();
        const Diff d = compare(bcVirtual, bcPlain, 0u, gW);
        std::printf("[VT] 1024^2 BC1, all tiles, magnified, against the ordinary BC1 texture: max "
                    "%u/255 (%zu pixels differ)\n",
                    d.maxChannel, d.differing);
        // Random blocks are the worst case for filtering: neighbours differ by up to 255, and the
        // hardware places a bilinear sample to 1/256 of a texel, not at the same fraction in the
        // 2176-texel cache as in the 1024-texel texture. Decoding is the same (the blocks are).
        CYVEYL_CHECK(d.maxChannel <= 4u);
        gpu.updateMaterial(material, textured(vtm.materialTextureIndex(small.handle)));
        CYVEYL_CHECK(vtm.destroyVirtualTexture(bc.handle));
        CYVEYL_CHECK(textures.destroyTexture(bcOrdinary));
    }

    // =========================================================================================
    // 1. 4096 x 4096: the tail, then the tiles of the left half.
    // =========================================================================================
    HostVirtualTexture big;
    big.build(4096u, 16u, 0xBADC0DEu);
    CYVEYL_CHECK(big.desc.tiledMipCount == 6u);
    CYVEYL_CHECK(big.desc.pageEntryCount == 256u + 1024u + 64u + 16u + 4u + 1u);
    big.handle = vtm.createVirtualTexture(big.gpuDesc(), "VT.Big").takeValue();
    CYVEYL_CHECK(vtm.feedbackSlot(small.handle) == 0u);
    CYVEYL_CHECK(vtm.feedbackSlot(big.handle) == 1u);
    // At 30 cm the view wants mip 2. Only the one tile of mip 5: C. The tiles of mip 2 for the
    // left half (and their ancestors): L. Every tile of mip 2: S. L is S on the left and C on
    // the right (the right half still reads mip 5).
    lookFrom(30.0);
    gpu.updateMaterial(material, textured(vtm.materialTextureIndex(big.handle)));
    const auto bigTail = shoot();
    CYVEYL_CHECK(big.load(vtm, {HostVirtualTexture::key(5u, 0u, 0u)}, 0u, 1000u) == 1u);
    const auto bigCoarse = shoot();
    CYVEYL_CHECK(big.load(vtm, big.allTilesOfMip(2u, true), 1u, 1000u) > 0u);
    const auto bigLeft = shoot();
    CYVEYL_CHECK(big.load(vtm, big.allTilesOfMip(2u, false), 2u, 1000u) > 0u);
    const auto bigSharp = shoot();
    const u32 half = gW / 2u;
    const Diff leftVsSharp = compare(bigLeft, bigSharp, 0u, half - 12u);
    const Diff rightVsCoarse = compare(bigLeft, bigCoarse, half + 12u, gW);
    const Diff sharpening = compare(bigSharp, bigCoarse, 0u, gW);
    std::printf("[VT] 4096^2: tail -> mip 5 mean change %.2f, mip 5 -> mip 2 mean change %.2f; "
                "left-half tiles: left differs from all tiles at %zu pixels, right from mip 5 at "
                "%zu pixels\n",
                compare(bigCoarse, bigTail, 0u, gW).mean, sharpening.mean, leftVsSharp.differing,
                rightVsCoarse.differing);
    CYVEYL_CHECK(sharpening.mean > 4.0);
    CYVEYL_CHECK(leftVsSharp.differing == 0u);
    CYVEYL_CHECK(rightVsCoarse.differing == 0u);

    // =========================================================================================
    // 3. Feedback: near wants fine tiles, far coarse ones, under the texture's feedback slot.
    // =========================================================================================
    rs.enableVirtualTextureFeedback = true;
    big.evictAll(vtm);
    auto collectFeedback = [&](u32 frames) {
        std::set<u32> words;
        for (u32 i = 0u; i < frames; ++i) {
            (void)shoot();
            for (u32 w : renderer.readVirtualTextureFeedback()) {
                words.insert(w);
            }
        }
        (void)settle();
        for (u32 w : renderer.readVirtualTextureFeedback()) {
            words.insert(w);
        }
        return words;
    };
    auto mipRange = [&](const std::set<u32>& words, u32 slot) {
        u32 lo = 99u;
        u32 hi = 0u;
        u32 n = 0u;
        for (u32 w : words) {
            if (svt::feedbackSlot(w) != slot) {
                continue;
            }
            const u32 m = svt::feedbackMip(w);
            CYVEYL_CHECK(m < big.desc.tiledMipCount);
            CYVEYL_CHECK(svt::feedbackTileX(w) < big.infos[m].tilesX);
            CYVEYL_CHECK(svt::feedbackTileY(w) < big.infos[m].tilesY);
            lo = std::min(lo, m);
            hi = std::max(hi, m);
            ++n;
        }
        return std::array<u32, 3>{lo, hi, n};
    };
    lookFrom(25.0);
    const auto nearWords = collectFeedback(16u);
    lookFrom(400.0);
    const auto farWords = collectFeedback(16u);
    const auto nearRange = mipRange(nearWords, 1u);
    const auto farRange = mipRange(farWords, 1u);
    std::printf("[VT] feedback: near %u words, mips %u..%u; far %u words, mips %u..%u\n",
                nearRange[2], nearRange[0], nearRange[1], farRange[2], farRange[0], farRange[1]);
    CYVEYL_CHECK(nearRange[2] > 0u && farRange[2] > 0u);
    CYVEYL_CHECK(nearRange[1] <= 2u);
    CYVEYL_CHECK(farRange[0] >= 4u);
    CYVEYL_CHECK(nearRange[1] < farRange[0]);

    // =========================================================================================
    // 4. The host loop on feedback: a stable image, then the same one after an eviction.
    // =========================================================================================
    lookFrom(25.0);
    auto runLoop = [&](u64 firstFrame, u32& framesUsed) {
        u32 quiet = 0u;
        u64 frame = firstFrame;
        framesUsed = 0u;
        std::set<u32> seen;
        while (framesUsed < 200u && quiet < 20u) {
            (void)shoot();
            ++framesUsed;
            for (u32 w : renderer.readVirtualTextureFeedback()) {
                if (svt::feedbackSlot(w) == vtm.feedbackSlot(big.handle)) {
                    seen.insert(HostVirtualTexture::key(svt::feedbackMip(w), svt::feedbackTileX(w),
                                                        svt::feedbackTileY(w)));
                }
            }
            const u32 loaded = big.load(vtm, seen, ++frame, 24u);
            quiet = loaded == 0u ? quiet + 1u : 0u;
        }
        (void)settle();
        return shoot();
    };
    u32 framesFirst = 0u;
    const auto converged = runLoop(100u, framesFirst);
    const usize residentFirst = big.resident.size();
    const auto convergedAgain = shoot();
    big.evictAll(vtm);
    const auto afterEviction = shoot();
    u32 framesSecond = 0u;
    const auto reloaded = runLoop(1000u, framesSecond);
    std::printf("[VT] feedback loop: stable after %u frames (%zu tiles), again after %u frames "
                "(%zu tiles)\n",
                framesFirst, residentFirst, framesSecond, big.resident.size());
    CYVEYL_CHECK(framesFirst < 200u && framesSecond < 200u);
    CYVEYL_CHECK(compare(converged, convergedAgain, 0u, gW).differing == 0u);
    CYVEYL_CHECK(compare(afterEviction, converged, 0u, gW).mean > 4.0);
    CYVEYL_CHECK(compare(reloaded, converged, 0u, gW).differing == 0u);
    rs.enableVirtualTextureFeedback = false;

    // =========================================================================================
    // 5. Destroyed: its memory back, the other one still sampled.
    // =========================================================================================
    const auto withBoth = settle();
    gpu.updateMaterial(material, textured(vtm.materialTextureIndex(small.handle)));
    const u64 bigBytes = vtm.gpuBytes(big.handle);
    CYVEYL_CHECK(vtm.destroyVirtualTexture(big.handle));
    CYVEYL_CHECK(!vtm.destroyVirtualTexture(big.handle));
    CYVEYL_CHECK(!vtm.uploadTiles(big.handle, {}).isOk());
    CYVEYL_CHECK(vtm.materialTextureIndex(big.handle) == kInvalidBindlessIndex);
    lookFrom(25.0);
    CYVEYL_CHECK(compare(shoot(), virtualRaster, 0u, gW).differing == 0u);
    const auto withOne = settle();
    std::printf("[VT] GPU memory: both %llu B, small only %llu B (big held %llu B)\n",
                static_cast<unsigned long long>(withBoth.allocationBytes),
                static_cast<unsigned long long>(withOne.allocationBytes),
                static_cast<unsigned long long>(bigBytes));
    CYVEYL_CHECK(withBoth.allocationBytes - withOne.allocationBytes >= bigBytes);
    CYVEYL_CHECK(vtm.stats().liveTextures == 1u);

    // Refused descriptions.
    {
        scene::VirtualTextureDesc bad = small.gpuDesc();
        bad.desc.tilePayloadSize += 1u;
        CYVEYL_CHECK(!vtm.createVirtualTexture(bad).hasValue());
        bad = small.gpuDesc();
        bad.tailMips.pop_back();
        CYVEYL_CHECK(!vtm.createVirtualTexture(bad).hasValue());
        bad = small.gpuDesc();
        bad.mipInfos[1].entryOffset += 1u;
        CYVEYL_CHECK(!vtm.createVirtualTexture(bad).hasValue());
        std::vector<scene::VirtualTexturePageEntry> outside{{small.desc.pageEntryCount, 0u}};
        CYVEYL_CHECK(!vtm.updatePageEntries(small.handle, outside).isOk());
    }

    vtm.shutdown();
    textures.shutdown();
    renderer.shutdown();
    CYVEYL_CHECK(device->waitIdle().isOk());
    device->destroyTexture(target);

    const u64 validationErrors = device->validationErrorCount();
    std::printf("[VT] validation errors %llu, warnings %llu\n",
                static_cast<unsigned long long>(validationErrors),
                static_cast<unsigned long long>(device->validationWarningCount()));
    CYVEYL_CHECK(validationErrors == 0u);
    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl VirtualTextureRegression FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl VirtualTextureRegression PASSED\n");
    return 0;
}
