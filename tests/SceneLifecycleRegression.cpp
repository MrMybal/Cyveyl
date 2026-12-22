// Things a host engine (Cyngine) creates and destroys one at a time, anywhere in the scene:
//   * textures: made from ready mips, given other mips, destroyed alone (TextureManager);
//   * meshes and materials: removed from the middle of the scene, their slot reused under another
//     generation, the GPU memory given back (GpuScene::removeMesh / removeMaterial);
//   * checkpoint() / rollbackTo() with free slots below the counts;
//   * what the scene keeps of a mesh's asset (MeshCpuData).
// Instances leaving the scene are checked by cyveyl_host_integration_regression.

#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <cyprisme/cook/Cooker.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace cyveyl;

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] SceneLifecycleRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

constexpr u32 kW = 320u;
constexpr u32 kH = 192u;

// Axis-aligned box centred on the origin (half extents in cm along X forward, Y right, Z up).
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

// Pixels whose RGB differ, in the columns [x0, x1).
u32 differingPixelsIn(const std::vector<u8>& a, const std::vector<u8>& b, u32 x0, u32 x1) {
    u32 n = 0u;
    if (a.size() != b.size()) {
        return 0xFFFFFFFFu;
    }
    for (u32 y = 0u; y < kH; ++y) {
        for (u32 x = x0; x < x1 && x < kW; ++x) {
            const usize i = (static_cast<usize>(y) * kW + x) * 4u;
            if (a[i] != b[i] || a[i + 1u] != b[i + 1u] || a[i + 2u] != b[i + 2u]) {
                ++n;
            }
        }
    }
    return n;
}

// Mean absolute RGB difference per channel, in the columns [x0, x1).
double meanDifferenceIn(const std::vector<u8>& a, const std::vector<u8>& b, u32 x0, u32 x1) {
    if (a.size() != b.size() || x1 <= x0) {
        return 1e9;
    }
    u64 sum = 0ull;
    for (u32 y = 0u; y < kH; ++y) {
        for (u32 x = x0; x < x1 && x < kW; ++x) {
            const usize i = (static_cast<usize>(y) * kW + x) * 4u;
            for (usize c = 0u; c < 3u; ++c) {
                sum += static_cast<u64>(std::abs(static_cast<int>(a[i + c]) - static_cast<int>(b[i + c])));
            }
        }
    }
    return static_cast<double>(sum) / (3.0 * kH * (std::min(x1, kW) - x0));
}

// A size x size RGBA8 texture of one colour, with its full mip chain.
scene::Ktx2ImageData plainTexture(u32 size, u8 r, u8 g, u8 b) {
    scene::Ktx2ImageData img{};
    img.format = rhi::Format::RGBA8_UNORM;
    img.width = size;
    img.height = size;
    img.mipLevels = 0u;
    for (u32 s = size; s >= 1u; s >>= 1u) {
        std::vector<u8> mip(static_cast<usize>(s) * s * 4u);
        for (usize i = 0u; i < mip.size(); i += 4u) {
            mip[i] = r;
            mip[i + 1u] = g;
            mip[i + 2u] = b;
            mip[i + 3u] = 255u;
        }
        img.mips.push_back(std::move(mip));
        ++img.mipLevels;
    }
    return img;
}

bool sameMaterial(const scene::GpuMaterial& a, const scene::GpuMaterial& b) {
    return std::memcmp(&a, &b, sizeof(scene::GpuMaterial)) == 0;
}

} // namespace

int main() {
    rhi::DeviceDesc devDesc{};
    devDesc.headless = true;
    devDesc.applicationName = "CyveylSceneLifecycleRegression";
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    if (!devRes) {
        std::fprintf(stderr, "[Lifecycle] createVulkanDevice failed: %s\n",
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
        std::fprintf(stderr, "[Lifecycle] Renderer init failed\n");
        return 1;
    }

    rhi::TextureDesc td{};
    td.extent = {kW, kH, 1u};
    td.format = rhi::Format::RGBA8_UNORM;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    td.debugName = "Lifecycle.Color";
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

    scene::Camera cam;
    cam.setPerspective(1.04719755f, kW, kH, 10.0f);
    cam.lookAt({-200.0, 0.0, 0.0}, {400.0, 0.0, 0.0});

    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = false;
    cookCfg.buildRtMetadata = true;
    const auto assetA = cyprisme::cookMesh(makeBox(40.0f, 40.0f, 40.0f), cookCfg).takeValue().asset;
    const auto assetB = cyprisme::cookMesh(makeBox(30.0f, 30.0f, 55.0f), cookCfg).takeValue().asset;
    const auto assetC = cyprisme::cookMesh(makeBox(45.0f, 25.0f, 35.0f), cookCfg).takeValue().asset;

    const scene::GpuMaterial orange =
        scene::MaterialBuilder{}.baseColor(0.85f, 0.55f, 0.25f).roughness(0.6f).build();
    const scene::GpuMaterial blue =
        scene::MaterialBuilder{}.baseColor(0.10f, 0.30f, 0.85f).roughness(0.5f).build();
    const scene::GpuMaterial black =
        scene::MaterialBuilder{}.baseColor(0.0f, 0.0f, 0.0f).roughness(0.5f).build();

    const cyskalyr::DVec3 kLeft{300.0, -150.0, 0.0};
    const cyskalyr::DVec3 kMiddle{300.0, 0.0, 0.0};
    const cyskalyr::DVec3 kRight{300.0, 150.0, 0.0};

    auto addSun = [](scene::GpuScene& s) {
        scene::LightDesc sun{};
        sun.type = scene::LightType::Directional;
        sun.direction = {-0.4f, 0.3f, 0.85f};
        sun.color = {1.0f, 1.0f, 1.0f};
        sun.intensity = 3.0f;
        s.addLight(sun);
    };
    auto place = [](scene::GpuScene& s, scene::MeshHandle mesh, const cyskalyr::DVec3& at,
                    u32 material) {
        const auto r = s.addInstance({mesh, at, {}, {1, 1, 1}, material});
        return r.hasValue() ? r.value() : scene::InstanceHandle{};
    };
    auto shoot = [&](scene::GpuScene& s, renderer::RenderMode mode = renderer::RenderMode::RasterPure) {
        renderer::RenderSettings settings = rs;
        settings.mode = mode;
        std::vector<u8> pixels;
        CYVEYL_CHECK(renderer.renderFrame(s, cam, rt, settings).isOk());
        CYVEYL_CHECK(renderer
                         .captureLdrTexture(target, {kW, kH}, rhi::TextureLayout::TransferSrc,
                                            pixels, rhi::TextureLayout::TransferSrc)
                         .isOk());
        CYVEYL_CHECK(pixels.size() == static_cast<usize>(kW) * kH * 4u);
        return pixels;
    };
    // Everything retired so far is freed: the frames that used it are complete.
    auto settle = [&]() {
        CYVEYL_CHECK(device->waitIdle().isOk());
        device->collectGarbage();
        return device->memoryStats();
    };

    // =========================================================================================
    // PART A: textures come, change and go (TextureManager).
    // =========================================================================================
    {
        scene::GpuScene gpu(*device);
        addSun(gpu);
        const scene::MeshHandle box = gpu.uploadAsset(assetA, "Lifecycle.Box").takeValue();
        const u32 left = gpu.addMaterial(orange);
        const u32 right = gpu.addMaterial(blue);
        place(gpu, box, kLeft, left);
        place(gpu, box, kRight, right);
        const auto plain = shoot(gpu);

        gpu.updateMaterial(right, black);
        const auto blackRight = shoot(gpu);
        gpu.updateMaterial(right, blue);

        scene::TextureManager textures(*device);
        CYVEYL_CHECK(textures.initialize().isOk());
        const auto textured = [&textures](u32 slot) {
            return scene::MaterialBuilder{}
                .baseColor(1.0f, 1.0f, 1.0f)
                .roughness(0.5f)
                .albedoTexture(slot, textures.defaultPbrSamplerIndex())
                .build();
        };

        // 1. A texture from ready mips, named by the right box's material: the image changes there.
        auto made = textures.createTextureFromMips(plainTexture(8, 230, 40, 30), false, "Lifecycle.Red");
        CYVEYL_CHECK(made.hasValue());
        if (made.hasValue()) {
            const scene::TextureAssetHandle texture = made.value();
            CYVEYL_CHECK(textures.isTextureAlive(texture));
            CYVEYL_CHECK(textures.totalMipCount(texture) == 4u);
            CYVEYL_CHECK(textures.residentBytes(texture) != 0ull);
            CYVEYL_CHECK(textures.streamingStats().totalTextures == 1u);
            u32 slot = textures.bindlessIndex(texture);
            CYVEYL_CHECK(slot != kInvalidBindlessIndex);
            gpu.updateMaterial(right, textured(slot));
            const auto red = shoot(gpu);
            CYVEYL_CHECK(red != plain);
            CYVEYL_CHECK(differingPixelsIn(plain, red, 0u, kW / 2u - 30u) == 0u);
            CYVEYL_CHECK(differingPixelsIn(plain, red, kW / 2u + 30u, kW) > 200u);

            // 2. Other mips of another size: same handle, five mips, the image follows.
            CYVEYL_CHECK(textures.replaceTextureMips(texture, plainTexture(16, 30, 200, 60)).isOk());
            CYVEYL_CHECK(textures.isTextureAlive(texture));
            CYVEYL_CHECK(textures.totalMipCount(texture) == 5u);
            if (textures.bindlessIndex(texture) != slot) {
                slot = textures.bindlessIndex(texture); // a device without stable slots
                gpu.updateMaterial(right, textured(slot));
            }
            const auto green = shoot(gpu);
            CYVEYL_CHECK(green != red);
            CYVEYL_CHECK(green != plain);

            // 3. Mips that cannot make a texture: refused by both, the texture keeps what it had.
            scene::Ktx2ImageData broken = plainTexture(8, 0, 0, 0);
            broken.mips.pop_back();
            CYVEYL_CHECK(!textures.replaceTextureMips(texture, broken).isOk());
            CYVEYL_CHECK(!textures.createTextureFromMips(broken, false, "Lifecycle.Broken").hasValue());
            CYVEYL_CHECK(textures.totalMipCount(texture) == 5u);
            CYVEYL_CHECK(textures.streamingStats().totalTextures == 1u);
            CYVEYL_CHECK(shoot(gpu) == green);

            // 4. Destroyed alone once its material no longer names it: the first image again.
            gpu.updateMaterial(right, blue);
            CYVEYL_CHECK(textures.destroyTexture(texture));
            CYVEYL_CHECK(!textures.destroyTexture(texture)); // once only
            CYVEYL_CHECK(!textures.isTextureAlive(texture));
            CYVEYL_CHECK(textures.bindlessIndex(texture) == kInvalidBindlessIndex);
            CYVEYL_CHECK(textures.totalMipCount(texture) == 0u);
            CYVEYL_CHECK(textures.residentBytes(texture) == 0ull);
            CYVEYL_CHECK(!textures.replaceTextureMips(texture, plainTexture(8, 1, 2, 3)).isOk());
            CYVEYL_CHECK(textures.streamingStats().totalTextures == 0u);
            CYVEYL_CHECK(shoot(gpu) == plain);

            // A material still naming the slot of the destroyed texture reads the device's
            // fallback (black) until another texture takes the slot: never the texture that left.
            gpu.updateMaterial(right, textured(slot));
            const auto dangling = shoot(gpu);
            CYVEYL_CHECK(differingPixelsIn(dangling, blackRight, 0u, kW) == 0u);
            gpu.updateMaterial(right, blue);

            // 5. The next texture takes its place under another generation.
            auto next = textures.createTextureFromMips(plainTexture(4, 9, 9, 9), false, "Lifecycle.Next");
            CYVEYL_CHECK(next.hasValue());
            if (next.hasValue()) {
                CYVEYL_CHECK(next.value().index == texture.index);
                CYVEYL_CHECK(next.value().generation != texture.generation);
                CYVEYL_CHECK(textures.isTextureAlive(next.value()));
                CYVEYL_CHECK(!textures.isTextureAlive(texture));
                CYVEYL_CHECK(!textures.destroyTexture(texture));
                CYVEYL_CHECK(textures.streamingStats().totalTextures == 1u);
                CYVEYL_CHECK(textures.destroyTexture(next.value()));
            }
        }

        // replaceTextureMips() on a streamable texture starts again from the new pinned tail.
        auto streamed = textures.createTextureFromMips(plainTexture(64, 200, 200, 200), true, "Lifecycle.Streamed");
        CYVEYL_CHECK(streamed.hasValue());
        if (streamed.hasValue()) {
            CYVEYL_CHECK(textures.currentTopMip(streamed.value()) == 1u); // 32 x 32 tail
            CYVEYL_CHECK(textures.replaceTextureMips(streamed.value(), plainTexture(128, 10, 10, 10)).isOk());
            CYVEYL_CHECK(textures.totalMipCount(streamed.value()) == 8u);
            CYVEYL_CHECK(textures.currentTopMip(streamed.value()) == 2u);
            CYVEYL_CHECK(textures.destroyTexture(streamed.value()));
        }

        CYVEYL_CHECK(device->waitIdle().isOk());
        textures.shutdown();
        gpu.clear();
    }

    // =========================================================================================
    // PART B: meshes and materials leave the middle of the scene (GpuScene).
    // =========================================================================================
    {
        scene::GpuScene gpu(*device);
        addSun(gpu);
        const scene::MeshHandle meshA = gpu.uploadAsset(assetA, "Lifecycle.A").takeValue();
        const scene::MeshHandle meshB = gpu.uploadAsset(assetB, "Lifecycle.B").takeValue();
        const scene::MeshHandle meshC = gpu.uploadAsset(assetC, "Lifecycle.C").takeValue();
        const u32 matOrange = gpu.addMaterial(orange);
        const u32 matBlue = gpu.addMaterial(blue);
        const scene::InstanceHandle instA = place(gpu, meshA, kLeft, matOrange);
        scene::InstanceHandle instB = place(gpu, meshB, kMiddle, matBlue);
        const scene::InstanceHandle instC = place(gpu, meshC, kRight, matOrange);
        CYVEYL_CHECK(gpu.meshCount() == 3u && gpu.liveMeshCount() == 3u);
        const auto full = shoot(gpu);

        // The reference: a scene that never had B.
        std::vector<u8> withoutB;
        {
            scene::GpuScene never(*device);
            addSun(never);
            const auto a = never.uploadAsset(assetA, "Lifecycle.RefA").takeValue();
            const auto c = never.uploadAsset(assetC, "Lifecycle.RefC").takeValue();
            const u32 m = never.addMaterial(orange);
            place(never, a, kLeft, m);
            place(never, c, kRight, m);
            withoutB = shoot(never);
            CYVEYL_CHECK(device->waitIdle().isOk());
            never.clear();
        }
        CYVEYL_CHECK(withoutB != full);

        // --- B1: removeMesh -------------------------------------------------------------------
        CYVEYL_CHECK(!gpu.removeMesh(meshB)); // an instance still draws it
        CYVEYL_CHECK(gpu.isMeshAlive(meshB));
        CYVEYL_CHECK(gpu.removeInstance(instB));
        CYVEYL_CHECK(gpu.removeMesh(meshB));
        CYVEYL_CHECK(!gpu.removeMesh(meshB)); // once only
        CYVEYL_CHECK(!gpu.isMeshAlive(meshB));
        CYVEYL_CHECK(!gpu.meshHandleAt(meshB.index).valid());
        CYVEYL_CHECK(gpu.meshAssetSnapshot(meshB) == nullptr);
        CYVEYL_CHECK(gpu.meshHeader(meshB) == nullptr);
        CYVEYL_CHECK(!gpu.addInstance({meshB, kMiddle, {}, {1, 1, 1}, matBlue}).hasValue());
        CYVEYL_CHECK(gpu.meshCount() == 3u);     // the slot stays
        CYVEYL_CHECK(gpu.liveMeshCount() == 2u); // the mesh does not
        CYVEYL_CHECK(gpu.isMeshAlive(meshA) && gpu.isMeshAlive(meshC));
        const auto removed = shoot(gpu);
        std::printf("[Lifecycle] removeMesh(B): %u pixels differ from the scene without B\n",
                    differingPixelsIn(removed, withoutB, 0u, kW));
        CYVEYL_CHECK(removed == withoutB);

        // D, with B's bytes, takes B's slot under another generation: the image of A, B, C.
        const scene::MeshHandle meshD = gpu.uploadAsset(assetB, "Lifecycle.D").takeValue();
        CYVEYL_CHECK(meshD.index == meshB.index);
        CYVEYL_CHECK(meshD.generation != meshB.generation);
        CYVEYL_CHECK(gpu.isMeshAlive(meshD) && !gpu.isMeshAlive(meshB));
        CYVEYL_CHECK(gpu.meshUid(meshD) != 0ull);
        CYVEYL_CHECK(gpu.meshCount() == 3u && gpu.liveMeshCount() == 3u);
        instB = place(gpu, meshD, kMiddle, matBlue);
        CYVEYL_CHECK(shoot(gpu) == full);

        // The ray-tracing scene follows the slot: B's BLAS goes, D gets its own.
        if (device->capabilities().hasRayQuery) {
            // Hybrid images change from frame to frame (one noisy sample per pixel): compared by
            // their mean difference, against that of two images of the same scene.
            constexpr u32 m0 = kW * 2u / 5u;
            constexpr u32 m1 = kW * 3u / 5u;
            const auto hybridFull = shoot(gpu, renderer::RenderMode::Hybrid);
            const auto hybridFull2 = shoot(gpu, renderer::RenderMode::Hybrid);
            const double noise = meanDifferenceIn(hybridFull, hybridFull2, 0u, kW);
            const double noiseMiddle = meanDifferenceIn(hybridFull, hybridFull2, m0, m1);
            CYVEYL_CHECK(gpu.removeInstance(instB));
            CYVEYL_CHECK(gpu.removeMesh(meshD));
            const auto hybridWithout = shoot(gpu, renderer::RenderMode::Hybrid);
            const double goneMiddle = meanDifferenceIn(hybridFull, hybridWithout, m0, m1);
            CYVEYL_CHECK(goneMiddle > 3.0 * noiseMiddle);
            const scene::MeshHandle meshE = gpu.uploadAsset(assetB, "Lifecycle.E").takeValue();
            CYVEYL_CHECK(meshE.index == meshB.index);
            instB = place(gpu, meshE, kMiddle, matBlue);
            const auto hybridAgain = shoot(gpu, renderer::RenderMode::Hybrid);
            const double again = meanDifferenceIn(hybridAgain, hybridFull, 0u, kW);
            const double againMiddle = meanDifferenceIn(hybridAgain, hybridFull, m0, m1);
            std::printf("[Lifecycle] Hybrid mean difference: frame to frame %.3f (middle %.3f); "
                        "without D, middle %.3f; with E in B's slot %.3f (middle %.3f)\n",
                        noise, noiseMiddle, goneMiddle, again, againMiddle);
            CYVEYL_CHECK(again <= 1.5 * noise + 0.1);
            CYVEYL_CHECK(againMiddle <= 1.5 * noiseMiddle + 0.1);
        }

        // A streamed upload in flight to a mesh that leaves is abandoned.
        {
            const scene::MeshHandle streamed = gpu.uploadAsset(assetC, "Lifecycle.Streamed").takeValue();
            CYVEYL_CHECK(gpu.beginAsyncStreamedMeshUpload(streamed, assetC).hasValue());
            CYVEYL_CHECK(gpu.beginAsyncStreamedMeshUpload(streamed, assetA).hasValue());
            CYVEYL_CHECK(gpu.pendingAsyncUploadCount() == 2u);
            CYVEYL_CHECK(gpu.removeMesh(streamed));
            CYVEYL_CHECK(gpu.pendingAsyncUploadCount() == 0u);
            CYVEYL_CHECK(gpu.pollAsyncMeshUploads() == 0u);
        }

        // A massive batch holds its mesh, its default material and its override materials.
        {
            const u32 matOverride = gpu.addMaterial(black);
            std::vector<scene::CompactInstanceData> crowd(4);
            for (usize i = 0u; i < crowd.size(); ++i) {
                crowd[i].posOffset = {0.0f, 60.0f * static_cast<f32>(i), 0.0f};
            }
            crowd[2].materialOverride = matOverride;
            scene::MassiveInstanceBatchDesc batch{};
            batch.mesh = meshC;
            batch.batchOrigin = {5000.0, 0.0, 0.0};
            batch.materialIndex = matBlue;
            CYVEYL_CHECK(gpu.addMassiveInstanceBatch(batch, crowd).hasValue());
            CYVEYL_CHECK(gpu.removeInstance(instC));
            CYVEYL_CHECK(!gpu.removeMesh(meshC));             // the batch draws it
            CYVEYL_CHECK(!gpu.removeMaterial(matOverride));   // an instance of the batch uses it
            gpu.clearMassiveInstanceBatches();
            CYVEYL_CHECK(gpu.removeMaterial(matOverride));
            const scene::InstanceHandle back = place(gpu, meshC, kRight, matOrange);
            CYVEYL_CHECK(gpu.isInstanceAlive(back));
            CYVEYL_CHECK(shoot(gpu) == full);
        }

        // --- B1: removeMaterial ---------------------------------------------------------------
        {
            const u32 before = gpu.materialCount();
            CYVEYL_CHECK(!gpu.removeMaterial(matBlue)); // B's instance uses it
            CYVEYL_CHECK(gpu.removeInstance(instB));
            CYVEYL_CHECK(gpu.removeMaterial(matBlue));
            CYVEYL_CHECK(!gpu.removeMaterial(matBlue)); // once only
            CYVEYL_CHECK(!gpu.isMaterialAlive(matBlue));
            CYVEYL_CHECK(!gpu.removeMaterial(gpu.materialCount() + 5u));
            CYVEYL_CHECK(gpu.materialCount() == before);
            CYVEYL_CHECK(gpu.liveMaterialCount() == before - 2u); // with matOverride above
            CYVEYL_CHECK(sameMaterial(gpu.materials()[matBlue], scene::GpuMaterial{}));
            gpu.updateMaterial(matBlue, orange); // ignored: no material there
            CYVEYL_CHECK(sameMaterial(gpu.materials()[matBlue], scene::GpuMaterial{}));
            const u32 again = gpu.addMaterial(blue); // the index last freed
            CYVEYL_CHECK(again == matBlue);
            CYVEYL_CHECK(gpu.isMaterialAlive(again));
            instB = place(gpu, gpu.meshHandleAt(meshB.index), kMiddle, again);
            CYVEYL_CHECK(gpu.isInstanceAlive(instB));
            CYVEYL_CHECK(shoot(gpu) == full);
        }

        // --- checkpoint() / rollbackTo() with free slots below the counts ----------------------
        {
            const scene::MeshHandle middleMesh = gpu.meshHandleAt(meshB.index);
            CYVEYL_CHECK(gpu.removeInstance(instB));
            CYVEYL_CHECK(gpu.removeMesh(middleMesh));
            const u32 freeMaterial = gpu.addMaterial(black);
            CYVEYL_CHECK(gpu.removeMaterial(freeMaterial));
            const auto image = shoot(gpu);
            const u32 meshSlots = gpu.meshCount();
            const u32 liveMeshes = gpu.liveMeshCount();
            const u32 materialSlots = gpu.materialCount();
            const u32 liveMaterials = gpu.liveMaterialCount();
            const u32 instanceSlots = gpu.instanceCount();
            const u32 liveInstances = gpu.liveInstanceCount();

            CYVEYL_CHECK(meshSlots == liveMeshes + 2u); // the middle slot and the streamed one

            const scene::GpuSceneCheckpoint cp = gpu.checkpoint();
            // A failed batch load: meshes in the two free slots and one past the end, a material
            // in the free index and one past the end, instances in free and new slots.
            const scene::MeshHandle inFree = gpu.uploadAsset(assetB, "Lifecycle.Load0").takeValue();
            const scene::MeshHandle inFree2 = gpu.uploadAsset(assetA, "Lifecycle.Load1").takeValue();
            const scene::MeshHandle past = gpu.uploadAsset(assetC, "Lifecycle.Load2").takeValue();
            CYVEYL_CHECK(inFree.index == middleMesh.index); // the slot freed last
            CYVEYL_CHECK(inFree2.index < meshSlots);
            CYVEYL_CHECK(past.index == meshSlots);
            const u32 mFree = gpu.addMaterial(blue);
            const u32 mPast = gpu.addMaterial(orange);
            CYVEYL_CHECK(mFree == freeMaterial && mPast == materialSlots);
            const scene::InstanceHandle i0 = place(gpu, inFree, kMiddle, mFree);
            const scene::InstanceHandle i1 = place(gpu, past, {300.0, 0.0, 120.0}, mPast);
            const scene::InstanceHandle i2 = place(gpu, meshA, {300.0, 0.0, -120.0}, mPast);
            CYVEYL_CHECK(shoot(gpu) != image);

            gpu.rollbackTo(cp);
            CYVEYL_CHECK(!gpu.isMeshAlive(inFree) && !gpu.isMeshAlive(inFree2) && !gpu.isMeshAlive(past));
            CYVEYL_CHECK(!gpu.isInstanceAlive(i0) && !gpu.isInstanceAlive(i1) && !gpu.isInstanceAlive(i2));
            CYVEYL_CHECK(!gpu.isMaterialAlive(mFree));
            CYVEYL_CHECK(gpu.isMeshAlive(meshA) && gpu.isMeshAlive(meshC));
            CYVEYL_CHECK(gpu.meshCount() == meshSlots && gpu.liveMeshCount() == liveMeshes);
            CYVEYL_CHECK(gpu.materialCount() == materialSlots && gpu.liveMaterialCount() == liveMaterials);
            CYVEYL_CHECK(gpu.instanceCount() == instanceSlots);
            CYVEYL_CHECK(gpu.liveInstanceCount() == liveInstances);
            CYVEYL_CHECK(shoot(gpu) == image);
            // The freed slots serve again.
            const scene::MeshHandle reload = gpu.uploadAsset(assetB, "Lifecycle.Reload").takeValue();
            CYVEYL_CHECK(reload.index == middleMesh.index && reload.generation != inFree.generation);
            const u32 matAgain = gpu.addMaterial(blue);
            CYVEYL_CHECK(matAgain == freeMaterial);
            instB = place(gpu, reload, kMiddle, matBlue);
            CYVEYL_CHECK(gpu.removeMaterial(matAgain));
            CYVEYL_CHECK(shoot(gpu) == full);
        }

        // --- B2: what the scene keeps of the asset ---------------------------------------------
        {
            const scene::MeshHandle kept =
                gpu.uploadAsset(assetB, "Lifecycle.HostKeeps", scene::MeshCpuData::HostKeeps).takeValue();
            const scene::MeshHandle none =
                gpu.uploadAsset(assetB, "Lifecycle.None", scene::MeshCpuData::None).takeValue();
            CYVEYL_CHECK(gpu.meshAssetSnapshot(kept) == &assetB);
            CYVEYL_CHECK(gpu.meshAssetSnapshot(none) == nullptr);
            CYVEYL_CHECK(gpu.meshAssetSnapshot(meshA) != nullptr && gpu.meshAssetSnapshot(meshA) != &assetA);
            // Same GPU streams whatever is kept: the middle box drawn from either gives `full`.
            const scene::MeshHandle middleMesh = gpu.instanceDesc(instB)->mesh;
            CYVEYL_CHECK(gpu.removeInstance(instB));
            instB = place(gpu, none, kMiddle, matBlue);
            CYVEYL_CHECK(shoot(gpu) == full);
            CYVEYL_CHECK(gpu.removeInstance(instB));
            instB = place(gpu, kept, kMiddle, matBlue);
            CYVEYL_CHECK(shoot(gpu) == full);
            if (device->capabilities().hasRayQuery) {
                // No asset, no BLAS: the mesh is left out of ray tracing, the frame still renders.
                CYVEYL_CHECK(gpu.removeInstance(instB));
                instB = place(gpu, none, kMiddle, matBlue);
                (void)shoot(gpu, renderer::RenderMode::Hybrid);
            }
            CYVEYL_CHECK(gpu.removeInstance(instB));
            instB = place(gpu, middleMesh, kMiddle, matBlue);
            CYVEYL_CHECK(gpu.removeMesh(kept));
            CYVEYL_CHECK(gpu.removeMesh(none));
            CYVEYL_CHECK(shoot(gpu) == full);
        }

        CYVEYL_CHECK(device->waitIdle().isOk());
        gpu.clear();
        (void)instA;
    }

    // =========================================================================================
    // The GPU memory comes back. Everything leaves once so that the scene's per-frame tables
    // (one per frame slot) and the renderer's resources reach their size; then the same scene
    // comes and goes again, and the memory counted by the allocator comes back to its value.
    // =========================================================================================
    {
        scene::GpuScene gpu(*device);
        addSun(gpu);
        struct Loaded {
            scene::MeshHandle a{}, b{}, c{};
            u32 m0 = 0u, m1 = 0u;
            scene::InstanceHandle ia{}, ib{}, ic{};
        };
        const auto load = [&]() {
            Loaded l;
            l.a = gpu.uploadAsset(assetA, "Lifecycle.MemA").takeValue();
            l.b = gpu.uploadAsset(assetB, "Lifecycle.MemB").takeValue();
            l.c = gpu.uploadAsset(assetC, "Lifecycle.MemC").takeValue();
            l.m0 = gpu.addMaterial(orange);
            l.m1 = gpu.addMaterial(blue);
            l.ia = place(gpu, l.a, kLeft, l.m0);
            l.ib = place(gpu, l.b, kMiddle, l.m1);
            l.ic = place(gpu, l.c, kRight, l.m0);
            return l;
        };
        const auto unload = [&](const Loaded& l) {
            CYVEYL_CHECK(gpu.removeInstance(l.ia));
            (void)gpu.removeInstance(l.ib);
            CYVEYL_CHECK(gpu.removeInstance(l.ic));
            CYVEYL_CHECK(gpu.removeMesh(l.a));
            (void)gpu.removeMesh(l.b);
            CYVEYL_CHECK(gpu.removeMesh(l.c));
            CYVEYL_CHECK(gpu.removeMaterial(l.m0));
            CYVEYL_CHECK(gpu.removeMaterial(l.m1));
        };

        // Each frame slot of the scene has its own tables: render through all of them.
        const auto frames = [&]() {
            for (u32 f = 0u; f < scene::GpuScene::kMaxFrameSlots + 1u; ++f) {
                CYVEYL_CHECK(renderer.renderFrame(gpu, cam, rt, rs).isOk());
            }
        };
        // Warm-up: every table and renderer resource reaches the size this scene needs.
        const Loaded warm = load();
        frames();
        const auto warmImage = shoot(gpu);
        unload(warm);
        frames();
        const rhi::DeviceMemoryStats empty = settle();
        CYVEYL_CHECK(gpu.liveMeshCount() == 0u && gpu.liveMaterialCount() == 0u &&
                     gpu.liveInstanceCount() == 0u);

        const Loaded again = load();
        CYVEYL_CHECK(gpu.meshCount() == 3u && gpu.materialCount() == 2u); // free slots reused
        CYVEYL_CHECK(shoot(gpu) == warmImage); // other slot order, same image
        frames();
        const rhi::DeviceMemoryStats loaded = settle();
        CYVEYL_CHECK(gpu.removeInstance(again.ib));
        CYVEYL_CHECK(gpu.removeMesh(again.b));
        frames();
        const rhi::DeviceMemoryStats withoutB = settle();
        unload(again);
        frames();
        const rhi::DeviceMemoryStats emptyAgain = settle();
        std::printf("[Lifecycle] GPU memory: empty %llu B in %llu allocations, loaded %llu B / %llu, "
                    "without B %llu B / %llu, empty again %llu B / %llu\n",
                    static_cast<unsigned long long>(empty.allocationBytes),
                    static_cast<unsigned long long>(empty.allocationCount),
                    static_cast<unsigned long long>(loaded.allocationBytes),
                    static_cast<unsigned long long>(loaded.allocationCount),
                    static_cast<unsigned long long>(withoutB.allocationBytes),
                    static_cast<unsigned long long>(withoutB.allocationCount),
                    static_cast<unsigned long long>(emptyAgain.allocationBytes),
                    static_cast<unsigned long long>(emptyAgain.allocationCount));
        CYVEYL_CHECK(empty.allocationCount != 0ull);
        CYVEYL_CHECK(loaded.allocationBytes > empty.allocationBytes);
        CYVEYL_CHECK(withoutB.allocationBytes < loaded.allocationBytes);
        CYVEYL_CHECK(withoutB.allocationCount + 6u == loaded.allocationCount); // B's six streams
        CYVEYL_CHECK(emptyAgain.allocationBytes == empty.allocationBytes);
        CYVEYL_CHECK(emptyAgain.allocationCount == empty.allocationCount);
        gpu.clear();
    }

    // =========================================================================================
    // RHI B8: the handle of an instance that left never names a later one, whatever made it leave.
    // =========================================================================================
    {
        scene::GpuScene gpu(*device);
        const scene::MeshHandle mesh = gpu.uploadAsset(assetA, "Lifecycle.Handles").takeValue();
        const scene::InstanceHandle first = place(gpu, mesh, kLeft, 0u);
        const auto empty = gpu.checkpoint();
        const scene::InstanceHandle rolledBack = place(gpu, mesh, kRight, 0u);
        gpu.rollbackTo(empty);
        CYVEYL_CHECK(gpu.isInstanceAlive(first) && !gpu.isInstanceAlive(rolledBack));
        const scene::InstanceHandle after = place(gpu, mesh, kRight, 0u);
        CYVEYL_CHECK(after.index == rolledBack.index); // the same slot
        CYVEYL_CHECK(!gpu.isInstanceAlive(rolledBack));
        CYVEYL_CHECK(!gpu.removeInstance(rolledBack));
        CYVEYL_CHECK(gpu.isInstanceAlive(after));

        CYVEYL_CHECK(device->waitIdle().isOk());
        gpu.clear();
        CYVEYL_CHECK(!gpu.isInstanceAlive(first) && !gpu.isInstanceAlive(after));
        const scene::MeshHandle next = gpu.uploadAsset(assetB, "Lifecycle.Handles2").takeValue();
        const scene::InstanceHandle newFirst = place(gpu, next, kLeft, 0u);
        const scene::InstanceHandle newSecond = place(gpu, next, kRight, 0u);
        CYVEYL_CHECK(newFirst.index == first.index && newSecond.index == after.index);
        CYVEYL_CHECK(!gpu.removeInstance(first) && !gpu.removeInstance(after));
        CYVEYL_CHECK(gpu.isInstanceAlive(newFirst) && gpu.isInstanceAlive(newSecond));
        CYVEYL_CHECK(gpu.liveInstanceCount() == 2u);
        CYVEYL_CHECK(device->waitIdle().isOk());
        gpu.clear();
    }

    device->destroyTexture(target);
    renderer.shutdown();
    shaderSys.clear();
    CYVEYL_CHECK(device->waitIdle().isOk());
    const u64 valErrors = device->validationErrorCount();
    const u64 valWarnings = device->validationWarningCount();
    CYVEYL_CHECK(valErrors == 0ull);
    CYVEYL_CHECK(valWarnings == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl Scene Lifecycle Regression FAILED (%d checks)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl Scene Lifecycle Regression PASSED (0 validation errors, 0 warnings)\n");
    return 0;
}
