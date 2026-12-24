// The level of detail chosen per cluster on the GPU (GpuScene::setMeshDetailPixels,
// ClusterLod.slang):
//  * the clusters are the cut cyprisme::selectDagCut makes on the CPU, at every distance, whatever the
//    scale of the instance; fewer when it is far; never more than GpuScene::totalClusterTasks() says;
//  * a forced level, a material slot, and a mesh that has no levels are kept;
//  * the image keeps its outline and its shadows, in the raster modes and in stereo;
//  * without a pass to write the list, the visibility pipeline refuses the scene;
//  * the room for the visible clusters grows until none is dropped.
#include "RenderFixture.h"

#include <cyprisme/runtime/DagSelector.h>

#include <cstring>
#include <map>
#include <set>

using namespace cyveyl;

namespace {

constexpr u32 kW = 256u;
constexpr u32 kH = 192u;

// A fine sphere of radius 100 (slot 1) and, apart, a small box (slot 0): nothing to simplify there
[[nodiscard]] cyprisme::RawMesh makeSphereAndBox() {
    constexpr u32 kStacks = 96u;
    constexpr u32 kSlices = 128u;
    constexpr f32 kPi = 3.14159265f;
    cyprisme::RawMesh m = test::makeBox(40.0f, 40.0f, 40.0f);
    for (cyskalyr::Vec3& p : m.positions) {
        p.y += 150.0f;
    }
    const u32 boxIndices = static_cast<u32>(m.indices.size());
    const u32 base = static_cast<u32>(m.positions.size());
    for (u32 i = 0u; i <= kStacks; ++i) {
        const f32 phi = kPi * static_cast<f32>(i) / kStacks;
        for (u32 j = 0u; j <= kSlices; ++j) {
            const f32 theta = 2.0f * kPi * static_cast<f32>(j) / kSlices;
            const cyskalyr::Vec3 n{-std::sin(phi) * std::sin(theta), std::sin(phi) * std::cos(theta),
                                   std::cos(phi)};
            m.positions.push_back({n.x * 100.0f, n.y * 100.0f - 120.0f, n.z * 100.0f});
            m.normals.push_back(n);
            m.uv0.push_back({static_cast<f32>(j) / kSlices, static_cast<f32>(i) / kStacks});
        }
    }
    for (u32 i = 0u; i < kStacks; ++i) {
        for (u32 j = 0u; j < kSlices; ++j) {
            const u32 a = base + i * (kSlices + 1u) + j;
            const u32 b = a + kSlices + 1u;
            for (const u32 index : {a, b, b + 1u, a, b + 1u, a + 1u}) {
                m.indices.push_back(index);
            }
        }
    }
    m.materials.push_back({"Sphere", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    m.submeshes.push_back({1u, boxIndices, static_cast<u32>(m.indices.size()) - boxIndices});
    return m;
}

using Clusters = std::multiset<u32>; // meshlets of one instance

class Lods {
  public:
    explicit Lods(test::RenderFixture& fixture) : fx(fixture) {
        cyprisme::CookSettings cfg{};
        cfg.buildClusterDag = true;
        cfg.targetPageSizeBytes = 32u * 1024u;
        asset = cyprisme::cookMesh(makeSphereAndBox(), cfg).takeValue().asset;
        u32 flat = 0u;
        for (const auto& page : asset.pages) {
            firstOfPage[page.pageIndex] = flat;
            for (const auto& meshlet : page.meshlets) {
                slotOf.push_back(meshlet.materialIndex);
            }
            flat += static_cast<u32>(page.meshlets.size());
        }
        for (const auto& node : asset.dagNodes) {
            finest += node.lodLevel == 0u ? 1u : 0u;
            finestOfBox += node.lodLevel == 0u && slotOf[firstOfPage[node.pageIndex] + node.childOffset] == 0u;
        }
        camera.setPerspective(0.8f, kW, kH, 10.0f);
    }

    // What the GPU listed for the last frame, by instance
    [[nodiscard]] std::map<u32, Clusters> listed(scene::GpuScene& scene) {
        const u64 bytes = (u64{scene.totalClusterTasks()} + 1ull) * sizeof(scene::GpuClusterTask);
        rhi::BufferDesc bd{};
        bd.size = bytes;
        bd.usage = rhi::BufferUsage::TransferDst;
        bd.memory = rhi::MemoryUsage::GpuToCpu;
        bd.debugName = "ClusterLod.Readback";
        const rhi::BufferHandle readback = fx.device().createBuffer(bd).takeValue();
        auto cmd = fx.device().beginCommandList(rhi::QueueType::Graphics).takeValue();
        cmd->copyBuffer(scene.clusterTasksBuffer(), readback, bytes);
        fx.check(fx.device().submitAndWait(std::move(cmd)).isOk(), "copy of the list");
        std::vector<scene::GpuClusterTask> tasks(scene.totalClusterTasks() + 1u);
        fx.check(fx.device().readBuffer(readback, tasks.data(), bytes).isOk(), "readBuffer");
        fx.device().destroyBuffer(readback);
        const u32 count = tasks[0].instanceIndex;
        fx.check(count <= scene.totalClusterTasks(), "more clusters than totalClusterTasks()");
        std::map<u32, Clusters> out;
        for (u32 i = 1u; i <= std::min(count, scene.totalClusterTasks()); ++i) {
            out[tasks[i].instanceIndex].insert(tasks[i].meshletIndex);
        }
        return out;
    }

    // The cut of the CPU, seen from `local`
    [[nodiscard]] Clusters expected(const cyskalyr::Vec3& local, f32 pixels, u32 slot = kInvalidIndex) const {
        cyprisme::DagViewParams view{};
        view.cameraLocalPos = local;
        view.projectionScale = camera.projectionScale();
        view.maxErrorPixels = pixels;
        cyprisme::DagSelectionScratch scratch;
        cyprisme::selectDagCut(asset, view, scratch);
        Clusters out;
        for (const auto& ref : scratch.selectedClusters) {
            const u32 flat = firstOfPage.at(ref.pageIndex) + ref.localMeshletIndex;
            if (slot == kInvalidIndex || slotOf[flat] == slot) {
                out.insert(flat);
            }
        }
        return out;
    }

    test::RenderFixture& fx;
    cyprisme::CyprismeAsset asset;
    std::map<u32, u32> firstOfPage;
    std::vector<u32> slotOf;
    u32 finest = 0u;
    u32 finestOfBox = 0u;
    scene::Camera camera;
};

void cutOfTheCpu(test::RenderFixture& fx) {
    Lods t(fx);
    std::printf("[ClusterLod] mesh: %zu clusters, %u of the finest level, %zu pages\n",
                t.asset.dagNodes.size(), t.finest, t.asset.pages.size());
    fx.check(t.asset.maxLodLevel >= 2u && t.asset.pages.size() > 2u && t.finestOfBox > 0u, "the mesh of the test");
    scene::GpuScene scene(fx.device());
    const auto mesh = scene.uploadAsset(t.asset, "Mesh").takeValue();
    const auto rs = test::plainSettings(renderer::RenderMode::RasterPure);

    const auto alone = scene.addInstance({mesh, {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, 0u}).takeValue();
    t.camera.lookAt({-700.0, 30.0, 90.0}, {0.0, 0.0, 0.0});
    (void)fx.shoot(scene, t.camera, rs);
    fx.check(scene.meshDetailPixels() == 0.0f && scene.totalClusterTasks() == t.finest, "off by default");
    fx.check(t.listed(scene)[0].size() == t.finest, "off: the finest level");

    for (const f32 pixels : {1.0f, 4.0f}) {
        scene.setMeshDetailPixels(pixels);
        usize before = t.asset.dagNodes.size();
        for (const f64 far : {150.0, 400.0, 900.0, 2500.0, 8000.0, 40000.0}) {
            t.camera.lookAt({-far, 30.0, 90.0}, {0.0, 0.0, 0.0});
            (void)fx.shoot(scene, t.camera, rs);
            auto got = t.listed(scene);
            const Clusters want = t.expected({static_cast<f32>(-far), 30.0f, 90.0f}, pixels);
            std::printf("[ClusterLod] %g pixels, from %g cm: %zu clusters, CPU %zu\n",
                        static_cast<double>(pixels), far, got[0].size(), want.size());
            fx.check(got.size() == 1u && got[0] == want, "another cut than the CPU's");
            fx.check(got[0].size() <= before, "more clusters from farther");
            before = got[0].size();
        }
        fx.check(before < t.finest / 4u, "from far, as many clusters as from near");
    }
    scene.removeInstance(alone);

    // Several instances at once: moved and scaled; one slot; a slot and those after it; a forced level;
    // a mesh without levels
    scene.setMeshDetailPixels(1.0f);
    const auto box = scene.uploadAsset(test::cookBox(20.0f, 20.0f, 20.0f), "Box").takeValue();
    const cyskalyr::DVec3 eye{-900.0, 0.0, 200.0};
    t.camera.lookAt(eye, {0.0, 0.0, 0.0});
    struct Case {
        const char* name;
        scene::InstanceDesc desc;
        Clusters want;
    };
    std::vector<Case> cases;
    const auto add = [&](const char* name, scene::InstanceDesc desc, Clusters want) {
        cases.push_back({name, desc, std::move(want)});
    };
    const auto from = [&](const cyskalyr::DVec3& at, f64 scale) {
        return cyskalyr::Vec3{static_cast<f32>((eye.x - at.x) / scale), static_cast<f32>((eye.y - at.y) / scale),
                              static_cast<f32>((eye.z - at.z) / scale)};
    };
    const cyskalyr::Vec3 one{1.0f, 1.0f, 1.0f};
    add("moved", {mesh, {500.0, 300.0, 0.0}, {}, one, 0u}, t.expected(from({500.0, 300.0, 0.0}, 1.0), 1.0f));
    add("three times larger", {mesh, {2500.0, -400.0, 0.0}, {}, {3.0f, 3.0f, 3.0f}, 0u},
        t.expected(from({2500.0, -400.0, 0.0}, 3.0), 1.0f));
    scene::InstanceDesc slot{mesh, {0.0, -300.0, 0.0}, {}, one, 0u};
    slot.materialSlot = 0u;
    add("slot 0", slot, t.expected(from({0.0, -300.0, 0.0}, 1.0), 1.0f, 0u));
    slot.materialSlot = 1u;
    add("slot 1", slot, t.expected(from({0.0, -300.0, 0.0}, 1.0), 1.0f, 1u));
    slot.materialSlot = 0u;
    slot.alsoSlotsFrom = 1u;
    add("slot 0 and those from 1", slot, t.expected(from({0.0, -300.0, 0.0}, 1.0), 1.0f));
    scene::InstanceDesc forced{mesh, {3000.0, 0.0, 0.0}, {}, one, 0u};
    forced.forcedLodLevel = 0u;
    Clusters level0;
    for (const auto& node : t.asset.dagNodes) {
        if (node.lodLevel == 0u) {
            level0.insert(t.firstOfPage.at(node.pageIndex) + node.childOffset);
        }
    }
    add("level 0 forced", forced, level0);
    add("no levels", {box, {0.0, 500.0, 0.0}, {}, one, 0u}, Clusters{0u});
    std::map<u32, const Case*> byIndex;
    for (const Case& c : cases) {
        byIndex[scene.addInstance(c.desc).takeValue().index] = &c;
    }
    (void)fx.shoot(scene, t.camera, rs);
    auto got = t.listed(scene);
    for (const auto& [index, c] : byIndex) {
        std::printf("[ClusterLod] %s: %zu clusters, expected %zu\n", c->name, got[index].size(), c->want.size());
        fx.check(!c->want.empty() && got[index] == c->want, std::string(c->name) + ": other clusters");
    }

    // Off again: the list of the CPU
    scene.setMeshDetailPixels(0.0f);
    (void)fx.shoot(scene, t.camera, rs);
    fx.check(t.listed(scene)[byIndex.begin()->first].size() == t.finest, "off again: the finest level");

    // Nobody to write the list: refused rather than read
    scene.setMeshDetailPixels(1.0f);
    fx.check(scene.syncToGpu(t.camera, 1u).isOk(), "syncToGpu");
    renderer::VisibilityBufferPipeline pipeline;
    const std::filesystem::path shaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
    fx.check(pipeline.initialize(fx.device(), fx.shaders(), shaders, std::filesystem::path(CYVEYL_SHADER_BINARY_DIR)).isOk(),
             "pipeline");
    graph::RenderGraph rg;
    renderer::VisibilityPassOutputs out{};
    fx.check(pipeline.addPasses(rg, scene, {kW, kH}, {}, out).code == StatusCode::InvalidArgument,
             "a list nobody writes was accepted");
    pipeline.shutdown();
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

void sameImage(test::RenderFixture& fx) {
    Lods t(fx);
    scene::GpuScene scene(fx.device());
    const auto mesh = scene.uploadAsset(t.asset, "Mesh").takeValue();
    const auto ground = scene.uploadAsset(test::cookBox(1500.0f, 1500.0f, 5.0f), "Ground").takeValue();
    const u32 grey = scene.addMaterial(scene::MaterialBuilder{}.roughness(1.0f).build());
    (void)scene.addInstance({ground, {0.0, 0.0, -205.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
    (void)scene.addInstance({mesh, {0.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, grey});
    scene::LightDesc sun{};
    sun.direction = {0.0f, 0.0f, 1.0f};
    scene.addLight(sun);
    t.camera.lookAt({-1100.0, 0.0, 300.0}, {0.0, 0.0, -50.0});
    for (const auto mode : {renderer::RenderMode::RasterPure, renderer::RenderMode::RasterForward}) {
        for (const bool vsm : {false, true}) {
            for (const bool mesh_ : {false, true}) {
                renderer::RenderSettings rs = test::plainSettings(mode);
                rs.enableVirtualShadowMaps = vsm;
                rs.preferMeshShaders = mesh_;
                rs.enableHizOcclusionCull = true;
                rs.enableTwoPassHizCulling = true;
                const auto shoot = [&](f32 pixels) {
                    scene.setMeshDetailPixels(pixels);
                    fx.renderer().resetTemporalHistory();
                    (void)fx.shoot(scene, t.camera, rs);
                    return fx.shoot(scene, t.camera, rs);
                };
                const test::HdrImage whole = shoot(0.0f);
                const u32 all = fx.renderer().readClusterCullStats().visibleClusters;
                const test::HdrImage chosen = shoot(1.0f);
                const u32 few = fx.renderer().readClusterCullStats().visibleClusters;
                usize outline = 0u;
                for (usize i = 0u; i < whole.pixels.size(); ++i) {
                    outline += (whole.pixels[i].surface > 0.5f) != (chosen.pixels[i].surface > 0.5f) ? 1u : 0u;
                }
                const usize colour = test::differingPixels(whole, chosen, 0.1f);
                const std::string how = std::string(test::modeName(mode)) + (vsm ? ", VSM" : ", atlas") +
                                        (mesh_ ? ", mesh shaders" : ", indirect draws");
                std::printf("[ClusterLod] %s: %u then %u clusters drawn, %zu pixels of the outline and %zu "
                            "of the colour differ\n",
                            how.c_str(), all, few, outline, colour);
                fx.check(few > 0u && few < all, how + ": not fewer clusters");
                // One pixel of error: the borders of the sphere (about 60 pixels wide) and of its shadow
                fx.check(outline <= 20u && colour <= 200u, how + ": another image");
            }
        }
    }

    // Rays meet the finest level: the image they start from is made of it too
    if (fx.device().capabilities().hasRayQuery) {
        scene.setMeshDetailPixels(4.0f);
        fx.renderer().resetTemporalHistory();
        (void)fx.shoot(scene, t.camera, test::plainSettings(renderer::RenderMode::Hybrid));
        usize clusters = 0u;
        for (const auto& [index, listed] : t.listed(scene)) {
            clusters += listed.size();
        }
        std::printf("[ClusterLod] Hybrid: %zu clusters, %u of the finest level and the ground\n", clusters, t.finest);
        fx.check(clusters == t.finest + 1u, "Hybrid: not the finest level");
    }

    const auto& caps = fx.device().capabilities();
    if (caps.hasMultiview && caps.maxMultiviewViewCount >= 2u) {
        rhi::TextureDesc td{};
        td.extent = {kW, kH, 1u};
        td.arrayLayers = 2u;
        td.dimension = rhi::TextureDimension::Tex2D;
        td.format = rhi::Format::RGBA8_UNORM;
        td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc | rhi::TextureUsage::ColorAttachment;
        td.debugName = "ClusterLod.Stereo";
        const auto target = fx.device().createTexture(td).takeValue();
        rhi::BufferDesc bd{};
        bd.size = u64{kW} * kH * 8ull;
        bd.usage = rhi::BufferUsage::TransferDst;
        bd.memory = rhi::MemoryUsage::GpuToCpu;
        const auto readback = fx.device().createBuffer(bd).takeValue();
        scene::Camera left = t.camera;
        scene::Camera right = t.camera;
        left.lookAt({-1100.0, -4.0, 300.0}, {0.0, 0.0, -50.0});
        right.lookAt({-1100.0, 4.0, 300.0}, {0.0, 0.0, -50.0});
        renderer::StereoRenderTargetDesc st{};
        st.colorTargetArray = target;
        st.eyeExtent = {kW, kH};
        st.format = td.format;
        st.finalLayout = rhi::TextureLayout::TransferSrc;
        for (const auto mode : {renderer::RenderMode::RasterPure, renderer::RenderMode::RasterForward}) {
            const auto shoot = [&](f32 pixels) {
                scene.setMeshDetailPixels(pixels);
                fx.renderer().resetTemporalHistory();
                fx.check(fx.renderer().renderStereoFrame(scene, left, right, st, test::plainSettings(mode)).isOk(),
                         "renderStereoFrame");
                fx.check(fx.device().waitIdle().isOk(), "waitIdle");
                auto cmd = fx.device().beginCommandList(rhi::QueueType::Graphics).takeValue();
                for (u32 eye = 0u; eye < 2u; ++eye) {
                    rhi::BufferTextureCopyRegion region{};
                    region.textureExtent = {kW, kH, 1u};
                    region.baseArrayLayer = eye;
                    region.bufferOffset = u64{eye} * kW * kH * 4ull;
                    cmd->copyTextureToBuffer(target, rhi::TextureLayout::TransferSrc, readback, region);
                }
                fx.check(fx.device().submitAndWait(std::move(cmd)).isOk(), "copy of the eyes");
                std::vector<u8> bytes(bd.size);
                fx.check(fx.device().readBuffer(readback, bytes.data(), bd.size).isOk(), "readBuffer");
                return bytes;
            };
            const std::vector<u8> whole = shoot(0.0f);
            const std::vector<u8> chosen = shoot(1.0f);
            const u32 total = scene.totalClusterTasks();
            usize listed = 0u;
            for (const auto& [index, clusters] : t.listed(scene)) {
                listed += clusters.size();
            }
            u32 differ[2] = {0u, 0u};
            u32 lit[2] = {0u, 0u};
            for (usize i = 0u; i < whole.size(); i += 4u) {
                const usize eye = i / (whole.size() / 2u);
                int most = 0;
                for (usize c = 0u; c < 3u; ++c) {
                    most = std::max(most, std::abs(int{whole[i + c]} - int{chosen[i + c]}));
                }
                differ[eye] += most > 24 ? 1u : 0u;
                lit[eye] += whole[i] != whole[0] ? 1u : 0u;
            }
            std::printf("[ClusterLod] stereo %s: %zu clusters of at most %u, %u and %u pixels differ\n",
                        test::modeName(mode), listed, total, differ[0], differ[1]);
            const std::string how = std::string("stereo ") + test::modeName(mode);
            fx.check(lit[0] > 1000u && lit[1] > 1000u, how + ": an empty image");
            fx.check(listed > 0u && listed < t.finest, how + ": not fewer clusters");
            fx.check(differ[0] <= 200u && differ[1] <= 200u, how + ": another image");
        }
        fx.device().destroyBuffer(readback);
        fx.device().destroyTexture(target);
    }
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

void roomGrows(test::RenderFixture& fx) {
    Lods t(fx);
    scene::GpuScene scene(fx.device());
    const auto mesh = scene.uploadAsset(t.asset, "Mesh").takeValue();
    t.camera.lookAt({-900.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    renderer::RenderSettings rs = test::plainSettings(renderer::RenderMode::RasterPure);
    rs.enableShadows = false;
    const u32 initial = fx.renderer().visibilityPipeline().maxClusters();
    // Above the room there is, below what is reserved ahead, then above that too
    u32 placed = 0u;
    for (const u32 clusters : {initial + initial / 4u, 1048576u + 65536u}) {
        for (; u64{placed} * t.finest < clusters; ++placed) {
            const f64 y = static_cast<f64>(placed % 64u) * 6.0 - 190.0;
            const f64 z = static_cast<f64>(placed / 64u % 64u) * 6.0 - 190.0;
            (void)scene.addInstance({mesh, {static_cast<f64>(placed / 4096u) * 9.0, y, z}, {}, {0.02f, 0.02f, 0.02f}, 0u});
        }
        const bool ahead = scene.meshDetailPixels() == 0.0f && u64{placed} * t.finest <= 1048576ull;
        renderer::ClusterCullStats first{};
        renderer::ClusterCullStats last{};
        for (u32 f = 0u; f < 8u; ++f) {
            (void)fx.shoot(scene, t.camera, rs);
            last = fx.renderer().readClusterCullStats();
            if (f == 0u) {
                first = last;
            }
        }
        std::printf("[ClusterLod] %u clusters: first frame %u drawn and %u dropped, then %u and %u, room %u\n",
                    scene.totalClusterTasks(), first.visibleClusters, first.droppedClusters,
                    last.visibleClusters, last.droppedClusters, fx.renderer().visibilityPipeline().maxClusters());
        fx.check(last.droppedClusters == 0u && last.visibleClusters > initial, "clusters are still dropped");
        fx.check(!ahead || first.droppedClusters == 0u, "dropped in the first frame");
    }
    // The same scene with levels
    scene.setMeshDetailPixels(1.0f);
    (void)fx.shoot(scene, t.camera, rs);
    const auto few = fx.renderer().readClusterCullStats();
    std::printf("[ClusterLod] with levels of detail: %u clusters\n", few.visibleClusters);
    fx.check(few.visibleClusters > 0u && few.visibleClusters < initial && few.droppedClusters == 0u,
             "the levels of detail of a crowd");
    scene.clear();
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("ClusterLod", kW, kH);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    cutOfTheCpu(fx);
    sameImage(fx);
    roomGrows(fx);
    return fx.finish();
}
