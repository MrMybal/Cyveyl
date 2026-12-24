// The skinning of animated meshes (SkeletalRefitPipeline) beyond the image of
// SkinnedRasterRegression. The test watches some Vulkan entry points through volk's global function
// pointers, the ones Cyveyl calls.
//  * RHI B17: what the skinning passes write is made visible to the frames submitted next, in
//    every stage, and to the host.
//  * shutdown() while the GPU still skins destroys nothing it uses (nor does the streaming's).
//  * RHI B19: a mesh is no longer skinned: its memory comes back, the others go on.
//  * RHI B3: the scene replaces the geometry of a skinned mesh (streaming, reload): the new one is
//    skinned, nothing reads the buffers of the old one. Evaluations that fail do not bring the
//    ring of buffers back to the one on screen.
//  * RHI O2: all the characters of a frame in one call: one submission to skin them, one to refit
//    their BLAS, no wait; one that fails does not stop the others.
#include <volk.h>

#include "RenderFixture.h"

#include <cyprisme/cook/Writer.h>
#include <cyprisme/runtime/DynamicRefit.h>
#include <cyprisme/runtime/Reader.h>

#include <chrono>
#include <map>
#include <vector>

using namespace cyveyl;

namespace {

// Commands of each command buffer, in order: a dispatch, or a barrier's scopes merged.
struct Recorded {
    bool dispatch = false;
    VkPipelineStageFlags2 srcStage = 0u, dstStage = 0u;
    VkAccessFlags2 srcAccess = 0u, dstAccess = 0u;
};
std::map<VkCommandBuffer, std::vector<Recorded>> gCommands;
PFN_vkCmdDispatch gDispatch = nullptr;
PFN_vkCmdPipelineBarrier2 gBarrier = nullptr;

VKAPI_ATTR void VKAPI_CALL watchDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
    Recorded r{};
    r.dispatch = true;
    gCommands[cmd].push_back(r);
    gDispatch(cmd, x, y, z);
}
VKAPI_ATTR void VKAPI_CALL watchBarrier(VkCommandBuffer cmd, const VkDependencyInfo* info) {
    // Global barriers only: the buffers written here are read through their device address.
    for (uint32_t i = 0u; i < info->memoryBarrierCount; ++i) {
        const VkMemoryBarrier2& b = info->pMemoryBarriers[i];
        gCommands[cmd].push_back(
            {false, b.srcStageMask, b.dstStageMask, b.srcAccessMask, b.dstAccessMask});
    }
    gBarrier(cmd, info);
}

u32 gWaits = 0u;
u32 gSubmits = 0u;
PFN_vkWaitSemaphores gWait = nullptr;
PFN_vkQueueSubmit2 gSubmit = nullptr;
VKAPI_ATTR VkResult VKAPI_CALL watchWait(VkDevice device, const VkSemaphoreWaitInfo* info,
                                         uint64_t timeout) {
    ++gWaits;
    return gWait(device, info, timeout);
}
VKAPI_ATTR VkResult VKAPI_CALL watchSubmit(VkQueue queue, uint32_t count,
                                           const VkSubmitInfo2* submits, VkFence fence) {
    ++gSubmits;
    return gSubmit(queue, count, submits, fence);
}

PFN_vkBeginCommandBuffer gBegin = nullptr;
bool gFailBegin = false;
VKAPI_ATTR VkResult VKAPI_CALL failingBegin(VkCommandBuffer cmd,
                                            const VkCommandBufferBeginInfo* info) {
    return gFailBegin ? VK_ERROR_OUT_OF_DEVICE_MEMORY : gBegin(cmd, info);
}

// Boxes (one in the other) whose vertices all follow bone 1.
cyprisme::CyprismeAsset cookSkinnedBox(f32 half, u32 boxes = 1u) {
    cyprisme::RawMesh m = test::makeBox(half, half, half);
    for (u32 b = 1u; b < boxes; ++b) {
        const f32 size = half * (1.0f - 0.1f * static_cast<f32>(b));
        const cyprisme::RawMesh inner = test::makeBox(size, size, size);
        const u32 base = static_cast<u32>(m.positions.size());
        m.positions.insert(m.positions.end(), inner.positions.begin(), inner.positions.end());
        m.normals.insert(m.normals.end(), inner.normals.begin(), inner.normals.end());
        m.uv0.insert(m.uv0.end(), inner.uv0.begin(), inner.uv0.end());
        for (const u32 i : inner.indices) {
            m.indices.push_back(base + i);
        }
    }
    m.submeshes[0].indexCount = static_cast<u32>(m.indices.size());
    cyprisme::SkeletonBone root{};
    root.name = "Root";
    root.parentIndex = -1;
    cyprisme::SkeletonBone bone{};
    bone.name = "Box";
    bone.parentIndex = 0;
    m.skeleton = {root, bone};
    for (usize i = 0u; i < m.positions.size(); ++i) {
        m.skinBoneIndices.push_back({1u, 0u, 0u, 0u});
        m.skinBoneWeights.push_back({1.0f, 0.0f, 0.0f, 0.0f});
    }
    cyprisme::CookSettings cfg{};
    cfg.dynamicPositions = true;
    cfg.buildClusterDag = false;
    return cyprisme::cookMesh(m, cfg).takeValue().asset;
}

std::vector<cyskalyr::Mat4> pose(f32 x) {
    return {cyskalyr::Mat4::identity(),
            cyskalyr::Mat4::fromTRS({x, 0.0f, 0.0f}, cyskalyr::Quat{}, {1.0f, 1.0f, 1.0f})};
}

// RHI B17
void visibleToTheFrames(test::RenderFixture& fx, scene::SkeletalRefitPipeline& skin) {
    scene::GpuScene scene(fx.device());
    const auto mesh = scene.uploadAsset(cookSkinnedBox(20.0f), "Skinned").takeValue();
    fx.check(skin.registerSkinnedMesh(scene, mesh).isOk(), "registerSkinnedMesh");
    gCommands.clear();
    fx.check(skin.evaluateAndRefit(scene, nullptr, mesh, pose(5.0f)).isOk(), "evaluateAndRefit");
    usize lists = 0u;
    for (const auto& [cmd, commands] : gCommands) {
        usize last = commands.size();
        for (usize i = 0u; i < commands.size(); ++i) {
            last = commands[i].dispatch ? i : last;
        }
        if (last == commands.size()) {
            continue; // no dispatch
        }
        ++lists;
        bool toFrames = false;
        bool toHost = false; // the refitted bounds are in host memory
        for (usize i = last + 1u; i < commands.size(); ++i) {
            const Recorded& b = commands[i];
            const bool writes =
                (b.srcStage & (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)) != 0u &&
                (b.srcAccess & (VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0u;
            toFrames = toFrames || (writes && (b.dstStage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) &&
                                    (b.dstAccess & VK_ACCESS_2_MEMORY_READ_BIT));
            toHost = toHost || (writes && (b.dstStage & VK_PIPELINE_STAGE_2_HOST_BIT) &&
                                (b.dstAccess &
                                 (VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT)));
        }
        fx.check(toFrames, "the skinned mesh is not made visible to the next frame");
        fx.check(toHost, "the refitted bounds are not made visible to the host");
    }
    fx.check(lists > 0u, "no skinning pass was recorded");
}

// shutdown() right after an evaluation: the validation layer reports a pipeline destroyed while a
// command list uses it.
void shutdownWhileSkinning(test::RenderFixture& fx, scene::SkeletalRefitPipeline& skin) {
    scene::GpuScene scene(fx.device());
    const auto mesh = scene.uploadAsset(cookSkinnedBox(20.0f), "Skinned").takeValue();
    fx.check(skin.registerSkinnedMesh(scene, mesh).isOk(), "registerSkinnedMesh");
    for (u32 i = 0u; i < 3u; ++i) {
        fx.check(skin.evaluateAndRefit(scene, nullptr, mesh, pose(5.0f)).isOk(),
                 "evaluateAndRefit");
    }
    skin.shutdown();
}

// RHI B19
void unregister(test::RenderFixture& fx, scene::SkeletalRefitPipeline& skin) {
    rhi::Device& device = fx.device();
    scene::GpuScene scene(device);
    const auto allocations = [&] {
        fx.check(device.waitIdle().isOk(), "waitIdle");
        device.collectGarbage();
        return device.memoryStats().allocationCount;
    };
    const auto deformedX = [&](scene::MeshHandle mesh) {
        const auto positions = skin.readbackDeformedPositions(mesh);
        f32 most = -1.0e9f;
        for (const cyskalyr::Vec4& p : positions ? positions.value()
                                                 : std::vector<cyskalyr::Vec4>{}) {
            most = std::max(most, p.x);
        }
        return most;
    };
    scene::MeshHandle meshes[3];
    for (u32 i = 0u; i < 3u; ++i) {
        meshes[i] = scene.uploadAsset(cookSkinnedBox(10.0f * static_cast<f32>(i + 1u)), "Skinned")
                        .takeValue();
    }
    const auto instance =
        scene.addInstance({meshes[0], {200.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, 0u}).takeValue();
    scene::Camera camera;
    camera.setPerspective(1.0f, 64u, 64u, 10.0f);
    camera.lookAt({0.0, 0.0, 0.0}, {200.0, 0.0, 0.0});
    const auto settings = test::plainSettings(renderer::RenderMode::RasterPure);
    for (u32 i = 0u; i < 4u; ++i) { // the renderer and the scene have all their buffers
        fx.check(fx.renderer().renderFrame(scene, camera, fx.target, settings).isOk(),
                 "renderFrame");
    }
    const u64 none = allocations();
    for (const auto mesh : meshes) {
        fx.check(skin.registerSkinnedMesh(scene, mesh).isOk(), "registerSkinnedMesh");
        fx.check(skin.evaluateAndRefit(scene, nullptr, mesh, pose(5.0f)).isOk(), "evaluateAndRefit");
    }
    const u64 three = allocations();
    fx.check(three > none, "the skinning allocated nothing");

    // The first leaves while a frame that draws it is in flight; the last takes its place inside.
    fx.check(fx.renderer().renderFrame(scene, camera, fx.target, settings).isOk(), "renderFrame");
    fx.check(skin.unregisterSkinnedMesh(scene, meshes[0]), "unregisterSkinnedMesh");
    fx.check(!skin.unregisterSkinnedMesh(scene, meshes[0]), "unregistered twice");
    fx.check(!skin.isRegistered(meshes[0]) && skin.isRegistered(meshes[2]), "isRegistered");
    fx.check(skin.evaluateAndRefit(scene, nullptr, meshes[0], pose(0.0f)).code ==
                 StatusCode::NotFound,
             "a mesh no longer registered was skinned");
    // Still in the scene: drawn in its rest pose, not through the buffers that were freed
    const u64 two = allocations();
    fx.check(three - two == (three - none) / 3u, "the memory of the mesh did not come back");
    const auto* header = scene.meshHeader(meshes[0]);
    fx.check(header != nullptr && header->deformedNormalsAddr == 0ull &&
                 header->prevPositionsAddr == 0ull,
             "the mesh still names the skinned buffers");
    fx.check(fx.renderer().renderFrame(scene, camera, fx.target, settings).isOk(), "renderFrame");

    for (const u32 i : {1u, 2u}) {
        fx.check(skin.evaluateAndRefit(scene, nullptr, meshes[i], pose(7.0f)).isOk(),
                 "the others are no longer skinned");
        fx.check(std::abs(deformedX(meshes[i]) - (10.0f * static_cast<f32>(i + 1u) + 7.0f)) < 0.1f,
                 "another mesh was skinned");
    }
    // It may come back, and leave with its mesh already gone from the scene
    fx.check(skin.registerSkinnedMesh(scene, meshes[0]).isOk(), "registered again");
    fx.check(skin.evaluateAndRefit(scene, nullptr, meshes[0], pose(3.0f)).isOk(), "skinned again");
    fx.check(std::abs(deformedX(meshes[0]) - 13.0f) < 0.1f, "skinned again: wrong positions");
    fx.check(scene.removeInstance(instance), "removeInstance");
    for (const auto mesh : meshes) {
        fx.check(scene.removeMesh(mesh), "removeMesh");
        fx.check(skin.unregisterSkinnedMesh(scene, mesh), "unregistered after removeMesh");
    }
    fx.check(allocations() < none, "memory left after every mesh is gone");
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

// RHI B3
void geometryReplaced(test::RenderFixture& fx, scene::SkeletalRefitPipeline& skin) {
    rhi::Device& device = fx.device();
    scene::GpuScene scene(device);
    std::optional<scene::RtScene> rt;
    if (device.capabilities().hasRayQuery) {
        rt.emplace(device);
    }
    // Bounds along X of the skinned vertices, and their number
    struct Skinned {
        usize vertices = 0u;
        f32 lo = 1.0e9f, hi = -1.0e9f;
    };
    const auto read = [&](scene::MeshHandle mesh) {
        Skinned out{};
        auto positions = skin.readbackDeformedPositions(mesh);
        for (const cyskalyr::Vec4& p : positions ? positions.value()
                                                 : std::vector<cyskalyr::Vec4>{}) {
            ++out.vertices;
            out.lo = std::min(out.lo, p.x);
            out.hi = std::max(out.hi, p.x);
        }
        return out;
    };
    const auto mesh = scene.uploadAsset(cookSkinnedBox(10.0f), "Skinned").takeValue();
    (void)scene.addInstance({mesh, {200.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, 0u});
    scene::Camera camera;
    camera.setPerspective(1.0f, 64u, 64u, 10.0f);
    camera.lookAt({0.0, 0.0, 0.0}, {200.0, 0.0, 0.0});
    const auto sync = [&] {
        fx.check(!rt || rt->syncFromScene(scene, camera).isOk(), "RtScene::syncFromScene");
    };
    const auto settings = test::plainSettings(renderer::RenderMode::RasterPure);
    const auto draw = [&] {
        fx.check(fx.renderer().renderFrame(scene, camera, fx.target, settings).isOk(),
                 "renderFrame");
    };
    sync();
    fx.check(skin.registerSkinnedMesh(scene, mesh).isOk(), "registerSkinnedMesh");
    for (int i = 0; i < 3; ++i) {
        fx.check(skin.evaluateAndRefit(scene, rt ? &*rt : nullptr, mesh, pose(5.0f)).isOk(),
                 "evaluateAndRefit");
        draw();
    }
    const Skinned before = read(mesh);
    fx.check(before.vertices > 0u && std::abs(before.hi - 15.0f) < 0.1f, "skinned positions");

    // Twice as many vertices, another size; then back
    for (const auto& [half, boxes] : {std::pair{40.0f, 2u}, std::pair{20.0f, 1u}}) {
        const auto asset = cookSkinnedBox(half, boxes);
        fx.check(scene.updateStreamedMesh(mesh, asset, "Skinned").isOk(), "updateStreamedMesh");
        fx.check(device.waitIdle().isOk(), "waitIdle");
        (void)scene.pollAsyncMeshUploads();
        for (int i = 0; i < 4; ++i) { // what the scene replaced is freed
            draw();
            fx.check(device.waitIdle().isOk(), "waitIdle");
            device.collectGarbage();
        }
        for (int i = 0; i < 3; ++i) {
            const Status st =
                skin.evaluateAndRefit(scene, rt ? &*rt : nullptr, mesh, pose(7.0f));
            fx.check(st.isOk(), "evaluateAndRefit after the change: " + st.message);
            draw();
            sync(); // the next evaluation refits the new BLAS
        }
        const Skinned after = read(mesh);
        std::printf("[Skinning] geometry replaced: %zu vertices, x from %.1f to %.1f (expected %zu, "
                    "%.1f to %.1f)\n",
                    after.vertices, after.lo, after.hi, before.vertices * boxes, 7.0f - half,
                    7.0f + half);
        fx.check(after.vertices == before.vertices * boxes && std::abs(after.lo - 7.0f + half) < 0.1f &&
                     std::abs(after.hi - 7.0f - half) < 0.1f,
                 "the old geometry was skinned");
    }

    // A few evaluations that fail (no memory for the commands), then one that succeeds
    const auto boundPositions = [&] { return scene.meshHeader(mesh)->deformedNormalsAddr; };
    for (u32 failures = 1u; failures <= 6u; ++failures) {
        const u64 onScreen = boundPositions();
        gFailBegin = true;
        for (u32 i = 0u; i < failures; ++i) {
            fx.check(!skin.evaluateAndRefit(scene, nullptr, mesh, pose(1.0f)).isOk(),
                     "the injected error was not reported");
        }
        gFailBegin = false;
        fx.check(skin.evaluateAndRefit(scene, nullptr, mesh, pose(2.0f)).isOk(), "evaluateAndRefit");
        fx.check(boundPositions() != onScreen,
                 std::to_string(failures) + " failures: the buffers on screen were written again");
        draw();
    }
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
    fx.check(skin.unregisterSkinnedMesh(scene, mesh), "unregisterSkinnedMesh");
}

// RHI O2
void manyAtOnce(test::RenderFixture& fx, scene::SkeletalRefitPipeline& skin) {
    rhi::Device& device = fx.device();
    constexpr u32 kMeshes = 24u;
    scene::GpuScene scene(device);
    std::optional<scene::RtScene> rt;
    if (device.capabilities().hasRayQuery) {
        rt.emplace(device);
    }
    scene::RtScene* const rays = rt ? &*rt : nullptr;
    std::vector<scene::MeshHandle> meshes;
    for (u32 i = 0u; i < kMeshes; ++i) {
        meshes.push_back(
            scene.uploadAsset(cookSkinnedBox(5.0f + static_cast<f32>(i)), "Skinned").takeValue());
        (void)scene.addInstance(
            {meshes[i], {400.0, 60.0 * i, 0.0}, {}, {1.0f, 1.0f, 1.0f}, 0u});
        fx.check(skin.registerSkinnedMesh(scene, meshes[i]).isOk(), "registerSkinnedMesh");
    }
    scene::Camera camera;
    camera.setPerspective(1.0f, 64u, 64u, 10.0f);
    camera.lookAt({0.0, 0.0, 0.0}, {400.0, 0.0, 0.0});
    fx.check(rays == nullptr || rays->syncFromScene(scene, camera).isOk(), "syncFromScene");
    const auto hi = [&](u32 i) {
        const auto positions = skin.readbackDeformedPositions(meshes[i]);
        f32 most = -1.0e9f;
        for (const cyskalyr::Vec4& p : positions ? positions.value()
                                                 : std::vector<cyskalyr::Vec4>{}) {
            most = std::max(most, p.x);
        }
        return most;
    };

    std::vector<std::vector<cyskalyr::Mat4>> bones(kMeshes);
    std::vector<scene::SkinnedPose> poses(kMeshes);
    const auto at = [&](f32 base) {
        for (u32 i = 0u; i < kMeshes; ++i) {
            bones[i] = pose(base + 2.0f * static_cast<f32>(i));
            poses[i] = {meshes[i], bones[i]};
        }
    };
    const auto settings = test::plainSettings(renderer::RenderMode::RasterPure);
    // More evaluations than the ring has slots, each one drawn
    for (u32 frame = 0u; frame < 8u; ++frame) {
        at(static_cast<f32>(frame));
        const u32 waits = gWaits;
        const u32 submits = gSubmits;
        const auto start = std::chrono::steady_clock::now();
        const Status st = skin.evaluateAndRefit(scene, rays, poses);
        const std::chrono::duration<f64, std::milli> ms = std::chrono::steady_clock::now() - start;
        fx.check(st.isOk(), "evaluateAndRefit of all the meshes: " + st.message);
        std::printf("[Skinning] %u meshes: %u submissions, %u waits, %.2f ms\n", kMeshes,
                    gSubmits - submits, gWaits - waits, ms.count());
        fx.check(gSubmits - submits == (rays != nullptr ? 2u : 1u), "submissions of one frame");
        fx.check(gWaits == waits, "the skinning waited for the GPU");
        fx.check(fx.renderer().renderFrame(scene, camera, fx.target, settings).isOk(),
                 "renderFrame");
    }
    for (u32 i = 0u; i < kMeshes; ++i) {
        const f32 expected = 5.0f + static_cast<f32>(i) + 7.0f + 2.0f * static_cast<f32>(i);
        fx.check(std::abs(hi(i) - expected) < 0.1f,
                 "mesh " + std::to_string(i) + ": x " + std::to_string(hi(i)) + ", expected " +
                     std::to_string(expected));
    }

    // Asked twice, or not registered: refused before anything is evaluated
    at(100.0f);
    const u64 bound = scene.meshHeader(meshes[1])->deformedNormalsAddr;
    poses[3].mesh = meshes[1];
    fx.check(skin.evaluateAndRefit(scene, nullptr, poses).code == StatusCode::InvalidArgument,
             "a mesh given twice");
    poses[3].mesh = scene::MeshHandle{};
    fx.check(skin.evaluateAndRefit(scene, nullptr, poses).code == StatusCode::NotFound,
             "a mesh that is not registered");
    fx.check(scene.meshHeader(meshes[1])->deformedNormalsAddr == bound,
             "a refused call changed a mesh");
    fx.check(skin.evaluateAndRefit(scene, nullptr, std::span<const scene::SkinnedPose>{}).isOk(),
             "no mesh");
    fx.check(device.waitIdle().isOk(), "waitIdle");
    for (const auto mesh : meshes) {
        fx.check(skin.unregisterSkinnedMesh(scene, mesh), "unregisterSkinnedMesh");
    }
}

// Vertices of eight bones. The mesh goes through its file; the GPU puts each
// vertex where the sum over its eight bones does, and the processor's skinning too.
void eightBones(test::RenderFixture& fx, scene::SkeletalRefitPipeline& skin) {
    cyprisme::RawMesh m = test::makeBox(20.0f, 20.0f, 20.0f);
    std::vector<cyskalyr::Mat4> bones;
    for (u32 b = 0u; b < 9u; ++b) {
        cyprisme::SkeletonBone bone{};
        bone.name = "Bone" + std::to_string(b);
        bone.parentIndex = b == 0u ? -1 : 0;
        m.skeleton.push_back(bone);
        // Bone b moves by 2^b along one axis: a bone left out or taken twice shows.
        const f32 by = static_cast<f32>(1u << b);
        bones.push_back(cyskalyr::Mat4::fromTRS({b % 3u == 0u ? by : 0.0f, b % 3u == 1u ? by : 0.0f, b % 3u == 2u ? by : 0.0f},
                                                cyskalyr::Quat{}, {1.0f, 1.0f, 1.0f}));
    }
    const std::array<f32, 8> weights = {0.2f, 0.15f, 0.15f, 0.125f, 0.125f, 0.1f, 0.1f, 0.05f};
    cyskalyr::Vec3 moved{0.0f, 0.0f, 0.0f};
    for (u32 k = 0u; k < 8u; ++k) {
        const f32 by = static_cast<f32>(1u << (k + 1u)) * weights[k];
        ((k + 1u) % 3u == 0u ? moved.x : (k + 1u) % 3u == 1u ? moved.y : moved.z) += by;
    }
    for (usize i = 0u; i < m.positions.size(); ++i) {
        m.skinBoneIndices.push_back({1u, 2u, 3u, 4u});
        m.skinBoneWeights.push_back({weights[0], weights[1], weights[2], weights[3]});
        m.skinBoneIndicesMore.push_back({5u, 6u, 7u, 8u});
        m.skinBoneWeightsMore.push_back({weights[4], weights[5], weights[6], weights[7]});
    }
    cyprisme::CookSettings cfg{};
    cfg.dynamicPositions = true;
    cfg.buildClusterDag = false;
    const cyprisme::CyprismeAsset cooked = cyprisme::cookMesh(m, cfg).takeValue().asset;
    const auto bytes = cyprisme::writeCyprismeToMemory(cooked);
    fx.check(bytes.hasValue(), "writeCyprismeToMemory");
    if (!bytes) {
        return;
    }
    auto read = cyprisme::readCyprismeFromMemory(bytes.value());
    fx.check(read.hasValue(), "readCyprismeFromMemory");
    if (!read) {
        return;
    }
    const cyprisme::CyprismeAsset asset = read.takeValue();
    fx.check(asset.pages.size() == 1u && asset.pages[0].skinWeightsMore.size() == asset.pages[0].vertexCount,
             "the bones after the fourth are in the file");
    scene::GpuScene scene(fx.device());
    const auto mesh = scene.uploadAsset(asset, "EightBones").takeValue();
    fx.check(skin.registerSkinnedMesh(scene, mesh).isOk(), "registerSkinnedMesh");
    fx.check(skin.evaluateAndRefit(scene, nullptr, mesh, bones).isOk(), "evaluateAndRefit");
    const auto gpu = skin.readbackDeformedPositions(mesh);
    fx.check(gpu.hasValue() && gpu.value().size() == asset.pages[0].vertexCount, "readbackDeformedPositions");
    if (gpu.hasValue()) {
        std::vector<cyskalyr::Vec3> rest(asset.pages[0].vertexCount);
        std::vector<cyskalyr::Vec3> cpu(rest.size());
        asset.decodePositions(asset.pages[0], rest);
        cyprisme::evaluatePageSkinning(asset, asset.pages[0], bones, cpu);
        f32 worst = 0.0f;
        for (usize i = 0u; i < rest.size() && i < gpu.value().size(); ++i) {
            const cyskalyr::Vec4 g = gpu.value()[i];
            const cyskalyr::Vec3 want = rest[i] + moved;
            worst = std::max({worst, std::fabs(g.x - want.x), std::fabs(g.y - want.y), std::fabs(g.z - want.z),
                              std::fabs(cpu[i].x - want.x), std::fabs(cpu[i].y - want.y), std::fabs(cpu[i].z - want.z)});
        }
        fx.check(worst < 0.01f, "a vertex of eight bones is not where they put it");
    }
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
    fx.check(skin.unregisterSkinnedMesh(scene, mesh), "unregisterSkinnedMesh");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test::RenderFixture fx("Skinning", 64u, 64u);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    gDispatch = vkCmdDispatch;
    gBarrier = vkCmdPipelineBarrier2;
    vkCmdDispatch = watchDispatch;
    vkCmdPipelineBarrier2 = watchBarrier;
    gBegin = vkBeginCommandBuffer;
    vkBeginCommandBuffer = failingBegin;
    gWait = vkWaitSemaphores;
    vkWaitSemaphores = watchWait;
    gSubmit = vkQueueSubmit2;
    vkQueueSubmit2 = watchSubmit;
    {
        scene::SkeletalRefitPipeline skin;
        const std::filesystem::path shaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
        for (const auto& part : {visibleToTheFrames, shutdownWhileSkinning, unregister,
                                 geometryReplaced, manyAtOnce, eightBones}) {
            fx.check(skin.initialize(fx.device(), fx.shaders(), shaders,
                                     std::filesystem::path(CYVEYL_SHADER_BINARY_DIR))
                         .isOk(),
                     "SkeletalRefitPipeline::initialize");
            part(fx, skin);
        }
    }
    return fx.finish();
}
