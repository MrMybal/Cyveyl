// The skinning of animated meshes (SkeletalRefitPipeline) beyond the image of
// SkinnedRasterRegression. The test watches some Vulkan entry points through volk's global function
// pointers, the ones Cyveyl calls.
//  * RHI B17: what the skinning passes write is made visible to the frames submitted next, in
//    every stage, and to the host.
//  * shutdown() while the GPU still skins destroys nothing it uses (nor does the streaming's).
#include <volk.h>

#include "RenderFixture.h"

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

// A box whose vertices all follow bone 1.
cyprisme::CyprismeAsset cookSkinnedBox(f32 half) {
    cyprisme::RawMesh m = test::makeBox(half, half, half);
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
    {
        scene::SkeletalRefitPipeline skin;
        const std::filesystem::path shaders = std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders";
        for (const auto& part : {visibleToTheFrames, shutdownWhileSkinning}) {
            fx.check(skin.initialize(fx.device(), fx.shaders(), shaders,
                                     std::filesystem::path(CYVEYL_SHADER_BINARY_DIR))
                         .isOk(),
                     "SkeletalRefitPipeline::initialize");
            part(fx, skin);
        }
    }
    return fx.finish();
}
