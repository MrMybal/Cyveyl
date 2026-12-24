import cyveyl.common.Bindless;
import cyveyl.common.Camera;
#include "cyveyl/common/SceneData.slang"
#include "cyveyl/geometry/ClusterCullCommon.slang"

struct ClusterCullPushConstants {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterTask* tasks;
    GpuVisibleCluster* outVisibleClusters;
    VkDrawIndirectCommandGpu* outDrawArgs;
    VkDrawMeshTasksIndirectCommandGpu* outMeshArgs;
    uint* outVisibleCount; // [0] = visible clusters (never left above maxClusters), [1] = dropped
    uint taskCount;
    uint hizSampledIndex;
    uint hizSamplerIndex;
    uint cullFlags; // bit0=frustum, bit1=normalCone, bit2=hiz
    uint taskStride;    // threads of the dispatch: thread t handles tasks t, t + stride, ...
    uint maxClusters;   // capacity of outVisibleClusters / outDrawArgs
    uint meshGridWidth; // mesh-task grid width: cluster index = groupId.y * width + groupId.x
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<ClusterCullPushConstants> pc;

bool isSphereInFrustum(float3 center, float radius, GpuCameraData cam) {
    [unroll]
    for (int i = 0; i < 6; ++i) {
        float4 p = cam.frustumPlanes[i];
        if (dot(p.xyz, center) + p.w < -radius) {
            return false;
        }
    }
    return true;
}

void cullClusterTask(uint taskIdx, GpuCameraData cam) {
    GpuClusterTask task = pc.tasks[taskIdx];
    GpuInstanceData inst = pc.instances[task.instanceIndex];
    GpuMeshHeader mesh = pc.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];

    // Transform bounding sphere into camera-relative space
    float3 centerCamRel = mulMat4Point(inst.modelMatrix, m.boundingSphere.xyz);
    float sx = length(inst.modelMatrix.c0.xyz);
    float sy = length(inst.modelMatrix.c1.xyz);
    float sz = length(inst.modelMatrix.c2.xyz);
    float maxScale = max(sx, max(sy, sz));
    float radiusWorld = m.boundingSphere.w * maxScale;

    // 1. Frustum Culling
    if ((pc.cullFlags & 1u) != 0u) {
        if (!isSphereInFrustum(centerCamRel, radiusWorld, cam)) {
            return;
        }
    }

    // 2. Backface Normal Cone Culling (direct CyprismeShared.slang helper in mesh-local space)
    if ((pc.cullFlags & 2u) != 0u && m.normalCone.w < 0.999) {
        float3 camLocal = mulMat4Point(inst.invModelMatrix, float3(0.0, 0.0, 0.0));
        if (cyprisme::gpu::isMeshletBackfaceCulled(m, camLocal)) {
            return;
        }
    }

    // 3. Hi-Z Occlusion Culling (pyramid of the previous frame)
    if ((pc.cullFlags & 4u) != 0u && pc.hizSampledIndex != 0xFFFFFFFFu) {
        if (isSphereOccludedByPrevHiz(centerCamRel, radiusWorld, cam, pc.hizSampledIndex,
                                      pc.hizSamplerIndex)) {
            return;
        }
    }

    uint outIdx = 0u;
    if (!reserveVisibleCluster(pc.outVisibleCount, pc.maxClusters, outIdx)) {
        return;
    }

    GpuVisibleCluster vc;
    vc.instanceIndex = task.instanceIndex;
    vc.meshIndex = task.meshIndex;
    vc.meshletIndex = task.meshletIndex;
    vc.lodLevel = task.lodLevel;
    pc.outVisibleClusters[outIdx] = vc;

    VkDrawIndirectCommandGpu drawCmd;
    drawCmd.vertexCount = m.triangleCount * 3u;
    drawCmd.instanceCount = 1u;
    drawCmd.firstVertex = 0u;
    drawCmd.firstInstance = outIdx;
    pc.outDrawArgs[outIdx] = drawCmd;

    // Update the single mesh-shader indirect dispatch command (covers every visible cluster)
    growMeshTaskGrid(pc.outMeshArgs, outIdx + 1u, pc.meshGridWidth);
}

// Every cluster task is tested, whatever their number: the dispatch is bounded by
// maxComputeWorkGroupCount and each thread walks the tasks with a stride (one task per thread
// while the task count fits in the dispatch). Only the OUTPUT is bounded by maxClusters.
[shader("compute")]
[numthreads(64, 1, 1)]
void csClusterCull(uint3 tid : SV_DispatchThreadID) {
    uint taskCount = clusterTaskCount(pc.tasks, pc.taskCount); // known by the GPU only
    if (tid.x >= taskCount) {
        return;
    }
    GpuCameraData cam = pc.camera[0];
    uint stride = max(pc.taskStride, 64u);
    uint taskIdx = tid.x;
    while (true) {
        cullClusterTask(taskIdx, cam);
        // Bounded: at most taskCount / stride more steps, and no 32-bit wrap of the index
        if (taskCount - taskIdx <= stride) {
            break;
        }
        taskIdx += stride;
    }
}

struct HizDownsamplePushConstants {
    uint srcSampledIndex;
    uint dstStorageIndex;
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
    uint srcMip;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<HizDownsamplePushConstants> hizPc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csHizDownsample(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= hizPc.dstWidth || tid.y >= hizPc.dstHeight) {
        return;
    }

    Texture2D<float4> srcTex = gSampledTextures[NonUniformResourceIndex(hizPc.srcSampledIndex)];
    RWTexture2D<float4> dstTex = gStorageTextures[NonUniformResourceIndex(hizPc.dstStorageIndex)];

    if (hizPc.srcWidth == hizPc.dstWidth && hizPc.srcHeight == hizPc.dstHeight) {
        float d = srcTex.Load(int3(int(tid.x), int(tid.y), int(hizPc.srcMip))).x;
        dstTex[tid.xy] = float4(d, d, d, 1.0);
        return;
    }

    // dst = max(1, src >> 1): when a source dimension is odd, the last source row/column would
    // be dropped by a 2x2 footprint. Use a conservative 3-texel footprint along every odd axis so
    // each destination texel covers [2x, 2x + 2] (clamped), keeping the reduction conservative.
    int2 baseCoord = int2(tid.xy) * 2;
    int2 maxCoord = int2(int(hizPc.srcWidth) - 1, int(hizPc.srcHeight) - 1);
    int extentX = ((hizPc.srcWidth & 1u) != 0u && hizPc.srcWidth > 1u) ? 3 : 2;
    int extentY = ((hizPc.srcHeight & 1u) != 0u && hizPc.srcHeight > 1u) ? 3 : 2;
    if (hizPc.srcWidth == 1u) extentX = 1;
    if (hizPc.srcHeight == 1u) extentY = 1;

    // Conservative min reduction for Reversed-Z (0 = far, 1 = near): keep the FARTHEST depth
    float dMin = 1.0;
    for (int oy = 0; oy < extentY; ++oy) {
        for (int ox = 0; ox < extentX; ++ox) {
            int2 c = min(baseCoord + int2(ox, oy), maxCoord);
            dMin = min(dMin, srcTex.Load(int3(c, int(hizPc.srcMip))).x);
        }
    }
    dstTex[tid.xy] = float4(dMin, dMin, dMin, 1.0);
}

// ---------------------------------------------------------------------------
// Two-Pass Exact Intra-Frame Hi-Z Occlusion Culling of the cluster tasks
//   Pass 1: Frustum + Cone + Hi-Z(N-1); emits visible clusters AND records Hi-Z-occluded candidates
//   Pass 2: Re-tests occluded candidates against freshly built Hi-Z(N) to rescue false negatives!
// The instances of the massive batches go through the same two passes (MassiveInstancing.slang).
// ---------------------------------------------------------------------------
struct TwoPassCullParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterTask* tasks;
    GpuVisibleCluster* outVisibleClusters;
    VkDrawIndirectCommandGpu* outDrawArgs;
    VkDrawMeshTasksIndirectCommandGpu* outMeshArgs;
    uint* outVisibleCount; // [0] = visible clusters (never left above maxClusters), [1] = dropped
    uint* occludedTaskIndices;
    // [0] = candidate count, [1..3] = VkDispatchIndirectCommand of pass 2 (y = z = 1)
    uint* occludedCount;
    uint* pass2Stats; // [0]=pass1Visible, [1]=pass1OccludedCandidates, [2]=pass2Rescued, [3]=pass2TrueOccluded
    // Pass 2 only: main per-visible-cluster indirect draw array (indexed by global visible cluster
    // index) so later consumers of drawIndirectCount(indirectDrawArgs, visibleCount) — WBOIT and
    // translucent passes — also see rescued clusters. Unused (null) in pass 1.
    VkDrawIndirectCommandGpu* outAllDrawArgs;
    uint taskCount;
    uint maxClusters;
    uint hizSampledIndex;
    uint hizSamplerIndex;
    uint cullFlags; // bit0=frustum, bit1=normalCone, bit2=hiz
    uint taskStride;       // pass 1: stride over the tasks, pass 2: stride over the candidates
    uint maxOccludedTasks; // capacity of occludedTaskIndices
    uint meshGridWidth;    // mesh-task grid width (see growMeshTaskGrid)
    uint retestMaxGroups;  // upper bound of the pass-2 dispatch group count
    uint pad0;
};

struct TwoPassCullPush {
    TwoPassCullParams* params;
};

[[vk::push_constant]]
ConstantBuffer<TwoPassCullPush> tpPc;

void cullClusterTaskPass1(TwoPassCullParams p, uint taskIdx, GpuCameraData cam) {
    GpuClusterTask task = p.tasks[taskIdx];
    GpuInstanceData inst = p.instances[task.instanceIndex];
    GpuMeshHeader mesh = p.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];

    float3 centerCamRel = mulMat4Point(inst.modelMatrix, m.boundingSphere.xyz);
    float maxScale = max(length(inst.modelMatrix.c0.xyz),
                         max(length(inst.modelMatrix.c1.xyz), length(inst.modelMatrix.c2.xyz)));
    float radiusWorld = m.boundingSphere.w * maxScale;

    if ((p.cullFlags & 1u) != 0u && !isSphereInFrustum(centerCamRel, radiusWorld, cam)) {
        return;
    }
    if ((p.cullFlags & 2u) != 0u && m.normalCone.w < 0.999) {
        float3 camLocal = mulMat4Point(inst.invModelMatrix, float3(0.0, 0.0, 0.0));
        if (cyprisme::gpu::isMeshletBackfaceCulled(m, camLocal)) {
            return;
        }
    }

    if ((p.cullFlags & 4u) != 0u && p.hizSampledIndex != 0xFFFFFFFFu) {
        if (isSphereOccludedByPrevHiz(centerCamRel, radiusWorld, cam, p.hizSampledIndex,
                                      p.hizSamplerIndex)) {
            uint occIdx = 0u;
            InterlockedAdd(p.occludedCount[0], 1u, occIdx);
            if (occIdx < p.maxOccludedTasks) {
                p.occludedTaskIndices[occIdx] = taskIdx;
                // Pass 2 is dispatched indirectly on the candidates only
                uint prevGroups = 0u;
                InterlockedMax(p.occludedCount[1], min(occIdx / 64u + 1u, p.retestMaxGroups),
                               prevGroups);
            }
            InterlockedAdd(p.pass2Stats[1], 1u);
            return;
        }
    }

    uint outIdx = 0u;
    if (!reserveVisibleCluster(p.outVisibleCount, p.maxClusters, outIdx)) {
        return;
    }
    InterlockedAdd(p.pass2Stats[0], 1u);

    GpuVisibleCluster vc;
    vc.instanceIndex = task.instanceIndex;
    vc.meshIndex = task.meshIndex;
    vc.meshletIndex = task.meshletIndex;
    vc.lodLevel = task.lodLevel;
    p.outVisibleClusters[outIdx] = vc;

    VkDrawIndirectCommandGpu drawCmd;
    drawCmd.vertexCount = m.triangleCount * 3u;
    drawCmd.instanceCount = 1u;
    drawCmd.firstVertex = 0u;
    drawCmd.firstInstance = outIdx;
    p.outDrawArgs[outIdx] = drawCmd;

    growMeshTaskGrid(p.outMeshArgs, outIdx + 1u, p.meshGridWidth);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csClusterCullPass1(uint3 tid : SV_DispatchThreadID) {
    TwoPassCullParams p = tpPc.params[0];
    uint taskCount = clusterTaskCount(p.tasks, p.taskCount); // known by the GPU only
    if (tid.x >= taskCount) {
        return;
    }
    GpuCameraData cam = p.camera[0];
    uint stride = max(p.taskStride, 64u);
    uint taskIdx = tid.x;
    while (true) {
        cullClusterTaskPass1(p, taskIdx, cam);
        // Bounded: at most taskCount / stride more steps, and no 32-bit wrap of the index
        if (taskCount - taskIdx <= stride) {
            break;
        }
        taskIdx += stride;
    }
}

void retestOccludedTask(TwoPassCullParams p, uint taskIdx, GpuCameraData cam) {
    GpuClusterTask task = p.tasks[taskIdx];
    GpuInstanceData inst = p.instances[task.instanceIndex];
    GpuMeshHeader mesh = p.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];

    float3 centerCamRel = mulMat4Point(inst.modelMatrix, m.boundingSphere.xyz);
    float maxScale = max(length(inst.modelMatrix.c0.xyz),
                         max(length(inst.modelMatrix.c1.xyz), length(inst.modelMatrix.c2.xyz)));
    float radiusWorld = m.boundingSphere.w * maxScale;

    // Re-test against current frame's freshly built Hi-Z pyramid
    if (p.hizSampledIndex != 0xFFFFFFFFu &&
        isSphereOccludedByCurrentHiz(centerCamRel, radiusWorld, cam, p.hizSampledIndex,
                                     p.hizSamplerIndex)) {
        InterlockedAdd(p.pass2Stats[3], 1u);
        return;
    }

    // False negative rescued! Append to visible cluster list and emit Pass-2 indirect draw!
    uint globalClusterIdx = 0u;
    if (!reserveVisibleCluster(p.outVisibleCount, p.maxClusters, globalClusterIdx)) {
        return;
    }
    uint pass2DrawIdx = 0u;
    InterlockedAdd(p.pass2Stats[2], 1u, pass2DrawIdx);

    GpuVisibleCluster vc;
    vc.instanceIndex = task.instanceIndex;
    vc.meshIndex = task.meshIndex;
    vc.meshletIndex = task.meshletIndex;
    vc.lodLevel = task.lodLevel;
    p.outVisibleClusters[globalClusterIdx] = vc;

    VkDrawIndirectCommandGpu drawCmd;
    drawCmd.vertexCount = m.triangleCount * 3u;
    drawCmd.instanceCount = 1u;
    drawCmd.firstVertex = 0u;
    drawCmd.firstInstance = globalClusterIdx;
    p.outDrawArgs[pass2DrawIdx] = drawCmd;     // compact rescued-only list (Pass-2 raster)
    p.outAllDrawArgs[globalClusterIdx] = drawCmd; // global list (WBOIT / translucent consumers)

    // Keep the single mesh-shader dispatch covering rescued clusters too (translucent mesh path)
    growMeshTaskGrid(p.outMeshArgs, globalClusterIdx + 1u, p.meshGridWidth);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csClusterCullPass2Retest(uint3 tid : SV_DispatchThreadID) {
    TwoPassCullParams p = tpPc.params[0];
    uint candCount = min(p.occludedCount[0], p.maxOccludedTasks);
    if (tid.x >= candCount) {
        return;
    }
    GpuCameraData cam = p.camera[0];
    uint stride = max(p.taskStride, 64u);
    uint candIdx = tid.x;
    while (true) {
        retestOccludedTask(p, p.occludedTaskIndices[candIdx], cam);
        // Bounded: at most candCount / stride more steps, and no 32-bit wrap of the index (the
        // stride is close to 2^32 when the device accepts that many groups)
        if (candCount - candIdx <= stride) {
            break;
        }
        candIdx += stride;
    }
}
