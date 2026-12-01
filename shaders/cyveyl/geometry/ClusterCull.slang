import cyveyl.common.Bindless;
import cyveyl.common.Camera;
#include "cyveyl/common/SceneData.slang"

struct ClusterCullPushConstants {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterTask* tasks;
    GpuVisibleCluster* outVisibleClusters;
    VkDrawIndirectCommandGpu* outDrawArgs;
    VkDrawMeshTasksIndirectCommandGpu* outMeshArgs;
    uint* outVisibleCount;
    uint taskCount;
    uint hizSampledIndex;
    uint hizSamplerIndex;
    uint cullFlags; // bit0=frustum, bit1=normalCone, bit2=hiz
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

bool isSphereOccludedByHiz(float3 centerCamRel, float radius, GpuCameraData cam,
                           uint hizSampledIdx, uint hizSamplerIdx) {
    float3 viewPos = mulMat4Point(cam.view, centerCamRel);
    float distToCam = viewPos.x; // view +X = linear depth
    // Sphere intersects or is behind near plane -> conservatively visible
    if (distToCam - radius <= cam.cameraDeltaAndNear.w * 1.05) {
        return false;
    }

    // Frontmost depth of sphere in Reversed-Z (larger = closer)
    float nearZ = max(distToCam - radius, cam.cameraDeltaAndNear.w);
    float sphereMaxDepth = cam.cameraDeltaAndNear.w / nearZ;

    // Project conservative bounding box of the sphere in view space (+X forward, +Y right, +Z up)
    float3 bmin = viewPos - float3(radius, radius, radius);
    float3 bmax = viewPos + float3(radius, radius, radius);
    bmin.x = max(bmin.x, cam.cameraDeltaAndNear.w); // keep the box in front of the near plane

    float2 uvMin = float2(1.0, 1.0);
    float2 uvMax = float2(0.0, 0.0);
    [unroll]
    for (int i = 0; i < 8; ++i) {
        float3 corner = float3(
            (i & 1) != 0 ? bmax.x : bmin.x,
            (i & 2) != 0 ? bmax.y : bmin.y,
            (i & 4) != 0 ? bmax.z : bmin.z);
        float4 clip = mulMat4(cam.proj, float4(corner, 1.0));
        float2 ndc = clip.xy / max(abs(clip.w), 1e-6);
        float2 uv = ndc * 0.5 + 0.5;
        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
    }

    uvMin = clamp(uvMin, float2(0.0, 0.0), float2(1.0, 1.0));
    uvMax = clamp(uvMax, float2(0.0, 0.0), float2(1.0, 1.0));
    if (uvMin.x >= uvMax.x || uvMin.y >= uvMax.y) {
        return false;
    }

    float2 rectPx = (uvMax - uvMin) * cam.viewportAndInv.xy;
    float maxDim = max(rectPx.x, rectPx.y);
    float mip = clamp(ceil(log2(max(maxDim, 1.0))), 0.0, float(max(cam.hizMipCount, 1u) - 1u));

    float2 centerUv = 0.5 * (uvMin + uvMax);
    Texture2D<float4> hizTex = gSampledTextures[NonUniformResourceIndex(hizSampledIdx)];
    SamplerState hizSamp = gSamplers[NonUniformResourceIndex(hizSamplerIdx)];

    // Conservative min depth across 4 corners + center (Reversed-Z: min = farthest occluder)
    float d0 = hizTex.SampleLevel(hizSamp, float2(uvMin.x, uvMin.y), mip).x;
    float d1 = hizTex.SampleLevel(hizSamp, float2(uvMax.x, uvMin.y), mip).x;
    float d2 = hizTex.SampleLevel(hizSamp, float2(uvMin.x, uvMax.y), mip).x;
    float d3 = hizTex.SampleLevel(hizSamp, float2(uvMax.x, uvMax.y), mip).x;
    float d4 = hizTex.SampleLevel(hizSamp, centerUv, mip).x;
    float hizMinDepth = min(min(min(d0, d1), min(d2, d3)), d4);

    // Occluded if the sphere's closest point is strictly farther (smaller Reversed-Z) than Hi-Z min
    return sphereMaxDepth < hizMinDepth - 1e-4;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csClusterCull(uint3 tid : SV_DispatchThreadID) {
    uint taskIdx = tid.x;
    if (taskIdx >= pc.taskCount) {
        return;
    }

    GpuCameraData cam = pc.camera[0];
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

    // 3. Hi-Z Occlusion Culling
    if ((pc.cullFlags & 4u) != 0u && pc.hizSampledIndex != 0xFFFFFFFFu) {
        if (isSphereOccludedByHiz(centerCamRel, radiusWorld, cam, pc.hizSampledIndex,
                                  pc.hizSamplerIndex)) {
            return;
        }
    }

    uint outIdx = 0u;
    InterlockedAdd(pc.outVisibleCount[0], 1u, outIdx);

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

    // Update single mesh-shader indirect dispatch command (groupCountX = visibleClusterCount)
    uint prevMax = 0u;
    InterlockedMax(pc.outMeshArgs[0].groupCountX, outIdx + 1u, prevMax);
    pc.outMeshArgs[0].groupCountY = 1u;
    pc.outMeshArgs[0].groupCountZ = 1u;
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
// Two-Pass Exact Intra-Frame Hi-Z Occlusion Culling (Zero Popping!)
//   Pass 1: Frustum + Cone + Hi-Z(N-1); emits visible clusters AND records Hi-Z-occluded candidates
//   Pass 2: Re-tests occluded candidates against freshly built Hi-Z(N) to rescue false negatives!
// ---------------------------------------------------------------------------
struct TwoPassCullParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterTask* tasks;
    GpuVisibleCluster* outVisibleClusters;
    VkDrawIndirectCommandGpu* outDrawArgs;
    VkDrawMeshTasksIndirectCommandGpu* outMeshArgs;
    uint* outVisibleCount;
    uint* occludedTaskIndices;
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
};

struct TwoPassCullPush {
    TwoPassCullParams* params;
};

[[vk::push_constant]]
ConstantBuffer<TwoPassCullPush> tpPc;

[shader("compute")]
[numthreads(64, 1, 1)]
void csClusterCullPass1(uint3 tid : SV_DispatchThreadID) {
    TwoPassCullParams p = tpPc.params[0];
    uint taskIdx = tid.x;
    if (taskIdx >= p.taskCount) {
        return;
    }

    GpuCameraData cam = p.camera[0];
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
        if (isSphereOccludedByHiz(centerCamRel, radiusWorld, cam, p.hizSampledIndex,
                                  p.hizSamplerIndex)) {
            uint occIdx = 0u;
            InterlockedAdd(p.occludedCount[0], 1u, occIdx);
            if (occIdx < p.maxClusters) {
                p.occludedTaskIndices[occIdx] = taskIdx;
            }
            InterlockedAdd(p.pass2Stats[1], 1u);
            return;
        }
    }

    uint outIdx = 0u;
    InterlockedAdd(p.outVisibleCount[0], 1u, outIdx);
    if (outIdx >= p.maxClusters) {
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

    uint prevMax = 0u;
    InterlockedMax(p.outMeshArgs[0].groupCountX, outIdx + 1u, prevMax);
    p.outMeshArgs[0].groupCountY = 1u;
    p.outMeshArgs[0].groupCountZ = 1u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csClusterCullPass2Retest(uint3 tid : SV_DispatchThreadID) {
    TwoPassCullParams p = tpPc.params[0];
    uint candCount = min(p.occludedCount[0], p.maxClusters);
    if (tid.x >= candCount) {
        return;
    }

    uint taskIdx = p.occludedTaskIndices[tid.x];
    GpuCameraData cam = p.camera[0];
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
        isSphereOccludedByHiz(centerCamRel, radiusWorld, cam, p.hizSampledIndex,
                              p.hizSamplerIndex)) {
        InterlockedAdd(p.pass2Stats[3], 1u);
        return;
    }

    // False negative rescued! Append to visible cluster list and emit Pass-2 indirect draw!
    uint globalClusterIdx = 0u;
    InterlockedAdd(p.outVisibleCount[0], 1u, globalClusterIdx);
    if (globalClusterIdx >= p.maxClusters) {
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
    uint prevMax = 0u;
    InterlockedMax(p.outMeshArgs[0].groupCountX, globalClusterIdx + 1u, prevMax);
    p.outMeshArgs[0].groupCountY = 1u;
    p.outMeshArgs[0].groupCountZ = 1u;
}
