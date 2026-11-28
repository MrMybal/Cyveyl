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
    float distToCam = -viewPos.z;
    // Sphere intersects or is behind near plane -> conservatively visible
    if (distToCam - radius <= cam.cameraDeltaAndNear.w * 1.05) {
        return false;
    }

    // Frontmost depth of sphere in Reversed-Z (larger = closer)
    float nearZ = max(distToCam - radius, cam.cameraDeltaAndNear.w);
    float sphereMaxDepth = cam.cameraDeltaAndNear.w / nearZ;

    // Project conservative bounding box of the sphere in view space
    float3 bmin = viewPos - float3(radius, radius, radius);
    float3 bmax = viewPos + float3(radius, radius, radius);
    bmax.z = min(bmax.z, -cam.cameraDeltaAndNear.w);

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

    int2 baseCoord = int2(tid.xy) * 2;
    int2 maxCoord = int2(int(hizPc.srcWidth) - 1, int(hizPc.srcHeight) - 1);
    float d0 = srcTex.Load(int3(min(baseCoord + int2(0, 0), maxCoord), int(hizPc.srcMip))).x;
    float d1 = srcTex.Load(int3(min(baseCoord + int2(1, 0), maxCoord), int(hizPc.srcMip))).x;
    float d2 = srcTex.Load(int3(min(baseCoord + int2(0, 1), maxCoord), int(hizPc.srcMip))).x;
    float d3 = srcTex.Load(int3(min(baseCoord + int2(1, 1), maxCoord), int(hizPc.srcMip))).x;

    // Conservative min reduction for Reversed-Z (0 = far, 1 = near)
    float dMin = min(min(d0, d1), min(d2, d3));
    dstTex[tid.xy] = float4(dMin, dMin, dMin, 1.0);
}
