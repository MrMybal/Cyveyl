#ifndef CYVEYL_GEOMETRY_CLUSTER_CULL_COMMON_SLANG
#define CYVEYL_GEOMETRY_CLUSTER_CULL_COMMON_SLANG

// Shared by the cluster culling kernels (ClusterCull.slang, MassiveInstancing.slang): Hi-Z
// occlusion test, visible-cluster list reservation and mesh-task dispatch grid.

import cyveyl.common.Bindless;
import cyveyl.common.Camera;
#include "cyveyl/common/SceneData.slang"

// Relative depth margin of the Hi-Z test. Reversed-Z depth is near / distance, so an absolute
// margin would disable every occluder farther than near / margin.
static const float kHizRelativeBias = 1e-3;

// Tests a sphere against the Hi-Z pyramid of ONE frame, in that frame's screen space.
//   center        : sphere centre relative to the camera position of that frame
//   viewProj      : view-projection of that frame (infinite reversed-Z: clip.w = distance along
//                   the view axis, clip.z = near plane)
//   ndcOffset     : added to the projected NDC (sub-pixel jitter the pyramid was rasterized with
//                   when `viewProj` does not contain it)
//   clampToScreen : true when the pyramid is the one of the frame being culled: what is outside
//                   the screen is not visible anyway. False for an older pyramid: what was outside
//                   ITS screen has an unknown occlusion, so such a sphere is kept.
bool isSphereOccludedByHiz(float3 center, float radius, Mat4Col viewProj, float2 ndcOffset,
                           bool clampToScreen, GpuCameraData cam, uint hizSampledIdx,
                           uint hizSamplerIdx) {
    float4 clipCenter = mulMat4(viewProj, float4(center, 1.0));
    float distToCam = clipCenter.w;
    float nearPlane = clipCenter.z;
    // Sphere intersects or is behind near plane -> conservatively visible
    if (distToCam - radius <= nearPlane * 1.05) {
        return false;
    }

    // Frontmost depth of sphere in Reversed-Z (larger = closer)
    float sphereMaxDepth = nearPlane / (distToCam - radius);

    // Conservative box around the sphere, aligned with the view axes of `viewProj`: forward is
    // the direction clip.w measures, the two others are any orthonormal pair across it.
    float3 fwd = float3(viewProj.c0.w, viewProj.c1.w, viewProj.c2.w);
    float3 rowX = float3(viewProj.c0.x, viewProj.c1.x, viewProj.c2.x);
    float3 side = normalize(rowX - fwd * dot(rowX, fwd));
    float3 up = cross(fwd, side);
    float4 clipFwd = mulMat4(viewProj, float4(fwd, 0.0));
    float4 clipSide = mulMat4(viewProj, float4(side * radius, 0.0));
    float4 clipUp = mulMat4(viewProj, float4(up * radius, 0.0));
    float fwdMin = max(distToCam - radius, nearPlane) - distToCam; // box stays in front of near
    float fwdMax = radius;

    float2 uvMin = float2(1e30, 1e30);
    float2 uvMax = float2(-1e30, -1e30);
    [unroll]
    for (int i = 0; i < 8; ++i) {
        float4 clip = clipCenter + clipFwd * ((i & 1) != 0 ? fwdMax : fwdMin) +
                      clipSide * ((i & 2) != 0 ? 1.0 : -1.0) +
                      clipUp * ((i & 4) != 0 ? 1.0 : -1.0);
        float2 ndc = clip.xy / max(abs(clip.w), 1e-6) + ndcOffset;
        float2 uv = ndc * 0.5 + 0.5;
        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
    }

    if (!clampToScreen &&
        (uvMin.x < 0.0 || uvMin.y < 0.0 || uvMax.x > 1.0 || uvMax.y > 1.0)) {
        return false;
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
    return sphereMaxDepth < hizMinDepth * (1.0 - kHizRelativeBias);
}

// True when this frame's view is exactly the previous one (same matrix, same position).
bool isCameraStatic(GpuCameraData cam) {
    Mat4Col a = cam.prevViewProj;
    Mat4Col b = cam.viewProjNoJitter;
    return all(a.c0 == b.c0) && all(a.c1 == b.c1) && all(a.c2 == b.c2) && all(a.c3 == b.c3) &&
           all(cam.cameraDeltaAndNear.xyz == float3(0.0, 0.0, 0.0));
}

// The pyramid of frame N-1 holds the depth of frame N-1: the sphere is tested where it WAS on
// that frame's screen (previous view-projection and jitter, position relative to the previous
// camera), not where it is now. The sphere itself is taken at its current place: like the
// occluders of the pyramid it is assumed not to have moved, which is the one-frame latency of a
// single-pass Hi-Z (the two-pass mode re-tests against the pyramid of the frame being drawn).
bool isSphereOccludedByPrevHiz(float3 centerCamRel, float radius, GpuCameraData cam,
                               uint hizSampledIdx, uint hizSamplerIdx) {
    // Near-plane guard of the frame being drawn (the previous one is tested by the callee)
    float distToCam = mulMat4Point(cam.view, centerCamRel).x; // view +X = linear depth
    if (distToCam - radius <= cam.cameraDeltaAndNear.w * 1.05) {
        return false;
    }
    float3 centerPrevCamRel = centerCamRel - cam.cameraDeltaAndNear.xyz;
    return isSphereOccludedByHiz(centerPrevCamRel, radius, cam.prevViewProj,
                                 -cam.jitterCurPrev.zw, isCameraStatic(cam), cam, hizSampledIdx,
                                 hizSamplerIdx);
}

// The pyramid built from the depth of the frame being drawn (two-pass re-test).
bool isSphereOccludedByCurrentHiz(float3 centerCamRel, float radius, GpuCameraData cam,
                                  uint hizSampledIdx, uint hizSamplerIdx) {
    return isSphereOccludedByHiz(centerCamRel, radius, cam.viewProj, float2(0.0, 0.0), true, cam,
                                 hizSampledIdx, hizSamplerIdx);
}

// Reserves one slot of the visible-cluster list. A thread that gets a slot beyond the capacity
// gives it back, so the counter is never left above `maxClusters` (it is a draw count and a
// mesh-task count), and counts the cluster as dropped in visibleCount[1].
bool reserveVisibleCluster(uint* visibleCount, uint maxClusters, out uint outIdx) {
    outIdx = 0u;
    InterlockedAdd(visibleCount[0], 1u, outIdx);
    if (outIdx < maxClusters) {
        return true;
    }
    InterlockedAdd(visibleCount[0], 0xFFFFFFFFu); // -1
    InterlockedAdd(visibleCount[1], 1u);
    return false;
}

// Mesh-task dispatch covering clusters [0, clusterEnd): a grid of `gridWidth` columns, because
// one dimension of a mesh-task dispatch is only guaranteed 65535 groups.
void growMeshTaskGrid(VkDrawMeshTasksIndirectCommandGpu* args, uint clusterEnd, uint gridWidth) {
    uint width = max(gridWidth, 1u);
    uint prevMax = 0u;
    InterlockedMax(args[0].groupCountX, min(clusterEnd, width), prevMax);
    InterlockedMax(args[0].groupCountY, (clusterEnd + width - 1u) / width, prevMax);
    args[0].groupCountZ = 1u;
}

#endif // CYVEYL_GEOMETRY_CLUSTER_CULL_COMMON_SLANG
