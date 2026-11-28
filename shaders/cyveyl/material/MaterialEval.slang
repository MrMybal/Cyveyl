#ifndef CYVEYL_MATERIAL_EVAL_SLANG
#define CYVEYL_MATERIAL_EVAL_SLANG

import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.material.OpenPbrBsdf;
#include "cyveyl/common/SceneData.slang"

struct SurfaceHit {
    float3 posCamRel;
    float3 prevPosCamRel;
    float3 normal;
    float3 tangent;
    float3 bitangent;
    float2 uv;
    uint materialIndex;
    uint instanceIndex;
    uint meshletIndex;
};

// Perspective-correct screen-space barycentric reconstruction from Visibility Buffer triangle
float3 computePerspectiveBarycentrics(float4 clip0, float4 clip1, float4 clip2, float2 ndcPos) {
    float invW0 = 1.0 / max(abs(clip0.w), 1e-6);
    float invW1 = 1.0 / max(abs(clip1.w), 1e-6);
    float invW2 = 1.0 / max(abs(clip2.w), 1e-6);

    float2 p0 = clip0.xy * invW0;
    float2 p1 = clip1.xy * invW1;
    float2 p2 = clip2.xy * invW2;

    float2 v0 = p1 - p0;
    float2 v1 = p2 - p0;
    float2 v2 = ndcPos - p0;

    float denom = v0.x * v1.y - v1.x * v0.y;
    if (abs(denom) < 1e-12) {
        return float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    }
    float invDenom = 1.0 / denom;
    float b1 = (v2.x * v1.y - v1.x * v2.y) * invDenom;
    float b2 = (v0.x * v2.y - v2.x * v0.y) * invDenom;
    float b0 = 1.0 - b1 - b2;

    // Perspective correction
    float w0 = b0 * invW0;
    float w1 = b1 * invW1;
    float w2 = b2 * invW2;
    float wSum = w0 + w1 + w2;
    if (abs(wSum) < 1e-12) {
        return float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    }
    return float3(w0, w1, w2) / wSum;
}

SurfaceHit decodeVisibilitySurface(uint rawVis, float2 pixelUv, GpuCameraData cam,
                                   GpuMeshHeader* meshes, GpuInstanceData* instances,
                                   GpuVisibleCluster* visibleClusters) {
    uint packed = rawVis - 1u;
    uint clusterIdx = packed >> 8u;
    uint localTriIdx = packed & 0xFFu;

    GpuVisibleCluster vc = visibleClusters[clusterIdx];
    GpuInstanceData inst = instances[vc.instanceIndex];
    GpuMeshHeader mesh = meshes[vc.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[vc.meshletIndex];

    uint i0 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + 0u);
    uint i1 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + 1u);
    uint i2 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + 2u);

    uint v0 = mesh.meshletVertices[m.vertexOffset + i0];
    uint v1 = mesh.meshletVertices[m.vertexOffset + i1];
    uint v2 = mesh.meshletVertices[m.vertexOffset + i2];

    float3 lp0 = decodeMeshVertexPosition(mesh, v0);
    float3 lp1 = decodeMeshVertexPosition(mesh, v1);
    float3 lp2 = decodeMeshVertexPosition(mesh, v2);

    float3 wp0 = mulMat4Point(inst.modelMatrix, lp0);
    float3 wp1 = mulMat4Point(inst.modelMatrix, lp1);
    float3 wp2 = mulMat4Point(inst.modelMatrix, lp2);

    float4 clip0 = mulMat4(cam.viewProj, float4(wp0, 1.0));
    float4 clip1 = mulMat4(cam.viewProj, float4(wp1, 1.0));
    float4 clip2 = mulMat4(cam.viewProj, float4(wp2, 1.0));

    float2 ndc = pixelUv * 2.0 - 1.0;
    float3 bary = computePerspectiveBarycentrics(clip0, clip1, clip2, ndc);

    float3 localPos = lp0 * bary.x + lp1 * bary.y + lp2 * bary.z;
    float3 n0 = decodeMeshVertexNormal(mesh, v0);
    float3 n1 = decodeMeshVertexNormal(mesh, v1);
    float3 n2 = decodeMeshVertexNormal(mesh, v2);
    float3 localNormal = normalize(n0 * bary.x + n1 * bary.y + n2 * bary.z);

    float2 uv0 = decodeMeshVertexUv0(mesh, v0);
    float2 uv1 = decodeMeshVertexUv0(mesh, v1);
    float2 uv2 = decodeMeshVertexUv0(mesh, v2);

    SurfaceHit hit;
    hit.posCamRel = mulMat4Point(inst.modelMatrix, localPos);
    hit.prevPosCamRel = mulMat4Point(inst.prevModelMatrix, localPos);
    hit.normal = normalize(mulMat4Dir(inst.modelMatrix, localNormal));
    buildOrthonormalBasis(hit.normal, hit.tangent, hit.bitangent);
    hit.uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    hit.materialIndex = inst.materialIndex;
    hit.instanceIndex = vc.instanceIndex;
    hit.meshletIndex = vc.meshletIndex;
    return hit;
}

#endif // CYVEYL_MATERIAL_EVAL_SLANG
