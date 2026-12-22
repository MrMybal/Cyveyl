#ifndef CYVEYL_MATERIAL_EVAL_SLANG
#define CYVEYL_MATERIAL_EVAL_SLANG

import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.SurfaceFrame;
import cyveyl.material.OpenPbrBsdf;
#include "cyveyl/common/SceneData.slang"

struct SurfaceHit {
    float3 posCamRel;
    float3 prevPosCamRel;
    float3 normal;     // interpolated shading normal (inverse-transpose), NOT flipped
    float3 tangent;    // UV-aligned tangent (vertex tangent or dP/du), Gram-Schmidt vs normal
    float3 bitangent;  // cross(normal, tangent) * handedness
    float3 geomNormal; // world geometric (winding) normal, NOT flipped
    bool frontFace;    // camera sees the triangle's front (winding) side
    float2 uv;
    // UV change to the next pixel to the right / below, from the same triangle, times
    // textureGradientScale(): the mip level of the material textures. Only decodeVisibilitySurface
    // fills them.
    float2 uvDx;
    float2 uvDy;
    uint materialIndex;
    uint instanceIndex;
    uint meshletIndex;
};

// Perspective-correct screen-space barycentric reconstruction from Visibility Buffer triangle
float3 computePerspectiveBarycentrics(float4 clip0, float4 clip1, float4 clip2, float2 ndcPos) {
    if (clip0.w <= 0.0 || clip1.w <= 0.0 || clip2.w <= 0.0) {
        // A vertex lies behind the eye (large triangle crossing the camera plane): its projection
        // is not a point of the screen and the 2D formula below fails. Homogeneous
        // rasterization (Olano & Greer 1997) holds for any sign of w: the weights of the point
        // whose (x, y, w) is proportional to (ndc.x, ndc.y, 1) are the edge functions of the
        // (x, y, w) vertex columns, normalized.
        float3 p = float3(ndcPos, 1.0);
        float3 h0 = clip0.xyw;
        float3 h1 = clip1.xyw;
        float3 h2 = clip2.xyw;
        float3 a = float3(dot(cross(h1, h2), p), dot(cross(h2, h0), p), dot(cross(h0, h1), p));
        float aSum = a.x + a.y + a.z;
        if (abs(aSum) < 1e-20) {
            return float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
        }
        return a / aSum;
    }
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
    float3 localNormal = n0 * bary.x + n1 * bary.y + n2 * bary.z;

    float2 uv0 = decodeMeshVertexUv0(mesh, v0);
    float2 uv1 = decodeMeshVertexUv0(mesh, v1);
    float2 uv2 = decodeMeshVertexUv0(mesh, v2);

    // Vertex tangents (Cyprisme writes the octahedral (1,0,0) constant when the source had none)
    uint tp0 = decodeMeshVertexTangentPacked(mesh, v0);
    uint tp1 = decodeMeshVertexTangentPacked(mesh, v1);
    uint tp2 = decodeMeshVertexTangentPacked(mesh, v2);
    bool hasVertexTangent = !(tp0 == kCyprismeNoTangentPacked && tp1 == kCyprismeNoTangentPacked &&
                              tp2 == kCyprismeNoTangentPacked);
    float3 localTangent = decodeOctahedralSnorm16Packed(tp0) * bary.x +
                          decodeOctahedralSnorm16Packed(tp1) * bary.y +
                          decodeOctahedralSnorm16Packed(tp2) * bary.z;
    float3 dpdu;
    float3 dpdv;
    bool uvValid = computeTriangleUvDerivatives(lp0, lp1, lp2, uv0, uv1, uv2, dpdu, dpdv);
    float3 geomLocal = cross(lp1 - lp0, lp2 - lp0);
    if (dot(localNormal, localNormal) < 1e-12) {
        localNormal = geomLocal;
    }

    SurfaceHit hit;
    hit.posCamRel = mulMat4Point(inst.modelMatrix, localPos);
    // Skinned meshes: previous deformed positions at the same barycentrics, so the skeletal motion
    // shows in the motion vectors (equal to localPos for rigid meshes).
    float3 prevLocalPos = localPos;
    if (mesh.prevPositions != nullptr) {
        prevLocalPos = decodeMeshVertexPrevPosition(mesh, v0) * bary.x +
                       decodeMeshVertexPrevPosition(mesh, v1) * bary.y +
                       decodeMeshVertexPrevPosition(mesh, v2) * bary.z;
    }
    hit.prevPosCamRel = mulMat4Point(inst.prevModelMatrix, prevLocalPos);
    buildWorldShadingFrame(inst.modelMatrix, inst.invModelMatrix, localNormal, localTangent,
                           hasVertexTangent, dpdu, dpdv, uvValid, hit.normal, hit.tangent,
                           hit.bitangent);
    hit.geomNormal = transformNormalInvTranspose(inst.invModelMatrix, geomLocal);
    hit.frontFace = (dot(hit.geomNormal, -hit.posCamRel) >= 0.0);
    hit.uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    // The triangle's barycentrics one pixel to the right and one below (unused results are
    // removed by the compiler).
    float2 pixelNdc = 2.0 * cam.viewportAndInv.zw;
    float3 baryX = computePerspectiveBarycentrics(clip0, clip1, clip2, ndc + float2(pixelNdc.x, 0.0));
    float3 baryY = computePerspectiveBarycentrics(clip0, clip1, clip2, ndc + float2(0.0, pixelNdc.y));
    float gradScale = textureGradientScale(cam);
    hit.uvDx = ((uv0 * baryX.x + uv1 * baryX.y + uv2 * baryX.z) - hit.uv) * gradScale;
    hit.uvDy = ((uv0 * baryY.x + uv1 * baryY.y + uv2 * baryY.z) - hit.uv) * gradScale;
    hit.materialIndex = inst.materialIndex;
    hit.instanceIndex = vc.instanceIndex;
    hit.meshletIndex = vc.meshletIndex;
    return hit;
}

#endif // CYVEYL_MATERIAL_EVAL_SLANG
