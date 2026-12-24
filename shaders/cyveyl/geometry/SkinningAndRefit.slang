import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.SurfaceFrame;
import cyveyl.common.Units;
#include "cyveyl/common/SceneData.slang"

struct SkinningParams {
    GpuMeshHeader* meshHeader;
    cyprisme::gpu::GpuSkinWeights* skinWeights;
    Mat4Col* boneMatrices;
    float4* outDeformedPositions;
    float4* outDeformedNormals;
    uint* outDeformedTangents; // octahedral SNORM16x2 (same encoding as tangentOctPacked)
    uint vertexCount;
    uint boneCount;
    cyprisme::gpu::GpuSkinWeights* skinWeightsMore; // the bones after the fourth; null: none
};

struct SkinningPush {
    SkinningParams* params;
};

[[vk::push_constant]]
ConstantBuffer<SkinningPush> skinPc;

// Pass 1: GPU Compute Linear-Blend Skinning consuming Cyprisme GpuSkinWeights (16 bytes/vertex)
[shader("compute")]
[numthreads(64, 1, 1)]
void csSkinVertices(uint3 tid : SV_DispatchThreadID) {
    SkinningParams p = skinPc.params[0];
    uint vIdx = tid.x;
    if (vIdx >= p.vertexCount) {
        return;
    }

    GpuMeshHeader mesh = p.meshHeader[0];
    float3 bindPos = decodeMeshVertexPosition(mesh, vIdx);
    float3 bindNorm = decodeMeshVertexNormal(mesh, vIdx);
    // The bind header has no deformed streams: these are the rest-pose attributes.
    uint bindTangentPacked = decodeMeshVertexTangentPacked(mesh, vIdx);
    bool hasTangent = (bindTangentPacked != kCyprismeNoTangentPacked);
    float3 bindTan = decodeOctahedralSnorm16Packed(bindTangentPacked);

    cyprisme::gpu::GpuSkinWeights sw = p.skinWeights[vIdx];
    uint b0 = sw.boneIndices01 & 0xFFFFu;
    uint b1 = (sw.boneIndices01 >> 16u) & 0xFFFFu;
    uint b2 = sw.boneIndices23 & 0xFFFFu;
    uint b3 = (sw.boneIndices23 >> 16u) & 0xFFFFu;

    float w0 = float(sw.weights01 & 0xFFFFu) * (1.0 / 65535.0);
    float w1 = float((sw.weights01 >> 16u) & 0xFFFFu) * (1.0 / 65535.0);
    float w2 = float(sw.weights23 & 0xFFFFu) * (1.0 / 65535.0);
    float w3 = float((sw.weights23 >> 16u) & 0xFFFFu) * (1.0 / 65535.0);

    float wSum = w0 + w1 + w2 + w3;
    uint4 bMore = uint4(0u, 0u, 0u, 0u);
    float4 wMore = float4(0.0, 0.0, 0.0, 0.0);
    bool hasMore = p.skinWeightsMore != nullptr;
    if (hasMore) {
        cyprisme::gpu::GpuSkinWeights more = p.skinWeightsMore[vIdx];
        bMore = uint4(more.boneIndices01 & 0xFFFFu, more.boneIndices01 >> 16u, more.boneIndices23 & 0xFFFFu,
                      more.boneIndices23 >> 16u);
        wMore = float4(uint4(more.weights01 & 0xFFFFu, more.weights01 >> 16u, more.weights23 & 0xFFFFu,
                             more.weights23 >> 16u)) * (1.0 / 65535.0);
        wSum += wMore.x + wMore.y + wMore.z + wMore.w;
    }
    if (wSum < 1e-5 || p.boneCount == 0u) {
        p.outDeformedPositions[vIdx] = float4(bindPos, 1.0);
        p.outDeformedNormals[vIdx] = float4(bindNorm, 0.0);
        p.outDeformedTangents[vIdx] = bindTangentPacked;
        return;
    }
    float invSum = 1.0 / wSum;
    w0 *= invSum;
    w1 *= invSum;
    w2 *= invSum;
    w3 *= invSum;

    float3 skinnedPos = float3(0.0);
    float3 skinnedNorm = float3(0.0);
    float3 skinnedTan = float3(0.0);

    if (w0 > 0.0 && b0 < p.boneCount) {
        Mat4Col m = p.boneMatrices[b0];
        skinnedPos += mulMat4Point(m, bindPos) * w0;
        skinnedNorm += mulMat4Dir(m, bindNorm) * w0;
        skinnedTan += mulMat4Dir(m, bindTan) * w0;
    }
    if (w1 > 0.0 && b1 < p.boneCount) {
        Mat4Col m = p.boneMatrices[b1];
        skinnedPos += mulMat4Point(m, bindPos) * w1;
        skinnedNorm += mulMat4Dir(m, bindNorm) * w1;
        skinnedTan += mulMat4Dir(m, bindTan) * w1;
    }
    if (w2 > 0.0 && b2 < p.boneCount) {
        Mat4Col m = p.boneMatrices[b2];
        skinnedPos += mulMat4Point(m, bindPos) * w2;
        skinnedNorm += mulMat4Dir(m, bindNorm) * w2;
        skinnedTan += mulMat4Dir(m, bindTan) * w2;
    }
    if (w3 > 0.0 && b3 < p.boneCount) {
        Mat4Col m = p.boneMatrices[b3];
        skinnedPos += mulMat4Point(m, bindPos) * w3;
        skinnedNorm += mulMat4Dir(m, bindNorm) * w3;
        skinnedTan += mulMat4Dir(m, bindTan) * w3;
    }
    for (uint k = 0u; hasMore && k < 4u; ++k) {
        float w = wMore[k] * invSum;
        if (w > 0.0 && bMore[k] < p.boneCount) {
            Mat4Col m = p.boneMatrices[bMore[k]];
            skinnedPos += mulMat4Point(m, bindPos) * w;
            skinnedNorm += mulMat4Dir(m, bindNorm) * w;
            skinnedTan += mulMat4Dir(m, bindTan) * w;
        }
    }

    float nLenSq = dot(skinnedNorm, skinnedNorm);
    float3 finalNorm = (nLenSq > 1e-10) ? normalize(skinnedNorm) : bindNorm;

    p.outDeformedPositions[vIdx] = float4(skinnedPos, 1.0);
    p.outDeformedNormals[vIdx] = float4(finalNorm, 0.0);
    // Tangent transformed like the normal; the "no tangent" marker is kept bit-exact so the
    // shading frame still falls back to the UV derivatives.
    uint tanPacked = bindTangentPacked;
    float tLenSq = dot(skinnedTan, skinnedTan);
    if (hasTangent && tLenSq > 1e-10) {
        tanPacked = encodeOctahedralSnorm16Packed(skinnedTan * rsqrt(tLenSq));
    }
    p.outDeformedTangents[vIdx] = tanPacked;
}

// Pass 2: GPU Per-Meshlet Bounding Sphere Refit after Skeletal/Cloth Deformation
struct RefitBoundsParams {
    cyprisme::gpu::GpuMeshlet* meshlets;
    uint* meshletVertices;
    float4* deformedPositions;
    cyprisme::gpu::GpuMeshletBounds* outBounds;
    uint meshletCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct RefitBoundsPush {
    RefitBoundsParams* params;
};

[[vk::push_constant]]
ConstantBuffer<RefitBoundsPush> refitPc;

[shader("compute")]
[numthreads(64, 1, 1)]
void csRefitMeshletBounds(uint3 tid : SV_DispatchThreadID) {
    RefitBoundsParams p = refitPc.params[0];
    uint mIdx = tid.x;
    if (mIdx >= p.meshletCount) {
        return;
    }

    cyprisme::gpu::GpuMeshlet m = p.meshlets[mIdx];
    if (m.vertexCount == 0u) {
        return;
    }

    float3 bmin = float3(1e30, 1e30, 1e30);
    float3 bmax = float3(-1e30, -1e30, -1e30);
    for (uint i = 0u; i < m.vertexCount; ++i) {
        uint vIdx = p.meshletVertices[m.vertexOffset + i];
        float3 pos = p.deformedPositions[vIdx].xyz;
        bmin = min(bmin, pos);
        bmax = max(bmax, pos);
    }

    float3 center = 0.5 * (bmin + bmax);
    float maxDistSq = 0.0;
    for (uint i = 0u; i < m.vertexCount; ++i) {
        uint vIdx = p.meshletVertices[m.vertexOffset + i];
        float3 d = p.deformedPositions[vIdx].xyz - center;
        maxDistSq = max(maxDistSq, dot(d, d));
    }

    float radius = sqrt(maxDistSq) + 1e-4 * kUnitsPerMetre;
    p.meshlets[mIdx].boundingSphere = float4(center, radius);
    // Conservative normal cone disabled during dynamic deformation (1.0 = never backface culled)
    p.meshlets[mIdx].normalCone = float4(kWorldUp, 1.0);

    if (p.outBounds != nullptr) {
        p.outBounds[mIdx].boundingSphere = float4(center, radius);
        p.outBounds[mIdx].normalCone = float4(kWorldUp, 1.0);
    }
}
