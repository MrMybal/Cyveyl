module RayQueryCommon;

import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.material.OpenPbrBsdf;

// Matches cyveyl::scene::GpuRtMeshData (48 bytes)
public struct GpuRtMeshData {
    public float4* positions;
    public float4* normals;
    public float2* uvs;
    public uint* indices;
    public uint surfaceFlags;
    public uint triangleCount;
    public uint vertexCount;
    public uint pad0;
};

// Matches cyveyl::scene::GpuRtInstanceData (144 bytes)
public struct GpuRtInstanceData {
    public Mat4Col modelMatrix;
    public Mat4Col invModelMatrix;
    public uint rtMeshIndex;
    public uint materialIndex;
    public uint surfaceFlags;
    public uint pad0;
};

public struct RtSurfaceHit {
    public bool hit;
    public float t;
    public float3 posCamRel;
    public float3 normal;
    public float3 geomNormal;
    public float3 tangent;
    public float3 bitangent;
    public float2 uv;
    public uint materialIndex;
    public uint instanceIndex;
};

static const uint kSurfaceFlagAlphaMasked = (1u << 1u);

bool evaluateAlphaMaskCandidate(GpuRtInstanceData inst, GpuRtMeshData* rtMeshes,
                                GpuMaterial* materials, uint primIdx, float2 b2) {
    GpuMaterial mat = materials[inst.materialIndex];
    if (mat.albedoTexIndex != 0xFFFFFFFFu && mat.samplerIndex != 0xFFFFFFFFu) {
        GpuRtMeshData mesh = rtMeshes[inst.rtMeshIndex];
        uint i0 = mesh.indices[primIdx * 3u + 0u];
        uint i1 = mesh.indices[primIdx * 3u + 1u];
        uint i2 = mesh.indices[primIdx * 3u + 2u];
        float3 bary = float3(1.0 - b2.x - b2.y, b2.x, b2.y);
        float2 uv = mesh.uvs[i0] * bary.x + mesh.uvs[i1] * bary.y + mesh.uvs[i2] * bary.z;
        Texture2D<float4> albTex = gSampledTextures[NonUniformResourceIndex(mat.albedoTexIndex)];
        SamplerState samp = gSamplers[NonUniformResourceIndex(mat.samplerIndex)];
        float alpha = albTex.SampleLevel(samp, uv, 0.0).a;
        return alpha >= mat.alphaCutoff;
    }
    // Untextured fallback procedural alpha-mask test
    return (b2.x + b2.y) > 0.15;
}

public bool traceShadowRay(uint tlasIndex, float3 origin, float3 dir, float tMin, float tMax,
                           GpuRtMeshData* rtMeshes, GpuRtInstanceData* rtInstances,
                           GpuMaterial* materials) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;

    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(tlasIndex)];
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);

    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint instIdx = q.CandidateInstanceID();
            GpuRtInstanceData inst = rtInstances[instIdx];
            if ((inst.surfaceFlags & kSurfaceFlagAlphaMasked) != 0u) {
                if (evaluateAlphaMaskCandidate(inst, rtMeshes, materials,
                                               q.CandidatePrimitiveIndex(),
                                               q.CandidateTriangleBarycentrics())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            } else {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

public RtSurfaceHit traceClosestHit(uint tlasIndex, float3 origin, float3 dir, float tMin,
                                    float tMax, GpuRtMeshData* rtMeshes,
                                    GpuRtInstanceData* rtInstances, GpuMaterial* materials) {
    RtSurfaceHit outHit;
    outHit.hit = false;
    outHit.t = tMax;
    outHit.posCamRel = float3(0.0);
    outHit.normal = float3(0.0, 1.0, 0.0);
    outHit.geomNormal = float3(0.0, 1.0, 0.0);
    outHit.tangent = float3(1.0, 0.0, 0.0);
    outHit.bitangent = float3(0.0, 0.0, 1.0);
    outHit.uv = float2(0.0);
    outHit.materialIndex = 0u;
    outHit.instanceIndex = 0u;

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;

    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(tlasIndex)];
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);

    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint instIdx = q.CandidateInstanceID();
            GpuRtInstanceData inst = rtInstances[instIdx];
            if ((inst.surfaceFlags & kSurfaceFlagAlphaMasked) != 0u) {
                if (evaluateAlphaMaskCandidate(inst, rtMeshes, materials,
                                               q.CandidatePrimitiveIndex(),
                                               q.CandidateTriangleBarycentrics())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            } else {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return outHit;
    }

    outHit.hit = true;
    outHit.t = q.CommittedRayT();
    outHit.instanceIndex = q.CommittedInstanceID();
    uint primIdx = q.CommittedPrimitiveIndex();
    float2 b2 = q.CommittedTriangleBarycentrics();
    float3 bary = float3(1.0 - b2.x - b2.y, b2.x, b2.y);

    GpuRtInstanceData inst = rtInstances[outHit.instanceIndex];
    GpuRtMeshData mesh = rtMeshes[inst.rtMeshIndex];

    uint i0 = mesh.indices[primIdx * 3u + 0u];
    uint i1 = mesh.indices[primIdx * 3u + 1u];
    uint i2 = mesh.indices[primIdx * 3u + 2u];

    float3 p0 = mesh.positions[i0].xyz;
    float3 p1 = mesh.positions[i1].xyz;
    float3 p2 = mesh.positions[i2].xyz;
    float3 localPos = p0 * bary.x + p1 * bary.y + p2 * bary.z;

    float3 n0 = mesh.normals[i0].xyz;
    float3 n1 = mesh.normals[i1].xyz;
    float3 n2 = mesh.normals[i2].xyz;
    float3 nSum = n0 * bary.x + n1 * bary.y + n2 * bary.z;
    float3 geomCross = cross(p1 - p0, p2 - p0);
    float3 localGeomN = (dot(geomCross, geomCross) > 1e-12) ? normalize(geomCross)
                                                             : float3(0.0, 1.0, 0.0);
    float3 localN = (dot(nSum, nSum) > 1e-12) ? normalize(nSum) : localGeomN;

    float2 uv0 = mesh.uvs[i0];
    float2 uv1 = mesh.uvs[i1];
    float2 uv2 = mesh.uvs[i2];

    outHit.posCamRel = mulMat4Point(inst.modelMatrix, localPos);
    outHit.normal = normalize(mulMat4Dir(inst.modelMatrix, localN));
    outHit.geomNormal = normalize(mulMat4Dir(inst.modelMatrix, localGeomN));
    if (dot(outHit.geomNormal, -dir) < 0.0) {
        outHit.geomNormal = -outHit.geomNormal;
    }
    if (dot(outHit.normal, -dir) < 0.0) {
        outHit.normal = -outHit.normal;
    }
    buildOrthonormalBasis(outHit.normal, outHit.tangent, outHit.bitangent);
    outHit.uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    outHit.materialIndex = inst.materialIndex;
    return outHit;
}
