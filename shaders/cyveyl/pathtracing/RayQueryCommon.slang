module RayQueryCommon;

import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.SurfaceFrame;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;

// Matches cyveyl::scene::GpuRtMeshData (64 bytes)
public struct GpuRtMeshData {
    public float4* positions;
    public float4* normals;
    public float2* uvs;
    public uint* indices;
    public uint* clusterTriOffsets;
    public uint surfaceFlags;
    public uint triangleCount;
    public uint vertexCount;
    public uint clusterCount;
    public uint pad0;
    public uint pad1;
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
    public bool frontFace;
    public float t;
    public float3 posCamRel;
    public float3 normal;
    public float3 geomNormal;
    public float3 tangent;
    public float3 bitangent;
    public float2 uv;
    public uint materialIndex;
    public uint instanceIndex;
    public uint globalTriangle; // mesh triangle index (cluster offset applied)
    public float2 barycentrics; // (b1, b2) of the committed triangle hit
};

public static const uint kSurfaceFlagAlphaMasked = (1u << 1u);

uint rtResolveGlobalTriangle(GpuRtMeshData mesh, uint geomIdx, uint primIdx) {
    uint globalTri = primIdx;
    if (mesh.clusterCount > 0u) {
        globalTri += mesh.clusterTriOffsets[min(geomIdx, mesh.clusterCount - 1u)];
    }
    return globalTri;
}

// Alpha test of a non-opaque candidate (RayQuery traversal AND hardware any-hit shaders).
// Uses the shared materialAlphaTestPasses(): untextured masked surfaces are opaque.
public bool rtAlphaTestPasses(GpuRtInstanceData inst, GpuRtMeshData* rtMeshes,
                              GpuMaterial* materials, uint geomIdx, uint primIdx, float2 b2) {
    if ((inst.surfaceFlags & kSurfaceFlagAlphaMasked) == 0u) {
        return true;
    }
    GpuMaterial mat = materials[inst.materialIndex];
    if (mat.albedoTexIndex == 0xFFFFFFFFu || mat.samplerIndex == 0xFFFFFFFFu) {
        return true;
    }
    GpuRtMeshData mesh = rtMeshes[inst.rtMeshIndex];
    uint globalTri = rtResolveGlobalTriangle(mesh, geomIdx, primIdx);
    uint i0 = mesh.indices[globalTri * 3u + 0u];
    uint i1 = mesh.indices[globalTri * 3u + 1u];
    uint i2 = mesh.indices[globalTri * 3u + 2u];
    float3 bary = float3(1.0 - b2.x - b2.y, b2.x, b2.y);
    float2 uv = mesh.uvs[i0] * bary.x + mesh.uvs[i1] * bary.y + mesh.uvs[i2] * bary.z;
    mat.surfaceFlags |= kMaterialFlagAlphaMasked; // instance flag is authoritative here
    return materialAlphaTestPasses(mat, uv, 0.0);
}

// Full surface reconstruction of a committed triangle hit (shared by RayQuery and HW RT).
// N: inverse-transpose; T: vertex tangent when RtScene provides one (asuint(normal.w) != 0 is an
// octahedral packed tangent), otherwise the triangle dP/du; Gram-Schmidt; handedness from UVs.
// normal/geomNormal are flipped to face the incoming ray; frontFace tells the winding side.
public RtSurfaceHit buildRtSurfaceHit(GpuRtInstanceData inst, GpuRtMeshData mesh, uint instanceIdx,
                                      uint geomIdx, uint primIdx, float2 b2, float tHit,
                                      float3 rayDir) {
    return buildRtSurfaceHitTriangle(inst, mesh, instanceIdx,
                                     rtResolveGlobalTriangle(mesh, geomIdx, primIdx), b2, tHit,
                                     rayDir);
}

// Camera-relative position of a point given by its triangle and barycentrics (ReSTIR PT stores
// reconnection vertices this way, so they follow the geometry when it moves).
public float3 rtTrianglePointCamRel(GpuRtInstanceData inst, GpuRtMeshData mesh, uint globalTri,
                                    float2 b2) {
    uint i0 = mesh.indices[globalTri * 3u + 0u];
    uint i1 = mesh.indices[globalTri * 3u + 1u];
    uint i2 = mesh.indices[globalTri * 3u + 2u];
    float3 localPos = mesh.positions[i0].xyz * (1.0 - b2.x - b2.y) + mesh.positions[i1].xyz * b2.x +
                      mesh.positions[i2].xyz * b2.y;
    return mulMat4Point(inst.modelMatrix, localPos);
}

// Same reconstruction from the mesh triangle index (cluster offset already applied).
public RtSurfaceHit buildRtSurfaceHitTriangle(GpuRtInstanceData inst, GpuRtMeshData mesh,
                                              uint instanceIdx, uint globalTri, float2 b2,
                                              float tHit, float3 rayDir) {
    RtSurfaceHit outHit;
    outHit.hit = true;
    outHit.t = tHit;
    outHit.instanceIndex = instanceIdx;
    outHit.globalTriangle = globalTri;
    outHit.barycentrics = b2;
    float3 bary = float3(1.0 - b2.x - b2.y, b2.x, b2.y);

    uint i0 = mesh.indices[globalTri * 3u + 0u];
    uint i1 = mesh.indices[globalTri * 3u + 1u];
    uint i2 = mesh.indices[globalTri * 3u + 2u];

    float3 p0 = mesh.positions[i0].xyz;
    float3 p1 = mesh.positions[i1].xyz;
    float3 p2 = mesh.positions[i2].xyz;
    float3 localPos = p0 * bary.x + p1 * bary.y + p2 * bary.z;

    float4 n0 = mesh.normals[i0];
    float4 n1 = mesh.normals[i1];
    float4 n2 = mesh.normals[i2];
    float3 nSum = n0.xyz * bary.x + n1.xyz * bary.y + n2.xyz * bary.z;
    float3 geomCross = cross(p1 - p0, p2 - p0);
    float3 localGeomN = (dot(geomCross, geomCross) > 1e-20) ? geomCross : kWorldUp;
    float3 localN = (dot(nSum, nSum) > 1e-12) ? nSum : localGeomN;

    float2 uv0 = mesh.uvs[i0];
    float2 uv1 = mesh.uvs[i1];
    float2 uv2 = mesh.uvs[i2];

    uint tp0 = asuint(n0.w);
    uint tp1 = asuint(n1.w);
    uint tp2 = asuint(n2.w);
    bool hasVertexTangent = (tp0 != 0u) && (tp1 != 0u) && (tp2 != 0u) &&
                            !(tp0 == kCyprismeNoTangentPacked && tp1 == kCyprismeNoTangentPacked &&
                              tp2 == kCyprismeNoTangentPacked);
    float3 localT = float3(0.0);
    if (hasVertexTangent) {
        localT = decodeOctahedralSnorm16Packed(tp0) * bary.x +
                 decodeOctahedralSnorm16Packed(tp1) * bary.y +
                 decodeOctahedralSnorm16Packed(tp2) * bary.z;
    }
    float3 dpdu;
    float3 dpdv;
    bool uvValid = computeTriangleUvDerivatives(p0, p1, p2, uv0, uv1, uv2, dpdu, dpdv);

    outHit.posCamRel = mulMat4Point(inst.modelMatrix, localPos);
    float3 N;
    float3 T;
    float3 B;
    buildWorldShadingFrame(inst.modelMatrix, inst.invModelMatrix, localN, localT, hasVertexTangent,
                           dpdu, dpdv, uvValid, N, T, B);
    float3 Ng = transformNormalInvTranspose(inst.invModelMatrix, localGeomN);
    outHit.frontFace = (dot(Ng, -rayDir) >= 0.0);
    if (!outHit.frontFace) {
        Ng = -Ng;
    }
    // Put the shading normal on the side of the surface the ray arrives from (Ng now faces the
    // ray). Flipping on dot(N, -rayDir) < 0 alone also flipped the smooth normal of a FRONT hit
    // past the silhouette of a curved mesh, which then pointed into the surface (lit from
    // behind): such a normal is bent back to grazing instead.
    if (dot(N, Ng) < 0.0) {
        flipShadingFrame(N, T, B);
    }
    ensureShadingFrameFacesView(-rayDir, N, T, B);
    outHit.normal = N;
    outHit.tangent = T;
    outHit.bitangent = B;
    outHit.geomNormal = Ng;
    outHit.uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    outHit.materialIndex = inst.materialIndex;
    return outHit;
}

// Robust secondary-ray origin: offset along the geometric normal on the side of the outgoing
// direction (geomNormal already faces the incoming ray). 1 mm absolute offset plus a relative
// term (1e-5 x the largest camera-relative coordinate) for float precision far from the camera.
public float3 offsetRayOrigin(float3 pos, float3 geomNormalFacingRay, float3 newDir) {
    float s = (dot(newDir, geomNormalFacingRay) >= 0.0) ? 1.0 : -1.0;
    float scale = 1e-3 * kUnitsPerMetre + 1e-5 * max(abs(pos.x), max(abs(pos.y), abs(pos.z)));
    return pos + geomNormalFacingRay * (s * scale);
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
            GpuRtInstanceData inst = rtInstances[q.CandidateInstanceID()];
            if (rtAlphaTestPasses(inst, rtMeshes, materials, q.CandidateGeometryIndex(),
                                  q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) {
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
    outHit.frontFace = true;
    outHit.t = tMax;
    outHit.posCamRel = float3(0.0);
    outHit.normal = kWorldUp;
    outHit.geomNormal = kWorldUp;
    outHit.tangent = float3(1.0, 0.0, 0.0);
    outHit.bitangent = float3(0.0, 1.0, 0.0);
    outHit.uv = float2(0.0);
    outHit.materialIndex = 0u;
    outHit.instanceIndex = 0u;
    outHit.globalTriangle = 0u;
    outHit.barycentrics = float2(0.0);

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
            GpuRtInstanceData inst = rtInstances[q.CandidateInstanceID()];
            if (rtAlphaTestPasses(inst, rtMeshes, materials, q.CandidateGeometryIndex(),
                                  q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return outHit;
    }

    GpuRtInstanceData inst = rtInstances[q.CommittedInstanceID()];
    GpuRtMeshData mesh = rtMeshes[inst.rtMeshIndex];
    return buildRtSurfaceHit(inst, mesh, q.CommittedInstanceID(), q.CommittedGeometryIndex(),
                             q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics(),
                             q.CommittedRayT(), dir);
}
