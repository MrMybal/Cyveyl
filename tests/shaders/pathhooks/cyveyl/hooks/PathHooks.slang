// Test host module of the path-tracer shader hooks (tests/PathHooksRegression.cpp). It replaces
// shaders/cyveyl/hooks/PathHooks.slang: this directory comes first in the include path of the
// test's hooked programs (build/shaders-pathhooks-test).
//
// PathHookContext::hostData -> PathHookTestData (host-visible buffer of the test):
//   mode bit0: terminate every vertex of bounce >= 2 (cachedRadiance = 0)
//   mode bit1: sample the direction through the CyveylBsdf adapter with Cyveyl's random numbers
//              (must give exactly Cyveyl's own image)
//   mode bit2: host material 7 -> blue diffuse
// With hostData = 0 every hook does nothing.
module PathHooks;

import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.BsdfAdapter;

public static const uint kPathHookWavefront = 0u;
public static const uint kPathHookOfflineQuery = 2u;
public static const uint kPathHookOfflineRtPipe = 3u;

public struct PathHookContext {
    public uint64_t hostData;
    public uint2 pixel;
    public uint pixelIndex;
    public uint width;
    public uint frameIndex;
    public uint sampleIndex;
    public uint seed;
    public uint program;
};

public struct PathVertex {
    public float3 position;
    public float3 normal;
    public float3 tangent;
    public float3 bitangent;
    public float3 geomNormal;
    public float3 wo;
    public float roughness;
    public float3 diffuseAlbedo;
    public float3 specularAlbedo;
    public float3 throughput;
    public float3 radiance;
    public uint materialIndex;
    public uint hostMaterialId;
    public uint bounce;
    public bool frontFace;
};

// Mirrors PathHookTestData of tests/PathHooksRegression.cpp (uints)
struct PathHookTestData {
    uint mode;
    uint resolveCalls;
    uint hostMaterialMask; // bit per host material id seen (ids < 32)
    uint terminateCalls;
    uint terminated;
    uint sampleCalls;
    uint recordCalls;
    uint endPathCalls;
    uint recordedVertices;
    uint programMask;      // bit per ctx.program; 0x100 = CYVEYL_COOPVEC variant
    uint badContext;       // pixel / index / seed inconsistencies
    uint badVertex;        // non-unit normal / wo, throughput <= 0
    uint maxBounce;
    uint badContextBits;   // pad0: which context check failed
    uint badVertexBits;    // pad1: which vertex check failed
    uint pad2;
    uint maxVertexRadiance; // float bits of the largest PathVertex::radiance component (>= 0)
    uint maxPathRadiance;   // float bits of the largest pathHookEndPath radiance component
    uint badRadiance;       // PathVertex::radiance negative or not finite
    uint pad3;
};

void markCall(PathHookContext ctx, PathHookTestData* d) {
    uint mark = 1u << ctx.program;
#if defined(CYVEYL_COOPVEC)
    mark |= 0x100u;
#endif
    InterlockedOr(d->programMask, mark);
    uint bad = (ctx.width == 0u ? 1u : 0u) | (ctx.pixel.x >= ctx.width ? 2u : 0u) |
               (ctx.pixelIndex != ctx.pixel.y * ctx.width + ctx.pixel.x ? 4u : 0u) |
               (ctx.seed == 0u ? 8u : 0u);
    if (bad != 0u) {
        InterlockedAdd(d->badContext, 1u);
        InterlockedOr(d->badContextBits, bad);
    }
}

void checkVertex(PathVertex v, PathHookTestData* d) {
    uint bad = (abs(length(v.normal) - 1.0) > 1e-2 ? 1u : 0u) |
               (abs(length(v.wo) - 1.0) > 1e-2 ? 2u : 0u) |
               (any(v.throughput < float3(0.0)) ? 4u : 0u) |
               (all(v.throughput <= float3(0.0)) ? 8u : 0u) |
               (dot(v.geomNormal, v.wo) < -1e-3 ? 16u : 0u);
    if (bad != 0u) {
        InterlockedAdd(d->badVertex, 1u);
        InterlockedOr(d->badVertexBits, bad);
    }
    InterlockedMax(d->maxBounce, v.bounce);
    // The radiance gathered up to a vertex is part of what the path ends with: never more.
    if (any(isnan(v.radiance)) || any(isinf(v.radiance)) || any(v.radiance < float3(0.0))) {
        InterlockedAdd(d->badRadiance, 1u);
    } else {
        InterlockedMax(d->maxVertexRadiance, asuint(max(v.radiance.x, max(v.radiance.y, v.radiance.z))));
    }
}

public void pathHookResolveMaterial(PathHookContext ctx, uint hostMaterialId, float2 uv,
                                   float3 normal, float3 tangent, float3 bitangent, float3 wo,
                                   inout GpuMaterial mat) {
    if (ctx.hostData == 0ull) {
        return;
    }
    PathHookTestData* d = (PathHookTestData*)ctx.hostData;
    markCall(ctx, d);
    InterlockedAdd(d->resolveCalls, 1u);
    InterlockedOr(d->hostMaterialMask, 1u << min(hostMaterialId, 31u));
    if ((d->mode & 4u) != 0u && hostMaterialId == 7u) {
        mat.baseColorWeight = float4(0.05, 0.10, 0.90, 1.0);
        mat.baseParams.x = 0.0;
        mat.baseParams.y = 1.0;
    }
}

public bool pathHookTerminate(PathHookContext ctx, PathVertex v, out float3 cachedRadiance) {
    cachedRadiance = float3(0.0);
    if (ctx.hostData == 0ull) {
        return false;
    }
    PathHookTestData* d = (PathHookTestData*)ctx.hostData;
    markCall(ctx, d);
    checkVertex(v, d);
    InterlockedAdd(d->terminateCalls, 1u);
    if ((d->mode & 1u) != 0u && v.bounce >= 2u) {
        InterlockedAdd(d->terminated, 1u);
        return true;
    }
    return false;
}

public bool pathHookSampleDirection(PathHookContext ctx, PathVertex v, CyveylBsdf bsdf, float2 u,
                                    float uLobe, out BsdfSample s) {
    s = makeInvalidBsdfSample(v.normal);
    if (ctx.hostData == 0ull) {
        return false;
    }
    PathHookTestData* d = (PathHookTestData*)ctx.hostData;
    InterlockedAdd(d->sampleCalls, 1u);
    if ((d->mode & 2u) != 0u) {
        s = bsdf.sample(v.wo, u, uLobe);
        return true;
    }
    return false;
}

public float pathHookDirectionPdf(PathHookContext ctx, PathVertex v, CyveylBsdf bsdf, float3 wi,
                                  float bsdfPdf) {
    return bsdfPdf;
}

public void pathHookRecordVertex(PathHookContext ctx, PathVertex v, BsdfSample s,
                                 float3 radianceSoFar) {
    if (ctx.hostData == 0ull) {
        return;
    }
    PathHookTestData* d = (PathHookTestData*)ctx.hostData;
    InterlockedAdd(d->recordCalls, 1u);
}

public void pathHookEndPath(PathHookContext ctx, float3 pathRadiance, uint recordedVertices) {
    if (ctx.hostData == 0ull) {
        return;
    }
    PathHookTestData* d = (PathHookTestData*)ctx.hostData;
    InterlockedAdd(d->endPathCalls, 1u);
    InterlockedAdd(d->recordedVertices, recordedVertices);
    const float pathMax = max(pathRadiance.x, max(pathRadiance.y, pathRadiance.z));
    if (pathMax >= 0.0 && !isinf(pathMax)) {
        InterlockedMax(d->maxPathRadiance, asuint(pathMax));
    }
}
