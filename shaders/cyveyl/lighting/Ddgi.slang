import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.Lights;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
import cyveyl.pathtracing.RayQueryCommon;
import cyveyl.lighting.DdgiCommon;
#include "cyveyl/material/MaterialEval.slang"

struct DdgiUpdateParams {
    GpuDdgiVolume volume;
    GpuRtMeshData* rtMeshes;
    GpuRtInstanceData* rtInstances;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    float4* rayBuffer; // probeCount * raysPerProbe float4(radiance.rgb, hitDist)
    uint lightCount;
    uint tlasIndex;
    uint irrStorageIndex;
    uint visStorageIndex;
    uint frameIndex;
    uint flags; // bit0=multiScaleAtmosphere
    uint pad0;
    uint pad1;
};

struct DdgiPushConstants {
    DdgiUpdateParams* params;
};

[[vk::push_constant]]
ConstantBuffer<DdgiPushConstants> pc;

// Spherical Fibonacci direction on unit sphere with per-frame golden-angle rotation
float3 sphericalFibonacciDir(uint idx, uint count, uint frameIdx) {
    float n = float(max(count, 1u));
    float fi = float(idx) + 0.5;
    float phi = kTwoPi * frac(fi * 0.61803398875 + float(frameIdx & 255u) * 0.38196601125);
    float cosTheta = 1.0 - 2.0 * (fi / n);
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    return float3(cos(phi) * sinTheta, cosTheta, sin(phi) * sinTheta);
}

// Pass 1: Trace N spherical Fibonacci rays per probe via VK_KHR_ray_query (with multi-bounce feedback)
[shader("compute")]
[numthreads(64, 1, 1)]
void csDdgiTraceProbes(uint3 tid : SV_DispatchThreadID) {
    DdgiUpdateParams p = pc.params[0];
    uint3 dims = p.volume.gridCountsAndRays.xyz;
    uint raysPerProbe = p.volume.gridCountsAndRays.w;
    uint probeCount = dims.x * dims.y * dims.z;
    uint totalRays = probeCount * raysPerProbe;
    uint globalIdx = tid.x;
    if (globalIdx >= totalRays) {
        return;
    }

    uint probeIdx = globalIdx / raysPerProbe;
    uint rayIdx = globalIdx % raysPerProbe;

    uint px = probeIdx % dims.x;
    uint pz = (probeIdx / dims.x) % dims.z;
    uint py = probeIdx / (dims.x * dims.z);
    float3 probePos = ddgiProbeWorldPos(uint3(px, py, pz), p.volume);
    float3 rayDir = sphericalFibonacciDir(rayIdx, raysPerProbe, p.frameIndex);

    GpuSkyParams sky = p.sky[0];
    RtSurfaceHit hit = traceClosestHit(p.tlasIndex, probePos, rayDir, 0.02 * kUnitsPerMetre,
                                       200.0 * kUnitsPerMetre, p.rtMeshes, p.rtInstances,
                                       p.materials);
    if (!hit.hit) {
        // No decorative sun disk: the sun reaches the probes as the directional light sampled at
        // the ray hits below (the disk on top would count it twice), and a 2-degree disk hit by
        // one ray out of a few dozen only makes the probes flicker.
        float3 skyRad =
            evaluatePhysicalSkyWithCloudsEx(rayDir, sky, (p.flags & 1u) != 0u, 0.0, false);
        p.rayBuffer[globalIdx] = float4(min(skyRad, float3(16.0)), 200.0 * kUnitsPerMetre);
        return;
    }

    // Backface hit -> negative hit distance signals probe inside geometry
    if (!hit.frontFace) {
        p.rayBuffer[globalIdx] = float4(0.0, 0.0, 0.0, -hit.t * 0.2);
        return;
    }

    ResolvedSurfaceMaterial rm = resolveMaterialTexturesForView(
        p.materials[hit.materialIndex], hit.uv, hit.normal, hit.tangent, hit.bitangent, 2.0,
        -rayDir);
    GpuMaterial mat = rm.mat;
    float3 N = rm.normal;
    float3 albedo = mat.baseColorWeight.rgb * mat.baseColorWeight.w *
                    (1.0 - clamp(mat.baseParams.x, 0.0, 1.0));
    float3 radiance = mat.emissionAndFuzzRough.rgb;

    // Direct light at the probe ray hit: shared light model, one stochastic sample per light
    // (area lights sampled on their surface/cone, spot cone, sphere, rect, directional cone)
    RngState rng = RngState(globalIdx * 9781u + p.frameIndex * 6271u + 17u);
    for (uint li = 0u; li < p.lightCount; ++li) {
        LightSample ls = sampleLight(p.lights[li], hit.posCamRel, rng.nextFloat2());
        float NdotL = max(dot(N, ls.wi), 0.0);
        if (!ls.valid || NdotL <= 1e-4) {
            continue;
        }
        float3 so = offsetRayOrigin(hit.posCamRel, hit.geomNormal, ls.wi);
        float maxDist =
            (ls.dist >= kLightInfiniteDistance) ? 200.0 * kUnitsPerMetre : ls.dist * (1.0 - 1e-3);
        if (!traceShadowRay(p.tlasIndex, so, ls.wi, 1e-3 * kUnitsPerMetre, maxDist, p.rtMeshes,
                            p.rtInstances, p.materials)) {
            radiance += albedo * kInvPi * ls.Li * (NdotL / ls.pdf);
        }
    }

    // Recursive multi-bounce GI feedback from previous frame DDGI volume!
    if ((p.volume.flags & 2u) != 0u) {
        float3 prevGi = sampleDdgiIrradiance(hit.posCamRel, N, -rayDir, p.volume);
        radiance += albedo * kInvPi * prevGi * 0.85;
    }

    p.rayBuffer[globalIdx] = float4(min(max(radiance, float3(0.0)), float3(16.0)), hit.t);
}

// Map border pixel inside an (interiorRes + 2) octahedral tile to its wrapped interior coordinate
int2 wrapOctBorder(int2 localPx, int interiorRes) {
    int2 p = localPx - int2(1, 1);
    bool left = (p.x < 0);
    bool right = (p.x >= interiorRes);
    bool top = (p.y < 0);
    bool bottom = (p.y >= interiorRes);
    if ((left || right) && (top || bottom)) {
        // Corner wraps diagonally to opposite interior corner
        return int2(left ? (interiorRes - 1) : 0, top ? (interiorRes - 1) : 0);
    }
    if (left) return int2(0, interiorRes - 1 - p.y);
    if (right) return int2(interiorRes - 1, interiorRes - 1 - p.y);
    if (top) return int2(interiorRes - 1 - p.x, 0);
    if (bottom) return int2(interiorRes - 1 - p.x, interiorRes - 1);
    return p;
}

// One work-group == one probe in both update passes: the probe's ray directions (Fibonacci trig)
// and ray results are computed/fetched ONCE into groupshared memory instead of once per texel.
static const uint kDdgiMaxCachedRays = 256u;
groupshared float4 gsDdgiRayDir[kDdgiMaxCachedRays]; // xyz = direction
groupshared float4 gsDdgiRayVal[kDdgiMaxCachedRays]; // rgb = radiance, w = hit distance

void cacheProbeRays(DdgiUpdateParams p, uint rayBase, uint raysPerProbe, uint gi) {
    uint cached = min(raysPerProbe, kDdgiMaxCachedRays);
    for (uint r = gi; r < cached; r += 64u) {
        gsDdgiRayDir[r] = float4(sphericalFibonacciDir(r, raysPerProbe, p.frameIndex), 0.0);
        gsDdgiRayVal[r] = p.rayBuffer[rayBase + r];
    }
    GroupMemoryBarrierWithGroupSync();
}

void fetchProbeRay(DdgiUpdateParams p, uint rayBase, uint raysPerProbe, uint r, out float3 dir,
                   out float4 val) {
    if (r < kDdgiMaxCachedRays) {
        dir = gsDdgiRayDir[r].xyz;
        val = gsDdgiRayVal[r];
    } else {
        dir = sphericalFibonacciDir(r, raysPerProbe, p.frameIndex);
        val = p.rayBuffer[rayBase + r];
    }
}

// Pass 2: Blend cosine-weighted irradiance into 8x8 octahedral probe tiles (6x6 interior + 1px border)
[shader("compute")]
[numthreads(8, 8, 1)]
void csDdgiUpdateIrradiance(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID,
                            uint gi : SV_GroupIndex) {
    DdgiUpdateParams p = pc.params[0];
    uint3 dims = p.volume.gridCountsAndRays.xyz;
    uint probeIdx = gid.x;
    uint probeCount = dims.x * dims.y * dims.z;
    if (probeIdx >= probeCount) {
        return;
    }

    uint px = probeIdx % dims.x;
    uint pz = (probeIdx / dims.x) % dims.z;
    uint py = probeIdx / (dims.x * dims.z);
    uint col = pz * dims.x + px;
    uint row = py;

    int2 wrapped = wrapOctBorder(int2(gtid.xy), 6);
    float2 octCoord = ((float2(wrapped) + 0.5) / 6.0) * 2.0 - 1.0;
    float3 texelDir = octDecodeDir(octCoord);

    uint raysPerProbe = p.volume.gridCountsAndRays.w;
    uint rayBase = probeIdx * raysPerProbe;
    cacheProbeRays(p, rayBase, raysPerProbe, gi); // group-uniform (probeIdx is per group)

    float3 sumIrr = float3(0.0);
    float sumW = 0.0;
    for (uint r = 0u; r < raysPerProbe; ++r) {
        float3 rayDir;
        float4 rayVal;
        fetchProbeRay(p, rayBase, raysPerProbe, r, rayDir, rayVal);
        if (rayVal.w < 0.0) {
            continue; // Ignore backface rays
        }
        float w = max(dot(texelDir, rayDir), 0.0);
        if (w > 1e-4) {
            sumIrr += rayVal.rgb * w;
            sumW += w;
        }
    }

    // Cosine hemisphere normalization (2*pi / pi = 2.0 average -> * pi for irradiance)
    float3 newIrr = (sumW > 1e-4) ? (sumIrr / sumW) * kPi : float3(0.0);
    float3 encodedNew = sqrt(max(newIrr, float3(0.0))); // Gamma-2 perceptual storage

    RWTexture2D<float4> outIrr = gStorageTextures[NonUniformResourceIndex(p.irrStorageIndex)];
    uint2 dstPx = uint2(col * 8u + gtid.x, row * 8u + gtid.y);
    float hyst = ((p.volume.flags & 2u) != 0u) ? clamp(p.volume.biasAndStrength.w, 0.0, 0.97) : 0.0;
    float3 prevEnc = (hyst > 0.0) ? outIrr[dstPx].rgb : encodedNew;
    float3 blended = lerp(encodedNew, prevEnc, hyst);
    outIrr[dstPx] = float4(blended, 1.0);
}

// Pass 3: Blend Chebyshev distance moments into 16x16 octahedral probe tiles (14x14 interior + 1px border)
[shader("compute")]
[numthreads(8, 8, 1)]
void csDdgiUpdateVisibility(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID,
                            uint gi : SV_GroupIndex) {
    DdgiUpdateParams p = pc.params[0];
    uint3 dims = p.volume.gridCountsAndRays.xyz;
    uint probeIdx = gid.x;
    uint probeCount = dims.x * dims.y * dims.z;
    if (probeIdx >= probeCount) {
        return;
    }

    uint px = probeIdx % dims.x;
    uint pz = (probeIdx / dims.x) % dims.z;
    uint py = probeIdx / (dims.x * dims.z);
    uint col = pz * dims.x + px;
    uint row = py;

    uint raysPerProbe = p.volume.gridCountsAndRays.w;
    uint rayBase = probeIdx * raysPerProbe;
    float maxDist = max(p.volume.originCamRelAndSpacing.w * 1.5, 2.0 * kUnitsPerMetre);
    float hyst = ((p.volume.flags & 2u) != 0u) ? clamp(p.volume.biasAndStrength.w, 0.0, 0.97) : 0.0;
    cacheProbeRays(p, rayBase, raysPerProbe, gi);
    RWTexture2D<float4> outVis = gStorageTextures[NonUniformResourceIndex(p.visStorageIndex)];

    // Each 8x8 group updates a 2x2 quad of the 16x16 tile
    [unroll]
    for (uint oy = 0u; oy < 2u; ++oy) {
        [unroll]
        for (uint ox = 0u; ox < 2u; ++ox) {
            uint2 localPx = uint2(gtid.x * 2u + ox, gtid.y * 2u + oy);
            int2 wrapped = wrapOctBorder(int2(localPx), 14);
            float2 octCoord = ((float2(wrapped) + 0.5) / 14.0) * 2.0 - 1.0;
            float3 texelDir = octDecodeDir(octCoord);

            float sumD = 0.0;
            float sumD2 = 0.0;
            float sumW = 0.0;
            for (uint r = 0u; r < raysPerProbe; ++r) {
                float3 rayDir;
                float4 rayVal;
                fetchProbeRay(p, rayBase, raysPerProbe, r, rayDir, rayVal);
                // Moments are stored in METRES: the atlas is RG16F, whose range (65504) a squared
                // distance in cm (d^2 > 65504 beyond 2.56 m) would overflow.
                float d = min(abs(rayVal.w), maxDist) * kMetresPerUnit;
                float w = pow(max(dot(texelDir, rayDir), 0.0), 16.0);
                if (w > 1e-5) {
                    sumD += d * w;
                    sumD2 += d * d * w;
                    sumW += w;
                }
            }
            const float maxDistMetres = maxDist * kMetresPerUnit;
            float2 moments = (sumW > 1e-5) ? float2(sumD / sumW, sumD2 / sumW)
                                           : float2(maxDistMetres, maxDistMetres * maxDistMetres);
            uint2 dstPx = uint2(col * 16u + localPx.x, row * 16u + localPx.y);
            float2 prev = (hyst > 0.0) ? outVis[dstPx].xy : moments;
            outVis[dstPx] = float4(lerp(moments, prev, hyst), 0.0, 1.0);
        }
    }
}
