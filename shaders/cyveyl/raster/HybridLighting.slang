import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
import cyveyl.pathtracing.RayQueryCommon;
#include "cyveyl/material/MaterialEval.slang"

struct GpuLight {
    float4 posOrDirAndType;
    float4 colorAndIntensity;
    float4 radiusAndRange;
    uint flags;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct HybridParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuRtMeshData* rtMeshes;
    GpuRtInstanceData* rtInstances;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    uint lightCount;
    uint tlasIndex;
    uint visBufferSampledIndex;
    uint outHdrStorageIndex;
    uint outMotionStorageIndex;
    uint width;
    uint height;
    uint flags; // bit0=multiScaleAtmosphere
};

struct HybridPushConstants {
    HybridParams* params;
};

[[vk::push_constant]]
ConstantBuffer<HybridPushConstants> pc;

// Mode 2 — Hybrid: Visibility Buffer primary geometry + VK_KHR_ray_query soft shadows & 1-bounce GI/reflections
[shader("compute")]
[numthreads(8, 8, 1)]
void csHybridLighting(uint3 tid : SV_DispatchThreadID) {
    HybridParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(p.visBufferSampledIndex)];
    RWTexture2D<float4> outHdr = gStorageTextures[NonUniformResourceIndex(p.outHdrStorageIndex)];
    RWTexture2D<float4> outMotion =
        gStorageTextures[NonUniformResourceIndex(p.outMotionStorageIndex)];

    GpuCameraData cam = p.camera[0];
    GpuSkyParams sky = p.sky[0];
    float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
    uint rawVis = visTex.Load(int3(int(tid.x), int(tid.y), 0));

    if (rawVis == 0u) {
        float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
        float3 skyRad = evaluatePhysicalSky(normalize(farPt), sky, (p.flags & 1u) != 0u);
        outHdr[tid.xy] = float4(skyRad, 1.0);
        outMotion[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    SurfaceHit hit =
        decodeVisibilitySurface(rawVis, uv, cam, p.meshes, p.instances, p.visibleClusters);
    GpuMaterial rawMat = p.materials[hit.materialIndex];

    float3 V = normalize(-hit.posCamRel);
    float3 N = hit.normal;
    if (dot(N, V) < 0.0) {
        N = -N;
        buildOrthonormalBasis(N, hit.tangent, hit.bitangent);
    }

    ResolvedSurfaceMaterial rm =
        resolveMaterialTextures(rawMat, hit.uv, N, hit.tangent, hit.bitangent, 0.0);
    GpuMaterial mat = rm.mat;
    N = rm.normal;
    hit.tangent = rm.tangent;
    hit.bitangent = rm.bitangent;
    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    RngState rng = RngState(tid.xy, cam.frameIndex, 9001u);
    float3 rayOrigin = hit.posCamRel + hit.normal * 3e-3;
    float3 radiance = bsdf.emission();

    // 1. Direct lighting with VK_KHR_ray_query soft shadows
    for (uint li = 0u; li < p.lightCount; ++li) {
        GpuLight l = p.lights[li];
        uint lType = uint(l.posOrDirAndType.w + 0.5);
        float3 L;
        float maxDist = 1e5;
        float3 lightRad = l.colorAndIntensity.rgb * l.colorAndIntensity.w;

        if (lType == 0u) {
            float3 sunDir = normalize(l.posOrDirAndType.xyz);
            float3 st, sb;
            buildOrthonormalBasis(sunDir, st, sb);
            float2 d2 = rng.nextFloat2();
            float r = sqrt(d2.x) * max(l.radiusAndRange.x, 0.01);
            float phi = kTwoPi * d2.y;
            L = normalize(sunDir + (st * cos(phi) + sb * sin(phi)) * r);
        } else {
            float3 toL = l.posOrDirAndType.xyz - rayOrigin;
            float distSq = max(dot(toL, toL), 1e-4);
            float dist = sqrt(distSq);
            L = toL / dist;
            maxDist = max(dist - 3e-3, 1e-3);
            float rf = saturate(1.0 - pow(dist / max(l.radiusAndRange.y, 0.1), 4.0));
            lightRad *= (rf * rf) / (distSq + 0.01);
        }

        float NdotL = max(dot(N, L), 0.0);
        if (NdotL > 1e-4) {
            bool occluded = traceShadowRay(p.tlasIndex, rayOrigin, L, 1e-3, maxDist, p.rtMeshes,
                                           p.rtInstances, p.materials);
            if (!occluded) {
                BsdfEval e = bsdf.eval(V, L, N, hit.tangent, hit.bitangent);
                radiance += e.f * lightRad * NdotL;
            }
        }
    }

    // 2. Stratified multi-sample 1-bounce Ray-Traced Reflection / GI via OpenPBR BSDF sampling
    static const uint kHybridBounceSamples = 4u;
    float3 indirectAccum = float3(0.0, 0.0, 0.0);
    for (uint s = 0u; s < kHybridBounceSamples; ++s) {
        float2 u = float2((float(s) + rng.nextFloat()) / float(kHybridBounceSamples),
                          rng.nextFloat());
        BsdfSample smp = bsdf.sample(V, N, hit.tangent, hit.bitangent, u, rng.nextFloat());
        if (smp.pdf <= 1e-6 || all(smp.weight <= float3(1e-5))) {
            continue;
        }
        float3 clampedW = clamp(smp.weight, float3(0.0), float3(6.0));
        RtSurfaceHit bHit = traceClosestHit(p.tlasIndex, rayOrigin, smp.wi, 1e-3, 1e5, p.rtMeshes,
                                            p.rtInstances, p.materials);
        if (!bHit.hit) {
            float3 skyBounce = evaluatePhysicalSky(smp.wi, sky, (p.flags & 1u) != 0u);
            indirectAccum += clampedW * skyBounce;
        } else {
            ResolvedSurfaceMaterial bRm = resolveMaterialTextures(
                p.materials[bHit.materialIndex], bHit.uv, bHit.normal, bHit.tangent,
                bHit.bitangent, 1.0);
            GpuMaterial bMat = bRm.mat;
            OpenPbrSlab bBsdf;
            bBsdf.mat = bMat;
            float3 bounceRad = bBsdf.emission();
            float3 bOrigin = bHit.posCamRel + bHit.geomNormal * 3e-3;
            for (uint li = 0u; li < p.lightCount; ++li) {
                GpuLight l = p.lights[li];
                uint lType = uint(l.posOrDirAndType.w + 0.5);
                float3 bL;
                float bDist = 1e5;
                float3 bLightRad = l.colorAndIntensity.rgb * l.colorAndIntensity.w;
                if (lType == 0u) {
                    bL = normalize(l.posOrDirAndType.xyz);
                } else {
                    float3 toL = l.posOrDirAndType.xyz - bOrigin;
                    float d2 = max(dot(toL, toL), 1e-4);
                    float d = sqrt(d2);
                    bL = toL / d;
                    bDist = max(d - 3e-3, 1e-3);
                    float rf = saturate(1.0 - pow(d / max(l.radiusAndRange.y, 0.1), 4.0));
                    bLightRad *= (rf * rf) / (d2 + 0.01);
                }
                float bNdotL = max(dot(bRm.normal, bL), 0.0);
                if (bNdotL > 1e-4 &&
                    !traceShadowRay(p.tlasIndex, bOrigin, bL, 1e-3, bDist, p.rtMeshes,
                                    p.rtInstances, p.materials)) {
                    BsdfEval be = bBsdf.eval(-smp.wi, bL, bRm.normal, bRm.tangent, bRm.bitangent);
                    // Include conservative multi-bounce diffuse energy continuation
                    float3 bAlbedo = bMat.baseColorWeight.rgb * bMat.baseColorWeight.w *
                                     (1.0 - clamp(bMat.baseParams.x, 0.0, 1.0));
                    float3 multiBounceBoost = float3(1.0) / max(float3(1.0) - bAlbedo * 0.45,
                                                                float3(0.4));
                    bounceRad += be.f * bLightRad * bNdotL * multiBounceBoost;
                }
            }
            indirectAccum += clampedW * bounceRad;
        }
    }
    radiance += indirectAccum / float(kHybridBounceSamples);

    float2 mv = computeMotionVector(hit.posCamRel, hit.prevPosCamRel, cam);
    outHdr[tid.xy] = float4(min(max(float3(0.0), radiance), float3(64.0)), 1.0);
    outMotion[tid.xy] = float4(mv, 0.0, 0.0);
}
