import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.Lights;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
import cyveyl.pathtracing.RayQueryCommon;
import cyveyl.lighting.DdgiCommon;
#include "cyveyl/material/MaterialEval.slang"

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
    uint64_t padDdgiAlign; // 10*u64 = 80 bytes -> 16-byte aligned GpuDdgiVolume
    GpuDdgiVolume ddgiVolume;
    uint lightCount;
    uint tlasIndex;
    uint visBufferSampledIndex;
    uint outHdrStorageIndex;
    uint outMotionStorageIndex;
    uint width;
    uint height;
    uint flags; // bit0=multiScaleAtmosphere, bit1=volumetricClouds, bit2=light list has a sun
    float cloudCoverage;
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

    float cloudCov = ((p.flags & 2u) != 0u) ? p.cloudCoverage : 0.0;
    if (rawVis == 0u) {
        float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
        float3 skyRad =
            evaluatePhysicalSkyWithClouds(normalize(farPt), sky, (p.flags & 1u) != 0u, cloudCov);
        outHdr[tid.xy] = float4(skyRad, 1.0);
        // The sky is at infinity: it moves on screen with the camera rotation only. farPt is far
        // enough to stand for it (camera-relative, both projections are infinite), so the TAA
        // and the upscaler reproject the sky instead of smearing it when the camera turns.
        outMotion[tid.xy] = float4(computeMotionVector(farPt, farPt, cam), 0.0, 0.0);
        return;
    }

    SurfaceHit hit =
        decodeVisibilitySurface(rawVis, uv, cam, p.meshes, p.instances, p.visibleClusters);
    GpuMaterial rawMat = p.materials[hit.materialIndex];

    float3 V = normalize(-hit.posCamRel);
    float3 N = hit.normal;
    if (dot(N, V) < 0.0) {
        flipShadingFrame(N, hit.tangent, hit.bitangent);
    }

    ResolvedSurfaceMaterial rm =
        resolveMaterialTexturesForViewGrad(rawMat, hit.uv, hit.uvDx, hit.uvDy, N, hit.tangent,
                                           hit.bitangent, 0.0, V);
    GpuMaterial mat = rm.mat;
    N = rm.normal;
    hit.tangent = rm.tangent;
    hit.bitangent = rm.bitangent;
    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    RngState rng = RngState(tid.xy, cam.frameIndex, 9001u);
    // Geometric normal facing the camera (robust ray offsets: never the unflipped hit.normal)
    float3 Ng = hit.frontFace ? hit.geomNormal : -hit.geomNormal;
    float3 radiance = float3(0.0);
    bool useDdgi = (p.ddgiVolume.flags & 1u) != 0u;
    bool multiScale = (p.flags & 1u) != 0u;
    bool sunIsNeeLight = (p.flags & 4u) != 0u; // any directional light, whatever its index

    // 1. Direct lighting: one ray-query shadowed sample per light with the shared light model
    //    (spot cone, area sphere cone sampling, area rect, directional soft cone).
    for (uint li = 0u; li < p.lightCount; ++li) {
        LightSample ls = sampleLight(p.lights[li], hit.posCamRel, rng.nextFloat2());
        float NdotL = max(dot(N, ls.wi), 0.0);
        if (!ls.valid || NdotL <= 1e-4) {
            continue;
        }
        float3 so = offsetRayOrigin(hit.posCamRel, Ng, ls.wi);
        float maxDist = (ls.dist >= kLightInfiniteDistance) ? kLightInfiniteDistance : ls.dist * (1.0 - 1e-4);
        if (!traceShadowRay(p.tlasIndex, so, ls.wi, 1e-4 * kUnitsPerMetre, maxDist, p.rtMeshes,
                            p.rtInstances, p.materials)) {
            BsdfEval e = bsdf.evalWithSide(V, ls.wi, N, hit.tangent, hit.bitangent, hit.frontFace);
            radiance += e.f * ls.Li * (NdotL / ls.pdf);
        }
    }

    // 2. Stratified 1-bounce ray-traced reflection / GI via OpenPBR BSDF sampling.
    //    ONE estimator for the indirect light: the traced bounce. Light beyond the bounce vertex
    //    comes from DDGI (probe irradiance at the secondary hit) when enabled — DDGI is NOT added
    //    on top at the primary any more (that double counted the first bounce), and the former
    //    multiBounceBoost (up to x1.8) is gone.
    static const uint kHybridBounceSamples = 4u;
    float3 indirectAccum = float3(0.0, 0.0, 0.0);
    for (uint s = 0u; s < kHybridBounceSamples; ++s) {
        float2 u = float2((float(s) + rng.nextFloat()) / float(kHybridBounceSamples),
                          rng.nextFloat());
        BsdfSample smp = bsdf.sampleWithSide(V, N, hit.tangent, hit.bitangent, u, rng.nextFloat(),
                                             hit.frontFace);
        if (smp.pdf <= 0.0 || all(smp.weight <= float3(0.0))) {
            continue;
        }
        float3 pathW = smp.weight;
        float3 bRayOrigin = offsetRayOrigin(hit.posCamRel, Ng, smp.wi);
        float3 bRayDir = smp.wi;
        bool viaDelta = smp.isDelta;
        if (smp.isTransmission) {
            // Refract through the glass volume with Beer-Lambert attenuation, exit refraction
            float3 sigmaA = computeBeerLambertSigmaA(mat);
            RtSurfaceHit exitHit = traceClosestHit(p.tlasIndex, bRayOrigin, bRayDir,
                                                   1e-4 * kUnitsPerMetre, 1e5 * kUnitsPerMetre,
                                                   p.rtMeshes, p.rtInstances, p.materials);
            if (!exitHit.hit) {
                indirectAccum += pathW * evaluatePhysicalSkyEx(bRayDir, sky, multiScale,
                                                               viaDelta || !sunIsNeeLight);
                continue;
            }
            pathW *= exp(-sigmaA * exitHit.t);
            float ior = max(mat.baseParams.z, 1.01);
            float3 exitDir = refract(bRayDir, exitHit.normal, ior);
            if (dot(exitDir, exitDir) > 1e-6) {
                bRayDir = normalize(exitDir);
            } else {
                bRayDir = reflect(bRayDir, exitHit.normal);
            }
            bRayOrigin = offsetRayOrigin(exitHit.posCamRel, exitHit.geomNormal, bRayDir);
            viaDelta = true; // light reached through the glass is not covered by step 1
        }
        RtSurfaceHit bHit = traceClosestHit(p.tlasIndex, bRayOrigin, bRayDir, 1e-4 * kUnitsPerMetre,
                                            1e5 * kUnitsPerMetre, p.rtMeshes, p.rtInstances,
                                            p.materials);
        if (viaDelta) {
            // Analytic area lights seen through a delta lobe (not reachable by step 1 NEE)
            float tGeom = bHit.hit ? bHit.t : 1e30;
            for (uint li = 0u; li < p.lightCount; ++li) {
                GpuLight l = p.lights[li];
                if (!lightIsArea(l)) {
                    continue;
                }
                float tl;
                float3 Le;
                float pdfL;
                if (intersectAreaLight(l, bRayOrigin, bRayDir, tGeom, tl, Le, pdfL)) {
                    indirectAccum += pathW * Le;
                }
            }
        }
        if (!bHit.hit) {
            indirectAccum += pathW * evaluatePhysicalSkyEx(bRayDir, sky, multiScale,
                                                           viaDelta || !sunIsNeeLight);
            continue;
        }
        ResolvedSurfaceMaterial bRm = resolveMaterialTexturesForView(
            p.materials[bHit.materialIndex], bHit.uv, bHit.normal, bHit.tangent,
            bHit.bitangent, 1.0, -bRayDir);
        GpuMaterial bMat = bRm.mat;
        OpenPbrSlab bBsdf;
        bBsdf.mat = bMat;
        float3 bounceRad = bBsdf.emission();
        // Direct light at the secondary vertex: one light chosen by the shared selection
        float pmf;
        float total;
        uint bli = selectLight(p.lights, p.lightCount, bHit.posCamRel, rng.nextFloat(), pmf, total);
        float2 uL = rng.nextFloat2();
        if (bli != 0xFFFFFFFFu && pmf > 0.0) {
            LightSample ls = sampleLight(p.lights[bli], bHit.posCamRel, uL);
            float bNdotL = max(dot(bRm.normal, ls.wi), 0.0);
            if (ls.valid && bNdotL > 1e-4) {
                float3 so = offsetRayOrigin(bHit.posCamRel, bHit.geomNormal, ls.wi);
                float maxDist = (ls.dist >= kLightInfiniteDistance) ? kLightInfiniteDistance : ls.dist * (1.0 - 1e-4);
                if (!traceShadowRay(p.tlasIndex, so, ls.wi, 1e-4 * kUnitsPerMetre, maxDist, p.rtMeshes,
                                    p.rtInstances, p.materials)) {
                    BsdfEval be = bBsdf.evalWithSide(-bRayDir, ls.wi, bRm.normal, bRm.tangent,
                                                     bRm.bitangent, bHit.frontFace);
                    bounceRad += be.f * ls.Li * (bNdotL / (pmf * ls.pdf));
                }
            }
        }
        if (useDdgi) {
            // Further bounces from the DDGI probes (diffuse part of the secondary surface only)
            float3 bAlbedo = bMat.baseColorWeight.rgb * bMat.baseColorWeight.w *
                             (1.0 - clamp(bMat.baseParams.x, 0.0, 1.0));
            float3 ddgiIrr = sampleDdgiIrradiance(bHit.posCamRel, bRm.normal, -bRayDir, p.ddgiVolume);
            bounceRad += bAlbedo * kInvPi * ddgiIrr;
        }
        indirectAccum += pathW * bounceRad;
    }
    radiance += indirectAccum / float(kHybridBounceSamples);

    float2 mv = computeMotionVector(hit.posCamRel, hit.prevPosCamRel, cam);
    // Firefly guard on the traced light only: the emission of the surface is exact
    float3 lit = min(max(float3(0.0), radiance), float3(kFireflyGuard));
    outHdr[tid.xy] = float4(toImageRadiance(lit + bsdf.emission()), 1.0);
    outMotion[tid.xy] = float4(mv, 0.0, 0.0);
}
