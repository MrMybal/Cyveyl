import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.Lights;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.pathtracing.RayQueryCommon;
import cyveyl.pathtracing.WavefrontCommon;

struct RestirDiParams {
    GpuCameraData* camera;
    GpuPrimarySurface* surfaces;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuRtMeshData* rtMeshes;
    GpuRtInstanceData* rtInstances;
    GpuReservoirDi* prevReservoirs;
    GpuReservoirDi* curReservoirs;
    GpuReservoirDi* outReservoirs;
    uint lightCount;
    uint tlasIndex;
    uint motionSampledIndex;
    uint prevNormalDepthSampledIndex;
    uint outDirectStorageIndex;
    uint width;
    uint height;
    uint historyValid;
    uint enableRestir;
    uint pad0;
    uint pad1;
};

struct RestirDiPush {
    RestirDiParams* params;
};

[[vk::push_constant]]
ConstantBuffer<RestirDiPush> pc;

// Unshadowed contribution f * |cos| * LiG of a stored light sample (point on the light, or the
// direction for directional lights) seen from the primary surface. Shared light model
// (common/Lights.slang): area lights are sampled on their surface (area measure), so the
// target is re-evaluated consistently from any pixel (spatial/temporal reuse).
float3 evalLightContribution(GpuPrimarySurface surf, GpuMaterial mat, GpuLight l, float3 samplePos,
                             out float3 lightDir, out float maxDist) {
    // Use texture-resolved albedo/roughness/metallic/emission baked into GpuPrimarySurface
    mat.baseColorWeight = float4(surf.albedoAndRough.rgb, 1.0);
    mat.baseParams.y = primarySurfaceRoughness(surf);
    mat.baseParams.x = surf.emissionAndMeta.w;
    mat.baseParams.w = 0.0;
    mat.emissionAndFuzzRough.rgb = surf.emissionAndMeta.rgb;

    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    float3 V = normalize(-surf.posAndDepth.xyz);
    float3 N = surf.normalAndMatId.xyz;
    float3 T, B;
    buildOrthonormalBasis(N, T, B);

    float dist;
    float3 LiG;
    maxDist = 0.0;
    if (!evaluateLightAtSamplePoint(l, surf.posAndDepth.xyz, samplePos, lightDir, dist, LiG)) {
        return float3(0.0);
    }
    maxDist = (dist >= kLightInfiniteDistance) ? kLightInfiniteDistance : dist * (1.0 - 1e-3);
    float NdotL = dot(N, lightDir);
    if (abs(NdotL) <= 1e-5) {
        return float3(0.0);
    }
    BsdfEval e = bsdf.evalWithSide(V, lightDir, N, T, B, primarySurfaceFrontFace(surf));
    return e.f * LiG * abs(NdotL);
}

float3 shadowOrigin(GpuPrimarySurface surf, float3 L) {
    float3 N = surf.normalAndMatId.xyz;
    float side = (dot(L, N) >= 0.0) ? 1.0 : -1.0;
    return surf.posAndDepth.xyz + N * (side * (1e-3 * kUnitsPerMetre + 1e-5 * surf.posAndDepth.w));
}

// Pass 1: Initial RIS Candidate Sampling (scales to thousands of lights in O(M) = 8 candidates)
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirDiInitial(uint3 tid : SV_DispatchThreadID) {
    RestirDiParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    uint pixelIdx = tid.y * p.width + tid.x;
    GpuPrimarySurface surf = p.surfaces[pixelIdx];
    GpuReservoirDi res = emptyReservoirDi();

    if (surf.posAndDepth.w <= 0.0 || p.lightCount == 0u) {
        p.curReservoirs[pixelIdx] = res;
        return;
    }

    GpuCameraData cam = p.camera[0];
    GpuMaterial mat = p.materials[asuint(surf.normalAndMatId.w)];
    RngState rng = RngState(tid.xy, cam.frameIndex, 10007u);

    uint candidateCount = (p.enableRestir != 0u) ? min(max(p.lightCount, 1u), 16u) : 1u;
    float sourcePdf = 1.0 / float(p.lightCount);

    for (uint c = 0u; c < candidateCount; ++c) {
        uint li = (p.lightCount <= candidateCount)
                      ? c
                      : min(uint(rng.nextFloat() * float(p.lightCount)), p.lightCount - 1u);
        float selectPdf = (p.lightCount <= candidateCount) ? 1.0 : sourcePdf;
        GpuLight l = p.lights[li];
        LightSample ls = sampleLight(l, surf.posAndDepth.xyz, rng.nextFloat2());
        float u = rng.nextFloat();
        if (!ls.valid) {
            res.M += 1u;
            continue;
        }
        float3 L;
        float maxDist;
        float3 contrib = evalLightContribution(surf, mat, l, ls.position, L, maxDist);
        float pHat = luminanceRec709(contrib);
        // Source density in the light's own measure (area for area lights, counting otherwise)
        float w = pHat / max(selectPdf * ls.pdfArea, 1e-12);
        updateReservoirDi(res, li, ls.position, pHat, w, u);
    }
    // Enumerating every light (lightCount <= candidateCount) is a stratified estimator: each
    // candidate covers its own light, so the reservoir behaves as M = 1 over the light union.
    if (p.lightCount <= candidateCount && res.M > 0u) {
        res.M = 1u;
    }

    if (res.lightIndex != 0xFFFFFFFFu && res.samplePosAndPdf.w > 0.0 && res.M > 0u) {
        // Visibility test on selected initial candidate (eliminates occluded samples before reuse)
        GpuLight selL = p.lights[res.lightIndex];
        float3 L;
        float maxDist;
        (void)evalLightContribution(surf, mat, selL, res.samplePosAndPdf.xyz, L, maxDist);
        if (traceShadowRay(p.tlasIndex, shadowOrigin(surf, L), L, 1e-4 * kUnitsPerMetre, maxDist, p.rtMeshes,
                           p.rtInstances, p.materials)) {
            res.W = 0.0;
            res.weightSum = 0.0;
        } else {
            res.W = res.weightSum / max(float(res.M) * res.samplePosAndPdf.w, 1e-12);
        }
    }

    p.curReservoirs[pixelIdx] = res;
}

// Pass 2: Spatio-Temporal Reservoir Reuse + Final Direct Radiance Shading
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirDiSpatioTemporal(uint3 tid : SV_DispatchThreadID) {
    RestirDiParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    uint pixelIdx = tid.y * p.width + tid.x;
    RWTexture2D<float4> outDirect =
        gStorageTextures[NonUniformResourceIndex(p.outDirectStorageIndex)];

    GpuPrimarySurface surf = p.surfaces[pixelIdx];
    if (surf.posAndDepth.w <= 0.0 || p.lightCount == 0u) {
        p.outReservoirs[pixelIdx] = emptyReservoirDi();
        outDirect[tid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    GpuCameraData cam = p.camera[0];
    GpuMaterial mat = p.materials[asuint(surf.normalAndMatId.w)];
    RngState rng = RngState(tid.xy, cam.frameIndex, 20011u);

    GpuReservoirDi cur = p.curReservoirs[pixelIdx];
    GpuReservoirDi combined = emptyReservoirDi();

    // Seed combined reservoir with current pixel's initial reservoir
    if (cur.lightIndex != 0xFFFFFFFFu && cur.M > 0u) {
        float w = cur.samplePosAndPdf.w * cur.W * float(cur.M);
        combined.weightSum = w;
        combined.M = cur.M;
        combined.lightIndex = cur.lightIndex;
        combined.samplePosAndPdf = cur.samplePosAndPdf;
    }

    if (p.enableRestir != 0u) {
        // 1. Temporal Reuse via Motion Vectors
        if (p.historyValid != 0u) {
            Texture2D<float4> mvTex =
                gSampledTextures[NonUniformResourceIndex(p.motionSampledIndex)];
            Texture2D<float4> prevNormDepthTex =
                gSampledTextures[NonUniformResourceIndex(p.prevNormalDepthSampledIndex)];

            float2 mv = mvTex.Load(int3(int(tid.x), int(tid.y), 0)).xy;
            float2 curUv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
            float2 prevUv = curUv + mv;
            int2 prevPx = int2(prevUv * cam.viewportAndInv.xy);
            if (prevPx.x >= 0 && prevPx.x < int(p.width) && prevPx.y >= 0 &&
                prevPx.y < int(p.height)) {
                float4 prevND = prevNormDepthTex.Load(int3(prevPx, 0));
                float depthRelErr = abs(prevND.w - surf.posAndDepth.w) / max(surf.posAndDepth.w, 0.1 * kUnitsPerMetre);
                float normDot = dot(prevND.xyz, surf.normalAndMatId.xyz);
                if (prevND.w > 0.0 && depthRelErr < 0.12 && normDot > 0.85) {
                    uint prevIdx = uint(prevPx.y) * p.width + uint(prevPx.x);
                    GpuReservoirDi prevR = p.prevReservoirs[prevIdx];
                    if (prevR.lightIndex < p.lightCount && prevR.M > 0u && prevR.W > 0.0) {
                        uint clampedM = min(prevR.M, 20u * max(cur.M, 1u));
                        float3 L;
                        float maxDist;
                        // Previous-frame camera-relative light points -> current camera space
                        GpuLight prevL = p.lights[prevR.lightIndex];
                        float3 prevSamplePos = (lightType(prevL) == kLightDirectional)
                                                   ? prevR.samplePosAndPdf.xyz
                                                   : prevR.samplePosAndPdf.xyz + cam.cameraDeltaAndNear.xyz;
                        prevR.samplePosAndPdf.xyz = prevSamplePos;
                        float pHat = luminanceRec709(
                            evalLightContribution(surf, mat, prevL, prevSamplePos, L, maxDist));
                        float w = pHat * prevR.W * float(clampedM);
                        combined.M += clampedM - 1u; // updateReservoirDi adds +1
                        updateReservoirDi(combined, prevR.lightIndex, prevR.samplePosAndPdf.xyz,
                                          pHat, w, rng.nextFloat());
                    }
                }
            }
        }

        // 2. Spatial Reuse across 4 random nearby pixels within 12 px radius
        static const int2 kOffsets[4] = {int2(-5, -3), int2(5, -4), int2(-4, 6), int2(6, 4)};
        for (uint n = 0u; n < 4u; ++n) {
            int2 jitter = int2(int((rng.nextFloat() - 0.5) * 6.0),
                               int((rng.nextFloat() - 0.5) * 6.0));
            int2 nbPx = clamp(int2(tid.xy) + kOffsets[n] + jitter, int2(0, 0),
                              int2(int(p.width) - 1, int(p.height) - 1));
            uint nbIdx = uint(nbPx.y) * p.width + uint(nbPx.x);
            GpuPrimarySurface nbSurf = p.surfaces[nbIdx];
            if (nbSurf.posAndDepth.w <= 0.0) {
                continue;
            }
            float depthRelErr =
                abs(nbSurf.posAndDepth.w - surf.posAndDepth.w) / max(surf.posAndDepth.w, 0.1 * kUnitsPerMetre);
            float normDot = dot(nbSurf.normalAndMatId.xyz, surf.normalAndMatId.xyz);
            if (depthRelErr > 0.12 || normDot < 0.85) {
                continue;
            }
            GpuReservoirDi nbR = p.curReservoirs[nbIdx];
            if (nbR.lightIndex < p.lightCount && nbR.M > 0u && nbR.W > 0.0) {
                uint nbM = min(nbR.M, 8u);
                float3 L;
                float maxDist;
                float pHat = luminanceRec709(evalLightContribution(
                    surf, mat, p.lights[nbR.lightIndex], nbR.samplePosAndPdf.xyz, L, maxDist));
                float w = pHat * nbR.W * float(nbM);
                combined.M += nbM - 1u;
                updateReservoirDi(combined, nbR.lightIndex, nbR.samplePosAndPdf.xyz, pHat, w,
                                  rng.nextFloat());
            }
        }
    }

    float3 directRad = float3(0.0);
    if (combined.lightIndex < p.lightCount && combined.samplePosAndPdf.w > 0.0 && combined.M > 0u) {
        GpuLight selL = p.lights[combined.lightIndex];
        float3 L;
        float maxDist;
        float3 contrib = evalLightContribution(surf, mat, selL, combined.samplePosAndPdf.xyz, L, maxDist);
        float pHat = luminanceRec709(contrib);
        combined.samplePosAndPdf.w = pHat;
        combined.W = (pHat > 0.0) ? combined.weightSum / (float(combined.M) * pHat) : 0.0;
        combined.M = min(combined.M, 32u);
        if (combined.W > 0.0 &&
            !traceShadowRay(p.tlasIndex, shadowOrigin(surf, L), L, 1e-4 * kUnitsPerMetre, maxDist, p.rtMeshes,
                            p.rtInstances, p.materials)) {
            directRad = contrib * combined.W;
        } else {
            combined.W = 0.0;
        }
    }

    p.outReservoirs[pixelIdx] = combined;
    if (any(isnan(directRad)) || any(isinf(directRad))) {
        directRad = float3(0.0);
    }
    outDirect[tid.xy] = float4(max(directRad, float3(0.0)), 1.0);
}
