import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.pathtracing.RayQueryCommon;
import cyveyl.pathtracing.WavefrontCommon;

struct RestirDiParams {
    GpuCameraData* camera;
    GpuPrimarySurface* surfaces;
    GpuMaterial* materials;
    GpuRtLight* lights;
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

float3 evalLightContribution(GpuPrimarySurface surf, GpuMaterial mat, GpuRtLight l,
                             out float3 lightDir, out float maxDist) {
    // Use texture-resolved albedo/roughness/metallic/emission baked into GpuPrimarySurface
    mat.baseColorWeight = float4(surf.albedoAndRough.rgb, 1.0);
    mat.baseParams.y = surf.albedoAndRough.w;
    mat.baseParams.x = surf.emissionAndMeta.w;
    mat.emissionAndFuzzRough.rgb = surf.emissionAndMeta.rgb;

    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    float3 V = normalize(-surf.posAndDepth.xyz);
    float3 N = surf.normalAndMatId.xyz;
    float3 T, B;
    buildOrthonormalBasis(N, T, B);

    uint lType = uint(l.posOrDirAndType.w + 0.5);
    float3 lightRad = l.colorAndIntensity.rgb * l.colorAndIntensity.w;
    if (lType == 0u) {
        lightDir = normalize(l.posOrDirAndType.xyz);
        maxDist = 1e5;
    } else {
        float3 toL = l.posOrDirAndType.xyz - surf.posAndDepth.xyz;
        float distSq = max(dot(toL, toL), 1e-4);
        float dist = sqrt(distSq);
        lightDir = toL / dist;
        maxDist = max(dist - 4e-3, 1e-3);
        float rf = saturate(1.0 - pow(dist / max(l.radiusAndRange.y, 0.1), 4.0));
        lightRad *= (rf * rf) / (distSq + 0.01);
    }

    float NdotL = max(dot(N, lightDir), 0.0);
    if (NdotL <= 1e-4) {
        return float3(0.0);
    }
    BsdfEval e = bsdf.eval(V, lightDir, N, T, B);
    return e.f * lightRad * NdotL;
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
        GpuRtLight l = p.lights[li];
        float3 L;
        float maxDist;
        float3 contrib = evalLightContribution(surf, mat, l, L, maxDist);
        float pHat = luminanceRec709(contrib);
        float w = pHat / max(sourcePdf, 1e-7);
        updateReservoirDi(res, li, l.posOrDirAndType.xyz, pHat, w, rng.nextFloat());
    }

    if (res.lightIndex != 0xFFFFFFFFu && res.samplePosAndPdf.w > 1e-6 && res.M > 0u) {
        // Visibility test on selected initial candidate (eliminates occluded samples before reuse)
        GpuRtLight selL = p.lights[res.lightIndex];
        float3 L;
        float maxDist;
        (void)evalLightContribution(surf, mat, selL, L, maxDist);
        float3 origin = surf.posAndDepth.xyz + surf.normalAndMatId.xyz * 3e-3;
        if (traceShadowRay(p.tlasIndex, origin, L, 1e-3, maxDist, p.rtMeshes, p.rtInstances,
                           p.materials)) {
            res.W = 0.0;
            res.weightSum = 0.0;
        } else {
            res.W = res.weightSum / max(float(res.M) * res.samplePosAndPdf.w, 1e-6);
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
                float depthRelErr = abs(prevND.w - surf.posAndDepth.w) / max(surf.posAndDepth.w, 0.1);
                float normDot = dot(prevND.xyz, surf.normalAndMatId.xyz);
                if (prevND.w > 0.0 && depthRelErr < 0.12 && normDot > 0.85) {
                    uint prevIdx = uint(prevPx.y) * p.width + uint(prevPx.x);
                    GpuReservoirDi prevR = p.prevReservoirs[prevIdx];
                    if (prevR.lightIndex < p.lightCount && prevR.M > 0u && prevR.W > 0.0) {
                        uint clampedM = min(prevR.M, 20u * max(cur.M, 1u));
                        float3 L;
                        float maxDist;
                        float pHat = luminanceRec709(
                            evalLightContribution(surf, mat, p.lights[prevR.lightIndex], L, maxDist));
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
                abs(nbSurf.posAndDepth.w - surf.posAndDepth.w) / max(surf.posAndDepth.w, 0.1);
            float normDot = dot(nbSurf.normalAndMatId.xyz, surf.normalAndMatId.xyz);
            if (depthRelErr > 0.12 || normDot < 0.85) {
                continue;
            }
            GpuReservoirDi nbR = p.curReservoirs[nbIdx];
            if (nbR.lightIndex < p.lightCount && nbR.M > 0u && nbR.W > 0.0) {
                uint nbM = min(nbR.M, 8u);
                float3 L;
                float maxDist;
                float pHat = luminanceRec709(
                    evalLightContribution(surf, mat, p.lights[nbR.lightIndex], L, maxDist));
                float w = pHat * nbR.W * float(nbM);
                combined.M += nbM - 1u;
                updateReservoirDi(combined, nbR.lightIndex, nbR.samplePosAndPdf.xyz, pHat, w,
                                  rng.nextFloat());
            }
        }
    }

    float3 directRad = float3(0.0);
    if (combined.lightIndex < p.lightCount && combined.samplePosAndPdf.w > 1e-6 && combined.M > 0u) {
        combined.W = combined.weightSum / max(float(combined.M) * combined.samplePosAndPdf.w, 1e-6);
        combined.M = min(combined.M, 32u);

        GpuRtLight selL = p.lights[combined.lightIndex];
        float3 L;
        float maxDist;
        float3 contrib = evalLightContribution(surf, mat, selL, L, maxDist);
        float3 origin = surf.posAndDepth.xyz + surf.normalAndMatId.xyz * 3e-3;
        if (!traceShadowRay(p.tlasIndex, origin, L, 1e-3, maxDist, p.rtMeshes, p.rtInstances,
                            p.materials)) {
            directRad = contrib * min(combined.W, 64.0);
        } else {
            combined.W = 0.0;
        }
    }

    p.outReservoirs[pixelIdx] = combined;
    outDirect[tid.xy] = float4(min(max(directRad, float3(0.0)), float3(64.0)), 1.0);
}
