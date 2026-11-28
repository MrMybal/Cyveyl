import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.pathtracing.RayQueryCommon;
import cyveyl.pathtracing.WavefrontCommon;

struct RestirGiParams {
    GpuCameraData* camera;
    GpuPrimarySurface* surfaces;
    GpuMaterial* materials;
    GpuRtMeshData* rtMeshes;
    GpuRtInstanceData* rtInstances;
    GpuReservoirGi* prevGiReservoirs;
    GpuReservoirGi* curGiReservoirs;
    GpuReservoirGi* outGiReservoirs;
    uint tlasIndex;
    uint directSampledIndex;
    uint motionSampledIndex;
    uint prevNormalDepthSampledIndex;
    uint outNoisyHdrStorageIndex;
    uint width;
    uint height;
    uint historyValid;
    uint enableRestirGi;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct RestirGiPush {
    RestirGiParams* params;
};

[[vk::push_constant]]
ConstantBuffer<RestirGiPush> pc;

float3 evalGiSample(GpuPrimarySurface surf, GpuMaterial mat, float3 samplePos, float3 sampleRad,
                    out float3 wi, out float maxDist) {
    float3 toS = samplePos - surf.posAndDepth.xyz;
    float d2 = dot(toS, toS);
    if (d2 < 1e-6) {
        wi = surf.normalAndMatId.xyz;
        maxDist = 0.0;
        return float3(0.0);
    }
    float d = sqrt(d2);
    wi = toS / d;
    maxDist = max(d - 5e-3, 1e-3);

    float3 V = normalize(-surf.posAndDepth.xyz);
    float3 N = surf.normalAndMatId.xyz;
    float NdotL = max(dot(N, wi), 0.0);
    if (NdotL <= 1e-4) {
        return float3(0.0);
    }

    float3 T, B;
    buildOrthonormalBasis(N, T, B);
    mat.baseColorWeight = float4(surf.albedoAndRough.rgb, 1.0);
    mat.baseParams.y = surf.albedoAndRough.w;
    mat.baseParams.x = surf.emissionAndMeta.w;
    mat.emissionAndFuzzRough.rgb = surf.emissionAndMeta.rgb;
    OpenPbrSlab bsdf;
    bsdf.mat = mat;
    BsdfEval e = bsdf.eval(V, wi, N, T, B);
    // Cosine-weighted hemispherical GI contribution (avoid division by small pdf)
    float denom = max(e.pdf, 0.15);
    return clamp(e.f * (NdotL / denom), float3(0.0), float3(6.0)) * sampleRad;
}

// Spatio-Temporal ReSTIR GI Reuse + Final Combine (Direct ReSTIR DI + Indirect ReSTIR GI + Emission)
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirGiReuse(uint3 tid : SV_DispatchThreadID) {
    RestirGiParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    uint pixelIdx = tid.y * p.width + tid.x;
    RWTexture2D<float4> outHdr =
        gStorageTextures[NonUniformResourceIndex(p.outNoisyHdrStorageIndex)];

    GpuPrimarySurface surf = p.surfaces[pixelIdx];
    if (surf.posAndDepth.w <= 0.0) {
        // Sky pixel: emit physical sky stored in surf.emissionAndMeta
        p.outGiReservoirs[pixelIdx] = emptyReservoirGi();
        outHdr[tid.xy] = float4(surf.emissionAndMeta.rgb, 1.0);
        return;
    }

    GpuCameraData cam = p.camera[0];
    GpuMaterial mat = p.materials[asuint(surf.normalAndMatId.w)];
    RngState rng = RngState(tid.xy, cam.frameIndex, 30013u);

    GpuReservoirGi cur = p.curGiReservoirs[pixelIdx];
    GpuReservoirGi combined = emptyReservoirGi();

    float3 curWi;
    float curDist;
    float3 curContrib = float3(0.0);
    if (cur.samplePosAndM.w > 0.0) {
        curContrib = evalGiSample(surf, mat, cur.samplePosAndM.xyz, cur.sampleRadianceAndSum.rgb,
                                  curWi, curDist);
        float pHat = luminanceRec709(curContrib);
        combined.samplePosAndM = float4(cur.samplePosAndM.xyz, 1.0);
        combined.sampleNormalAndW = float4(cur.sampleNormalAndW.xyz, 1.0);
        combined.sampleRadianceAndSum = float4(cur.sampleRadianceAndSum.rgb, pHat);
    }

    if (p.enableRestirGi != 0u) {
        // 1. Temporal GI Reservoir Reuse
        if (p.historyValid != 0u) {
            Texture2D<float4> mvTex =
                gSampledTextures[NonUniformResourceIndex(p.motionSampledIndex)];
            Texture2D<float4> prevNormDepthTex =
                gSampledTextures[NonUniformResourceIndex(p.prevNormalDepthSampledIndex)];
            float2 mv = mvTex.Load(int3(int(tid.x), int(tid.y), 0)).xy;
            float2 curUv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
            int2 prevPx = int2((curUv + mv) * cam.viewportAndInv.xy);
            if (prevPx.x >= 0 && prevPx.x < int(p.width) && prevPx.y >= 0 &&
                prevPx.y < int(p.height)) {
                float4 prevND = prevNormDepthTex.Load(int3(prevPx, 0));
                float depthRelErr =
                    abs(prevND.w - surf.posAndDepth.w) / max(surf.posAndDepth.w, 0.1);
                float normDot = dot(prevND.xyz, surf.normalAndMatId.xyz);
                if (prevND.w > 0.0 && depthRelErr < 0.10 && normDot > 0.88) {
                    uint prevIdx = uint(prevPx.y) * p.width + uint(prevPx.x);
                    GpuReservoirGi prevGi = p.prevGiReservoirs[prevIdx];
                    if (prevGi.samplePosAndM.w > 0.0 && prevGi.sampleNormalAndW.w > 0.0) {
                        float prevM = min(prevGi.samplePosAndM.w, 12.0);
                        float3 wi;
                        float md;
                        float3 c = evalGiSample(surf, mat, prevGi.samplePosAndM.xyz,
                                                prevGi.sampleRadianceAndSum.rgb, wi, md);
                        float pHat = luminanceRec709(c);
                        float w = pHat * prevGi.sampleNormalAndW.w * prevM;
                        updateReservoirGi(combined, prevGi.samplePosAndM.xyz,
                                          prevGi.sampleNormalAndW.xyz,
                                          prevGi.sampleRadianceAndSum.rgb, w, prevM,
                                          rng.nextFloat());
                    }
                }
            }
        }

        // 2. Spatial GI Reservoir Reuse (4 neighbors)
        static const int2 kOffsets[4] = {int2(-6, 2), int2(6, -2), int2(-2, -6), int2(2, 6)};
        for (uint n = 0u; n < 4u; ++n) {
            int2 nbPx = clamp(int2(tid.xy) + kOffsets[n], int2(0, 0),
                              int2(int(p.width) - 1, int(p.height) - 1));
            uint nbIdx = uint(nbPx.y) * p.width + uint(nbPx.x);
            GpuPrimarySurface nbSurf = p.surfaces[nbIdx];
            if (nbSurf.posAndDepth.w <= 0.0) {
                continue;
            }
            float depthRelErr =
                abs(nbSurf.posAndDepth.w - surf.posAndDepth.w) / max(surf.posAndDepth.w, 0.1);
            float normDot = dot(nbSurf.normalAndMatId.xyz, surf.normalAndMatId.xyz);
            if (depthRelErr > 0.10 || normDot < 0.88) {
                continue;
            }
            GpuReservoirGi nbGi = p.curGiReservoirs[nbIdx];
            if (nbGi.samplePosAndM.w > 0.0) {
                float nbM = min(nbGi.samplePosAndM.w, 4.0);
                float3 wi;
                float md;
                float3 c = evalGiSample(surf, mat, nbGi.samplePosAndM.xyz,
                                        nbGi.sampleRadianceAndSum.rgb, wi, md);
                float pHat = luminanceRec709(c);
                float w = pHat * nbGi.sampleNormalAndW.w * nbM;
                updateReservoirGi(combined, nbGi.samplePosAndM.xyz, nbGi.sampleNormalAndW.xyz,
                                  nbGi.sampleRadianceAndSum.rgb, w, nbM, rng.nextFloat());
            }
        }
    }

    float3 indirectRad = float3(0.0);
    if (combined.samplePosAndM.w > 0.0) {
        float3 wi;
        float maxDist;
        float3 c = evalGiSample(surf, mat, combined.samplePosAndM.xyz,
                                combined.sampleRadianceAndSum.rgb, wi, maxDist);
        float pHat = luminanceRec709(c);
        float W = (pHat > 1e-6)
                      ? min(combined.sampleRadianceAndSum.w / (combined.samplePosAndM.w * pHat), 4.0)
                      : 0.0;
        combined.sampleNormalAndW.w = W;
        combined.samplePosAndM.w = min(combined.samplePosAndM.w, 16.0);

        // Visibility check for reused indirect sample (for non-sky sample points)
        float3 origin = surf.posAndDepth.xyz + surf.normalAndMatId.xyz * 3e-3;
        bool visible = (maxDist > 500.0) ||
                       !traceShadowRay(p.tlasIndex, origin, wi, 1e-3, maxDist, p.rtMeshes,
                                       p.rtInstances, p.materials);
        if (visible) {
            indirectRad = c * W;
        } else {
            combined.sampleNormalAndW.w = 0.0;
        }
    }

    p.outGiReservoirs[pixelIdx] = combined;

    Texture2D<float4> directTex = gSampledTextures[NonUniformResourceIndex(p.directSampledIndex)];
    float3 directRad = directTex.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
    float3 totalRad = surf.emissionAndMeta.rgb + directRad + indirectRad;
    outHdr[tid.xy] = float4(min(max(totalRad, float3(0.0)), float3(64.0)), 1.0);
}
