import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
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

// Standard ReSTIR GI (Ouyang et al. 2021):
//   target      p_hat(y) = luminance( f(x_v, w_i) |cos| Lo(y) )   at the visible point x_v
//   initial     M = 1, W = 1 / p_source (primary BSDF pdf, written by WavefrontTrace)
//   combine     w_i = p_hat_r(y_i) * W_i * M_i (* |J| for spatial reuse), M = sum M_i
//   final       W = w_sum / (M * p_hat_r(y)),  L_indirect = f |cos| Lo(y) * W
//   temporal    M capped at kTemporalMCap x the current M (history bounded)
//   spatial     reconnection Jacobian |J| = (cos_r / cos_q) * (|x_q - x_s|^2 / |x_r - x_s|^2)
//               using the stored sample normal; samples outside [1/10, 10] are rejected
// Sky samples store a direction (sample normal = 0): J = 1, visibility to infinity.
// Delta primary samples (W < 0) are not reusable and are added as-is.
static const float kTemporalMCap = 20.0;
static const float kStoredMCap = 20.0;
static const float kMaxJacobian = 10.0;

struct GiTargetEval {
    float3 contrib; // f |cos| Lo
    float3 wi;
    float maxDist;
    bool valid;
};

// Reconstructs the visible-point BSDF from the G-buffer record (texture-resolved albedo,
// roughness, metallic; other lobes from the material). The tangent frame is not stored in
// GpuPrimarySurface, so anisotropy is approximated with an isotropic Duff frame here.
OpenPbrSlab primarySurfaceBsdf(GpuPrimarySurface surf, GpuMaterial mat) {
    mat.baseColorWeight = float4(surf.albedoAndRough.rgb, 1.0);
    mat.baseParams.y = primarySurfaceRoughness(surf);
    mat.baseParams.x = surf.emissionAndMeta.w;
    mat.baseParams.w = 0.0;
    mat.emissionAndFuzzRough.rgb = surf.emissionAndMeta.rgb;
    OpenPbrSlab bsdf;
    bsdf.mat = mat;
    return bsdf;
}

GiTargetEval evalGiTarget(GpuPrimarySurface surf, OpenPbrSlab bsdf, float3 samplePos,
                          float3 sampleNormal, float3 sampleRad) {
    GiTargetEval r;
    r.contrib = float3(0.0);
    r.wi = surf.normalAndMatId.xyz;
    r.maxDist = 0.0;
    r.valid = false;

    float3 x = surf.posAndDepth.xyz;
    bool isSky = dot(sampleNormal, sampleNormal) < 1e-6;
    if (isSky) {
        r.wi = normalize(samplePos);
        r.maxDist = 1e5 * kUnitsPerMetre;
    } else {
        float3 toS = samplePos - x;
        float d2 = dot(toS, toS);
        if (d2 < 1e-8) {
            return r;
        }
        float d = sqrt(d2);
        r.wi = toS / d;
        r.maxDist = d * (1.0 - 1e-3);
        // Lo was computed toward the original visible point: the sample surface must face x
        if (dot(sampleNormal, -r.wi) <= 0.0) {
            return r;
        }
    }

    float3 V = normalize(-x);
    float3 N = surf.normalAndMatId.xyz;
    float cosL = dot(N, r.wi);
    if (abs(cosL) <= 1e-5) {
        return r;
    }
    float3 T;
    float3 B;
    buildOrthonormalBasis(N, T, B);
    // Transmission samples (cos < 0) are evaluated through the BTDF (|cos|), not rejected
    BsdfEval e = bsdf.evalWithSide(V, r.wi, N, T, B, primarySurfaceFrontFace(surf));
    r.contrib = e.f * abs(cosL) * sampleRad;
    r.valid = luminanceRec709(r.contrib) > 0.0;
    return r;
}

// Reconnection Jacobian for reusing a neighbour sample (visible point xq) at xr.
float reconnectionJacobian(float3 xr, float3 xq, float3 samplePos, float3 sampleNormal) {
    if (dot(sampleNormal, sampleNormal) < 1e-6) {
        return 1.0; // sky (direction) sample
    }
    float3 dr = xr - samplePos;
    float3 dq = xq - samplePos;
    float lr2 = max(dot(dr, dr), 1e-8);
    float lq2 = max(dot(dq, dq), 1e-8);
    float cosR = abs(dot(sampleNormal, dr * rsqrt(lr2)));
    float cosQ = abs(dot(sampleNormal, dq * rsqrt(lq2)));
    if (cosQ < 1e-6) {
        return 0.0;
    }
    return (cosR / cosQ) * (lq2 / lr2);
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
    OpenPbrSlab bsdf = primarySurfaceBsdf(surf, mat);
    RngState rng = RngState(tid.xy, cam.frameIndex, 30013u);

    GpuReservoirGi cur = p.curGiReservoirs[pixelIdx];
    GpuReservoirGi combined = emptyReservoirGi();
    float3 indirectRad = float3(0.0);
    bool curIsDelta = (cur.sampleNormalAndW.w < 0.0);

    if (curIsDelta) {
        // Smooth mirror / glass: the full path contribution was computed by WavefrontTrace
        indirectRad = cur.sampleRadianceAndSum.rgb;
    } else {
        // 0. Current pixel's initial sample (M = 1, W = 1/p_source)
        if (cur.samplePosAndM.w > 0.0 && cur.sampleNormalAndW.w > 0.0) {
            GiTargetEval t = evalGiTarget(surf, bsdf, cur.samplePosAndM.xyz, cur.sampleNormalAndW.xyz,
                                          cur.sampleRadianceAndSum.rgb);
            float pHat = t.valid ? luminanceRec709(t.contrib) : 0.0;
            float w = pHat * cur.sampleNormalAndW.w * cur.samplePosAndM.w;
            updateReservoirGi(combined, cur.samplePosAndM.xyz, cur.sampleNormalAndW.xyz,
                              cur.sampleRadianceAndSum.rgb, w, cur.samplePosAndM.w, rng.nextFloat());
        } else if (cur.samplePosAndM.w > 0.0) {
            combined.samplePosAndM.w += cur.samplePosAndM.w; // valid but zero-weight candidate
        }
        float curM = max(cur.samplePosAndM.w, 1.0);

        if (p.enableRestirGi != 0u) {
            // 1. Temporal reuse (motion vector: prevUv = uv + mv)
            if (p.historyValid != 0u) {
                Texture2D<float4> mvTex =
                    gSampledTextures[NonUniformResourceIndex(p.motionSampledIndex)];
                Texture2D<float4> prevNormDepthTex =
                    gSampledTextures[NonUniformResourceIndex(p.prevNormalDepthSampledIndex)];
                float2 mv = mvTex.Load(int3(int(tid.x), int(tid.y), 0)).xy;
                float2 curUv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
                int2 prevPx = int2(floor((curUv + mv) * cam.viewportAndInv.xy));
                if (prevPx.x >= 0 && prevPx.x < int(p.width) && prevPx.y >= 0 &&
                    prevPx.y < int(p.height)) {
                    float4 prevND = prevNormDepthTex.Load(int3(prevPx, 0));
                    float depthRelErr =
                        abs(prevND.w - surf.posAndDepth.w) / max(surf.posAndDepth.w, 0.1 * kUnitsPerMetre);
                    float normDot = dot(prevND.xyz, surf.normalAndMatId.xyz);
                    if (prevND.w > 0.0 && depthRelErr < 0.10 && normDot > 0.88) {
                        uint prevIdx = uint(prevPx.y) * p.width + uint(prevPx.x);
                        GpuReservoirGi prevGi = p.prevGiReservoirs[prevIdx];
                        if (prevGi.samplePosAndM.w > 0.0 && prevGi.sampleNormalAndW.w > 0.0) {
                            float prevM = min(prevGi.samplePosAndM.w, kTemporalMCap * curM);
                            // Previous-frame camera-relative positions -> current camera space
                            bool prevSky = dot(prevGi.sampleNormalAndW.xyz, prevGi.sampleNormalAndW.xyz) < 1e-6;
                            float3 samplePos = prevSky ? prevGi.samplePosAndM.xyz
                                                       : (prevGi.samplePosAndM.xyz + cam.cameraDeltaAndNear.xyz);
                            GiTargetEval t = evalGiTarget(surf, bsdf, samplePos,
                                                          prevGi.sampleNormalAndW.xyz,
                                                          prevGi.sampleRadianceAndSum.rgb);
                            float pHat = t.valid ? luminanceRec709(t.contrib) : 0.0;
                            float w = pHat * prevGi.sampleNormalAndW.w * prevM;
                            updateReservoirGi(combined, samplePos, prevGi.sampleNormalAndW.xyz,
                                              prevGi.sampleRadianceAndSum.rgb, w, prevM,
                                              rng.nextFloat());
                        }
                    }
                }
            }

            // 2. Spatial reuse of 4 neighbours' initial reservoirs with the reconnection Jacobian
            static const int2 kOffsets[4] = {int2(-6, 2), int2(6, -2), int2(-2, -6), int2(2, 6)};
            for (uint n = 0u; n < 4u; ++n) {
                int2 nbPx = clamp(int2(tid.xy) + kOffsets[n], int2(0, 0),
                                  int2(int(p.width) - 1, int(p.height) - 1));
                uint nbIdx = uint(nbPx.y) * p.width + uint(nbPx.x);
                if (nbIdx == pixelIdx) {
                    continue;
                }
                GpuPrimarySurface nbSurf = p.surfaces[nbIdx];
                if (nbSurf.posAndDepth.w <= 0.0) {
                    continue;
                }
                float depthRelErr =
                    abs(nbSurf.posAndDepth.w - surf.posAndDepth.w) / max(surf.posAndDepth.w, 0.1 * kUnitsPerMetre);
                float normDot = dot(nbSurf.normalAndMatId.xyz, surf.normalAndMatId.xyz);
                if (depthRelErr > 0.10 || normDot < 0.88) {
                    continue;
                }
                GpuReservoirGi nbGi = p.curGiReservoirs[nbIdx];
                if (nbGi.samplePosAndM.w <= 0.0 || nbGi.sampleNormalAndW.w <= 0.0) {
                    continue;
                }
                float J = reconnectionJacobian(surf.posAndDepth.xyz, nbSurf.posAndDepth.xyz,
                                               nbGi.samplePosAndM.xyz, nbGi.sampleNormalAndW.xyz);
                if (J <= 1.0 / kMaxJacobian || J >= kMaxJacobian) {
                    continue;
                }
                GiTargetEval t = evalGiTarget(surf, bsdf, nbGi.samplePosAndM.xyz,
                                              nbGi.sampleNormalAndW.xyz,
                                              nbGi.sampleRadianceAndSum.rgb);
                float pHat = t.valid ? luminanceRec709(t.contrib) : 0.0;
                float w = pHat * nbGi.sampleNormalAndW.w * nbGi.samplePosAndM.w * J;
                updateReservoirGi(combined, nbGi.samplePosAndM.xyz, nbGi.sampleNormalAndW.xyz,
                                  nbGi.sampleRadianceAndSum.rgb, w, nbGi.samplePosAndM.w,
                                  rng.nextFloat());
            }
        }

        // 3. Final shading with the selected sample + visibility of the reconnection segment
        if (combined.samplePosAndM.w > 0.0 && combined.sampleRadianceAndSum.w > 0.0) {
            GiTargetEval t = evalGiTarget(surf, bsdf, combined.samplePosAndM.xyz,
                                          combined.sampleNormalAndW.xyz,
                                          combined.sampleRadianceAndSum.rgb);
            float pHat = t.valid ? luminanceRec709(t.contrib) : 0.0;
            float W = (pHat > 0.0)
                          ? combined.sampleRadianceAndSum.w / (combined.samplePosAndM.w * pHat)
                          : 0.0;
            combined.sampleNormalAndW.w = W;
            if (W > 0.0) {
                float3 N = surf.normalAndMatId.xyz;
                float side = (dot(t.wi, N) >= 0.0) ? 1.0 : -1.0;
                float3 origin = surf.posAndDepth.xyz +
                                N * (side * (1e-3 * kUnitsPerMetre + 1e-5 * surf.posAndDepth.w));
                bool visible = !traceShadowRay(p.tlasIndex, origin, t.wi, 1e-4 * kUnitsPerMetre, t.maxDist,
                                               p.rtMeshes, p.rtInstances, p.materials);
                if (visible) {
                    indirectRad = t.contrib * W;
                } else {
                    combined.sampleNormalAndW.w = 0.0;
                }
            }
        } else {
            combined.sampleNormalAndW.w = 0.0;
        }
        // Bounded history for the next frame (W unchanged: it is per-sample, M only scales reuse)
        combined.samplePosAndM.w = min(combined.samplePosAndM.w, kStoredMCap);
    }

    p.outGiReservoirs[pixelIdx] = combined;

    Texture2D<float4> directTex = gSampledTextures[NonUniformResourceIndex(p.directSampledIndex)];
    float3 directRad = directTex.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
    float3 totalRad = surf.emissionAndMeta.rgb + directRad + indirectRad;
    if (any(isnan(totalRad)) || any(isinf(totalRad))) {
        totalRad = float3(0.0);
    }
    // Real-time firefly guard on the final noisy estimate only (denoiser input)
    outHdr[tid.xy] = float4(min(max(totalRad, float3(0.0)), float3(64.0)), 1.0);
}
