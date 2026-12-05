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
    uint* sampleHashes;        // per pixel: giSampleIdentity of the stored sample (0 = none)
    float* duplicationScores;  // per pixel: duplication score of the stored sample (previous
                               // frame when read by csRestirGiReuse)
    uint4* spatialNeighbours;  // per pixel: up to 4 neighbour pixel indices (kNoNeighbour = none)
    uint tlasIndex;
    uint directSampledIndex;
    uint motionSampledIndex;
    uint prevNormalDepthSampledIndex;
    uint outNoisyHdrStorageIndex;
    uint width;
    uint height;
    uint historyValid;
    uint enableRestirGi;
    // Frame data diffuse / specular split (0xFFFFFFFF = none; all three set or none):
    uint directDiffuseSampledIndex;   // diffuse share of the direct radiance (RestirDi)
    uint outDiffuseStorageIndex;      // direct + indirect diffuse radiance (modulated)
    uint outSpecularStorageIndex;     // direct + indirect specular radiance, w = hit distance (cm)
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
//   temporal    M capped at Cap x the current M (history bounded), with
//               Cap = lerp(kTemporalMCap, kMinTemporalMCap, dup^kDuplicationBeta) where dup is
//               the duplication score of the reused reservoir (csRestirGiDuplication, ReSTIR PT
//               Enhanced, Lin et al. 2026, Section 5). The cap depends on the sample, so the MIS
//               weights no longer sum to one: this trades correlation for a small energy loss.
//   spatial     up to 4 neighbours chosen by G-buffer compatibility (csRestirSelectNeighbours,
//               WavefrontCommon.selectSpatialNeighbours);
//               reconnection Jacobian |J| = (cos_r / cos_q) * (|x_q - x_s|^2 / |x_r - x_s|^2)
//               using the stored sample normal; samples outside [1/10, 10] are rejected
// Sky samples store a direction (sample normal = 0): J = 1, visibility to infinity.
// Delta primary samples (W < 0) are not reusable and are added as-is.
static const float kTemporalMCap = 20.0;
static const float kMinTemporalMCap = 1.0;
static const float kDuplicationBeta = 0.1;
static const int kDuplicationRadius = 8; // 17 x 17 window, 288 other pixels
static const float kStoredMCap = 20.0;
static const float kMaxJacobian = 10.0;

struct GiTargetEval {
    float3 contrib; // f |cos| Lo
    float3 wi;
    float maxDist;
    bool valid;
    float3 diffuseContrib; // share of contrib leaving through the diffuse base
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
    r.diffuseContrib = float3(0.0);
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
    r.diffuseContrib = e.fDiffuse * abs(cosL) * sampleRad;
    r.valid = luminanceRec709(r.contrib) > 0.0;
    return r;
}

// Identity of a stored GI sample: shifted copies of one initial candidate keep the same position
// bits within a frame (spatial reuse copies them, temporal reuse adds the same camera delta).
uint giSampleIdentity(float3 samplePos) {
    uint h = pcgHash(asuint(samplePos.x) ^ 0x9E3779B9u);
    h = pcgHash(h ^ asuint(samplePos.y));
    h = pcgHash(h ^ asuint(samplePos.z));
    return max(h, 1u);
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

    bool writeSplit = p.outDiffuseStorageIndex != 0xFFFFFFFFu;

    GpuPrimarySurface surf = p.surfaces[pixelIdx];
    if (surf.posAndDepth.w <= 0.0) {
        // Sky pixel: emit physical sky stored in surf.emissionAndMeta
        p.outGiReservoirs[pixelIdx] = emptyReservoirGi();
        p.sampleHashes[pixelIdx] = 0u;
        outHdr[tid.xy] = float4(surf.emissionAndMeta.rgb, 1.0);
        if (writeSplit) {
            RWTexture2D<float4> outDiffuse =
                gStorageTextures[NonUniformResourceIndex(p.outDiffuseStorageIndex)];
            RWTexture2D<float4> outSpecular =
                gStorageTextures[NonUniformResourceIndex(p.outSpecularStorageIndex)];
            outDiffuse[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
            outSpecular[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        }
        return;
    }

    GpuCameraData cam = p.camera[0];
    GpuMaterial mat = p.materials[asuint(surf.normalAndMatId.w)];
    OpenPbrSlab bsdf = primarySurfaceBsdf(surf, mat);
    RngState rng = RngState(tid.xy, cam.frameIndex, 30013u);

    GpuReservoirGi cur = p.curGiReservoirs[pixelIdx];
    GpuReservoirGi combined = emptyReservoirGi();
    float3 indirectRad = float3(0.0);
    float3 indirectDiffuse = float3(0.0);
    float hitDistance = 0.0; // of the indirect sample, 0 = unknown (delta paths, no sample)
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
                        if (prevGi.samplePosAndM.w > 0.0 && prevGi.sampleNormalAndW.w == 0.0) {
                            // History without a usable sample (zero target, or found occluded by
                            // the final shading): an estimate of zero that still counts with its
                            // M. Skipping it would average the non-zero frames only.
                            combined.samplePosAndM.w += min(prevGi.samplePosAndM.w, kTemporalMCap * curM);
                        } else if (prevGi.samplePosAndM.w > 0.0 && prevGi.sampleNormalAndW.w > 0.0) {
                            float dup = p.duplicationScores[prevIdx];
                            float cap = (dup > 0.0)
                                            ? lerp(kTemporalMCap, kMinTemporalMCap,
                                                   pow(min(dup, 1.0), kDuplicationBeta))
                                            : kTemporalMCap;
                            float prevM = min(prevGi.samplePosAndM.w, cap * curM);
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

            // 2. Spatial reuse of up to 4 neighbours' initial reservoirs, chosen by compatibility
            //    (csRestirSelectNeighbours), with the reconnection Jacobian
            uint4 nbSel = p.spatialNeighbours[pixelIdx];
            for (uint n = 0u; n < kMaxSpatialNeighbours; ++n) {
                uint nbIdx = nbSel[n];
                if (nbIdx == kNoNeighbour) {
                    continue;
                }
                GpuPrimarySurface nbSurf = p.surfaces[nbIdx];
                GpuReservoirGi nbGi = p.curGiReservoirs[nbIdx];
                if (nbGi.samplePosAndM.w <= 0.0 || nbGi.sampleNormalAndW.w < 0.0) {
                    continue; // empty, or a delta sample that cannot be reused
                }
                if (nbGi.sampleNormalAndW.w == 0.0) {
                    combined.samplePosAndM.w += nbGi.samplePosAndM.w; // zero estimate: M still counts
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
                // t.wi / t.maxDist start at the visible point itself: from the offset origin that
                // ray reaches the sample's own surface before maxDist (two facing planes H apart:
                // at d (1 - offset / H), i.e. always occluded for H < 1000 offsets ~ 1 m). Aim at
                // the sample offset to its lit side instead, as ptShift does (RestirPt.slang).
                float3 shadowDir = t.wi;
                float shadowDist = t.maxDist;
                bool skySample = dot(combined.sampleNormalAndW.xyz, combined.sampleNormalAndW.xyz) < 1e-6;
                if (!skySample) {
                    float3 seg = offsetRayOrigin(combined.samplePosAndM.xyz,
                                                 combined.sampleNormalAndW.xyz, -t.wi) - origin;
                    shadowDist = length(seg);
                    shadowDir = seg / max(shadowDist, 1e-12);
                    if (dot(shadowDir, t.wi) <= 0.0) {
                        shadowDist = 0.0; // endpoints closer than the offsets: nothing in between
                    }
                }
                bool visible = shadowDist <= 1e-4 * kUnitsPerMetre ||
                               !traceShadowRay(p.tlasIndex, origin, shadowDir, 1e-4 * kUnitsPerMetre,
                                               shadowDist, p.rtMeshes, p.rtInstances, p.materials);
                if (visible) {
                    indirectRad = t.contrib * W;
                    indirectDiffuse = t.diffuseContrib * W;
                    hitDistance = skySample ? 0.0 : length(combined.samplePosAndM.xyz - surf.posAndDepth.xyz);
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
    // Only reservoirs the next frame can reuse (W > 0) take part in the duplication map
    p.sampleHashes[pixelIdx] =
        (combined.sampleNormalAndW.w > 0.0) ? giSampleIdentity(combined.samplePosAndM.xyz) : 0u;

    Texture2D<float4> directTex = gSampledTextures[NonUniformResourceIndex(p.directSampledIndex)];
    float3 directRad = directTex.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
    float3 noisyRad = directRad + indirectRad;
    if (any(isnan(noisyRad)) || any(isinf(noisyRad))) {
        noisyRad = float3(0.0);
    }
    // Real-time firefly guard on the final noisy estimate only (denoiser input). The surface
    // emission is exact (it is also the denoisers' emission guide): it is added after the cap, so
    // an emitter brighter than the cap keeps its radiance.
    // Known limit: analytic area lights (sphere / rect) have no geometry, so the camera does not
    // see them in this mode (ReSTIR PT and the reference tracers intersect them on camera rays).
    // Showing them needs their radiance in the primary surface record and in the emission guide
    // (WavefrontPrimary.slang), otherwise the denoisers demodulate and blur it.
    outHdr[tid.xy] =
        float4(min(max(noisyRad, float3(0.0)), float3(64.0)) + max(surf.emissionAndMeta.rgb, float3(0.0)),
               1.0);

    if (writeSplit) {
        Texture2D<float4> directDiffTex =
            gSampledTextures[NonUniformResourceIndex(p.directDiffuseSampledIndex)];
        float3 directDiffuse = directDiffTex.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
        float3 diffuseRad = directDiffuse + indirectDiffuse;
        float3 specularRad = (directRad - directDiffuse) + (indirectRad - indirectDiffuse);
        if (any(isnan(diffuseRad)) || any(isinf(diffuseRad)) || any(isnan(specularRad)) ||
            any(isinf(specularRad))) {
            diffuseRad = float3(0.0);
            specularRad = float3(0.0);
        }
        RWTexture2D<float4> outDiffuse =
            gStorageTextures[NonUniformResourceIndex(p.outDiffuseStorageIndex)];
        RWTexture2D<float4> outSpecular =
            gStorageTextures[NonUniformResourceIndex(p.outSpecularStorageIndex)];
        outDiffuse[tid.xy] = float4(min(max(diffuseRad, float3(0.0)), float3(64.0)), 1.0);
        outSpecular[tid.xy] =
            float4(min(max(specularRad, float3(0.0)), float3(64.0)), hitDistance);
    }
}

// Duplication map (ReSTIR PT Enhanced, Lin, Kettunen, Wyman 2026, Section 5): for each pixel, the
// number of other pixels of its 17 x 17 neighbourhood that hold the same sample, divided by 288.
// 16 x 16 pixels per group read a 32 x 32 tile of sample identities from groupshared memory.
static const uint kDupGroup = 16u;
static const uint kDupTile = kDupGroup + 2u * uint(kDuplicationRadius);
groupshared uint gsSampleHash[kDupTile * kDupTile];

[shader("compute")]
[numthreads(16, 16, 1)]
void csRestirGiDuplication(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID,
                           uint3 ltid : SV_GroupThreadID, uint lidx : SV_GroupIndex) {
    RestirGiParams p = pc.params[0];
    int2 tileOrigin = int2(gid.xy * kDupGroup) - kDuplicationRadius;
    for (uint i = lidx; i < kDupTile * kDupTile; i += kDupGroup * kDupGroup) {
        int2 q = tileOrigin + int2(int(i % kDupTile), int(i / kDupTile));
        bool inside = q.x >= 0 && q.y >= 0 && q.x < int(p.width) && q.y < int(p.height);
        gsSampleHash[i] = inside ? p.sampleHashes[uint(q.y) * p.width + uint(q.x)] : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }
    uint centre = (ltid.y + uint(kDuplicationRadius)) * kDupTile + ltid.x + uint(kDuplicationRadius);
    uint h = gsSampleHash[centre];
    uint count = 0u;
    if (h != 0u) {
        for (uint dy = 0u; dy <= 2u * uint(kDuplicationRadius); ++dy) {
            uint row = (ltid.y + dy) * kDupTile + ltid.x;
            for (uint dx = 0u; dx <= 2u * uint(kDuplicationRadius); ++dx) {
                count += (gsSampleHash[row + dx] == h) ? 1u : 0u;
            }
        }
        count -= 1u; // the pixel itself
    }
    float side = float(2 * kDuplicationRadius + 1);
    p.duplicationScores[tid.y * p.width + tid.x] = float(count) / (side * side - 1.0);
}
