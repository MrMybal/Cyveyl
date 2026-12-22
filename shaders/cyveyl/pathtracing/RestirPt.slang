// ReSTIR PT Enhanced (Lin, Kettunen, Wyman, "ReSTIR PT Enhanced: Algorithmic Advances for Faster
// and More Robust ReSTIR Path Tracing", PACMCGIT / I3D 2026), on top of ReSTIR PT (Lin et al. 2022).
//
// Real-time path tracing technique of RenderMode::PathTraceRealtime, alternative to the separate
// ReSTIR DI + ReSTIR GI passes (RenderSettings::realtimePathTracer = RestirPt). Passes:
//   csRestirPtInitialTemporal  path tree from x1 (unified DI + GI, Section 6.1) -> one path per
//                              pixel by RIS; temporal GRIS with the previous frame's reservoir
//                              (pairwise MIS, duplication-map confidence cap, dual motion vectors)
//   csRestirPtSpatialShift     paired spatial reuse pre-pass (Section 3): every pixel shifts its
//                              path to its partner in each of the 3 pairing textures
//   csRestirPtSpatialResample  pairwise-MIS resampling with the 3 partners, colour shading with
//                              vector-valued weights (Section 6.3), stores the history reservoir
//   csRestirGiDuplication      (RestirGi.slang) duplication map of the stored paths (Section 5)
//
// Path space. Paths start at the primary vertex x1 of the pixel (GpuPtPrimaryVertex) and live in
// primary sample space (PSS): one random stream per vertex and purpose, derived from the path's
// seed, so a path is entirely given by (seed, primary vertex). Light reaches a path the same way as
// in the other tracers: analytic lights by NEE only (or by BSDF rays after a delta lobe / from
// inside a medium, where no NEE is done), emissive surfaces and the sky by BSDF rays only (the sun
// disk is excluded from the sky when the sun is the NEE light 0). Each light path therefore has a
// single strategy and no MIS weight between strategies. A candidate path is identified by its
// length n (index of its light vertex) and its strategy (NEE or BSDF hit).
//
// Hybrid shift (random replay, then reconnection at x_k). The reconnection vertex is the first
// pair (x_{k-1}, x_k), k >= 2, that passes the Section 4 criteria:
//   roughness(x_{k-1}) >= 0.2, non-delta sample at x_{k-1}, edge outside any medium, and the dual
//   ray footprint test  min(1/(p_{k-1} G(x_{k-1}->x_k)), 1/(p_k(rev) G(x_k->x_{k-1})))
//   >= (sigma/100) 4 pi |x0-x1|^2 / cos(x1), sigma = 0.02. The inverse test is skipped when x_k
//   is the light vertex (emitter, sky).
// NEE paths with no earlier reconnection reconnect at the light vertex (forced, Section 6.2.3).
// BSDF-terminated paths with no qualifying pair are fully replayed (Jacobian 1). Russian roulette
// only runs at initial sampling and divides the candidate weight (Section 6.2.4); random replay
// never terminates a path early. RIS over NEE candidates (Section 6.1, K candidates at x1 and
// K / i^2 at vertex i) keeps the PSS integrand F = f / p1 and puts W_RIS p1 in the candidate weight.
// A shift fails (zero contribution) when the shifted path reconnects earlier, reaches the
// reconnection vertex inside a medium, does not satisfy the criteria, or is occluded.
//
// Jacobian. With cached = p^x_{k-1}(w) G_x p^x_k(w_k) of the base path (only the factors that
// exist for the path type) the shift returns F_y |J| and |J| = (same product for y) / cached.
//
// Not implemented from the paper: stream compaction of the replay pairs (6.2.2) and the
// presampled light tiles of RIS NEE; both only change performance, not the estimator.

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
import cyveyl.pathtracing.WavefrontCommon;
import cyveyl.pathtracing.LightHistory;

// ReSTIR PT reservoir (64 bytes, Section 6.2.1 layout).
struct GpuPtReservoir {
    float4 fAndW;     // rgb = F, the PSS integrand of the stored path in the owner pixel's domain
                      //       (target p_hat = luminance(F)), a = unbiased contribution weight W
    uint4 ids;        // x = path seed, y = info bits (kPtInfo*), z = reconnection instance index
                      // (light index for a light vertex), w = reconnection mesh triangle
    uint4 rc;         // x = asuint(barycentric u), y = direction leaving x_k or sky direction
                      // (ptEncodeOct), z = asuint(cached pdf product), w = asuint(confidence M)
    float4 rcRadiance;// rgb = radiance carried by the copied suffix (see ptShift); for a light
                      //       vertex: the sampled light position (cam-rel) or direction;
                      //       a = barycentric v of a surface reconnection vertex. Full precision
                      //       barycentrics keep the shift exactly invertible (unorm16 moved x_k
                      //       enough to bias repeated temporal shifts).
};

struct RestirPtParams {
    GpuCameraData* camera;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    GpuRtMeshData* rtMeshes;
    GpuRtInstanceData* rtInstances;
    GpuPtPrimaryVertex* curVertices;
    GpuPtPrimaryVertex* prevVertices;
    GpuPrimarySurface* surfaces;
    GpuPtReservoir* history;   // previous frame's stored reservoirs, overwritten by the spatial pass
    GpuPtReservoir* temporal;  // temporal reuse output (spatial reuse input)
    float4* shifted;           // 3 per pixel: F_y |J| (rgb) and |J| (a) of the pixel's path
                               // shifted to its partner in pairing texture t
    uint* pairing;             // texels of the 3 pairing textures (int8 dx, int8 dy)
    uint* sampleHashes;        // per pixel: identity of the stored path (0 = none)
    float* duplicationScores;  // per pixel: duplication score of the previous frame's paths
    GpuLightHistory* lightHistory; // null: no light changed since the frame of `history`
    uint lightCount;
    uint tlasIndex;
    uint width;
    uint height;
    uint maxBounces;
    uint flags;                // kPtFlag*
    uint rtInstanceCount;
    uint frameIndex;
    uint risNeeCandidates;     // NEE candidates at x1 (K / i^2 at vertex i, at least 1)
    uint outHdrStorageIndex;   // noisy HDR output (spatial resample pass)
    uint4 pairingTex[3];       // x = size, y = first texel, z = bit0 flip x, bit1 flip y,
                               // bit2 transpose, w = offset x | offset y << 16
    float fireflyClamp;        // bound of the path-traced radiance per channel (biased guard)
};

struct RestirPtPush {
    RestirPtParams* params;
};

[[vk::push_constant]]
ConstantBuffer<RestirPtPush> pc;

static const uint kPtFlagMultiScale = 1u;
static const uint kPtFlagHistoryValid = 2u;
static const uint kPtFlagTemporal = 4u;
static const uint kPtFlagSpatial = 8u;
// Temporal confidence cap from the duplication map (Section 5). The cap depends on the stored
// path itself (its hash and its copies), so the pairwise MIS weights no longer sum to one exactly:
// it trades a small bias (about +1% in RestirPtRegression) for fewer correlation artifacts.
static const uint kPtFlagDuplicationCap = 16u;

// Info bits of GpuPtReservoir.ids.y
static const uint kPtInfoRcMask = 0xFu;     // reconnection vertex index k (0 = full replay)
static const uint kPtInfoLeafShift = 4u;    // index n of the light vertex (4 bits)
static const uint kPtInfoLeafNee = 1u << 8u;   // NEE path (else BSDF-sampled light vertex)
static const uint kPtInfoRcLeaf = 1u << 9u;    // x_k is the light vertex
static const uint kPtInfoRcSky = 1u << 10u;    // x_k is the sky (direction)
static const uint kPtInfoRcFront = 1u << 11u;  // x_k seen from x_{k-1} on its front face
static const uint kPtInfoValid = 1u << 12u;    // holds a path
static const uint kPtInfoRcNextNee = 1u << 13u;// the direction leaving x_k is the NEE direction

static const float kPtRoughnessMin = 0.2;
static const float kPtFootprintSigma = 0.02;
static const float kPtTemporalMCap = 20.0;
static const float kPtMinTemporalMCap = 1.0;
static const float kPtDuplicationBeta = 0.1;
static const uint kPtPairingTextures = 3u;
static const uint kPtMaxVertices = 6u; // scattering vertices: x1 + up to 5 bounces
static const uint kPtMaxLightVertex = kPtMaxVertices + 1u; // NEE from the last vertex

// Random stream purposes (one stream per vertex and purpose)
static const uint kPtStreamBsdf = 0u;
static const uint kPtStreamNee = 1u;
static const uint kPtStreamRoulette = 2u;
static const uint kPtStreamResample = 3u;

uint ptStreamSeed(uint seed, uint vertex, uint purpose) {
    return pcgHash(seed ^ pcgHash(vertex * 0x9E3779B9u + purpose * 0x632BE5ABu + 0x2545F491u));
}

float ptMaxComponent(float3 v) {
    return max(v.x, max(v.y, v.z));
}

bool ptFinite(float3 v) {
    return !any(isnan(v)) && !any(isinf(v));
}

GpuPtReservoir ptEmptyReservoir(float confidence) {
    GpuPtReservoir r;
    r.fAndW = float4(0.0);
    r.ids = uint4(0u);
    r.rc = uint4(0u, 0u, 0u, asuint(confidence));
    r.rcRadiance = float4(0.0);
    return r;
}

bool ptHasPath(GpuPtReservoir r) {
    return (r.ids.y & kPtInfoValid) != 0u && r.fAndW.a > 0.0;
}

float ptConfidence(GpuPtReservoir r) {
    return asfloat(r.rc.w);
}


// ---------------------------------------------------------------------------------------------
// Path vertices
// ---------------------------------------------------------------------------------------------
struct PtVertex {
    float3 P;          // camera-relative position (current frame)
    float3 N;          // shading normal (normal mapped)
    float3 T;
    float3 B;
    float3 Ng;         // geometric normal facing the incoming direction
    float3 V;          // unit direction toward the previous vertex
    bool frontFace;
    float roughness;
    OpenPbrSlab bsdf;
};

// x1 of a pixel. posOffset converts the stored camera-relative position to the current frame
// (0 for the current frame, cameraDelta for the previous one). thr = Section 4 footprint bound.
PtVertex ptPrimaryVertex(GpuPtPrimaryVertex pv, float3 posOffset, GpuMaterial* materials,
                         out float thr) {
    PtVertex v;
    uint mi = asuint(pv.posAndMat.w);
    v.P = pv.posAndMat.xyz + posOffset;
    v.V = normalize(-pv.posAndMat.xyz); // toward that frame's camera (translation invariant)
    float3 N = ptDecodeOct(pv.frame.x);
    float3 T = ptDecodeOct(pv.frame.y);
    float3 B = ptDecodeOct(pv.frame.z);
    v.Ng = ptDecodeOct(pv.frame.w);
    v.frontFace = (asuint(pv.uvMvFlags.w) & 1u) != 0u;
    ResolvedSurfaceMaterial rm =
        resolveMaterialTexturesForView(materials[mi], pv.uvMvFlags.xy, N, T, B, 0.0, v.V);
    v.N = rm.normal;
    v.T = rm.tangent;
    v.B = rm.bitangent;
    v.bsdf.mat = rm.mat;
    v.roughness = saturate(rm.mat.baseParams.y);
    float d2 = dot(pv.posAndMat.xyz, pv.posAndMat.xyz);
    float cos1 = max(abs(dot(v.Ng, v.V)), 1e-3);
    thr = (kPtFootprintSigma / 100.0) * (4.0 * kPi) * d2 / cos1;
    return v;
}

PtVertex ptHitVertex(RtSurfaceHit h, float3 V, GpuMaterial* materials) {
    PtVertex v;
    ResolvedSurfaceMaterial rm = resolveMaterialTexturesForView(
        materials[h.materialIndex], h.uv, h.normal, h.tangent, h.bitangent, 1.0, V);
    v.P = h.posCamRel;
    v.N = rm.normal;
    v.T = rm.tangent;
    v.B = rm.bitangent;
    v.Ng = h.geomNormal;
    v.V = V;
    v.frontFace = h.frontFace;
    v.bsdf.mat = rm.mat;
    v.roughness = saturate(rm.mat.baseParams.y);
    return v;
}

// ---------------------------------------------------------------------------------------------
// Reconnection criteria (Section 4)
// ---------------------------------------------------------------------------------------------

// Every test of the pair (a = x_{k-1}, b = x_k) except the inverse footprint at b. pdfA = solid
// angle density of the direction a -> b at a; g returns G(a -> b) = |cos_b| / d^2 (0 for the sky).
bool ptEdgeQualifies(float roughA, bool deltaA, bool mediumAtA, bool edgeInMedium, float pdfA,
                     float3 pA, float3 pB, float3 ngB, bool bIsSky, float thr, out float g) {
    g = 0.0;
    if (roughA < kPtRoughnessMin || deltaA || mediumAtA || edgeInMedium || !(pdfA > 0.0)) {
        return false;
    }
    if (bIsSky) {
        return true; // unbounded distance: infinite footprint
    }
    float3 d = pB - pA;
    float d2 = max(dot(d, d), 1e-12);
    g = abs(dot(ngB, d)) * rsqrt(d2) / d2;
    if (!(g > 0.0)) {
        return false;
    }
    return 1.0 / (pdfA * g) >= thr;
}

// Inverse ray footprint at b = x_k: density of sampling the direction back toward a when the path
// leaves b along wNext.
bool ptReverseQualifies(PtVertex b, float3 wNext, float3 pA, float3 ngA, float thr) {
    float3 toA = pA - b.P;
    float d2 = max(dot(toA, toA), 1e-12);
    float3 dirA = toA * rsqrt(d2);
    float pdfRev = b.bsdf.pdfWithSide(wNext, dirA, b.N, b.T, b.B, b.frontFace);
    float g = abs(dot(ngA, dirA)) / d2;
    float prod = pdfRev * g;
    if (!(prod > 0.0)) {
        return true;
    }
    return 1.0 / prod >= thr;
}

// ---------------------------------------------------------------------------------------------
// Lights
// ---------------------------------------------------------------------------------------------
// The sun is whichever directional light the list holds, not necessarily lights[0]
bool ptSunIsNeeLight(RestirPtParams p) {
    return lightsIncludeSun(p.lights, p.lightCount);
}

float ptLightPmf(RestirPtParams p, float3 P, uint index) {
    if (p.lightCount > kLightExactSelectionMax) {
        return 1.0 / float(p.lightCount);
    }
    float total = 0.0;
    for (uint i = 0u; i < p.lightCount; ++i) {
        total += lightSelectionWeight(p.lights[i], P);
    }
    return lightSelectionPmf(p.lights, p.lightCount, P, index, total);
}

// Area density with which sampleLight(l, P, .) produces samplePos (1 for delta lights).
float ptLightPdfArea(GpuLight l, float3 P, float3 samplePos) {
    uint t = lightType(l);
    if (t == kLightAreaRect) {
        float3 c;
        float3 n;
        float3 hr;
        float3 hu;
        rectLightFrame(l, c, n, hr, hu);
        return 1.0 / max(4.0 * length(hr) * length(hu), 1e-8);
    }
    if (t == kLightAreaSphere) {
        float3 centre = l.posOrDirAndType.xyz;
        float oneMinusCosMax = sphereLightOneMinusCosMax(centre - P, sphereLightRadius(l));
        if (oneMinusCosMax <= 0.0) {
            return 0.0;
        }
        float3 toS = samplePos - P;
        float d2 = max(dot(toS, toS), 1e-12);
        float3 wi = toS * rsqrt(d2);
        float cosL = max(dot(normalize(samplePos - centre), -wi), 1e-6);
        return cosL / (kTwoPi * oneMinusCosMax * d2);
    }
    return 1.0;
}

// Radiance reaching a vertex along a BSDF-sampled direction (a "BSDF" light vertex): emission of
// the hit surface or the sky, plus analytic area lights when the scattering vertex had no NEE
// for this lobe (countLights: delta lobe, or no NEE at that vertex).
float3 ptBsdfLightRadiance(RestirPtParams p, GpuSkyParams sky, bool hit, float tGeom,
                           float3 emission, float3 origin, float3 dir, bool inMedium,
                           bool countLights) {
    float3 Le = float3(0.0);
    if (countLights && !inMedium) {
        for (uint li = 0u; li < p.lightCount; ++li) {
            GpuLight l = p.lights[li];
            if (!lightIsArea(l)) {
                continue;
            }
            float tl;
            float3 L;
            float pdfL;
            if (intersectAreaLight(l, origin, dir, tGeom, tl, L, pdfL)) {
                Le += L;
            }
        }
    }
    if (!hit) {
        if (!inMedium) {
            Le += evaluatePhysicalSkyWithCloudsEx(dir, sky, (p.flags & kPtFlagMultiScale) != 0u, 0.0,
                                                  countLights || !ptSunIsNeeLight(p));
        }
    } else {
        Le += emission;
    }
    return Le;
}

// ---------------------------------------------------------------------------------------------
// Initial sampling: path tree from x1, one path selected by RIS (streaming)
// ---------------------------------------------------------------------------------------------
struct PtCandidate {
    float3 F;
    uint info;
    uint rcA;       // instance or light index
    uint rcB;       // mesh triangle
    float2 rcBary;  // barycentrics of the reconnection vertex (full precision)
    uint rcDir;
    float cached;
    float3 rcRad;
};

void ptStreamCandidate(inout GpuPtReservoir r, inout float wSum, PtCandidate c, float w, float u) {
    if (!(w > 0.0) || isinf(w)) {
        return;
    }
    wSum += w;
    if (u * wSum <= w) {
        r.fAndW.rgb = c.F;
        r.ids.y = c.info | kPtInfoValid;
        r.ids.z = c.rcA;
        r.ids.w = c.rcB;
        r.rc.x = asuint(c.rcBary.x);
        r.rc.y = c.rcDir;
        r.rc.z = asuint(c.cached);
        r.rcRadiance = float4(c.rcRad, c.rcBary.y);
    }
}

GpuPtReservoir ptSampleInitial(RestirPtParams p, GpuSkyParams sky, PtVertex v1, float thr,
                               uint seed) {
    GpuPtReservoir r = ptEmptyReservoir(1.0);
    r.ids.x = seed;
    float wSum = 0.0;
    RngState resRng = RngState(ptStreamSeed(seed, 0u, kPtStreamResample));
    uint maxVertex = clamp(p.maxBounces, 1u, kPtMaxVertices - 1u) + 1u;

    PtVertex cur = v1;
    RtSurfaceHit curHit; // ids of cur (x1 is never a reconnection vertex)
    curHit.instanceIndex = 0u;
    curHit.globalTriangle = 0u;
    curHit.barycentrics = float2(0.0);
    curHit.frontFace = true;
    float3 beta = float3(1.0);
    float rrProb = 1.0;
    bool inMedium = false;
    float3 sigmaA = float3(0.0);
    bool curEdgeOk = false; // pair (x_{i-1}, x_i) passes all but the inverse footprint test
    float3 prevP = float3(0.0);
    float3 prevNg = float3(0.0);
    float prevPdf = 0.0;
    float prevG = 0.0;

    // Earliest reconnection vertex found along the BSDF path (shared prefix of later candidates)
    uint rcIdx = 0u;
    uint rcInst = 0u;
    uint rcTri = 0u;
    float2 rcBary = float2(0.0);
    uint rcDir = 0u;
    bool rcFront = true;
    float rcCached = 0.0;
    float3 betaSuffix = float3(1.0); // throughput from x_{rc+1}

    for (uint i = 1u; i <= maxVertex; ++i) {
        bool neeHere = (p.lightCount > 0u) && !inMedium;

        // ---- NEE at x_i (RIS over K light candidates, visibility of the selected one only) ----
        if (neeHere) {
            RngState nr = RngState(ptStreamSeed(seed, i, kPtStreamNee));
            uint K = max(1u, p.risNeeCandidates / (i * i));
            float risSum = 0.0;
            float selLum = 0.0;
            float3 selC = float3(0.0);
            float3 selWi = float3(0.0);
            float3 selPos = float3(0.0);
            float3 selLi = float3(0.0);
            float selDist = 0.0;
            float selPdf = 0.0;
            float selPmf = 0.0;
            float selPdfArea = 0.0;
            uint selLight = 0xFFFFFFFFu;
            for (uint j = 0u; j < K; ++j) {
                float uSel = nr.nextFloat();
                float2 uL = nr.nextFloat2();
                float uRis = nr.nextFloat();
                float pmf;
                float total;
                uint li = selectLight(p.lights, p.lightCount, cur.P, uSel, pmf, total);
                if (li == 0xFFFFFFFFu || !(pmf > 0.0)) {
                    continue;
                }
                LightSample ls = sampleLight(p.lights[li], cur.P, uL);
                if (!ls.valid || !(ls.pdf > 0.0)) {
                    continue;
                }
                float cosL = dot(cur.N, ls.wi);
                if (abs(cosL) <= 1e-5) {
                    continue;
                }
                BsdfEval e = cur.bsdf.evalWithSide(cur.V, ls.wi, cur.N, cur.T, cur.B, cur.frontFace);
                float3 c = e.f * ls.Li * (abs(cosL) / (pmf * ls.pdf));
                float l = luminanceRec709(c);
                if (!(l > 0.0) || isinf(l)) {
                    continue;
                }
                float wj = l / float(K);
                risSum += wj;
                if (uRis * risSum <= wj) {
                    selLum = l;
                    selC = c;
                    selWi = ls.wi;
                    selPos = ls.position;
                    selLi = ls.Li;
                    selDist = ls.dist;
                    selPdf = ls.pdf;
                    selPmf = pmf;
                    selPdfArea = ls.pdfArea;
                    selLight = li;
                }
            }
            if (selLight != 0xFFFFFFFFu) {
                float3 so = offsetRayOrigin(cur.P, cur.Ng, selWi);
                float maxDist = (selDist >= kLightInfiniteDistance) ? kLightInfiniteDistance
                                                                    : selDist * (1.0 - 1e-4);
                if (!traceShadowRay(p.tlasIndex, so, selWi, 1e-4 * kUnitsPerMetre, maxDist,
                                    p.rtMeshes, p.rtInstances, p.materials)) {
                    PtCandidate c;
                    c.F = beta * selC;
                    c.info = ((i + 1u) << kPtInfoLeafShift) | kPtInfoLeafNee;
                    c.rcA = 0u;
                    c.rcB = 0u;
                    c.rcBary = float2(0.0);
                    c.rcDir = 0u;
                    c.cached = 0.0;
                    c.rcRad = float3(0.0);
                    if (rcIdx != 0u) {
                        c.info |= rcIdx | (rcFront ? kPtInfoRcFront : 0u);
                        c.rcA = rcInst;
                        c.rcB = rcTri;
                        c.rcBary = rcBary;
                        c.rcDir = rcDir;
                        c.cached = rcCached;
                        c.rcRad = betaSuffix * selC;
                    } else if (i >= 2u && curEdgeOk &&
                               ptReverseQualifies(cur, selWi, prevP, prevNg, thr)) {
                        // Reconnect at x_i; the suffix is the NEE segment (light pdf in L_rc)
                        c.info |= i | kPtInfoRcNextNee | (curHit.frontFace ? kPtInfoRcFront : 0u);
                        c.rcA = curHit.instanceIndex;
                        c.rcB = curHit.globalTriangle;
                        c.rcBary = curHit.barycentrics;
                        c.rcDir = ptEncodeOct(selWi);
                        c.cached = prevPdf * prevG;
                        c.rcRad = selLi / (selPmf * selPdf);
                    } else {
                        // Forced reconnection at the light vertex (Section 6.2.3)
                        c.info |= (i + 1u) | kPtInfoRcLeaf;
                        c.rcA = selLight;
                        c.cached = selPmf * selPdfArea;
                        c.rcRad = selPos;
                    }
                    // Candidate weight: p_hat(F) * (W_RIS p1) / P(survival)
                    float w = luminanceRec709(c.F) * (risSum / selLum) / rrProb;
                    ptStreamCandidate(r, wSum, c, w, resRng.nextFloat());
                }
            }
        }

        if (i == maxVertex) {
            break;
        }

        // ---- BSDF sampling at x_i ----
        RngState br = RngState(ptStreamSeed(seed, i, kPtStreamBsdf));
        float2 u2 = br.nextFloat2();
        float u1 = br.nextFloat();
        BsdfSample smp = cur.bsdf.sampleWithSide(cur.V, cur.N, cur.T, cur.B, u2, u1, cur.frontFace);
        if (!(smp.pdf > 0.0) || all(smp.weight <= float3(0.0))) {
            break;
        }
        bool rcSetHere = false;
        if (rcIdx == 0u && i >= 2u && curEdgeOk && !smp.isDelta &&
            ptReverseQualifies(cur, smp.wi, prevP, prevNg, thr)) {
            rcIdx = i;
            rcSetHere = true;
            rcInst = curHit.instanceIndex;
            rcTri = curHit.globalTriangle;
            rcBary = curHit.barycentrics;
            rcFront = curHit.frontFace;
            rcDir = ptEncodeOct(smp.wi);
            rcCached = prevPdf * prevG * smp.pdf;
        }
        beta *= smp.weight;
        if (rcSetHere) {
            betaSuffix = float3(1.0);
        } else if (rcIdx != 0u) {
            betaSuffix *= smp.weight;
        }

        // Russian roulette: initial sampling only, outside the PSS parametrization
        if (i >= 2u) {
            RngState rr = RngState(ptStreamSeed(seed, i, kPtStreamRoulette));
            float survive = clamp(ptMaxComponent(beta), 0.1, 0.95);
            if (rr.nextFloat() > survive) {
                break;
            }
            rrProb *= survive;
        }

        bool mediumAtCur = inMedium;
        if (smp.isTransmission) {
            inMedium = cur.frontFace;
            sigmaA = inMedium ? computeBeerLambertSigmaA(cur.bsdf.mat) : float3(0.0);
        }
        float3 origin = offsetRayOrigin(cur.P, cur.Ng, smp.wi);
        RtSurfaceHit h = traceClosestHit(p.tlasIndex, origin, smp.wi, 1e-4 * kUnitsPerMetre,
                                         1e5 * kUnitsPerMetre, p.rtMeshes, p.rtInstances,
                                         p.materials);
        PtVertex nv;
        float3 emission = float3(0.0);
        if (h.hit) {
            nv = ptHitVertex(h, -smp.wi, p.materials);
            emission = nv.bsdf.emission();
        }
        float3 Le = ptBsdfLightRadiance(p, sky, h.hit, h.hit ? h.t : 1e30, emission, origin,
                                        smp.wi, inMedium, smp.isDelta || !neeHere);
        float3 segT = (inMedium && h.hit) ? exp(-sigmaA * h.t) : float3(1.0);
        beta *= segT;
        betaSuffix *= segT;

        float g;
        bool edgeOk = ptEdgeQualifies(cur.roughness, smp.isDelta, mediumAtCur, inMedium, smp.pdf,
                                      cur.P, h.hit ? h.posCamRel : float3(0.0),
                                      h.hit ? h.geomNormal : float3(0.0), !h.hit, thr, g);

        // ---- BSDF-sampled light vertex x_{i+1} ----
        if (luminanceRec709(Le) > 0.0) {
            PtCandidate c;
            c.F = beta * Le;
            c.info = (i + 1u) << kPtInfoLeafShift;
            c.rcA = 0u;
            c.rcB = 0u;
            c.rcBary = float2(0.0);
            c.rcDir = 0u;
            c.cached = 0.0;
            c.rcRad = float3(0.0);
            if (rcIdx != 0u) {
                c.info |= rcIdx | (rcFront ? kPtInfoRcFront : 0u);
                c.rcA = rcInst;
                c.rcB = rcTri;
                c.rcBary = rcBary;
                c.rcDir = rcDir;
                c.cached = rcCached;
                c.rcRad = betaSuffix * Le;
            } else if (edgeOk) {
                c.info |= (i + 1u) | kPtInfoRcLeaf;
                c.rcRad = Le;
                if (!h.hit) {
                    c.info |= kPtInfoRcSky;
                    c.rcDir = ptEncodeOct(smp.wi);
                    c.cached = smp.pdf;
                } else {
                    c.info |= h.frontFace ? kPtInfoRcFront : 0u;
                    c.rcA = h.instanceIndex;
                    c.rcB = h.globalTriangle;
                    c.rcBary = h.barycentrics;
                    c.cached = smp.pdf * g;
                }
            }
            float w = luminanceRec709(c.F) / rrProb;
            ptStreamCandidate(r, wSum, c, w, resRng.nextFloat());
        }

        if (!h.hit) {
            break;
        }
        prevP = cur.P;
        prevNg = cur.Ng;
        prevPdf = smp.pdf;
        prevG = g;
        curEdgeOk = edgeOk;
        cur = nv;
        curHit = h;
    }

    float pHat = luminanceRec709(r.fAndW.rgb);
    if ((r.ids.y & kPtInfoValid) != 0u && pHat > 0.0 && ptFinite(r.fAndW.rgb)) {
        r.fAndW.a = wSum / pHat;
    } else {
        r.ids.y = 0u;
        r.fAndW = float4(0.0);
    }
    return r;
}

// ---------------------------------------------------------------------------------------------
// Hybrid shift of a stored path into the domain of primary vertex y1
// ---------------------------------------------------------------------------------------------
struct PtShift {
    float3 fJ;  // F_y |J|
    float J;    // |J| (0 = failed shift)
};

PtShift ptFailedShift() {
    PtShift s;
    s.fJ = float3(0.0);
    s.J = 0.0;
    return s;
}

PtShift ptShift(RestirPtParams p, GpuSkyParams sky, GpuPtReservoir r, PtVertex y1, float thr) {
    PtShift fail = ptFailedShift();
    if (!ptHasPath(r)) {
        return fail;
    }
    uint info = r.ids.y;
    uint seed = r.ids.x;
    uint k = info & kPtInfoRcMask;
    uint n = (info >> kPtInfoLeafShift) & 0xFu;
    bool leafNee = (info & kPtInfoLeafNee) != 0u;
    bool rcLeaf = (info & kPtInfoRcLeaf) != 0u;
    bool rcSky = (info & kPtInfoRcSky) != 0u;
    bool rcNextNee = (info & kPtInfoRcNextNee) != 0u;
    float cached = asfloat(r.rc.z);
    if (n < 2u || n > kPtMaxLightVertex || (k == 0u && leafNee) || (k != 0u && (k < 2u || k > n))) {
        return fail;
    }

    PtVertex cur = y1;
    float3 beta = float3(1.0);
    bool inMedium = false;
    float3 sigmaA = float3(0.0);
    bool curEdgeOk = false;
    float3 prevP = float3(0.0);
    float3 prevNg = float3(0.0);

    // Random replay: reaches y_{last}, last = k - 1 (reconnection) or n - 1 (full replay)
    uint last = (k == 0u) ? (n - 1u) : (k - 1u);
    for (uint i = 1u; i <= last; ++i) {
        bool neeHere = (p.lightCount > 0u) && !inMedium;
        bool finalStep = (k == 0u) && (i == last);
        if (!finalStep && i == last) {
            break; // y_{k-1} reached
        }
        RngState br = RngState(ptStreamSeed(seed, i, kPtStreamBsdf));
        float2 u2 = br.nextFloat2();
        float u1 = br.nextFloat();
        BsdfSample smp = cur.bsdf.sampleWithSide(cur.V, cur.N, cur.T, cur.B, u2, u1, cur.frontFace);
        if (!(smp.pdf > 0.0) || all(smp.weight <= float3(0.0))) {
            return fail;
        }
        // Invertibility: the shifted path must not reconnect earlier than the base path
        if (i >= 2u && curEdgeOk && !smp.isDelta &&
            ptReverseQualifies(cur, smp.wi, prevP, prevNg, thr)) {
            return fail;
        }
        beta *= smp.weight;
        bool mediumAtCur = inMedium;
        if (smp.isTransmission) {
            inMedium = cur.frontFace;
            sigmaA = inMedium ? computeBeerLambertSigmaA(cur.bsdf.mat) : float3(0.0);
        }
        float3 origin = offsetRayOrigin(cur.P, cur.Ng, smp.wi);
        RtSurfaceHit h = traceClosestHit(p.tlasIndex, origin, smp.wi, 1e-4 * kUnitsPerMetre,
                                         1e5 * kUnitsPerMetre, p.rtMeshes, p.rtInstances,
                                         p.materials);
        if (inMedium && h.hit) {
            beta *= exp(-sigmaA * h.t);
        }
        float g;
        bool edgeOk = ptEdgeQualifies(cur.roughness, smp.isDelta, mediumAtCur, inMedium, smp.pdf,
                                      cur.P, h.hit ? h.posCamRel : float3(0.0),
                                      h.hit ? h.geomNormal : float3(0.0), !h.hit, thr, g);
        if (finalStep) {
            // Full replay: the BSDF light vertex y_n must not be a reconnection either
            if (edgeOk) {
                return fail;
            }
            float3 emission = float3(0.0);
            if (h.hit) {
                emission = ptHitVertex(h, -smp.wi, p.materials).bsdf.emission();
            }
            float3 Le = ptBsdfLightRadiance(p, sky, h.hit, h.hit ? h.t : 1e30, emission, origin,
                                            smp.wi, inMedium, smp.isDelta || !neeHere);
            PtShift s;
            s.fJ = beta * Le;
            s.J = 1.0;
            if (!(luminanceRec709(s.fJ) > 0.0) || !ptFinite(s.fJ)) {
                return fail;
            }
            return s;
        }
        if (!h.hit) {
            return fail;
        }
        prevP = cur.P;
        prevNg = cur.Ng;
        curEdgeOk = edgeOk;
        cur = ptHitVertex(h, -smp.wi, p.materials);
    }
    if (k == 0u) {
        return fail;
    }

    // ---- Reconnection y_{k-1} -> x_k ----
    if (inMedium) {
        return fail;
    }
    float3 wi;
    float dist;
    float3 LiG = float3(0.0);
    GpuLight light = p.lights[0];
    PtVertex vK = cur;
    bool nee = rcLeaf && leafNee;
    if (nee) {
        uint li = r.ids.z;
        if (li >= p.lightCount) {
            return fail;
        }
        light = p.lights[li];
        if (!evaluateLightAtSamplePoint(light, cur.P, r.rcRadiance.xyz, wi, dist, LiG)) {
            return fail;
        }
    } else if (rcSky) {
        wi = ptDecodeOct(r.rc.y);
        dist = 1e5 * kUnitsPerMetre;
    } else {
        uint instIdx = r.ids.z;
        if (instIdx >= p.rtInstanceCount) {
            return fail;
        }
        GpuRtInstanceData inst = p.rtInstances[instIdx];
        GpuRtMeshData mesh = p.rtMeshes[inst.rtMeshIndex];
        if (r.ids.w >= mesh.triangleCount) {
            return fail;
        }
        float2 b2 = float2(asfloat(r.rc.x), r.rcRadiance.w);
        float3 posK = rtTrianglePointCamRel(inst, mesh, r.ids.w, b2);
        float3 toK = posK - cur.P;
        float d2 = dot(toK, toK);
        if (!(d2 > 1e-8)) {
            return fail;
        }
        dist = sqrt(d2);
        wi = toK / dist;
        RtSurfaceHit hK = buildRtSurfaceHitTriangle(inst, mesh, instIdx, r.ids.w, b2, dist, wi);
        if (hK.frontFace != ((info & kPtInfoRcFront) != 0u)) {
            return fail;
        }
        vK = ptHitVertex(hK, -wi, p.materials);
    }
    // The reconnection edge must stay outside any medium
    if (dot(wi, cur.Ng) < 0.0 && cur.frontFace) {
        return fail;
    }
    // Invertibility: (y_{k-2}, y_{k-1}) must not qualify with the reconnection direction
    if (k - 1u >= 2u && curEdgeOk && ptReverseQualifies(cur, wi, prevP, prevNg, thr)) {
        return fail;
    }
    BsdfEval e = cur.bsdf.evalWithSide(cur.V, wi, cur.N, cur.T, cur.B, cur.frontFace);
    float cosY = abs(dot(cur.N, wi));
    if (all(e.f <= float3(0.0)) || !(e.pdf > 0.0) || cosY <= 1e-6) {
        return fail;
    }
    // The pair (y_{k-1}, x_k) must qualify too (except the forced light reconnection)
    float gY = 1.0;
    if (!nee) {
        float g;
        if (!ptEdgeQualifies(cur.roughness, false, false, false, e.pdf, cur.P,
                             rcSky ? float3(0.0) : vK.P, rcSky ? float3(0.0) : vK.Ng, rcSky, thr, g)) {
            return fail;
        }
        if (!rcSky) {
            gY = g;
        }
        if (!rcLeaf && !ptReverseQualifies(vK, ptDecodeOct(r.rc.y), cur.P, cur.Ng, thr)) {
            return fail;
        }
    }
    // Visibility of the reconnection segment. A surface endpoint is offset like the origin (to
    // the side the segment arrives from): aiming at x_k itself from the offset origin crosses
    // x_k's own plane before it at grazing arrival, which failed shifts that the base path (a
    // closest hit) had taken, i.e. a non-invertible shift and biased MIS weights.
    float3 so = offsetRayOrigin(cur.P, cur.Ng, wi);
    float3 shadowDir = wi;
    float maxDist;
    if (nee) {
        maxDist = (dist >= kLightInfiniteDistance) ? kLightInfiniteDistance : dist * (1.0 - 1e-4);
    } else if (rcSky) {
        maxDist = 1e5 * kUnitsPerMetre;
    } else {
        float3 seg = offsetRayOrigin(vK.P, vK.Ng, -wi) - so;
        maxDist = length(seg);
        shadowDir = seg / max(maxDist, 1e-12);
        if (dot(shadowDir, wi) <= 0.0) {
            return fail; // endpoints closer than the offsets
        }
    }
    if (maxDist > 0.0 && traceShadowRay(p.tlasIndex, so, shadowDir, 1e-4 * kUnitsPerMetre, maxDist,
                                        p.rtMeshes, p.rtInstances, p.materials)) {
        return fail;
    }

    PtShift s;
    float3 fy = beta * e.f * cosY;
    float jNum;
    if (nee) {
        s.fJ = fy * LiG;
        jNum = ptLightPmf(p, cur.P, r.ids.z) * ptLightPdfArea(light, cur.P, r.rcRadiance.xyz);
    } else if (rcSky || rcLeaf) {
        s.fJ = fy * gY * r.rcRadiance.rgb;
        jNum = e.pdf * gY;
    } else {
        float3 wK = ptDecodeOct(r.rc.y);
        BsdfEval eK = vK.bsdf.evalWithSide(vK.V, wK, vK.N, vK.T, vK.B, vK.frontFace);
        float cosK = abs(dot(vK.N, wK));
        s.fJ = fy * gY * eK.f * cosK * r.rcRadiance.rgb;
        jNum = e.pdf * gY * (rcNextNee ? 1.0 : eK.pdf);
    }
    if (!(cached > 0.0)) {
        return fail;
    }
    s.fJ /= cached;
    s.J = jNum / cached;
    if (!(s.J > 0.0) || isinf(s.J) || !ptFinite(s.fJ) || !(luminanceRec709(s.fJ) > 0.0)) {
        return fail;
    }
    return s;
}

// Reservoir of path r once shifted into another domain (the new pixel's view of the same path).
GpuPtReservoir ptShiftedReservoir(GpuPtReservoir r, PtShift s, float W, float confidence) {
    GpuPtReservoir o = r;
    o.fAndW = float4(s.fJ / s.J, W);
    if ((r.ids.y & kPtInfoRcMask) != 0u) {
        o.rc.z = asuint(asfloat(r.rc.z) * s.J); // cached pdf product of the new base path
    }
    o.rc.w = asuint(confidence);
    return o;
}

// A path whose reconnection vertex is a sampled light, given to the light of another list that
// `link` names. No such light: the path carries nothing there (an estimate of zero). The density
// kept in rc.z is per area of the light, whose area may have changed.
GpuPtReservoir ptFollowLight(GpuPtReservoir r, LightLink link, GpuLight* from, GpuLight* to) {
    if (!link.exists) {
        return ptEmptyReservoir(ptConfidence(r));
    }
    if (link.changed) {
        float stretch;
        r.rcRadiance.xyz = moveLightSample(from[r.ids.z], to[link.index], r.rcRadiance.xyz, stretch);
        r.rc.z = asuint(asfloat(r.rc.z) / stretch);
    }
    r.ids.z = link.index;
    return r;
}

// History reservoirs are stored in the previous frame's camera-relative space: only a sampled
// light position needs converting (surface vertices are rebuilt from the current geometry).
GpuPtReservoir ptToCurrentFrame(RestirPtParams p, GpuPtReservoir r, float3 cameraDelta) {
    uint info = r.ids.y;
    if ((info & kPtInfoRcLeaf) == 0u || (info & kPtInfoLeafNee) == 0u) {
        return r;
    }
    if (p.lightHistory != nullptr) {
        GpuLightHistory h = p.lightHistory[0];
        if (r.ids.z < h.previousCount &&
            lightType(h.previousLights[r.ids.z]) != kLightDirectional) {
            r.rcRadiance.xyz += cameraDelta;
        }
        return ptFollowLight(r, currentLight(h, r.ids.z), h.previousLights, p.lights);
    }
    if (r.ids.z < p.lightCount && lightType(p.lights[r.ids.z]) != kLightDirectional) {
        r.rcRadiance.xyz += cameraDelta;
    }
    return r;
}

bool ptValidVertex(GpuPtPrimaryVertex v) {
    return asuint(v.posAndMat.w) != kPtNoMaterial;
}

float2 ptUnpackMotion(GpuPtPrimaryVertex v) {
    uint m = asuint(v.uvMvFlags.z);
    return float2(f16tof32(m & 0xFFFFu), f16tof32(m >> 16u));
}

// Temporal correspondence: same plane and orientation (previous vertex moved to this frame).
bool ptTemporalCompatible(GpuPtPrimaryVertex prev, float3 cameraDelta, PtVertex cur) {
    if (!ptValidVertex(prev)) {
        return false;
    }
    float3 prevP = prev.posAndMat.xyz + cameraDelta;
    float3 prevNg = ptDecodeOct(prev.frame.w);
    float depth = max(length(cur.P), 0.1 * kUnitsPerMetre);
    return dot(prevNg, cur.Ng) > 0.9 && abs(dot(cur.Ng, prevP - cur.P)) < 0.02 * depth;
}

int ptPixelIndex(RestirPtParams p, float2 uv) {
    int2 px = int2(floor(uv * float2(float(p.width), float(p.height))));
    if (px.x < 0 || px.y < 0 || px.x >= int(p.width) || px.y >= int(p.height)) {
        return -1;
    }
    return px.y * int(p.width) + px.x;
}

// Pairing texture partner of pixel px (self-inverse: the partner's partner is px).
int2 ptPairPartner(RestirPtParams p, int2 px, uint t) {
    uint4 d = p.pairingTex[t];
    int size = int(d.x);
    int2 u = (px + int2(int(d.w & 0xFFFFu), int(d.w >> 16u))) % size;
    if ((d.z & 1u) != 0u) {
        u.x = size - 1 - u.x;
    }
    if ((d.z & 2u) != 0u) {
        u.y = size - 1 - u.y;
    }
    if ((d.z & 4u) != 0u) {
        u = u.yx;
    }
    uint texel = p.pairing[d.y + uint(u.y * size + u.x)];
    int2 o = int2(int(texel << 24u) >> 24, int(texel << 16u) >> 24);
    if ((d.z & 4u) != 0u) {
        o = o.yx;
    }
    if ((d.z & 2u) != 0u) {
        o.y = -o.y;
    }
    if ((d.z & 1u) != 0u) {
        o.x = -o.x;
    }
    return px + o;
}

// ---------------------------------------------------------------------------------------------
// Pass 1: initial path tree + temporal reuse
// ---------------------------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirPtInitialTemporal(uint3 tid : SV_DispatchThreadID) {
    RestirPtParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }
    uint pixelIdx = tid.y * p.width + tid.x;
    GpuPtPrimaryVertex pv = p.curVertices[pixelIdx];
    if (!ptValidVertex(pv)) {
        p.temporal[pixelIdx] = ptEmptyReservoir(0.0);
        return;
    }
    GpuCameraData cam = p.camera[0];
    GpuSkyParams sky = p.sky[0];
    float thr;
    PtVertex v1 = ptPrimaryVertex(pv, float3(0.0), p.materials, thr);
    uint seed = max(pcgHash(pixelIdx * 0x27D4EB2Du ^ pcgHash(p.frameIndex + 0x165667B1u)), 1u);
    GpuPtReservoir canonical = ptSampleInitial(p, sky, v1, thr, seed);
    GpuPtReservoir outR = canonical;

    if ((p.flags & kPtFlagTemporal) != 0u && (p.flags & kPtFlagHistoryValid) != 0u) {
        float3 delta = cam.cameraDeltaAndNear.xyz;
        float2 curUv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
        int prevIdx = ptPixelIndex(p, curUv + ptUnpackMotion(pv));
        bool found = prevIdx >= 0 && ptTemporalCompatible(p.prevVertices[prevIdx], delta, v1);
        if (!found && prevIdx >= 0 && ptValidVertex(p.prevVertices[prevIdx])) {
            // Dual motion vector (Zeng et al. 2021, Section 6.4): the disoccluded surface is
            // assumed to move like its occluder, whose previous-frame motion is read there.
            int dualIdx = ptPixelIndex(p, curUv + ptUnpackMotion(p.prevVertices[prevIdx]));
            if (dualIdx >= 0 && ptTemporalCompatible(p.prevVertices[dualIdx], delta, v1)) {
                prevIdx = dualIdx;
                found = true;
            }
        }
        if (found) {
            GpuPtReservoir prevR = ptToCurrentFrame(p, p.history[prevIdx], delta);
            float cPrev = ptConfidence(prevR);
            // Only the confidence gates the reuse: a history without a path is an estimate of zero
            // made of cPrev samples. Its shift fails (wP = 0) but the canonical path still gets
            // its pairwise MIS weight against it; keeping W unchanged instead would never let W
            // decrease where the paths are often empty (disocclusions, sparse lighting).
            if (cPrev > 0.0) {
                float dup = ((p.flags & kPtFlagDuplicationCap) != 0u) ? p.duplicationScores[prevIdx]
                                                                      : 0.0;
                float cap = lerp(kPtTemporalMCap, kPtMinTemporalMCap,
                                 pow(saturate(dup), kPtDuplicationBeta));
                cPrev = min(cPrev, cap);
                // The path of this frame as the previous one would have seen it, with ITS lights
                RestirPtParams pPrev = p;
                GpuPtReservoir canonicalThen = canonical;
                if (p.lightHistory != nullptr) {
                    GpuLightHistory h = p.lightHistory[0];
                    LightChange change = measureLightChange(h, p.lights, p.lightCount, v1.P);
                    cPrev = min(cPrev, change.bounceCap());
                    if ((canonical.ids.y & kPtInfoRcLeaf) != 0u &&
                        (canonical.ids.y & kPtInfoLeafNee) != 0u) {
                        canonicalThen = ptFollowLight(canonical, previousLight(h, canonical.ids.z),
                                                      p.lights, h.previousLights);
                    }
                    pPrev.lights = h.previousLights;
                    pPrev.lightCount = h.previousCount;
                }
                float cCur = 1.0;
                float prevThr;
                PtVertex vPrev =
                    ptPrimaryVertex(p.prevVertices[prevIdx], delta, p.materials, prevThr);
                PtShift toCur = ptShift(p, sky, prevR, v1, thr);
                PtShift toPrev = ptShift(pPrev, sky, canonicalThen, vPrev, prevThr);
                // Pairwise MIS between the canonical path and the temporal one (GRIS)
                float pCan = luminanceRec709(canonical.fAndW.rgb);
                float pp = ptHasPath(prevR) ? luminanceRec709(prevR.fAndW.rgb) : 0.0;
                float aP = luminanceRec709(toCur.fJ);  // p_hat_cur(T(X_prev)) |J|
                float bC = luminanceRec709(toPrev.fJ); // p_hat_prev(T(X_cur)) |J|
                float mP = (cPrev * pp + cCur * aP > 0.0) ? cPrev * pp / (cPrev * pp + cCur * aP) : 0.0;
                float mC = (cCur * pCan + cPrev * bC > 0.0) ? cCur * pCan / (cCur * pCan + cPrev * bC)
                                                            : 0.0;
                float wC = mC * pCan * canonical.fAndW.a;
                float wP = mP * aP * prevR.fAndW.a;
                float wSum = wC + wP;
                RngState rng = RngState(ptStreamSeed(seed, 1u, kPtStreamResample));
                float conf = cCur + cPrev;
                if (wSum > 0.0 && !isinf(wSum)) {
                    if (rng.nextFloat() * wSum < wP && toCur.J > 0.0) {
                        float pHat = aP / toCur.J;
                        outR = ptShiftedReservoir(prevR, toCur, wSum / pHat, conf);
                    } else {
                        outR = canonical;
                        outR.fAndW.a = wSum / pCan;
                        outR.rc.w = asuint(conf);
                    }
                } else {
                    outR = ptEmptyReservoir(conf);
                }
            }
        }
    }
    p.temporal[pixelIdx] = outR;
}

// ---------------------------------------------------------------------------------------------
// Pass 2: paired spatial reuse pre-pass (shift the pixel's path to each partner)
// ---------------------------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirPtSpatialShift(uint3 tid : SV_DispatchThreadID) {
    RestirPtParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }
    uint pixelIdx = tid.y * p.width + tid.x;
    GpuPtReservoir r = p.temporal[pixelIdx];
    bool has = ptHasPath(r);
    GpuSkyParams sky = p.sky[0];
    for (uint t = 0u; t < kPtPairingTextures; ++t) {
        float4 outS = float4(0.0);
        int2 q = ptPairPartner(p, int2(tid.xy), t);
        if (has && q.x >= 0 && q.y >= 0 && q.x < int(p.width) && q.y < int(p.height)) {
            GpuPtPrimaryVertex qv = p.curVertices[uint(q.y) * p.width + uint(q.x)];
            if (ptValidVertex(qv)) {
                float thrQ;
                PtVertex vq = ptPrimaryVertex(qv, float3(0.0), p.materials, thrQ);
                PtShift s = ptShift(p, sky, r, vq, thrQ);
                outS = float4(s.fJ, s.J);
            }
        }
        p.shifted[pixelIdx * kPtPairingTextures + t] = outS;
    }
}

// ---------------------------------------------------------------------------------------------
// Pass 3: paired spatial resampling + vector-weighted shading + history store
// ---------------------------------------------------------------------------------------------

// Analytic area lights seen directly by the camera ray of the pixel (in front of x1, or of the
// sky): the camera is a delta vertex, so these are only reachable here (no NEE strategy).
float3 ptCameraLightRadiance(RestirPtParams p, GpuCameraData cam, uint2 px, GpuPtPrimaryVertex pv) {
    float3 dir;
    float tMax;
    if (ptValidVertex(pv)) {
        float d = length(pv.posAndMat.xyz);
        dir = pv.posAndMat.xyz / max(d, 1e-6);
        tMax = d;
    } else {
        float2 uv = (float2(px) + 0.5) * cam.viewportAndInv.zw;
        dir = normalize(reconstructCameraRelativePos(uv, 0.0001, cam));
        tMax = 1e30;
    }
    float3 Le = float3(0.0);
    for (uint li = 0u; li < p.lightCount; ++li) {
        GpuLight l = p.lights[li];
        if (!lightIsArea(l)) {
            continue;
        }
        float tl;
        float3 L;
        float pdfL;
        if (intersectAreaLight(l, float3(0.0), dir, tMax, tl, L, pdfL)) {
            Le += L;
        }
    }
    return Le;
}
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirPtSpatialResample(uint3 tid : SV_DispatchThreadID) {
    RestirPtParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }
    uint pixelIdx = tid.y * p.width + tid.x;
    GpuPrimarySurface surf = p.surfaces[pixelIdx];
    RWTexture2D<float4> outHdr = gStorageTextures[NonUniformResourceIndex(p.outHdrStorageIndex)];
    GpuPtPrimaryVertex pv = p.curVertices[pixelIdx];
    if (!ptValidVertex(pv)) {
        p.history[pixelIdx] = ptEmptyReservoir(0.0);
        p.sampleHashes[pixelIdx] = 0u;
        float3 skyAndLights = surf.emissionAndMeta.rgb + ptCameraLightRadiance(p, p.camera[0], tid.xy, pv);
        outHdr[tid.xy] = float4(max(skyAndLights, float3(0.0)), 1.0);
        return;
    }

    GpuPtReservoir c = p.temporal[pixelIdx];
    float cC = max(ptConfidence(c), 1.0);
    bool cHas = ptHasPath(c);
    float pC = cHas ? luminanceRec709(c.fAndW.rgb) : 0.0;
    float3 colour = float3(0.0);
    GpuPtReservoir outR = c;

    uint nbIdx[kPtPairingTextures] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
    uint k = 0u;
    if ((p.flags & kPtFlagSpatial) != 0u) {
        for (uint t = 0u; t < kPtPairingTextures; ++t) {
            int2 q = ptPairPartner(p, int2(tid.xy), t);
            if (q.x >= 0 && q.y >= 0 && q.x < int(p.width) && q.y < int(p.height)) {
                uint qi = uint(q.y) * p.width + uint(q.x);
                if (ptValidVertex(p.curVertices[qi])) {
                    nbIdx[t] = qi;
                    ++k;
                }
            }
        }
    }

    if (k == 0u) {
        colour = cHas ? c.fAndW.rgb * c.fAndW.a : float3(0.0);
    } else {
        float M = cC;
        for (uint t = 0u; t < kPtPairingTextures; ++t) {
            if (nbIdx[t] != 0xFFFFFFFFu) {
                M += max(ptConfidence(p.temporal[nbIdx[t]]), 0.0);
            }
        }
        float cK = cC / float(k);
        RngState rng = RngState(ptStreamSeed(c.ids.x ^ pixelIdx, 2u, kPtStreamResample) ^ p.frameIndex);
        float wSum = 0.0;
        float mC = 0.0;
        uint sel = 0xFFFFFFFFu; // texture index of the selected neighbour, else canonical
        float selPHat = 0.0;
        PtShift selShift = ptFailedShift();
        for (uint t = 0u; t < kPtPairingTextures; ++t) {
            uint qi = nbIdx[t];
            if (qi == 0xFFFFFFFFu) {
                continue;
            }
            GpuPtReservoir nb = p.temporal[qi];
            float cI = max(ptConfidence(nb), 0.0);
            float4 sI = p.shifted[qi * kPtPairingTextures + t];       // X_i -> this pixel
            float4 sC = p.shifted[pixelIdx * kPtPairingTextures + t]; // X_c -> pixel i
            float a = luminanceRec709(sI.rgb);
            float b = luminanceRec709(sC.rgb);
            float pI = ptHasPath(nb) ? luminanceRec709(nb.fAndW.rgb) : 0.0;
            float piW = (cI + cK) / M;
            float dI = cI * pI + cK * a;
            float mI = (dI > 0.0) ? piW * cI * pI / dI : 0.0;
            float dC = cK * pC + cI * b;
            mC += (dC > 0.0) ? piW * cK * pC / dC : 0.0;
            if (ptHasPath(nb) && sI.a > 0.0) {
                float wI = mI * a * nb.fAndW.a;
                colour += mI * nb.fAndW.a * sI.rgb;
                if (wI > 0.0 && !isinf(wI)) {
                    wSum += wI;
                    if (rng.nextFloat() * wSum <= wI) {
                        sel = t;
                        selPHat = a / sI.a;
                        selShift.fJ = sI.rgb;
                        selShift.J = sI.a;
                    }
                }
            }
        }
        if (cHas) {
            float wC = mC * pC * c.fAndW.a;
            colour += mC * c.fAndW.a * c.fAndW.rgb;
            if (wC > 0.0 && !isinf(wC)) {
                wSum += wC;
                if (rng.nextFloat() * wSum <= wC) {
                    sel = 0xFFFFFFFFu;
                    selPHat = pC;
                }
            }
        }
        if (wSum > 0.0 && selPHat > 0.0) {
            if (sel != 0xFFFFFFFFu) {
                outR = ptShiftedReservoir(p.temporal[nbIdx[sel]], selShift, wSum / selPHat, M);
            } else {
                outR = c;
                outR.fAndW.a = wSum / selPHat;
                outR.rc.w = asuint(M);
            }
        } else {
            outR = ptEmptyReservoir(M);
        }
    }

    p.history[pixelIdx] = outR;
    p.sampleHashes[pixelIdx] = ptHasPath(outR) ? max(outR.ids.x, 1u) : 0u;

    // Real-time firefly guard on the path-traced estimate only (directly visible emission and
    // lights keep their full radiance)
    if (!ptFinite(colour)) {
        colour = float3(0.0);
    }
    float3 total = surf.emissionAndMeta.rgb + ptCameraLightRadiance(p, p.camera[0], tid.xy, pv) +
                   min(max(colour, float3(0.0)), float3(p.fireflyClamp));
    outHdr[tid.xy] = float4(max(total, float3(0.0)), 1.0);
}
