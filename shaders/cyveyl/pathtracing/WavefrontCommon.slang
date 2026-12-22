module WavefrontCommon;

import cyveyl.common.Sampling;
import cyveyl.common.Lights;

// Light records: cyveyl.common.Lights.GpuLight (the single definition, 64 bytes).

// Primary surface G-buffer record stored per pixel for ReSTIR DI/GI & Wavefront shading (64 bytes)
public struct GpuPrimarySurface {
    public float4 posAndDepth;     // xyz = camera-relative pos, w = linear depth (<=0 means sky)
    public float4 normalAndMatId;  // xyz = shading normal (facing the camera), w = asfloat(materialIndex)
    public float4 albedoAndRough;  // rgb = base albedo, w = roughness, NEGATIVE when the camera sees
                                   //       the back (winding) side of the surface (frontFace=false)
    public float4 emissionAndMeta; // rgb = direct emission, w = metallic
};

// ReSTIR PT primary vertex x1 (48 bytes), written by csWavefrontPrimary when ReSTIR PT runs.
// Initial sampling AND every shift into this pixel rebuild x1 from this record (same quantized
// frame, same material resolve), so the pixel's path space is identical in every pass. The
// previous frame's copy (ping-pong) is the temporal domain.
public struct GpuPtPrimaryVertex {
    public float4 posAndMat;  // xyz = camera-relative position, w = asfloat(materialIndex)
                              //       (0xFFFFFFFF = sky: no primary vertex)
    public uint4 frame;       // x/y/z = shading N / T / B BEFORE normal mapping, flipped to face the
                              // camera; w = geometric normal facing the camera (ptEncodeOct each)
    public float4 uvMvFlags;  // xy = uv, z = asfloat(f16x2 motion vector, prevUv - curUv),
                              // w = asfloat(flags: bit0 = frontFace)
};

public static const uint kPtNoMaterial = 0xFFFFFFFFu;

// Octahedral unit-vector encoding on 2 x 16 bits.
public uint ptEncodeOct(float3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (!(l1 > 0.0)) {
        return 0x7FFF7FFFu; // +Z
    }
    n /= l1;
    float2 o = n.xy;
    if (n.z < 0.0) {
        float2 s = float2(o.x >= 0.0 ? 1.0 : -1.0, o.y >= 0.0 ? 1.0 : -1.0);
        o = (1.0 - abs(n.yx)) * s;
    }
    uint2 q = uint2(round(saturate(o * 0.5 + 0.5) * 65535.0));
    return q.x | (q.y << 16u);
}

public float3 ptDecodeOct(uint packed) {
    float2 o = float2(float(packed & 0xFFFFu), float(packed >> 16u)) * (2.0 / 65535.0) - 1.0;
    float3 n = float3(o, 1.0 - abs(o.x) - abs(o.y));
    float t = saturate(-n.z);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    return normalize(n);
}

public float primarySurfaceRoughness(GpuPrimarySurface s) {
    return abs(s.albedoAndRough.w);
}

public bool primarySurfaceFrontFace(GpuPrimarySurface s) {
    return s.albedoAndRough.w >= 0.0;
}

// Wavefront ray queue element for compacted / material-sorted bounce tracing (64 bytes)
public struct GpuRayQueueItem {
    public float4 originAndTMin;    // xyz = ray origin, w = tMin (< 0: the ray starts inside a medium)
    public float4 dirAndPixel;      // xyz = ray dir (0 = "null" item: only resets the pixel's GI
                                    //       reservoir), w = asfloat(pixelIndex)
    public float4 throughputAndKey; // rgb = f*|cos|/pdf of the primary BSDF sample, w = asfloat(bucket)
    public float4 metaAndRng;       // x = primary BSDF pdf (solid angle; discrete prob. when delta),
                                    // y = asfloat(kRayFlag*), z = asfloat(primary materialIndex),
                                    // w = asfloat(rngSeed)
};

public static const uint kRayFlagDelta = 1u;     // primary sample came from a Dirac lobe
public static const uint kRayFlagInMedium = 2u;  // ray travels inside the primary object's medium
public static const uint kRayFlagNull = 4u;      // no ray: write an empty reservoir for the pixel

// ReSTIR DI Reservoir (32 bytes, 16-byte aligned)
public struct GpuReservoirDi {
    public uint lightIndex;
    public float weightSum;
    public float W;
    public uint M;
    public float4 samplePosAndPdf; // xyz = sampled point on the light (cam-rel) or direction
                                   //       (directional), w = target pdf p_hat at the owner pixel
};

// ReSTIR GI Reservoir (48 bytes, 16-byte aligned). Encoding:
//   samplePosAndM.xyz        : secondary hit point (cam-rel) or DIRECTION for sky samples
//   samplePosAndM.w          : M (0 = empty reservoir)
//   sampleNormalAndW.xyz     : secondary hit normal (facing the visible point); (0,0,0) = sky
//   sampleNormalAndW.w       : unbiased contribution weight W (initial sample: 1 / p_source);
//                              W < 0 marks a NON-reusable delta sample (smooth mirror/glass):
//                              sampleRadianceAndSum.rgb is then the final indirect contribution
//   sampleRadianceAndSum.rgb : outgoing radiance Lo at the sample toward the visible point
//   sampleRadianceAndSum.w   : running weight sum during resampling; in the history, target value
//                              of the sample at the pixel that stored it
public struct GpuReservoirGi {
    public float4 samplePosAndM;
    public float4 sampleNormalAndW;
    public float4 sampleRadianceAndSum;
};

public float luminanceRec709(float3 c) {
    return max(0.0, dot(c, float3(0.2126, 0.7152, 0.0722)));
}

// ---------------------------------------------------------------------------------------------
// Compatibility-guided spatial neighbour selection (Junkins, Lin, Kettunen, Wyman, "Compatibility-
// Guided Neighbor Selection for Spatiotemporal Resampling", HPG 2026, Algorithm 1). Instead of
// fixed offsets filtered by a binary depth/normal test, kSpatialCandidates pixels are drawn in a
// kSpatialRadiusPx disk and up to kMaxSpatialNeighbours of them are resampled, without
// replacement, proportionally to a continuous compatibility score. The score only reads the
// G-buffer (never the samples or their weights), so the choice of neighbours adds no bias.
// Score h = h_p * h_n (Eq. 14-15): h_p = exp(-|x1 - y1| / s), with s = sqrt(Omega d^2 / pi) the
// world radius of the solid angle Omega = 0.05 sr at the current primary hit distance d, and
// h_n = max(n.n', 0)^8. Positions are camera-relative, so |x1| is the camera-to-hit distance.
// csRestirSelectNeighbours (RestirDi.slang) runs it once per pixel for both DI and GI reuse.
// Radius: the paper uses R = 30 px, but its ReSTIR PT shifts evaluate visibility for every
// candidate. Here only the selected sample gets a shadow ray, so distant neighbours bring samples
// that are often occluded at the current pixel; at 1920x1080, R = 30 doubled the relative MSE
// and R = 12 was already worse than R = 8.
// ---------------------------------------------------------------------------------------------
public static const uint kSpatialCandidates = 32u;   // K (the paper's "Fast" setting)
public static const float kSpatialRadiusPx = 8.0;    // R, in pixels (see above)
public static const uint kMaxSpatialNeighbours = 4u; // M

// Shirley-Chiu concentric mapping of [0,1)^2 onto the unit disk.
float2 concentricDisk(float2 u) {
    float2 o = 2.0 * u - 1.0;
    if (o.x == 0.0 && o.y == 0.0) {
        return float2(0.0, 0.0);
    }
    float r;
    float theta;
    if (abs(o.x) > abs(o.y)) {
        r = o.x;
        theta = 0.785398163 * (o.y / o.x);
    } else {
        r = o.y;
        theta = 1.570796327 - 0.785398163 * (o.x / o.y);
    }
    return r * float2(cos(theta), sin(theta));
}

// Selects up to kMaxSpatialNeighbours (= 4) neighbour pixels of `px`; unused slots hold
// kNoNeighbour. Candidates come from the R2 sequence (Roberts 2018) with a random start index, in
// 32-bit fixed point (alpha = 1/g, 1/g^2 with g the plastic number), mapped to the disk. The
// selection is A-ES (Efraimidis 2015): keep the 4 largest keys log(u) / h. It stops early once
// more than 4 candidates score above 0.5. Keys and indices live in vector registers (no dynamic
// array indexing, which would spill to local memory).
public static const uint kNoNeighbour = 0xFFFFFFFFu;

public uint4 selectSpatialNeighbours(GpuPrimarySurface* surfaces, int2 px, uint width,
                                     uint height, inout RngState rng) {
    uint4 sel = uint4(kNoNeighbour);
    uint pixelIdx = uint(px.y) * width + uint(px.x);
    float4 curPos = surfaces[pixelIdx].posAndDepth;
    if (curPos.w <= 0.0) {
        return sel; // sky
    }
    float3 curN = surfaces[pixelIdx].normalAndMatId.xyz;
    float invS = 1.0 / max(length(curPos.xyz) * 0.126156626, 1e-6); // s = sqrt(0.05 / pi) * d
    float4 keys = float4(-1e30);
    uint start = rng.nextUint();
    uint good = 0u;
    for (uint k = 0u; k < kSpatialCandidates; ++k) {
        uint n = start + k;
        float2 u = float2(float((n * 3242174889u) >> 8u), float((n * 2447445414u) >> 8u)) *
                   (1.0 / 16777216.0);
        int2 nbPx = px + int2(round(concentricDisk(u) * kSpatialRadiusPx));
        if (all(nbPx == px) || nbPx.x < 0 || nbPx.y < 0 || nbPx.x >= int(width) ||
            nbPx.y >= int(height)) {
            continue;
        }
        uint nbIdx = uint(nbPx.y) * width + uint(nbPx.x);
        float4 nbPos = surfaces[nbIdx].posAndDepth;
        if (nbPos.w <= 0.0) {
            continue; // sky
        }
        // h = h_p * h_n (Eq. 14-15)
        float c = max(dot(curN, surfaces[nbIdx].normalAndMatId.xyz), 0.0);
        float c2 = c * c;
        float c4 = c2 * c2;
        float h = exp(-length(curPos.xyz - nbPos.xyz) * invS) * (c4 * c4);
        if (h <= 0.0) {
            continue;
        }
        // Replace the smallest kept key when this candidate's key is larger.
        float key = log(1.0 - rng.nextFloat()) / h;
        float m = min(min(keys.x, keys.y), min(keys.z, keys.w));
        if (key > m) {
            if (keys.x == m) {
                keys.x = key;
                sel.x = nbIdx;
            } else if (keys.y == m) {
                keys.y = key;
                sel.y = nbIdx;
            } else if (keys.z == m) {
                keys.z = key;
                sel.z = nbIdx;
            } else {
                keys.w = key;
                sel.w = nbIdx;
            }
        }
        if (h > 0.5) {
            ++good;
            if (good > kMaxSpatialNeighbours) {
                break;
            }
        }
    }
    return sel;
}

public GpuReservoirDi emptyReservoirDi() {
    GpuReservoirDi r;
    r.lightIndex = 0xFFFFFFFFu;
    r.weightSum = 0.0;
    r.W = 0.0;
    r.M = 0u;
    r.samplePosAndPdf = float4(0.0, 0.0, 0.0, 0.0);
    return r;
}

public bool updateReservoirDi(inout GpuReservoirDi r, uint lightIdx, float3 samplePos,
                              float targetPdf, float weight, float randVal) {
    r.weightSum += weight;
    r.M += 1u;
    if (r.weightSum > 0.0 && randVal * r.weightSum <= weight) {
        r.lightIndex = lightIdx;
        r.samplePosAndPdf = float4(samplePos, targetPdf);
        return true;
    }
    return false;
}

public GpuReservoirGi emptyReservoirGi() {
    GpuReservoirGi r;
    r.samplePosAndM = float4(0.0, 0.0, 0.0, 0.0);
    r.sampleNormalAndW = float4(0.0, 0.0, 0.0, 0.0);
    r.sampleRadianceAndSum = float4(0.0, 0.0, 0.0, 0.0);
    return r;
}

public bool updateReservoirGi(inout GpuReservoirGi r, float3 samplePos, float3 sampleNormal,
                              float3 sampleRad, float weight, float addM, float randVal) {
    r.sampleRadianceAndSum.w += weight;
    r.samplePosAndM.w += addM;
    if (weight > 0.0 && r.sampleRadianceAndSum.w > 0.0 && randVal * r.sampleRadianceAndSum.w <= weight) {
        r.samplePosAndM.xyz = samplePos;
        r.sampleNormalAndW.xyz = sampleNormal;
        r.sampleRadianceAndSum.rgb = sampleRad;
        return true;
    }
    return false;
}

// 32-bucket wavefront coherence key (also the SER hint layout):
//   bit 4    : transmission (refraction rays travel through different geometry)
//   bits 3-1 : 3-bit hash of the material id (well spread, unlike materialIndex & 3)
//   bit 0    : glossy (roughness < 0.35 -> coherent ray directions)
// The key is built BEFORE tracing, so hit/miss cannot be part of it; the scatter pass capacity
// is fixed to 32 buckets (csWavefrontBucketPrefix / bucketCounts[32]).
public uint computeMaterialSortBucket(uint materialIndex, float roughness, float metallic,
                                      bool transmission) {
    uint h = (materialIndex * 2654435761u) >> 29u; // 3 bits
    uint glossy = (roughness < 0.35 || metallic > 0.5) ? 1u : 0u;
    return ((transmission ? 1u : 0u) << 4u) | (h << 1u) | glossy;
}
