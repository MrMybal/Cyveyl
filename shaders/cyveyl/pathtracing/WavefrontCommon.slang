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
//   sampleRadianceAndSum.w   : running weight sum during resampling
public struct GpuReservoirGi {
    public float4 samplePosAndM;
    public float4 sampleNormalAndW;
    public float4 sampleRadianceAndSum;
};

public float luminanceRec709(float3 c) {
    return max(0.0, dot(c, float3(0.2126, 0.7152, 0.0722)));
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
