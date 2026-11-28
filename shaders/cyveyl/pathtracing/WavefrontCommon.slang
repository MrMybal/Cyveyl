module WavefrontCommon;

import cyveyl.common.Sampling;

// Shared light structure (matches cyveyl::scene::GpuLight, 64 bytes)
public struct GpuRtLight {
    public float4 posOrDirAndType;
    public float4 colorAndIntensity;
    public float4 radiusAndRange;
    public uint flags;
    public uint pad0;
    public uint pad1;
    public uint pad2;
};

// Primary surface G-buffer record stored per pixel for ReSTIR DI/GI & Wavefront shading (64 bytes)
public struct GpuPrimarySurface {
    public float4 posAndDepth;     // xyz = camera-relative pos, w = linear depth (<=0 means sky)
    public float4 normalAndMatId;  // xyz = shading normal, w = asfloat(materialIndex)
    public float4 albedoAndRough;  // rgb = base albedo, w = roughness
    public float4 emissionAndMeta; // rgb = direct emission, w = metallic
};

// Wavefront ray queue element for compacted / material-sorted bounce tracing (64 bytes)
public struct GpuRayQueueItem {
    public float4 originAndTMin;   // xyz = ray origin, w = tMin
    public float4 dirAndPixel;     // xyz = ray dir, w = asfloat(pixelIndex)
    public float4 throughputAndKey; // rgb = path throughput, w = asfloat(materialSortBucket)
    public float4 metaAndRng;      // x = prevPdf, y = roughness, z = metallic, w = asfloat(rngSeed)
};

// ReSTIR DI Reservoir (32 bytes, 16-byte aligned)
public struct GpuReservoirDi {
    public uint lightIndex;
    public float weightSum;
    public float W;
    public uint M;
    public float4 samplePosAndPdf; // xyz = sample direction/pos, w = targetPdf (p_hat)
};

// ReSTIR GI Reservoir (48 bytes, 16-byte aligned)
public struct GpuReservoirGi {
    public float4 samplePosAndM;       // xyz = secondary hit camRel pos, w = float(M)
    public float4 sampleNormalAndW;    // xyz = secondary hit normal, w = unbiased weight W
    public float4 sampleRadianceAndSum; // rgb = incoming radiance from bounce, w = weightSum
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
    r.sampleNormalAndW = float4(0.0, 1.0, 0.0, 0.0);
    r.sampleRadianceAndSum = float4(0.0, 0.0, 0.0, 0.0);
    return r;
}

public bool updateReservoirGi(inout GpuReservoirGi r, float3 samplePos, float3 sampleNormal,
                              float3 sampleRad, float weight, float addM, float randVal) {
    r.sampleRadianceAndSum.w += weight;
    r.samplePosAndM.w += addM;
    if (r.sampleRadianceAndSum.w > 0.0 && randVal * r.sampleRadianceAndSum.w <= weight) {
        r.samplePosAndM.xyz = samplePos;
        r.sampleNormalAndW.xyz = sampleNormal;
        r.sampleRadianceAndSum.rgb = sampleRad;
        return true;
    }
    return false;
}

// Compute a 32-bucket material coherence key (for Wavefront sorting / SER coherence hint)
public uint computeMaterialSortBucket(uint materialIndex, float roughness, float metallic) {
    uint roughBin = min(uint(clamp(roughness, 0.0, 0.999) * 4.0), 3u);
    uint metalBit = (metallic > 0.5) ? 1u : 0u;
    uint matBits = materialIndex & 3u;
    return ((matBits << 3u) | (roughBin << 1u) | metalBit) & 31u;
}
