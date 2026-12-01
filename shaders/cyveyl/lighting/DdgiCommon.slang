module DdgiCommon;

import cyveyl.common.Bindless;
import cyveyl.common.Sampling;
import cyveyl.common.Units;

// Matches C++ GpuDdgiVolume (64 bytes, 16-byte aligned)
public struct GpuDdgiVolume {
    public float4 originCamRelAndSpacing; // xyz = grid min corner (cam-rel), w = probe spacing (cm)
    public uint4 gridCountsAndRays;       // x=dimX, y=dimY, z=dimZ, w=raysPerProbe
    public float4 biasAndStrength;        // x=normalBias (cm), y=viewBias (cm), z=giIntensity, w=hysteresis
    public uint irradianceSampledIndex;
    public uint visibilitySampledIndex;
    public uint samplerIndex;
    public uint flags; // bit0=enabled, bit1=historyValid
};

public float2 octEncodeDir(float3 n) {
    float3 v = n / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    float2 enc = v.xy;
    if (v.z < 0.0) {
        float2 s = float2(enc.x >= 0.0 ? 1.0 : -1.0, enc.y >= 0.0 ? 1.0 : -1.0);
        enc = (1.0 - abs(enc.yx)) * s;
    }
    return enc; // [-1, 1]
}

public float3 octDecodeDir(float2 e) {
    float3 v = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        float2 s = float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

// Compute UV inside a 2D atlas of (probeCountX*probeCountZ) columns x probeCountY rows
// Each probe tile has (interiorRes + 2) pixels with 1-pixel octahedral border wrap.
public float2 ddgiProbeAtlasUv(uint3 probeCoord, uint3 gridDims, float3 dir, uint interiorRes) {
    uint tilePitch = interiorRes + 2u;
    uint atlasCols = gridDims.x * gridDims.z;
    uint atlasW = atlasCols * tilePitch;
    uint atlasH = gridDims.y * tilePitch;

    uint col = probeCoord.z * gridDims.x + probeCoord.x;
    uint row = probeCoord.y;

    float2 octUv = octEncodeDir(normalize(dir)) * 0.5 + 0.5; // [0, 1]
    float2 px = float2(float(col * tilePitch) + 1.0 + octUv.x * float(interiorRes),
                       float(row * tilePitch) + 1.0 + octUv.y * float(interiorRes));
    return px / float2(float(atlasW), float(atlasH));
}

public float3 ddgiProbeWorldPos(uint3 probeCoord, GpuDdgiVolume vol) {
    return vol.originCamRelAndSpacing.xyz + float3(probeCoord) * vol.originCamRelAndSpacing.w;
}

// Sample trilinear DDGI diffuse irradiance with smooth backface weighting & Chebyshev anti-leaking
public float3 sampleDdgiIrradiance(float3 posCamRel, float3 N, float3 V, GpuDdgiVolume vol) {
    if ((vol.flags & 1u) == 0u || vol.irradianceSampledIndex == 0xFFFFFFFFu ||
        vol.samplerIndex == 0xFFFFFFFFu) {
        return float3(0.0);
    }

    uint3 dims = vol.gridCountsAndRays.xyz;
    float spacing = max(vol.originCamRelAndSpacing.w, 0.1 * kUnitsPerMetre);
    float3 biasedPos = posCamRel + N * vol.biasAndStrength.x + V * vol.biasAndStrength.y;
    float3 gridRel = (biasedPos - vol.originCamRelAndSpacing.xyz) / spacing;
    float3 maxCoord = float3(dims) - float3(1.001);
    float3 clamped = clamp(gridRel, float3(0.0), maxCoord);
    uint3 baseCoord = uint3(floor(clamped));
    float3 alpha = saturate(clamped - float3(baseCoord));

    Texture2D<float4> irrTex =
        gSampledTextures[NonUniformResourceIndex(vol.irradianceSampledIndex)];
    Texture2D<float4> visTex =
        gSampledTextures[NonUniformResourceIndex(vol.visibilitySampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(vol.samplerIndex)];

    float3 sumIrr = float3(0.0);
    float sumWeight = 0.0;

    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        uint3 offset = uint3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        uint3 pcCoord = min(baseCoord + offset, dims - uint3(1u));
        float3 probePos = ddgiProbeWorldPos(pcCoord, vol);

        float3 trilin = lerp(float3(1.0) - alpha, alpha, float3(offset));
        float w = max(trilin.x * trilin.y * trilin.z, 1e-4);

        float3 toProbe = probePos - posCamRel;
        float distToProbe = length(toProbe);
        float3 dirToProbe = toProbe / max(distToProbe, 1e-5);

        // Smooth backface wrap weight prevents bleeding from behind the shading normal
        float backfaceW = max(0.05, pow(max(0.0001, (dot(dirToProbe, N) + 1.0) * 0.5), 2.0));
        w *= backfaceW;

        // Chebyshev visibility test (anti light-leaking through walls)
        if (vol.visibilitySampledIndex != 0xFFFFFFFFu) {
            float3 biasedToProbe = biasedPos - probePos;
            float biasedDist = length(biasedToProbe);
            float3 probeToSurf = biasedToProbe / max(biasedDist, 1e-5);
            float2 visUv = ddgiProbeAtlasUv(pcCoord, dims, probeToSurf, 14u);
            // The visibility atlas (RG16F) holds the distance moments in metres and m^2.
            float2 moments = visTex.SampleLevel(samp, visUv, 0.0).xy;
            float mean = moments.x;
            float mean2 = moments.y;
            float biasedDistMetres = biasedDist * kMetresPerUnit;
            if (biasedDistMetres > mean && mean > 0.0) {
                float variance = max(abs(mean2 - mean * mean), 1e-4);
                float d = biasedDistMetres - mean;
                float cheb = variance / (variance + d * d);
                cheb = max(cheb * cheb * cheb, 0.05);
                w *= cheb;
            }
        }

        float2 irrUv = ddgiProbeAtlasUv(pcCoord, dims, N, 6u);
        float3 irr = irrTex.SampleLevel(samp, irrUv, 0.0).rgb;
        // Undo perceptual gamma-2 encoding
        irr = irr * irr;

        sumIrr += irr * w;
        sumWeight += w;
    }

    if (sumWeight <= 1e-5) {
        return float3(0.0);
    }
    return (sumIrr / sumWeight) * max(vol.biasAndStrength.z, 0.0);
}
