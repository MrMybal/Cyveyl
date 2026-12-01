import cyveyl.common.Bindless;
import cyveyl.common.Sampling;
import cyveyl.common.Units;

struct IblPrefilterPush {
    uint srcEnvSampledIndex;
    uint samplerIndex;
    uint dstStorageIndex;
    uint dstWidth;
    uint dstHeight;
    float roughness;
    uint sampleCount;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<IblPrefilterPush> pc;

// Lat-long images are authored Y-up (image frame: +X, +Y up, +Z): directions in this file are
// Cyngine directions (forward, right, up), converted at the image boundary only.
float3 equirectUvToDir(float2 uv) {
    float phi = (uv.x - 0.5) * (2.0 * kPi);
    float theta = uv.y * kPi;
    float sinT = sin(theta);
    return yUpToCyngine(float3(sinT * cos(phi), cos(theta), sinT * sin(phi)));
}

float2 dirToEquirectUv(float3 d) {
    float3 n = cyngineToYUp(normalize(d));
    float u = atan2(n.z, n.x) / (2.0 * kPi) + 0.5;
    float v = acos(clamp(n.y, -1.0, 1.0)) / kPi;
    return float2(u, v);
}

float2 hammersley2d(uint i, uint n) {
    uint b = i;
    b = (b << 16u) | (b >> 16u);
    b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
    b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
    b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
    b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
    float radicalInv = float(b) * 2.3283064365386963e-10;
    return float2(float(i) / max(float(n), 1.0), radicalInv);
}

float3 importanceSampleGgx(float2 xi, float3 N, float roughness) {
    float a = max(roughness * roughness, 0.001);
    float phi = 2.0 * kPi * xi.x;
    float cosTheta = sqrt(max((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-5), 0.0));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));

    float3 T, B;
    buildOrthonormalBasis(N, T, B);
    return normalize(T * (cos(phi) * sinTheta) + B * (sin(phi) * sinTheta) + N * cosTheta);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csPrefilterIrradiance(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.dstWidth || tid.y >= pc.dstHeight) {
        return;
    }
    Texture2D<float4> envTex = gSampledTextures[NonUniformResourceIndex(pc.srcEnvSampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(pc.samplerIndex)];
    RWTexture2D<float4> dstTex = gStorageTextures[NonUniformResourceIndex(pc.dstStorageIndex)];

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(pc.dstWidth), float(pc.dstHeight));
    float3 N = equirectUvToDir(uv);
    float3 T, B;
    buildOrthonormalBasis(N, T, B);

    uint samples = max(pc.sampleCount, 32u);
    float3 sum = float3(0.0);
    for (uint i = 0u; i < samples; ++i) {
        float2 xi = hammersley2d(i, samples);
        float phi = 2.0 * kPi * xi.x;
        float cosTheta = sqrt(max(1.0 - xi.y, 0.0));
        float sinTheta = sqrt(max(xi.y, 0.0));
        float3 L = normalize(T * (cos(phi) * sinTheta) + B * (sin(phi) * sinTheta) + N * cosTheta);
        float2 eUv = dirToEquirectUv(L);
        sum += envTex.SampleLevel(samp, eUv, 0.0).rgb;
    }
    float3 irradiance = sum / float(samples);
    dstTex[tid.xy] = float4(max(float3(0.0), irradiance), 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csPrefilterSpecular(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.dstWidth || tid.y >= pc.dstHeight) {
        return;
    }
    Texture2D<float4> envTex = gSampledTextures[NonUniformResourceIndex(pc.srcEnvSampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(pc.samplerIndex)];
    RWTexture2D<float4> dstTex = gStorageTextures[NonUniformResourceIndex(pc.dstStorageIndex)];

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(pc.dstWidth), float(pc.dstHeight));
    float3 N = equirectUvToDir(uv);
    float3 R = N;
    float3 V = R;

    if (pc.roughness <= 0.01) {
        float3 col = envTex.SampleLevel(samp, uv, 0.0).rgb;
        dstTex[tid.xy] = float4(max(float3(0.0), col), 1.0);
        return;
    }

    uint samples = max(pc.sampleCount, 32u);
    float3 prefiltered = float3(0.0);
    float totalWeight = 0.0;

    // PDF-based source mip selection ("filtered importance sampling", Krivanek / Karis 2013):
    // each sample reads the mip whose texel solid angle matches the solid angle it represents,
    // which removes the fireflies/aliasing of always sampling mip 0 with few samples.
    uint envW;
    uint envH;
    uint envLevels;
    envTex.GetDimensions(0u, envW, envH, envLevels);
    float saTexel = 4.0 * kPi / max(float(envW) * float(envH), 1.0);
    float a = max(pc.roughness * pc.roughness, 0.001);
    float a2 = a * a;
    float maxSrcMip = float(max(envLevels, 1u) - 1u);

    for (uint i = 0u; i < samples; ++i) {
        float2 xi = hammersley2d(i, samples);
        float3 H = importanceSampleGgx(xi, N, pc.roughness);
        float3 L = normalize(2.0 * dot(V, H) * H - V);
        float NdotL = max(dot(N, L), 0.0);
        if (NdotL > 0.0) {
            // V = N: pdf(L) = D(H) NdotH / (4 VdotH) = D(H) / 4
            float NdotH = saturate(dot(N, H));
            float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
            float D = a2 / max(kPi * d * d, 1e-8);
            float pdf = D * 0.25;
            float saSample = 1.0 / max(float(samples) * pdf, 1e-8);
            float mip = clamp(0.5 * log2(saSample / saTexel) + 1.0, 0.0, maxSrcMip);
            float2 eUv = dirToEquirectUv(L);
            prefiltered += envTex.SampleLevel(samp, eUv, mip).rgb * NdotL;
            totalWeight += NdotL;
        }
    }
    prefiltered = (totalWeight > 1e-5) ? (prefiltered / totalWeight) : float3(0.0);
    dstTex[tid.xy] = float4(max(float3(0.0), prefiltered), 1.0);
}
