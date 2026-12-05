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

// PDF-based source mip selection ("filtered importance sampling", Krivanek / Karis 2013):
// a sample of density pdf represents the solid angle 1 / (samples * pdf) and reads the mip whose
// texel solid angle matches it (+1 mip of overlap), which removes the fireflies/aliasing of
// always sampling mip 0 with few samples. Needs an environment with a full mip chain
// (TextureManager::loadHdrEnvironmentFromMemory builds it). Used by the narrow specular lobes
// only: the wide ones and the irradiance go through integrateEnvironmentLobe.
float sourceMipForPdf(float pdf, uint samples, float saTexel, float maxSrcMip) {
    float saSample = 1.0 / max(float(samples) * pdf, 1e-8);
    return clamp(0.5 * log2(saSample / saTexel) + 1.0, 0.0, maxSrcMip);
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

// GGX lobes at least this wide (alpha = roughness^2) are integrated by quadrature
static const float kQuadratureMinGgxAlpha = 0.25;

// Average of the environment weighted by a wide lobe around N, by quadrature over EVERY texel of
// a coarse source mip (at most 128 x 64, the resolution of the irradiance map). No texel is
// missed, so a small bright source (the sun of an HDRI) is neither skipped by most output texels
// nor hit hundreds of times too bright, as it is with a few samples of mip 0; and it is not
// smeared over tens of degrees either, as it is by filtered importance sampling, whose rare
// samples in the tail of a wide lobe read very coarse mips. One-off cost: 8192 fetches per
// output texel. Needs the mip chain built by TextureManager::loadHdrEnvironmentFromMemory
// (without it this degrades to point-sampling the same grid).
// ggxAlpha2 < 0: clamped cosine lobe (irradiance / pi). Otherwise the GGX prefilter lobe with
// V = N, NdotL * D(NdotH), which the grid only resolves for alpha >= kQuadratureMinGgxAlpha.
float3 integrateEnvironmentLobe(Texture2D<float4> envTex, SamplerState samp, float3 N,
                                float ggxAlpha2) {
    uint envW;
    uint envH;
    uint envLevels;
    envTex.GetDimensions(0u, envW, envH, envLevels);
    uint gridW = clamp(envW, 1u, 128u);
    uint gridH = clamp(envH, 1u, 64u);
    float mip = clamp(log2(max(float(envW) / float(gridW), float(envH) / float(gridH))), 0.0,
                      float(max(envLevels, 1u) - 1u));

    float3 nImage = cyngineToYUp(N); // the grid directions stay in the image frame
    float3 sum = float3(0.0);
    float weightSum = 0.0;
    for (uint y = 0u; y < gridH; ++y) {
        // Solid angle of a texel of this row (up to the constant 2 pi / gridW, which cancels)
        float rowWeight = cos(kPi * float(y) / float(gridH)) -
                          cos(kPi * float(y + 1u) / float(gridH));
        float v = (float(y) + 0.5) / float(gridH);
        float sinT = sin(v * kPi);
        float cosT = cos(v * kPi);
        for (uint x = 0u; x < gridW; ++x) {
            float u = (float(x) + 0.5) / float(gridW);
            float phi = (u - 0.5) * (2.0 * kPi);
            float nl = dot(nImage, float3(sinT * cos(phi), cosT, sinT * sin(phi)));
            if (nl <= 0.0) {
                continue;
            }
            float w = nl * rowWeight;
            if (ggxAlpha2 >= 0.0) {
                // H = normalize(N + L): NdotH^2 = (1 + NdotL) / 2
                float d = 0.5 * (1.0 + nl) * (ggxAlpha2 - 1.0) + 1.0;
                w *= ggxAlpha2 / (d * d);
            }
            sum += envTex.SampleLevel(samp, float2(u, v), mip).rgb * w;
            weightSum += w;
        }
    }
    // Normalised by the quadrature of the lobe itself: a constant environment stays exact
    return sum / max(weightSum, 1e-12);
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
    float3 irradiance = integrateEnvironmentLobe(envTex, samp, N, -1.0);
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

    float a = max(pc.roughness * pc.roughness, 0.001);
    float a2 = a * a;
    if (a >= kQuadratureMinGgxAlpha) {
        float3 wide = integrateEnvironmentLobe(envTex, samp, N, a2);
        dstTex[tid.xy] = float4(max(float3(0.0), wide), 1.0);
        return;
    }

    uint samples = max(pc.sampleCount, 32u);
    float3 prefiltered = float3(0.0);
    float totalWeight = 0.0;

    uint envW;
    uint envH;
    uint envLevels;
    envTex.GetDimensions(0u, envW, envH, envLevels);
    float saTexel = 4.0 * kPi / max(float(envW) * float(envH), 1.0);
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
            float mip = sourceMipForPdf(D * 0.25, samples, saTexel, maxSrcMip);
            float2 eUv = dirToEquirectUv(L);
            prefiltered += envTex.SampleLevel(samp, eUv, mip).rgb * NdotL;
            totalWeight += NdotL;
        }
    }
    prefiltered = (totalWeight > 1e-5) ? (prefiltered / totalWeight) : float3(0.0);
    dstTex[tid.xy] = float4(max(float3(0.0), prefiltered), 1.0);
}
