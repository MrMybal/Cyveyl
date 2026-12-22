import cyveyl.common.Bindless;
import cyveyl.common.Units;

// ---------------------------------------------------------------------------
// 1. Volumetric Screen-Space Light Shafts / God Rays (Additive HDR Pass)
// ---------------------------------------------------------------------------
struct LightShaftsPush {
    uint hdrInSampledIndex;
    uint depthSampledIndex;
    uint linearSamplerIndex;
    uint hdrOutStorageIndex;
    uint width;
    uint height;
    float sunUvX;
    float sunUvY;
    float intensity;
    float decay;
    float density;
    float sunVisibility; // 0 when sun behind camera, 1 when in front
};

[[vk::push_constant]]
ConstantBuffer<LightShaftsPush> lsPc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csLightShafts(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= lsPc.width || tid.y >= lsPc.height) {
        return;
    }

    Texture2D<float4> hdrIn = gSampledTextures[NonUniformResourceIndex(lsPc.hdrInSampledIndex)];
    Texture2D<float4> depthTex = gSampledTextures[NonUniformResourceIndex(lsPc.depthSampledIndex)];
    SamplerState linSamp = gSamplers[NonUniformResourceIndex(lsPc.linearSamplerIndex)];
    RWTexture2D<float4> hdrOut = gStorageTextures[NonUniformResourceIndex(lsPc.hdrOutStorageIndex)];

    int3 coord = int3(int(tid.x), int(tid.y), 0);
    float4 baseHdr = hdrIn.Load(coord);
    if (lsPc.intensity <= 1e-4 || lsPc.sunVisibility <= 1e-3) {
        hdrOut[tid.xy] = baseHdr;
        return;
    }

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(lsPc.width), float(lsPc.height));
    float2 sunUv = float2(lsPc.sunUvX, lsPc.sunUvY);
    static const uint kSamples = 24u;
    float2 deltaUv = (uv - sunUv) * (lsPc.density / float(kSamples));

    float2 curUv = uv;
    float illumDecay = 1.0;
    float3 shaftAccum = float3(0.0);

    for (uint s = 0u; s < kSamples; ++s) {
        curUv -= deltaUv;
        float2 cUv = clamp(curUv, float2(0.001), float2(0.999));
        float d = depthTex.SampleLevel(linSamp, cUv, 0.0).x;
        // Reversed-Z: sky / open occlusion gap has depth == 0.0
        float skyMask = (d <= 1e-5) ? 1.0 : 0.0;
        float3 sampleCol = hdrIn.SampleLevel(linSamp, cUv, 0.0).rgb * skyMask;
        shaftAccum += sampleCol * illumDecay;
        illumDecay *= lsPc.decay;
    }

    float radialFalloff = saturate(1.0 - length(uv - sunUv) * 0.65);
    float3 godRay = (shaftAccum / float(kSamples)) * (lsPc.intensity * lsPc.sunVisibility * radialFalloff);
    hdrOut[tid.xy] = float4(toImageRadiance(baseHdr.rgb + godRay), baseHdr.a);
}

// ---------------------------------------------------------------------------
// 2. FXAA 3.11 + Chromatic Aberration + Vignette + Film Grain (LDR Pass)
// ---------------------------------------------------------------------------
struct FxaaLensPush {
    uint ldrInSampledIndex;
    uint linearSamplerIndex;
    uint ldrOutStorageIndex;
    uint width;
    uint height;
    uint flags; // bit0=FXAA, bit1=ChromaticAberration, bit2=Vignette, bit3=FilmGrain
    float chromaticAberration;
    float vignetteIntensity;
    float filmGrainIntensity;
    uint frameIndex;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<FxaaLensPush> fxPc;

float fxaaLuma(float3 rgb) {
    return dot(rgb, float3(0.299, 0.587, 0.114));
}

float hashGrain(uint2 p, uint frame) {
    uint h = p.x * 1664525u + p.y * 1013904223u + frame * 374761393u;
    h = (h ^ (h >> 15u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    h = h ^ (h >> 16u);
    return float(h & 0x00FFFFFFu) / 16777216.0 - 0.5;
}

// Source colour with the radial chromatic aberration applied: red and blue are fetched at
// radially shifted positions.
float3 fetchLensSource(Texture2D<float4> srcTex, SamplerState linSamp, float2 uv, bool chromatic) {
    float3 c = srcTex.SampleLevel(linSamp, uv, 0.0).rgb;
    if (chromatic) {
        float2 centered = uv - float2(0.5, 0.5);
        float dist2 = dot(centered, centered);
        float2 caOffset = centered * (fxPc.chromaticAberration * dist2);
        c.r = srcTex.SampleLevel(linSamp, clamp(uv + caOffset, float2(0.001), float2(0.999)), 0.0).r;
        c.b = srcTex.SampleLevel(linSamp, clamp(uv - caOffset, float2(0.001), float2(0.999)), 0.0).b;
    }
    return c;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csFxaaAndLensFx(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= fxPc.width || tid.y >= fxPc.height) {
        return;
    }

    Texture2D<float4> srcTex = gSampledTextures[NonUniformResourceIndex(fxPc.ldrInSampledIndex)];
    SamplerState linSamp = gSamplers[NonUniformResourceIndex(fxPc.linearSamplerIndex)];
    RWTexture2D<float4> dstTex = gStorageTextures[NonUniformResourceIndex(fxPc.ldrOutStorageIndex)];

    float2 invRes = 1.0 / float2(float(fxPc.width), float(fxPc.height));
    float2 uv = (float2(tid.xy) + 0.5) * invRes;
    // 1. Radial Chromatic Aberration: applied by every source fetch, so it comes BEFORE the FXAA.
    //    (Shifting red and blue after the FXAA re-read them from the aliased source and undid the
    //    anti-aliasing on two channels out of three.)
    bool chromatic = (fxPc.flags & 2u) != 0u && fxPc.chromaticAberration > 1e-5;
    float3 col = fetchLensSource(srcTex, linSamp, uv, chromatic);

    // 2. Morphological FXAA 3.11 edge smoothing (when enabled)
    if ((fxPc.flags & 1u) != 0u) {
        float3 rgbNW = fetchLensSource(srcTex, linSamp, uv + float2(-1.0, -1.0) * invRes, chromatic);
        float3 rgbNE = fetchLensSource(srcTex, linSamp, uv + float2( 1.0, -1.0) * invRes, chromatic);
        float3 rgbSW = fetchLensSource(srcTex, linSamp, uv + float2(-1.0,  1.0) * invRes, chromatic);
        float3 rgbSE = fetchLensSource(srcTex, linSamp, uv + float2( 1.0,  1.0) * invRes, chromatic);

        float lumaM = fxaaLuma(col);
        float lumaNW = fxaaLuma(rgbNW);
        float lumaNE = fxaaLuma(rgbNE);
        float lumaSW = fxaaLuma(rgbSW);
        float lumaSE = fxaaLuma(rgbSE);

        float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
        float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
        float lumaRange = lumaMax - lumaMin;

        if (lumaRange >= max(0.0312, lumaMax * 0.125)) {
            float2 dir;
            dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
            dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));
            float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 1.0 / 128.0);
            float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
            dir = clamp(dir * rcpDirMin, float2(-8.0), float2(8.0)) * invRes;

            float3 rgbA = 0.5 * (fetchLensSource(srcTex, linSamp, uv + dir * (1.0 / 3.0 - 0.5), chromatic) +
                                 fetchLensSource(srcTex, linSamp, uv + dir * (2.0 / 3.0 - 0.5), chromatic));
            float3 rgbB = rgbA * 0.5 + 0.25 * (
                fetchLensSource(srcTex, linSamp, uv + dir * -0.5, chromatic) +
                fetchLensSource(srcTex, linSamp, uv + dir *  0.5, chromatic));
            float lumaB = fxaaLuma(rgbB);
            col = (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
        }
    }

    // 3. Natural Optical Vignette
    if ((fxPc.flags & 4u) != 0u && fxPc.vignetteIntensity > 1e-5) {
        float2 centered = (uv - float2(0.5, 0.5)) * 2.0;
        float r2 = dot(centered, centered);
        float vig = saturate(1.0 - r2 * fxPc.vignetteIntensity * 0.55);
        col *= vig * vig;
    }

    // 4. Temporal Film Grain
    if ((fxPc.flags & 8u) != 0u && fxPc.filmGrainIntensity > 1e-5) {
        float g = hashGrain(tid.xy, fxPc.frameIndex) * fxPc.filmGrainIntensity;
        col = saturate(col + float3(g, g, g));
    }

    dstTex[tid.xy] = float4(saturate(col), 1.0);
}
