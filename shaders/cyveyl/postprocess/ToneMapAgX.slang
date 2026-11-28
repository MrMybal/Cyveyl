import cyveyl.common.Bindless;

struct ToneMapPushConstants {
    float* exposureBuffer;
    uint hdrSampledIndex;
    uint outLdrStorageIndex;
    uint width;
    uint height;
    uint toneMapOp; // 0 = AgX, 1 = ACES, 2 = None (linear clamp)
    float manualExposure;
    uint useAutoExposure;
};

[[vk::push_constant]]
ConstantBuffer<ToneMapPushConstants> pc;

// Troy Sobotka AgX default contrast approximation (exact inset -> log2 -> 6th-order polynomial -> outset)
float3 agxDefaultContrastApprox(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return +15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 +
           0.1191 * x - 0.00232;
}

float3 toneMapAgX(float3 val) {
    // AgX inset matrix (column-major dot products)
    float3 inset = float3(
        dot(val, float3(0.842479062253094, 0.0784335999999992, 0.0792237451477643)),
        dot(val, float3(0.0423282422610123, 0.878468636469772, 0.0791661274605434)),
        dot(val, float3(0.0423756549057051, 0.0784336, 0.879142973793104)));

    const float minEv = -12.47393;
    const float maxEv = 4.026069;
    float3 logVal = clamp(log2(max(inset, float3(1e-10))), minEv, maxEv);
    logVal = (logVal - minEv) / (maxEv - minEv);

    float3 curved = agxDefaultContrastApprox(logVal);

    // AgX outset matrix
    float3 outset = float3(
        dot(curved, float3(1.19687900512017, -0.0980208811401368, -0.0990297440797205)),
        dot(curved, float3(-0.0528968517574562, 1.15190312990417, -0.0989611768448433)),
        dot(curved, float3(-0.0529716355144438, -0.0980434501171241, 1.15107367264116)));

    return clamp(outset, float3(0.0), float3(1.0));
}

// Narkowicz ACES Filmic approximation
float3 toneMapAces(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), float3(0.0), float3(1.0));
}

float3 linearToSrgb(float3 lin) {
    float3 lo = lin * 12.92;
    float3 hi = 1.055 * pow(max(lin, float3(0.0)), float3(1.0 / 2.4)) - 0.055;
    return float3(lin.r <= 0.0031308 ? lo.r : hi.r, lin.g <= 0.0031308 ? lo.g : hi.g,
                  lin.b <= 0.0031308 ? lo.b : hi.b);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csToneMapAgX(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    float3 hdr = gSampledTextures[NonUniformResourceIndex(pc.hdrSampledIndex)]
                     .Load(int3(int(tid.x), int(tid.y), 0))
                     .rgb;
    float exposure = (pc.useAutoExposure != 0u && pc.exposureBuffer != nullptr)
                         ? pc.exposureBuffer[0]
                         : pc.manualExposure;
    float3 exposed = max(float3(0.0), hdr * max(exposure, 1e-4));

    float3 mapped;
    if (pc.toneMapOp == 0u) {
        mapped = toneMapAgX(exposed);
    } else if (pc.toneMapOp == 1u) {
        mapped = toneMapAces(exposed);
    } else {
        mapped = clamp(exposed, float3(0.0), float3(1.0));
    }

    float3 srgb = linearToSrgb(mapped);
    gStorageTextures[NonUniformResourceIndex(pc.outLdrStorageIndex)][tid.xy] = float4(srgb, 1.0);
}
