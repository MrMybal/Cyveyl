module ToneMapping;

// Shared display transforms (ToneMapAgX.slang mono pass + StereoMultiview stereo pass).

// Troy Sobotka AgX default contrast approximation (exact inset -> log2 -> 6th-order polynomial -> outset)
public float3 agxDefaultContrastApprox(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return +15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 +
           0.1191 * x - 0.00232;
}

public float3 toneMapAgX(float3 val) {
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

    // The AgX curve (and its outset) produce DISPLAY-encoded values. Apply the reference AgX EOTF
    // (pow 2.2) to return to linear before the shared linearToSrgb() encode, otherwise the image is
    // gamma-encoded twice (washed-out output). Mid-grey 0.18 maps to ~0.21 linear here, i.e. ~0.50
    // once sRGB-encoded (the curve gives ~0.497 display-encoded for 0.18).
    float3 linearOut = pow(max(outset, float3(0.0)), float3(2.2));
    return clamp(linearOut, float3(0.0), float3(1.0));
}

// Narkowicz ACES Filmic approximation
public float3 toneMapAces(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), float3(0.0), float3(1.0));
}

public float3 linearToSrgb(float3 lin) {
    float3 lo = lin * 12.92;
    float3 hi = 1.055 * pow(max(lin, float3(0.0)), float3(1.0 / 2.4)) - 0.055;
    return float3(lin.r <= 0.0031308 ? lo.r : hi.r, lin.g <= 0.0031308 ? lo.g : hi.g,
                  lin.b <= 0.0031308 ? lo.b : hi.b);
}

// toneMapOp: 0 = AgX, 1 = ACES (Narkowicz), 2 = None (linear clamp). Output is LINEAR [0,1].
public float3 applyToneMapOperator(float3 exposed, uint toneMapOp) {
    if (toneMapOp == 0u) {
        return toneMapAgX(exposed);
    }
    if (toneMapOp == 1u) {
        return toneMapAces(exposed);
    }
    return clamp(exposed, float3(0.0), float3(1.0));
}
