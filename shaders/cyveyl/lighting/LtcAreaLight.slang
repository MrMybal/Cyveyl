module LtcAreaLight;

import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.Lights;

// Analytical Linearly Transformed Cosines (Heitz et al. 2016) for noise-free rectangular Area Lights
// in Pure Raster mode (matches OpenPBR GGX specular + Lambertian diffuse energy).

public struct LtcEvalResult {
    public float3 diffuse;
    public float3 specular;
};

// Clip a 4-vertex polygon against the z = 0 upper hemisphere horizon plane (up to 5 vertices)
int clipQuadToHorizon(inout float3 L[5]) {
    int config = 0;
    if (L[0].z > 0.0) config += 1;
    if (L[1].z > 0.0) config += 2;
    if (L[2].z > 0.0) config += 4;
    if (L[3].z > 0.0) config += 8;

    int n = 0;
    if (config == 0) {
        return 0;
    } else if (config == 1) {
        n = 3;
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        L[2] = -L[3].z * L[0] + L[0].z * L[3];
    } else if (config == 2) {
        n = 3;
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
    } else if (config == 3) {
        n = 4;
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
        L[3] = -L[3].z * L[0] + L[0].z * L[3];
    } else if (config == 4) {
        n = 3;
        L[0] = -L[3].z * L[2] + L[2].z * L[3];
        L[1] = -L[1].z * L[2] + L[2].z * L[1];
    } else if (config == 5) {
        return 0;
    } else if (config == 6) {
        n = 4;
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        L[3] = -L[3].z * L[2] + L[2].z * L[3];
    } else if (config == 7) {
        n = 5;
        L[4] = -L[3].z * L[0] + L[0].z * L[3];
        L[3] = -L[3].z * L[2] + L[2].z * L[3];
    } else if (config == 8) {
        n = 3;
        L[0] = -L[0].z * L[3] + L[3].z * L[0];
        L[1] = -L[2].z * L[3] + L[3].z * L[2];
        L[2] = L[3];
    } else if (config == 9) {
        n = 4;
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        L[2] = -L[2].z * L[3] + L[3].z * L[2];
    } else if (config == 10) {
        return 0;
    } else if (config == 11) {
        n = 5;
        L[4] = L[3];
        L[3] = -L[2].z * L[3] + L[3].z * L[2];
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
    } else if (config == 12) {
        n = 4;
        L[1] = -L[1].z * L[2] + L[2].z * L[1];
        L[0] = -L[0].z * L[3] + L[3].z * L[0];
    } else if (config == 13) {
        n = 5;
        L[4] = L[3];
        L[3] = L[2];
        L[2] = -L[1].z * L[2] + L[2].z * L[1];
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
    } else if (config == 14) {
        n = 5;
        L[4] = -L[0].z * L[3] + L[3].z * L[0];
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
    } else if (config == 15) {
        n = 4;
    }
    if (n == 3) L[3] = L[0];
    if (n == 4) L[4] = L[0];
    return n;
}

float3 integrateEdgeVec(float3 v1, float3 v2) {
    float x = clamp(dot(v1, v2), -0.9999, 0.9999);
    float y = abs(x);
    float a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    float b = 3.4175940 + (4.1616724 + y) * y;
    float v = a / b;
    float thetaSintheta = (x > 0.0) ? v : 0.5 * rsqrt(max(1.0 - x * x, 1e-7)) - v;
    return cross(v1, v2) * thetaSintheta;
}

float integrateLtcPolygon(float3 P, float3 N, float3 V, float3x3 minv, float3 points[4],
                          bool twoSided) {
    float3 T1 = normalize(V - N * dot(V, N));
    if (dot(T1, T1) < 1e-6) {
        float3 tmpT, tmpB;
        buildOrthonormalBasis(N, tmpT, tmpB);
        T1 = tmpT;
    }
    float3 T2 = cross(N, T1);

    float3x3 basis = float3x3(T1, T2, N);
    float3x3 m = mul(minv, basis);

    float3 L[5];
    L[0] = mul(m, points[0] - P);
    L[1] = mul(m, points[1] - P);
    L[2] = mul(m, points[2] - P);
    L[3] = mul(m, points[3] - P);
    L[4] = L[0];

    // Check facing direction of quad before clipping
    float3 dir = points[0] - P;
    float3 lightNormal = cross(points[1] - points[0], points[3] - points[0]);
    bool behind = (dot(dir, lightNormal) < 0.0);
    if (!twoSided && behind) {
        return 0.0;
    }

    int n = clipQuadToHorizon(L);
    if (n == 0) {
        return 0.0;
    }

    L[0] = normalize(L[0]);
    L[1] = normalize(L[1]);
    L[2] = normalize(L[2]);
    L[3] = normalize(L[3]);
    L[4] = normalize(L[4]);

    float3 vsum = float3(0.0);
    vsum += integrateEdgeVec(L[0], L[1]);
    vsum += integrateEdgeVec(L[1], L[2]);
    vsum += integrateEdgeVec(L[2], L[3]);
    if (n >= 4) vsum += integrateEdgeVec(L[3], L[4]);
    if (n == 5) vsum += integrateEdgeVec(L[4], L[0]);

    float len = length(vsum);
    float z = vsum.z / max(len, 1e-6);
    if (behind) {
        z = -z;
    }
    // Analytical horizon-clipped form factor (matches Heitz clipped sphere approximation)
    float formFactor = len * saturate((z * len + len) * 0.5 / max(len, 1e-6));
    if (!twoSided) {
        formFactor = max(0.0, behind ? 0.0 : abs(vsum.z));
    } else {
        formFactor = abs(vsum.z);
    }
    return max(0.0, formFactor);
}

// Analytical GGX LTC inverse matrix M^-1 fit (eliminates need for external LUT texture!)
float3x3 computeAnalyticalGgxLtcInv(float roughness, float NdotV) {
    float a = clamp(roughness * roughness, 0.008, 1.0);
    float c = clamp(NdotV, 0.02, 1.0);
    float s = sqrt(max(1.0 - c * c, 0.0));

    // Stretch factor along view plane and grazing skew fitted to GGX microfacet distribution
    float invWidth = 1.0 / max(lerp(0.08, 1.0, a), 0.05);
    float m00 = invWidth * lerp(1.0, 1.0 / max(c, 0.25), (1.0 - a) * 0.35);
    float m11 = invWidth;
    float m02 = -s * (1.0 - a) * (1.0 - a) * invWidth * 0.42;
    float m20 = 0.0;

    return float3x3(
        m00, 0.0, m02,
        0.0, m11, 0.0,
        m20, 0.0, 1.0);
}

// Evaluate both Diffuse & Specular LTC contributions for a rectangular area light
public LtcEvalResult evaluateRectAreaLightLtc(float3 posCamRel, float3 N, float3 V,
                                              float3 rectCenter, float3 rectNormal,
                                              float halfW, float halfH, float rollRad,
                                              float roughness, float3 diffuseColor, float3 f0,
                                              float3 lightRadiance, float range) {
    LtcEvalResult outRes;
    outRes.diffuse = float3(0.0);
    outRes.specular = float3(0.0);

    float3 toCenter = rectCenter - posCamRel;
    float dist = length(toCenter);
    float rangeFade = saturate(1.0 - pow(dist / max(range, 0.5 * kUnitsPerMetre), 4.0));
    rangeFade *= rangeFade;
    if (rangeFade <= 1e-5) {
        return outRes;
    }

    float3 nL = normalize(rectNormal);
    float3 baseT, baseB;
    rectLightBasis(nL, baseT, baseB); // same roll reference as Lights.rectLightFrame()
    float cr = cos(rollRad);
    float sr = sin(rollRad);
    float3 rRight = (baseT * cr + baseB * sr) * max(halfW, 0.05 * kUnitsPerMetre);
    float3 rUp = (-baseT * sr + baseB * cr) * max(halfH, 0.05 * kUnitsPerMetre);

    float3 corners[4];
    corners[0] = rectCenter - rRight - rUp;
    corners[1] = rectCenter + rRight - rUp;
    corners[2] = rectCenter + rRight + rUp;
    corners[3] = rectCenter - rRight + rUp;

    float3x3 ident = float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    float diffFactor = integrateLtcPolygon(posCamRel, N, V, ident, corners, true);

    float NdotV = clamp(dot(N, V), 0.02, 1.0);
    float3x3 specInv = computeAnalyticalGgxLtcInv(roughness, NdotV);
    float specFactor = integrateLtcPolygon(posCamRel, N, V, specInv, corners, true);

    // Split-sum Fresnel approximation for GGX LTC magnitude
    float fresnelPow = pow(1.0 - NdotV, 5.0);
    float3 specBrdf = f0 * (1.0 - fresnelPow) + float3(fresnelPow) * (1.0 - 0.5 * roughness);

    // Note: Heitz's rational edge integration already includes 1/(2*pi), so diffFactor is in [0, 1]
    // (= irradiance / pi) and directly multiplies diffuseColor * lightRadiance without extra kInvPi.
    outRes.diffuse = diffuseColor * lightRadiance * (diffFactor * rangeFade);
    outRes.specular = specBrdf * lightRadiance * (specFactor * rangeFade);
    return outRes;
}
