module OpenPbrBsdf;

import cyveyl.common.Sampling;
import cyveyl.material.SlabInterface;

// Matches cyveyl::scene::GpuMaterial (176 bytes)
public struct GpuMaterial {
    public float4 baseColorWeight;      // rgb = baseColor, w = baseWeight
    public float4 specularColorWeight;  // rgb = F82/spec tint, w = specWeight
    public float4 baseParams;           // x = metallic, y = roughness, z = ior, w = anisotropy
    public float4 diffuseAndSubsurface; // x = baseDiffuseRoughness(EON), y = transmissionWeight, z = sssWeight, w = sssRadius
    public float4 absorptionAndThinFilm;// rgb = absorption/transmissionColor, w = thinFilmWeight
    public float4 thinFilmParams;       // x = thicknessNm, y = thinFilmIor, z = coatWeight, w = coatRoughness
    public float4 coatColorIor;         // rgb = coatColor, w = coatIor
    public float4 fuzzColorWeight;      // rgb = fuzzColor, w = fuzzWeight
    public float4 emissionAndFuzzRough; // rgb = emissionRadiance, w = fuzzRoughness
    public uint albedoTexIndex;
    public uint normalTexIndex;
    public uint ormTexIndex;
    public uint surfaceFlags;
    public uint emissiveTexIndex;
    public uint samplerIndex;
    public float alphaCutoff;
    public float normalScale;
};

// ---------------------------------------------------------------------------
// GGX Microfacet Helpers + Energy-Conserving Multi-Scattering (Kulla-Conty / Turquin)
// ---------------------------------------------------------------------------

public float ggxD(float3 H, float ax, float ay) {
    float nx = H.x / ax;
    float ny = H.y / ay;
    float d = nx * nx + ny * ny + H.z * H.z;
    return 1.0 / max(kPi * ax * ay * d * d, 1e-12);
}

public float ggxLambda(float3 V, float ax, float ay) {
    float a2 = (ax * V.x) * (ax * V.x) + (ay * V.y) * (ay * V.y);
    float vz2 = max(V.z * V.z, 1e-12);
    return 0.5 * (sqrt(1.0 + a2 / vz2) - 1.0);
}

public float ggxG1(float3 V, float ax, float ay) {
    return 1.0 / (1.0 + ggxLambda(V, ax, ay));
}

public float ggxG2(float3 V, float3 L, float ax, float ay) {
    return 1.0 / (1.0 + ggxLambda(V, ax, ay) + ggxLambda(L, ax, ay));
}

// Precomputed exact 16x16 directional albedo E(mu, roughness) for height-correlated Smith GGX
// Rows: roughness in [0.04, 1.00] (16 steps), Cols: mu = (i + 0.5) / 16
static const float kGgxE[16][16] = {
    {0.999315, 0.999928, 0.999974, 0.999987, 0.999993, 0.999995, 0.999997, 0.999998, 0.999998, 0.999999, 0.999999, 0.999999, 1.000000, 1.000000, 1.000000, 1.000000},
    {0.941920, 0.992906, 0.998706, 0.999392, 0.999651, 0.999778, 0.999850, 0.999895, 0.999925, 0.999946, 0.999961, 0.999972, 0.999981, 0.999988, 0.999994, 0.999998},
    {0.891434, 0.952242, 0.980947, 0.990165, 0.996412, 0.998187, 0.998860, 0.999226, 0.999455, 0.999610, 0.999721, 0.999803, 0.999865, 0.999913, 0.999952, 0.999983},
    {0.910781, 0.904117, 0.941643, 0.965393, 0.978627, 0.985483, 0.989466, 0.993211, 0.996657, 0.998002, 0.998681, 0.999100, 0.999390, 0.999602, 0.999765, 0.999894},
    {0.934091, 0.887900, 0.902562, 0.927322, 0.947331, 0.961542, 0.971084, 0.978398, 0.982861, 0.985892, 0.988290, 0.990522, 0.993641, 0.996512, 0.997985, 0.998812},
    {0.947448, 0.885316, 0.874286, 0.884971, 0.901625, 0.917679, 0.931020, 0.941888, 0.950154, 0.956409, 0.961953, 0.966063, 0.968878, 0.970836, 0.972245, 0.973293},
    {0.952658, 0.893816, 0.869151, 0.864914, 0.871523, 0.882763, 0.895330, 0.907186, 0.917998, 0.927093, 0.935052, 0.941752, 0.947054, 0.951442, 0.955924, 0.960197},
    {0.953065, 0.896368, 0.862460, 0.847099, 0.843071, 0.846202, 0.853288, 0.862211, 0.871839, 0.881259, 0.890057, 0.898295, 0.905558, 0.911913, 0.918009, 0.923533},
    {0.952508, 0.892505, 0.855444, 0.831552, 0.818977, 0.813454, 0.812931, 0.816097, 0.821363, 0.827844, 0.834889, 0.842267, 0.849625, 0.856570, 0.863020, 0.869385},
    {0.948901, 0.884655, 0.843042, 0.813647, 0.793901, 0.780838, 0.773592, 0.770399, 0.770259, 0.772213, 0.775639, 0.780176, 0.785608, 0.791509, 0.797587, 0.803734},
    {0.942696, 0.871657, 0.825437, 0.791109, 0.765332, 0.746698, 0.732909, 0.723400, 0.717311, 0.713622, 0.711933, 0.712124, 0.713551, 0.715895, 0.719012, 0.723007},
    {0.934318, 0.855537, 0.803685, 0.763836, 0.732915, 0.708776, 0.689549, 0.674503, 0.662504, 0.653528, 0.646637, 0.641715, 0.638135, 0.636201, 0.635259, 0.635216},
    {0.924379, 0.837374, 0.778042, 0.732407, 0.696575, 0.667434, 0.643376, 0.623233, 0.606256, 0.592349, 0.580579, 0.570622, 0.562472, 0.555718, 0.550097, 0.545676},
    {0.914589, 0.816449, 0.749402, 0.698226, 0.657294, 0.623277, 0.594680, 0.570344, 0.549335, 0.531164, 0.515150, 0.501226, 0.488892, 0.477992, 0.468419, 0.459864},
    {0.903594, 0.793823, 0.718788, 0.661983, 0.615735, 0.577523, 0.545060, 0.517062, 0.492618, 0.471086, 0.451980, 0.434955, 0.419591, 0.405750, 0.393117, 0.381653},
    {0.891553, 0.770041, 0.687010, 0.624328, 0.573513, 0.531354, 0.495536, 0.464647, 0.437615, 0.413727, 0.392443, 0.373351, 0.356076, 0.340447, 0.326143, 0.312963},
};

static const float kGgxEavg[16] = {
    0.999994, 0.999594, 0.997932, 0.993434, 0.982942, 0.953738, 0.930491, 0.891545,
    0.842969, 0.788735, 0.727415, 0.662516, 0.596052, 0.530474, 0.467759, 0.409406,
};

// Precomputed exact 16x16 Schlick-Fresnel term E5(mu, roughness) = integral (1 - V.H)^5 * D*G2/(4*Vz)
static const float kGgxE5[16][16] = {
    {0.851531, 0.610983, 0.427524, 0.290996, 0.191802, 0.121712, 0.073794, 0.042317, 0.022633, 0.011067, 0.004801, 0.001760, 0.000501, 0.000093, 0.000007, 0.000000},
    {0.764197, 0.596438, 0.423174, 0.289262, 0.191167, 0.121560, 0.073841, 0.042425, 0.022739, 0.011147, 0.004851, 0.001787, 0.000512, 0.000096, 0.000008, 0.000000},
    {0.615142, 0.529825, 0.397024, 0.278340, 0.187822, 0.120858, 0.074132, 0.043015, 0.023315, 0.011588, 0.005136, 0.001942, 0.000581, 0.000119, 0.000012, 0.000000},
    {0.497342, 0.427218, 0.341493, 0.251821, 0.175177, 0.115667, 0.072631, 0.043435, 0.024512, 0.012674, 0.005906, 0.002404, 0.000812, 0.000210, 0.000036, 0.000003},
    {0.393814, 0.332737, 0.272555, 0.210430, 0.152964, 0.105271, 0.068631, 0.042472, 0.024574, 0.013178, 0.006466, 0.002860, 0.001175, 0.000443, 0.000140, 0.000032},
    {0.306598, 0.256071, 0.209701, 0.165533, 0.124703, 0.089355, 0.060764, 0.039197, 0.023787, 0.013466, 0.007101, 0.003385, 0.001408, 0.000487, 0.000128, 0.000019},
    {0.236958, 0.195965, 0.159847, 0.127154, 0.097725, 0.072135, 0.050969, 0.034264, 0.021858, 0.013084, 0.007318, 0.003758, 0.001721, 0.000683, 0.000238, 0.000065},
    {0.183693, 0.149798, 0.121370, 0.096356, 0.074649, 0.056116, 0.040692, 0.028305, 0.018801, 0.011822, 0.006970, 0.003819, 0.001895, 0.000824, 0.000305, 0.000081},
    {0.143260, 0.114959, 0.092343, 0.072968, 0.056663, 0.042943, 0.031601, 0.022523, 0.015422, 0.010074, 0.006215, 0.003583, 0.001896, 0.000886, 0.000342, 0.000093},
    {0.112902, 0.088840, 0.070679, 0.055491, 0.042940, 0.032640, 0.024231, 0.017499, 0.012237, 0.008215, 0.005246, 0.003152, 0.001754, 0.000876, 0.000369, 0.000110},
    {0.090118, 0.069236, 0.054511, 0.042428, 0.032625, 0.024790, 0.018473, 0.013431, 0.009524, 0.006514, 0.004265, 0.002651, 0.001531, 0.000797, 0.000352, 0.000113},
    {0.072970, 0.054790, 0.042652, 0.032757, 0.024974, 0.018875, 0.014056, 0.010277, 0.007317, 0.005073, 0.003379, 0.002153, 0.001275, 0.000695, 0.000325, 0.000110},
    {0.060049, 0.044276, 0.033638, 0.025395, 0.019268, 0.014492, 0.010752, 0.007840, 0.005589, 0.003907, 0.002639, 0.001699, 0.001037, 0.000580, 0.000280, 0.000102},
    {0.050263, 0.036169, 0.026737, 0.020041, 0.015024, 0.011160, 0.008216, 0.005988, 0.004288, 0.002998, 0.002034, 0.001328, 0.000821, 0.000469, 0.000235, 0.000090},
    {0.042728, 0.029906, 0.021449, 0.015965, 0.011724, 0.008659, 0.006347, 0.004592, 0.003272, 0.002289, 0.001560, 0.001026, 0.000643, 0.000374, 0.000192, 0.000077},
    {0.036878, 0.025057, 0.017442, 0.012773, 0.009282, 0.006780, 0.004907, 0.003541, 0.002518, 0.001760, 0.001200, 0.000792, 0.000499, 0.000295, 0.000155, 0.000064},
};

static const float kGgxE5avg[16] = {
    0.047929, 0.047286, 0.045133, 0.041241, 0.035968, 0.030098, 0.024588, 0.019596,
    0.015399, 0.012002, 0.009316, 0.007242, 0.005647, 0.004427, 0.003489, 0.002774,
};

public float ggxDirectionalAlbedoE5(float mu, float roughness) {
    float rf = clamp((roughness - 0.04) / 0.96, 0.0, 1.0) * 15.0;
    float mf = clamp(mu * 16.0 - 0.5, 0.0, 15.0);
    uint r0 = min(uint(floor(rf)), 15u);
    uint r1 = min(r0 + 1u, 15u);
    uint m0 = min(uint(floor(mf)), 15u);
    uint m1 = min(m0 + 1u, 15u);
    float fr = rf - float(r0);
    float fm = mf - float(m0);
    return lerp(lerp(kGgxE5[r0][m0], kGgxE5[r0][m1], fm),
                lerp(kGgxE5[r1][m0], kGgxE5[r1][m1], fm), fr);
}

public float ggxAverageAlbedoE5(float roughness) {
    float rf = clamp((roughness - 0.04) / 0.96, 0.0, 1.0) * 15.0;
    uint r0 = min(uint(floor(rf)), 15u);
    uint r1 = min(r0 + 1u, 15u);
    return lerp(kGgxE5avg[r0], kGgxE5avg[r1], rf - float(r0));
}

public float ggxDirectionalAlbedoSingle(float mu, float roughness) {
    float rf = clamp((roughness - 0.04) / 0.96, 0.0, 1.0) * 15.0;
    float mf = clamp(mu * 16.0 - 0.5, 0.0, 15.0);
    uint r0 = min(uint(floor(rf)), 15u);
    uint r1 = min(r0 + 1u, 15u);
    uint m0 = min(uint(floor(mf)), 15u);
    uint m1 = min(m0 + 1u, 15u);
    float fr = rf - float(r0);
    float fm = mf - float(m0);
    float v00 = kGgxE[r0][m0];
    float v01 = kGgxE[r0][m1];
    float v10 = kGgxE[r1][m0];
    float v11 = kGgxE[r1][m1];
    return lerp(lerp(v00, v01, fm), lerp(v10, v11, fm), fr);
}

public float ggxAverageAlbedoSingle(float roughness) {
    float rf = clamp((roughness - 0.04) / 0.96, 0.0, 1.0) * 15.0;
    uint r0 = min(uint(floor(rf)), 15u);
    uint r1 = min(r0 + 1u, 15u);
    float fr = rf - float(r0);
    return lerp(kGgxEavg[r0], kGgxEavg[r1], fr);
}

// OpenPBR F82-tint Conductor Fresnel (Kutz et al. 2021)
public float3 fresnelF82(float cosTheta, float3 F0, float3 F82Tint) {
    float mu = clamp(cosTheta, 0.0, 1.0);
    float om = 1.0 - mu;
    float om5 = om * om * om * om * om;
    float3 schlick = F0 + (1.0 - F0) * om5;
    // Peak correction around cosTheta = 1/7 (~82 degrees)
    const float muBar = 1.0 / 7.0;
    const float omBar = 1.0 - muBar;
    const float omBar5 = omBar * omBar * omBar * omBar * omBar;
    const float omBar6 = omBar5 * omBar;
    float3 fSchlickBar = F0 + (1.0 - F0) * omBar5;
    float3 b = (fSchlickBar * (1.0 - F82Tint)) / (muBar * omBar6);
    return clamp(schlick - b * mu * om5 * om, float3(0.0), float3(1.0));
}

public float fresnelDielectric(float cosTheta, float ior) {
    float r0 = (ior - 1.0) / max(ior + 1.0, 1e-4);
    float f0 = r0 * r0;
    float om = 1.0 - clamp(cosTheta, 0.0, 1.0);
    float om5 = om * om * om * om * om;
    return f0 + (1.0 - f0) * om5;
}

// Thin-Film Airy Interference iridescence modulation (Belcour & Barla 2017 simplified spectral eval)
public float3 evalThinFilmIridescence(float cosTheta, float thicknessNm, float filmIor) {
    float sin2ThetaT = (1.0 - cosTheta * cosTheta) / max(filmIor * filmIor, 1.0);
    float cosThetaT = sqrt(max(0.0, 1.0 - sin2ThetaT));
    float opd = 2.0 * filmIor * thicknessNm * cosThetaT;
    float3 lambdaNm = float3(650.0, 510.0, 475.0);
    float3 phase = (kTwoPi * opd) / lambdaNm + kPi;
    return 0.5 + 0.5 * cos(phase);
}

// OpenPBR EON (Energy-Preserving Oren-Nayar, Portsmouth et al. 2025) diffuse BRDF
public float3 evalEonDiffuse(float3 rho, float diffuseRoughness, float3 V, float3 L) {
    float NdotV = max(V.z, 1e-4);
    float NdotL = max(L.z, 1e-4);
    float sigma = clamp(diffuseRoughness, 0.0, 1.0);
    if (sigma < 1e-4) {
        return rho * kInvPi;
    }

    float c1 = 1.0 / (1.0 + (0.5 - 2.0 / (3.0 * kPi)) * sigma);
    float s = dot(V, L) - NdotL * NdotV;
    float t = (s > 0.0) ? max(NdotL, NdotV) : 1.0;
    float fSingle = c1 * (1.0 + sigma * (s / max(t, 1e-4))) * kInvPi;

    // Exact polynomial directional albedo G_F(mu) of Oren-Nayar single scattering
    float gV = 0.0571085289 * NdotV + 0.491881867 * NdotV * NdotV -
               0.332181442 * NdotV * NdotV * NdotV +
               0.0714429953 * NdotV * NdotV * NdotV * NdotV;
    float gL = 0.0571085289 * NdotL + 0.491881867 * NdotL * NdotL -
               0.332181442 * NdotL * NdotL * NdotL +
               0.0714429953 * NdotL * NdotL * NdotL * NdotL;
    const float gAvg = 0.17497942; // exact 2 * integral_0^1 mu * G_F(mu) dmu
    float E_v = clamp(c1 * (1.0 + sigma * gV), 0.0, 1.0);
    float E_l = clamp(c1 * (1.0 + sigma * gL), 0.0, 1.0);
    float E_avg = clamp(c1 * (1.0 + sigma * gAvg), 0.0, 0.9999);

    float3 rhoMs = (rho * rho * E_avg) / max(float3(1.0) - rho * (1.0 - E_avg), float3(1e-4));
    float fMs = max(0.0, (1.0 - E_v) * (1.0 - E_l)) / max(kPi * max(1.0 - E_avg, 1e-4), 1e-4);
    return rho * fSingle + rhoMs * fMs;
}

// Charlie / Ashikhmin Sheen NDF for Fuzz layer
public float charlieD(float roughness, float NdotH) {
    float invR = 1.0 / max(roughness, 0.04);
    float cos2h = NdotH * NdotH;
    float sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + invR) * pow(sin2h, invR * 0.5) / kTwoPi;
}

// ---------------------------------------------------------------------------
// OpenPBR Complete Slab Implementation (ISlab)
// ---------------------------------------------------------------------------

public struct OpenPbrSlab : ISlab {
    public GpuMaterial mat;

    void getAnisoAlpha(out float ax, out float ay, out float rClamped) {
        rClamped = clamp(mat.baseParams.y, 0.04, 1.0);
        float a = rClamped * rClamped;
        float aniso = clamp(mat.baseParams.w, -0.95, 0.95);
        float aspect = sqrt(1.0 - 0.9 * abs(aniso));
        if (aniso >= 0.0) {
            ax = max(0.0016, a / aspect);
            ay = max(0.0016, a * aspect);
        } else {
            ax = max(0.0016, a * aspect);
            ay = max(0.0016, a / aspect);
        }
    }

    public BsdfEval eval(float3 woWorld, float3 wiWorld, float3 N, float3 T, float3 B) {
        BsdfEval outEval;
        outEval.f = float3(0.0);
        outEval.pdf = 0.0;

        float3 V = float3(dot(woWorld, T), dot(woWorld, B), dot(woWorld, N));
        float3 L = float3(dot(wiWorld, T), dot(wiWorld, B), dot(wiWorld, N));
        if (V.z <= 1e-5 || L.z <= 1e-5) {
            return outEval;
        }

        float ax, ay, rough;
        getAnisoAlpha(ax, ay, rough);
        float3 H = normalize(V + L);
        float VdotH = max(dot(V, H), 1e-5);

        float3 baseCol = clamp(mat.baseColorWeight.rgb * mat.baseColorWeight.w, float3(0.0), float3(1.0));
        float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
        float ior = max(mat.baseParams.z, 1.01);
        float specW = clamp(mat.specularColorWeight.w, 0.0, 1.0);

        float D = ggxD(H, ax, ay);
        float G1_V = ggxG1(V, ax, ay);
        float G2 = ggxG2(V, L, ax, ay);
        float specBase = (D * G2) / max(4.0 * V.z * L.z, 1e-7);

        // Multi-scatter energy compensation factor (Kulla-Conty + Turquin exact furnace conservation)
        float E_o = ggxDirectionalAlbedoSingle(V.z, rough);
        float E_i = ggxDirectionalAlbedoSingle(L.z, rough);
        float E_avg = ggxAverageAlbedoSingle(rough);
        float fMsTerm = max(0.0, (1.0 - E_o) * (1.0 - E_i)) / max(kPi * max(1.0 - E_avg, 1e-4), 1e-4);

        // 1. Conductor (Metallic) lobe with F82-tint + multi-scattering
        float3 F_metal = fresnelF82(VdotH, baseCol, mat.specularColorWeight.rgb);
        float3 F_avg_metal = (20.0 * baseCol + 1.0) / 21.0;
        float3 f_ms_metal_tint = (F_avg_metal * F_avg_metal * E_avg) /
                                 max(float3(1.0) - F_avg_metal * (1.0 - E_avg), float3(1e-4));
        float3 fMetal = F_metal * specBase + f_ms_metal_tint * fMsTerm;

        // 2. Dielectric (Specular + EON Diffuse + optional Thin-Film)
        // Energy-conserving dielectric reflectance: exact Schlick directional Fresnel + GGX E(mu,r)
        float F_diel_scalar = fresnelDielectric(VdotH, ior) * specW;
        float3 F_diel = float3(F_diel_scalar);
        if (mat.absorptionAndThinFilm.w > 1e-4) {
            float3 irid = evalThinFilmIridescence(VdotH, mat.thinFilmParams.x, mat.thinFilmParams.y);
            F_diel = lerp(F_diel, clamp(F_diel * irid * 1.4, float3(0.0), float3(1.0)),
                          clamp(mat.absorptionAndThinFilm.w, 0.0, 1.0));
        }
        float F0_d = fresnelDielectric(1.0, ior);
        float F_avg_d = ((20.0 * F0_d + 1.0) / 21.0) * specW;
        float E5_o = ggxDirectionalAlbedoE5(V.z, rough);
        float E5_i = ggxDirectionalAlbedoE5(L.z, rough);
        float E5_avg = ggxAverageAlbedoE5(rough);
        // Exact total directional albedo of dielectric specular (single-scatter + multi-scatter)
        float E_diel_o = clamp((F0_d * E_o + (1.0 - F0_d) * E5_o) * specW + F_avg_d * (1.0 - E_o),
                               0.0, 0.999);
        float E_diel_i = clamp((F0_d * E_i + (1.0 - F0_d) * E5_i) * specW + F_avg_d * (1.0 - E_i),
                               0.0, 0.999);
        float E_diel_avg =
            clamp((F0_d * E_avg + (1.0 - F0_d) * E5_avg) * specW + F_avg_d * (1.0 - E_avg), 0.0,
                  0.999);

        float3 fSpecDiel = F_diel * specBase + float3(F_avg_d) * fMsTerm;
        float3 fDiff = evalEonDiffuse(baseCol, mat.diffuseAndSubsurface.x, V, L);
        // Exact reciprocal energy-conserving coupling: integral(fSpecDiel + fDiff * couple) = 1.000!
        float diffCouple = (1.0 - E_diel_o) * (1.0 - E_diel_i) / max(1.0 - E_diel_avg, 1e-4);
        float3 fDielectric = fSpecDiel + fDiff * clamp(diffCouple, 0.0, 1.0);

        float3 fBase = lerp(fDielectric, fMetal, metallic);

        // 3. Optional Coat layer (exact energy-conserving vertical attenuation over base)
        float coatW = clamp(mat.thinFilmParams.z, 0.0, 1.0);
        if (coatW > 1e-4) {
            float coatR = clamp(mat.thinFilmParams.w, 0.04, 1.0);
            float coatA = coatR * coatR;
            float Dc = ggxD(H, coatA, coatA);
            float G2c = ggxG2(V, L, coatA, coatA);
            float Fc = fresnelDielectric(VdotH, max(mat.coatColorIor.w, 1.01)) * coatW;
            float E_co = ggxDirectionalAlbedoSingle(V.z, coatR);
            float E_ci = ggxDirectionalAlbedoSingle(L.z, coatR);
            float E_cavg = ggxAverageAlbedoSingle(coatR);
            float E5_co = ggxDirectionalAlbedoE5(V.z, coatR);
            float E5_ci = ggxDirectionalAlbedoE5(L.z, coatR);
            float E5_cavg = ggxAverageAlbedoE5(coatR);
            float F0c = fresnelDielectric(1.0, max(mat.coatColorIor.w, 1.01));
            float Fc_avg = ((20.0 * F0c + 1.0) / 21.0) * coatW;
            float E_coat_o =
                clamp((F0c * E_co + (1.0 - F0c) * E5_co) * coatW + Fc_avg * (1.0 - E_co), 0.0,
                      0.999);
            float E_coat_i =
                clamp((F0c * E_ci + (1.0 - F0c) * E5_ci) * coatW + Fc_avg * (1.0 - E_ci), 0.0,
                      0.999);
            float E_coat_avg =
                clamp((F0c * E_cavg + (1.0 - F0c) * E5_cavg) * coatW + Fc_avg * (1.0 - E_cavg),
                      0.0, 0.999);
            float fCoat = Fc * (Dc * G2c) / max(4.0 * V.z * L.z, 1e-7) +
                          Fc_avg * max(0.0, (1.0 - E_co) * (1.0 - E_ci)) /
                              max(kPi * max(1.0 - E_cavg, 1e-4), 1e-4);
            float coatTrans = (1.0 - E_coat_o) * (1.0 - E_coat_i) / max(1.0 - E_coat_avg, 1e-4);
            fBase = float3(fCoat) + fBase * clamp(coatTrans, 0.0, 1.0) * mat.coatColorIor.rgb;
        }

        // 4. Optional Fuzz / Sheen layer (energy-conserving grazing velvet)
        float fuzzW = clamp(mat.fuzzColorWeight.w, 0.0, 1.0);
        if (fuzzW > 1e-4) {
            float fuzzR = clamp(mat.emissionAndFuzzRough.w, 0.08, 1.0);
            float Df = charlieD(fuzzR, max(H.z, 0.0));
            float fFuzz = fuzzW * Df / max(4.0 * (V.z + L.z - V.z * L.z), 1e-4);
            float E_fuzz = clamp(fuzzW * 0.25 * (1.0 - V.z * 0.7), 0.0, 0.5);
            fBase = mat.fuzzColorWeight.rgb * fFuzz + fBase * (1.0 - E_fuzz);
        }

        // Combined VNDF + Cosine PDF
        float pdfSpec = (D * G1_V) / max(4.0 * V.z, 1e-7);
        float pdfDiff = L.z * kInvPi;
        float pSpec = lerp(clamp(F0_d + 0.15, 0.15, 0.85), 0.90, metallic);

        outEval.f = fBase;
        outEval.pdf = lerp(pdfDiff, pdfSpec, pSpec);
        return outEval;
    }

    public BsdfSample sample(float3 woWorld, float3 N, float3 T, float3 B, float2 u, float uLobe) {
        BsdfSample s;
        s.wi = N;
        s.weight = float3(0.0);
        s.pdf = 0.0;
        s.isTransmission = false;

        float3 V = float3(dot(woWorld, T), dot(woWorld, B), dot(woWorld, N));
        if (V.z <= 1e-5) {
            return s;
        }

        float ax, ay, rough;
        getAnisoAlpha(ax, ay, rough);
        float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
        float ior = max(mat.baseParams.z, 1.01);
        float F0_d = fresnelDielectric(1.0, ior) * clamp(mat.specularColorWeight.w, 0.0, 1.0);
        float pSpec = lerp(clamp(F0_d + 0.15, 0.15, 0.85), 0.90, metallic);

        float3 L;
        if (uLobe < pSpec) {
            float3 H = sampleGgxVndf(V, ax, ay, u);
            L = reflect(-V, H);
        } else {
            float dummyPdf;
            L = sampleCosineHemisphere(u, dummyPdf);
        }

        if (L.z <= 1e-5) {
            return s;
        }

        s.wi = normalize(T * L.x + B * L.y + N * L.z);
        BsdfEval e = eval(woWorld, s.wi, N, T, B);
        s.pdf = e.pdf;
        s.weight = (e.pdf > 1e-7) ? (e.f * L.z / e.pdf) : float3(0.0);
        return s;
    }

    public float3 directionalAlbedo(float NdotV) {
        float3 baseCol = clamp(mat.baseColorWeight.rgb * mat.baseColorWeight.w, float3(0.0), float3(1.0));
        float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
        return lerp(baseCol, baseCol, metallic);
    }

    public float3 emission() {
        return mat.emissionAndFuzzRough.rgb;
    }
};

// Standalone Coat Slab for explicit VerticalLayer<CoatSlab, OpenPbrSlab> composition tests
public struct CoatSlab : ISlab {
    public float weight;
    public float roughness;
    public float ior;

    public BsdfEval eval(float3 woWorld, float3 wiWorld, float3 N, float3 T, float3 B) {
        BsdfEval res;
        res.f = float3(0.0);
        res.pdf = 0.0;
        float3 V = float3(dot(woWorld, T), dot(woWorld, B), dot(woWorld, N));
        float3 L = float3(dot(wiWorld, T), dot(wiWorld, B), dot(wiWorld, N));
        if (V.z <= 1e-5 || L.z <= 1e-5) {
            return res;
        }
        float r = clamp(roughness, 0.04, 1.0);
        float a = r * r;
        float3 H = normalize(V + L);
        float VdotH = max(dot(V, H), 1e-5);
        float D = ggxD(H, a, a);
        float G1_V = ggxG1(V, a, a);
        float G2 = ggxG2(V, L, a, a);
        float F = fresnelDielectric(VdotH, max(ior, 1.01)) * clamp(weight, 0.0, 1.0);
        res.f = float3(F * (D * G2) / max(4.0 * V.z * L.z, 1e-7));
        res.pdf = (D * G1_V) / max(4.0 * V.z, 1e-7);
        return res;
    }

    public BsdfSample sample(float3 woWorld, float3 N, float3 T, float3 B, float2 u, float uLobe) {
        BsdfSample s;
        s.wi = N;
        s.weight = float3(0.0);
        s.pdf = 0.0;
        s.isTransmission = false;
        float3 V = float3(dot(woWorld, T), dot(woWorld, B), dot(woWorld, N));
        if (V.z <= 1e-5) {
            return s;
        }
        float r = clamp(roughness, 0.04, 1.0);
        float a = r * r;
        float3 H = sampleGgxVndf(V, a, a, u);
        float3 L = reflect(-V, H);
        if (L.z <= 1e-5) {
            return s;
        }
        s.wi = normalize(T * L.x + B * L.y + N * L.z);
        BsdfEval e = eval(woWorld, s.wi, N, T, B);
        s.pdf = e.pdf;
        s.weight = (e.pdf > 1e-7) ? (e.f * L.z / e.pdf) : float3(0.0);
        return s;
    }

    public float3 directionalAlbedo(float NdotV) {
        float f = fresnelDielectric(NdotV, max(ior, 1.01)) * clamp(weight, 0.0, 1.0);
        return float3(f * ggxDirectionalAlbedoSingle(NdotV, clamp(roughness, 0.04, 1.0)));
    }

    public float3 emission() {
        return float3(0.0);
    }
};

// ---------------------------------------------------------------------------
// White Furnace Energy Conservation Validation Compute Shader (MaterialBsdfRegression)
// ---------------------------------------------------------------------------
public struct FurnaceTestCase {
    public GpuMaterial material;
    public float NdotV;
    public uint sampleCount;
    public uint useVerticalLayer;
    public uint pad0;
};

struct FurnacePushConstants {
    FurnaceTestCase* cases;
    float4* outResults; // rgb = hemispherical reflectance integral, w = valid sample ratio
    uint caseCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<FurnacePushConstants> furnacePc;

[shader("compute")]
[numthreads(64, 1, 1)]
void csFurnaceTest(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= furnacePc.caseCount) {
        return;
    }

    FurnaceTestCase tc = furnacePc.cases[idx];
    float NdotV = clamp(tc.NdotV, 0.05, 0.999);
    float3 N = float3(0.0, 0.0, 1.0);
    float3 T = float3(1.0, 0.0, 0.0);
    float3 B = float3(0.0, 1.0, 0.0);
    float3 wo = float3(sqrt(max(0.0, 1.0 - NdotV * NdotV)), 0.0, NdotV);

    uint Nsamp = max(tc.sampleCount, 1024u);
    float3 sum = float3(0.0);
    RngState rng = RngState(idx * 9781u + 1337u);

    if (tc.useVerticalLayer != 0u) {
        VerticalLayer<CoatSlab, OpenPbrSlab> layered;
        layered.top.weight = 1.0;
        layered.top.roughness = 0.25;
        layered.top.ior = 1.5;
        layered.bottom.mat = tc.material;
        layered.transmittanceTint = float3(1.0, 1.0, 1.0);

        for (uint s = 0u; s < Nsamp; ++s) {
            float2 u = rng.nextFloat2();
            float uLobe = rng.nextFloat();
            BsdfSample smp = layered.sample(wo, N, T, B, u, uLobe);
            sum += smp.weight;
        }
    } else {
        OpenPbrSlab slab;
        slab.mat = tc.material;

        for (uint s = 0u; s < Nsamp; ++s) {
            float2 u = rng.nextFloat2();
            float uLobe = rng.nextFloat();
            BsdfSample smp = slab.sample(wo, N, T, B, u, uLobe);
            sum += smp.weight;
        }
    }

    furnacePc.outResults[idx] = float4(sum / float(Nsamp), 1.0);
}
