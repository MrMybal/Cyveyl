module OpenPbrBsdf;

import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.material.SlabInterface;

// Matches cyveyl::scene::GpuMaterial (176 bytes)
public struct GpuMaterial {
    public float4 baseColorWeight;      // rgb = baseColor, w = baseWeight
    public float4 specularColorWeight;  // rgb = F82/spec tint, w = specWeight
    public float4 baseParams;           // x = metallic, y = roughness, z = ior, w = anisotropy
    public float4 diffuseAndSubsurface; // x = baseDiffuseRoughness(EON), y = transmissionWeight, z = sssWeight, w = sssRadius (cm)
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

// Host-evaluated material id (Cyngine neural materials): bits 16..31 of GpuMaterial::surfaceFlags
// (the Cyprisme surface flags use the low bits); 0 = a material of Cyveyl only.
public uint hostMaterialFromFlags(uint surfaceFlags) {
    return surfaceFlags >> 16u;
}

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

// Exact-TIR aware dielectric Fresnel (Schlick form, consistent with the E/E5 tables).
// cosV = cos(angle between the view direction and the microfacet normal) on the V side.
// frontFace: V is in the outside medium (eta_V = 1, eta_other = ior); otherwise V is inside.
// Inside the denser medium Schlick is evaluated with the transmitted cosine (the cosine on the
// less dense side), which also yields F = 1 under total internal reflection.
public float fresnelDielectricSided(float cosV, float ior, bool frontFace) {
    float r0 = (ior - 1.0) / max(ior + 1.0, 1e-4);
    float f0 = r0 * r0;
    float c = clamp(cosV, 0.0, 1.0);
    if (!frontFace) {
        float sin2T = ior * ior * (1.0 - c * c);
        if (sin2T >= 1.0) {
            return 1.0;
        }
        c = sqrt(1.0 - sin2T);
    }
    float om = 1.0 - c;
    float om5 = om * om * om * om * om;
    return f0 + (1.0 - f0) * om5;
}

// OpenPBR EON (Energy-Preserving Oren-Nayar, Portsmouth et al. 2025) diffuse BRDF.
// Reference: OpenPBR specification / EON paper reference implementation (f_EON, E_FON_approx):
//   A_F = 1 / (1 + c1 r),  c1 = 1/2 - 2/(3 pi)
//   E_F(mu) ~= A_F (1 + r G(1 - mu)/pi), G/pi polynomial evaluated in mucomp = 1 - mu
//   avg(E_F) = A_F (1 + c2 r),  c2 = 2/3 - 28/(15 pi) ~= 0.0724881
//   f = rho/pi A_F (1 + r s/t) + rho_ms/pi (1 - E_F(mu_o))(1 - E_F(mu_i)) / (1 - avg(E_F))
static const float kEonC1 = 0.5 - 2.0 / (3.0 * kPi);
static const float kEonC2 = 2.0 / 3.0 - 28.0 / (15.0 * kPi);

public float eonDirectionalAlbedoApprox(float mu, float r) {
    float mucomp = 1.0 - clamp(mu, 0.0, 1.0);
    const float g1 = 0.0571085289;
    const float g2 = 0.491881867;
    const float g3 = -0.332181442;
    const float g4 = 0.0714429953;
    float gOverPi = mucomp * (g1 + mucomp * (g2 + mucomp * (g3 + mucomp * g4)));
    return (1.0 + r * gOverPi) / (1.0 + kEonC1 * r);
}

public float3 evalEonDiffuse(float3 rho, float diffuseRoughness, float3 V, float3 L) {
    float NdotV = max(V.z, 1e-4);
    float NdotL = max(L.z, 1e-4);
    float r = clamp(diffuseRoughness, 0.0, 1.0);
    if (r < 1e-4) {
        return rho * kInvPi;
    }

    float AF = 1.0 / (1.0 + kEonC1 * r);
    float s = dot(V, L) - NdotL * NdotV;
    float sOverT = (s > 0.0) ? (s / max(NdotL, NdotV)) : s;
    float3 fSingle = rho * kInvPi * AF * (1.0 + r * sOverT);

    float E_o = eonDirectionalAlbedoApprox(NdotV, r);
    float E_i = eonDirectionalAlbedoApprox(NdotL, r);
    float E_avg = AF * (1.0 + kEonC2 * r);

    float3 rhoMs = (rho * rho * E_avg) / max(float3(1.0) - rho * (1.0 - E_avg), float3(1e-4));
    const float eps = 1e-7;
    float fMs = max(eps, 1.0 - E_o) * max(eps, 1.0 - E_i) / max(eps, 1.0 - E_avg) * kInvPi;
    return fSingle + rhoMs * fMs;
}

// Charlie / Ashikhmin Sheen NDF for Fuzz layer
public float charlieD(float roughness, float NdotH) {
    float invR = 1.0 / max(roughness, 0.04);
    float cos2h = NdotH * NdotH;
    float sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + invR) * pow(sin2h, invR * 0.5) / kTwoPi;
}

// Directional albedo E_f(mu, roughness) of the white fuzz lobe of evalWithSide at weight 1,
// charlieD(H) / (4 (mu_o + mu_i - mu_o mu_i)), integrated numerically with the cosine over the
// hemisphere. It is NOT bounded by 1 (1.49 at mu = 0, roughness 0.08; 0.75 at roughness 0.5)
// and is far from the former guess 0.25 (1 - 0.7 mu) at grazing angles, where the lobe plus the
// base it sits on reflected up to 1.5 x the incident energy.
// Rows: 1 / roughness uniform from 12.5 (roughness 0.08) to 1; columns: mu = (j / 15)^2.
// Bilinear lookup error < 0.012 (0.002 at roughness 0.5).
static const float kFuzzE[16][16] = {
    {1.490129, 1.418064, 1.277299, 1.112565, 0.941624, 0.774681, 0.618311, 0.476942, 0.353475, 0.249566, 0.165754, 0.101549, 0.055513, 0.025390, 0.008266, 0.000796},
    {1.448881, 1.380468, 1.246636, 1.089707, 0.926434, 0.766424, 0.615871, 0.478969, 0.358522, 0.256213, 0.172726, 0.107818, 0.060384, 0.028548, 0.009785, 0.001089},
    {1.406422, 1.341677, 1.214836, 1.065805, 0.910337, 0.757436, 0.612908, 0.480705, 0.363518, 0.263032, 0.180052, 0.114560, 0.065763, 0.032157, 0.011611, 0.001494},
    {1.362637, 1.301580, 1.181788, 1.040757, 0.893237, 0.747632, 0.609351, 0.482098, 0.368429, 0.270015, 0.187752, 0.121820, 0.071716, 0.036293, 0.013817, 0.002053},
    {1.317395, 1.260047, 1.147366, 1.014441, 0.875021, 0.736909, 0.605115, 0.483080, 0.373215, 0.277149, 0.195845, 0.129649, 0.078320, 0.041048, 0.016493, 0.002831},
    {1.270543, 1.216923, 1.111419, 0.986711, 0.855553, 0.725145, 0.600095, 0.483573, 0.377825, 0.284418, 0.204350, 0.138103, 0.085664, 0.046536, 0.019755, 0.003916},
    {1.221896, 1.172027, 1.073768, 0.957398, 0.834673, 0.712195, 0.594166, 0.483476, 0.382192, 0.291793, 0.213284, 0.147246, 0.093857, 0.052897, 0.023755, 0.005437},
    {1.171232, 1.125137, 1.034198, 0.926291, 0.812184, 0.697878, 0.587171, 0.482663, 0.386227, 0.299233, 0.222659, 0.157148, 0.103025, 0.060305, 0.028693, 0.007581},
    {1.118280, 1.075985, 0.992443, 0.893134, 0.787842, 0.681973, 0.578914, 0.480974, 0.389817, 0.306679, 0.232482, 0.167887, 0.113321, 0.068980, 0.034835, 0.010619},
    {1.062703, 1.024234, 0.948174, 0.857609, 0.761344, 0.664195, 0.569144, 0.478199, 0.392805, 0.314044, 0.242747, 0.179552, 0.124932, 0.079206, 0.042543, 0.014957},
    {1.004073, 0.969458, 0.900969, 0.819305, 0.732298, 0.644181, 0.557532, 0.474061, 0.394980, 0.321199, 0.253427, 0.192236, 0.138087, 0.091353, 0.052323, 0.021203},
    {0.941831, 0.911102, 0.850280, 0.777686, 0.700188, 0.621445, 0.543639, 0.468180, 0.396044, 0.327952, 0.264463, 0.206039, 0.153075, 0.105921, 0.064893, 0.030285},
    {0.875228, 0.848417, 0.795368, 0.732029, 0.664316, 0.595327, 0.526856, 0.460023, 0.395566, 0.334007, 0.275734, 0.221064, 0.170267, 0.123599, 0.081308, 0.043654},
    {0.803219, 0.780362, 0.735201, 0.681318, 0.623695, 0.564883, 0.506308, 0.448810, 0.392901, 0.338901, 0.287020, 0.237404, 0.190161, 0.145387, 0.103177, 0.063636},
    {0.724274, 0.705410, 0.668260, 0.624056, 0.576862, 0.528707, 0.480674, 0.433349, 0.387038, 0.341883, 0.297923, 0.255138, 0.213464, 0.172811, 0.133068, 0.094103},
    {0.635996, 0.621167, 0.592164, 0.557883, 0.521500, 0.484555, 0.447828, 0.411696, 0.376308, 0.341675, 0.307724, 0.274317, 0.241271, 0.208360, 0.175305, 0.141765},
};

public float fuzzDirectionalAlbedo(float mu, float roughness) {
    float rf = clamp((12.5 - 1.0 / clamp(roughness, 0.08, 1.0)) / 11.5, 0.0, 1.0) * 15.0;
    float mf = sqrt(clamp(mu, 0.0, 1.0)) * 15.0;
    uint r0 = min(uint(floor(rf)), 15u);
    uint r1 = min(r0 + 1u, 15u);
    uint m0 = min(uint(floor(mf)), 15u);
    uint m1 = min(m0 + 1u, 15u);
    float fr = rf - float(r0);
    float fm = mf - float(m0);
    return lerp(lerp(kFuzzE[r0][m0], kFuzzE[r0][m1], fm),
                lerp(kFuzzE[r1][m0], kFuzzE[r1][m1], fm), fr);
}

// Beer-Lambert volumetric absorption coefficient sigma_a from transmission color & reference distance.
// The reference distance (sssRadius, cm) is converted to metres where the metre-based minimum
// applies; the result is per WORLD UNIT (per cm) since callers multiply it by world-space lengths.
public float3 computeBeerLambertSigmaA(GpuMaterial mat) {
    float3 col = clamp(mat.absorptionAndThinFilm.rgb, float3(0.01), float3(0.999));
    float distRefMetres = max(mat.diffuseAndSubsurface.w * kMetresPerUnit, 0.25);
    return -log(col) / (distRefMetres * kUnitsPerMetre);
}

// Energy-conserving Christensen-Burley inspired Subsurface Scattering diffuse approximation
// (sssRadius in METRES: callers convert the material radius from world units)
public float3 evalSubsurfaceDiffuse(float3 baseCol, float3 sssTint, float sssRadius, float NdotL,
                                    float NdotV) {
    float wrap = clamp(sssRadius * 0.35, 0.15, 0.65);
    float wrappedNdotL = saturate((NdotL + wrap) / (1.0 + wrap));
    // Normalisation of what the integrators actually integrate: this lobe times NdotL over the
    // upper hemisphere (below it the BSDF is the transmission lobe), with the max(NdotL, 0.15)
    // of the return value. With mu = NdotL, c = 0.15 and w = wrap:
    //   2 pi / (1 + w) [ int_c^1 (mu + w) dmu + int_0^c (mu + w) mu / c dmu ]
    //   = 2 pi / (1 + w) [ 1/2 - c^2 / 6 + w (1 - c / 2) ] = pi (0.9925 + 1.85 w) / (1 + w)
    // The former 1 / (pi (1 + w / 2)) reflected up to 3.5 % too much (w = 0.25); the textbook
    // (1 + w) / (pi (1 + 2 w)) ignores the 0.15 floor and loses up to 4.6 % (w = 0.65).
    float normFactor = (1.0 + wrap) / (kPi * (0.9925 + 1.85 * wrap));
    float scatterTintWeight = saturate(1.0 - max(NdotL, 0.0)) * saturate(1.0 - NdotV * 0.5);
    float3 scatterCol = lerp(baseCol, baseCol * sssTint, 0.65 + 0.35 * scatterTintWeight);
    return scatterCol * (wrappedNdotL * normFactor / max(NdotL, 0.15));
}

public float luminanceBsdf(float3 c) {
    return max(0.0, dot(c, float3(0.2126, 0.7152, 0.0722)));
}

// ---------------------------------------------------------------------------
// OpenPBR Complete Slab Implementation (ISlab)
// ---------------------------------------------------------------------------

// Transmission below this (clamped) base roughness is treated as a smooth dielectric: a Dirac
// refraction lobe (sample() returns isDelta, eval()/pdf() exclude it). The SAME threshold is
// used by eval, pdf and sample.
public static const float kDeltaTransmissionRoughness = 0.06;

// Discrete lobe selection probabilities shared by eval() (pdf), pdf() and sample().
public struct OpenPbrLobeProbabilities {
    public float spec;  // base GGX reflection (dielectric specular + metal)
    public float coat;  // coat GGX reflection
    public float diff;  // cosine hemisphere (EON diffuse, SSS, fuzz)
    public float trans; // dielectric transmission (rough GGX BTDF or Dirac when transDelta)
    public bool transDelta;
};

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

    float3 baseColor() {
        return clamp(mat.baseColorWeight.rgb * mat.baseColorWeight.w, float3(0.0), float3(1.0));
    }
    float metallicW() {
        return clamp(mat.baseParams.x, 0.0, 1.0);
    }
    float iorV() {
        return max(mat.baseParams.z, 1.01);
    }
    float specWeight() {
        return clamp(mat.specularColorWeight.w, 0.0, 1.0);
    }
    float transmissionW() {
        return clamp(mat.diffuseAndSubsurface.y, 0.0, 1.0);
    }
    float coatW() {
        return clamp(mat.thinFilmParams.z, 0.0, 1.0);
    }
    float coatRough() {
        return clamp(mat.thinFilmParams.w, 0.04, 1.0);
    }
    float coatIor() {
        return max(mat.coatColorIor.w, 1.01);
    }
    float fuzzW() {
        return clamp(mat.fuzzColorWeight.w, 0.0, 1.0);
    }
    float fuzzRough() {
        return clamp(mat.emissionAndFuzzRough.w, 0.08, 1.0);
    }
    // Coat colour seen through a coat of weight coatW: no tint without a coat, full tint at 1
    float3 coatTint() {
        return lerp(float3(1.0), clamp(mat.coatColorIor.rgb, float3(0.0), float3(1.0)), coatW());
    }
    // Share of the light the fuzz lets through to the layers below it (coat and base), by albedo
    // scaling: 1 - fuzzWeight x the directional albedo of the fuzz lobe (itself capped at 1, see
    // evalWithSide). Depends on the view cosine only, like the lobe normalisation.
    float fuzzTransmittance(float muV) {
        float fw = fuzzW();
        if (fw <= 1e-4) {
            return 1.0;
        }
        return 1.0 - fw * min(fuzzDirectionalAlbedo(muV, fuzzRough()), 1.0);
    }

    // Total directional albedo of the dielectric specular lobe (single + multiple scattering)
    float dielectricSpecAlbedo(float mu, float rough) {
        float F0_d = fresnelDielectric(1.0, iorV());
        float specW = specWeight();
        float F_avg_d = ((20.0 * F0_d + 1.0) / 21.0) * specW;
        float E = ggxDirectionalAlbedoSingle(mu, rough);
        float E5 = ggxDirectionalAlbedoE5(mu, rough);
        return clamp((F0_d * E + (1.0 - F0_d) * E5) * specW + F_avg_d * (1.0 - E), 0.0, 0.999);
    }

    float dielectricSpecAlbedoAvg(float rough) {
        float F0_d = fresnelDielectric(1.0, iorV());
        float specW = specWeight();
        float F_avg_d = ((20.0 * F0_d + 1.0) / 21.0) * specW;
        float E_avg = ggxAverageAlbedoSingle(rough);
        float E5_avg = ggxAverageAlbedoE5(rough);
        return clamp((F0_d * E_avg + (1.0 - F0_d) * E5_avg) * specW + F_avg_d * (1.0 - E_avg), 0.0,
                     0.999);
    }

    float coatAlbedo(float mu) {
        float cw = coatW();
        if (cw <= 1e-4) {
            return 0.0;
        }
        float cr = coatRough();
        float F0c = fresnelDielectric(1.0, coatIor());
        float Fc_avg = ((20.0 * F0c + 1.0) / 21.0) * cw;
        float E = ggxDirectionalAlbedoSingle(mu, cr);
        float E5 = ggxDirectionalAlbedoE5(mu, cr);
        return clamp((F0c * E + (1.0 - F0c) * E5) * cw + Fc_avg * (1.0 - E), 0.0, 0.999);
    }

    float coatAlbedoAvg() {
        float cw = coatW();
        if (cw <= 1e-4) {
            return 0.0;
        }
        float cr = coatRough();
        float F0c = fresnelDielectric(1.0, coatIor());
        float Fc_avg = ((20.0 * F0c + 1.0) / 21.0) * cw;
        float E_avg = ggxAverageAlbedoSingle(cr);
        float E5_avg = ggxAverageAlbedoE5(cr);
        return clamp((F0c * E_avg + (1.0 - F0c) * E5_avg) * cw + Fc_avg * (1.0 - E_avg), 0.0,
                     0.999);
    }

    float3 metalAlbedo(float mu, float rough) {
        float3 F0 = baseColor();
        float E = ggxDirectionalAlbedoSingle(mu, rough);
        float E5 = ggxDirectionalAlbedoE5(mu, rough);
        float E_avg = ggxAverageAlbedoSingle(rough);
        float3 F_avg = (20.0 * F0 + 1.0) / 21.0;
        float3 msTint = (F_avg * F_avg * E_avg) / max(float3(1.0) - F_avg * (1.0 - E_avg), float3(1e-4));
        // integral of the Kulla-Conty fMs term times cos over the hemisphere is (1 - E(mu))
        return clamp(F0 * E + (1.0 - F0) * E5 + msTint * (1.0 - E), float3(0.0), float3(1.0));
    }

    // Single shared lobe selection (eval/pdf/sample MUST use this exact function).
    // frontFace: V outside the object. Inside a dense dielectric the interface Fresnel (incl. TIR)
    // drives the reflection/transmission split so TIR paths are not starved of samples.
    public OpenPbrLobeProbabilities computeLobeProbabilities(float NdotV, bool frontFace) {
        float ax, ay, rough;
        getAnisoAlpha(ax, ay, rough);
        float mu = clamp(NdotV, 1e-4, 1.0);
        float m = metallicW();
        float transW = transmissionW();
        float E_spec = dielectricSpecAlbedo(mu, rough);
        if (!frontFace) {
            E_spec = clamp(max(E_spec, fresnelDielectricSided(mu, iorV(), false) * specWeight()), 0.0, 0.999);
        }
        float E_coat = coatAlbedo(mu);
        float coatAtten = (1.0 - E_coat) * max(luminanceBsdf(coatTint()), 0.05);

        float wSpec = ((1.0 - m) * E_spec + m * luminanceBsdf(metalAlbedo(mu, rough))) * coatAtten;
        float wTrans = (1.0 - m) * transW * (1.0 - E_spec) * coatAtten;
        float diffShare = (1.0 - m) * (1.0 - transW) * (1.0 - E_spec);
        float wDiff = diffShare * max(luminanceBsdf(baseColor()), 0.05) * coatAtten + fuzzW() * 0.25;
        float wCoat = E_coat;

        // Keep every ACTIVE lobe sampleable (finite variance) with a small floor.
        wSpec = max(wSpec, 0.02);
        wTrans = ((1.0 - m) * transW > 1e-4) ? max(wTrans, 0.02) : 0.0;
        wDiff = (diffShare > 1e-4 || fuzzW() > 1e-4) ? max(wDiff, 0.02) : 0.0;
        wCoat = (coatW() > 1e-4) ? max(wCoat, 0.02) : 0.0;

        float total = wSpec + wTrans + wDiff + wCoat;
        OpenPbrLobeProbabilities p;
        p.spec = wSpec / total;
        p.trans = wTrans / total;
        p.diff = wDiff / total;
        p.coat = wCoat / total;
        p.transDelta = (rough < kDeltaTransmissionRoughness);
        return p;
    }

    // Base-layer attenuation applied to everything below the coat and the fuzz. The coat term is
    // reciprocal; the fuzz term is an albedo scaling by the view direction only (not reciprocal).
    float3 upperLayerAttenuation(float muV, float muL) {
        float3 atten = float3(1.0);
        if (coatW() > 1e-4) {
            float E_o = coatAlbedo(muV);
            float E_i = coatAlbedo(muL);
            float E_avg = coatAlbedoAvg();
            float coatTrans = (1.0 - E_o) * (1.0 - E_i) / max(1.0 - E_avg, 1e-4);
            // coatTint(): the colour fades in with the coat weight (it was applied in full as
            // soon as the weight was above 1e-4, so a 1 % coat tinted the base like a 100 % one)
            atten *= clamp(coatTrans, 0.0, 1.0) * coatTint();
        }
        return atten * fuzzTransmittance(muV);
    }

    // Rough dielectric BTDF (Walter et al. 2007) in local space (radiance scaling omitted, see f).
    // V.z > 0, L.z < 0. eta = eta_L / eta_V. Returns f and the transmission-lobe pdf.
    float evalRoughTransmission(float3 V, float3 L, float ax, float ay, float ior, bool frontFace,
                                out float pdfLobe) {
        pdfLobe = 0.0;
        float eta = frontFace ? ior : (1.0 / ior);
        float3 H = V + L * eta;
        if (dot(H, H) < 1e-12) {
            return 0.0;
        }
        H = normalize(H);
        if (H.z < 0.0) {
            H = -H;
        }
        float VdotH = dot(V, H);
        float LdotH = dot(L, H);
        if (VdotH <= 1e-6 || LdotH >= -1e-6) {
            return 0.0; // not a refraction configuration for this microfacet
        }
        float denom = VdotH + eta * LdotH;
        float denom2 = max(denom * denom, 1e-12);
        float F = fresnelDielectricSided(VdotH, ior, frontFace) * specWeight();
        float D = ggxD(H, ax, ay);
        float G2 = ggxG2(V, L, ax, ay);
        float G1V = ggxG1(V, ax, ay);
        // Walter BTDF times eta^2: the radiance (1/eta^2) compression on entering and its inverse on
        // leaving cancel for closed objects, so it is omitted (same convention as the Dirac lobe
        // in sampleWithSide): the BSDF weight is (1 - F) G2 / G1 and a white furnace stays <= 1.
        float f = (1.0 - F) * D * G2 * abs(LdotH) * VdotH * (eta * eta) /
                  (max(V.z, 1e-6) * max(abs(L.z), 1e-6) * denom2);
        // pdf = D_V(H) |dH/dL|, D_V = G1(V) (V.H) D / V.z, |dH/dL| = eta^2 |L.H| / (V.H + eta L.H)^2
        pdfLobe = (G1V * VdotH * D / max(V.z, 1e-6)) * (eta * eta * abs(LdotH) / denom2);
        return max(f, 0.0);
    }

    // Full evaluation (all non-delta lobes) + mixture pdf. frontFace selects the IOR side for
    // transmission (V outside the object when true).
    public BsdfEval evalWithSide(float3 woWorld, float3 wiWorld, float3 N, float3 T, float3 B,
                                 bool frontFace) {
        BsdfEval outEval;
        outEval.f = float3(0.0);
        outEval.pdf = 0.0;
        outEval.fDiffuse = float3(0.0);

        float3 V = float3(dot(woWorld, T), dot(woWorld, B), dot(woWorld, N));
        float3 L = float3(dot(wiWorld, T), dot(wiWorld, B), dot(wiWorld, N));
        if (V.z <= 1e-5 || abs(L.z) <= 1e-5) {
            return outEval;
        }

        float ax, ay, rough;
        getAnisoAlpha(ax, ay, rough);
        float3 baseCol = baseColor();
        float metallic = metallicW();
        float ior = iorV();
        float specW = specWeight();
        float transW = transmissionW();
        OpenPbrLobeProbabilities lp = computeLobeProbabilities(V.z, frontFace);

        if (L.z < 0.0) {
            // ---- Transmission hemisphere: rough dielectric BTDF only (delta lobe excluded) ----
            if (lp.trans <= 0.0 || lp.transDelta) {
                return outEval;
            }
            float pdfT;
            float ft = evalRoughTransmission(V, L, ax, ay, ior, frontFace, pdfT);
            // (transmission colour is a volume effect: Beer-Lambert in the integrators)
            float3 atten = upperLayerAttenuation(V.z, abs(L.z));
            outEval.f = ft * (1.0 - metallic) * transW * atten;
            outEval.pdf = lp.trans * pdfT;
            return outEval;
        }

        float3 H = normalize(V + L);
        float VdotH = max(dot(V, H), 1e-5);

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
        float F_diel_scalar = fresnelDielectricSided(VdotH, ior, frontFace) * specW;
        float3 F_diel = float3(F_diel_scalar);
        // Thin film, known limit: it only tints the single-scattering Fresnel of the DIELECTRIC
        // specular lobe. The metal lobe, the multiple-scattering term (F_avg_d), the albedos
        // used for the diffuse coupling / lobe selection (dielectricSpecAlbedo) and the
        // transmission keep the film-free Fresnel, so a film on a metal has no effect and the
        // energy the film adds to or removes from the reflection is not taken from the base.
        if (mat.absorptionAndThinFilm.w > 1e-4) {
            float3 irid = evalThinFilmIridescence(VdotH, mat.thinFilmParams.x, mat.thinFilmParams.y);
            F_diel = lerp(F_diel, clamp(F_diel * irid * 1.4, float3(0.0), float3(1.0)),
                          clamp(mat.absorptionAndThinFilm.w, 0.0, 1.0));
        }
        float F0_d = fresnelDielectric(1.0, ior);
        float F_avg_d = ((20.0 * F0_d + 1.0) / 21.0) * specW;
        float E_diel_o = dielectricSpecAlbedo(V.z, rough);
        float E_diel_i = dielectricSpecAlbedo(L.z, rough);
        float E_diel_avg = dielectricSpecAlbedoAvg(rough);

        float3 fSpecDiel = F_diel * specBase + float3(F_avg_d) * fMsTerm;
        float3 fDiff = evalEonDiffuse(baseCol, mat.diffuseAndSubsurface.x, V, L);
        float sssW = clamp(mat.diffuseAndSubsurface.z, 0.0, 1.0);
        if (sssW > 1e-4) {
            float3 fSss = evalSubsurfaceDiffuse(baseCol, mat.absorptionAndThinFilm.rgb,
                                                max(mat.diffuseAndSubsurface.w * kMetresPerUnit, 0.1),
                                                L.z, V.z);
            fDiff = lerp(fDiff, fSss, sssW);
        }
        // Reciprocal energy-conserving coupling: integral(fSpecDiel + fDiff * couple) = 1
        float diffCouple = (1.0 - E_diel_o) * (1.0 - E_diel_i) / max(1.0 - E_diel_avg, 1e-4);
        // Transmission takes its share of the light not reflected by the specular interface;
        // the remaining (1 - transW) feeds the diffuse base (consistent with sample()).
        float3 fDielectric = fSpecDiel + fDiff * clamp(diffCouple, 0.0, 1.0) * (1.0 - transW);

        float3 fBase = lerp(fDielectric, fMetal, metallic);

        // 3. Optional Coat layer (energy-conserving albedo-scaling over the base)
        float cw = coatW();
        float pdfCoat = 0.0;
        float3 fCoatTotal = float3(0.0);
        if (cw > 1e-4) {
            float coatR = coatRough();
            float coatA = coatR * coatR;
            float Dc = ggxD(H, coatA, coatA);
            float G2c = ggxG2(V, L, coatA, coatA);
            float G1c = ggxG1(V, coatA, coatA);
            float Fc = fresnelDielectric(VdotH, coatIor()) * cw;
            float E_co = ggxDirectionalAlbedoSingle(V.z, coatR);
            float E_ci = ggxDirectionalAlbedoSingle(L.z, coatR);
            float E_cavg = ggxAverageAlbedoSingle(coatR);
            float F0c = fresnelDielectric(1.0, coatIor());
            float Fc_avg = ((20.0 * F0c + 1.0) / 21.0) * cw;
            float fCoat = Fc * (Dc * G2c) / max(4.0 * V.z * L.z, 1e-7) +
                          Fc_avg * max(0.0, (1.0 - E_co) * (1.0 - E_ci)) /
                              max(kPi * max(1.0 - E_cavg, 1e-4), 1e-4);
            fCoatTotal = float3(fCoat);
            pdfCoat = (Dc * G1c) / max(4.0 * V.z, 1e-7);
        }

        // 4. Optional Fuzz / Sheen layer (energy-conserving grazing velvet)
        float fw = fuzzW();
        float3 fFuzzTotal = float3(0.0);
        if (fw > 1e-4) {
            float fuzzR = fuzzRough();
            float Df = charlieD(fuzzR, max(H.z, 0.0));
            // The lobe's directional albedo exceeds 1 at grazing views for low fuzz roughness:
            // it is renormalised there, so the lobe never reflects more than fuzzWeight.
            float fuzzNorm = 1.0 / max(fuzzDirectionalAlbedo(V.z, fuzzR), 1.0);
            float fFuzz = fw * fuzzNorm * Df / max(4.0 * (V.z + L.z - V.z * L.z), 1e-4);
            fFuzzTotal = mat.fuzzColorWeight.rgb * fFuzz;
        }

        // The fuzz sits on top of the coat: the coat lobe only gets what the fuzz lets through
        // (it was added in full, on top of the fuzz lobe). baseAtten includes the same factor.
        float3 baseAtten = upperLayerAttenuation(V.z, L.z);
        outEval.f = fFuzzTotal + fCoatTotal * fuzzTransmittance(V.z) + fBase * baseAtten;
        // Diffuse base share (frame data diffuse / specular split): the transmission hemisphere,
        // the specular, coat and fuzz lobes count as specular.
        outEval.fDiffuse = fDiff * (clamp(diffCouple, 0.0, 1.0) * (1.0 - transW) * (1.0 - metallic)) *
                           baseAtten;

        // Mixture pdf with the SAME discrete probabilities used by sample()
        float pdfSpec = (D * G1_V) / max(4.0 * V.z, 1e-7);
        float pdfDiff = L.z * kInvPi;
        outEval.pdf = lp.spec * pdfSpec + lp.coat * pdfCoat + lp.diff * pdfDiff;
        return outEval;
    }

    public BsdfEval eval(float3 woWorld, float3 wiWorld, float3 N, float3 T, float3 B) {
        return evalWithSide(woWorld, wiWorld, N, T, B, true);
    }

    // Mixture density of a direction (solid angle, non-delta lobes) — for MIS
    public float pdfWithSide(float3 woWorld, float3 wiWorld, float3 N, float3 T, float3 B,
                             bool frontFace) {
        return evalWithSide(woWorld, wiWorld, N, T, B, frontFace).pdf;
    }

    // Stochastic lobe selection (spec / coat / diffuse / transmission) with the shared
    // probabilities; the returned weight is f * |cos| / pdf_mixture for every non-delta lobe
    // (so sample() is exactly consistent with eval()), and throughput / p_trans for the Dirac
    // refraction of a smooth dielectric (isDelta = true).
    public BsdfSample sampleWithSide(float3 woWorld, float3 N, float3 T, float3 B, float2 u,
                                     float uLobe, bool frontFace) {
        BsdfSample s = makeInvalidBsdfSample(N);

        float3 V = float3(dot(woWorld, T), dot(woWorld, B), dot(woWorld, N));
        if (V.z <= 1e-5) {
            return s;
        }

        float ax, ay, rough;
        getAnisoAlpha(ax, ay, rough);
        float ior = iorV();
        OpenPbrLobeProbabilities lp = computeLobeProbabilities(V.z, frontFace);

        float3 L;
        float cSpec = lp.spec;
        float cCoat = cSpec + lp.coat;
        float cDiff = cCoat + lp.diff;
        if (uLobe < cSpec) {
            float3 H = sampleGgxVndf(V, ax, ay, u);
            L = reflect(-V, H);
        } else if (uLobe < cCoat) {
            float coatA = coatRough() * coatRough();
            float3 H = sampleGgxVndf(V, coatA, coatA, u);
            L = reflect(-V, H);
        } else if (uLobe < cDiff) {
            float dummyPdf;
            L = sampleCosineHemisphere(u, dummyPdf);
        } else {
            // Transmission lobe
            float etaRefract = frontFace ? (1.0 / ior) : ior; // eta_V / eta_L
            if (lp.transDelta) {
                float3 Lt = refract(-V, float3(0.0, 0.0, 1.0), etaRefract);
                if (dot(Lt, Lt) < 1e-8 || Lt.z >= -1e-5) {
                    return s; // total internal reflection: carried by the specular lobe
                }
                Lt = normalize(Lt);
                float F = fresnelDielectricSided(V.z, ior, frontFace) * specWeight();
                float3 throughput = (1.0 - F) * (1.0 - metallicW()) * transmissionW() *
                                    upperLayerAttenuation(V.z, abs(Lt.z));
                s.wi = normalize(T * Lt.x + B * Lt.y + N * Lt.z);
                s.isTransmission = true;
                s.isDelta = true;
                s.pdf = lp.trans;
                s.weight = throughput / max(lp.trans, 1e-6);
                return s;
            }
            float3 H = sampleGgxVndf(V, ax, ay, u);
            float3 Lt = refract(-V, H, etaRefract);
            if (dot(Lt, Lt) < 1e-8) {
                return s; // microfacet TIR: that energy is carried by the reflection lobes
            }
            L = normalize(Lt);
            if (L.z >= -1e-5) {
                return s; // transmission lobe only generates lower-hemisphere directions
            }
        }

        // Reflection lobes only generate upper-hemisphere directions (rejected otherwise), so the
        // mixture density used below is exact on each hemisphere.
        if (uLobe < cDiff && L.z <= 1e-5) {
            return s;
        }
        s.wi = normalize(T * L.x + B * L.y + N * L.z);
        s.isTransmission = (L.z < 0.0);
        BsdfEval e = evalWithSide(woWorld, s.wi, N, T, B, frontFace);
        s.pdf = e.pdf;
        s.weight = (e.pdf > 1e-7) ? (e.f * abs(L.z) / e.pdf) : float3(0.0);
        return s;
    }

    public BsdfSample sample(float3 woWorld, float3 N, float3 T, float3 B, float2 u, float uLobe) {
        return sampleWithSide(woWorld, N, T, B, u, uLobe, true);
    }

    // Approximate total directional albedo (reflection + transmission) for layering/denoisers:
    // metal = F82-free conductor albedo, dielectric = specular + (1 - specular) * (transmission
    // + diffuse base albedo); coat/fuzz attenuate the base.
    public float3 directionalAlbedo(float NdotV) {
        float ax, ay, rough;
        getAnisoAlpha(ax, ay, rough);
        float mu = clamp(NdotV, 1e-4, 1.0);
        float3 baseCol = baseColor();
        float metallic = metallicW();
        float transW = transmissionW();
        float E_spec = dielectricSpecAlbedo(mu, rough);
        float3 dielectric = float3(E_spec) + (1.0 - E_spec) * (transW + (1.0 - transW) * baseCol);
        float3 metal = metalAlbedo(mu, rough);
        float3 base = lerp(dielectric, metal, metallic);
        float E_coat = coatAlbedo(mu);
        float3 coated = float3(E_coat) + base * (1.0 - E_coat) * coatTint();
        // Fuzz on top (same albedo scaling as evalWithSide): its lobe reflects 1 - fuzzT
        float fuzzT = fuzzTransmittance(mu);
        return clamp(mat.fuzzColorWeight.rgb * (1.0 - fuzzT) + coated * fuzzT, float3(0.0), float3(1.0));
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
        res.fDiffuse = float3(0.0);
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
        BsdfSample s = makeInvalidBsdfSample(N);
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

// The samples of a case are drawn over several dispatches. One dispatch of every sample
// (a hundred threads of 65 536 samples each) is one submission of about two seconds on an
// RTX 3090, and Windows resets a card that does not answer for two seconds (TDR): the test lost
// the device. With samplesPerPass != 0 a dispatch draws that many samples per case, from a
// stream of its own (passIndex), and adds (sum, count) to outResults, which the host clears
// first and divides at the end. With samplesPerPass == 0 the dispatch is the one of before.
struct FurnacePushConstants {
    FurnaceTestCase* cases;
    float4* outResults; // rgb = hemispherical reflectance integral, w = valid sample ratio
    uint caseCount;
    uint passIndex;
    uint samplesPerPass;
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

    bool accumulate = furnacePc.samplesPerPass != 0u;
    uint Nsamp = accumulate ? furnacePc.samplesPerPass : max(tc.sampleCount, 1024u);
    float3 sum = float3(0.0);
    RngState rng = RngState(idx * 9781u + 1337u + furnacePc.passIndex * 0x9E3779B9u);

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

    if (accumulate) {
        furnacePc.outResults[idx] += float4(sum, float(Nsamp));
    } else {
        furnacePc.outResults[idx] = float4(sum / float(Nsamp), 1.0);
    }
}
