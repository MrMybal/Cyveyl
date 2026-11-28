module Sampling;

public static const float kPi = 3.14159265358979323846;
public static const float kInvPi = 0.31830988618379067154;
public static const float kTwoPi = 6.28318530717958647692;

public uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

public struct RngState {
    public uint state;

    public __init(uint seed) {
        state = pcgHash(seed);
    }

    public __init(uint2 pixel, uint frame, uint salt) {
        state = pcgHash(pixel.x * 1973u + pixel.y * 9277u + frame * 26699u + salt * 911u + 1u);
    }

    [mutating]
    public uint nextUint() {
        state = pcgHash(state);
        return state;
    }

    [mutating]
    public float nextFloat() {
        return float(nextUint() >> 8u) * (1.0 / 16777216.0);
    }

    [mutating]
    public float2 nextFloat2() {
        return float2(nextFloat(), nextFloat());
    }
};

// Duff et al. (2017) branchless orthonormal basis
public void buildOrthonormalBasis(float3 n, out float3 t, out float3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bb = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * bb, -s * n.x);
    b = float3(bb, s + n.y * n.y * a, -n.y);
}

public float3 sampleCosineHemisphere(float2 u, out float pdf) {
    float r = sqrt(max(0.0, u.x));
    float phi = kTwoPi * u.y;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u.x));
    pdf = z * kInvPi;
    return float3(x, y, z);
}

// Heitz (2018) GGX Visible Normal Distribution Function (VNDF) sampling in local shading space
public float3 sampleGgxVndf(float3 Ve, float ax, float ay, float2 u) {
    float3 Vh = normalize(float3(ax * Ve.x, ay * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = (lensq > 0.0) ? float3(-Vh.y, Vh.x, 0.0) * rsqrt(lensq) : float3(1.0, 0.0, 0.0);
    float3 T2 = cross(Vh, T1);

    float r = sqrt(clamp(u.x, 0.0, 0.999999));
    float phi = kTwoPi * u.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;

    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(ax * Nh.x, ay * Nh.y, max(0.0, Nh.z)));
}

public float powerHeuristic(float pdfA, float pdfB) {
    float a2 = pdfA * pdfA;
    float b2 = pdfB * pdfB;
    return a2 / max(a2 + b2, 1e-12);
}

public float balanceHeuristic(float pdfA, float pdfB) {
    return pdfA / max(pdfA + pdfB, 1e-12);
}
