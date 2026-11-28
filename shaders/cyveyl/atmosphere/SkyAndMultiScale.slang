module SkyAndMultiScale;

import cyveyl.common.Sampling;

// Matches cyveyl::scene::GpuSkyParams (80 bytes)
public struct GpuSkyParams {
    public float4 sunDirAndIntensity;    // xyz = normalized dir to sun, w = sun radiance
    public float4 zenithColorAndScale;   // rgb = zenith tint, w = sky intensity scale
    public float4 horizonColorAndGround; // rgb = horizon tint, w = ground albedo
    public float4 planetCenterAndRadius; // xyz = cam-rel planet center (m), w = planet radius (m)
    public float4 atmosphereParams;      // x = atm thickness, y = rayleighH, z = mieH, w = mieG
};

float2 intersectSphere(float3 ro, float3 rd, float3 center, float radius) {
    float3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float h = b * b - c;
    if (h < 0.0) {
        return float2(-1.0, -1.0);
    }
    h = sqrt(h);
    return float2(-b - h, -b + h);
}

float rayleighPhase(float cosTheta) {
    return (3.0 / (16.0 * kPi)) * (1.0 + cosTheta * cosTheta);
}

float henyeyGreensteinPhase(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    return (1.0 - g2) / (4.0 * kPi * pow(denom, 1.5));
}

// Physical sky-atmosphere + multi-scale planetary/space evaluation (Hillaire-inspired single scatter)
public float3 evaluatePhysicalSky(float3 rayDir, GpuSkyParams sky, bool multiScaleSpace) {
    float3 dir = normalize(rayDir);
    float3 sunDir = normalize(sky.sunDirAndIntensity.xyz);
    float sunCos = dot(dir, sunDir);

    if (!multiScaleSpace) {
        // Fast local-scale analytical physical sky + sun disk + horizon scattering
        float elev = clamp(dir.y, -1.0, 1.0);
        float t = pow(1.0 - max(elev, 0.0), 3.0);
        float3 skyCol = lerp(sky.zenithColorAndScale.rgb, sky.horizonColorAndGround.rgb, t);
        if (elev < 0.0) {
            float g = clamp(-elev * 4.0, 0.0, 1.0);
            skyCol = lerp(sky.horizonColorAndGround.rgb * 0.5,
                          float3(sky.horizonColorAndGround.w), g);
        }
        float mie = henyeyGreensteinPhase(sunCos, clamp(sky.atmosphereParams.w, 0.0, 0.92));
        float sunDisk = smoothstep(0.9992, 0.9998, sunCos) * 20.0;
        float3 sunContrib = float3(1.0, 0.95, 0.86) * (mie * 0.6 + sunDisk) *
                            max(sky.sunDirAndIntensity.w, 0.0) * 0.25;
        return max(float3(0.0), skyCol * sky.zenithColorAndScale.w + sunContrib);
    }

    // Multi-Scale LWC Planetary & Orbital Atmosphere Rendering
    // Convert meters -> kilometers inside ray-sphere math to prevent float32 overflow at orbital distances!
    float3 planetCenterKm = sky.planetCenterAndRadius.xyz * 1e-3;
    float planetRKm = max(sky.planetCenterAndRadius.w * 1e-3, 1.0);
    float atmHKm = max(sky.atmosphereParams.x * 1e-3, 1.0);
    float atmRKm = planetRKm + atmHKm;

    float2 atmHitKm = intersectSphere(float3(0.0), dir, planetCenterKm, atmRKm);
    float2 groundHitKm = intersectSphere(float3(0.0), dir, planetCenterKm, planetRKm);

    // Deep space starfield + sun disk when looking into space
    float3 starCell = floor(dir * 240.0);
    float starHash = frac(sin(dot(starCell, float3(12.9898, 78.233, 37.719))) * 43758.5453);
    float starBright = smoothstep(0.996, 1.0, starHash) * 0.85;
    float3 spaceRadiance = float3(0.002, 0.003, 0.006) + float3(starBright);
    float sunDisk = smoothstep(0.9994, 0.9999, sunCos) * 25.0 * max(sky.sunDirAndIntensity.w, 0.0);
    spaceRadiance += float3(1.0, 0.96, 0.90) * sunDisk;

    if (atmHitKm.y <= 0.0) {
        return spaceRadiance;
    }

    float tStartKm = max(0.0, atmHitKm.x);
    float tEndKm = (groundHitKm.x > 0.0) ? min(atmHitKm.y, groundHitKm.x) : atmHitKm.y;
    if (tEndKm <= tStartKm) {
        return spaceRadiance;
    }

    const int kSteps = 12;
    float dtKm = (tEndKm - tStartKm) / float(kSteps);
    float dtMeters = dtKm * 1000.0;
    float rayleighHKm = max(sky.atmosphereParams.y * 1e-3, 0.5);
    float mieHKm = max(sky.atmosphereParams.z * 1e-3, 0.2);
    float3 betaR = float3(5.8e-6, 13.5e-6, 33.1e-6);
    float3 betaM = float3(21e-6, 21e-6, 21e-6);

    float3 accumR = float3(0.0);
    float3 accumM = float3(0.0);
    float optDepthR = 0.0;
    float optDepthM = 0.0;

    for (int i = 0; i < kSteps; ++i) {
        float tKm = tStartKm + (float(i) + 0.5) * dtKm;
        float3 pKm = dir * tKm;
        float hKm = max(0.0, length(pKm - planetCenterKm) - planetRKm);
        float dR = exp(-hKm / rayleighHKm) * dtMeters;
        float dM = exp(-hKm / mieHKm) * dtMeters;
        optDepthR += dR;
        optDepthM += dM;

        // Shadow check against planet body for sunlit atmosphere rim
        float2 sunGround = intersectSphere(pKm, sunDir, planetCenterKm, planetRKm);
        if (sunGround.x > 0.0) {
            continue;
        }
        float2 sunAtm = intersectSphere(pKm, sunDir, planetCenterKm, atmRKm);
        float sunDistMeters = max(0.0, sunAtm.y) * 1000.0;
        float sunOptR = exp(-hKm / rayleighHKm) * sunDistMeters * 0.35;
        float sunOptM = exp(-hKm / mieHKm) * sunDistMeters * 0.35;

        float3 tau = betaR * (optDepthR + sunOptR) + betaM * 1.1 * (optDepthM + sunOptM);
        float3 atten = exp(-tau);
        accumR += atten * dR;
        accumM += atten * dM;
    }

    float phaseR = rayleighPhase(sunCos);
    float phaseM = henyeyGreensteinPhase(sunCos, clamp(sky.atmosphereParams.w, 0.0, 0.92));
    float3 inscatter = (accumR * betaR * phaseR + accumM * betaM * phaseM) *
                       max(sky.sunDirAndIntensity.w, 0.0) * 6.0;
    float3 transmittance = exp(-(betaR * optDepthR + betaM * 1.1 * optDepthM));

    float3 surfaceCol = spaceRadiance;
    if (groundHitKm.x > 0.0) {
        float3 hitPKm = dir * groundHitKm.x;
        float3 hitN = normalize(hitPKm - planetCenterKm);
        float ndotl = max(dot(hitN, sunDir), 0.0);
        // Procedural planetary continents, oceans & polar caps
        float band = 0.5 + 0.5 * sin(hitN.y * 8.0 + hitN.x * 5.0) * cos(hitN.z * 6.0);
        float polar = smoothstep(0.78, 0.92, abs(hitN.y));
        float3 landOcean = lerp(float3(0.05, 0.16, 0.38), float3(0.22, 0.34, 0.18), band);
        float3 planetAlbedo = lerp(landOcean, float3(0.85, 0.88, 0.92), polar);
        surfaceCol = planetAlbedo * (ndotl * max(sky.sunDirAndIntensity.w, 0.0) * kInvPi + 0.02);
    }

    return inscatter + surfaceCol * transmittance;
}

// Fast diffuse + specular hemispherical sky ambient approximation for Pure Raster IBL
public float3 evaluateSkyAmbientIrradiance(float3 N, GpuSkyParams sky) {
    float up = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    float3 skyTop = sky.zenithColorAndScale.rgb * sky.zenithColorAndScale.w;
    float3 skyHor = sky.horizonColorAndGround.rgb * sky.zenithColorAndScale.w;
    float3 ground = float3(sky.horizonColorAndGround.w) * sky.zenithColorAndScale.w;
    float3 lower = lerp(ground, skyHor * 0.7, clamp(up * 2.0, 0.0, 1.0));
    float3 upper = lerp(skyHor * 0.7, skyTop, clamp((up - 0.5) * 2.0, 0.0, 1.0));
    return (up < 0.5) ? lower : upper;
}
