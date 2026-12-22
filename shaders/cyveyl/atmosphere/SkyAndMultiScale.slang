module SkyAndMultiScale;

import cyveyl.common.Bindless;
import cyveyl.common.Sampling;
import cyveyl.common.Units;

// Matches cyveyl::scene::GpuSkyParams (112 bytes)
public struct GpuSkyParams {
    public float4 sunDirAndIntensity;    // xyz = normalized dir to sun, w = sun radiance
    public float4 zenithColorAndScale;   // rgb = zenith tint, w = sky intensity scale
    public float4 horizonColorAndGround; // rgb = horizon tint, w = ground albedo
    // xyz = cam-rel planet center (cm), w = planet radius (cm); the altitude of the camera is in
    // iblParams.w, computed in 64 bits: 32 bits lose it in the size of a planet
    public float4 planetCenterAndRadius;
    public float4 atmosphereParams;      // x = atm thickness, y = rayleighH, z = mieH (cm), w = mieG
    public uint iblEnvSampledIndex;      // equirectangular HDR environment (0xFFFFFFFF = procedural sky)
    public uint iblIrradianceSampledIndex;
    public uint iblSpecularSampledIndex;
    public uint iblSamplerIndex;
    public float4 iblParams; // x = intensity, y = maxSpecularMip, z = rotationRad (about up), w = altitude (cm)
};

// Lat-long environment images are authored Y-up: the Cyngine direction is converted to the
// image frame first, then rotated about the image's vertical axis (= world up) by rotRad.
float2 skyDirToEquirectUv(float3 dir, float rotRad) {
    float3 d = cyngineToYUp(normalize(dir));
    float c = cos(rotRad);
    float s = sin(rotRad);
    float3 dr = float3(d.x * c - d.z * s, d.y, d.x * s + d.z * c);
    float u = atan2(dr.z, dr.x) / (2.0 * kPi) + 0.5;
    float v = acos(clamp(dr.y, -1.0, 1.0)) / kPi;
    return float2(u, v);
}

// Where a ray enters and leaves a sphere, (-1, -1) when it misses it. b = dot(origin - center,
// direction); c = |origin - center|^2 - radius^2, which the caller gives: near the surface of a
// planet the difference of the two squares is only rounding (4 km^2 for the Earth). Neither root is
// a difference of two close numbers.
float2 intersectSphere(float b, float c) {
    float h = b * b - c;
    if (h < 0.0) {
        return float2(-1.0, -1.0);
    }
    float far = (b > 0.0) ? -b - sqrt(h) : -b + sqrt(h);
    float near = (far != 0.0) ? c / far : 0.0;
    return float2(min(near, far), max(near, far));
}

public float rayleighPhase(float cosTheta) {
    return (3.0 / (16.0 * kPi)) * (1.0 + cosTheta * cosTheta);
}

public float henyeyGreensteinPhase(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    return (1.0 - g2) / (4.0 * kPi * pow(denom, 1.5));
}

float hash31(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float valueNoise3D(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + float3(0, 0, 0));
    float n100 = hash31(i + float3(1, 0, 0));
    float n010 = hash31(i + float3(0, 1, 0));
    float n110 = hash31(i + float3(1, 1, 0));
    float n001 = hash31(i + float3(0, 0, 1));
    float n101 = hash31(i + float3(1, 0, 1));
    float n011 = hash31(i + float3(0, 1, 1));
    float n111 = hash31(i + float3(1, 1, 1));
    float nx00 = lerp(n000, n100, f.x);
    float nx10 = lerp(n010, n110, f.x);
    float nx01 = lerp(n001, n101, f.x);
    float nx11 = lerp(n011, n111, f.x);
    float nxy0 = lerp(nx00, nx10, f.y);
    float nxy1 = lerp(nx01, nx11, f.y);
    return lerp(nxy0, nxy1, f.z);
}

public float fbm3D(float3 p) {
    float sum = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; ++i) {
        sum += amp * valueNoise3D(p);
        p = p * 2.03 + float3(13.1, 7.7, 5.3);
        amp *= 0.5;
    }
    return sum;
}

// Physically-based volumetric clouds layer (1.5 km - 3.8 km) coupled to GpuSkyParams
// Returns float4(inscatteredRadiance.rgb, transmittance)
public float4 evaluateVolumetricClouds(float3 rayDir, GpuSkyParams sky, float coverage) {
    float3 dir = normalize(rayDir);
    if (dir.z <= 0.025 || coverage <= 0.01) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float3 sunDir = normalize(sky.sunDirAndIntensity.xyz);
    float sunCos = dot(dir, sunDir);
    float phase = lerp(henyeyGreensteinPhase(sunCos, -0.25),
                       henyeyGreensteinPhase(sunCos, 0.72), 0.72);

    const float cloudBottomKm = 1.5;
    const float cloudTopKm = 3.8;
    float tStart = cloudBottomKm / dir.z;
    float tEnd = min(cloudTopKm / dir.z, 45.0);
    if (tEnd <= tStart) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    const int kSteps = 12;
    float dt = (tEnd - tStart) / float(kSteps);
    float transmittance = 1.0;
    float3 accumLight = float3(0.0);
    float3 sunColor = float3(1.0, 0.96, 0.88) * max(sky.sunDirAndIntensity.w, 0.5) * 1.6;
    float3 ambientSky = lerp(sky.horizonColorAndGround.rgb, sky.zenithColorAndScale.rgb, 0.5) *
                        sky.zenithColorAndScale.w * 0.45;

    for (int i = 0; i < kSteps; ++i) {
        float t = tStart + (float(i) + 0.5) * dt;
        float3 pKm = dir * t;
        float hNorm = saturate((pKm.z - cloudBottomKm) / (cloudTopKm - cloudBottomKm));
        float heightProfile = smoothstep(0.0, 0.22, hNorm) * (1.0 - smoothstep(0.68, 1.0, hNorm));
        // Noise field sampled in the former Y-up axes: identical cloud shapes after the frame switch
        float n = fbm3D(cyngineToYUp(pKm) * 0.35 + float3(0.7, 0.0, 1.3));
        float density = saturate((n - (1.0 - clamp(coverage, 0.0, 0.95))) * 3.2) * heightProfile;
        if (density > 1e-4) {
            // Coarse shadow step toward sun for self-shadowing & Beer-Powder silver lining
            float3 sunSampleP = pKm + sunDir * 0.75;
            float sunN = fbm3D(cyngineToYUp(sunSampleP) * 0.35 + float3(0.7, 0.0, 1.3));
            float sunDens = saturate((sunN - (1.0 - clamp(coverage, 0.0, 0.95))) * 3.2);
            float opticalSun = sunDens * 2.2;
            float beerPowder = exp(-opticalSun) * (1.0 - 0.65 * exp(-opticalSun * 2.0));

            float sigmaT = density * 1.45;
            float stepTrans = exp(-sigmaT * dt);
            float3 scatter = sunColor * (beerPowder * phase * 2.5 + 0.12) +
                             ambientSky * (0.4 + 0.6 * hNorm);
            accumLight += transmittance * scatter * (1.0 - stepTrans);
            transmittance *= stepTrans;
            if (transmittance < 0.02) {
                transmittance = 0.0;
                break;
            }
        }
    }

    // Smooth horizon aerial fade
    float horizonFade = smoothstep(0.025, 0.14, dir.z);
    return float4(accumLight * horizonFade, lerp(1.0, transmittance, horizonFade));
}

// Physical sky-atmosphere + multi-scale planetary/space evaluation (Hillaire-inspired single scatter)
// includeSunDisk = false removes the decorative sun disk: path tracers that sample the sun as the
// directional NEE light must not add it again to BSDF-sampled rays (double counting).
public float3 evaluatePhysicalSky(float3 rayDir, GpuSkyParams sky, bool multiScaleSpace) {
    return evaluatePhysicalSkyEx(rayDir, sky, multiScaleSpace, true);
}

public float3 evaluatePhysicalSkyEx(float3 rayDir, GpuSkyParams sky, bool multiScaleSpace,
                                    bool includeSunDisk) {
    float sunDiskScale = includeSunDisk ? 1.0 : 0.0;
    float3 dir = normalize(rayDir);
    float3 sunDir = normalize(sky.sunDirAndIntensity.xyz);
    float sunCos = dot(dir, sunDir);

    if (!multiScaleSpace) {
        // Fast local-scale analytical physical sky + sun disk + horizon scattering
        float elev = clamp(dir.z, -1.0, 1.0);
        float t = pow(1.0 - max(elev, 0.0), 3.0);
        float3 skyCol = lerp(sky.zenithColorAndScale.rgb, sky.horizonColorAndGround.rgb, t);
        if (elev < 0.0) {
            float g = clamp(-elev * 4.0, 0.0, 1.0);
            skyCol = lerp(sky.horizonColorAndGround.rgb * 0.5,
                          float3(sky.horizonColorAndGround.w), g);
        }
        float mie = henyeyGreensteinPhase(sunCos, clamp(sky.atmosphereParams.w, 0.0, 0.92));
        float sunDisk = smoothstep(0.9992, 0.9998, sunCos) * 20.0 * sunDiskScale;
        float3 sunContrib = float3(1.0, 0.95, 0.86) * (mie * 0.6 + sunDisk) *
                            max(sky.sunDirAndIntensity.w, 0.0) * 0.25;
        return max(float3(0.0), skyCol * sky.zenithColorAndScale.w + sunContrib);
    }

    // Multi-Scale LWC Planetary & Orbital Atmosphere Rendering
    // Convert world units (cm) -> kilometers inside ray-sphere math to prevent float32 overflow at
    // orbital distances! Scattering coefficients stay per metre (dtMeters below).
    float3 planetCenterKm = sky.planetCenterAndRadius.xyz * kKilometresPerUnit;
    float planetRKm = max(sky.planetCenterAndRadius.w * kKilometresPerUnit, 1.0);
    float atmHKm = max(sky.atmosphereParams.x * kKilometresPerUnit, 1.0);
    float altitudeKm = sky.iblParams.w * kKilometresPerUnit;

    // |p - center|^2 - radius^2 for the ground, at the camera; the top of the atmosphere is
    // `atmC` below
    float groundC = altitudeKm * (2.0 * planetRKm + altitudeKm);
    float atmC = atmHKm * (2.0 * planetRKm + atmHKm);
    float viewB = -dot(planetCenterKm, dir);
    float2 atmHitKm = intersectSphere(viewB, groundC - atmC);
    float2 groundHitKm = intersectSphere(viewB, groundC);

    // Deep space starfield + sun disk when looking into space
    // Hashed in the former axes: the same star field as before.
    float3 starCell = floor(cyngineToYUp(dir) * 240.0);
    float starHash = frac(sin(dot(starCell, float3(12.9898, 78.233, 37.719))) * 43758.5453);
    float starBright = smoothstep(0.996, 1.0, starHash) * 0.85;
    float3 spaceRadiance = float3(0.002, 0.003, 0.006) + float3(starBright);
    float sunDisk = smoothstep(0.9994, 0.9999, sunCos) * 25.0 * max(sky.sunDirAndIntensity.w, 0.0) *
                    sunDiskScale;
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
    float rayleighHKm = max(sky.atmosphereParams.y * kKilometresPerUnit, 0.5);
    float mieHKm = max(sky.atmosphereParams.z * kKilometresPerUnit, 0.2);
    float3 betaR = float3(5.8e-6, 13.5e-6, 33.1e-6);
    float3 betaM = float3(21e-6, 21e-6, 21e-6);

    float3 accumR = float3(0.0);
    float3 accumM = float3(0.0);
    float optDepthR = 0.0;
    float optDepthM = 0.0;

    for (int i = 0; i < kSteps; ++i) {
        float tKm = tStartKm + (float(i) + 0.5) * dtKm;
        float3 pKm = dir * tKm;
        float c = max(0.0, groundC + tKm * (2.0 * viewB + tKm));
        float hKm = c / (planetRKm + sqrt(planetRKm * planetRKm + c)); // altitude of the point
        float dR = exp(-hKm / rayleighHKm) * dtMeters;
        float dM = exp(-hKm / mieHKm) * dtMeters;
        optDepthR += dR;
        optDepthM += dM;

        // Shadow check against planet body for sunlit atmosphere rim
        float sunB = dot(pKm - planetCenterKm, sunDir);
        if (intersectSphere(sunB, c).y > 0.0) {
            continue;
        }
        float2 sunAtm = intersectSphere(sunB, c - atmC);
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
        // Procedural planetary continents, oceans & polar caps (pattern defined in the former
        // Y-up axes so it is unchanged; the poles are along the vertical axis)
        float3 hitNY = cyngineToYUp(hitN);
        float band = 0.5 + 0.5 * sin(hitNY.y * 8.0 + hitNY.x * 5.0) * cos(hitNY.z * 6.0);
        float polar = smoothstep(0.78, 0.92, abs(hitN.z));
        float3 landOcean = lerp(float3(0.05, 0.16, 0.38), float3(0.22, 0.34, 0.18), band);
        float3 planetAlbedo = lerp(landOcean, float3(0.85, 0.88, 0.92), polar);
        surfaceCol = planetAlbedo * (ndotl * max(sky.sunDirAndIntensity.w, 0.0) * kInvPi + 0.02);
    }

    return inscatter + surfaceCol * transmittance;
}

// Physical sky + optional coupled volumetric clouds layer (or HDRI environment when bound)
public float3 evaluatePhysicalSkyWithClouds(float3 rayDir, GpuSkyParams sky, bool multiScaleSpace,
                                            float cloudCoverage) {
    return evaluatePhysicalSkyWithCloudsEx(rayDir, sky, multiScaleSpace, cloudCoverage, true);
}

public float3 evaluatePhysicalSkyWithCloudsEx(float3 rayDir, GpuSkyParams sky, bool multiScaleSpace,
                                              float cloudCoverage, bool includeSunDisk) {
    if (!multiScaleSpace && sky.iblEnvSampledIndex != 0xFFFFFFFFu &&
        sky.iblSamplerIndex != 0xFFFFFFFFu) {
        float2 uv = skyDirToEquirectUv(rayDir, sky.iblParams.z);
        float3 envCol = gSampledTextures[NonUniformResourceIndex(sky.iblEnvSampledIndex)]
                            .SampleLevel(gSamplers[NonUniformResourceIndex(sky.iblSamplerIndex)],
                                         uv, 0.0)
                            .rgb;
        return max(float3(0.0), envCol * max(sky.iblParams.x, 0.0));
    }
    float3 baseSky = evaluatePhysicalSkyEx(rayDir, sky, multiScaleSpace, includeSunDisk);
    if (cloudCoverage > 0.01 && !multiScaleSpace) {
        float4 clouds = evaluateVolumetricClouds(rayDir, sky, cloudCoverage);
        return baseSky * clouds.a + clouds.rgb;
    }
    return baseSky;
}

// Diffuse irradiance IBL (samples prefiltered HDRI irradiance map when bound, else sky approximation)
public float3 evaluateSkyAmbientIrradiance(float3 N, GpuSkyParams sky) {
    if (sky.iblIrradianceSampledIndex != 0xFFFFFFFFu && sky.iblSamplerIndex != 0xFFFFFFFFu) {
        float2 uv = skyDirToEquirectUv(N, sky.iblParams.z);
        float3 irr = gSampledTextures[NonUniformResourceIndex(sky.iblIrradianceSampledIndex)]
                         .SampleLevel(gSamplers[NonUniformResourceIndex(sky.iblSamplerIndex)], uv,
                                      0.0)
                         .rgb;
        return max(float3(0.0), irr * max(sky.iblParams.x, 0.0));
    }
    float up = clamp(N.z * 0.5 + 0.5, 0.0, 1.0);
    float3 skyTop = sky.zenithColorAndScale.rgb * sky.zenithColorAndScale.w;
    float3 skyHor = sky.horizonColorAndGround.rgb * sky.zenithColorAndScale.w;
    float3 ground = float3(sky.horizonColorAndGround.w) * sky.zenithColorAndScale.w;
    float3 lower = lerp(ground, skyHor * 0.7, clamp(up * 2.0, 0.0, 1.0));
    float3 upper = lerp(skyHor * 0.7, skyTop, clamp((up - 0.5) * 2.0, 0.0, 1.0));
    return (up < 0.5) ? lower : upper;
}

// Prefiltered GGX Specular IBL (uses mip-chain prefiltered HDRI when bound, else sky+clouds fallback)
public float3 evaluateIblSpecular(float3 R, float roughness, GpuSkyParams sky, bool multiScaleSpace,
                                  float cloudCoverage) {
    if (!multiScaleSpace && sky.iblSpecularSampledIndex != 0xFFFFFFFFu &&
        sky.iblSamplerIndex != 0xFFFFFFFFu) {
        float2 uv = skyDirToEquirectUv(R, sky.iblParams.z);
        float mip = clamp(roughness, 0.0, 1.0) * max(sky.iblParams.y, 0.0);
        float3 spec = gSampledTextures[NonUniformResourceIndex(sky.iblSpecularSampledIndex)]
                          .SampleLevel(gSamplers[NonUniformResourceIndex(sky.iblSamplerIndex)], uv,
                                       mip)
                          .rgb;
        return max(float3(0.0), spec * max(sky.iblParams.x, 0.0));
    }
    float3 reflSky = evaluatePhysicalSkyWithClouds(R, sky, multiScaleSpace, cloudCoverage);
    float3 irr = evaluateSkyAmbientIrradiance(R, sky);
    return lerp(reflSky, irr, roughness * roughness);
}
