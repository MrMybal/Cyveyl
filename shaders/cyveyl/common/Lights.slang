module Lights;

import cyveyl.common.Sampling;
import cyveyl.common.Units;

// ===========================================================================================
// THE single light model of Cyveyl, shared by every render mode (raster resolve, clustered
// lights, hybrid, WBOIT, screen-space refraction, stereo, DDGI, ReSTIR DI, wavefront PT,
// RayQuery offline PT and hardware RT PT).
//
// Units / semantics (cyveyl::scene::LightDesc packed by GpuScene::syncToGpu). Positions, radii,
// ranges and rect half sizes are in world units (centimetres, see common/Units.slang); light
// intensities keep their SI photometric meaning, so every I / d^2 uses d^2 in square METRES.
//   Directional : color*intensity = irradiance E at normal incidence. Angular radius
//                 atan(radiusAndRange.x) -> soft shadows by sampling a uniform cone (still a
//                 "delta" light for MIS: BSDF rays never hit it; the sky's decorative sun disk
//                 is excluded from BSDF rays when NEE samples the sun, see SkyAndMultiScale).
//   Point       : color*intensity = radiant intensity I. Li = I * W(d) / d^2 (d in metres).
//   Spot        : point + smooth cone falloff smoothstep(cosOuter, cosInner, cos).
//   AreaSphere  : sphere of radius r with the SAME total intensity I as the equivalent point
//                 light: emitted radiance Le = I / (pi r^2), r in metres (one-sided, outward). Path tracers
//                 sample the visible cone (solid angle); raster uses the point approximation
//                 (exact for unoccluded, non-horizon-clipped receivers).
//   AreaRect    : color*intensity = emitted radiance Le, TWO-sided, half extents (x, z),
//                 roll w around the emitting normal (spot direction), see rectLightBasis().
//                 Raster: LTC; path
//                 tracers: uniform area sampling. Range fade evaluated at the rectangle centre.
//   W(d)        : physical-range window (UE4 style) saturate(1 - (d/range)^4)^2, the light's
//                 own range model shared with the clustered light culling. The former ad-hoc
//                 "+0.01" in the d^2 denominator is gone (it biased the reference).
// ===========================================================================================

// Matches cyveyl::scene::GpuLight (include/cyveyl/scene/Lights.h, 64 bytes, scalar layout)
public struct GpuLight {
    public float4 posOrDirAndType;   // xyz = cam-rel position or dir-to-light (directional), w = type
    public float4 colorAndIntensity; // rgb = color, w = intensity (see units above)
    public float4 radiusAndRange;    // x = radius | rect halfW, y = range, z = cosInner | rect halfH, w = cosOuter | rect roll
    public uint flags;               // bit0 = castShadows
    public uint shadowSlot;          // 0..3 into the local shadow atlas; kSunShadowSlot for the
                                     // directional light of the cascades; 0xFFFFFFFF: no map
    public uint spotDirXY;           // f16x2 (dx, dy): spot beam direction / rect emitting normal
    public uint spotDirZ;            // f16x2 (dz, 0)
};

public static const uint kLightDirectional = 0u;
public static const uint kLightPoint = 1u;
public static const uint kLightAreaSphere = 2u;
public static const uint kLightSpot = 3u;
public static const uint kLightAreaRect = 4u;

public static const uint kSunShadowSlot = 0u; // scene::ShadowMapLights::slotOf

public static const float kLightInfiniteDistance = 1e5 * kUnitsPerMetre; // 100 km
// Exact power/distance-proportional light selection up to this many lights (two O(n) passes);
// beyond it NEE falls back to uniform selection (ReSTIR DI is the many-light path).
public static const uint kLightExactSelectionMax = 64u;

public uint lightType(GpuLight l) {
    return uint(l.posOrDirAndType.w + 0.5);
}

public float3 lightColorIntensity(GpuLight l) {
    return max(l.colorAndIntensity.rgb, float3(0.0)) * max(l.colorAndIntensity.w, 0.0);
}

public bool lightIsArea(GpuLight l) {
    uint t = lightType(l);
    return t == kLightAreaSphere || t == kLightAreaRect;
}

// True when the light list holds a directional light NEE can pick (the sun, wherever it sits in
// the list: lights are packed in scene order, the sun is not necessarily lights[0]). The sky's
// decorative sun disk then duplicates it and must be left out of BSDF-sampled rays.
// O(count): call it only where the answer is needed (a sky miss after a non-delta bounce).
public bool lightsIncludeSun(GpuLight* lights, uint count) {
    for (uint i = 0u; i < count; ++i) {
        GpuLight l = lights[i];
        if (lightType(l) == kLightDirectional && any(lightColorIntensity(l) > float3(0.0))) {
            return true;
        }
    }
    return false;
}

// Spot beam direction / rect emitting normal (packed f16)
public float3 decodeLightAxis(GpuLight l) {
    float dx = f16tof32(l.spotDirXY & 0xFFFFu);
    float dy = f16tof32((l.spotDirXY >> 16u) & 0xFFFFu);
    float dz = f16tof32(l.spotDirZ & 0xFFFFu);
    float3 d = float3(dx, dy, dz);
    float len = length(d);
    return (len > 1e-4) ? (d / len) : -kWorldUp;
}

public float lightRangeWindow(float dist, float range) {
    float x = dist / max(range, 0.1 * kUnitsPerMetre);
    float x2 = x * x;
    float w = saturate(1.0 - x2 * x2);
    return w * w;
}

// Smooth cone falloff. wiToLight = unit direction from the shaded point toward the light.
public float spotConeFalloff(GpuLight l, float3 wiToLight) {
    float3 axis = decodeLightAxis(l);
    float cosAng = dot(-wiToLight, axis);
    float cosOuter = l.radiusAndRange.w;
    float cosInner = max(l.radiusAndRange.z, cosOuter + 1e-3);
    return smoothstep(cosOuter, cosInner, cosAng);
}

// Reference tangent basis of a rect light around its emitting normal (roll = 0). The roll is
// defined relative to the Duff basis of the normal expressed in the former Y-up axes: building
// it there and converting back keeps every (normal, roll) pair at exactly the same physical
// orientation as before the switch to Cyngine axes. Shared with the raster LTC evaluation.
public void rectLightBasis(float3 normal, out float3 t, out float3 b) {
    float3 tY;
    float3 bY;
    buildOrthonormalBasis(cyngineToYUp(normal), tY, bY);
    t = yUpToCyngine(tY);
    b = yUpToCyngine(bY);
}

// Rectangle frame (identical to the raster LTC evaluation)
public void rectLightFrame(GpuLight l, out float3 center, out float3 normal, out float3 halfRight,
                           out float3 halfUp) {
    center = l.posOrDirAndType.xyz;
    normal = decodeLightAxis(l);
    float3 bt;
    float3 bb;
    rectLightBasis(normal, bt, bb);
    float cr = cos(l.radiusAndRange.w);
    float sr = sin(l.radiusAndRange.w);
    halfRight = (bt * cr + bb * sr) * max(l.radiusAndRange.x, 0.05 * kUnitsPerMetre);
    halfUp = (-bt * sr + bb * cr) * max(l.radiusAndRange.z, 0.05 * kUnitsPerMetre);
}

public float sphereLightRadius(GpuLight l) {
    return max(l.radiusAndRange.x, 1e-3 * kUnitsPerMetre);
}

// Emitted radiance of an area light (before the range window). Sphere: Le = I / (pi r^2) with
// r^2 in square metres (I is an SI intensity).
public float3 areaLightRadiance(GpuLight l) {
    if (lightType(l) == kLightAreaSphere) {
        float r = sphereLightRadius(l);
        return lightColorIntensity(l) / (kPi * r * r * kSquareMetresPerSquareUnit);
    }
    return lightColorIntensity(l);
}

// -------------------------------------------------------------------------------------------
// Raster / analytic evaluation (no sampling): incident radiance for delta-like lights.
// Contribution = f(wo, wi) * cos(N, wi) * Li. AreaRect: far-field approximation (the main
// raster resolve uses LTC, path tracers sample the rectangle).
// -------------------------------------------------------------------------------------------
public struct LightIncidence {
    public float3 wi;
    public float dist;
    public float3 Li;
    public bool valid;
};

public LightIncidence evaluateLightIncidence(GpuLight l, float3 P) {
    LightIncidence r;
    r.wi = kWorldUp;
    r.dist = kLightInfiniteDistance;
    r.Li = float3(0.0);
    r.valid = false;
    uint t = lightType(l);
    if (t == kLightDirectional) {
        r.wi = normalize(l.posOrDirAndType.xyz);
        r.Li = lightColorIntensity(l);
        r.valid = true;
        return r;
    }
    float3 toL = l.posOrDirAndType.xyz - P;
    if (t == kLightAreaRect) {
        // Far-field approximation (two-sided emitter of radiance Le and area A seen from P as a
        // point of intensity Le A |cos_l|). The main raster resolve uses the LTC integral instead;
        // this is for secondary raster passes (WBOIT, refraction, stereo, DDGI probes).
        float3 c;
        float3 n;
        float3 hr;
        float3 hu;
        rectLightFrame(l, c, n, hr, hu);
        float d2r = dot(toL, toL);
        float dr = sqrt(max(d2r, 1e-12));
        r.wi = toL / max(dr, 1e-6);
        r.dist = dr;
        float area = 4.0 * length(hr) * length(hu);
        float cosL = abs(dot(n, -r.wi));
        r.Li = areaLightRadiance(l) * (area * cosL * lightRangeWindow(dr, l.radiusAndRange.y) /
                                       max(d2r, area));
        r.valid = any(r.Li > float3(0.0));
        return r;
    }
    float d2 = dot(toL, toL);
    float d = sqrt(max(d2, 1e-12));
    r.wi = toL / max(d, 1e-6);
    r.dist = d;
    // Point approximation I / d^2 with d^2 in square metres (sphere: never closer than r)
    float minD2 = (t == kLightAreaSphere)
                      ? sphereLightRadius(l) * sphereLightRadius(l) * kSquareMetresPerSquareUnit
                      : 1e-6;
    float atten = lightRangeWindow(d, l.radiusAndRange.y) / max(d2 * kSquareMetresPerSquareUnit, minD2);
    if (t == kLightSpot) {
        atten *= spotConeFalloff(l, r.wi);
    }
    r.Li = lightColorIntensity(l) * atten;
    r.valid = atten > 0.0;
    return r;
}

// -------------------------------------------------------------------------------------------
// Monte Carlo light sampling (path tracers, ReSTIR, DDGI, hybrid)
// -------------------------------------------------------------------------------------------
public struct LightSample {
    public float3 wi;       // unit direction from the shading point toward the sample
    public float dist;      // distance to the sampled point (kLightInfiniteDistance: directional)
    public float3 Li;       // incident radiance (area) or delta "radiance" (I W / d^2, E)
    public float pdf;       // solid-angle density (area lights); 1 for delta lights
    public float pdfArea;   // area-measure density (area lights); 1 for delta lights
    public float3 position; // sampled point (cam-rel); directional: the sampled direction
    public bool isDelta;
    public bool valid;
};

LightSample makeInvalidLightSample() {
    LightSample s;
    s.wi = kWorldUp;
    s.dist = 0.0;
    s.Li = float3(0.0);
    s.pdf = 0.0;
    s.pdfArea = 0.0;
    s.position = float3(0.0);
    s.isDelta = false;
    s.valid = false;
    return s;
}

// Uniform cone around axis (cosThetaMax given via oneMinusCos for precision)
float3 sampleUniformCone(float3 axis, float oneMinusCosMax, float2 u) {
    float oneMinusCos = u.x * oneMinusCosMax;
    float cosTheta = 1.0 - oneMinusCos;
    float sinTheta = sqrt(max(0.0, oneMinusCos * (2.0 - oneMinusCos)));
    float phi = kTwoPi * u.y;
    float3 t;
    float3 b;
    buildOrthonormalBasis(axis, t, b);
    return normalize(t * (cos(phi) * sinTheta) + b * (sin(phi) * sinTheta) + axis * cosTheta);
}

// Solid angle subtended by a sphere light from P: returns 1 - cos(thetaMax), 0 when inside.
public float sphereLightOneMinusCosMax(float3 toCenter, float r) {
    float d2 = dot(toCenter, toCenter);
    float r2 = r * r;
    if (d2 <= r2 * 1.0001) {
        return 0.0;
    }
    float sin2 = r2 / d2;
    float cosMax = sqrt(max(0.0, 1.0 - sin2));
    return sin2 / (1.0 + cosMax);
}

public LightSample sampleLight(GpuLight l, float3 P, float2 u) {
    LightSample s = makeInvalidLightSample();
    uint t = lightType(l);

    if (t == kLightDirectional) {
        float3 dir = normalize(l.posOrDirAndType.xyz);
        float tanR = max(l.radiusAndRange.x, 0.0);
        if (tanR > 1e-5) {
            float cosMax = rsqrt(1.0 + tanR * tanR);
            float oneMinusCos = (tanR * tanR) * cosMax * cosMax / (1.0 + cosMax);
            dir = sampleUniformCone(dir, oneMinusCos, u);
        }
        s.wi = dir;
        s.dist = kLightInfiniteDistance;
        s.Li = lightColorIntensity(l);
        s.pdf = 1.0;
        s.pdfArea = 1.0;
        s.position = dir;
        s.isDelta = true;
        s.valid = true;
        return s;
    }

    if (t == kLightAreaRect) {
        float3 c;
        float3 n;
        float3 hr;
        float3 hu;
        rectLightFrame(l, c, n, hr, hu);
        float3 pos = c + hr * (2.0 * u.x - 1.0) + hu * (2.0 * u.y - 1.0);
        float3 toL = pos - P;
        float d2 = dot(toL, toL);
        if (d2 < 1e-10) {
            return s;
        }
        float d = sqrt(d2);
        float3 wi = toL / d;
        float cosL = abs(dot(n, -wi)); // two-sided emitter
        if (cosL < 1e-6) {
            return s;
        }
        float area = 4.0 * length(hr) * length(hu);
        s.wi = wi;
        s.dist = d;
        s.Li = areaLightRadiance(l) * lightRangeWindow(length(c - P), l.radiusAndRange.y);
        s.pdfArea = 1.0 / max(area, 1e-8);
        s.pdf = s.pdfArea * d2 / cosL;
        s.position = pos;
        s.isDelta = false;
        s.valid = any(s.Li > float3(0.0));
        return s;
    }

    float3 toC = l.posOrDirAndType.xyz - P;
    float dc2 = dot(toC, toC);
    float dc = sqrt(max(dc2, 1e-12));

    if (t == kLightAreaSphere) {
        float r = sphereLightRadius(l);
        float oneMinusCosMax = sphereLightOneMinusCosMax(toC, r);
        if (oneMinusCosMax <= 0.0) {
            return s; // inside the emitter (outward-emitting surface): no contribution
        }
        float3 axis = toC / dc;
        float3 wi = sampleUniformCone(axis, oneMinusCosMax, u);
        // Distance to the visible sphere surface along wi
        float b = dot(toC, wi);
        float h = b * b - (dc2 - r * r);
        float tHit = b - sqrt(max(h, 0.0));
        tHit = max(tHit, 1e-5 * kUnitsPerMetre);
        float3 pos = P + wi * tHit;
        float3 nS = normalize(pos - l.posOrDirAndType.xyz);
        float cosL = max(dot(nS, -wi), 1e-6);
        s.wi = wi;
        s.dist = tHit;
        s.Li = areaLightRadiance(l) * lightRangeWindow(dc, l.radiusAndRange.y);
        s.pdf = 1.0 / (kTwoPi * oneMinusCosMax);
        s.pdfArea = s.pdf * cosL / max(tHit * tHit, 1e-12);
        s.position = pos;
        s.isDelta = false;
        s.valid = any(s.Li > float3(0.0));
        return s;
    }

    // Point / Spot (delta): I W / d^2, d^2 in square metres
    float3 wi = toC / max(dc, 1e-6);
    float atten = lightRangeWindow(dc, l.radiusAndRange.y) / max(dc2 * kSquareMetresPerSquareUnit, 1e-6);
    if (t == kLightSpot) {
        atten *= spotConeFalloff(l, wi);
    }
    s.wi = wi;
    s.dist = dc;
    s.Li = lightColorIntensity(l) * atten;
    s.pdf = 1.0;
    s.pdfArea = 1.0;
    s.position = l.posOrDirAndType.xyz;
    s.isDelta = true;
    s.valid = atten > 0.0;
    return s;
}

// Re-evaluates a stored light sample (ReSTIR reuse) from another shading point P.
// samplePos = LightSample.position. Returns the area-measure integrand factor LiG such that the
// unshadowed contribution is f * cos * LiG / pdfArea (area lights: Le |cos_l| / d^2;
// delta lights: the same Li as sampleLight; directional: samplePos is the direction).
public bool evaluateLightAtSamplePoint(GpuLight l, float3 P, float3 samplePos, out float3 wi,
                                       out float dist, out float3 LiG) {
    wi = kWorldUp;
    dist = 0.0;
    LiG = float3(0.0);
    uint t = lightType(l);
    if (t == kLightDirectional) {
        wi = normalize(samplePos);
        dist = kLightInfiniteDistance;
        LiG = lightColorIntensity(l);
        return true;
    }
    float3 toL = samplePos - P;
    float d2 = dot(toL, toL);
    if (d2 < 1e-10) {
        return false;
    }
    float d = sqrt(d2);
    wi = toL / d;
    dist = d;
    if (t == kLightAreaRect) {
        float3 n = decodeLightAxis(l);
        float cosL = abs(dot(n, -wi));
        LiG = areaLightRadiance(l) * lightRangeWindow(length(l.posOrDirAndType.xyz - P), l.radiusAndRange.y) *
              (cosL / d2);
        return cosL > 1e-6;
    }
    if (t == kLightAreaSphere) {
        float3 nS = normalize(samplePos - l.posOrDirAndType.xyz);
        float cosL = dot(nS, -wi); // one-sided (outward)
        if (cosL <= 1e-6) {
            return false;
        }
        LiG = areaLightRadiance(l) * lightRangeWindow(length(l.posOrDirAndType.xyz - P), l.radiusAndRange.y) *
              (cosL / d2);
        return true;
    }
    float atten = lightRangeWindow(d, l.radiusAndRange.y) / max(d2 * kSquareMetresPerSquareUnit, 1e-6);
    if (t == kLightSpot) {
        atten *= spotConeFalloff(l, wi);
    }
    LiG = lightColorIntensity(l) * atten;
    return atten > 0.0;
}

// Analytic ray intersection with an area light (MIS for BSDF-sampled rays). Returns the
// emitted radiance seen along dir and the solid-angle density with which sampleLight() would
// have produced dir from P.
public bool intersectAreaLight(GpuLight l, float3 P, float3 dir, float tMax, out float tHit,
                               out float3 Le, out float pdfSolidAngle) {
    tHit = tMax;
    Le = float3(0.0);
    pdfSolidAngle = 0.0;
    uint t = lightType(l);
    if (t == kLightAreaSphere) {
        float r = sphereLightRadius(l);
        float3 toC = l.posOrDirAndType.xyz - P;
        float oneMinusCosMax = sphereLightOneMinusCosMax(toC, r);
        if (oneMinusCosMax <= 0.0) {
            return false;
        }
        float b = dot(toC, dir);
        float h = b * b - (dot(toC, toC) - r * r);
        if (h < 0.0) {
            return false;
        }
        float th = b - sqrt(h);
        if (th <= 1e-5 * kUnitsPerMetre || th >= tMax) {
            return false;
        }
        tHit = th;
        Le = areaLightRadiance(l) * lightRangeWindow(length(toC), l.radiusAndRange.y);
        pdfSolidAngle = 1.0 / (kTwoPi * oneMinusCosMax);
        return true;
    }
    if (t == kLightAreaRect) {
        float3 c;
        float3 n;
        float3 hr;
        float3 hu;
        rectLightFrame(l, c, n, hr, hu);
        float denom = dot(n, dir);
        if (abs(denom) < 1e-7) {
            return false;
        }
        float th = dot(c - P, n) / denom;
        if (th <= 1e-5 * kUnitsPerMetre || th >= tMax) {
            return false;
        }
        float3 q = P + dir * th - c;
        float hrl2 = dot(hr, hr);
        float hul2 = dot(hu, hu);
        if (abs(dot(q, hr)) > hrl2 || abs(dot(q, hu)) > hul2) {
            return false;
        }
        float area = 4.0 * sqrt(hrl2) * sqrt(hul2);
        float cosL = abs(denom);
        tHit = th;
        Le = areaLightRadiance(l) * lightRangeWindow(length(c - P), l.radiusAndRange.y);
        pdfSolidAngle = (th * th) / max(cosL * area, 1e-12);
        return true;
    }
    return false;
}

// -------------------------------------------------------------------------------------------
// Light selection (NEE): probability proportional to an unoccluded, BSDF-agnostic estimate of
// each light's contribution at P. Every light that can contribute has a strictly positive weight,
// so the estimator stays unbiased.
// -------------------------------------------------------------------------------------------
public float lightSelectionWeight(GpuLight l, float3 P) {
    uint t = lightType(l);
    float3 ci = lightColorIntensity(l);
    float lum = max(dot(ci, float3(0.2126, 0.7152, 0.0722)), 0.0);
    if (lum <= 0.0) {
        return 0.0;
    }
    if (t == kLightDirectional) {
        return lum;
    }
    float3 toC = l.posOrDirAndType.xyz - P;
    float d2 = dot(toC, toC);
    float d = sqrt(d2);
    float window = lightRangeWindow(d, l.radiusAndRange.y);
    if (t == kLightAreaRect) {
        float3 c;
        float3 n;
        float3 hr;
        float3 hu;
        rectLightFrame(l, c, n, hr, hu);
        float area = 4.0 * length(hr) * length(hu);
        return lum * area * window / max(d2, area);
    }
    // Point-like lights: I / d^2 with d^2 in square metres (same scale as their contribution)
    if (t == kLightAreaSphere) {
        float r = sphereLightRadius(l);
        return lum * window / max(d2 * kSquareMetresPerSquareUnit, r * r * kSquareMetresPerSquareUnit);
    }
    float w = lum * window / max(d2 * kSquareMetresPerSquareUnit, 1e-6);
    if (t == kLightSpot) {
        w *= spotConeFalloff(l, toC / max(d, 1e-6));
    }
    return w;
}

// Selects one light; returns its index (0xFFFFFFFF when nothing can contribute) and the
// discrete probability. totalWeight is kept for lightSelectionPmf() (MIS of BSDF hits).
public uint selectLight(GpuLight* lights, uint count, float3 P, float u, out float pmf,
                        out float totalWeight) {
    pmf = 0.0;
    totalWeight = -1.0;
    if (count == 0u) {
        return 0xFFFFFFFFu;
    }
    if (count > kLightExactSelectionMax) {
        pmf = 1.0 / float(count);
        return min(uint(u * float(count)), count - 1u);
    }
    float total = 0.0;
    for (uint i = 0u; i < count; ++i) {
        total += lightSelectionWeight(lights[i], P);
    }
    totalWeight = total;
    if (!(total > 0.0)) {
        return 0xFFFFFFFFu;
    }
    float target = u * total;
    float running = 0.0;
    uint chosen = 0xFFFFFFFFu;
    float chosenW = 0.0;
    for (uint i = 0u; i < count; ++i) {
        float w = lightSelectionWeight(lights[i], P);
        if (w > 0.0) {
            chosen = i;
            chosenW = w;
            running += w;
            if (target < running) {
                break;
            }
        }
    }
    pmf = (chosen != 0xFFFFFFFFu) ? (chosenW / total) : 0.0;
    return chosen;
}

public float lightSelectionPmf(GpuLight* lights, uint count, float3 P, uint index,
                               float totalWeight) {
    if (count == 0u || index >= count) {
        return 0.0;
    }
    if (count > kLightExactSelectionMax) {
        return 1.0 / float(count);
    }
    if (!(totalWeight > 0.0)) {
        return 0.0;
    }
    return lightSelectionWeight(lights[index], P) / totalWeight;
}
