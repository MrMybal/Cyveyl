module LightHistory;

import cyveyl.common.Lights;
import cyveyl.common.Sampling;
import cyveyl.common.Units;

// ===========================================================================================
// What happened to the lights since the frame that wrote the ReSTIR history.
//
// A reservoir keeps the index of a light and a point on it. Both are wrong once a light moved or
// left the list. The Renderer describes the changes here (src/renderer/LightHistory.cpp), and
// ONLY when there are some: the passes get a null pointer otherwise, take the path without any of
// this, and static lights cost nothing.
//
//  * The sample of the history follows its light (moveLightSample).
//  * The weight a sample leaves to the history depends on what the light was THEN: a lamp that
//    arrives, or comes out from behind a wall, owes nothing to frames that could not see it.
//  * Light that bounced is stored as a colour, which cannot follow anything: the history is
//    shortened in proportion to the change at the visible point (LightChange).
// ===========================================================================================

public static const uint kLightGone = 0xFFFFFFFFu;
static const uint kLightChangedBit = 0x80000000u;
// Longer lists are measured on this many lights, evenly spaced
static const uint kMeasuredLights = 64u;
// Error accepted from the age of the light that bounced, as a share of the lighting
static const float kBounceLag = 0.2;

// Mirrors LightHistoryGpu (src/renderer/LightHistory.h)
public struct GpuLightHistory {
    public GpuLight* previousLights; // the list of the history, relative to THIS frame's camera
    public uint* toCurrent;          // previous index -> index | kLightChangedBit, or kLightGone
    public uint* toPrevious;         // the inverse
    public uint2* changes;           // (previous index, index) of every light added, removed or
                                     // changed; kLightGone where it does not exist
    public uint previousCount;
    public uint changeCount;
};

public struct LightLink {
    public uint index;
    public bool exists;
    public bool changed; // moved, or another intensity, size...
};

LightLink decodeLink(uint v) {
    LightLink l;
    l.exists = v != kLightGone;
    l.changed = l.exists && (v & kLightChangedBit) != 0u;
    l.index = v & ~kLightChangedBit;
    return l;
}

public LightLink currentLight(GpuLightHistory h, uint previousIndex) {
    return decodeLink(previousIndex < h.previousCount ? h.toCurrent[previousIndex] : kLightGone);
}

public LightLink previousLight(GpuLightHistory h, uint index) {
    return decodeLink(h.toPrevious[index]);
}

// The point of `to` that corresponds to the point x of `from`, a light of the same type: same
// place on a rectangle, same side of a sphere, same offset from the axis of a sun. `stretch` is
// the area around it per area around x (1 for the lights without surface, and for the sun, whose
// samples have no density: LightSample.pdfArea).
public float3 moveLightSample(GpuLight from, GpuLight to, float3 x, out float stretch) {
    stretch = 1.0;
    uint t = lightType(to);
    if (t == kLightDirectional) {
        float3 a = normalize(from.posOrDirAndType.xyz);
        float3 b = normalize(to.posOrDirAndType.xyz);
        float3 aT, aB, bT, bB;
        buildOrthonormalBasis(a, aT, aB);
        buildOrthonormalBasis(b, bT, bB);
        float3 d = normalize(x);
        float tanFrom = max(from.radiusAndRange.x, 0.0);
        float scale = (tanFrom > 1e-5) ? max(to.radiusAndRange.x, 0.0) / tanFrom : 0.0;
        scale /= max(dot(d, a), 1e-3);
        return normalize(b + bT * (dot(d, aT) * scale) + bB * (dot(d, aB) * scale));
    }
    if (t == kLightAreaRect) {
        float3 c0, n0, r0, u0, c1, n1, r1, u1;
        rectLightFrame(from, c0, n0, r0, u0);
        rectLightFrame(to, c1, n1, r1, u1);
        float3 q = x - c0;
        stretch = (length(r1) * length(u1)) / max(length(r0) * length(u0), 1e-8);
        return c1 + r1 * (dot(q, r0) / dot(r0, r0)) + u1 * (dot(q, u0) / dot(u0, u0));
    }
    if (t == kLightAreaSphere) {
        float scale = sphereLightRadius(to) / sphereLightRadius(from);
        stretch = scale * scale;
        return to.posOrDirAndType.xyz + (x - from.posOrDirAndType.xyz) * scale;
    }
    return to.posOrDirAndType.xyz;
}

// Lighting that reaches P, without surface nor occluders (lightSelectionWeight)
public struct LightChange {
    public float current;
    public float previous;
    public float moved; // what changed: length of the differences, direction included

    // Share of the previous frame's samples that chose a light still worth as much
    public float keptShare() {
        return saturate(current / max(previous, 1e-20));
    }
    // Frames of light that bounced which may be mixed with this one
    public float bounceCap() {
        return kBounceLag * current / max(moved, 1e-20);
    }
};

float3 lightingVector(GpuLight l, float3 P) {
    float3 toLight = (lightType(l) == kLightDirectional) ? l.posOrDirAndType.xyz
                                                         : l.posOrDirAndType.xyz - P;
    return toLight * (lightSelectionWeight(l, P) / max(length(toLight), 1e-6));
}

public LightChange measureLightChange(GpuLightHistory h, GpuLight* lights, uint lightCount,
                                      float3 P) {
    LightChange c;
    c.current = 0.0;
    c.moved = 0.0;
    uint step = (lightCount + kMeasuredLights - 1u) / kMeasuredLights;
    for (uint i = 0u; i < lightCount; i += step) {
        c.current += lightSelectionWeight(lights[i], P) * float(step);
    }
    c.previous = c.current;
    step = (h.changeCount + kMeasuredLights - 1u) / kMeasuredLights;
    for (uint i = 0u; i < h.changeCount; i += step) {
        uint2 change = h.changes[i];
        float3 before = (change.x != kLightGone) ? lightingVector(h.previousLights[change.x], P)
                                                 : float3(0.0);
        float3 now = (change.y != kLightGone) ? lightingVector(lights[change.y], P) : float3(0.0);
        c.previous += (length(before) - length(now)) * float(step);
        c.moved += length(before - now) * float(step);
    }
    c.previous = max(c.previous, 0.0);
    return c;
}
