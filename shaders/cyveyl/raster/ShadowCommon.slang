module ShadowCommon;

// Shadow-map helpers shared by every consumer of the directional cascades / VSM clipmaps and of
// the local light atlas (OpaqueShading, VirtualShadowMap, VolumetricFog): cascade selection by
// box containment and biases proportional to the world size of a shadow texel.
//
// Everything is derived from the light view-projection itself, so the consumers cannot disagree
// with the matrices the shadow maps were rendered with.
import cyveyl.common.Camera;

public static const uint kShadowCascadeCount = 4u;

// Receiver offset along its normal, in shadow texels (scaled by sin(N, L)): a planar receiver
// seen through a 3x3 kernel differs from the stored depth by up to sqrt(2) texels * tan.
public static const float kShadowNormalOffsetTexels = 2.0;
// Constant depth bias, in shadow texels of world distance along the light axis.
public static const float kShadowDepthBiasTexels = 1.5;

// Whether a sphere can put something in the map of a light, cascade or perspective: it touches the
// four sides of the volume and is not beyond the far plane. In front of the near plane it still
// shadows (see "pancaking" in Shadows.slang).
public bool shadowViewTouchesSphere(Mat4Col vp, float3 center, float radius) {
    float4 c = mulMat4(vp, float4(center, 1.0));
    float3 gx = float3(vp.c0.x, vp.c1.x, vp.c2.x);
    float3 gy = float3(vp.c0.y, vp.c1.y, vp.c2.y);
    float3 gz = float3(vp.c0.z, vp.c1.z, vp.c2.z);
    float3 gw = float3(vp.c0.w, vp.c1.w, vp.c2.w);
    return c.w + c.x >= -radius * length(gw + gx) && c.w - c.x >= -radius * length(gw - gx) &&
           c.w + c.y >= -radius * length(gw + gy) && c.w - c.y >= -radius * length(gw - gy) &&
           c.z >= -radius * length(gz);
}

// ---- Orthographic (directional) projections: clip.w == 1 -----------------------------------

// World size (cm) of one texel of a tileRes x tileRes map covering the cascade box
// (|d ndc.x / d world| = 2 / box width).
public float orthoShadowTexelWorld(Mat4Col vp, float tileRes) {
    float scale = max(length(float3(vp.c0.x, vp.c1.x, vp.c2.x)),
                      length(float3(vp.c0.y, vp.c1.y, vp.c2.y)));
    return 2.0 / max(scale * tileRes, 1e-12);
}

// Reversed-Z depth per world unit along the light axis: 1 / (far - near).
public float orthoShadowDepthScale(Mat4Col vp) {
    return length(float3(vp.c0.z, vp.c1.z, vp.c2.z));
}

// Unit vector towards the light (reversed-Z: the depth grows towards the light).
public float3 orthoShadowTowardsLight(Mat4Col vp) {
    float3 g = float3(vp.c0.z, vp.c1.z, vp.c2.z);
    return g / max(length(g), 1e-20);
}

// Normal offset of a receiver, sized on the shadow texel and on the incidence.
public float3 shadowNormalOffset(float3 N, float3 towardsLight, float texelWorld) {
    float cosT = saturate(dot(N, towardsLight));
    return N * (kShadowNormalOffsetTexels * texelWorld * sqrt(max(1.0 - cosT * cosT, 0.0)));
}

// Projects a camera-relative position into a cascade and tells whether the cascade can shadow
// it: uv inside [uvMargin, 1 - uvMargin] (the margin keeps the filter footprint in the box) and
// depth strictly inside the slab. A point in front of the near plane (ndc.z >= 1) is NOT covered:
// occluders are flattened onto that plane (see Shadows.slang), so only a coarser cascade or
// "unknown" can answer for it.
public bool projectToShadowCascade(Mat4Col vp, float3 posCamRel, float uvMargin, out float3 ndc) {
    float4 clip = mulMat4(vp, float4(posCamRel, 1.0));
    ndc = clip.xyz; // orthographic: w == 1
    float2 uv = ndc.xy * 0.5 + 0.5;
    return uv.x >= uvMargin && uv.x <= 1.0 - uvMargin && uv.y >= uvMargin &&
           uv.y <= 1.0 - uvMargin && ndc.z > 0.0 && ndc.z < 1.0;
}

// Cascade selection by box containment: the first (finest) cascade from `firstCascade` on whose
// box contains the receiver, offset along its normal by that cascade's texel-sized bias. Returns
// false when no cascade covers the point (the caller treats it as lit). A depth-split selection
// leaves unshadowed holes wherever the split sphere exceeds the cascade box.
public bool selectShadowCascade(Mat4Col vp[4], float3 posCamRel, float3 N, float tileRes,
                                float uvMargin, uint firstCascade, out uint cascade,
                                out float3 ndc, out float texelWorld) {
    cascade = kShadowCascadeCount;
    ndc = float3(0.0);
    texelWorld = 0.0;
    float3 towardsLight = orthoShadowTowardsLight(vp[0]);
    for (uint c = firstCascade; c < kShadowCascadeCount; ++c) {
        float tw = orthoShadowTexelWorld(vp[c], tileRes);
        float3 n;
        if (projectToShadowCascade(vp[c], posCamRel + shadowNormalOffset(N, towardsLight, tw),
                                   uvMargin, n)) {
            cascade = c;
            ndc = n;
            texelWorld = tw;
            return true;
        }
    }
    return false;
}

// Largest stored depth that still lights a receiver at ndcZ (lit <=> mapZ <= reference).
public float orthoShadowReferenceDepth(Mat4Col vp, float ndcZ, float texelWorld) {
    return ndcZ + kShadowDepthBiasTexels * texelWorld * orthoShadowDepthScale(vp);
}

// ---- Perspective (local light) projections with a far plane ---------------------------------
// ndc.z = B / d - A, with d = clip.w the distance along the light axis,
// A = near / (far - near) and B = near * far / (far - near).

public void perspectiveShadowDepthParams(Mat4Col vp, out float a, out float b) {
    a = length(float3(vp.c0.z, vp.c1.z, vp.c2.z));
    b = vp.c3.z + a * vp.c3.w;
}

// World size (cm) of one texel of a tileRes x tileRes map at distance d along the light axis.
public float perspectiveShadowTexelWorld(Mat4Col vp, float d, float tileRes) {
    float scale = min(length(float3(vp.c0.x, vp.c1.x, vp.c2.x)),
                      length(float3(vp.c0.y, vp.c1.y, vp.c2.y)));
    return 2.0 * d / max(scale * tileRes, 1e-12);
}

// Largest stored depth that still lights a receiver at distance d along the light axis. The
// bias is a LINEAR distance (texels of world size at d): a constant NDC bias grows with d^2 on
// a reversed-Z perspective depth (1 cm at 1 m, 1 m at 10 m).
public float perspectiveShadowReferenceDepth(Mat4Col vp, float d, float texelWorld) {
    float a;
    float b;
    perspectiveShadowDepthParams(vp, a, b);
    return b / max(d - kShadowDepthBiasTexels * texelWorld, 1e-3) - a;
}
