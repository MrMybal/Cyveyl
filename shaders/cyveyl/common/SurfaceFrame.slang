module SurfaceFrame;

import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;

// Shared shading-frame construction used by EVERY surface decoder (raster visibility resolve,
// hybrid, wavefront primary, RayQuery & hardware RT path tracers, DDGI, WBOIT, refraction, stereo)
// so normal maps and anisotropy are oriented identically in all four render modes.
//
// Rules:
//  * positions / tangents transform with the model matrix,
//  * normals transform with the inverse-transpose (invModelMatrix is available on the instance),
//  * T is Gram-Schmidt re-orthonormalized against the (interpolated) shading normal,
//  * B = cross(N, T) * handedness (handedness from the triangle UV orientation),
//  * Duff et al. basis only as a last resort when the tangent is degenerate.

// n_world = transpose(inverse(M)) * n_local, with invModel = inverse(M) (column-major Mat4Col):
// (invModel^T n)_j = dot(column_j(invModel).xyz, n)
public float3 transformNormalInvTranspose(Mat4Col invModel, float3 nLocal) {
    float3 n = float3(dot(invModel.c0.xyz, nLocal), dot(invModel.c1.xyz, nLocal),
                      dot(invModel.c2.xyz, nLocal));
    float len2 = dot(n, n);
    return (len2 > 1e-20) ? n * rsqrt(len2) : kWorldUp;
}

// Triangle position derivatives with respect to the UV parameterization (dP/du, dP/dv).
// Returns false when the UV mapping of the triangle is degenerate.
public bool computeTriangleUvDerivatives(float3 p0, float3 p1, float3 p2, float2 uv0, float2 uv1,
                                         float2 uv2, out float3 dpdu, out float3 dpdv) {
    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float2 d1 = uv1 - uv0;
    float2 d2 = uv2 - uv0;
    float det = d1.x * d2.y - d2.x * d1.y;
    dpdu = float3(1.0, 0.0, 0.0);
    dpdv = float3(0.0, 1.0, 0.0);
    if (abs(det) < 1e-12) {
        return false;
    }
    float invDet = 1.0 / det;
    dpdu = (e1 * d2.y - e2 * d1.y) * invDet;
    dpdv = (e2 * d1.x - e1 * d2.x) * invDet;
    return dot(dpdu, dpdu) > 1e-20;
}

// Handedness (+1 / -1) of the UV frame relative to the shading normal: the sign that makes
// B = cross(N, T) * sign point along +dP/dv (MikkTSpace convention, tangent.w).
public float uvFrameHandedness(float3 N, float3 T, float3 dpdv) {
    return (dot(cross(N, T), dpdv) < 0.0) ? -1.0 : 1.0;
}

// Gram-Schmidt the tangent hint against N; falls back to Duff only if degenerate.
public void buildShadingFrameFromTangent(float3 N, float3 tangentHint, float handedness,
                                         out float3 T, out float3 B) {
    float3 t = tangentHint - N * dot(N, tangentHint);
    float len2 = dot(t, t);
    if (!(len2 > 1e-10)) {
        buildOrthonormalBasis(N, T, B);
        return;
    }
    T = t * rsqrt(len2);
    B = cross(N, T) * ((handedness < 0.0) ? -1.0 : 1.0);
}

// Re-orthonormalize an existing frame after the normal changed (normal mapping, flipping toward
// the viewer). Keeps the tangent direction (anisotropy) and the frame handedness.
public void reorthonormalizeFrame(float3 N, inout float3 T, inout float3 B) {
    float handedness = (dot(cross(N, T), B) < 0.0) ? -1.0 : 1.0;
    float3 Tn;
    float3 Bn;
    buildShadingFrameFromTangent(N, T, handedness, Tn, Bn);
    if (dot(Tn, Tn) < 0.5) {
        buildOrthonormalBasis(N, Tn, Bn);
    }
    T = Tn;
    B = Bn;
}

// Flip a shading frame to the other side of the surface (seen from behind). A tangent-space
// normal (a, b, c) stands for a T + b B + c N on the front side; the same relief seen from the
// back has the opposite normal, -(a T + b B + c N), so all three axes are negated. Negating only
// N and B mirrored the relief along T. The anisotropy axis is unchanged (T and -T are the same
// axis) and the frame stays orthonormal; its handedness flips, which no user depends on
// (reorthonormalizeFrame reads it back from the frame, the BSDF only projects on the axes).
public void flipShadingFrame(inout float3 N, inout float3 T, inout float3 B) {
    N = -N;
    T = -T;
    B = -B;
}

// Smallest cosine kept between a shading normal and the view direction.
public static const float kMinShadingNdotV = 0.02;

// Bend a shading normal that faces away from the viewer (normal map at grazing incidence, smooth
// normal past the silhouette) back to N.V = kMinShadingNdotV, keeping its component perpendicular
// to V: with N.V <= 0 the BSDF is zero and cannot be sampled, which shades the texel black.
// V = unit direction toward the viewer. T / B are re-orthonormalized (tangent direction kept).
// Returns true when the frame was changed.
public bool ensureShadingFrameFacesView(float3 V, inout float3 N, inout float3 T, inout float3 B) {
    float nv = dot(N, V);
    if (nv >= kMinShadingNdotV) {
        return false;
    }
    // N - (N.V) V is perpendicular to V; adding kMinShadingNdotV V gives a normal whose cosine
    // with V is kMinShadingNdotV / sqrt(|N_perp|^2 + kMinShadingNdotV^2) >= ~kMinShadingNdotV
    float3 bent = N + V * (kMinShadingNdotV - nv);
    float len2 = dot(bent, bent);
    N = (len2 > 1e-12) ? bent * rsqrt(len2) : V;
    reorthonormalizeFrame(N, T, B);
    return true;
}

// Octahedral SNORM16x2 decode (same encoding as Cyprisme normals/tangents).
public float3 decodeOctahedralSnorm16Packed(uint packed) {
    int sx = int(packed << 16u) >> 16;
    int sy = int(packed) >> 16;
    float2 f = clamp(float2(float(sx), float(sy)) * (1.0 / 32767.0), -1.0, 1.0);
    float3 n = float3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float t = max(-n.z, 0.0);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    return normalize(n);
}

// Exact inverse of decodeOctahedralSnorm16Packed / Cyprisme encodeOctahedralNormal (CySkalyr
// packOctSnorm16): p = v.xy / (|x|+|y|+|z|), lower hemisphere folded as (1 - |p.yx|) *
// signNotZero(p), then round(clamp(p, -1, 1) * 32767) half away from zero, x in the low 16 bits.
public uint encodeOctahedralSnorm16Packed(float3 v) {
    float sum = abs(v.x) + abs(v.y) + abs(v.z);
    float2 p = float2(0.0, 0.0);
    if (sum > 0.0) {
        p = v.xy / sum;
        if (v.z < 0.0) {
            float2 s = float2((p.x >= 0.0) ? 1.0 : -1.0, (p.y >= 0.0) ? 1.0 : -1.0);
            p = (1.0 - abs(p.yx)) * s;
        }
    }
    float2 q = clamp(p, -1.0, 1.0) * 32767.0;
    int qx = int(sign(q.x) * floor(abs(q.x) + 0.5));
    int qy = int(sign(q.y) * floor(abs(q.y) + 0.5));
    return (uint(qx) & 0xFFFFu) | ((uint(qy) & 0xFFFFu) << 16u);
}

// Cyprisme writes this exact packed value (octahedral (1,0,0)) when the source mesh had NO
// tangents: in that case the vertex tangent is meaningless and the UV derivative is used.
public static const uint kCyprismeNoTangentPacked = 0x00007FFFu;

// Complete local-space frame for a triangle hit:
//  nLocal      interpolated vertex normal (local space, may be unnormalized)
//  tLocal      interpolated vertex tangent (local) or 0 when unavailable
//  dpdu/dpdv   triangle UV derivatives (local), uvValid = false when degenerate
// Outputs world-space N (inverse-transpose), T (model matrix), B.
public void buildWorldShadingFrame(Mat4Col model, Mat4Col invModel, float3 nLocal, float3 tLocal,
                                   bool hasVertexTangent, float3 dpdu, float3 dpdv, bool uvValid,
                                   out float3 N, out float3 T, out float3 B) {
    N = transformNormalInvTranspose(invModel, nLocal);
    float3 dpdvW = mulMat4Dir(model, dpdv);
    float3 hint;
    if (hasVertexTangent) {
        hint = mulMat4Dir(model, tLocal);
    } else if (uvValid) {
        hint = mulMat4Dir(model, dpdu);
    } else {
        hint = float3(0.0);
    }
    float3 tOrtho = hint - N * dot(N, hint);
    float handedness = uvValid ? uvFrameHandedness(N, tOrtho, dpdvW) : 1.0;
    buildShadingFrameFromTangent(N, hint, handedness, T, B);
}

// Fragment-shader frame from screen-space derivatives (Schueler cotangent frame): used by
// forward passes (WBOIT, stereo multiview) that only have per-vertex data. Pass ddx/ddy of the
// position and of the UV. Same conventions as above (T along +dP/du, handedness from UVs).
public void buildFrameFromScreenDerivatives(float3 N, float3 dpdx, float3 dpdy, float2 duvdx,
                                            float2 duvdy, out float3 T, out float3 B) {
    float3 dp2perp = cross(dpdy, N);
    float3 dp1perp = cross(N, dpdx);
    float3 t = dp2perp * duvdx.x + dp1perp * duvdy.x;
    float3 b = dp2perp * duvdx.y + dp1perp * duvdy.y;
    float handedness = (dot(cross(N, t), b) < 0.0) ? -1.0 : 1.0;
    buildShadingFrameFromTangent(N, t, handedness, T, B);
}
