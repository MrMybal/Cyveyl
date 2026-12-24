module MaterialSampling;

import cyveyl.common.Bindless;
import cyveyl.common.Sampling;
import cyveyl.common.SurfaceFrame;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.VirtualTexture;

// cyprisme::SurfaceFlags::AlphaMasked (GpuMaterial::surfaceFlags / GpuRtInstanceData::surfaceFlags)
public static const uint kMaterialFlagAlphaMasked = (1u << 1u);
public static const uint kMaterialFlagTranslucent = (1u << 2u);
// MaterialBuilder::kSpecularInOrmAlpha.
public static const uint kMaterialFlagSpecularInOrmAlpha = (1u << 15u);

// One material texture, ordinary (bindless) or virtual (VirtualTexture.slang), sampled at the level
// of the UV derivatives when hasGrad, else at mipLod.
public float4 sampleMaterialTexture(uint texIndex, SamplerState samp, float2 uv, float mipLod,
                                    float2 uvDx, float2 uvDy, bool hasGrad) {
    if (isVirtualTextureIndex(texIndex)) {
        return hasGrad ? sampleVirtualTextureGrad(texIndex, uv, uvDx, uvDy)
                       : sampleVirtualTexture(texIndex, uv, mipLod);
    }
    Texture2D<float4> tex = gSampledTextures[NonUniformResourceIndex(texIndex)];
    return hasGrad ? tex.SampleGrad(samp, uv, uvDx, uvDy) : tex.SampleLevel(samp, uv, mipLod);
}

public float4 sampleMaterialTexture(uint texIndex, uint samplerIndex, float2 uv, float mipLod) {
    return sampleMaterialTexture(texIndex, gSamplers[NonUniformResourceIndex(samplerIndex)], uv,
                                 mipLod, float2(0.0, 0.0), float2(0.0, 0.0), false);
}

// THE alpha-test function shared by raster (visibility buffer), RayQuery traversal (any candidate
// of a non-opaque triangle) and hardware RT any-hit shaders, so every mode cuts the same holes.
//  * not alpha-masked             -> kept
//  * alpha-masked, no albedo tex  -> kept (untextured masked surfaces are opaque)
//  * otherwise                    -> kept when albedo.a >= alphaCutoff (sampled at mip mipLod)
// Every caller passes mip 0, the ray traversals having no pixel derivatives to choose another one.
public bool materialAlphaTestPasses(GpuMaterial mat, float2 uv, float mipLod) {
    if ((mat.surfaceFlags & kMaterialFlagAlphaMasked) == 0u) {
        return true;
    }
    if (mat.albedoTexIndex == 0xFFFFFFFFu || mat.samplerIndex == 0xFFFFFFFFu) {
        return true;
    }
    float alpha = sampleMaterialTexture(mat.albedoTexIndex, mat.samplerIndex, uv, mipLod).a;
    return alpha >= mat.alphaCutoff;
}

// Whether materialAlphaTestPasses() can answer no: the other materials need no test at all.
public bool materialHasAlphaTest(GpuMaterial* mat) {
    return (mat.surfaceFlags & kMaterialFlagAlphaMasked) != 0u && mat.albedoTexIndex != 0xFFFFFFFFu &&
           mat.samplerIndex != 0xFFFFFFFFu;
}

// ---- Shadow maps -------------------------------------------------------------------------------
// A shadow map keeps a depth or none: a translucent surface shadows where it hides at least half of
// what is behind it (opacity, of the material and of its texture, times 1 - transmission). A panel
// of opacity 0.9 shadows, glass does not.
public static const uint kShadowCasterNone = 0u;
public static const uint kShadowCasterWhole = 1u;  // every pixel: no need to read the textures
public static const uint kShadowCasterTested = 2u; // where materialShadowsAt()

float materialShadowOpacity(GpuMaterial* mat) {
    float opacity = 1.0 - mat.diffuseAndSubsurface.y;
    if ((mat.surfaceFlags & kMaterialFlagTranslucent) != 0u) {
        opacity *= mat.baseColorWeight.w;
    }
    return opacity;
}

public uint materialShadowCaster(GpuMaterial* mat) {
    if (materialShadowOpacity(mat) < 0.5) {
        return kShadowCasterNone;
    }
    bool textureCuts = (mat.surfaceFlags & (kMaterialFlagAlphaMasked | kMaterialFlagTranslucent)) != 0u;
    bool textured = mat.albedoTexIndex != 0xFFFFFFFFu && mat.samplerIndex != 0xFFFFFFFFu;
    return (textureCuts && textured) ? kShadowCasterTested : kShadowCasterWhole;
}

// For the pixels of a kShadowCasterTested material. Mip 0, like every alpha test.
public bool materialShadowsAt(GpuMaterial* mat, float2 uv) {
    float alpha = sampleMaterialTexture(mat.albedoTexIndex, mat.samplerIndex, uv, 0.0).a;
    if ((mat.surfaceFlags & kMaterialFlagAlphaMasked) != 0u && alpha < mat.alphaCutoff) {
        return false;
    }
    return (mat.surfaceFlags & kMaterialFlagTranslucent) == 0u ||
           alpha * materialShadowOpacity(mat) >= 0.5;
}

public struct ResolvedSurfaceMaterial {
    public GpuMaterial mat;
    public float3 normal;
    public float3 tangent;
    public float3 bitangent;
    public float ao;
    public float alpha;
};

// Unified bindless OpenPBR texture sampling shared identically by:
// - Mode 1: Pure Raster (VisibilityResolve)
// - Mode 2: Hybrid (HybridLighting primary + bounce)
// - Mode 3: Real-Time Path Tracing (WavefrontPrimary + WavefrontTrace)
// - Mode 4: Offline Ground-Truth Path Tracing (OfflinePathTracer)
ResolvedSurfaceMaterial resolveMaterialTexturesCore(GpuMaterial mat, float2 uv, float3 N,
                                                    float3 T, float3 B, float mipLod, float2 uvDx,
                                                    float2 uvDy, bool hasGrad) {
    ResolvedSurfaceMaterial res;
    res.mat = mat;
    res.normal = N;
    res.tangent = T;
    res.bitangent = B;
    res.ao = 1.0;
    res.alpha = 1.0;

    if (mat.samplerIndex == 0xFFFFFFFFu) {
        return res;
    }

    SamplerState samp = gSamplers[NonUniformResourceIndex(mat.samplerIndex)];

    if (mat.albedoTexIndex != 0xFFFFFFFFu) {
        float4 alb =
            sampleMaterialTexture(mat.albedoTexIndex, samp, uv, mipLod, uvDx, uvDy, hasGrad);
        res.mat.baseColorWeight.rgb *= alb.rgb;
        res.alpha = alb.a;
    }

    if (mat.ormTexIndex != 0xFFFFFFFFu) {
        float4 orm = sampleMaterialTexture(mat.ormTexIndex, samp, uv, mipLod, uvDx, uvDy, hasGrad);
        res.ao = clamp(orm.r, 0.0, 1.0);
        res.mat.baseParams.y = clamp(mat.baseParams.y * orm.g, 0.04, 1.0);
        res.mat.baseParams.x = clamp(mat.baseParams.x * orm.b, 0.0, 1.0);
        if ((mat.surfaceFlags & kMaterialFlagSpecularInOrmAlpha) != 0u) {
            res.mat.specularColorWeight.w = clamp(mat.specularColorWeight.w * orm.a, 0.0, 1.0);
        }
    }

    if (mat.emissiveTexIndex != 0xFFFFFFFFu) {
        float3 em =
            sampleMaterialTexture(mat.emissiveTexIndex, samp, uv, mipLod, uvDx, uvDy, hasGrad).rgb;
        res.mat.emissionAndFuzzRough.rgb *= em;
    }

    if (mat.normalTexIndex != 0xFFFFFFFFu) {
        float4 ns =
            sampleMaterialTexture(mat.normalTexIndex, samp, uv, mipLod, uvDx, uvDy, hasGrad);
        // Reconstruct Z from tangent-space XY so both RGBA8/BC7 and 2-channel BC5 normal maps work identically.
        float2 nxy = (ns.xy * 2.0 - 1.0) * mat.normalScale;
        float nz = sqrt(max(1e-4, 1.0 - saturate(dot(nxy, nxy))));
        float3 perturbed = normalize(T * nxy.x + B * nxy.y + N * nz);
        if (dot(perturbed, N) > 0.05) {
            res.normal = perturbed;
            // Keep the UV-aligned tangent (anisotropy direction) and the frame handedness:
            // Gram-Schmidt T against the perturbed normal instead of an arbitrary Duff basis.
            float3 t = T;
            float3 b = B;
            reorthonormalizeFrame(res.normal, t, b);
            res.tangent = t;
            res.bitangent = b;
        }
    }

    return res;
}

// Every render path that reads material textures calls one of these. The textures are sampled at
// the caller's mipLod (path tracers and bounces: mip 0, or the finest resident tile of a virtual
// texture), or at the level of the pixel's UV derivatives for the ...Grad variants (raster and
// primary visibility passes; the derivatives include textureGradientScale(), Camera.slang).
public ResolvedSurfaceMaterial resolveMaterialTextures(GpuMaterial mat, float2 uv, float3 N,
                                                       float3 T, float3 B, float mipLod) {
    return resolveMaterialTexturesCore(mat, uv, N, T, B, mipLod, float2(0.0, 0.0),
                                       float2(0.0, 0.0), false);
}

// Same, for a surface shaded from the direction V (unit, toward the viewer / the previous path
// vertex): a normal-mapped (or interpolated) normal that ends up facing away from V is bent back
// to grazing instead of being kept, which made the BSDF vanish (black texels at grazing angles).
public ResolvedSurfaceMaterial resolveMaterialTexturesForView(GpuMaterial mat, float2 uv, float3 N,
                                                              float3 T, float3 B, float mipLod,
                                                              float3 V) {
    ResolvedSurfaceMaterial res = resolveMaterialTextures(mat, uv, N, T, B, mipLod);
    ensureShadingFrameFacesView(V, res.normal, res.tangent, res.bitangent);
    return res;
}

public ResolvedSurfaceMaterial resolveMaterialTexturesForViewGrad(GpuMaterial mat, float2 uv,
                                                                  float2 uvDx, float2 uvDy,
                                                                  float3 N, float3 T, float3 B,
                                                                  float mipLod, float3 V) {
    ResolvedSurfaceMaterial res =
        resolveMaterialTexturesCore(mat, uv, N, T, B, mipLod, uvDx, uvDy, true);
    ensureShadingFrameFacesView(V, res.normal, res.tangent, res.bitangent);
    return res;
}
