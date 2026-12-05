// Frame data exposed to the host (cyveyl/renderer/FrameData.h): the albedos used to demodulate
// the diffuse / specular radiance and written to the guide images, so that remodulating with the
// guide images gives back the radiance exactly.
module FrameData;

import cyveyl.material.OpenPbrBsdf;

public static const float kFrameDataMinAlbedo = 1e-3;

public struct FrameDataAlbedos {
    public float3 diffuse;  // light leaving through the diffuse base for unit incoming radiance
    public float3 specular; // directional albedo of the specular reflection (split-sum estimate)
};

// `mat` is the texture-resolved material of the surface, NdotV the cosine with the view direction.
public FrameDataAlbedos frameDataAlbedos(GpuMaterial mat, float NdotV) {
    float3 baseCol = clamp(mat.baseColorWeight.rgb * mat.baseColorWeight.w, float3(0.0), float3(1.0));
    float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
    float roughness = clamp(mat.baseParams.y, 0.04, 1.0);
    float ior = max(mat.baseParams.z, 1.0001);
    float specW = clamp(mat.specularColorWeight.w, 0.0, 1.0);
    float transW = clamp(mat.diffuseAndSubsurface.y, 0.0, 1.0);

    // Analytic split-sum environment BRDF (Karis 2014): F0 * A + B
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * saturate(NdotV))) * r.x + r.y;
    float2 ab = float2(-1.04, 1.04) * a004 + r.zw;
    float f0d = (ior - 1.0) / (ior + 1.0);
    float3 f0 = lerp(float3(f0d * f0d * specW), baseCol, metallic);

    FrameDataAlbedos a;
    a.specular = saturate(f0 * ab.x + ab.y);
    a.diffuse = baseCol * (1.0 - metallic) * (1.0 - transW);
    return a;
}

// 0 dielectric, 1 metal, 2 skin, 3 foliage, 4 cloth, classified from the OpenPBR parameters:
// metal: metallic >= 0.5; skin: subsurface weight >= 0.5; cloth: fuzz weight >= 0.5;
// foliage: transmission weight >= 0.5 with roughness >= 0.3 (smooth transmission is glass).
public float frameDataMaterialClass(GpuMaterial mat) {
    if (mat.baseParams.x >= 0.5) {
        return 1.0;
    }
    if (mat.diffuseAndSubsurface.z >= 0.5) {
        return 2.0;
    }
    if (mat.diffuseAndSubsurface.y >= 0.5 && mat.baseParams.y >= 0.3) {
        return 3.0;
    }
    if (mat.fuzzColorWeight.w >= 0.5) {
        return 4.0;
    }
    return 0.0;
}
