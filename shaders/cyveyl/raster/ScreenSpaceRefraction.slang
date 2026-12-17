import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.Lights;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
#include "cyveyl/material/MaterialEval.slang"

struct ScreenSpaceRefractionParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    uint lightCount;
    uint opaqueHdrSampledIndex;
    uint translucentVisSampledIndex;
    uint linearSamplerIndex;
    uint outHdrStorageIndex;
    uint width;
    uint height;
    uint flags; // bit0=multiScaleAtmosphere, bit1=volumetricClouds
};

struct ScreenSpaceRefractionPush {
    ScreenSpaceRefractionParams* params;
};

[[vk::push_constant]]
ConstantBuffer<ScreenSpaceRefractionPush> pc;

// Mode 1 Raster Pure — Ordered Translucency & Screen-Space Refraction with Snell offset + Beer-Lambert
[shader("compute")]
[numthreads(8, 8, 1)]
void csScreenSpaceRefraction(uint3 tid : SV_DispatchThreadID) {
    ScreenSpaceRefractionParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    Texture2D<float4> opaqueHdr =
        gSampledTextures[NonUniformResourceIndex(p.opaqueHdrSampledIndex)];
    Texture2D<uint> transVis =
        gSampledTexturesUint[NonUniformResourceIndex(p.translucentVisSampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(p.linearSamplerIndex)];
    RWTexture2D<float4> outHdr = gStorageTextures[NonUniformResourceIndex(p.outHdrStorageIndex)];

    uint rawVis = transVis.Load(int3(int(tid.x), int(tid.y), 0));
    if (rawVis == 0u) {
        outHdr[tid.xy] = opaqueHdr.Load(int3(int(tid.x), int(tid.y), 0));
        return;
    }

    GpuCameraData cam = p.camera[0];
    GpuSkyParams sky = p.sky[0];
    float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;

    SurfaceHit hit =
        decodeVisibilitySurface(rawVis, uv, cam, p.meshes, p.instances, p.visibleClusters);
    GpuMaterial rawMat = p.materials[hit.materialIndex];

    float3 V = normalize(-hit.posCamRel);
    float3 N = hit.normal;
    if (dot(N, V) < 0.0) {
        flipShadingFrame(N, hit.tangent, hit.bitangent);
    }

    ResolvedSurfaceMaterial rm =
        resolveMaterialTexturesForViewGrad(rawMat, hit.uv, hit.uvDx, hit.uvDy, N, hit.tangent,
                                           hit.bitangent, 0.0, V);
    GpuMaterial mat = rm.mat;
    N = rm.normal;
    hit.tangent = rm.tangent;
    hit.bitangent = rm.bitangent;
    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    float ior = max(mat.baseParams.z, 1.01);
    float rough = clamp(mat.baseParams.y, 0.04, 1.0);
    float transW = clamp(mat.diffuseAndSubsurface.y, 0.0, 1.0);
    float NdotV = max(dot(N, V), 1e-4);
    float F = fresnelDielectric(NdotV, ior) * clamp(mat.specularColorWeight.w, 0.0, 1.0);

    // Snell screen-space refracted ray projection
    float3 refractDir = refract(-V, N, 1.0 / ior);
    if (dot(refractDir, refractDir) < 1e-6) {
        refractDir = -V;
    }
    float thickness = max(mat.diffuseAndSubsurface.w, 0.35 * kUnitsPerMetre); // cm
    float3 refractedWorldPt = hit.posCamRel + normalize(refractDir) * (thickness * 0.65);
    float4 refrClip = mulMat4(cam.viewProj, float4(refractedWorldPt, 1.0));
    float2 refrUv = uv;
    if (abs(refrClip.w) > 1e-5) {
        float2 ndc = refrClip.xy / refrClip.w;
        float2 candidateUv = ndc * 0.5 + 0.5;
        refrUv = clamp(candidateUv, float2(0.002), float2(0.998));
    }

    // Roughness-scaled 5-tap blurred background sample
    float blurRadius = rough * rough * 6.0;
    float2 texel = cam.viewportAndInv.zw * blurRadius;
    float3 bg = opaqueHdr.SampleLevel(samp, refrUv, 0.0).rgb * 0.40;
    bg += opaqueHdr.SampleLevel(samp, clamp(refrUv + float2(texel.x, 0.0), 0.002, 0.998), 0.0).rgb * 0.15;
    bg += opaqueHdr.SampleLevel(samp, clamp(refrUv - float2(texel.x, 0.0), 0.002, 0.998), 0.0).rgb * 0.15;
    bg += opaqueHdr.SampleLevel(samp, clamp(refrUv + float2(0.0, texel.y), 0.002, 0.998), 0.0).rgb * 0.15;
    bg += opaqueHdr.SampleLevel(samp, clamp(refrUv - float2(0.0, texel.y), 0.002, 0.998), 0.0).rgb * 0.15;

    // Beer-Lambert volumetric glass absorption along refracted thickness
    float3 sigmaA = computeBeerLambertSigmaA(mat);
    float3 beerAtten = exp(-sigmaA * thickness);
    float3 refractedRad = bg * beerAtten;

    // Specular environment reflection + direct OpenPBR highlights
    float3 R = reflect(-V, N);
    float3 reflSky = evaluatePhysicalSky(R, sky, (p.flags & 1u) != 0u);
    float3 directSpec = bsdf.emission();
    for (uint li = 0u; li < p.lightCount; ++li) {
        // Shared light model (common/Lights.slang)
        LightIncidence inc = evaluateLightIncidence(p.lights[li], hit.posCamRel);
        float NdotL = max(dot(N, inc.wi), 0.0);
        if (inc.valid && NdotL > 1e-4) {
            BsdfEval e = bsdf.eval(V, inc.wi, N, hit.tangent, hit.bitangent);
            directSpec += e.f * (inc.Li * NdotL);
        }
    }

    float3 surfaceRad = lerp(refractedRad, reflSky, F) * transW +
                        (1.0 - transW) * bg + directSpec;
    outHdr[tid.xy] = float4(min(max(surfaceRad, float3(0.0)), float3(64.0)), 1.0);
}
