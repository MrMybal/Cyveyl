#include "cyveyl/raster/OpaqueShading.slang"

struct ScreenSpaceRefractionParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    ResolveScenePointers* shading; // lights, shadows and ambient of the opaque surfaces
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

// Raster modes: nearest translucent surface of each pixel, in front of the opaque image.
//   surface = transmission * (refracted background, Beer-Lambert, Snell offset)
//           + (1 - transmission) * (the surface lit as an opaque one)
//   pixel   = lerp(background, surface, opacity)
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
    // MaterialBuilder::opacity() is kept in the base weight: it is not a darker colour
    float opacity = 1.0;
    bool blended = (rawMat.surfaceFlags & kMaterialFlagTranslucent) != 0u;
    if (blended) {
        opacity = clamp(rawMat.baseColorWeight.w, 0.0, 1.0);
        rawMat.baseColorWeight.w = 1.0;
    }

    float3 V = normalize(-hit.posCamRel);
    float3 N = hit.normal;
    if (dot(N, V) < 0.0) {
        flipShadingFrame(N, hit.tangent, hit.bitangent);
    }

    ResolvedSurfaceMaterial rm =
        resolveMaterialTexturesForViewGrad(rawMat, hit.uv, hit.uvDx, hit.uvDy, N, hit.tangent,
                                           hit.bitangent, 0.0, V);
    GpuMaterial mat = rm.mat;
    if (blended) {
        opacity *= rm.alpha;
    }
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

    // Reflection of the sky over the refracted background
    float3 R = reflect(-V, N);
    float3 reflSky = evaluatePhysicalSky(R, sky, (p.flags & 1u) != 0u);
    float3 glass = lerp(refractedRad, reflSky, F);

    // Same light, shadows and ambient as an opaque surface. The occlusion of GTAO is the one of
    // the surface behind: none here.
    ResolveScenePointers shading = p.shading[0];
    float cloudCov = ((shading.flags & 8u) != 0u) ? shading.cloudCoverage : 0.0;
    float3 ambient = evaluateOpaqueAmbient(mat, N, V, hit.posCamRel, 1.0, sky, shading, cloudCov,
                                           float3(0.0));
    float linearDepth = mulMat4(cam.view, float4(hit.posCamRel, 1.0)).x; // view +X = depth
    float3 surfaceRad = glass * transW + ambient * (1.0 - transW) + bsdf.emission();
    for (uint li = 0u; li < p.lightCount; ++li) {
        evaluateDirectLight(p.lights[li], hit.posCamRel, V, N, hit.tangent, hit.bitangent,
                            linearDepth, bsdf, shading, surfaceRad);
    }

    float3 behind = opaqueHdr.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
    float3 radiance = lerp(behind, surfaceRad, opacity);
    outHdr[tid.xy] = float4(min(max(radiance, float3(0.0)), float3(64.0)), 1.0);
}
