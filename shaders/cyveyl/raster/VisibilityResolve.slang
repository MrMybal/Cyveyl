import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
#include "cyveyl/material/MaterialEval.slang"

struct GpuLight {
    float4 posOrDirAndType;
    float4 colorAndIntensity;
    float4 radiusAndRange;
    uint flags;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct ResolveScenePointers {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    Mat4Col shadowViewProj;
    uint lightCount;
    uint visBufferSampledIndex;
    uint depthSampledIndex;
    uint shadowMapSampledIndex;
    uint shadowSamplerIndex;
    uint gtaoSampledIndex;
    uint outHdrStorageIndex;
    uint outMotionStorageIndex;
    uint width;
    uint height;
    uint flags; // bit0=enableShadows, bit1=enableGtao, bit2=multiScaleAtmosphere
    uint debugViewMode;
};

struct ResolvePushConstants {
    ResolveScenePointers* params;
};

[[vk::push_constant]]
ConstantBuffer<ResolvePushConstants> pc;

float sampleShadowPcf3x3(float3 posCamRel, float3 N, Mat4Col lightVP, uint shadowIdx,
                         uint samplerIdx) {
    if (shadowIdx == 0xFFFFFFFFu) {
        return 1.0;
    }
    float4 lClip = mulMat4(lightVP, float4(posCamRel + N * 0.03, 1.0));
    float3 ndc = lClip.xyz / max(abs(lClip.w), 1e-6);
    float2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || ndc.z <= 0.0 ||
        ndc.z >= 1.0) {
        return 1.0;
    }

    Texture2D<float4> sm = gSampledTextures[NonUniformResourceIndex(shadowIdx)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(samplerIdx)];
    float texel = 1.0 / 1024.0;
    float lit = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float mapZ = sm.SampleLevel(samp, uv + float2(dx, dy) * texel, 0.0).x;
            // Reversed-Z shadow map: larger Z is closer to light
            lit += (ndc.z >= mapZ - 0.002) ? 1.0 : 0.0;
        }
    }
    return lit / 9.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csVisibilityResolve(uint3 tid : SV_DispatchThreadID) {
    ResolveScenePointers p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(p.visBufferSampledIndex)];
    RWTexture2D<float4> outHdr = gStorageTextures[NonUniformResourceIndex(p.outHdrStorageIndex)];
    RWTexture2D<float4> outMotion =
        gStorageTextures[NonUniformResourceIndex(p.outMotionStorageIndex)];

    GpuCameraData cam = p.camera[0];
    GpuSkyParams sky = p.sky[0];
    float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
    uint rawVis = visTex.Load(int3(int(tid.x), int(tid.y), 0));

    // Sky / background pixel
    if (rawVis == 0u) {
        float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
        float3 rayDir = normalize(farPt);
        float3 skyRad = evaluatePhysicalSky(rayDir, sky, (p.flags & 4u) != 0u);
        outHdr[tid.xy] = float4(skyRad, 1.0);
        outMotion[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    SurfaceHit hit = decodeVisibilitySurface(rawVis, uv, cam, p.meshes, p.instances,
                                             p.visibleClusters);
    GpuMaterial rawMat = p.materials[hit.materialIndex];

    float3 V = normalize(-hit.posCamRel);
    float3 N = hit.normal;
    if (dot(N, V) < 0.0) {
        N = -N;
        buildOrthonormalBasis(N, hit.tangent, hit.bitangent);
    }

    ResolvedSurfaceMaterial rm =
        resolveMaterialTextures(rawMat, hit.uv, N, hit.tangent, hit.bitangent, 0.0);
    GpuMaterial mat = rm.mat;
    N = rm.normal;
    hit.tangent = rm.tangent;
    hit.bitangent = rm.bitangent;
    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    float ao = rm.ao;
    if ((p.flags & 2u) != 0u && p.gtaoSampledIndex != 0xFFFFFFFFu) {
        ao *= gSampledTextures[NonUniformResourceIndex(p.gtaoSampledIndex)]
                  .Load(int3(int(tid.x), int(tid.y), 0))
                  .x;
    }

    float3 radiance = bsdf.emission();

    // Direct lighting evaluated through the unified OpenPBR BSDF
    for (uint li = 0u; li < p.lightCount; ++li) {
        GpuLight l = p.lights[li];
        uint lType = uint(l.posOrDirAndType.w + 0.5);
        float3 L;
        float atten = 1.0;
        if (lType == 0u) {
            L = normalize(l.posOrDirAndType.xyz);
            if ((p.flags & 1u) != 0u && li == 0u) {
                atten *= sampleShadowPcf3x3(hit.posCamRel, N, p.shadowViewProj,
                                            p.shadowMapSampledIndex, p.shadowSamplerIndex);
            }
        } else {
            float3 toL = l.posOrDirAndType.xyz - hit.posCamRel;
            float distSq = max(dot(toL, toL), 1e-4);
            float dist = sqrt(distSq);
            L = toL / dist;
            float rangeFalloff = saturate(1.0 - pow(dist / max(l.radiusAndRange.y, 0.1), 4.0));
            atten = (rangeFalloff * rangeFalloff) / (distSq + 0.01);
        }

        float NdotL = max(dot(N, L), 0.0);
        if (NdotL > 0.0 && atten > 1e-5) {
            BsdfEval e = bsdf.eval(V, L, N, hit.tangent, hit.bitangent);
            radiance += e.f * (l.colorAndIntensity.rgb * l.colorAndIntensity.w * atten * NdotL);
        }
    }

    // Sky IBL ambient contribution (split diffuse + specular reflection)
    float3 irr = evaluateSkyAmbientIrradiance(N, sky);
    float3 R = reflect(-V, N);
    float3 reflSky = evaluatePhysicalSky(R, sky, (p.flags & 4u) != 0u);
    float NdotV = max(dot(N, V), 1e-4);
    float3 baseCol = mat.baseColorWeight.rgb * mat.baseColorWeight.w;
    float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
    float rough = clamp(mat.baseParams.y, 0.04, 1.0);
    float3 F = lerp(float3(fresnelDielectric(NdotV, max(mat.baseParams.z, 1.01))), baseCol,
                    metallic);
    float3 ambDiff = baseCol * (1.0 - metallic) * (1.0 - F) * irr * 0.35;
    float3 ambSpec = F * lerp(reflSky, irr, rough * rough) * 0.35;
    radiance += (ambDiff + ambSpec) * ao;

    // Optional debug view overrides
    if (p.debugViewMode == 7u) {
        radiance = baseCol;
    } else if (p.debugViewMode == 8u) {
        radiance = float3(rough, metallic, 0.0);
    } else if (p.debugViewMode == 4u) {
        radiance = N * 0.5 + 0.5;
    }

    float2 mv = computeMotionVector(hit.posCamRel, hit.prevPosCamRel, cam);
    outHdr[tid.xy] = float4(max(float3(0.0), radiance), 1.0);
    outMotion[tid.xy] = float4(mv, 0.0, 0.0);
}
