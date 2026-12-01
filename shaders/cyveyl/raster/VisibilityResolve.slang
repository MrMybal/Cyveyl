import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.Lights;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
import cyveyl.lighting.LtcAreaLight;
import cyveyl.lighting.DdgiCommon;
#include "cyveyl/material/MaterialEval.slang"

struct GpuDecal {
    Mat4Col invModelMatrix;
    float4 baseColorAndOpacity;
    uint albedoTexIndex;
    uint samplerIndex;
    float roughnessOverride;
    float metallicOverride;
};

struct ClusterLightGridHeader {
    uint offset;
    uint count;
};

struct ResolveScenePointers {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    GpuDecal* decals;
    ClusterLightGridHeader* clusterGrid;
    uint* clusterLightIndices;
    uint* vsmPageTable; // 256 u32 (bit31=valid | (physY<<8) | physX), or nullptr when using CSM
    uint64_t padVsmPtr; // keeps Mat4Col[4] 16-byte aligned!
    Mat4Col cascadeViewProj[4];
    Mat4Col localShadowViewProj[4];
    float4 cascadeSplits; // x=c0Far, y=c1Far, z=c2Far, w=c3Far (cm)
    float4 clusterDepthParams; // x=nearZ, y=farZ (view depth, cm), z=gridX, w=gridY
    GpuDdgiVolume ddgiVolume; // 80 bytes, 16-byte aligned
    uint lightCount;
    uint decalCount;
    uint clusterGridZ;
    uint useClusteredLights;
    uint visBufferSampledIndex;
    uint depthSampledIndex;
    uint shadowMapSampledIndex;
    uint localShadowMapSampledIndex;
    uint vsmPhysicalPoolSampledIndex;
    uint shadowSamplerIndex;
    uint gtaoSampledIndex;
    uint outHdrStorageIndex;
    uint outMotionStorageIndex;
    uint width;
    uint height;
    uint flags; // bit0=enableShadows, bit1=enableGtao, bit2=multiScaleAtmosphere, bit3=volumetricClouds, bit4=useVsm
    uint debugViewMode;
    float cloudCoverage;
    float shadowAtlasRes;
    float localShadowAtlasRes;
};

struct ResolvePushConstants {
    ResolveScenePointers* params;
};

[[vk::push_constant]]
ConstantBuffer<ResolvePushConstants> pc;

float sampleCascadePcf3x3(float3 posCamRel, float3 N, uint cascadeIdx, Mat4Col lightVP,
                          uint shadowIdx, uint samplerIdx, float atlasRes) {
    float normalBias = 0.02 * kUnitsPerMetre * pow(2.0, float(cascadeIdx)); // world-space offset
    float4 lClip = mulMat4(lightVP, float4(posCamRel + N * normalBias, 1.0));
    float3 ndc = lClip.xyz / max(abs(lClip.w), 1e-6);
    float2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 ||
        ndc.z >= 1.0) {
        return 1.0;
    }

    float2 quadOrigin = float2(float(cascadeIdx & 1u) * 0.5, float(cascadeIdx >> 1u) * 0.5);
    float2 quadMin = quadOrigin + float2(1.0 / max(atlasRes, 256.0));
    float2 quadMax = quadOrigin + float2(0.5) - float2(1.0 / max(atlasRes, 256.0));
    float2 baseAtlasUv = quadOrigin + uv * 0.5;

    Texture2D<float4> sm = gSampledTextures[NonUniformResourceIndex(shadowIdx)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(samplerIdx)];
    float texel = 1.0 / max(atlasRes, 256.0);
    float depthBias = 0.0018 + 0.0008 * float(cascadeIdx);
    float lit = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float2 suv = clamp(baseAtlasUv + float2(dx, dy) * texel, quadMin, quadMax);
            float mapZ = sm.SampleLevel(samp, suv, 0.0).x;
            // Reversed-Z shadow map: larger Z is closer to light
            lit += (ndc.z >= mapZ - depthBias) ? 1.0 : 0.0;
        }
    }
    return lit / 9.0;
}

float sampleCsm4Cascades(float3 posCamRel, float3 N, float linearDepth, ResolveScenePointers p) {
    if (p.shadowMapSampledIndex == 0xFFFFFFFFu) {
        return 1.0;
    }
    uint c = 3u;
    if (linearDepth < p.cascadeSplits.x) c = 0u;
    else if (linearDepth < p.cascadeSplits.y) c = 1u;
    else if (linearDepth < p.cascadeSplits.z) c = 2u;
    return sampleCascadePcf3x3(posCamRel, N, c, p.cascadeViewProj[c], p.shadowMapSampledIndex,
                               p.shadowSamplerIndex, p.shadowAtlasRes);
}

float sampleLocalShadowPcf3x3(float3 posCamRel, float3 N, uint slot, ResolveScenePointers p) {
    if (p.localShadowMapSampledIndex == 0xFFFFFFFFu || slot >= 4u) {
        return 1.0;
    }
    return sampleCascadePcf3x3(posCamRel, N, slot, p.localShadowViewProj[slot],
                               p.localShadowMapSampledIndex, p.shadowSamplerIndex,
                               p.localShadowAtlasRes);
}

float3 decodeSpotDirection(uint xyPacked, uint zPacked) {
    float dx = f16tof32(xyPacked & 0xFFFFu);
    float dy = f16tof32((xyPacked >> 16u) & 0xFFFFu);
    float dz = f16tof32(zPacked & 0xFFFFu);
    float3 d = float3(dx, dy, dz);
    float len = length(d);
    return (len > 1e-4) ? (d / len) : -kWorldUp;
}

float sampleVsmPcf3x3(float3 posCamRel, float3 N, float linearDepth, ResolveScenePointers p) {
    if (p.vsmPageTable == nullptr || p.vsmPhysicalPoolSampledIndex == 0xFFFFFFFFu) {
        return sampleCsm4Cascades(posCamRel, N, linearDepth, p);
    }
    uint c = 3u;
    if (linearDepth < p.cascadeSplits.x) c = 0u;
    else if (linearDepth < p.cascadeSplits.y) c = 1u;
    else if (linearDepth < p.cascadeSplits.z) c = 2u;

    float normalBias = 0.015 * kUnitsPerMetre * pow(2.0, float(c)); // world-space offset
    float4 lClip = mulMat4(p.cascadeViewProj[c], float4(posCamRel + N * normalBias, 1.0));
    float3 ndc = lClip.xyz / max(abs(lClip.w), 1e-6);
    float2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x <= 0.001 || uv.x >= 0.999 || uv.y <= 0.001 || uv.y >= 0.999 || ndc.z <= 0.0 ||
        ndc.z >= 1.0) {
        return 1.0;
    }

    uint px = min(uint(uv.x * 8.0), 7u);
    uint py = min(uint(uv.y * 8.0), 7u);
    uint entry = p.vsmPageTable[c * 64u + py * 8u + px];
    if ((entry & 0x80000000u) == 0u) {
        return 1.0;
    }
    uint physX = entry & 0xFFu;
    uint physY = (entry >> 8u) & 0xFFu;
    float2 localTileUv = frac(uv * 8.0);

    float2 tileOrigin = float2(float(physX), float(physY)) / 8.0;
    float poolRes = 2048.0;
    float texel = 1.0 / poolRes;
    float2 tileMin = tileOrigin + float2(texel);
    float2 tileMax = tileOrigin + float2(1.0 / 8.0) - float2(texel);
    float2 basePoolUv = tileOrigin + localTileUv / 8.0;

    Texture2D<float4> vsmTex =
        gSampledTextures[NonUniformResourceIndex(p.vsmPhysicalPoolSampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(p.shadowSamplerIndex)];
    float depthBias = 0.0015 + 0.0006 * float(c);
    float lit = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float2 suv = clamp(basePoolUv + float2(dx, dy) * texel, tileMin, tileMax);
            float mapZ = vsmTex.SampleLevel(samp, suv, 0.0).x;
            lit += (ndc.z >= mapZ - depthBias) ? 1.0 : 0.0;
        }
    }
    return lit / 9.0;
}

void evaluateDirectLight(GpuLight l, uint li, float3 posCamRel, float3 V, float3 N, float3 T,
                         float3 B, float linearDepth, OpenPbrSlab bsdf, ResolveScenePointers p,
                         inout float3 radiance) {
    uint lType = lightType(l);
    if (lType == kLightAreaRect) {
        // Analytical Heitz LTC Rectangular Area Light (zero noise specular + diffuse!)
        float3 rectNormal = decodeLightAxis(l);
        float3 baseCol = bsdf.mat.baseColorWeight.rgb * bsdf.mat.baseColorWeight.w;
        float metallic = clamp(bsdf.mat.baseParams.x, 0.0, 1.0);
        float rough = clamp(bsdf.mat.baseParams.y, 0.04, 1.0);
        float3 diffCol = baseCol * (1.0 - metallic);
        float f0Diel = pow((max(bsdf.mat.baseParams.z, 1.01) - 1.0) /
                           (max(bsdf.mat.baseParams.z, 1.01) + 1.0), 2.0);
        float3 f0 = lerp(float3(f0Diel), baseCol, metallic);
        LtcEvalResult ltc = evaluateRectAreaLightLtc(
            posCamRel, N, V, l.posOrDirAndType.xyz, rectNormal, l.radiusAndRange.x,
            l.radiusAndRange.z, l.radiusAndRange.w, rough, diffCol, f0,
            l.colorAndIntensity.rgb * l.colorAndIntensity.w, l.radiusAndRange.y);
        radiance += ltc.diffuse + ltc.specular;
        return;
    }

    // Shared light model (common/Lights.slang): directional, point, spot (smooth cone),
    // area sphere (point approximation with the sphere's intensity)
    LightIncidence inc = evaluateLightIncidence(l, posCamRel);
    if (!inc.valid) {
        return;
    }
    float3 L = inc.wi;
    float atten = 1.0;
    if (lType == kLightDirectional) {
        if ((p.flags & 1u) != 0u && li == 0u) {
            if ((p.flags & 16u) != 0u) {
                atten *= sampleVsmPcf3x3(posCamRel, N, linearDepth, p);
            } else {
                atten *= sampleCsm4Cascades(posCamRel, N, linearDepth, p);
            }
        }
    } else if ((p.flags & 1u) != 0u && (l.flags & 1u) != 0u && l.shadowSlot < 4u) {
        atten *= sampleLocalShadowPcf3x3(posCamRel, N, l.shadowSlot, p);
    }

    float NdotL = max(dot(N, L), 0.0);
    if (NdotL > 0.0 && atten > 1e-5) {
        BsdfEval e = bsdf.eval(V, L, N, T, B);
        radiance += e.f * (inc.Li * (atten * NdotL));
    }
}

void applyProjectedDecals(float3 posCamRel, ResolveScenePointers p, inout GpuMaterial mat) {
    if (p.decalCount == 0u || p.decals == nullptr) {
        return;
    }
    for (uint di = 0u; di < p.decalCount; ++di) {
        GpuDecal dec = p.decals[di];
        float3 localP = mulMat4(dec.invModelMatrix, float4(posCamRel, 1.0)).xyz;
        if (abs(localP.x) > 0.5 || abs(localP.y) > 0.5 || abs(localP.z) > 0.5) {
            continue;
        }
        // Projection along local +Z (up). Former local (x = right, y = up, z = back) is now
        // (x = forward, y = right, z = up): former uv (x_old, z_old) = (y, -x).
        float2 duv = float2(localP.y, -localP.x) + 0.5;
        float4 col = dec.baseColorAndOpacity;
        if (dec.albedoTexIndex != 0xFFFFFFFFu && dec.samplerIndex != 0xFFFFFFFFu) {
            float4 tex = gSampledTextures[NonUniformResourceIndex(dec.albedoTexIndex)]
                             .SampleLevel(gSamplers[NonUniformResourceIndex(dec.samplerIndex)], duv,
                                          0.0);
            col *= tex;
        }
        // Smooth edge fade inside decal box
        float3 edge = saturate((0.5 - abs(localP)) * 10.0);
        float alpha = saturate(col.a * edge.x * edge.y * edge.z);
        if (alpha > 1e-3) {
            mat.baseColorWeight.rgb = lerp(mat.baseColorWeight.rgb, col.rgb, alpha);
            if (dec.roughnessOverride >= 0.0) {
                mat.baseParams.y = lerp(mat.baseParams.y, dec.roughnessOverride, alpha);
            }
            if (dec.metallicOverride >= 0.0) {
                mat.baseParams.x = lerp(mat.baseParams.x, dec.metallicOverride, alpha);
            }
        }
    }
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

    // Sky / background pixel (physical sky+clouds OR bound HDRI environment)
    float cloudCov = ((p.flags & 8u) != 0u) ? p.cloudCoverage : 0.0;
    if (rawVis == 0u) {
        float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
        float3 rayDir = normalize(farPt);
        float3 skyRad = evaluatePhysicalSkyWithClouds(rayDir, sky, (p.flags & 4u) != 0u, cloudCov);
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
        flipShadingFrame(N, hit.tangent, hit.bitangent);
    }

    ResolvedSurfaceMaterial rm =
        resolveMaterialTextures(rawMat, hit.uv, N, hit.tangent, hit.bitangent, 0.0);
    GpuMaterial mat = rm.mat;
    N = rm.normal;
    hit.tangent = rm.tangent;
    hit.bitangent = rm.bitangent;

    // Apply projected deferred/visibility decals inside OBB volume
    applyProjectedDecals(hit.posCamRel, p, mat);

    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    float ao = rm.ao;
    if ((p.flags & 2u) != 0u && p.gtaoSampledIndex != 0xFFFFFFFFu) {
        ao *= gSampledTextures[NonUniformResourceIndex(p.gtaoSampledIndex)]
                  .Load(int3(int(tid.x), int(tid.y), 0))
                  .x;
    }

    float3 radiance = bsdf.emission();
    float linearDepth = length(hit.posCamRel);

    // Direct lighting evaluated via Clustered Light Grid (when enabled) or full loop
    if (p.useClusteredLights != 0u && p.clusterGrid != nullptr &&
        p.clusterLightIndices != nullptr && p.clusterGridZ > 0u) {
        uint gx = uint(p.clusterDepthParams.z + 0.5);
        uint gy = uint(p.clusterDepthParams.w + 0.5);
        uint cx = min(uint(uv.x * float(gx)), gx - 1u);
        uint cy = min(uint(uv.y * float(gy)), gy - 1u);
        float viewZ = mulMat4(cam.view, float4(hit.posCamRel, 1.0)).x; // view +X = depth
        float nearZ = max(p.clusterDepthParams.x, 0.01 * kUnitsPerMetre);
        float farZ = max(p.clusterDepthParams.y, nearZ + 1.0 * kUnitsPerMetre);
        float zNorm = log2(max(viewZ, nearZ) / nearZ) / max(log2(farZ / nearZ), 1e-4);
        uint cz = min(uint(clamp(zNorm, 0.0, 0.9999) * float(p.clusterGridZ)), p.clusterGridZ - 1u);
        uint clusterIdx = (cz * gy + cy) * gx + cx;
        ClusterLightGridHeader hdr = p.clusterGrid[clusterIdx];
        for (uint ci = 0u; ci < hdr.count; ++ci) {
            uint li = p.clusterLightIndices[hdr.offset + ci];
            if (li < p.lightCount) {
                evaluateDirectLight(p.lights[li], li, hit.posCamRel, V, N, hit.tangent,
                                    hit.bitangent, linearDepth, bsdf, p, radiance);
            }
        }
    } else {
        for (uint li = 0u; li < p.lightCount; ++li) {
            evaluateDirectLight(p.lights[li], li, hit.posCamRel, V, N, hit.tangent, hit.bitangent,
                                linearDepth, bsdf, p, radiance);
        }
    }

    // IBL ambient contribution (prefiltered HDRI diffuse/specular when bound, else sky+clouds)
    float3 irr = evaluateSkyAmbientIrradiance(N, sky);
    float3 R = reflect(-V, N);
    float NdotV = max(dot(N, V), 1e-4);
    float3 baseCol = mat.baseColorWeight.rgb * mat.baseColorWeight.w;
    float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
    float rough = clamp(mat.baseParams.y, 0.04, 1.0);
    float3 specIbl = evaluateIblSpecular(R, rough, sky, (p.flags & 4u) != 0u, cloudCov);
    float3 F = lerp(float3(fresnelDielectric(NdotV, max(mat.baseParams.z, 1.01))), baseCol,
                    metallic);
    float iblScale = (sky.iblEnvSampledIndex != 0xFFFFFFFFu) ? 1.0 : 0.35;
    float3 ambDiff = baseCol * (1.0 - metallic) * (1.0 - F) * irr * iblScale;
    float3 ambSpec = F * specIbl * iblScale;
    if ((p.ddgiVolume.flags & 1u) != 0u) {
        // Dynamic Diffuse Global Illumination replaces flat ambient diffuse with ray-traced probe GI!
        float3 ddgiIrr = sampleDdgiIrradiance(hit.posCamRel, N, V, p.ddgiVolume);
        ambDiff = baseCol * (1.0 - metallic) * (1.0 - F) * (ddgiIrr * kInvPi);
    }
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
