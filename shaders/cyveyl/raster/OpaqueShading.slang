#ifndef CYVEYL_RASTER_OPAQUE_SHADING_SLANG
#define CYVEYL_RASTER_OPAQUE_SHADING_SLANG

// Opaque surface shading shared by the visibility-buffer resolve (RasterPure, compute) and the
// Forward+ pass (RasterForward, fragment): parameters, shadows, decals, direct and ambient light.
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
import cyveyl.raster.ShadowCommon;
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
    float4 cascadeSplits; // radius (cm) covered by each cascade; informative, the cascade is
                          // selected by box containment (raster/ShadowCommon.slang)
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

// 3x3 PCF in one tile of a 2x2 shadow atlas. `zRef` is the largest stored depth that still
// lights the receiver (reversed-Z: larger = closer to the light).
float sampleShadowAtlasPcf3x3(float2 uv, uint tile, float zRef, uint shadowIdx, uint samplerIdx,
                              float atlasRes) {
    float2 quadOrigin = float2(float(tile & 1u) * 0.5, float(tile >> 1u) * 0.5);
    float2 quadMin = quadOrigin + float2(1.0 / max(atlasRes, 256.0));
    float2 quadMax = quadOrigin + float2(0.5) - float2(1.0 / max(atlasRes, 256.0));
    float2 baseAtlasUv = quadOrigin + uv * 0.5;

    Texture2D<float4> sm = gSampledTextures[NonUniformResourceIndex(shadowIdx)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(samplerIdx)];
    float texel = 1.0 / max(atlasRes, 256.0);
    float lit = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float2 suv = clamp(baseAtlasUv + float2(dx, dy) * texel, quadMin, quadMax);
            float mapZ = sm.SampleLevel(samp, suv, 0.0).x;
            lit += (mapZ <= zRef) ? 1.0 : 0.0;
        }
    }
    return lit / 9.0;
}

// Directional shadow from the 2x2 cascade atlas. The cascade is the finest one whose BOX
// contains the receiver (not a view-depth split: the split spheres exceed the boxes), so a
// point leaving a cascade falls back to the next one instead of being lit.
float sampleCsm4Cascades(float3 posCamRel, float3 N, float linearDepth, ResolveScenePointers p) {
    if (p.shadowMapSampledIndex == 0xFFFFFFFFu) {
        return 1.0;
    }
    float tileRes = max(p.shadowAtlasRes, 256.0) * 0.5;
    uint c;
    float3 ndc;
    float texelWorld;
    // 2 texels of margin: the 3x3 kernel stays inside the cascade tile
    if (!selectShadowCascade(p.cascadeViewProj, posCamRel, N, tileRes, 2.0 / tileRes, 0u, c, ndc,
                             texelWorld)) {
        return 1.0;
    }
    float zRef = orthoShadowReferenceDepth(p.cascadeViewProj[c], ndc.z, texelWorld);
    return sampleShadowAtlasPcf3x3(ndc.xy * 0.5 + 0.5, c, zRef, p.shadowMapSampledIndex,
                                   p.shadowSamplerIndex, p.shadowAtlasRes);
}

// Local (spot / point) light shadow from the 2x2 atlas, perspective projection. The biases are
// world distances sized on the shadow texel at the receiver: they depend neither on the atlas
// slot nor (as a constant NDC bias does) on the square of the distance to the light.
float sampleLocalShadowPcf3x3(float3 posCamRel, float3 N, float3 L, uint slot,
                              ResolveScenePointers p) {
    if (p.localShadowMapSampledIndex == 0xFFFFFFFFu || slot >= 4u) {
        return 1.0;
    }
    Mat4Col lightVP = p.localShadowViewProj[slot];
    float tileRes = max(p.localShadowAtlasRes, 256.0) * 0.5;
    float d0 = mulMat4(lightVP, float4(posCamRel, 1.0)).w;
    if (d0 <= 0.0) {
        return 1.0; // behind the light
    }
    float texelWorld = perspectiveShadowTexelWorld(lightVP, d0, tileRes);
    float4 lClip = mulMat4(lightVP, float4(posCamRel + shadowNormalOffset(N, L, texelWorld), 1.0));
    if (lClip.w <= 0.0) {
        return 1.0;
    }
    float3 ndc = lClip.xyz / lClip.w;
    float2 uv = ndc.xy * 0.5 + 0.5;
    float margin = 2.0 / tileRes;
    if (uv.x <= margin || uv.x >= 1.0 - margin || uv.y <= margin || uv.y >= 1.0 - margin ||
        ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    float zRef = perspectiveShadowReferenceDepth(lightVP, lClip.w, texelWorld);
    return sampleShadowAtlasPcf3x3(uv, slot, zRef, p.localShadowMapSampledIndex,
                                   p.shadowSamplerIndex, p.localShadowAtlasRes);
}

float3 decodeSpotDirection(uint xyPacked, uint zPacked) {
    float dx = f16tof32(xyPacked & 0xFFFFu);
    float dy = f16tof32((xyPacked >> 16u) & 0xFFFFu);
    float dz = f16tof32(zPacked & 0xFFFFu);
    float3 d = float3(dx, dy, dz);
    float len = length(d);
    return (len > 1e-4) ? (d / len) : -kWorldUp;
}

// Directional shadow from the virtual shadow map: finest clipmap whose box contains the receiver
// AND whose page is mapped. An unmapped page (pool overflow, page requested by nobody) falls
// back to the coarser clipmaps instead of being lit.
float sampleVsmPcf3x3(float3 posCamRel, float3 N, float linearDepth, ResolveScenePointers p) {
    if (p.vsmPageTable == nullptr || p.vsmPhysicalPoolSampledIndex == 0xFFFFFFFFu) {
        return sampleCsm4Cascades(posCamRel, N, linearDepth, p);
    }
    const float kVirtualRes = 2048.0; // 8 x 8 pages of 256 px per clipmap
    uint first = 0u;
    while (first < kShadowCascadeCount) {
        uint c;
        float3 ndc;
        float texelWorld;
        // Same margin (2 virtual texels) as the page marking of VirtualShadowMap.slang
        if (!selectShadowCascade(p.cascadeViewProj, posCamRel, N, kVirtualRes, 2.0 / kVirtualRes,
                                 first, c, ndc, texelWorld)) {
            return 1.0;
        }
        first = c + 1u;
        float2 uv = ndc.xy * 0.5 + 0.5;
        uint px = min(uint(uv.x * 8.0), 7u);
        uint py = min(uint(uv.y * 8.0), 7u);
        uint entry = p.vsmPageTable[c * 64u + py * 8u + px];
        if ((entry & 0x80000000u) == 0u) {
            continue;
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
        float zRef = orthoShadowReferenceDepth(p.cascadeViewProj[c], ndc.z, texelWorld);
        float lit = 0.0;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                float2 suv = clamp(basePoolUv + float2(dx, dy) * texel, tileMin, tileMax);
                float mapZ = vsmTex.SampleLevel(samp, suv, 0.0).x;
                lit += (mapZ <= zRef) ? 1.0 : 0.0;
            }
        }
        return lit / 9.0;
    }
    return 1.0;
}

void evaluateDirectLight(GpuLight l, float3 posCamRel, float3 V, float3 N, float3 T, float3 B,
                         float linearDepth, OpenPbrSlab bsdf, ResolveScenePointers p,
                         inout float3 radiance) {
    uint lType = lightType(l);
    if (lType == kLightAreaRect) {
        // Analytical Heitz LTC Rectangular Area Light (zero noise specular + diffuse!)
        float3 rectNormal = decodeLightAxis(l);
        float3 baseCol = bsdf.mat.baseColorWeight.rgb * bsdf.mat.baseColorWeight.w;
        float metallic = clamp(bsdf.mat.baseParams.x, 0.0, 1.0);
        float rough = clamp(bsdf.mat.baseParams.y, 0.04, 1.0);
        float transW = clamp(bsdf.mat.diffuseAndSubsurface.y, 0.0, 1.0);
        float3 diffCol = baseCol * ((1.0 - metallic) * (1.0 - transW));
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
        // One directional light has the cascades, whatever its place in the list
        if ((p.flags & 1u) != 0u && l.shadowSlot == kSunShadowSlot) {
            if ((p.flags & 16u) != 0u) {
                atten *= sampleVsmPcf3x3(posCamRel, N, linearDepth, p);
            } else {
                atten *= sampleCsm4Cascades(posCamRel, N, linearDepth, p);
            }
        }
    } else if ((p.flags & 1u) != 0u && (l.flags & 1u) != 0u && l.shadowSlot < 4u) {
        atten *= sampleLocalShadowPcf3x3(posCamRel, N, L, l.shadowSlot, p);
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


// IBL / DDGI ambient term of an opaque surface, then the material debug views
float3 evaluateOpaqueAmbient(GpuMaterial mat, float3 N, float3 V, float3 posCamRel, float ao,
                             GpuSkyParams sky, ResolveScenePointers p, float cloudCov,
                             float3 radiance) {
    // IBL ambient contribution (prefiltered HDRI diffuse/specular when bound, else sky+clouds)
    float3 irr = evaluateSkyAmbientIrradiance(N, sky);
    float3 R = reflect(-V, N);
    float NdotV = max(dot(N, V), 1e-4);
    float3 baseCol = mat.baseColorWeight.rgb * mat.baseColorWeight.w;
    float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
    float rough = clamp(mat.baseParams.y, 0.04, 1.0);
    float3 specIbl = evaluateIblSpecular(R, rough, sky, (p.flags & 4u) != 0u, cloudCov);
    float specWeight = clamp(mat.specularColorWeight.w, 0.0, 1.0);
    float3 F = lerp(
        float3(fresnelDielectric(NdotV, max(mat.baseParams.z, 1.01)) * specWeight), baseCol, metallic);
    float iblScale = (sky.iblEnvSampledIndex != 0xFFFFFFFFu) ? 1.0 : 0.35;
    float3 ambDiff = baseCol * (1.0 - metallic) * (1.0 - F) * irr * iblScale;
    float3 ambSpec = F * specIbl * iblScale;
    if ((p.ddgiVolume.flags & 1u) != 0u) {
        // Dynamic Diffuse Global Illumination replaces flat ambient diffuse with ray-traced probe GI!
        float3 ddgiIrr = sampleDdgiIrradiance(posCamRel, N, V, p.ddgiVolume);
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
    return radiance;
}

#endif // CYVEYL_RASTER_OPAQUE_SHADING_SLANG
