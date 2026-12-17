// ResolveScenePointers, decals and the modules of the opaque shading whose IBL specular the SSR
// replaces
#include "cyveyl/raster/OpaqueShading.slang"

struct HizSsrParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    // Former 8-byte padding slot (layout unchanged). When the renderer fills it, SSR REPLACES the
    // prefiltered IBL specular already present in hdrIn by the traced reflection (blend by
    // confidence) instead of adding on top of it; nullptr keeps the legacy additive behaviour.
    GpuSkyParams* sky;
    uint visBufferSampledIndex;
    uint depthSampledIndex;
    uint hizSampledIndex; // unused: the march reads the full-resolution depth (see csHizSsr)
    uint hdrInSampledIndex;
    uint linearSamplerIndex;
    uint hdrOutStorageIndex;
    uint width;
    uint height;
    float intensity;
    float maxRoughness;
    float maxDistance; // cm
    float thickness;   // cm
    // Parameters of the opaque shading that produced hdrIn (visibility resolve or Forward+). The
    // IBL specular it added is re-evaluated from them (decals, GTAO, atmosphere flags, cloud
    // coverage) so the SSR removes exactly that term; nullptr keeps the additive behaviour.
    ResolveScenePointers* resolve;
};

struct HizSsrPush {
    HizSsrParams* params;
};

[[vk::push_constant]]
ConstantBuffer<HizSsrPush> pcSsr;

// IBL specular added to hdrIn by evaluateOpaqueAmbient() (raster/OpaqueShading.slang) for this
// surface: same Fresnel, roughness clamp, atmosphere flags, cloud coverage and ambient occlusion.
// Keep both in sync. `mat` has the decals applied, `ao` is the material AO times the GTAO.
float3 resolvedIblSpecular(GpuMaterial mat, float3 N, float3 V, float ao, GpuSkyParams sky,
                           ResolveScenePointers rp) {
    float3 R = reflect(-V, N);
    float NdotV = max(dot(N, V), 1e-4);
    float3 baseCol = mat.baseColorWeight.rgb * mat.baseColorWeight.w;
    float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
    float rough = clamp(mat.baseParams.y, 0.04, 1.0);
    float cloudCov = ((rp.flags & 8u) != 0u) ? rp.cloudCoverage : 0.0;
    float3 specIbl = evaluateIblSpecular(R, rough, sky, (rp.flags & 4u) != 0u, cloudCov);
    float3 F = lerp(float3(fresnelDielectric(NdotV, max(mat.baseParams.z, 1.01))), baseCol,
                    metallic);
    float iblScale = (sky.iblEnvSampledIndex != 0xFFFFFFFFu) ? 1.0 : 0.35;
    return F * specIbl * iblScale * ao;
}

// Mode 1 Pure Raster — Hierarchical Hi-Z Screen-Space Reflections (Reversed-Z)
[shader("compute")]
[numthreads(8, 8, 1)]
void csHizSsr(uint3 tid : SV_DispatchThreadID) {
    HizSsrParams p = pcSsr.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(p.visBufferSampledIndex)];
    Texture2D<float4> depthTex = gSampledTextures[NonUniformResourceIndex(p.depthSampledIndex)];
    Texture2D<float4> hdrIn = gSampledTextures[NonUniformResourceIndex(p.hdrInSampledIndex)];
    SamplerState linSamp = gSamplers[NonUniformResourceIndex(p.linearSamplerIndex)];
    RWTexture2D<float4> hdrOut = gStorageTextures[NonUniformResourceIndex(p.hdrOutStorageIndex)];

    int3 coord = int3(int(tid.x), int(tid.y), 0);
    float4 baseHdr = hdrIn.Load(coord);
    uint rawVis = visTex.Load(coord);
    if (rawVis == 0u || p.intensity <= 1e-4) {
        hdrOut[tid.xy] = baseHdr;
        return;
    }

    GpuCameraData cam = p.camera[0];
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
    bool replaceIbl = p.sky != nullptr && p.resolve != nullptr;
    if (replaceIbl) {
        // Material debug views (albedo, roughness/metallic, normals) replaced the shaded radiance
        uint debugView = p.resolve[0].debugViewMode;
        if (debugView == 7u || debugView == 8u || debugView == 4u) {
            hdrOut[tid.xy] = baseHdr;
            return;
        }
        // The surface was shaded with its decals: reflect with the same material
        applyProjectedDecals(hit.posCamRel, p.resolve[0], mat);
    }

    float rough = clamp(mat.baseParams.y, 0.02, 1.0);
    if (rough > p.maxRoughness) {
        hdrOut[tid.xy] = baseHdr;
        return;
    }

    float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
    float ior = max(mat.baseParams.z, 1.01);
    float3 baseCol = mat.baseColorWeight.rgb * mat.baseColorWeight.w;
    float NdotV = max(dot(N, V), 1e-4);
    float3 F = lerp(float3(fresnelDielectric(NdotV, ior) * clamp(mat.specularColorWeight.w, 0.0, 1.0)),
                    baseCol, metallic);
    float roughFade = saturate(1.0 - rough / max(p.maxRoughness, 0.01));
    roughFade *= roughFade;

    float3 R = normalize(reflect(-V, N));
    // All march lengths below are world-space (metres x kUnitsPerMetre)
    float3 rayStart = hit.posCamRel + N * (0.035 * kUnitsPerMetre);
    float nearP = max(cam.cameraDeltaAndNear.w, 0.01 * kUnitsPerMetre);
    uint maxMip = 3u; // coarsest refinement level of the march

    // Coarse-to-fine Reversed-Z ray-march against the full-resolution depth.
    //  * every sample is tested against the depth of the pixel under it (point load). The Hi-Z
    //    pyramid of the culling keeps the FARTHEST depth of each cell (min in reversed Z): a ray
    //    is behind it only once it is behind everything in the cell, so marching it skipped thin
    //    objects and silhouettes in front of the sky. A ray-march needs the nearest depth (max),
    //    which the engine does not build;
    //  * `mip` is the refinement level: it only drives the step length. The march steps back
    //    and halves the step on a potential hit, and lengthens it after consecutive misses,
    //  * hitUv is the refined hit, initialised from the detected hit sample.
    bool foundHit = false;
    float2 hitUv = uv;
    float tPrev = 0.05 * kUnitsPerMetre;
    float tCur = 0.12 * kUnitsPerMetre;
    float stepLen = 0.12 * kUnitsPerMetre;
    int mip = int(min(2u, maxMip));
    uint missStreak = 0u;
    uint depthW;
    uint depthH;
    depthTex.GetDimensions(depthW, depthH);

    for (uint iter = 0u; iter < 64u; ++iter) {
        if (tCur > p.maxDistance) {
            break;
        }
        float3 samplePos = rayStart + R * tCur;
        float4 clip = mulMat4(cam.viewProj, float4(samplePos, 1.0));
        if (clip.w <= 1e-4) {
            break;
        }
        float3 ndc = clip.xyz / clip.w;
        float2 suv = ndc.xy * 0.5 + 0.5;
        if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998 || ndc.z <= 0.0) {
            break;
        }

        int2 texel = clamp(int2(suv * float2(float(depthW), float(depthH))), int2(0),
                           int2(int(depthW) - 1, int(depthH) - 1));
        float sceneZ = depthTex.Load(int3(texel, 0)).x;

        // Reversed-Z: smaller ndc.z means farther behind the scene surface
        if (sceneZ > 1e-5 && ndc.z < sceneZ) {
            missStreak = 0u;
            if (mip > 0) {
                // Step back and refine one level for a finer intersection
                tCur = tPrev;
                stepLen = max(stepLen * 0.5, 0.02 * kUnitsPerMetre);
                mip -= 1;
            } else {
                // Linear depth thickness check to reject distant background false hits
                float rayLinZ = linearizeReversedZ(ndc.z, nearP);
                float sceneLinZ = linearizeReversedZ(sceneZ, nearP);
                float dz = rayLinZ - sceneLinZ;
                if (dz >= -0.02 * kUnitsPerMetre && dz <= p.thickness + rayLinZ * 0.04) {
                    hitUv = suv;
                    // 4-step binary refinement along [tPrev, tCur]
                    float lo = tPrev;
                    float hi = tCur;
                    for (uint b = 0u; b < 4u; ++b) {
                        float mid = 0.5 * (lo + hi);
                        float4 mc = mulMat4(cam.viewProj, float4(rayStart + R * mid, 1.0));
                        float3 mn = mc.xyz / max(mc.w, 1e-5);
                        float2 muv = clamp(mn.xy * 0.5 + 0.5, float2(0.002), float2(0.998));
                        int2 mt = clamp(int2(muv * float2(float(depthW), float(depthH))), int2(0),
                                        int2(int(depthW) - 1, int(depthH) - 1));
                        float mz = depthTex.Load(int3(mt, 0)).x;
                        if (mn.z < mz) {
                            hi = mid;
                            hitUv = muv;
                        } else {
                            lo = mid;
                        }
                    }
                    foundHit = true;
                    break;
                }
                tPrev = tCur;
                tCur += stepLen;
                stepLen = min(stepLen * 1.15, 0.85 * kUnitsPerMetre);
            }
        } else {
            tPrev = tCur;
            tCur += stepLen;
            stepLen = min(stepLen * 1.18, 1.25 * kUnitsPerMetre);
            // Coarsen again after a run of empty steps (longer steps)
            if (++missStreak >= 3u && mip < int(maxMip)) {
                mip += 1;
                missStreak = 0u;
                stepLen = min(stepLen * 2.0, 2.5 * kUnitsPerMetre);
            }
        }
    }

    if (!foundHit) {
        hdrOut[tid.xy] = baseHdr;
        return;
    }

    float2 edgeDist = min(hitUv, float2(1.0) - hitUv);
    float edgeFade = saturate(min(edgeDist.x, edgeDist.y) * 10.0);
    float3 reflColor = hdrIn.SampleLevel(linSamp, hitUv, 0.0).rgb;
    float weight = saturate(p.intensity * roughFade * edgeFade);
    float3 finalRgb;
    if (replaceIbl) {
        // Replace (not add) the IBL specular of the opaque shading by the traced reflection,
        // proportionally to the SSR confidence
        ResolveScenePointers rp = p.resolve[0];
        float ao = rm.ao;
        if ((rp.flags & 2u) != 0u && rp.gtaoSampledIndex != 0xFFFFFFFFu) {
            ao *= gSampledTextures[NonUniformResourceIndex(rp.gtaoSampledIndex)].Load(coord).x;
        }
        float3 iblSpec = resolvedIblSpecular(mat, N, V, ao, p.sky[0], rp);
        finalRgb = baseHdr.rgb + (F * reflColor - iblSpec) * weight;
    } else {
        finalRgb = baseHdr.rgb + F * reflColor * weight;
    }
    hdrOut[tid.xy] = float4(min(max(finalRgb, float3(0.0)), float3(64.0)), 1.0);
}
