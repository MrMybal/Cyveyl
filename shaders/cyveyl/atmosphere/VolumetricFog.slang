import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.atmosphere.SkyAndMultiScale;
import cyveyl.pathtracing.RayQueryCommon;
import cyveyl.raster.ShadowCommon;

struct VolumetricFogParams {
    Mat4Col cascadeViewProj[4];
    float4 cascadeSplits; // informative: the cascade is selected by box containment
    float4 fogParams; // x = density (per cm), y = heightFalloff (per cm), z = anisotropy(g),
                      // w = fog base height RELATIVE TO THE CAMERA (worldBaseHeight - cameraWorldZ, cm)
    float4 rangeParams; // x = nearZ, y = farZ (view depth, cm), z = shadowAtlasRes, w = unused
    GpuCameraData* camera;
    GpuSkyParams* sky;
    GpuRtMeshData* rtMeshes;
    GpuRtInstanceData* rtInstances;
    GpuMaterial* materials;
    uint froxelW;
    uint froxelH;
    uint froxelSlices;
    uint tlasIndex; // 0xFFFFFFFF = use CSM shadow atlas
    uint shadowMapSampledIndex;
    uint shadowSamplerIndex;
    uint scatterStorageIndex;
    uint scatterSampledIndex;
    uint accumStorageIndex;
    uint accumSampledIndex;
    uint depthSampledIndex;
    uint hdrInSampledIndex;
    uint hdrOutStorageIndex;
    uint width;
    uint height;
    uint flags; // bit0=useShadows, bit1=use Virtual Shadow Map (vsmPageTableAddr) instead of CSM
    // ---- appended (offset 408): VSM shadowing, same page table / pool as the raster resolve ----
    uint64_t vsmPageTableAddr;        // uint* (256 u32: bit31=valid | physY<<8 | physX), 0 = none
    uint vsmPhysicalPoolSampledIndex; // 2048x2048 physical pool (8x8 tiles of 256 px)
    // ---- appended (offset 420): world anchor of the density noise ----
    float3 noiseOrigin; // camera world position in noise space (see fogNoiseCoord), wrapped
};
// Scalar layout (most aligned first, as the C++ side): cascadeViewProj[4] @0, cascadeSplits @256,
// fogParams @272, rangeParams @288, 5 pointers @304..343, froxelW..flags (16 x u32) @344..407,
// vsmPageTableAddr @408, vsmPhysicalPoolSampledIndex @416, noiseOrigin @420 -> 432 bytes.

struct VolumetricFogPush {
    VolumetricFogParams* params;
};

[[vk::push_constant]]
ConstantBuffer<VolumetricFogPush> pc;

float sliceToDepth(float sliceNorm, float nearZ, float farZ) {
    return nearZ * pow(farZ / max(nearZ, 1e-3 * kUnitsPerMetre), saturate(sliceNorm));
}

float depthToSlice(float depth, float nearZ, float farZ) {
    float d = clamp(depth, nearZ, farZ);
    return log(d / max(nearZ, 1e-3 * kUnitsPerMetre)) /
           max(log(farZ / max(nearZ, 1e-3 * kUnitsPerMetre)), 1e-4);
}

// Froxel slices are distributed in VIEW-SPACE depth (same quantity as the composite pass, which
// linearizes the reversed-Z depth buffer). For a froxel ray of unit direction viewDir, the
// view-space depth (view +X, forward) grows by viewZPerUnit per unit of ray length.
float viewZPerUnitLength(GpuCameraData cam, float3 viewDir) {
    return max(mulMat4Dir(cam.view, viewDir).x, 1e-3);
}

// Froxel centres are not surfaces: no normal offset, single tap (the fog integrates many
// froxels). Cascade selected by box containment, as for the surfaces (ShadowCommon).
float sampleFroxelCsmShadow(float3 posCamRel, VolumetricFogParams p) {
    if ((p.flags & 1u) == 0u || p.shadowMapSampledIndex == 0xFFFFFFFFu) {
        return 1.0;
    }
    float tileRes = max(p.rangeParams.z, 256.0) * 0.5;
    uint c;
    float3 ndc;
    float texelWorld;
    if (!selectShadowCascade(p.cascadeViewProj, posCamRel, float3(0.0), tileRes, 1.0 / tileRes,
                             0u, c, ndc, texelWorld)) {
        return 1.0;
    }
    float2 quadOrigin = float2(float(c & 1u) * 0.5, float(c >> 1u) * 0.5);
    float2 atlasUv = quadOrigin + (ndc.xy * 0.5 + 0.5) * 0.5;
    Texture2D<float4> sm = gSampledTextures[NonUniformResourceIndex(p.shadowMapSampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(p.shadowSamplerIndex)];
    float mapZ = sm.SampleLevel(samp, atlasUv, 0.0).x;
    return (mapZ <= orthoShadowReferenceDepth(p.cascadeViewProj[c], ndc.z, texelWorld)) ? 1.0
                                                                                        : 0.0;
}

// Single-tap VSM lookup, mirroring sampleVsmPcf3x3() of OpaqueShading.slang. The pages are
// requested by the visible surfaces only: a froxel whose page is unmapped falls back to the
// coarser clipmaps, and is lit (no known occluder) when none of them is mapped either.
float sampleFroxelVsmShadow(float3 posCamRel, VolumetricFogParams p) {
    if (p.vsmPageTableAddr == 0ull || p.vsmPhysicalPoolSampledIndex == 0xFFFFFFFFu) {
        return sampleFroxelCsmShadow(posCamRel, p);
    }
    const float kVirtualRes = 2048.0;
    uint* pageTable = reinterpret<uint*>(p.vsmPageTableAddr);
    uint first = 0u;
    while (first < kShadowCascadeCount) {
        uint c;
        float3 ndc;
        float texelWorld;
        if (!selectShadowCascade(p.cascadeViewProj, posCamRel, float3(0.0), kVirtualRes,
                                 2.0 / kVirtualRes, first, c, ndc, texelWorld)) {
            return 1.0;
        }
        first = c + 1u;
        float2 uv = ndc.xy * 0.5 + 0.5;
        uint px = min(uint(uv.x * 8.0), 7u);
        uint py = min(uint(uv.y * 8.0), 7u);
        uint entry = pageTable[c * 64u + py * 8u + px];
        if ((entry & 0x80000000u) == 0u) {
            continue;
        }
        float2 tileOrigin = float2(float(entry & 0xFFu), float((entry >> 8u) & 0xFFu)) / 8.0;
        const float texel = 1.0 / 2048.0;
        float2 poolUv = clamp(tileOrigin + frac(uv * 8.0) / 8.0, tileOrigin + float2(texel),
                              tileOrigin + float2(1.0 / 8.0) - float2(texel));
        Texture2D<float4> vsmTex =
            gSampledTextures[NonUniformResourceIndex(p.vsmPhysicalPoolSampledIndex)];
        SamplerState samp = gSamplers[NonUniformResourceIndex(p.shadowSamplerIndex)];
        float mapZ = vsmTex.SampleLevel(samp, poolUv, 0.0).x;
        return (mapZ <= orthoShadowReferenceDepth(p.cascadeViewProj[c], ndc.z, texelWorld))
                   ? 1.0
                   : 0.0;
    }
    return 1.0;
}

// Density noise coordinate: 0.12 per metre, in the former Y-up axes. The noise is anchored to the
// WORLD: noiseOrigin is the camera's world position in the same space, computed in double
// precision and wrapped by the host (fbm3D has no period: the pattern changes once when the
// camera crosses a wrap boundary, every ~34 km).
float3 fogNoiseCoord(float3 posCamRel, VolumetricFogParams p) {
    return cyngineToYUp(posCamRel) * (0.12 * kMetresPerUnit) + p.noiseOrigin +
           float3(1.7, 0.4, 2.3);
}

// Radiance scattered towards the camera per unit of extinction: sun (Henyey-Greenstein) and sky
float3 fogSourceRadiance(float3 viewDir, float sunVis, GpuSkyParams sky, VolumetricFogParams p) {
    float3 sunDir = normalize(sky.sunDirAndIntensity.xyz);
    float phase = henyeyGreensteinPhase(dot(viewDir, sunDir), clamp(p.fogParams.z, -0.8, 0.92));
    float3 sunRad = float3(1.0, 0.95, 0.86) * max(sky.sunDirAndIntensity.w, 0.0) * 2.4;
    float3 ambSky = evaluateSkyAmbientIrradiance(kWorldUp, sky) * 0.25;
    return sunRad * sunVis * phase + ambSky * (1.0 / (4.0 * kPi));
}

// Optical depth of the height fog (no noise) along a ray leaving the camera in direction
// viewDir, between the ray lengths t0 and t1 (cm). The density is fogParams.x below the base
// height and decays exponentially above it: integrated in closed form on each side.
float heightFogOpticalDepth(float3 viewDir, float t0, float t1, VolumetricFogParams p) {
    float density = max(p.fogParams.x, 0.0);
    float falloff = max(p.fogParams.y, 0.0);
    float baseH = p.fogParams.w;
    float dz = viewDir.z;
    if (t1 <= t0) {
        return 0.0;
    }
    if (abs(dz) * falloff * (t1 - t0) < 1e-4) {
        // Constant density along the segment (horizontal ray or no height falloff)
        float h = max(0.0, 0.5 * (t0 + t1) * dz - baseH);
        return density * exp(-h * falloff) * (t1 - t0);
    }
    // Ray length at which the ray crosses the base height (clamped into the segment)
    float tBase = clamp(baseH / dz, t0, t1);
    float tau = 0.0;
    float2 seg[2] = {float2(t0, tBase), float2(tBase, t1)};
    for (int i = 0; i < 2; ++i) {
        float a = seg[i].x;
        float b = seg[i].y;
        if (b <= a) {
            continue;
        }
        if (0.5 * (a + b) * dz <= baseH) {
            tau += density * (b - a);
        } else {
            float ea = exp(-falloff * max(a * dz - baseH, 0.0));
            float eb = exp(-falloff * max(b * dz - baseH, 0.0));
            tau += density * abs(ea - eb) / (falloff * abs(dz));
        }
    }
    return tau;
}

// Pass 1: Inject height-fog density + sunlit Henyey-Greenstein inscattering into 3D froxel grid
[shader("compute")]
[numthreads(8, 4, 4)]
void csVolumetricInject(uint3 tid : SV_DispatchThreadID) {
    VolumetricFogParams p = pc.params[0];
    if (tid.x >= p.froxelW || tid.y >= p.froxelH || tid.z >= p.froxelSlices) {
        return;
    }

    GpuCameraData cam = p.camera[0];
    GpuSkyParams sky = p.sky[0];

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(p.froxelW), float(p.froxelH));
    float nearZ = p.rangeParams.x;
    float farZ = p.rangeParams.y;
    float z0 = sliceToDepth(float(tid.z) / float(p.froxelSlices), nearZ, farZ);
    float z1 = sliceToDepth(float(tid.z + 1u) / float(p.froxelSlices), nearZ, farZ);
    float zMid = 0.5 * (z0 + z1);

    float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
    float3 viewDir = normalize(farPt);
    // zMid is a view-space depth: convert to the distance along the froxel ray
    float3 posCamRel = viewDir * (zMid / viewZPerUnitLength(cam, viewDir));

    // Height-exponential density with subtle 3D organic FBM variation
    float baseDensity = max(p.fogParams.x, 0.0);
    float heightFalloff = max(p.fogParams.y, 0.0);
    float baseH = p.fogParams.w;
    float hDelta = max(0.0, posCamRel.z - baseH); // both camera-relative, along up (+Z)
    float noiseMod = 0.75 + 0.5 * fbm3D(fogNoiseCoord(posCamRel, p));
    // fogParams densities are per cm (hDelta * heightFalloff is unitless); the froxel grid stores
    // sigmaT and the inscattering per METRE (RGBA16F precision, same values as before the switch
    // to centimetres) and the accumulation pass integrates over ray lengths in metres.
    float sigmaT = baseDensity * exp(-hDelta * heightFalloff) * noiseMod * kUnitsPerMetre;

    float sunVis = 1.0;
    if (sigmaT > 1e-5 && (p.flags & 1u) != 0u) {
        float3 sunDir = normalize(sky.sunDirAndIntensity.xyz);
        if (p.tlasIndex != 0xFFFFFFFFu) {
            sunVis = traceShadowRay(p.tlasIndex, posCamRel, sunDir, 0.05 * kUnitsPerMetre,
                                    500.0 * kUnitsPerMetre, p.rtMeshes,
                                    p.rtInstances, p.materials)
                         ? 0.0
                         : 1.0;
        } else if ((p.flags & 2u) != 0u) {
            sunVis = sampleFroxelVsmShadow(posCamRel, p);
        } else {
            sunVis = sampleFroxelCsmShadow(posCamRel, p);
        }
    }

    float3 inscatter = sigmaT * fogSourceRadiance(viewDir, sunVis, sky, p);

    RWTexture2D<float4> outScatter =
        gStorageTextures[NonUniformResourceIndex(p.scatterStorageIndex)];
    uint2 texCoord = uint2(tid.x, tid.z * p.froxelH + tid.y);
    outScatter[texCoord] = float4(max(inscatter, float3(0.0)), sigmaT);
}

// Pass 2: Front-to-back analytical Beer-Lambert integration along Z slices
[shader("compute")]
[numthreads(8, 8, 1)]
void csVolumetricAccumulate(uint3 tid : SV_DispatchThreadID) {
    VolumetricFogParams p = pc.params[0];
    if (tid.x >= p.froxelW || tid.y >= p.froxelH) {
        return;
    }

    Texture2D<float4> scatterTex =
        gSampledTextures[NonUniformResourceIndex(p.scatterSampledIndex)];
    RWTexture2D<float4> accumOut =
        gStorageTextures[NonUniformResourceIndex(p.accumStorageIndex)];

    float nearZ = p.rangeParams.x;
    float farZ = p.rangeParams.y;
    float3 accumLight = float3(0.0);
    float transmittance = 1.0;
    GpuCameraData cam = p.camera[0];
    float2 uv = (float2(tid.xy) + 0.5) / float2(float(p.froxelW), float(p.froxelH));
    float3 viewDir = normalize(reconstructCameraRelativePos(uv, 0.0001, cam));
    float invCos = 1.0 / viewZPerUnitLength(cam, viewDir);

    for (uint s = 0u; s < p.froxelSlices; ++s) {
        float z0 = sliceToDepth(float(s) / float(p.froxelSlices), nearZ, farZ);
        float z1 = sliceToDepth(float(s + 1u) / float(p.froxelSlices), nearZ, farZ);
        // Ray length through the slice, in metres (sigmaT is stored per metre)
        float ds = max((z1 - z0) * invCos * kMetresPerUnit, 1e-4);

        uint2 coord = uint2(tid.x, s * p.froxelH + tid.y);
        float4 val = scatterTex.Load(int3(int(coord.x), int(coord.y), 0));
        float3 inscatter = val.rgb;
        float sigmaT = max(val.a, 0.0);

        float stepTrans = exp(-sigmaT * ds);
        float3 sliceInt = (sigmaT > 1e-5) ? (inscatter * (1.0 - stepTrans) / sigmaT)
                                          : (inscatter * ds);
        accumLight += transmittance * sliceInt;
        transmittance *= stepTrans;

        // Stored value = integral from the camera to the END (far boundary) of slice s
        accumOut[coord] = float4(accumLight, transmittance);
    }
}

// Pass 3: Screen-space froxel lookup + Beer-Lambert composite over HDR color buffer
[shader("compute")]
[numthreads(8, 8, 1)]
void csVolumetricComposite(uint3 tid : SV_DispatchThreadID) {
    VolumetricFogParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    Texture2D<float4> hdrIn = gSampledTextures[NonUniformResourceIndex(p.hdrInSampledIndex)];
    Texture2D<float4> depthTex = gSampledTextures[NonUniformResourceIndex(p.depthSampledIndex)];
    Texture2D<float4> accumTex = gSampledTextures[NonUniformResourceIndex(p.accumSampledIndex)];
    RWTexture2D<float4> hdrOut = gStorageTextures[NonUniformResourceIndex(p.hdrOutStorageIndex)];

    GpuCameraData cam = p.camera[0];
    float3 sceneCol = hdrIn.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
    float ndcZ = depthTex.Load(int3(int(tid.x), int(tid.y), 0)).x;

    float nearZ = p.rangeParams.x;
    float farZ = p.rangeParams.y;
    float linDepth = (ndcZ > 1e-6) ? linearizeReversedZ(ndcZ, cam.cameraDeltaAndNear.w) : farZ;

    float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
    float fx = clamp(uv.x * float(p.froxelW) - 0.5, 0.0, float(p.froxelW - 1u));
    float fy = clamp(uv.y * float(p.froxelH) - 0.5, 0.0, float(p.froxelH - 1u));
    // Accumulated texel s holds the integral up to the far boundary of slice s, i.e. continuous
    // slice coordinate (s + 1): read at coordinate c - 1 (no half-slice offset), and blend from
    // the camera (no fog) inside the first slice.
    float c = depthToSlice(linDepth, nearZ, farZ) * float(p.froxelSlices);
    float firstSliceBlend = saturate(c);
    float sF = clamp(c - 1.0, 0.0, float(p.froxelSlices - 1u));

    uint x0 = uint(floor(fx));
    uint x1 = min(x0 + 1u, p.froxelW - 1u);
    uint y0 = uint(floor(fy));
    uint y1 = min(y0 + 1u, p.froxelH - 1u);
    uint s0 = uint(floor(sF));
    uint s1 = min(s0 + 1u, p.froxelSlices - 1u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    float ts = sF - float(s0);

    float4 v000 = accumTex.Load(int3(int(x0), int(s0 * p.froxelH + y0), 0));
    float4 v100 = accumTex.Load(int3(int(x1), int(s0 * p.froxelH + y0), 0));
    float4 v010 = accumTex.Load(int3(int(x0), int(s0 * p.froxelH + y1), 0));
    float4 v110 = accumTex.Load(int3(int(x1), int(s0 * p.froxelH + y1), 0));
    float4 v001 = accumTex.Load(int3(int(x0), int(s1 * p.froxelH + y0), 0));
    float4 v101 = accumTex.Load(int3(int(x1), int(s1 * p.froxelH + y0), 0));
    float4 v011 = accumTex.Load(int3(int(x0), int(s1 * p.froxelH + y1), 0));
    float4 v111 = accumTex.Load(int3(int(x1), int(s1 * p.froxelH + y1), 0));

    float4 v0 = lerp(lerp(v000, v100, tx), lerp(v010, v110, tx), ty);
    float4 v1 = lerp(lerp(v001, v101, tx), lerp(v011, v111, tx), ty);
    float4 fog = lerp(v0, v1, ts);
    if (c < 1.0) {
        fog = lerp(float4(0.0, 0.0, 0.0, 1.0), fog, firstSliceBlend);
    }

    // Beyond the froxel range the fog goes on analytically (height fog without noise, sun
    // unshadowed): a surface 1 km away is more fogged than one at farZ, and so is the sky.
    float3 viewDir = normalize(reconstructCameraRelativePos(uv, 0.0001, cam));
    float invCos = 1.0 / viewZPerUnitLength(cam, viewDir);
    const float kMaxFogDistance = 1.0e5 * kUnitsPerMetre; // sky: 100 km
    float endDepth = (ndcZ > 1e-6) ? linDepth : kMaxFogDistance;
    if (endDepth > farZ) {
        float tauFar = heightFogOpticalDepth(viewDir, farZ * invCos, endDepth * invCos, p);
        float transFar = exp(-tauFar);
        fog.rgb += fog.a * (1.0 - transFar) * fogSourceRadiance(viewDir, 1.0, p.sky[0], p);
        fog.a *= transFar;
    }

    float3 composited = sceneCol * fog.a + fog.rgb;
    hdrOut[tid.xy] = float4(min(max(composited, float3(0.0)), float3(64.0)), 1.0);
}
