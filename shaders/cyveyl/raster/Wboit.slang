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
#include "cyveyl/material/MaterialEval.slang"

struct WboitAccumParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    uint lightCount;
    uint width;
    uint height;
    uint flags; // bit0=multiScaleAtmosphere, bit1=volumetricClouds
    float depthWeightScale;
    float cloudCoverage;
    uint pad0;
    uint pad1;
};

struct WboitAccumPush {
    WboitAccumParams* params;
};

[[vk::push_constant]]
ConstantBuffer<WboitAccumPush> pcAccum;

struct WboitVsOut {
    float4 position : SV_Position;
    float3 posCamRel : TEXCOORD0;
    float3 normalWorld : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float linearDepth : TEXCOORD3; // view depth (cm)
    nointerpolation uint materialIndex : TEXCOORD4;
};

bool isTranslucentMaterial(GpuMaterial mat) {
    return (mat.diffuseAndSubsurface.y > 0.01) || ((mat.surfaceFlags & 4u) != 0u);
}

float3 decodeWboitSpotDir(uint xyPacked, uint zPacked) {
    float dx = f16tof32(xyPacked & 0xFFFFu);
    float dy = f16tof32((xyPacked >> 16u) & 0xFFFFu);
    float dz = f16tof32(zPacked & 0xFFFFu);
    float3 d = float3(dx, dy, dz);
    float len = length(d);
    return (len > 1e-4) ? (d / len) : -kWorldUp;
}

// ---------------------------------------------------------------------------
// Pass 1: WBOIT Accumulation Vertex Shader (GPU-driven indirect cluster draw)
// ---------------------------------------------------------------------------
[shader("vertex")]
WboitVsOut vsWboitAccum(uint vertexId : SV_VertexID, uint instanceId : SV_StartInstanceLocation) {
    WboitAccumParams p = pcAccum.params[0];
    uint clusterIdx = instanceId;
    uint localTriIdx = vertexId / 3u;
    uint triCorner = vertexId % 3u;

    GpuVisibleCluster vc = p.visibleClusters[clusterIdx];
    GpuInstanceData inst = p.instances[vc.instanceIndex];
    GpuMaterial mat = p.materials[inst.materialIndex];

    WboitVsOut o;
    // Fast-cull non-translucent clusters in vertex stage (zero fragment work for opaque meshes)
    if (!isTranslucentMaterial(mat)) {
        o.position = float4(0.0, 0.0, 0.0, 0.0);
        o.posCamRel = float3(0.0);
        o.normalWorld = kWorldUp;
        o.uv = float2(0.0);
        o.linearDepth = 1.0;
        o.materialIndex = inst.materialIndex;
        return o;
    }

    GpuCameraData cam = p.camera[0];
    GpuMeshHeader mesh = p.meshes[vc.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[vc.meshletIndex];

    uint localVert = readMeshletTriangleLocalVertex(
        mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + triCorner);
    uint globalVert = mesh.meshletVertices[m.vertexOffset + localVert];

    float3 localPos = decodeMeshVertexPosition(mesh, globalVert);
    float3 localNorm = decodeMeshVertexNormal(mesh, globalVert);
    float3 camRelPos = mulMat4Point(inst.modelMatrix, localPos);
    // Normals transform with the inverse-transpose (correct under non-uniform scale)
    float3 worldNorm = transformNormalInvTranspose(inst.invModelMatrix, localNorm);

    float4 clipPos = mulMat4(cam.viewProj, float4(camRelPos, 1.0));
    float viewZ = mulMat4(cam.view, float4(camRelPos, 1.0)).x; // view +X = depth

    o.position = clipPos;
    o.posCamRel = camRelPos;
    o.normalWorld = worldNorm;
    o.uv = decodeMeshVertexUv0(mesh, globalVert);
    o.linearDepth = max(viewZ, 0.05 * kUnitsPerMetre);
    o.materialIndex = inst.materialIndex;
    return o;
}

// ---------------------------------------------------------------------------
// Pass 1: WBOIT Accumulation Fragment Shader (McGuire & Bavoil 2013 + OpenPBR)
//   SV_Target0 (RGBA32_FLOAT, Additive):       float4(C * alpha * w, alpha * w)
//   SV_Target1 (R16_FLOAT,   WboitRevealage):  float4(alpha, alpha, alpha, alpha) -> dst *= (1 - alpha)
// ---------------------------------------------------------------------------
struct WboitFsOut {
    float4 accum : SV_Target0;
    float4 revealage : SV_Target1;
};

[shader("fragment")]
WboitFsOut fsWboitAccum(WboitVsOut input) {
    WboitAccumParams p = pcAccum.params[0];
    GpuMaterial rawMat = p.materials[input.materialIndex];
    if (!isTranslucentMaterial(rawMat)) {
        discard;
    }

    float3 V = normalize(-input.posCamRel);
    float3 N = normalize(input.normalWorld);
    float3 T;
    float3 B;
    // UV-aligned tangent frame from screen-space derivatives (shared SurfaceFrame conventions)
    buildFrameFromScreenDerivatives(N, ddx(input.posCamRel), ddy(input.posCamRel), ddx(input.uv),
                                    ddy(input.uv), T, B);
    if (dot(N, V) < 0.0) {
        flipShadingFrame(N, T, B);
    }

    float gradScale = textureGradientScale(p.camera[0]);
    float2 uvDx = ddx(input.uv) * gradScale;
    float2 uvDy = ddy(input.uv) * gradScale;

    // Sample optional albedo texture alpha before OpenPBR evaluation
    float texAlpha = 1.0;
    if (rawMat.albedoTexIndex != 0xFFFFFFFFu && rawMat.samplerIndex != 0xFFFFFFFFu) {
        texAlpha = sampleMaterialTexture(rawMat.albedoTexIndex,
                                         gSamplers[NonUniformResourceIndex(rawMat.samplerIndex)],
                                         input.uv, 0.0, uvDx, uvDy, true)
                       .a;
        if (!materialAlphaTestPasses(rawMat, input.uv, 0.0)) {
            discard; // shared alpha test (MaterialSampling)
        }
    }

    // Determine physical opacity alpha from either transmissionWeight or Translucent baseColorWeight.w
    float transW = clamp(rawMat.diffuseAndSubsurface.y, 0.0, 1.0);
    float alpha = 0.5;
    GpuMaterial shadingRaw = rawMat;
    if (transW > 0.01) {
        alpha = clamp((1.0 - transW) * texAlpha, 0.08, 0.96);
    } else {
        alpha = clamp(rawMat.baseColorWeight.w * texAlpha, 0.02, 0.98);
        // Keep full surface albedo energy before premultiplying by alpha in WBOIT output
        shadingRaw.baseColorWeight.w = 1.0;
    }

    if (alpha < 1e-3) {
        discard;
    }

    ResolvedSurfaceMaterial rm =
        resolveMaterialTexturesForViewGrad(shadingRaw, input.uv, uvDx, uvDy, N, T, B, 0.0, V);
    GpuMaterial mat = rm.mat;
    N = rm.normal;
    T = rm.tangent;
    B = rm.bitangent;

    // Tint transmissive glass by its Beer-Lambert absorption color
    if (transW > 0.01) {
        mat.baseColorWeight.rgb *= clamp(mat.absorptionAndThinFilm.rgb, float3(0.05), float3(1.0));
    }

    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    GpuSkyParams sky = p.sky[0];
    float cloudCov = ((p.flags & 2u) != 0u) ? p.cloudCoverage : 0.0;
    float3 radiance = bsdf.emission();

    // Unified OpenPBR direct lighting (Directional, Point, Spot, Analytical LTC AreaRect)
    for (uint li = 0u; li < p.lightCount; ++li) {
        GpuLight l = p.lights[li];
        uint lType = lightType(l);
        if (lType == kLightAreaRect) {
            float3 rectNormal = decodeLightAxis(l);
            float3 baseCol = bsdf.mat.baseColorWeight.rgb * bsdf.mat.baseColorWeight.w;
            float metallic = clamp(bsdf.mat.baseParams.x, 0.0, 1.0);
            float rough = clamp(bsdf.mat.baseParams.y, 0.04, 1.0);
            float3 diffCol = baseCol * (1.0 - metallic);
            float iorVal = max(bsdf.mat.baseParams.z, 1.01);
            float f0Diel = pow((iorVal - 1.0) / (iorVal + 1.0), 2.0);
            float3 f0 = lerp(float3(f0Diel), baseCol, metallic);
            LtcEvalResult ltc = evaluateRectAreaLightLtc(
                input.posCamRel, N, V, l.posOrDirAndType.xyz, rectNormal, l.radiusAndRange.x,
                l.radiusAndRange.z, l.radiusAndRange.w, rough, diffCol, f0,
                l.colorAndIntensity.rgb * l.colorAndIntensity.w, l.radiusAndRange.y);
            radiance += ltc.diffuse + ltc.specular;
            continue;
        }

        // Shared light model (common/Lights.slang)
        LightIncidence inc = evaluateLightIncidence(l, input.posCamRel);
        float NdotL = max(dot(N, inc.wi), 0.0);
        if (inc.valid && NdotL > 0.0) {
            BsdfEval e = bsdf.eval(V, inc.wi, N, T, B);
            radiance += e.f * (inc.Li * NdotL);
        }
    }

    // IBL / Physical Sky ambient diffuse + Fresnel GGX specular reflection
    float3 irr = evaluateSkyAmbientIrradiance(N, sky);
    float3 R = reflect(-V, N);
    float NdotV = max(dot(N, V), 1e-4);
    float3 baseCol = mat.baseColorWeight.rgb * mat.baseColorWeight.w;
    float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
    float rough = clamp(mat.baseParams.y, 0.04, 1.0);
    float ior = max(mat.baseParams.z, 1.01);
    float3 specIbl = evaluateIblSpecular(R, rough, sky, (p.flags & 1u) != 0u, cloudCov);
    float fresnel = fresnelDielectric(NdotV, ior) * clamp(mat.specularColorWeight.w, 0.0, 1.0);
    float3 F = lerp(float3(fresnel), baseCol, metallic);
    radiance += (1.0 - F) * (1.0 - metallic) * baseCol * irr + F * specIbl;

    // Fresnel grazing angle increases effective optical opacity of glass
    float effectiveAlpha = clamp(max(alpha, fresnel * 0.85), 0.02, 0.98);
    float3 clampedRad = min(max(radiance, float3(0.0)), float3(64.0));

    // McGuire & Bavoil (2013) linear-depth weight function (Infinite Reversed-Z safe). Its
    // constants assume a depth in METRES: the view depth (cm) is converted first.
    float zScaled = max(input.linearDepth * kMetresPerUnit, 0.05) * max(p.depthWeightScale, 0.01);
    float zWeight = 10.0 / (1e-5 + pow(zScaled / 5.0, 2.0) + pow(zScaled / 200.0, 6.0));
    float w = clamp(effectiveAlpha * clamp(zWeight, 1e-2, 3e3), 1e-3, 3e3);

    WboitFsOut outFs;
    outFs.accum = float4(clampedRad * effectiveAlpha * w, effectiveAlpha * w);
    outFs.revealage = float4(effectiveAlpha, effectiveAlpha, effectiveAlpha, effectiveAlpha);
    return outFs;
}

// ---------------------------------------------------------------------------
// Pass 2: WBOIT Composite Compute Shader
//   Combines opaqueHdr + wboitAccum + wboitRevealage -> outHdr
// ---------------------------------------------------------------------------
struct WboitCompositePush {
    uint opaqueHdrSampledIndex;
    uint accumSampledIndex;
    uint revealageSampledIndex;
    uint outHdrStorageIndex;
    uint width;
    uint height;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<WboitCompositePush> pcComp;

[shader("compute")]
[numthreads(8, 8, 1)]
void csWboitComposite(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pcComp.width || tid.y >= pcComp.height) {
        return;
    }

    Texture2D<float4> opaqueTex =
        gSampledTextures[NonUniformResourceIndex(pcComp.opaqueHdrSampledIndex)];
    Texture2D<float4> accumTex =
        gSampledTextures[NonUniformResourceIndex(pcComp.accumSampledIndex)];
    Texture2D<float4> revealTex =
        gSampledTextures[NonUniformResourceIndex(pcComp.revealageSampledIndex)];
    RWTexture2D<float4> outHdr =
        gStorageTextures[NonUniformResourceIndex(pcComp.outHdrStorageIndex)];

    int3 coord = int3(int(tid.x), int(tid.y), 0);
    float4 bg = opaqueTex.Load(coord);
    float4 accum = accumTex.Load(coord);
    float revealage = saturate(revealTex.Load(coord).r);

    // Zero translucent coverage -> bit-exact passthrough of opaque HDR
    if (revealage >= 0.9999 || accum.a <= 1e-6) {
        outHdr[tid.xy] = bg;
        return;
    }

    if (any(isnan(accum)) || any(isinf(accum))) {
        outHdr[tid.xy] = bg;
        return;
    }

    float3 avgColor = accum.rgb / max(accum.a, 1e-5);
    float3 finalRgb = avgColor * (1.0 - revealage) + bg.rgb * revealage;
    outHdr[tid.xy] = float4(min(max(finalRgb, float3(0.0)), float3(64.0)), 1.0);
}
