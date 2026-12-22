#include "cyveyl/raster/OpaqueShading.slang"

struct WboitAccumParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    ResolveScenePointers* shading; // shadows and ambient of the opaque surfaces, null in Hybrid
    uint lightCount;
    uint width;
    uint height;
    uint flags; // bit0=multiScaleAtmosphere, bit1=volumetricClouds
    float depthWeightScale;
    float cloudCoverage;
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
    return (mat.diffuseAndSubsurface.y > 0.01) || ((mat.surfaceFlags & kMaterialFlagTranslucent) != 0u);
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
    ResolveScenePointers shading = (ResolveScenePointers)0; // no shadow
    if (p.shading != nullptr) {
        shading = p.shading[0];
    }
    for (uint li = 0u; li < p.lightCount; ++li) {
        evaluateDirectLight(p.lights[li], input.posCamRel, V, N, T, B, input.linearDepth, bsdf,
                            shading, radiance);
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
    if (p.shading != nullptr) {
        // The surface keeps its brightness when its opacity leaves 1
        radiance = evaluateOpaqueAmbient(mat, N, V, input.posCamRel, 1.0, sky, shading, cloudCov,
                                         radiance);
    } else {
        radiance += (1.0 - F) * (1.0 - metallic) * baseCol * irr + F * specIbl;
    }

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
