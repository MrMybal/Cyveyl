import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.Lights;
import cyveyl.common.ToneMapping;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
#include "cyveyl/material/MaterialEval.slang"

struct StereoMultiviewParams {
    GpuCameraData* eyeCameras; // [0] = Left eye, [1] = Right eye
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterTask* tasks;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    uint64_t padPtrAlign;
    float4 eyeOffsetFromRef[2]; // xyz = refCameraPos - eyePos (camera-relative shift for each eye)
    uint taskCount;
    uint lightCount;
    uint eyeWidth;
    uint eyeHeight;
    uint flags; // bit0=multiScaleAtmosphere
    uint pad0;
    uint pad1;
    uint pad2;
};

struct StereoMultiviewPush {
    StereoMultiviewParams* params;
};

[[vk::push_constant]]
ConstantBuffer<StereoMultiviewPush> pcStereo;

struct StereoVsOut {
    float4 position : SV_Position;
    float3 posEyeRel : TEXCOORD0;
    float3 normalWorld : TEXCOORD1;
    float2 uv : TEXCOORD2;
    nointerpolation uint materialIndex : TEXCOORD3;
};

// Single-pass VK_KHR_multiview Vertex Shader (renders both Left & Right eyes simultaneously!)
[shader("vertex")]
StereoVsOut vsStereoMultiview(uint vertexId : SV_VertexID, uint instanceId : SV_StartInstanceLocation,
                              uint viewId : SV_ViewID) {
    StereoMultiviewParams p = pcStereo.params[0];
    uint eye = min(viewId, 1u);
    uint taskIdx = instanceId;
    uint localTriIdx = vertexId / 3u;
    uint triCorner = vertexId % 3u;

    StereoVsOut o;
    if (taskIdx >= clusterTaskCount(p.tasks, p.taskCount)) {
        o.position = float4(0.0, 0.0, 0.0, 0.0);
        o.posEyeRel = float3(0.0);
        o.normalWorld = kWorldUp;
        o.uv = float2(0.0);
        o.materialIndex = 0u;
        return o;
    }

    GpuClusterTask task = p.tasks[taskIdx];
    GpuInstanceData inst = p.instances[task.instanceIndex];
    GpuMeshHeader mesh = p.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];

    if (localTriIdx >= m.triangleCount) {
        o.position = float4(0.0, 0.0, 0.0, 0.0);
        o.posEyeRel = float3(0.0);
        o.normalWorld = kWorldUp;
        o.uv = float2(0.0);
        o.materialIndex = inst.materialIndex;
        return o;
    }

    uint localVert = readMeshletTriangleLocalVertex(
        mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + triCorner);
    uint globalVert = mesh.meshletVertices[m.vertexOffset + localVert];

    float3 localPos = decodeMeshVertexPosition(mesh, globalVert);
    float3 localNorm = decodeMeshVertexNormal(mesh, globalVert);

    // Instance modelMatrix is relative to reference (left) camera; shift into active eye's camera-relative frame
    float3 refCamRelPos = mulMat4Point(inst.modelMatrix, localPos);
    float3 eyeRelPos = refCamRelPos + p.eyeOffsetFromRef[eye].xyz;
    // Normals transform with the inverse-transpose (correct under non-uniform scale)
    float3 worldNorm = transformNormalInvTranspose(inst.invModelMatrix, localNorm);

    GpuCameraData cam = p.eyeCameras[eye];
    o.position = mulMat4(cam.viewProj, float4(eyeRelPos, 1.0));
    o.posEyeRel = eyeRelPos;
    o.normalWorld = worldNorm;
    o.uv = decodeMeshVertexUv0(mesh, globalVert);
    o.materialIndex = inst.materialIndex;
    return o;
}

// Single-pass VK_KHR_multiview Fragment Shader (unified OpenPBR BSDF + direct lights + IBL/Sky)
[shader("fragment")]
float4 fsStereoMultiview(StereoVsOut input, uint viewId : SV_ViewID) : SV_Target0 {
    StereoMultiviewParams p = pcStereo.params[0];
    GpuMaterial rawMat = p.materials[input.materialIndex];

    // The lights (like the instances) are relative to the reference (left) camera: light them at
    // the reference-relative position. Only the view vector starts at the shading eye.
    float3 posRefRel = input.posEyeRel - p.eyeOffsetFromRef[min(viewId, 1u)].xyz;
    float3 V = normalize(-input.posEyeRel);
    float3 N = normalize(input.normalWorld);
    float3 T;
    float3 B;
    // UV-aligned tangent frame from screen-space derivatives (shared SurfaceFrame conventions)
    buildFrameFromScreenDerivatives(N, ddx(input.posEyeRel), ddy(input.posEyeRel), ddx(input.uv),
                                    ddy(input.uv), T, B);
    if (dot(N, V) < 0.0) {
        flipShadingFrame(N, T, B);
    }

    ResolvedSurfaceMaterial rm = resolveMaterialTexturesForViewGrad(
        rawMat, input.uv, ddx(input.uv), ddy(input.uv), N, T, B, 0.0, V);
    GpuMaterial mat = rm.mat;
    N = rm.normal;
    T = rm.tangent;
    B = rm.bitangent;

    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    GpuSkyParams sky = p.sky[0];
    float3 radiance = bsdf.emission();

    for (uint li = 0u; li < p.lightCount; ++li) {
        // Shared light model (common/Lights.slang)
        LightIncidence inc = evaluateLightIncidence(p.lights[li], posRefRel);
        float NdotL = max(dot(N, inc.wi), 0.0);
        if (inc.valid && NdotL > 0.0) {
            BsdfEval e = bsdf.eval(V, inc.wi, N, T, B);
            radiance += e.f * (inc.Li * NdotL);
        }
    }

    float3 irr = evaluateSkyAmbientIrradiance(N, sky);
    float3 R = reflect(-V, N);
    float NdotV = max(dot(N, V), 1e-4);
    float3 baseCol = mat.baseColorWeight.rgb * mat.baseColorWeight.w;
    float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
    float rough = clamp(mat.baseParams.y, 0.04, 1.0);
    float3 specIbl = evaluateIblSpecular(R, rough, sky, (p.flags & 1u) != 0u, 0.0);
    float3 F = lerp(float3(fresnelDielectric(NdotV, max(mat.baseParams.z, 1.01))), baseCol, metallic);
    radiance += (1.0 - F) * (1.0 - metallic) * baseCol * irr + F * specIbl;

    return float4(toImageRadiance(radiance), 1.0);
}

// Stereo Sky Fill + Tone Mapping Compute Pass (operates on Texture2DArray layers 0 & 1)
struct StereoToneMapPush {
    GpuCameraData* eyeCameras;
    GpuSkyParams* sky;
    uint hdrArraySampledIndex;
    uint depthArraySampledIndex;
    uint outLdrArrayStorageIndex;
    uint eyeWidth;
    uint eyeHeight;
    float exposure;
    // bit0 = multiScaleAtmosphere, bit1 = the HDR already holds the sky (Forward+ stereo: depth
    // not read), bits 8..9 = ToneMapOperator (0 AgX, 1 ACES, 2 None)
    uint flags;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<StereoToneMapPush> pcTm;

[shader("compute")]
[numthreads(8, 8, 1)]
void csStereoToneMap(uint3 tid : SV_DispatchThreadID) {
    uint eye = tid.z;
    if (tid.x >= pcTm.eyeWidth || tid.y >= pcTm.eyeHeight || eye >= 2u) {
        return;
    }

    Texture2DArray<float4> hdrArr =
        gSampledTextureArrays[NonUniformResourceIndex(pcTm.hdrArraySampledIndex)];
    RWTexture2DArray<float4> outArr =
        gStorageTextureArrays[NonUniformResourceIndex(pcTm.outLdrArrayStorageIndex)];

    int4 coord = int4(int(tid.x), int(tid.y), int(eye), 0);
    float3 hdr = hdrArr.Load(coord).rgb;
    float depth = 1.0;
    if ((pcTm.flags & 2u) == 0u) {
        Texture2DArray<float4> depthArr =
            gSampledTextureArrays[NonUniformResourceIndex(pcTm.depthArraySampledIndex)];
        depth = depthArr.Load(coord).x;
    }

    if (depth <= 1e-6) {
        GpuCameraData cam = pcTm.eyeCameras[eye];
        GpuSkyParams sky = pcTm.sky[0];
        float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
        float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
        hdr = evaluatePhysicalSky(normalize(farPt), sky, (pcTm.flags & 1u) != 0u);
    }

    // Same display transform as the mono ToneMapAgX pass (shared module, AgX EOTF fix included)
    uint toneMapOp = (pcTm.flags >> 8u) & 3u;
    float3 ldr = linearToSrgb(applyToneMapOperator(max(hdr * pcTm.exposure, float3(0.0)), toneMapOp));
    outArr[uint3(tid.xy, eye)] = float4(ldr, 1.0);
}
