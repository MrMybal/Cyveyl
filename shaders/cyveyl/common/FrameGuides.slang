// Frame data guide images (cyveyl/renderer/FrameData.h): decoded from the visibility buffer
// with the same surface decode and texture resolve as the shading passes, at render resolution.
//
// Outputs (every one written for every pixel; sky pixels have valid = 0):
//   diffuseAlbedo   rgb = diffuse albedo (frameDataAlbedos), a = valid
//   specularAlbedo  rgb = specular directional albedo (split-sum), a = valid
//   normalRoughness xyz = world-space shading normal (unit, facing the camera), w = roughness
//   material        x = metallic, y = material class, z = transmission weight, w = valid
//   worldPosition   xyz = camera-relative position in centimetres, w = valid
//   viewDepth       x = view-space depth in centimetres (positive, 0 for the sky)
//   emission        rgb = surface emission (sky: 0), a = valid
// The albedos are at least kFrameDataMinAlbedo on valid pixels. When the diffuse / specular
// radiance images are given (ioDiffuseRadiance / ioSpecularRadiance, modulated radiance written by
// the lighting passes), they are demodulated in place: rgb / albedo, so that
// demodulated * albedo gives back the radiance exactly (specular .w, the hit distance, is kept).

import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.FrameData;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
#include "cyveyl/material/MaterialEval.slang"

struct FrameGuidesPush {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    uint visBufferSampledIndex;
    uint outDiffuseAlbedo;
    uint outSpecularAlbedo;
    uint outNormalRoughness;
    uint outMaterial;
    uint outWorldPosition;
    uint outViewDepth;
    uint outEmission;
    uint width;
    uint height;
    uint ioDiffuseRadiance;  // storage index or 0xFFFFFFFF
    uint ioSpecularRadiance; // storage index or 0xFFFFFFFF
};

[[vk::push_constant]]
ConstantBuffer<FrameGuidesPush> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csFrameGuides(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    GpuCameraData cam = pc.camera[0];
    float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
    Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(pc.visBufferSampledIndex)];
    uint rawVis = visTex.Load(int3(int(tid.x), int(tid.y), 0));

    float4 diffuse = float4(0.0);
    float4 specular = float4(0.0);
    float4 normalRough = float4(kWorldUp, 1.0);
    float4 material = float4(0.0);
    float4 position = float4(0.0);
    float viewDepth = 0.0;
    float4 emission = float4(0.0);

    if (rawVis != 0u) {
        SurfaceHit hit =
            decodeVisibilitySurface(rawVis, uv, cam, pc.meshes, pc.instances, pc.visibleClusters);
        GpuMaterial rawMat = pc.materials[hit.materialIndex];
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
        OpenPbrSlab bsdf;
        bsdf.mat = mat;

        FrameDataAlbedos albedos = frameDataAlbedos(mat, max(dot(N, V), 1e-4));
        diffuse = float4(max(albedos.diffuse, float3(kFrameDataMinAlbedo)), 1.0);
        specular = float4(max(albedos.specular, float3(kFrameDataMinAlbedo)), 1.0);
        normalRough = float4(N, clamp(mat.baseParams.y, 0.0, 1.0));
        material = float4(clamp(mat.baseParams.x, 0.0, 1.0), frameDataMaterialClass(mat),
                          clamp(mat.diffuseAndSubsurface.y, 0.0, 1.0), 1.0);
        position = float4(hit.posCamRel, 1.0);
        viewDepth = max(mulMat4(cam.viewProjNoJitter, float4(hit.posCamRel, 1.0)).w, 0.0);
        emission = float4(bsdf.emission(), 1.0);
    }

    RWTexture2D<float4> outDiffuse = gStorageTextures[NonUniformResourceIndex(pc.outDiffuseAlbedo)];
    RWTexture2D<float4> outSpecular = gStorageTextures[NonUniformResourceIndex(pc.outSpecularAlbedo)];
    RWTexture2D<float4> outNormal = gStorageTextures[NonUniformResourceIndex(pc.outNormalRoughness)];
    RWTexture2D<float4> outMat = gStorageTextures[NonUniformResourceIndex(pc.outMaterial)];
    RWTexture2D<float4> outPos = gStorageTextures[NonUniformResourceIndex(pc.outWorldPosition)];
    RWTexture2D<float4> outDepth = gStorageTextures[NonUniformResourceIndex(pc.outViewDepth)];
    RWTexture2D<float4> outEmission = gStorageTextures[NonUniformResourceIndex(pc.outEmission)];
    outDiffuse[tid.xy] = diffuse;
    outSpecular[tid.xy] = specular;
    outNormal[tid.xy] = normalRough;
    outMat[tid.xy] = material;
    outPos[tid.xy] = position;
    outDepth[tid.xy] = float4(viewDepth, 0.0, 0.0, 0.0);
    outEmission[tid.xy] = emission;

    if (pc.ioDiffuseRadiance != 0xFFFFFFFFu) {
        RWTexture2D<float4> io = gStorageTextures[NonUniformResourceIndex(pc.ioDiffuseRadiance)];
        float4 v = io[tid.xy];
        io[tid.xy] = (rawVis != 0u) ? float4(v.rgb / diffuse.rgb, v.a) : float4(0.0, 0.0, 0.0, 0.0);
    }
    if (pc.ioSpecularRadiance != 0xFFFFFFFFu) {
        RWTexture2D<float4> io = gStorageTextures[NonUniformResourceIndex(pc.ioSpecularRadiance)];
        float4 v = io[tid.xy];
        io[tid.xy] = (rawVis != 0u) ? float4(v.rgb / specular.rgb, v.a) : float4(0.0, 0.0, 0.0, 0.0);
    }
}
