import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Units;
import cyveyl.material.OpenPbrBsdf;
#include "cyveyl/material/MaterialEval.slang"

struct MipFeedbackParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    uint* outMinMipPerTexSlot; // Length = maxTrackedSlots, initialized to 0xFFFFFFFFu each frame
    uint visBufferSampledIndex;
    uint width;
    uint height;
    uint maxTrackedSlots;
    uint stridePixels; // e.g. 4 (evaluates 1/16th pixels for ultra-low GPU overhead)
    uint pad0;
};

struct MipFeedbackPush {
    MipFeedbackParams* params;
};

[[vk::push_constant]]
ConstantBuffer<MipFeedbackPush> pcFb;

void recordMipRequest(uint texSlot, uint desiredMip, MipFeedbackParams p) {
    if (texSlot < p.maxTrackedSlots) {
        InterlockedMin(p.outMinMipPerTexSlot[texSlot], desiredMip);
    }
}

// GPU Texture Streaming Mip-Feedback Pass (Visibility Buffer -> atomic min mip per bindless slot)
[shader("compute")]
[numthreads(8, 8, 1)]
void csTextureMipFeedback(uint3 tid : SV_DispatchThreadID) {
    MipFeedbackParams p = pcFb.params[0];
    uint px = tid.x * p.stridePixels;
    uint py = tid.y * p.stridePixels;
    if (px >= p.width || py >= p.height) {
        return;
    }

    Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(p.visBufferSampledIndex)];
    uint rawVis = visTex.Load(int3(int(px), int(py), 0));
    if (rawVis == 0u) {
        return;
    }

    GpuCameraData cam = p.camera[0];
    float2 uv = (float2(px, py) + 0.5) * cam.viewportAndInv.zw;
    SurfaceHit hit =
        decodeVisibilitySurface(rawVis, uv, cam, p.meshes, p.instances, p.visibleClusters);
    GpuMaterial mat = p.materials[hit.materialIndex];

    // Estimate required mip level from camera distance (in metres) & projection scale
    float dist = max(length(hit.posCamRel) * kMetresPerUnit, 0.1);
    float mipFloat = max(0.0, log2(dist * 0.35));
    uint desiredMip = min(uint(floor(mipFloat)), 12u);

    recordMipRequest(mat.albedoTexIndex, desiredMip, p);
    recordMipRequest(mat.normalTexIndex, desiredMip, p);
    recordMipRequest(mat.ormTexIndex, desiredMip, p);
    recordMipRequest(mat.emissiveTexIndex, desiredMip, p);
}
