// Virtual texture feedback (RenderSettings::enableVirtualTextureFeedback): the tiles the visible
// surfaces want, read from the visibility buffer (one pixel in stride x stride, the offset
// rotating from frame to frame), as CyTexyr feedback words without duplicates.

import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.VirtualTexture;
#include "cyveyl/material/MaterialEval.slang"

struct VirtualTextureFeedbackParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    // [0] word count, [1 .. 1 + capacity) words, then hashSize words of the set (all cleared to
    // 0 / 0xFFFFFFFF before the pass).
    uint* out;
    uint visBufferSampledIndex;
    uint width;
    uint height;
    uint stride;
    uint offsetX;
    uint offsetY;
    uint capacity;
    uint hashSize; // power of two
};

struct VirtualTextureFeedbackPush {
    VirtualTextureFeedbackParams* params;
};

[[vk::push_constant]]
ConstantBuffer<VirtualTextureFeedbackPush> pcVtFb;

static const uint kEmpty = 0xFFFFFFFFu;

uint hashWord(uint w) {
    w ^= w >> 16u;
    w *= 0x7FEB352Du;
    w ^= w >> 15u;
    w *= 0x846CA68Bu;
    w ^= w >> 16u;
    return w;
}

// Adds `word` once: a set in GPU memory (linear probing, a few probes), then the list.
void recordWord(VirtualTextureFeedbackParams p, uint word) {
    uint mask = p.hashSize - 1u;
    uint h = hashWord(word) & mask;
    for (uint probe = 0u; probe < 16u; ++probe) {
        uint previous;
        InterlockedCompareExchange(p.out[1u + p.capacity + h], kEmpty, word, previous);
        if (previous == word) {
            return; // already listed
        }
        if (previous == kEmpty) {
            uint at;
            InterlockedAdd(p.out[0], 1u, at);
            if (at < p.capacity) {
                p.out[1u + at] = word;
            }
            return;
        }
        h = (h + 1u) & mask;
    }
}

void requestTile(VirtualTextureFeedbackParams p, uint texIndex, float2 uv, float2 uvDx,
                 float2 uvDy) {
    if (!isVirtualTextureIndex(texIndex)) {
        return;
    }
    VtRecord r = loadVirtualTexture(texIndex);
    if (r.feedbackSlot >= 16u || r.tiledMipCount == 0u) {
        return;
    }
    // The finer of the two levels the sample blends (svtMakeFeedbackWord).
    uint mip = uint(floor(virtualTextureLod(r, uvDx, uvDy)));
    if (mip >= r.tiledMipCount) {
        return; // the tail, always on the GPU
    }
    float2 a = virtualTextureAddress(r, uv);
    uint2 tile = virtualTextureTile(r, virtualTextureMipInfo(r, mip), a, mip);
    uint word = (tile.x & 0xFFFu) | ((tile.y & 0xFFFu) << 12u) | ((mip & 0xFu) << 24u) |
                ((r.feedbackSlot & 0xFu) << 28u);
    recordWord(p, word);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csVirtualTextureFeedback(uint3 tid : SV_DispatchThreadID) {
    VirtualTextureFeedbackParams p = pcVtFb.params[0];
    uint px = tid.x * p.stride + p.offsetX;
    uint py = tid.y * p.stride + p.offsetY;
    if (px >= p.width || py >= p.height) {
        return;
    }
    Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(p.visBufferSampledIndex)];
    uint rawVis = visTex.Load(int3(int(px), int(py), 0));
    if (rawVis == 0u) {
        return;
    }
    GpuCameraData cam = p.camera[0];
    float2 pixelUv = (float2(px, py) + 0.5) * cam.viewportAndInv.zw;
    SurfaceHit hit =
        decodeVisibilitySurface(rawVis, pixelUv, cam, p.meshes, p.instances, p.visibleClusters);
    GpuMaterial mat = p.materials[hit.materialIndex];
    if (mat.samplerIndex == 0xFFFFFFFFu) {
        return; // the material samples no texture
    }
    requestTile(p, mat.albedoTexIndex, hit.uv, hit.uvDx, hit.uvDy);
    requestTile(p, mat.normalTexIndex, hit.uv, hit.uvDx, hit.uvDy);
    requestTile(p, mat.ormTexIndex, hit.uv, hit.uvDx, hit.uvDy);
    requestTile(p, mat.emissiveTexIndex, hit.uv, hit.uvDx, hit.uvDy);
}
